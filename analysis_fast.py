import os
import numpy as np
import pandas as pd
import scipy.signal as ssig
from tqdm import tqdm
from collections import defaultdict
from joblib import Parallel, delayed
from dataclasses import dataclass, replace
from typing import Optional
import pickle
import time
from pathlib import Path

import matplotlib.pyplot as plt

from UnifiedMomentumModel import Momentum as UMM
from MITRotor import BEM, IEA15MW, BEMGeometry
from MITRotor.Momentum import UnifiedMomentumLUT

import fetch_data
import plot_fast
from ct_fast import (
    compute_ct, compute_umm_ct_prime, compute_bem_ct_prime,
    eval_umm_ctprime_cached_array, eval_bem_ctprime_cached_array,
    analyze_ct_ctprime_for_seed,
    reduce_ct_phase_ensemble, reduce_ct_seed_ensemble,
)
from plot_fast import (
    save_phase_debug_plots, save_phase_debug_plots_controller
)


@dataclass(frozen=True)
class AnalysisCfg:
    detrend: bool = False
    vel_method: str = "savgol"      # "savgol" or "gradient"
    sg_window: Optional[int] = 301
    sg_poly: Optional[int] = 4
    welch_nperseg: int = 3000
    welch_overlap_frac: float = 0.5
    do_fft_analysis: bool = False
    tstart: int = 600
    f1: float = 1/30
    f2: float = 1.0
    psd_plot_mode: str = "mean"     # "mean" or "seed"
    include_vel_in_plot: bool = False
    ct_cache_decimals: int = 4
    phase_bins: int = 10
    min_cycles_for_phase: int = 8
    min_excursion_std: float = 0.6
    period_tol_frac: float = 0.25
    trough_midpoint_tol_frac: float = 0.2
    save_phase_debug: bool = False
    phase_plot_mode: str = "mean"      # "mean" or "cycles"
    phase_cycle_cmap: str = "viridis"

    def __post_init__(self):
        vm = self.vel_method.lower()
        pm = self.psd_plot_mode.lower()

        object.__setattr__(self, "vel_method", vm)
        object.__setattr__(self, "psd_plot_mode", pm)

        if vm not in {"savgol", "gradient"}:
            raise ValueError("vel_method must be 'savgol' or 'gradient'")
        if pm not in {"mean", "seed"}:
            raise ValueError("psd_plot_mode must be 'mean' or 'seed'")

        if self.welch_nperseg < 8:
            raise ValueError("welch_nperseg must be >= 8")
        if not (0 <= self.welch_overlap_frac < 1):
            raise ValueError("welch_overlap_frac must be in [0, 1)")

        if vm == "savgol":
            if self.sg_window is None or self.sg_poly is None:
                raise ValueError("sg_window and sg_poly required for savgol")
            if self.sg_window < 5:
                raise ValueError("sg_window should be >= 5")
            if self.sg_poly < 1:
                raise ValueError("sg_poly should be >= 1")

        ppm = self.phase_plot_mode.lower()
        object.__setattr__(self, "phase_plot_mode", ppm)
        if ppm not in {"mean", "cycles"}:
            raise ValueError("phase_plot_mode must be 'mean' or 'cycles'")

# =========================================
# U-BATCH ANALYSIS VERSION
# Key ideas:
# 1) preload all cases for ONE U at a time
# 2) run all configs against that preload
# 3) keep memory bounded to one-U slice
# 4) write outputs once in driver
# =========================================
def preload_cases_for_u(
    cases_u,
    fetch_data,
    t_analyze_start=600,
    do_ct_calcs=False,
):
    """
    Load each outfile once for this U-slice.
    Store raw (post-time-window) arrays; detrending is applied per-config later.
    """
    cache = {}
    for row in tqdm(cases_u.itertuples(index=False), total=len(cases_u), desc="Preloading U-slice"):
        case_name = row.case_name
        file = os.path.join(fetch_data.DATA_PATH, "outfiles", f"{case_name}.out")
        data = fetch_data.load_outfile(file)

        t_all, x_all = fetch_data.build_displacement(data, fetch_data.HUB)
        m = t_all > t_analyze_start

        item = {
            "t": t_all[m],
            "x_raw": x_all[m],
        }

        if do_ct_calcs:
            item["Fxh"] = data["RtFldFxh"].to_numpy(dtype=float)[m]
            item["RtVAvgxh"] = data["RtVAvgxh"].to_numpy(dtype=float)[m]   
            item["RtFldCt"] = data["RtFldCt"].to_numpy(dtype=float)[m]
            item["yaw"] = np.deg2rad(data["PtfmYaw"].to_numpy(dtype=float)[m])
            item["tilt"] = np.deg2rad(data["PtfmPitch"].to_numpy(dtype=float)[m])

            item["bldp1"] = np.deg2rad(data["BldPitch1"].to_numpy(dtype=float)[m])
            item["bldp2"] = np.deg2rad(data["BldPitch2"].to_numpy(dtype=float)[m])
            item["bldp3"] = np.deg2rad(data["BldPitch3"].to_numpy(dtype=float)[m])
            item["rot_speed"] = data["RotSpeed"].to_numpy(dtype=float)[m] * 2*np.pi / 60.0 # rpm -> rad/s

        cache[case_name] = item

    return cache

# ----------------------------
# Run one config on one U-slice cache
# ----------------------------
def run_one_config_on_u_cache(
    cases_u,
    u_cache,
    cfg,
    do_ct_calcs=False,
    collect_traces=False,
    model_Ct = None,
    model_BEM = None,
):
    # create caches and vectors needed to store results for output and plotting
    summary_rows = []
    ct_rows = []
    ct_seed_rows = []
    ct_phase_rows = []

    if do_ct_calcs:
        umm_ctp_cache = fetch_data.QuantizedModelCache(model_Ct, ndigits=getattr(cfg, "ct_cache_decimals", 4))
        bem_ctp_cache = fetch_data.QuantizedModelCache(model_BEM, ndigits=getattr(cfg, "ct_cache_decimals", 4))
    else:
        umm_ctp_cache, bem_ctp_cache = None, None

    trace_payload = defaultdict(lambda: {"psd": [], "savgol_vel": []})

    # sweep over each sea state to get needed data
    for (U, Hs, Tp), g in cases_u.groupby(["HWindSpeed", "WaveHs", "WaveTp"], sort=True):
        # amplitude and frequency metrics
        metrics = {
            "x_f": [], "x_A": [],
            "v_f": [], "v_A": [],
            "v_A_from_x_A": [],
            "x_A_wc": [], "v_A_wc": [],
        }
        # ct metrics
        ct_all, ctp_all, rtfld_all = [], [], []

        # for seed in sea state (should be six of them)
        for row in g.itertuples(index=False):
            case_name = row.case_name
            item = u_cache[case_name]
            t = item["t"]
            x = item["x_raw"]

            if cfg.detrend:
                x = ssig.detrend(x, type="linear")

            v = fetch_data.calc_velocity(
                t, x,
                method=cfg.vel_method,
                window=cfg.sg_window if cfg.sg_window is not None else 201,
                poly=cfg.sg_poly if cfg.sg_poly is not None else 3,
            )

            # edge trim after velocity calc
            m2 = t > cfg.tstart
            x, v, t = x[m2], v[m2], t[m2]

            # calculate PSD either with Fourier of Welch
            if cfg.do_fft_analysis:
                fx, Px = fetch_data.fft_psd_density(t, x)
                fv, Pv = fetch_data.fft_psd_density(t, v)
            else:
                fx, Px = fetch_data.welch_psd_density(
                    t, x,
                    nperseg=cfg.welch_nperseg,
                    overlap_frac=cfg.welch_overlap_frac,
                )
                fv, Pv = fetch_data.welch_psd_density(
                    t, v,
                    nperseg=cfg.welch_nperseg,
                    overlap_frac=cfg.welch_overlap_frac,
                )

            # Get frequency and amplitude metrics within frequency band
            x_f, x_A = fetch_data.band_metrics(fx, Px, (cfg.f1, cfg.f2))
            v_f, v_A = fetch_data.band_metrics(fv, Pv, (cfg.f1, cfg.f2))

            # save frequency and amplitude metrics
            metrics["x_f"].append(x_f)
            metrics["x_A"].append(x_A)
            metrics["v_f"].append(v_f)
            metrics["v_A"].append(v_A)
            metrics["v_A_from_x_A"].append(
                x_A * 2 * np.pi * x_f if np.isfinite(x_A) and np.isfinite(x_f) else np.nan
            )
            metrics["x_A_wc"].append(fetch_data.max_excursion_from_mean(t, x, 800, 1000))
            metrics["v_A_wc"].append(fetch_data.max_excursion_from_mean(t, v, 800, 1000))

            # calcualte CT metrics, if requested
            if do_ct_calcs:
                print("Starting CT Calcs")
                # trim CT-related channels with the same m2 used for t/x/v
                Fxh = np.asarray(item["Fxh"], dtype=float)[m2]
                RtVAvgxh = np.asarray(item["RtVAvgxh"], dtype=float)[m2] 
                RtFldCt = np.asarray(item["RtFldCt"], dtype=float)[m2]
                yaw = np.asarray(item["yaw"], dtype=float)[m2]
                tilt = np.asarray(item["tilt"], dtype=float)[m2]

                bldp1 = np.asarray(item["bldp1"], dtype=float)[m2]
                bldp2 = np.asarray(item["bldp2"], dtype=float)[m2]
                bldp3 = np.asarray(item["bldp3"], dtype=float)[m2]
                rot_speed = np.asarray(item["rot_speed"], dtype=float)[m2]

                U_const = float(U) * np.ones_like(v) 
                Urel = (U_const) * np.cos(yaw) * np.cos(tilt) - v
                tsr = rot_speed * fetch_data.R / Urel

                # --- CT definitions ---
                print("Calc CT")
                Ct = compute_ct(Fxh, Uref=float(U), yaw=yaw, tilt=tilt) # in ground frame
                Ct_turb = compute_ct(Fxh, Uref=float(U), yaw=yaw, tilt=tilt, Uturb=v) # in turbine frame of reference

                print("Get CT' from Momentum Theory")
                # --- CT' methods ---
                # (1) from OpenFAST RtFldCt
                Ct_p_rtfld = eval_umm_ctprime_cached_array(umm_ctp_cache, RtFldCt, yaw, tilt, compute_umm_ct_prime)

                # # (2) from your turbine-frame CT Ct_turb
                # Ct_p_ctturb = eval_umm_ctprime_cached_array(umm_ctp_cache, Ct_turb, yaw, tilt, compute_umm_ct_prime)

                # # (3) from BEM
                # print("Get CT' from BEM")
                bldp_mean = (bldp1 + bldp2 + bldp3) / 3.0
                # Ct_p_bem = eval_bem_ctprime_cached_array(bem_ctp_cache, bldp_mean, tsr, yaw, tilt, compute_bem_ct_prime)

                # pooled arrays for summaries
                ct_all.append(Ct)
                rtfld_all.append(RtFldCt)
                ctp_all.append(Ct_p_rtfld) # TODO: consider if I want this definition or another definition

                # save extra arrays for plotting!
                aux = {
                    "v": v,
                    "Fxh": Fxh,
                    "U_const": U_const,        # NEW: constant U_inf
                    "Urel": Urel,              # NEW: U_inf - v
                    "RtVAvgxh": RtVAvgxh,      # NEW: OpenFAST velocity channel
                    "tsr": tsr,                # rotor-speed panel replacement
                    "bldp_mean": bldp_mean,
                    "rot_speed": rot_speed,
                    "CT_turb": Ct_turb,
                    "CTp_rtfld": Ct_p_rtfld,
                    # "CTp_ctturb": Ct_p_ctturb,
                    # "CTp_bem": Ct_p_bem,
                }

                # Keep existing analyzer call signature; pass Ct_p_rtfld as canonical ctp
                output_ctp_def = Ct_p_rtfld  # TODO: consider if I want this definition or another definition
                seed_row, phase_rows, phase_debug = analyze_ct_ctprime_for_seed(
                    case_name=case_name,
                    t=t,
                    v=v,
                    ct=Ct,
                    ctp=output_ctp_def,
                    f_est=v_f,
                    U=U, Hs=Hs, Tp=Tp,
                    n_bins=getattr(cfg, "phase_bins", 10),
                    min_cycles_for_phase=getattr(cfg, "min_cycles_for_phase", 8),
                    min_excursion_std=getattr(cfg, "min_excursion_std", 0.25),
                    period_tol_frac=getattr(cfg, "period_tol_frac", 0.25),
                    trough_midpoint_tol_frac=getattr(cfg, "trough_midpoint_tol_frac", 0.2),
                    aux_series=aux,
                    return_phase_debug=getattr(cfg, "save_phase_debug", False),
                )

                ct_seed_rows.append(seed_row)
                ct_phase_rows.extend(phase_rows)

                # save_phase_debug = True
                if getattr(cfg, "save_phase_debug", False) and phase_debug is not None:
                    sea_key = (float(U), float(Hs), float(Tp))
                    trace_payload[sea_key].setdefault("phase_debug", [])
                    trace_payload[sea_key]["phase_debug"].append((case_name, phase_debug))

                # # Slideshow-friendly style
                # TITLE_SIZE = 30
                # LABEL_SIZE = 24
                # TICK_SIZE = 20
                # LEGEND_SIZE = 18
                # LINE_WIDTH = 2.8
                # FIGSIZE = (12, 4)

                # plt.rcParams.update({
                #     "axes.titlesize": 30,
                #     "axes.labelsize": 24,
                #     "xtick.labelsize": 20,
                #     "ytick.labelsize": 18,
                #     "legend.fontsize": 2.8,
                #     "figure.dpi": 120,
                # })

                # # Save settings
                # save_dir = "figures_slideshow"
                # os.makedirs(save_dir, exist_ok=True)
                # SAVE_DPI = 300
                # SAVE_BBOX = "tight"

                # # 1) x vs t
                # fig1, ax1 = plt.subplots(figsize=FIGSIZE)
                # ax1.plot(t, x, lw=LINE_WIDTH, color="tab:blue")
                # # ax1.set_title("x vs t")
                # ax1.set_xlabel("Time [s]")
                # ax1.set_ylabel("Displacement [m]")
                # ax1.grid(True, alpha=0.3)
                # fig1.tight_layout()
                # fig1.savefig(os.path.join(save_dir, "x_vs_t.png"), dpi=SAVE_DPI, bbox_inches=SAVE_BBOX)

                # # 2) v vs t
                # fig2, ax2 = plt.subplots(figsize=FIGSIZE)
                # ax2.plot(t, v, lw=LINE_WIDTH, color="tab:orange")
                # # ax2.set_title("v vs t")
                # ax2.set_xlabel("Time [s]")
                # ax2.set_ylabel("Velocity [m/s]")
                # ax2.grid(True, alpha=0.3)
                # fig2.tight_layout()
                # fig2.savefig(os.path.join(save_dir, "v_vs_t.png"), dpi=SAVE_DPI, bbox_inches=SAVE_BBOX)

                # # 3) CT and CT' vs t on same axis
                # fig3, ax3 = plt.subplots(figsize=FIGSIZE)
                # ax3.plot(t, Ct, lw=LINE_WIDTH, color="tab:green", label="CT")
                # ax3.plot(t, Ct_p_rtfld, lw=LINE_WIDTH, color="tab:red", linestyle="--", label="CT'")
                # # ax3.set_title("CT and CT' vs t")
                # ax3.set_xlabel("Time [s]")
                # ax3.set_ylabel("Thrust Coefficients [-]")
                # ax3.grid(True, alpha=0.3)
                # ax3.legend(loc="upper right", frameon=True, fontsize=24)
                # fig3.tight_layout()
                # fig3.savefig(os.path.join(save_dir, "CT_and_CTp_vs_t.png"), dpi=SAVE_DPI, bbox_inches=SAVE_BBOX)


            if collect_traces:
                sea_key = (float(U), float(Hs), float(Tp))
                trace_payload[sea_key].setdefault("psd", [])
                trace_payload[sea_key].setdefault("savgol_vel", [])

                good_psd = np.isfinite(fx) & np.isfinite(Px)
                if np.sum(good_psd) >= 2:
                    trace_payload[sea_key]["psd"].append(
                        (case_name, np.asarray(fx)[good_psd], np.asarray(Px)[good_psd])
                    )

                good_v = np.isfinite(t) & np.isfinite(v)
                if np.sum(good_v) >= 2:
                    trace_payload[sea_key]["savgol_vel"].append(
                        (case_name, np.asarray(t)[good_v], np.asarray(v)[good_v])
                    )

        n_used = len(metrics["x_f"])
        if n_used == 0:
            continue

        # motion summary
        row_out = {"HWindSpeed": U, "WaveHs": Hs, "WaveTp": Tp, "n_seeds": n_used}
        for out_col, src in {
            "x_f_ens": "x_f",
            "x_A_ens": "x_A",
            "v_f_ens": "v_f",
            "v_A_ens": "v_A",
            "v_A_from_x_A_ens": "v_A_from_x_A",
            "x_A_wc_ens": "x_A_wc",
            "v_A_wc_ens": "v_A_wc",
        }.items():
            mu, sd, _ = fetch_data.nanmean_std(metrics[src])
            row_out[out_col + "_mean"] = mu
            row_out[out_col + "_std"] = sd
        summary_rows.append(row_out)

        # existing pooled CT summary
        if do_ct_calcs:
            ct_mean, ct_std, ct_n = fetch_data.pooled_nanmean_std(ct_all)
            ctp_mean, ctp_std, ctp_n = fetch_data.pooled_nanmean_std(ctp_all)
            rtfld_mean, rtfld_std, rtfld_n = fetch_data.pooled_nanmean_std(rtfld_all)

            ct_rows.append({
                "HWindSpeed": U, "WaveHs": Hs, "WaveTp": Tp, "n_seeds": n_used,
                "CT_ens_mean": ct_mean, "CT_ens_std": ct_std, "CT_ens_n": ct_n,
                "CTp_ens_mean": ctp_mean, "CTp_ens_std": ctp_std, "CTp_ens_n": ctp_n,
                "RtFldCt_ens_mean": rtfld_mean, "RtFldCt_ens_std": rtfld_std, "RtFldCt_ens_n": rtfld_n,
            })

    summary_df = pd.DataFrame(summary_rows)
    ct_df = pd.DataFrame(ct_rows)
    ct_seed_df = pd.DataFrame(ct_seed_rows)
    ct_phase_df = pd.DataFrame(ct_phase_rows)

    if do_ct_calcs and umm_ctp_cache is not None:
        print(f"CT' cache size={len(umm_ctp_cache._cache)} hits={umm_ctp_cache.hits} misses={umm_ctp_cache.misses}")
        if bem_ctp_cache is not None:
            print(f"BEM CT' cache size={len(bem_ctp_cache._cache)} hits={bem_ctp_cache.hits} misses={bem_ctp_cache.misses}")
    else:
        print("CT calcs disabled; skipping CT' cache stats.")

    return summary_df, ct_df, dict(trace_payload), ct_seed_df, ct_phase_df

def process_one_u(U, cases_u, default_cfg, do_ct_calcs, collect_traces = False, model_Ct = None, model_BEM = None):
    print(f"[Worker] U={U}, n_cases={len(cases_u)}")

    u_cache = preload_cases_for_u(
        cases_u=cases_u,
        fetch_data=fetch_data,
        t_analyze_start=default_cfg.tstart,
        do_ct_calcs=do_ct_calcs,
    )

    if do_ct_calcs and (model_Ct is None or model_BEM is None):
        cache_dir = Path("cache")
        cache_dir.mkdir(exist_ok=True, parents=True)
        cache_file = cache_dir / "lut.csv"
        lut_model = UnifiedMomentumLUT(
            cache_fn=cache_file,
            regenerate=False, # made in main, so won't regenerate
        )
        model_BEM = BEM(rotor=IEA15MW(), momentum_model=lut_model, geometry=BEMGeometry(Nr=10, Ntheta=20))
        model_Ct = UMM.ThrustBasedUnified()

    sdf, cdf, traces, ct_seed_df, ct_phase_df  = run_one_config_on_u_cache(
        cases_u=cases_u,
        u_cache=u_cache,
        cfg=default_cfg,
        do_ct_calcs=do_ct_calcs,
        collect_traces=collect_traces,
        model_Ct = model_Ct,
        model_BEM = model_BEM,
    )

    ct_seed_ens_df = reduce_ct_seed_ensemble(ct_seed_df)
    ct_phase_ens_df = reduce_ct_phase_ensemble(ct_phase_df)
    del u_cache
    return U, sdf, cdf, traces, ct_seed_ens_df, ct_phase_ens_df

if __name__ == "__main__":
    outdir = "psd_values_fast"
    os.makedirs(outdir, exist_ok=True)

    n_jobs = 1

    start = time.time()

    # You can set this True for CT-enabled run
    do_ct_calcs = True
    collect_traces = True

    if do_ct_calcs:
        cache_dir = Path("cache")
        cache_dir.mkdir(exist_ok=True, parents=True)
        cache_file = cache_dir / "lut.csv"
        lut_model = UnifiedMomentumLUT(
            cache_fn=cache_file,
            regenerate=False,
            LUT_Cts=np.linspace(-0.5,1.5,40),
            LUT_yaws=np.linspace(0.0,40.1,40),
        )

    default_cfg = AnalysisCfg(
        detrend=False,
        vel_method="savgol",
        sg_window=301,
        sg_poly=4,
        welch_nperseg=3000,
        welch_overlap_frac=0.5,
        do_fft_analysis=False,
        tstart=600,
        f1=1/30,
        f2=1,
        psd_plot_mode="mean",
        include_vel_in_plot=False,
        ct_cache_decimals = 3,
        save_phase_debug = True
    )
    default_cfg = replace(default_cfg, do_fft_analysis = False, phase_plot_mode = "cycles", tstart = 700, welch_nperseg = 6000) # testing for transients

    cases = fetch_data.get_cases()
    cases_f = cases[
        (cases["WaveHs"] == 5) &#> 1) &
        (cases["WaveTp"] == 8) &#> 4) &
        (cases["HWindSpeed"] == 10) #&
        # (cases["RandSeed1"] == 54)
    ]
    print(cases_f["RandSeed1"])

    if cases_f.empty:
        raise RuntimeError("No cases after filtering.")

    summary_cases_list = []
    ct_cases_list = []
    all_trace_payloads = []
    ct_seed_list = []
    ct_phase_list = []

    U_values = sorted(cases_f["HWindSpeed"].unique())
    tasks = [(U, cases_f[cases_f["HWindSpeed"] == U].copy()) for U in U_values]

    # conservative worker count for memory-heavy workloads
    print(f"Running {len(tasks)} U-slices with n_jobs={n_jobs}")

    # loky = robust process-based backend (default)
    results = Parallel(n_jobs=n_jobs, backend="loky", verbose=10)(
        delayed(process_one_u)(U, cases_u, default_cfg, do_ct_calcs, collect_traces)
        for U, cases_u in tasks
    )

    # unpack
    for U, sdf, cdf, trace_payload, ct_seed_df, ct_phase_df in results:
        print(f"Done U={U}: summary_rows={len(sdf)}, ct_rows={len(cdf)}")
        summary_cases_list.append(sdf)
        if do_ct_calcs and (cdf is not None) and (not cdf.empty):
            ct_cases_list.append(cdf)
            ct_seed_list.append(ct_seed_df)
            ct_phase_list.append(ct_phase_df)
        if collect_traces:
            all_trace_payloads.append(trace_payload)

    # ========================================================
    # Aggregate results and save as CSV for plotting
    # ========================================================
    summary_df = pd.concat(summary_cases_list, ignore_index=True)
    if do_ct_calcs:
        ct_df = pd.concat(ct_cases_list, ignore_index=True)
        ct_seed_df = pd.concat(ct_seed_list, ignore_index=True)
        ct_phase_df = pd.concat(ct_phase_list, ignore_index=True)
    
    # Save summary CSV for frequency/amplitude plots
    summary_df.to_csv(
        os.path.join(outdir, "condition_summary_stats_all_cases.csv"),
        index=False
    )
    print(f"Saved: {os.path.join(outdir, 'condition_summary_stats_all_cases.csv')}")
    print(f"  Shape: {summary_df.shape}")
    print(f"  Columns: {list(summary_df.columns)}")

    # Merge traces across workers
    if collect_traces:
        trace_merged = fetch_data.merge_trace_payloads(all_trace_payloads)

        if do_ct_calcs and default_cfg.save_phase_debug:
            phase_debug_file = os.path.join(outdir, "phase_debug_traces.pkl")
            with open(phase_debug_file, "wb") as f:
                pickle.dump(trace_merged, f)
            print(f"Saved phase debug traces: {phase_debug_file}")
            
    # --------
    # CT dataframe mapping and save
    # --------
    if do_ct_calcs:
        ct_df.to_csv(
            os.path.join(outdir, "ct_condition_summary_stats_all_cases.csv"),
            index=False
        )
        print(f"Saved: {os.path.join(outdir, 'ct_all_summary.csv')}")
        print(f"  Shape: {ct_df.shape}")
        print(f"  Columns: {list(ct_df.columns)}")

        ct_seed_df.to_csv(
            os.path.join(outdir, "ct_seed_summary.csv"),
            index=False
        )
        ct_phase_df.to_csv(
            os.path.join(outdir, "ct_phase_summary.csv"),
            index=False
        )
    
    # --------
    # Optional: Verify data for plotting
    # --------
    print(f"\n=== Data Summary ===")
    print(f"Wind speeds: {sorted(summary_df['HWindSpeed'].unique())}")
    print(f"Wave heights: {sorted(summary_df['WaveHs'].unique())}")
    print(f"Wave periods: {sorted(summary_df['WaveTp'].unique())}")
    print(f"Total rows: {len(summary_df)}")

    if collect_traces:

        # Plot one averaged PSD per sea-state
        plot_mode = default_cfg.psd_plot_mode  # "mean" or "seed"
        save_path = os.path.join(outdir, f"psd_{plot_mode}_by_seastate")
        plot_fast.plot_psd_by_seastate(
            trace_merged,
            outdir=os.path.join(outdir, f"psd_{plot_mode}_by_seastate"),
            mode=plot_mode,
            xlim=(0.05, 10.0),
            include_vel_in_plot = default_cfg.include_vel_in_plot

        )
        print(f"Saved PSD plots to: " + save_path)

        if do_ct_calcs and default_cfg.save_phase_debug:
            save_phase_debug_plots(
                trace_merged,
                outdir=os.path.join(outdir, "phase_debug_plots"),
                max_cases=72
            )
            save_phase_debug_plots_controller(
                trace_merged,
                outdir=os.path.join(outdir, "phase_debug_plots_controller"),
                max_cases=72,
                phase_plot_mode=default_cfg.phase_plot_mode,
                cycle_cmap=default_cfg.phase_cycle_cmap,
            )
    end = time.time()
    print(end - start)



