import numpy as np
import pandas as pd

from MITRotor import BEM, IEA15MW
import fetch_data

# ----------------------------
# CT helpers
# ----------------------------
def compute_ct(Fxh, Uref, yaw, tilt, Uturb = None):
    """
    Force-based CT using inflow projected in rotor frame.
    All array inputs are time-series aligned.
    """
    Fxh = np.asarray(Fxh, dtype=float)
    yaw = np.asarray(yaw, dtype=float)
    tilt = np.asarray(tilt, dtype=float)
    if Uturb is None:
        Uturb = np.zeros_like(Fxh)
    else:
        Uturb = np.asarray(Uturb, dtype=float)

    Ueff = (Uref * np.cos(yaw) * np.cos(tilt)) - Uturb
    den = 0.5 * fetch_data.RHO * fetch_data.A * Ueff**2

    out = np.full_like(Fxh, np.nan, dtype=float)
    bad = (~np.isfinite(den)) | (np.abs(den) < fetch_data.EPS)
    good = ~bad
    out[good] = Fxh[good] / den[good]
    return out

def compute_umm_ct_prime(model_Ct, Ct, yaw, tilt):
    Ct = np.asarray(Ct, dtype=float)
    yaw = np.asarray(yaw, dtype=float)
    tilt = np.asarray(tilt, dtype=float)
    sol = model_Ct(Ct, yaw=yaw, tilt=tilt)
    return sol.Ctprime

def compute_bem_ct_prime(model_bem, blade_pitch, tsr, yaw, tilt):
    blade_pitch = np.asarray(blade_pitch, dtype=np.float64)
    tsr = np.asarray(tsr, dtype=np.float64)
    yaw = np.asarray(yaw, dtype=np.float64)
    tilt = np.asarray(tilt, dtype=np.float64)
    sol = model_bem(blade_pitch, tsr, yaw=yaw, tilt=tilt)
    return sol.Ctprime()

def eval_umm_ctprime_cached_array(cache, ct_arr, yaw_arr, tilt_arr, fn_compute_ctp):
    return fetch_data.eval_cached_array_generic(
        cache,
        arrays=(ct_arr, yaw_arr, tilt_arr),
        fn_compute=fn_compute_ctp,
        arg_names="ct_arr, yaw_arr, tilt_arr",
    )

def eval_bem_ctprime_cached_array(
        cache, blade_pitch_arr, tsr_arr, yaw_arr, tilt_arr,
        fn_compute_bem_ctp,
):
    return fetch_data.eval_cached_array_generic(
        cache,
        arrays=(blade_pitch_arr, tsr_arr, yaw_arr, tilt_arr),
        fn_compute=fn_compute_bem_ctp,
        arg_names="blade_pitch_arr, tsr_arr, yaw_arr, tilt_arr",
    )

def analyze_ct_ctprime_for_seed(
    *,
    case_name,
    t, v, ct, ctp,
    f_est, U, Hs, Tp,
    n_bins=10,
    min_cycles_for_phase=8,
    min_excursion_std=0.6,
    period_tol_frac=0.25,
    trough_midpoint_tol_frac=0.2,
    aux_series=None,
    return_phase_debug=False,
):
    ct = np.asarray(ct, dtype=float)
    ctp = np.asarray(ctp, dtype=float)
    t = np.asarray(t, dtype=float)
    v = np.asarray(v, dtype=float)

    aux_series = aux_series or {}

    good = np.isfinite(t) & np.isfinite(v) & np.isfinite(ct) & np.isfinite(ctp)
    for _, arr in aux_series.items():
        a = np.asarray(arr, dtype=float)
        good &= np.isfinite(a)

    t0, v0, ct0, ctp0 = t[good], v[good], ct[good], ctp[good]
    aux0 = {k: np.asarray(arr, dtype=float)[good] for k, arr in aux_series.items()}

    seed_row = {
        "case_name": case_name,
        "HWindSpeed": U,
        "WaveHs": Hs,
        "WaveTp": Tp,
        "n_samples": int(np.sum(good)),
        "f_est": f_est,
        "n_cycles_found": 0,
        "n_cycles_kept": 0,
        "phase_ok": False,
        "phase_bins": n_bins,
    }

    phase_debug = None

    if len(t0) < 5:
        seed_row.update(fetch_data.seed_variability_metrics(np.array([np.nan]), "CT"))
        seed_row.update(fetch_data.seed_variability_metrics(np.array([np.nan]), "CTp"))
        seed_row["cv_ratio_CTp_over_CT"] = np.nan
        seed_row["cv_diff_CT_minus_CTp"] = np.nan
        return seed_row, [], phase_debug

    m_ct = fetch_data.seed_variability_metrics(ct0, "CT")
    m_ctp = fetch_data.seed_variability_metrics(ctp0, "CTp")
    ct_cv = m_ct["CT_cv"]
    ctp_cv = m_ctp["CTp_cv"]

    seed_row.update(m_ct)
    seed_row.update(m_ctp)
    seed_row["cv_ratio_CTp_over_CT"] = (ctp_cv / ct_cv) if (np.isfinite(ct_cv) and abs(ct_cv) > fetch_data.EPS) else np.nan
    seed_row["cv_diff_CT_minus_CTp"] = (ct_cv - ctp_cv) if (np.isfinite(ct_cv) and np.isfinite(ctp_cv)) else np.nan

    cycles, peak_idx, Texp = fetch_data.detect_peak_cycles_from_v(
        t0, v0, f_est=f_est,
        min_excursion_std=min_excursion_std,
        period_tol_frac=period_tol_frac,
        trough_midpoint_tol_frac=trough_midpoint_tol_frac,
    )
    seed_row["n_cycles_found"] = max(0, len(peak_idx) - 1)
    seed_row["n_cycles_kept"] = len(cycles)
    seed_row["T_expected"] = Texp

    # cache of computed phase profiles to avoid recomputation
    # value is always 5-tuple: (centers, mean, std, ncy, cyc_mat_or_None)
    phase_profile_cache = {}
    y_map = {"CT": ct0, "CTp": ctp0, **aux0}
    if return_phase_debug:
        phase_debug = fetch_data.make_phase_debug_payload_for_seed(
            phase_profile_cache, y_map, case_name,
            U, Hs, Tp, f_est, Texp, t0, v0,
            peak_idx, cycles, n_bins,
        )

    if len(cycles) < int(min_cycles_for_phase):
        seed_row["phase_ok"] = False
        return seed_row, [], phase_debug
    seed_row["phase_ok"] = True

    # Reuses cached CT/CTp if already computed in debug block (no recompute)
    centers, ct_phase_mean, ct_phase_std, ncy_ct, _ = fetch_data._get_phase_profile(phase_profile_cache, t0, cycles, n_bins, "CT", ct0, need_cycles_matrix=False)
    _, ctp_phase_mean, ctp_phase_std, ncy_ctp, _ = fetch_data._get_phase_profile(phase_profile_cache, t0, cycles, n_bins, "CTp", ctp0, need_cycles_matrix=False)

    ncy_ct_bins = fetch_data._as_bin_counts(ncy_ct, n_bins)
    ncy_ctp_bins = fetch_data._as_bin_counts(ncy_ctp, n_bins)
    ncy_used_bins = np.minimum(ncy_ct_bins, ncy_ctp_bins)

    # Optional summaries of per-bin support:
    seed_row["phase_n_cycles_min_bin"] = int(np.min(ncy_used_bins)) if ncy_used_bins.size else 0
    seed_row["phase_n_cycles_max_bin"] = int(np.max(ncy_used_bins)) if ncy_used_bins.size else 0

    ct_mu = np.nanmean(ct_phase_mean)
    ctp_mu = np.nanmean(ctp_phase_mean)

    seed_row["CT_phase_moddepth"] = ((np.nanmax(ct_phase_mean) - np.nanmin(ct_phase_mean)) / abs(ct_mu)
                                     if np.isfinite(ct_mu) and abs(ct_mu) > fetch_data.EPS else np.nan)
    seed_row["CTp_phase_moddepth"] = ((np.nanmax(ctp_phase_mean) - np.nanmin(ctp_phase_mean)) / abs(ctp_mu)
                                      if np.isfinite(ctp_mu) and abs(ctp_mu) > fetch_data.EPS else np.nan)
    seed_row["phase_moddepth_ratio_CTp_over_CT"] = (
        seed_row["CTp_phase_moddepth"] / seed_row["CT_phase_moddepth"]
        if np.isfinite(seed_row["CT_phase_moddepth"]) and abs(seed_row["CT_phase_moddepth"]) > fetch_data.EPS
        else np.nan
    )

    phase_rows = []
    for i, ph in enumerate(centers):
        phase_rows.append({
            "case_name": case_name,
            "HWindSpeed": U,
            "WaveHs": Hs,
            "WaveTp": Tp,
            "phase01": float(ph),
            "phase_bin": int(i),
            "n_cycles_used": int(ncy_used_bins[i]),
            "CT_phase_mean": float(ct_phase_mean[i]) if np.isfinite(ct_phase_mean[i]) else np.nan,
            "CT_phase_std": float(ct_phase_std[i]) if np.isfinite(ct_phase_std[i]) else np.nan,
            "CTp_phase_mean": float(ctp_phase_mean[i]) if np.isfinite(ctp_phase_mean[i]) else np.nan,
            "CTp_phase_std": float(ctp_phase_std[i]) if np.isfinite(ctp_phase_std[i]) else np.nan,
        })

    return seed_row, phase_rows, phase_debug

def reduce_ct_seed_ensemble(ct_seed_df):
    """
    Ensemble summary over per-seed CT/CT' variability metrics.
    One row per (HWindSpeed, WaveHs, WaveTp).
    """
    if ct_seed_df is None or len(ct_seed_df) == 0:
        return pd.DataFrame()

    grp = ["HWindSpeed", "WaveHs", "WaveTp"]

    cols_mean = [
        "CT_cv", "CTp_cv",
        "cv_ratio_CTp_over_CT", "cv_diff_CT_minus_CTp",
        "CT_pct_p95_p5", "CTp_pct_p95_p5",
        "CT_phase_moddepth", "CTp_phase_moddepth",
        "phase_moddepth_ratio_CTp_over_CT",
    ]
    cols_mean = [c for c in cols_mean if c in ct_seed_df.columns]

    agg = {c: ["mean", "std"] for c in cols_mean}
    agg.update({
        "case_name": "nunique",
        "phase_ok": "sum",
    })

    out = ct_seed_df.groupby(grp).agg(agg)
    out.columns = ["_".join([a for a in col if a]).rstrip("_") for col in out.columns.to_flat_index()]
    out = out.reset_index().rename(columns={
        "case_name_nunique": "n_seeds",
        "phase_ok_sum": "n_seeds_phase_ok",
    })
    return out

def reduce_ct_phase_ensemble(ct_phase_df):
    """
    Reduce per-seed phase rows into ensemble phase stats per sea state.

    Input expected columns:
      - case_name
      - HWindSpeed, WaveHs, WaveTp
      - phase01, phase_bin
      - CT_phase_mean, CT_phase_std
      - CTp_phase_mean, CTp_phase_std
      - n_cycles_used

    Returns
    -------
    phase_ens_df : pd.DataFrame
      One row per (HWindSpeed, WaveHs, WaveTp, phase01, phase_bin), with:
        - number of seeds contributing
        - ensemble mean/std for CT and CT'
        - optional constancy indicators at each phase bin
    """
    if ct_phase_df is None or len(ct_phase_df) == 0:
        return pd.DataFrame(columns=[
            "HWindSpeed", "WaveHs", "WaveTp", "phase01", "phase_bin",
            "n_seeds_phase",
            "CT_phase_ens_mean", "CT_phase_ens_std",
            "CTp_phase_ens_mean", "CTp_phase_ens_std",
            "CTp_minus_CT_phase_ens_mean", "CTp_minus_CT_phase_ens_std",
            "n_cycles_used_mean", "n_cycles_used_min", "n_cycles_used_max",
        ])

    req = [
        "HWindSpeed", "WaveHs", "WaveTp", "phase01", "phase_bin",
        "case_name", "CT_phase_mean", "CTp_phase_mean", "n_cycles_used"
    ]
    missing = [c for c in req if c not in ct_phase_df.columns]
    if missing:
        raise ValueError(f"ct_phase_df missing required columns: {missing}")

    df = ct_phase_df.copy()

    # paired difference per seed/bin (helps compare shape differences directly)
    df["CTp_minus_CT_phase"] = df["CTp_phase_mean"] - df["CT_phase_mean"]

    grp_cols = ["HWindSpeed", "WaveHs", "WaveTp", "phase01", "phase_bin"]

    def _nanstd(x):
        x = np.asarray(x, dtype=float)
        return np.nanstd(x)

    out = (
        df.groupby(grp_cols, dropna=False)
          .agg(
              n_seeds_phase=("case_name", lambda x: x.nunique()),
              CT_phase_ens_mean=("CT_phase_mean", "mean"),
              CT_phase_ens_std=("CT_phase_mean", _nanstd),
              CTp_phase_ens_mean=("CTp_phase_mean", "mean"),
              CTp_phase_ens_std=("CTp_phase_mean", _nanstd),
              CTp_minus_CT_phase_ens_mean=("CTp_minus_CT_phase", "mean"),
              CTp_minus_CT_phase_ens_std=("CTp_minus_CT_phase", _nanstd),
              n_cycles_used_mean=("n_cycles_used", "mean"),
              n_cycles_used_min=("n_cycles_used", "min"),
              n_cycles_used_max=("n_cycles_used", "max"),
          )
          .reset_index()
          .sort_values(["HWindSpeed", "WaveHs", "WaveTp", "phase_bin"])
    )
    return out