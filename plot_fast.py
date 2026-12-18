import matplotlib.pyplot as plt
import os
import numpy as np


def plot_psd_by_seastate(trace_payload, outdir, mode="mean", xlim=(1e-2, 10.0), include_vel_in_plot=False):
    os.makedirs(outdir, exist_ok=True)

    TITLE_SIZE = 30
    LABEL_SIZE = 24
    TICK_SIZE = 20
    LEGEND_SIZE = 18
    LINE_WIDTH = 2.8
    SAVE_DPI = 300
    FIGSIZE = (12, 4)

    plt.rcParams.update({
        "axes.titlesize": 30,
        "axes.labelsize": 24,
        "xtick.labelsize": 20,
        "ytick.labelsize": 18,
        "legend.fontsize": 2.8,
        "figure.dpi": 120,
    })

    for sea_key, d in trace_payload.items():
        psd_curves = d.get("psd", [])
        if len(psd_curves) == 0:
            continue

        U, Hs, Tp = sea_key

        if include_vel_in_plot:
            fig, (ax0, ax1) = plt.subplots(2, 1, figsize=FIGSIZE, sharex=False, dpi = SAVE_DPI)
        else:
            fig, ax1 = plt.subplots(1, 1, figsize=FIGSIZE, dpi = SAVE_DPI)
            ax0 = None

        # ---------- top panel: velocity (optional) ----------
        if include_vel_in_plot:
            vel_curves = d.get("savgol_vel", [])
            clean_vel = []
            for case_name, t, v in vel_curves:
                t = np.asarray(t, float); v = np.asarray(v, float)
                m = np.isfinite(t) & np.isfinite(v)
                if np.sum(m) >= 2:
                    clean_vel.append((case_name, t[m], v[m]))

            if mode == "seed":
                for case_name, t, v in clean_vel:
                    ax0.plot(t, v, lw=LINE_WIDTH, alpha=0.8, label=case_name)

            elif mode == "mean" and len(clean_vel) > 0:
                tmin = max(np.min(t) for _, t, _ in clean_vel)
                tmax = min(np.max(t) for _, t, _ in clean_vel)
                if tmax > tmin:
                    tg = np.linspace(tmin, tmax, 1500)
                    V = []
                    for _, t, v in clean_vel:
                        idx = np.argsort(t)
                        tu, iu = np.unique(t[idx], return_index=True)
                        vu = v[idx][iu]
                        if len(tu) >= 2:
                            V.append(np.interp(tg, tu, vu))
                    if len(V) > 0:
                        V = np.vstack(V)
                        vm = np.nanmean(V, axis=0)
                        vs = np.nanstd(V, axis=0, ddof=1) if V.shape[0] > 1 else np.zeros_like(vm)
                        ax0.plot(tg, vm, lw=LINE_WIDTH, label=f"Mean vel (n={V.shape[0]})")
                        ax0.fill_between(tg, vm - vs, vm + vs, alpha=0.25, label="±1 std")

            ax0.set_ylabel("Velocity [m/s]")
            # ax0.set_title(f"U={U}, Hs={Hs}, Tp={Tp}")
            ax0.grid(True, alpha=0.3)
            if mode == "seed" and len(clean_vel) <= 12 and len(clean_vel) > 0:
                ax0.legend(fontsize=LEGEND_SIZE, ncol=2)
            elif mode == "mean":
                ax0.legend()

        # ---------- bottom/only panel: PSD ----------
        clean_psd = []
        for case_name, f, p in psd_curves:
            f = np.asarray(f, float); p = np.asarray(p, float)
            m = np.isfinite(f) & np.isfinite(p) & (f > 0) & (p > 0)
            if np.sum(m) >= 2:
                clean_psd.append((case_name, f[m], p[m]))
        if not clean_psd:
            plt.close(fig)
            continue

        if mode == "seed":
            fmax_seen = 0.0
            for case_name, f, p in clean_psd:
                fmax_seen = max(fmax_seen, float(np.max(f)))
                ax1.plot(f, p, lw=1.0, alpha=0.8, label=case_name)
            n_used = len(clean_psd)

        elif mode == "mean":
            f0 = clean_psd[0][1]
            P = []
            for _, f, p in clean_psd:
                if len(f) == len(f0) and np.allclose(f, f0, atol=1e-12, rtol=0):
                    P.append(p)
            if len(P) == 0:
                plt.close(fig)
                continue
            P = np.vstack(P)
            pm = np.nanmean(P, axis=0)
            ps = np.nanstd(P, axis=0, ddof=1) if P.shape[0] > 1 else np.zeros_like(pm)
            ax1.plot(f0, pm, lw=2, label=f"Mean PSD (n={P.shape[0]})")
            ax1.fill_between(f0, np.maximum(pm - ps, 1e-16), pm + ps, alpha=0.25, label="±1 std")
            fmax_seen = float(np.max(f0))
            n_used = P.shape[0]
        else:
            plt.close(fig)
            raise ValueError("mode must be 'mean' or 'seed'")

        ax1.axvline(x = 1 / Tp, lw = LINE_WIDTH - 1.5, c = "k", linestyle = "--") 

        ax1.set_xscale("log")
        ax1.set_yscale("log")
        ax1.set_xlabel("Frequency [Hz]", size = LABEL_SIZE)
        ax1.set_ylabel("PSD [m²/Hz]", size = LABEL_SIZE)
        ax1.grid(True, which="both", alpha=0.3)

        xmin, xmax_req = xlim
        print(xmin)
        ax1.set_xlim(xmin, min(xmax_req, fmax_seen) if fmax_seen > xmin else xmax_req)

        # if mode == "seed" and n_used <= 12:
        #     ax1.legend(fontsize=7, ncol=2)
        # if mode == "mean":
        #     ax1.legend()
        ax1.tick_params(axis="both", which="major",
                   labelsize=TICK_SIZE)
        ax1.set_ylim(1e-7, 100)

        # if include_vel_in_plot:
        #     fig.suptitle(f"Velocity + PSD ({mode})", y=0.98)
        # else:
        #     ax1.set_title(f"PSD ({mode}) U={U}, Hs={Hs}, Tp={Tp}, n={n_used}")

        fig.tight_layout()
        fig.savefig(os.path.join(outdir, f"PSD_{mode}_U{U:.2f}_Hs{Hs:.2f}_Tp{Tp:.2f}.png"), dpi=170)
        plt.close(fig)

def plot_phase_debug_case(
    phase_debug, U_infty,
    series_to_plot=("CT", "CTp", "v"),
    show=True
):
    if phase_debug is None:
        raise ValueError("phase_debug is None")

    t = phase_debug["t"]
    v = phase_debug["v"]
    peak_idx = phase_debug["peak_idx"]
    cycles = phase_debug["accepted_cycles_idx_pairs"]
    series = phase_debug["series"]

    fig, axes = plt.subplots(3, 1, figsize=(12, 10), constrained_layout=True)

    # A) velocity + troughs
    ax = axes[0]
    ax.plot(t, v, lw=1.2, label="v")
    if len(peak_idx):
        ax.plot(t[peak_idx], v[peak_idx], "rv", ms=5, label="peaks")
    ax.set_title(f"{phase_debug.get('case_name','case')} | Velocity + detected peaks")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("v")
    ax.legend()

    # B) accepted cycle spans
    ax = axes[1]
    ax.plot(t, v, color="0.6", lw=1.0, label="v (background)")
    cmap = plt.get_cmap("tab10")
    for j, (i0, i1) in enumerate(cycles):
        c = cmap(j % 10)
        ax.axvspan(t[i0], t[i1], color=c, alpha=0.22, label=f"cycle {j}" if j < 10 else None)
        tm = 0.5 * (t[i0] + t[i1])
        ax.axvline(tm, color=c, lw=0.8, alpha=0.6)
    ax.set_title(f"Accepted cycles: {len(cycles)} | Texp={phase_debug.get('T_expected', np.nan):.3f}s")
    ax.set_xlabel("Time [s]")
    ax.set_ylabel("v")
    if len(cycles) <= 10:
        ax.legend(ncol=2, fontsize=8)

    # C) phase profiles (left axis)
    ax = axes[2]
    for name in series_to_plot:
        if name not in series:
            continue
        ph = np.asarray(series[name]["phase01"])
        mu = np.asarray(series[name]["mean"])
        sd = np.asarray(series[name]["std"])
        ax.plot(ph, mu, lw=2, label=f"{name} mean")
        ax.fill_between(ph, mu - sd, mu + sd, alpha=0.2, label=f"{name} ±1σ")

    # ---- right axis: velocity phase mean ± std ----
    # ---- right axis: non-dimensional velocity phase mean ± std ----
    axr = ax.twinx()
    if "v" in series:
        phv = np.asarray(series["v"]["phase01"], float)
        vmu = np.asarray(series["v"]["mean"], float)
        vsd = np.asarray(series["v"]["std"], float)

        if not np.isfinite(U_infty) or abs(U_infty) < 1e-12:
            raise ValueError(f"Invalid U_infty={U_infty} for non-dimensionalization.")

        urel_mu = 1.0 - (vmu / U_infty)
        urel_sd = np.abs(vsd / U_infty)

        axr.plot(phv, urel_mu, color="black", lw=2.2, ls="--", label=r"$\overline{U}_{rel}$ (right)")
        axr.fill_between(phv, urel_mu - urel_sd, urel_mu + urel_sd,
                         color="gray", alpha=0.20, label=r"$U_{rel}\pm1\sigma$ (right)")
        axr.set_ylabel(r"$U_{rel}=1-v/U_\infty$ [-]", color="black")
        axr.tick_params(axis="y", labelcolor="black")

    # v peak-phase scatter on right axis (also non-dimensionalized)
    peak_phases, peak_urel_vals, cols = [], [], []
    cmap = plt.get_cmap("tab10")
    for j, (i0, i1) in enumerate(cycles):
        if i1 <= i0 + 2:
            continue
        vseg = np.asarray(v[i0:i1+1], float)
        if np.all(~np.isfinite(vseg)):
            continue
        k = int(np.nanargmin(vseg))
        ph_tr = k / (len(vseg) - 1)
        vtr = float(np.nanmin(vseg))
        peak_phases.append(ph_tr)   # rename variable if you want
        peak_urel_vals.append(1.0 - vtr / U_infty)
        cols.append(cmap(j % 10))

    if len(peak_phases):
        axr.scatter(peak_phases, peak_urel_vals, c=cols, s=28, edgecolors="k",
                    linewidths=0.3, label=r"$U_{rel}$ peak per cycle")
        ax.axvline(0.5, color="k", ls="--", lw=1.0, alpha=0.6)

    # ax.set_xlim(0, 1)
    ax.set_title("Phase profiles (0..1)")
    ax.set_xlabel("Phase (0..1)")
    ax.set_ylabel("CT / CT' (left axis)")

    # combine legends from both axes
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = axr.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, ncol=2, fontsize=8, loc="best")

    ax.set_title("Phase profiles (0..1)")
    ax.set_xlabel("Phase (0..1)")
    ax.set_ylabel("Value")
    # ax.set_xlim(0, 1)
    ax.legend(ncol=2)

    if show:
        plt.show()

    return fig, axes

def save_phase_debug_plots(trace_payload, outdir, max_cases=30, series_to_plot=("CT", "CTp", "v")):
    os.makedirs(outdir, exist_ok=True)
    n_saved = 0

    for sea_key, d in trace_payload.items():
        dbg_list = d.get("phase_debug", [])
        if not dbg_list:
            continue

        U, Hs, Tp = sea_key
        for case_name, phase_debug in dbg_list:
            fig, _ = plot_phase_debug_case(
                phase_debug, U,
                series_to_plot=series_to_plot,
                show=False
            )
            fname = f"phase_debug_U{U:.2f}_Hs{Hs:.2f}_Tp{Tp:.2f}_{case_name}.png"
            fig.savefig(os.path.join(outdir, fname), dpi=170, bbox_inches="tight")
            plt.close(fig)

            n_saved += 1
            if n_saved >= max_cases:
                print(f"Saved {n_saved} phase debug plots to {outdir}")
                return

    print(f"Saved {n_saved} phase debug plots to {outdir}")

def plot_phase_debug_controller_case(
    phase_debug,
    U_infty,
    show=True,
    phase_plot_mode="mean",   # "mean" or "cycles"
    cycle_cmap="viridis"
):
    """
    Panels:
      1) CT + CT' method comparison (different colors)
      2) Fxh
      3) Velocity definitions (U_inf const, U_rel = U_inf - v, RtVAvgxh)
      4) TSR (left axis) + mean blade pitch in deg (right axis)
    """

    if phase_debug is None:
        raise ValueError("phase_debug is None")

    series = phase_debug.get("series", {})

    # # --- derive blade-mean pitch series so helper funcs can use it directly ---
    # if "bldp_mean" not in series:
    #     req = ["bldp1", "bldp2", "bldp3"]
    #     if all(k in series for k in req):
    #         b1m = np.asarray(series["bldp1"]["mean"], float)
    #         b2m = np.asarray(series["bldp2"]["mean"], float)
    #         b3m = np.asarray(series["bldp3"]["mean"], float)

    #         b1s = np.asarray(series["bldp1"]["std"], float)
    #         b2s = np.asarray(series["bldp2"]["std"], float)
    #         b3s = np.asarray(series["bldp3"]["std"], float)

    #         # mean in radians
    #         bmean_mu = (b1m + b2m + b3m) / 3.0
    #         # approx std of mean (assuming weak correlation)
    #         bmean_sd = np.sqrt((b1s**2 + b2s**2 + b3s**2) / 9.0)

    #         bmean_entry = {
    #             "phase01": np.asarray(series["bldp1"]["phase01"], float),
    #             "mean": bmean_mu,
    #             "std": bmean_sd,
    #         }

    #         # per-cycle mean, if available
    #         c1 = series["bldp1"].get("cycles", series["bldp1"].get("per_cycle", None))
    #         c2 = series["bldp2"].get("cycles", series["bldp2"].get("per_cycle", None))
    #         c3 = series["bldp3"].get("cycles", series["bldp3"].get("per_cycle", None))

    #         if (c1 is not None) and (c2 is not None) and (c3 is not None):
    #             c1 = np.asarray(c1, float); c2 = np.asarray(c2, float); c3 = np.asarray(c3, float)

    #             def _fix_shape(c, nph):
    #                 if c.ndim != 2:
    #                     return None
    #                 if c.shape[1] == nph:
    #                     return c
    #                 if c.shape[0] == nph:
    #                     return c.T
    #                 return None

    #             c1 = _fix_shape(c1, bmean_mu.size)
    #             c2 = _fix_shape(c2, bmean_mu.size)
    #             c3 = _fix_shape(c3, bmean_mu.size)

    #             if (c1 is not None) and (c2 is not None) and (c3 is not None):
    #                 ncyc = min(c1.shape[0], c2.shape[0], c3.shape[0])
    #                 cyc_mean = (c1[:ncyc, :] + c2[:ncyc, :] + c3[:ncyc, :]) / 3.0
    #                 bmean_entry["cycles"] = cyc_mean

    #         series["bldp_mean"] = bmean_entry

    # Required keys for new panels
    required_base = ["CT", "Fxh", "Urel", "RtVAvgxh", "tsr", "bldp_mean"]
    missing = [k for k in required_base if k not in series]
    if missing:
        raise ValueError(f"phase_debug['series'] missing keys: {missing}")

    # preferred CT' keys
    ctp_keys_pref = ["CTp_rtfld", "CTp_ctturb", "CTp_bem"]
    ctp_keys = [k for k in ctp_keys_pref if k in series]
    if len(ctp_keys) == 0 and "CTp" in series:
        ctp_keys = ["CTp"]

    ph = np.asarray(series["CT"]["phase01"], float)

    # ---------- consistent color map by method ----------
    method_colors = {
        "CT": "#111111",          # near-black
        "CTp_rtfld": "#1f77b4",   # blue
        "CTp_ctturb": "#ff7f0e",  # orange
        "CTp_bem": "#2ca02c",     # green
        "CTp": "#9467bd",         # legacy purple fallback
    }

    method_labels = {
        "CT": "CT (force/Uref proj)",
        "CTp_rtfld": "CT' from RtFldCt",
        "CTp_ctturb": "CT' from CT_turb",
        "CTp_bem": "CT' from BEM",
        "CTp": "CT' (legacy)",
    }

    vel_colors = {
        "U_const": "#000000",   # black
        "Urel": "#d62728",      # red
        "RtVAvgxh": "#1f77b4",  # blue
    }

    # --- helpers ---
    def _plot_mean_std(ax, key, lw=2.0, alpha=0.18, label=None, color=None):
        mu = np.asarray(series[key]["mean"], float)
        sd = np.asarray(series[key]["std"], float)
        c = color if color is not None else method_colors.get(key, None)
        lbl = label if label is not None else method_labels.get(key, key)
        ax.plot(ph, mu, lw=lw, label=lbl, color=c)
        ax.fill_between(ph, mu - sd, mu + sd, alpha=alpha, color=c)

    def _plot_cycles(ax, key, lw=1.0, alpha=0.35, label=None, color=None, mean_lw=2.6):
        cyc = series[key].get("cycles", series[key].get("per_cycle", None))
        mu = np.asarray(series[key]["mean"], float)
        c = color if color is not None else method_colors.get(key, None)
        lbl = label if label is not None else method_labels.get(key, key)

        if cyc is not None:
            cyc = np.asarray(cyc, float)
            if cyc.ndim == 2:
                if cyc.shape[1] == ph.size:
                    cyc2 = cyc
                elif cyc.shape[0] == ph.size:
                    cyc2 = cyc.T
                else:
                    cyc2 = None
                if cyc2 is not None:
                    for i in range(cyc2.shape[0]):
                        y = cyc2[i, :]
                        if np.all(~np.isfinite(y)):
                            continue
                        ax.plot(ph, y, lw=lw, color=c, alpha=alpha)

        ax.plot(ph, mu, lw=mean_lw, color=c, alpha=1.0, label=f"{lbl} mean")

    def _mean_series(key):
        return np.asarray(series[key]["mean"], float)

    def _std_series(key):
        return np.asarray(series[key]["std"], float)

    # Build U_inf constant phase series (from argument)
    U_const_mu = np.full_like(ph, float(U_infty), dtype=float)
    U_const_sd = np.zeros_like(ph, dtype=float)

    fig, axes = plt.subplots(4, 1, figsize=(11, 11), sharex=True, constrained_layout=True)

    # ---------- Panel 1: CT / CT' ----------
    ax = axes[0]
    if phase_plot_mode == "mean":
        _plot_mean_std(ax, "CT", lw=2.2, alpha=0.20)
        for k in ctp_keys:
            _plot_mean_std(ax, k, lw=2.0, alpha=0.16)
    elif phase_plot_mode == "cycles":
        _plot_cycles(ax, "CT")
        for k in ctp_keys:
            _plot_cycles(ax, k)
    else:
        raise ValueError("phase_plot_mode must be 'mean' or 'cycles'")

    ax.set_ylabel("CT / CT'")
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=2, fontsize=9)
    ax.set_title(f"Phase-binned CT, CT' ({phase_plot_mode})")

    # ---------- Panel 2: Fxh ----------
    ax = axes[1]
    fx_color = "#8c564b"
    if phase_plot_mode == "cycles":
        _plot_cycles(ax, "Fxh", lw=0.9, alpha=0.28, color=fx_color, label="Fxh", mean_lw=2.2)
    else:
        mu = _mean_series("Fxh")
        sd = _std_series("Fxh")
        ax.plot(ph, mu, lw=2.0, color=fx_color, label="Fxh")
        ax.fill_between(ph, mu - sd, mu + sd, alpha=0.18, color=fx_color)

    ax.set_ylabel("Fxh [N]")
    ax.grid(True, alpha=0.3)
    ax.legend(fontsize=9)
    ax.set_title("Phase-binned thrust force")

    # ---------- Panel 3: Velocity definitions ----------
    ax = axes[2]

    def _plot_vel_key(key, label):
        c = vel_colors[key]
        if phase_plot_mode == "cycles":
            # cycles only for keys that exist in series (U_const does not)
            if key in series:
                _plot_cycles(ax, key, lw=0.9, alpha=0.25, color=c, label=label, mean_lw=2.2)
            else:
                ax.plot(ph, U_const_mu, lw=2.2, color=c, label=f"{label} mean")
        else:
            if key in series:
                mu = _mean_series(key); sd = _std_series(key)
            else:
                mu = U_const_mu; sd = U_const_sd
            ax.plot(ph, mu, lw=2.0, color=c, label=label)
            ax.fill_between(ph, mu - sd, mu + sd, alpha=0.14, color=c)

    _plot_vel_key("U_const", "U∞ (run constant)")
    _plot_vel_key("Urel", "Urel = U∞ - v")
    _plot_vel_key("RtVAvgxh", "RtVAvgxh")

    ax.set_ylabel("Velocity [m/s]")
    ax.grid(True, alpha=0.3)
    ax.legend(ncol=3, fontsize=8)
    ax.set_title("Phase-binned velocity definitions")

    # ---------- Panel 4: TSR + blade pitch(mean) on twin axis ----------
    ax = axes[3]
    ax_r = ax.twinx()

    # TSR on left axis
    tsr_c = "#4d4d4d"
    if phase_plot_mode == "cycles":
        _plot_cycles(ax, "tsr", lw=0.9, alpha=0.25, color=tsr_c, label="tsr", mean_lw=2.2)
    else:
        tsr_mu = _mean_series("tsr")
        tsr_sd = _std_series("tsr")
        ax.plot(ph, tsr_mu, color=tsr_c, lw=2.0, label="tsr")
        ax.fill_between(ph, tsr_mu - tsr_sd, tsr_mu + tsr_sd, color=tsr_c, alpha=0.18)

    # right axis: blade-mean pitch (convert rad->deg only for plotting)
    p_c = "#d62728"

    # temporary degree-converted view for plotting with helper
    series["bldp_mean_deg"] = {
        "phase01": series["bldp_mean"]["phase01"],
        "mean": np.rad2deg(np.asarray(series["bldp_mean"]["mean"], float)),
        "std": np.rad2deg(np.asarray(series["bldp_mean"]["std"], float)),
    }
    if "cycles" in series["bldp_mean"]:
        series["bldp_mean_deg"]["cycles"] = np.rad2deg(np.asarray(series["bldp_mean"]["cycles"], float))

    if phase_plot_mode == "cycles":
        _plot_cycles(ax_r, "bldp_mean_deg", lw=0.9, alpha=0.22, color=p_c, label="Mean blade pitch", mean_lw=2.0)
    else:
        _plot_mean_std(ax_r, "bldp_mean_deg", lw=2.0, alpha=0.15, color=p_c, label="Mean blade pitch")


    # labels/legend
    ax.set_ylabel("TSR [-]", color=tsr_c)
    ax_r.set_ylabel("Mean blade pitch [deg]", color=p_c)
    ax.tick_params(axis='y', colors=tsr_c)
    ax_r.tick_params(axis='y', colors=p_c)

    ax.set_xlabel("Phase (0..1)")
    ax.grid(True, alpha=0.3)
    ax.set_title("Phase-binned TSR + mean blade pitch")

    # Combined legend for twin axis
    h1, l1 = ax.get_legend_handles_labels()
    h2, l2 = ax_r.get_legend_handles_labels()
    ax.legend(h1 + h2, l1 + l2, ncol=2, fontsize=9, loc="best")

    case_name = phase_debug.get("case_name", "case")
    U = phase_debug.get("HWindSpeed", np.nan)
    Hs = phase_debug.get("WaveHs", np.nan)
    Tp = phase_debug.get("WaveTp", np.nan)
    fig.suptitle(f"{case_name} | U={U}, Hs={Hs}, Tp={Tp}", y=1.02)

    if show:
        plt.show()

    return fig, axes

def save_phase_debug_plots_controller(
    trace_payload,
    outdir,
    max_cases=72,
    phase_plot_mode="mean",
    cycle_cmap="viridis",
):
    os.makedirs(outdir, exist_ok=True)
    n_saved = 0

    for sea_key, d in trace_payload.items():
        dbg_list = d.get("phase_debug", [])
        if not dbg_list:
            continue

        U, Hs, Tp = sea_key
        for case_name, phase_debug in dbg_list:
            fig, _ = plot_phase_debug_controller_case(
                phase_debug=phase_debug,
                U_infty=U,
                show=False,
                phase_plot_mode=phase_plot_mode,
                cycle_cmap=cycle_cmap,
            )
            fname = f"phase_ctrl_U{U:.2f}_Hs{Hs:.2f}_Tp{Tp:.2f}_{case_name}.png"
            fig.savefig(os.path.join(outdir, fname), dpi=170, bbox_inches="tight")
            plt.close(fig)

            n_saved += 1
            if n_saved >= max_cases:
                print(f"Saved {n_saved} controller phase debug plots to {outdir}")
                return

    print(f"Saved {n_saved} controller phase debug plots to {outdir}")
