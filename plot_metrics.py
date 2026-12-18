import numpy as np
import pandas as pd
import seaborn as sns
import matplotlib.pyplot as plt
import matplotlib as mpl
from matplotlib.lines import Line2D
import matplotlib.ticker as mticker
import os

import fetch_data

# ============================================================
# Config
# ============================================================
outdir = "psd_values_fast"
CSV_PATH = os.path.join(outdir, 'condition_summary_stats_all_cases.csv')
CT_CSV_PATH = os.path.join(outdir, 'ct_condition_summary_stats_all_cases.csv')

CT_PHASE_CSV_PATH = os.path.join(outdir, "ct_phase_summary.csv")
CT_SEED_CSV_PATH  = os.path.join(outdir, "ct_seed_summary.csv")

TP_VALUES = [6, 8, 10, 12]
HS_VALUES = [2, 3, 5]

NON_DIM = True   
ATOL = 1e-6

sns.set_theme(style="whitegrid", context="talk")


# ============================================================
# Helpers: Data prep
# ============================================================
def filter_by_tp_hs(df, tp_values, hs_values, atol=1e-6):
    """Robustly filter dataframe to requested Tp and Hs values."""
    tp_arr = np.asarray(tp_values, dtype=float)
    hs_arr = np.asarray(hs_values, dtype=float)

    tp_mask = np.isclose(df["WaveTp"].to_numpy()[:, None], tp_arr[None, :], atol=atol).any(axis=1)
    hs_mask = np.isclose(df["WaveHs"].to_numpy()[:, None], hs_arr[None, :], atol=atol).any(axis=1)
    ws_mask = df["HWindSpeed"] > 4

    return df.loc[tp_mask & hs_mask & ws_mask].copy()


def build_long_metric_df(df, mapping, value_col_name, std_col_name, group_col_name):
    """
    Build a long-format dataframe from a mapping:
      mapping = {
        "LabelA": ("value_col_A", "std_col_A"),
        "LabelB": ("value_col_B", "std_col_B"),
      }
    """
    base_cols = ["HWindSpeed", "WaveHs", "WaveTp"]
    parts = []

    for label, (val_col, std_col) in mapping.items():
        tmp = df[base_cols + [val_col, std_col]].copy()
        tmp = tmp.rename(columns={val_col: value_col_name, std_col: std_col_name})
        tmp[group_col_name] = label
        parts.append(tmp)

    out = pd.concat(parts, ignore_index=True)
    out = out.dropna(subset=[value_col_name]).copy()
    out[std_col_name] = out[std_col_name].fillna(0.0)
    return out


def prepare_metric_for_plot(
    data,
    value_col,
    std_col,
    metric_type,   # "frequency" or "amplitude"
    nondim=False,
    u_col="HWindSpeed",
):
    """
    Returns:
      out_df with y_plot and ystd_plot
      y_col_name, ystd_col_name, ylabel
    """
    out = data.copy()
    out["y_plot"] = out[value_col].astype(float)
    out["ystd_plot"] = out[std_col].astype(float)

    if not nondim:
        if metric_type == "frequency":
            ylabel = "Welch WF Frequency [Hz]"
        elif metric_type == "amplitude":
            ylabel = "Surge velocity amplitude [m/s]"
        else:
            raise ValueError("metric_type must be 'frequency' or 'amplitude'")
        return out, "y_plot", "ystd_plot", ylabel

    # Non-dimensional scaling
    U = out[u_col].astype(float).to_numpy()
    U_safe = np.where(np.abs(U) > 1e-12, U, np.nan)  # avoid divide-by-zero

    if metric_type == "frequency":
        # f_non_dim = f * D / U
        scale = fetch_data.D / U_safe
        ylabel = "Non-dimensional frequency, $fD/U_\infty$ [-]"
    elif metric_type == "amplitude":
        # A_non_dim = A_v / U
        scale = 1.0 / U_safe
        ylabel = "Non-dimensional amplitude, $A_v/U_\infty$ [-]"
    else:
        raise ValueError("metric_type must be 'frequency' or 'amplitude'")

    out["y_plot"] = out["y_plot"].to_numpy() * scale
    out["ystd_plot"] = out["ystd_plot"].to_numpy() * np.abs(scale)  # std scales same way

    out = out.replace([np.inf, -np.inf], np.nan).dropna(subset=["y_plot"]).copy()
    return out, "y_plot", "ystd_plot", ylabel


def add_centered_offsets(df, x_col, group_col, group_order=None, half_width=0.15, out_col="x_plot"):
    """Offset x-position by category to avoid overlap."""
    out = df.copy()

    if group_order is None:
        group_order = list(out[group_col].dropna().unique())

    if len(group_order) <= 1:
        offsets = {group_order[0]: 0.0} if len(group_order) == 1 else {}
    else:
        vals = np.linspace(-half_width, half_width, len(group_order))
        offsets = {k: v for k, v in zip(group_order, vals)}

    out[out_col] = out[x_col] + out[group_col].map(offsets)
    return out, offsets


def draw_errorbars(ax, data, x_col, y_col, yerr_col, color_fn, lw=1.2, capsize=2.5, alpha=0.9):
    """Draw row-wise y-error bars."""
    if data.empty:
        return

    mask = np.isfinite(data[yerr_col].to_numpy()) & (data[yerr_col].to_numpy() > 0)
    for _, r in data.loc[mask].iterrows():
        ax.errorbar(
            r[x_col], r[y_col],
            yerr=r[yerr_col],
            fmt="none",
            ecolor=color_fn(r),
            elinewidth=lw,
            capsize=capsize,
            alpha=alpha
        )


# ============================================================
# Plot layout A: 3x4 grid (rows=Hs, cols=Tp), x=HWindSpeed
# ============================================================

def plot_grid_hs_tp(
    data,
    tp_values,
    hs_values,
    group_col,
    y_col,
    ystd_col,
    ylabel,
    outfile,
    title,
    markers=None,
    x_col="HWindSpeed",
    x_offset=0.15,
    atol=1e-6,
    add_tp_reference_line=False,
    group_order=None,         
    palette=None,            
    log_scale=False,
    hline=None,  
):
    if group_order is None:
        group_order = list(data[group_col].dropna().unique())

    plot_df, _ = add_centered_offsets(
        data,
        x_col=x_col,
        group_col=group_col,
        group_order=group_order,
        half_width=x_offset,
        out_col="x_plot"
    )

    if palette is None:
        palette = dict(zip(group_order, sns.color_palette("Set2", n_colors=len(group_order))))

    g = sns.FacetGrid(
        plot_df,
        row="WaveHs",
        col="WaveTp",
        row_order=hs_values,
        col_order=tp_values,
        margin_titles=True,
        sharex=True,
        sharey=True,
        height=2.9,
        aspect=1.15,
        despine=False,
    )

    for hs in hs_values:
        for tp in tp_values:
            ax = g.axes_dict[(hs, tp)]
            sub = plot_df[
                np.isclose(plot_df["WaveHs"], hs, atol=atol) &
                np.isclose(plot_df["WaveTp"], tp, atol=atol)
            ].copy()

            if sub.empty:
                ax.set_visible(False)
                continue

            sns.scatterplot(
                data=sub,
                x="x_plot",
                y=y_col,
                hue=group_col,
                style=group_col,
                hue_order=group_order,
                style_order=group_order,
                palette=palette,
                markers=markers,
                s=105,
                alpha=0.85,
                linewidth=0.8,
                legend=False,
                ax=ax
            )
            if ystd_col is not None:
                draw_errorbars(
                    ax=ax,
                    data=sub,
                    x_col="x_plot",
                    y_col=y_col,
                    yerr_col=ystd_col,
                    color_fn=lambda r: palette[r[group_col]],
                )

            # Optional horizontal reference: 1/Tp
            if add_tp_reference_line:
                ax.axhline(1.0 / tp, ls="--", c="crimson", lw=1.1, alpha=0.85)

            if hline is not None and np.isfinite(hline):
                ax.axhline(hline, ls="--", c="0.35", lw=1.1, alpha=0.8)

            if log_scale:
                ax.set_yscale('log', base=10)
                

            ax.tick_params(axis="x", rotation=45)
            ax.grid(alpha=0.25)

    for i, ax in enumerate(g.axes.flat):
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=5))

        if log_scale:
            ax.set_yscale("log")
            ax.tick_params(axis="y", which="minor", length=3)


    # one label for whole figure
    fig = g.figure
    fig.supxlabel("HWindSpeed [m/s]")   # or "Tp [s]" in your second layout
    fig.supylabel(ylabel)
    g.set_titles(row_template="$H_S = {row_name}$ [m]", col_template="$T_P = {col_name}$ [s]")

    # custom legend
    legend_handles = []
    for name in group_order:
        mk = markers.get(name, "o") if markers else "o"
        legend_handles.append(
            Line2D(
                [0], [0],
                marker=mk, linestyle="",
                markerfacecolor=palette[name],
                markeredgecolor="black",
                markersize=12,
                label=name
            )
        )

    fig = g.figure
    fig.legend(
        handles=legend_handles,
        title="",
        loc="upper center",
        bbox_to_anchor=(0.5, 0.975),
        frameon=False,
        ncols = 3
    )
    fig.suptitle(title, y=1.02, fontsize=20)
    fig.tight_layout(rect=[0, 0, 0.9, 1])
    fig.savefig(outfile, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {outfile}")

def plot_ct_grid_3x2_hs_source(
    data,
    hs_values,
    value_col="CTValue",
    std_col="CTStd",
    source_col="Source",
    outfile="ct_metrics_grid_3x2.png",
    title="$C_T$ and $C_T'$ vs Wind Speed",
    atol=1e-6,
    rtfld_ref_by_hs=None,  # dict: {Hs: mean RtFldCt}
):
    # Keep only CT and CT'
    source_order = ["$C_T$", "$C_T'$"]
    plot_df = data[data[source_col].isin(source_order)].copy()

    # small x-offset by Tp to reduce overlap at same U
    tp_order = sorted(plot_df["WaveTp"].dropna().unique())
    if len(tp_order) > 1:
        tp_offsets = np.linspace(-0.12, 0.12, len(tp_order))
        tp_offset_map = dict(zip(tp_order, tp_offsets))
    else:
        tp_offset_map = {tp_order[0]: 0.0} if len(tp_order) == 1 else {}

    plot_df["x_plot"] = plot_df["HWindSpeed"] + plot_df["WaveTp"].map(tp_offset_map).fillna(0.0)

    # Style/color for CT vs CT'
    palette = {"$C_T$": "C0", "$C_T'$": "C1"}
    markers = {"$C_T$": "o", "$C_T'$": "s"}

    g = sns.FacetGrid(
        plot_df,
        row="WaveHs",
        col=source_col,
        row_order=hs_values,
        col_order=source_order,
        sharex=True,
        sharey=True,
        margin_titles=True,
        height=3.2,
        aspect=1.25,
        despine=False,
    )

    for hs in hs_values:
        for src in source_order:
            ax = g.axes_dict[(hs, src)]
            sub = plot_df[
                np.isclose(plot_df["WaveHs"], hs, atol=atol) &
                (plot_df[source_col] == src)
            ].copy()

            if sub.empty:
                ax.set_visible(False)
                continue

            sns.scatterplot(
                data=sub,
                x="x_plot",
                y=value_col,
                hue=source_col,
                style=source_col,
                hue_order=source_order,
                style_order=source_order,
                palette=palette,
                markers=markers,
                s=120,
                alpha=0.9,
                linewidth=0.8,
                legend=False,
                ax=ax
            )

            # Error bars
            if std_col is not None:
                m = np.isfinite(sub[std_col].to_numpy()) & (sub[std_col].to_numpy() > 0)
                for _, r in sub.loc[m].iterrows():
                    ax.errorbar(
                        r["x_plot"], r[value_col],
                        yerr=r[std_col],
                        fmt="none",
                        ecolor=palette[src],
                        elinewidth=1.3,
                        capsize=2.5,
                        alpha=0.9
                    )

            # RtFldCt reference line for this Hs (mean over U,Tp)
            if rtfld_ref_by_hs is not None:
                yref = rtfld_ref_by_hs.get(hs, np.nan)
                if np.isfinite(yref):
                    ax.axhline(yref, ls="--", lw=1.2, color="0.35", alpha=0.6)

            ax.grid(alpha=0.25)
            ax.tick_params(axis="x", rotation=45)

    for ax in g.axes.flat:
        ax.set_xlabel("")
        ax.set_ylabel("")
        ax.xaxis.set_major_locator(mticker.MaxNLocator(nbins=5))
        ax.yaxis.set_major_locator(mticker.MaxNLocator(nbins=5))

    g.set_titles(row_template="$H_S = {row_name}$ [m]", col_template="{col_name}")

    fig = g.figure
    fig.supxlabel("HWindSpeed [m/s]")
    fig.supylabel("Coefficient [-]")

    # Legend
    handles = [
        Line2D([0], [0], marker=markers[s], linestyle="", markerfacecolor=palette[s],
               markeredgecolor="black", markersize=10, label=s)
        for s in source_order
    ]
    handles.append(
        Line2D([0], [0], linestyle="--", color="0.35", lw=1.2, label="RtFldCt mean (by $H_S$)")
    )

    fig.legend(handles=handles, loc="upper center", bbox_to_anchor=(0.5, 0.98), ncol=3, frameon=False)

    fig.suptitle(title, y=1.03, fontsize=18)
    fig.tight_layout(rect=[0, 0, 1, 0.96])
    fig.savefig(outfile, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {outfile}")

def add_phase_relative_metrics(df, eps=1e-12):
    """
    Adds:
      CTp_over_CT_phase_mean/std
      CTp_rel_change_pct_phase_mean/std
    Std is first-order propagated from CT and CT' std (independence assumption).
    """
    out = df.copy()

    ct   = pd.to_numeric(out["CT_phase_ens_mean"], errors="coerce").to_numpy(dtype=float)
    ctp  = pd.to_numeric(out["CTp_phase_ens_mean"], errors="coerce").to_numpy(dtype=float)
    sct  = pd.to_numeric(out["CT_phase_ens_std"], errors="coerce").to_numpy(dtype=float)
    sctp = pd.to_numeric(out["CTp_phase_ens_std"], errors="coerce").to_numpy(dtype=float)

    ct_safe  = np.where(np.abs(ct) > eps, ct, np.nan)
    ctp_safe = np.where(np.abs(ctp) > eps, ctp, np.nan)

    ratio = ctp / ct_safe
    pct   = 100.0 * (ratio - 1.0)

    ratio_std = np.abs(ratio) * np.sqrt((sctp / ctp_safe)**2 + (sct / ct_safe)**2)
    pct_std   = 100.0 * ratio_std

    out["CTp_over_CT_phase_mean"] = ratio
    out["CTp_over_CT_phase_std"]  = ratio_std
    out["CTp_rel_change_pct_phase_mean"] = pct
    out["CTp_rel_change_pct_phase_std"]  = pct_std

    return out.replace([np.inf, -np.inf], np.nan)


def plot_phase_grid_by_ws(
    data,
    tp_values,
    hs_values,
    y_col,
    ystd_col,
    outfile,
    title,
    ylabel,
    atol=1e-6,
    show_std_band=True,
    std_mode="std",       # "std" or "sem"
    n_col="n_seeds_phase",
    hline=None,
    cmap_name="viridis",
):
    d = data.copy()
    d["phase01"] = pd.to_numeric(d["phase01"], errors="coerce")
    d[y_col] = pd.to_numeric(d[y_col], errors="coerce")
    if ystd_col is not None and ystd_col in d.columns:
        d[ystd_col] = pd.to_numeric(d[ystd_col], errors="coerce").fillna(0.0)

    d = d.dropna(subset=["HWindSpeed", "WaveHs", "WaveTp", "phase01", y_col]).copy()
    ws_order = sorted(d["HWindSpeed"].dropna().unique())

    # Continuous color mapping for wind speed
    wmin, wmax = float(np.min(ws_order)), float(np.max(ws_order))
    if np.isclose(wmin, wmax):  # edge case: only one wind speed
        wmin, wmax = wmin - 0.5, wmax + 0.5
    norm = mpl.colors.Normalize(vmin=wmin, vmax=wmax)
    cmap = mpl.cm.get_cmap(cmap_name)

    g = sns.FacetGrid(
        d,
        row="WaveHs",
        col="WaveTp",
        row_order=hs_values,
        col_order=tp_values,
        margin_titles=True,
        sharex=True,
        sharey=True,
        height=2.9,
        aspect=1.15,
        despine=False,
    )

    for hs in hs_values:
        for tp in tp_values:
            ax = g.axes_dict[(hs, tp)]
            sub = d[
                np.isclose(d["WaveHs"], hs, atol=atol) &
                np.isclose(d["WaveTp"], tp, atol=atol)
            ].copy()

            if sub.empty:
                ax.set_visible(False)
                continue

            for ws in ws_order:
                cur = sub[np.isclose(sub["HWindSpeed"], ws, atol=atol)].sort_values("phase01")
                if cur.empty:
                    continue

                x = cur["phase01"].to_numpy(dtype=float)
                y = cur[y_col].to_numpy(dtype=float)
                m = np.isfinite(x) & np.isfinite(y)
                if not m.any():
                    continue

                color = cmap(norm(ws))
                ax.plot(x[m], y[m], color=color, lw=1.8, marker="o", ms=3.5, alpha=0.95)

                if show_std_band and (ystd_col is not None) and (ystd_col in cur.columns):
                    s = cur[ystd_col].to_numpy(dtype=float)
                    if std_mode == "sem" and (n_col in cur.columns):
                        n = np.maximum(pd.to_numeric(cur[n_col], errors="coerce").to_numpy(dtype=float), 1.0)
                        s = s / np.sqrt(n)

                    mb = m & np.isfinite(s)
                    if mb.any():
                        ax.fill_between(
                            x[mb], (y - s)[mb], (y + s)[mb],
                            color=color, alpha=0.15, linewidth=0
                        )

            if hline is not None and np.isfinite(hline):
                ax.axhline(hline, ls="--", c="0.35", lw=1.1, alpha=0.8)

            ax.set_xlim(-0.01, 1.01)
            ax.xaxis.set_major_locator(mticker.MultipleLocator(0.25))
            ax.grid(alpha=0.25)
            ax.tick_params(axis="x", rotation=45)

    for ax in g.axes.flat:
        ax.set_xlabel("")
        ax.set_ylabel("")

    g.set_titles(row_template="$H_S = {row_name}$ [m]", col_template="$T_P = {col_name}$ [s]")

    fig = g.figure
    fig.supxlabel("Wave phase, $\\phi$ [-]")
    fig.supylabel(ylabel)
    fig.suptitle(title, y=1.03, fontsize=18)

    # leave room on right for colorbar
    fig.tight_layout(rect=[0, 0, 0.90, 0.95])

    # One shared colorbar for wind speed
    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cax = fig.add_axes([0.915, 0.18, 0.02, 0.68])  # [left, bottom, width, height]
    cbar = fig.colorbar(sm, cax=cax)
    cbar.set_label("$U_\\infty$ [m/s]")

    # Optional: snap ticks to discrete wind speeds if not too many
    if len(ws_order) <= 8:
        cbar.set_ticks(ws_order)

    fig.savefig(outfile, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {outfile}")

def add_phase_relative_metrics(df, eps=1e-12):
    """
    Adds CTp_over_CT_phase_mean/std from phase means/stds.
    Std uses first-order propagation (independence assumption).
    """
    out = df.copy()

    ct   = pd.to_numeric(out["CT_phase_ens_mean"], errors="coerce").to_numpy(dtype=float)
    ctp  = pd.to_numeric(out["CTp_phase_ens_mean"], errors="coerce").to_numpy(dtype=float)
    sct  = pd.to_numeric(out["CT_phase_ens_std"], errors="coerce").to_numpy(dtype=float)
    sctp = pd.to_numeric(out["CTp_phase_ens_std"], errors="coerce").to_numpy(dtype=float)

    ct_safe  = np.where(np.abs(ct) > eps, ct, np.nan)
    ctp_safe = np.where(np.abs(ctp) > eps, ctp, np.nan)

    ratio = ctp / ct_safe
    ratio_std = np.abs(ratio) * np.sqrt((sctp / ctp_safe) ** 2 + (sct / ct_safe) ** 2)

    out["CTp_over_CT_phase_mean"] = ratio
    out["CTp_over_CT_phase_std"]  = ratio_std
    return out.replace([np.inf, -np.inf], np.nan)


def plot_phase_scatter_ws_grid(
    data,
    tp_values,
    hs_values,
    y_col,
    ystd_col,
    outfile,
    title,
    ylabel,
    atol=1e-6,
    cmap_name="turbo",
    phase_col="phase01",
    x_col="HWindSpeed",
    x_jitter=0.10,      # spreads points at same wind speed by phase
    hline=None,
):
    d = data.copy()
    d[phase_col] = pd.to_numeric(d[phase_col], errors="coerce")
    d[x_col] = pd.to_numeric(d[x_col], errors="coerce")
    d[y_col] = pd.to_numeric(d[y_col], errors="coerce")
    if ystd_col is not None and ystd_col in d.columns:
        d[ystd_col] = pd.to_numeric(d[ystd_col], errors="coerce")

    d = d.dropna(subset=[phase_col, x_col, "WaveHs", "WaveTp", y_col]).copy()

    nrows, ncols = len(hs_values), len(tp_values)
    fig, axes = plt.subplots(
        nrows=nrows, ncols=ncols,
        figsize=(3.2 * ncols, 2.8 * nrows),
        sharex=True, sharey=True
    )

    # normalize axes to 2D array
    if nrows == 1 and ncols == 1:
        axes = np.array([[axes]])
    elif nrows == 1:
        axes = axes[np.newaxis, :]
    elif ncols == 1:
        axes = axes[:, np.newaxis]

    norm = mpl.colors.Normalize(vmin=0.0, vmax=1.0)
    cmap = mpl.cm.get_cmap(cmap_name)

    for i, hs in enumerate(hs_values):
        for j, tp in enumerate(tp_values):
            ax = axes[i, j]
            sub = d[
                np.isclose(d["WaveHs"], hs, atol=atol) &
                np.isclose(d["WaveTp"], tp, atol=atol)
            ].copy()

            if sub.empty:
                ax.set_visible(False)
                continue

            # optional jitter by phase to reduce overplotting at same U
            if x_jitter and x_jitter > 0:
                sub["x_plot"] = sub[x_col] + (sub[phase_col] - 0.5) * 2.0 * x_jitter
            else:
                sub["x_plot"] = sub[x_col]

            ax.scatter(
                sub["x_plot"], sub[y_col],
                c=sub[phase_col],
                cmap=cmap, norm=norm,
                s=70, alpha=0.9,
                edgecolor="k", linewidth=0.25
            )

            # per-point std across seeds (vertical error bars)
            if ystd_col is not None and ystd_col in sub.columns:
                m = np.isfinite(sub[ystd_col].to_numpy(dtype=float)) & (sub[ystd_col].to_numpy(dtype=float) > 0)
                for _, r in sub.loc[m].iterrows():
                    ax.errorbar(
                        r["x_plot"], r[y_col], yerr=r[ystd_col],
                        fmt="none",
                        ecolor=cmap(norm(float(r[phase_col]))),
                        elinewidth=0.9, capsize=2.0, alpha=0.45
                    )

            if hline is not None and np.isfinite(hline):
                ax.axhline(hline, ls="--", c="0.35", lw=1.1, alpha=0.8)

            ax.grid(alpha=0.25)
            ax.set_title(f"$H_S={hs:g}$ m, $T_P={tp:g}$ s", fontsize=10)

            # ---- x-axis rotation 45 deg (requested) ----
            ax.tick_params(axis="x", labelrotation=45)
            for lbl in ax.get_xticklabels():
                lbl.set_horizontalalignment("right")

    fig.supxlabel("HWindSpeed [m/s]")
    fig.supylabel(ylabel)
    fig.suptitle(title, y=1.02, fontsize=16)

    # shared colorbar for phase
    sm = mpl.cm.ScalarMappable(norm=norm, cmap=cmap)
    sm.set_array([])
    cbar = fig.colorbar(sm, ax=axes.ravel().tolist(), fraction=0.02, pad=0.02)
    cbar.set_label("Phase, $\\phi$ [-]")
    cbar.set_ticks([0.0, 0.25, 0.5, 0.75, 1.0])

    fig.tight_layout()
    fig.savefig(outfile, dpi=220, bbox_inches="tight")
    plt.close(fig)
    print(f"Saved: {outfile}")

def plot_single_seastate_velocity_metrics(
    csv_path,
    ct_csv_path,
    outdir="psd_values_fast",
    non_dim=True,
    D=240.0,
    ws_col="HWindSpeed",
):
    """
    Make 3 slideshow-friendly plots for ONE sea-state CSV pair:
      1) velocity frequency vs wind speed (scatter + std error bars)
      2) velocity amplitude vs wind speed (scatter + std error bars)
      3) CT and CT' vs wind speed on same axis (scatter + std error bars)

    Notes
    -----
    - Uses velocity-only metrics from `csv_path`:
        v_f_ens_mean, v_f_ens_std, v_A_ens_mean, v_A_ens_std
      (no displacement-derived x metrics)
    - Uses CT metrics from `ct_csv_path`:
        CT_ens_mean, CT_ens_std, CTp_ens_mean, CTp_ens_std
    """

    import os
    import numpy as np
    import pandas as pd
    import matplotlib.pyplot as plt
    import seaborn as sns

    os.makedirs(outdir, exist_ok=True)
    sns.set_theme(style="whitegrid", context="talk")

    # Slideshow sizing
    TITLE_SIZE = 28
    LABEL_SIZE = 22
    TICK_SIZE = 18
    LEGEND_SIZE = 18
    plt.rcParams.update({
        "axes.titlesize": TITLE_SIZE,
        "axes.labelsize": LABEL_SIZE,
        "xtick.labelsize": TICK_SIZE,
        "ytick.labelsize": TICK_SIZE,
        "legend.fontsize": LEGEND_SIZE,
    })

    def _prep_single_seastate(df):
        out = df.copy()
        out[ws_col] = pd.to_numeric(out[ws_col], errors="coerce")
        out = out.dropna(subset=[ws_col]).sort_values(ws_col)
        return out

    def _nondim_frequency(f_hz, U):
        U_safe = np.where(np.abs(U) > 1e-12, U, np.nan)
        return f_hz * D / U_safe

    def _nondim_amplitude(a_v, U):
        U_safe = np.where(np.abs(U) > 1e-12, U, np.nan)
        return a_v / U_safe

    def _scatter_with_errorbars(ax, x, y, ystd, label, color, marker="o", ms=120):
        m = np.isfinite(x) & np.isfinite(y)
        if ystd is not None:
            m = m & np.isfinite(ystd)
        x_, y_ = x[m], y[m]
        s_ = ystd[m] if ystd is not None else None

        ax.scatter(x_, y_, s=ms, color=color, marker=marker, alpha=0.9,
                   edgecolor="black", linewidth=0.6, label=label)
        if s_ is not None:
            ax.errorbar(
                x_, y_, yerr=s_,
                fmt="none",
                ecolor=color,
                elinewidth=1.5,
                capsize=3,
                alpha=0.95,
            )

    # ---------------- load ----------------
    df = pd.read_csv(csv_path)
    ct = pd.read_csv(ct_csv_path)

    df = _prep_single_seastate(df)
    ct = _prep_single_seastate(ct)

    # keep overlapping wind speeds
    common_ws = np.intersect1d(df[ws_col].unique(), ct[ws_col].unique())
    df = df[df[ws_col].isin(common_ws)].copy().sort_values(ws_col)
    ct = ct[ct[ws_col].isin(common_ws)].copy().sort_values(ws_col)

    # After sorting/filtering to common wind speeds
    df = df[df[ws_col] > 4].copy()
    ct = ct[ct[ws_col] > 4].copy()

    # (optional) re-sort and reset for clean positional alignment later
    df = df.sort_values(ws_col).reset_index(drop=True)
    ct = ct.sort_values(ws_col).reset_index(drop=True)

    U = df[ws_col].to_numpy(dtype=float)
    # ---------------- 1) frequency (velocity only) ----------------
    f_mean = df["v_f_ens_mean"].to_numpy(dtype=float)
    f_std  = df["v_f_ens_std"].to_numpy(dtype=float)

    if non_dim:
        y_f = _nondim_frequency(f_mean, U)
        y_f_std = _nondim_frequency(f_std, U)
        ylab_f = r"$fD/U_\infty$ [-]"
        freq_fname = "freq_vs_ws_velocity_only_nondim.png"
    else:
        y_f = f_mean
        y_f_std = f_std
        ylab_f = "Velocity Welch frequency [Hz]"
        freq_fname = "freq_vs_ws_velocity_only_dim.png"

    fig, ax = plt.subplots(figsize=(12, 7))
    _scatter_with_errorbars(ax, U, y_f, y_f_std, label="Velocity", color="tab:blue", marker="o")
    ax.set_title("Frequency vs Wind Speed")
    ax.set_xlabel(r"$U_\infty$ [m/s]")
    ax.set_ylabel(ylab_f)
    ax.grid(True, alpha=0.3)
    # ax.legend(loc="best", frameon=True)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, freq_fname), dpi=300, bbox_inches="tight")
    plt.close(fig)

# ---------------- 2) amplitude (velocity only + worst-case) ----------------
    a_mean = df["v_A_ens_mean"].to_numpy(dtype=float)
    a_std  = df["v_A_ens_std"].to_numpy(dtype=float)

    awc_mean = df["v_A_wc_ens_mean"].to_numpy(dtype=float)
    awc_std  = df["v_A_wc_ens_std"].to_numpy(dtype=float)

    if non_dim:
        y_a = _nondim_amplitude(a_mean, U)
        y_a_std = _nondim_amplitude(a_std, U)

        y_awc = _nondim_amplitude(awc_mean, U)
        y_awc_std = _nondim_amplitude(awc_std, U)

        ylab_a = r"$A_v/U_\infty$ [-]"
        amp_fname = "amp_vs_ws_velocity_and_wc_nondim.png"
    else:
        y_a = a_mean
        y_a_std = a_std

        y_awc = awc_mean
        y_awc_std = awc_std

        ylab_a = "Surge velocity amplitude [m/s]"
        amp_fname = "amp_vs_ws_velocity_and_wc_dim.png"

    fig, ax = plt.subplots(figsize=(12, 7))
    _scatter_with_errorbars(ax, U, y_a,   y_a_std,   label="From v-Welch",          color="tab:orange", marker="s")
    _scatter_with_errorbars(ax, U, y_awc, y_awc_std, label="Worst-case (800-1000s)", color="tab:purple", marker="D")
    ax.set_title("Velocity Amplitude vs Wind Speed")
    ax.set_xlabel(r"$U_\infty$ [m/s]")
    ax.set_ylabel(ylab_a)
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", frameon=True)
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, amp_fname), dpi=300, bbox_inches="tight")
    plt.close(fig)

    # ---------------- 3) CT + CT' on same axis ----------------
    u_ct = ct[ws_col].to_numpy(dtype=float)
    ct_mean = ct["CT_ens_mean"].to_numpy(dtype=float)
    ct_std  = ct["CT_ens_std"].to_numpy(dtype=float)
    ctp_mean = ct["CTp_ens_mean"].to_numpy(dtype=float)
    ctp_std  = ct["CTp_ens_std"].to_numpy(dtype=float)

    fig, ax = plt.subplots(figsize=(12, 7))
    _scatter_with_errorbars(ax, u_ct, ct_mean,  ct_std,  label=r"$C_T$",  color="tab:green", marker="o")
    _scatter_with_errorbars(ax, u_ct, ctp_mean, ctp_std, label=r"$C_T'$", color="tab:red", marker="^")
    ax.set_title(r"$C_T$ and $C_T'$ vs Wind Speed")
    ax.set_xlabel(r"$U_\infty$ [m/s]")
    ax.set_ylabel("Thrust Coefficient [-]")
    ax.grid(True, alpha=0.3)
    ax.legend(loc="best", frameon=True, fontsize=22)  # bigger legend
    fig.tight_layout()
    fig.savefig(os.path.join(outdir, "ct_ctp_vs_ws.png"), dpi=300, bbox_inches="tight")
    plt.close(fig)

    print(f"Saved 3 plots to: {outdir}")

def has_one_seastate(df, hs_col="WaveHs", tp_col="WaveTp", atol=1e-6):
    hs = pd.to_numeric(df[hs_col], errors="coerce").to_numpy()
    tp = pd.to_numeric(df[tp_col], errors="coerce").to_numpy()

    # drop NaNs
    m = np.isfinite(hs) & np.isfinite(tp)
    hs, tp = hs[m], tp[m]
    if hs.size == 0:
        return False, None  # no valid sea-state info

    # robust unique count with tolerance
    hs_unique = np.unique(np.round(hs / atol) * atol)
    tp_unique = np.unique(np.round(tp / atol) * atol)

    is_single = (len(hs_unique) == 1) and (len(tp_unique) == 1)
    sea_state = {"WaveHs": float(hs_unique[0]), "WaveTp": float(tp_unique[0])} if is_single else None
    return is_single, sea_state

# ============================================================
# Main
# ============================================================
if __name__ == "__main__":
    df_raw = pd.read_csv(CSV_PATH)
    df = filter_by_tp_hs(df_raw, TP_VALUES, HS_VALUES, atol=ATOL)

    one_sea_state = has_one_seastate(df)

    # ---------- Build long frequency dataframe ----------
    freq_mapping = {
        "Displacement": ("x_f_ens_mean", "x_f_ens_std"),
        "Velocity": ("v_f_ens_mean", "v_f_ens_std"),
    }
    freq_df = build_long_metric_df(
        df=df,
        mapping=freq_mapping,
        value_col_name="Frequency",
        std_col_name="FrequencyStd",
        group_col_name="Signal",
    )

    # ---------- Build long amplitude dataframe ----------
    amp_mapping = {
        "From x-Welch ($2 \pi f \cdot A_x$)": ("v_A_from_x_A_ens_mean", "v_A_from_x_A_ens_std"),
        "From v-Welch": ("v_A_ens_mean", "v_A_ens_std"),
        "Worst-case (800-1000s)": ("v_A_wc_ens_mean", "v_A_wc_ens_std"),
    }
    amp_df = build_long_metric_df(
        df=df,
        mapping=amp_mapping,
        value_col_name="Amplitude",
        std_col_name="AmplitudeStd",
        group_col_name="Source",
    )

    # ---------- Optional non-dimensionalization ----------
    freq_plot_df, freq_y, freq_ystd, freq_ylabel = prepare_metric_for_plot(
        data=freq_df,
        value_col="Frequency",
        std_col="FrequencyStd",
        metric_type="frequency",
        nondim=NON_DIM,
        u_col="HWindSpeed",
    )

    amp_plot_df, amp_y, amp_ystd, amp_ylabel = prepare_metric_for_plot(
        data=amp_df,
        value_col="Amplitude",
        std_col="AmplitudeStd",
        metric_type="amplitude",
        nondim=NON_DIM,
        u_col="HWindSpeed",
    )

    suffix = "nondim" if NON_DIM else "dim"

    freq_markers = {"Displacement": "o", "Velocity": "s"}
    amp_markers = {
        "From x-Welch ($2 \pi f \cdot A_x$)": "o",
        "From v-Welch": "s",
        "Worst-case (800-1000s)": "^",
    }

    if not one_sea_state:
        # ========================================================
        # Layout A: 3x4 grid (Hs x Tp), x = wind speed
        # ========================================================
        plot_grid_hs_tp(
            data=freq_plot_df,
            tp_values=TP_VALUES,
            hs_values=HS_VALUES,
            group_col="Signal",
            y_col=freq_y,
            ystd_col=freq_ystd,
            ylabel=freq_ylabel,
            outfile=os.path.join(outdir, f"freq_grid_hs_tp_3x4_{suffix}.png"),
            title=f"Frequency vs Wind Speed",
            markers=freq_markers,
            x_col="HWindSpeed",
            x_offset=0.15,
            atol=ATOL,
            add_tp_reference_line=(not NON_DIM),   # 1/Tp line only for dimensional frequency
        )

        plot_grid_hs_tp(
            data=amp_plot_df,
            tp_values=TP_VALUES,
            hs_values=HS_VALUES,
            group_col="Source",
            y_col=amp_y,
            ystd_col=amp_ystd,
            ylabel=amp_ylabel,
            outfile=os.path.join(outdir, f"amp_grid_hs_tp_3x4_{suffix}.png"),
            title=f"Surge Velocity Amplitude vs Wind Speed",
            markers=amp_markers,
            x_col="HWindSpeed",
            x_offset=0.18,
            atol=ATOL,
            add_tp_reference_line=False,
        )

        ct_raw = pd.read_csv(CT_CSV_PATH)
        ct_df_filt = filter_by_tp_hs(ct_raw, TP_VALUES, HS_VALUES, atol=ATOL)

        ct_mapping = {
            "$C_T$": ("CT_ens_mean", "CT_ens_std"),
            "$C_T'$": ("CTp_ens_mean", "CTp_ens_std"),
            "RtFldCt": ("RtFldCt_ens_mean", "RtFldCt_ens_std"),
        }

        ct_long = build_long_metric_df(
            df=ct_df_filt,
            mapping=ct_mapping,
            value_col_name="CTValue",
            std_col_name="CTStd",
            group_col_name="Source",
        )

        ct_markers = {"$C_T$": "o", "$C_T'$": "s", "RtFldCt": "^"}
        ct_order = ["$C_T$", "$C_T'$", "RtFldCt"]
        ct_palette = {"$C_T$": "C0", "$C_T'$": "C1", "RtFldCt": "C2"}

        plot_grid_hs_tp(
            data=ct_long,
            tp_values=TP_VALUES,
            hs_values=HS_VALUES,
            group_col="Source",
            y_col="CTValue",
            ystd_col="CTStd",
            ylabel="Coefficient [-]",
            outfile=os.path.join(outdir, "ct_grid_hs_tp_3x4.png"),
            title="$C_T$ Metrics vs Wind Speed",
            markers=ct_markers,
            x_col="HWindSpeed",
            x_offset=0.20,   # 3 points per x, so a bit wider
            atol=ATOL,
            add_tp_reference_line=False,
            group_order=ct_order,
            palette=ct_palette,
            log_scale=False,
        )

        plot_grid_hs_tp(
            data=ct_long,
            tp_values=TP_VALUES,
            hs_values=HS_VALUES,
            group_col="Source",
            y_col="CTStd",
            ystd_col=None,
            ylabel="Coefficient STD [-]",
            outfile=os.path.join(outdir, "ct_std_grid_hs_tp_3x4.png"),
            title="$C_T$ STD Metrics vs Wind Speed",
            markers=ct_markers,
            x_col="HWindSpeed",
            x_offset=0.20,   # 3 points per x, so a bit wider
            atol=ATOL,
            add_tp_reference_line=False,
            group_order=ct_order,
            palette=ct_palette,
            log_scale=True,
        )


        ct_rtfld_ct_data = ct_long[ct_long["Source"].isin(["RtFldCt", "$C_T$"])].copy()
        plot_grid_hs_tp(
            data=ct_rtfld_ct_data,
            tp_values=TP_VALUES,
            hs_values=HS_VALUES,
            group_col="Source",
            y_col="CTValue",
            ystd_col="CTStd",
            ylabel="Coefficient [-]",
            outfile=os.path.join(outdir, "ct_rtfld_ct_grid_hs_tp_3x4.png"),
            title="$C_T$ and RtFldCt vs Wind Speed",
            markers={"$C_T$": "o", "RtFldCt": "^"},
            x_col="HWindSpeed",
            x_offset=0.12,
            atol=ATOL,
            group_order=["RtFldCt", "$C_T$"],
            palette={"$C_T$": "C0", "RtFldCt": "C2"},
            log_scale=False,
        )

        # NEW: $C_T'$ separately (with error bars)
        ct_ctp_data = ct_long[ct_long["Source"] == "$C_T'$"].copy()
        plot_grid_hs_tp(
            data=ct_ctp_data,
            tp_values=TP_VALUES,
            hs_values=HS_VALUES,
            group_col="Source",
            y_col="CTValue",
            ystd_col="CTStd",
            ylabel="Coefficient [-]",
            outfile=os.path.join(outdir, "ct_ctp_grid_hs_tp_3x4.png"),
            title="$C_T'$ vs Wind Speed",
            markers={"$C_T'$": "s"},
            x_col="HWindSpeed",
            x_offset=0.08,
            atol=ATOL,
            group_order=["$C_T'$"],
            palette={"$C_T'$": "C1"},
            log_scale=False,
        )

        # ========================================================
        # NEW: seed-summary relative-change plots (CV + mod-depth)
        # ========================================================
        ct_seed_raw = pd.read_csv(CT_SEED_CSV_PATH)
        ct_seed_df = filter_by_tp_hs(ct_seed_raw, TP_VALUES, HS_VALUES, atol=ATOL)

        # A) CV comparison (requested)
        cv_mapping = {
            "$C_T$ CV": ("CT_cv_mean", "CT_cv_std"),
            "$C_T'$ CV": ("CTp_cv_mean", "CTp_cv_std"),
        }
        cv_long = build_long_metric_df(
            df=ct_seed_df,
            mapping=cv_mapping,
            value_col_name="CV",
            std_col_name="CVStd",
            group_col_name="Source",
        )

        plot_grid_hs_tp(
            data=cv_long,
            tp_values=TP_VALUES,
            hs_values=HS_VALUES,
            group_col="Source",
            y_col="CV",
            ystd_col="CVStd",
            ylabel="Coefficient of variation [-]",
            outfile=os.path.join(outdir, "ct_cv_compare_grid_hs_tp_3x4.png"),
            title="$C_T$ vs $C_T'$ seed-to-seed CV",
            markers={"$C_T$ CV": "o", "$C_T'$ CV": "s"},
            x_col="HWindSpeed",
            x_offset=0.12,
            atol=ATOL,
            group_order=["$C_T$ CV", "$C_T'$ CV"],
            palette={"$C_T$ CV": "C0", "$C_T'$ CV": "C1"},
        )

        # B) CV ratio = direct "relative to each other"
        cv_ratio_df = ct_seed_df[
            ["HWindSpeed", "WaveHs", "WaveTp",
            "cv_ratio_CTp_over_CT_mean", "cv_ratio_CTp_over_CT_std"]
        ].copy()
        cv_ratio_df = cv_ratio_df.rename(columns={
            "cv_ratio_CTp_over_CT_mean": "CVRatio",
            "cv_ratio_CTp_over_CT_std": "CVRatioStd",
        })
        cv_ratio_df["Source"] = "$CV(C_T')/CV(C_T)$"

        plot_grid_hs_tp(
            data=cv_ratio_df,
            tp_values=TP_VALUES,
            hs_values=HS_VALUES,
            group_col="Source",
            y_col="CVRatio",
            ystd_col="CVRatioStd",
            ylabel="CV ratio [-]",
            outfile=os.path.join(outdir, "ct_cv_ratio_grid_hs_tp_3x4.png"),
            title="Relative variability: $CV(C_T')/CV(C_T)$",
            markers={"$CV(C_T')/CV(C_T)$": "D"},
            x_col="HWindSpeed",
            x_offset=0.0,
            atol=ATOL,
            group_order=["$CV(C_T')/CV(C_T)$"],
            palette={"$CV(C_T')/CV(C_T)$": "C3"},
            hline=1.0,
        )

        # C) Phase modulation depth comparison
        md_mapping = {
            "$C_T$ mod depth": ("CT_phase_moddepth_mean", "CT_phase_moddepth_std"),
            "$C_T'$ mod depth": ("CTp_phase_moddepth_mean", "CTp_phase_moddepth_std"),
        }
        md_long = build_long_metric_df(
            df=ct_seed_df,
            mapping=md_mapping,
            value_col_name="ModDepth",
            std_col_name="ModDepthStd",
            group_col_name="Source",
        )

        plot_grid_hs_tp(
            data=md_long,
            tp_values=TP_VALUES,
            hs_values=HS_VALUES,
            group_col="Source",
            y_col="ModDepth",
            ystd_col="ModDepthStd",
            ylabel="Phase modulation depth [-]",
            outfile=os.path.join(outdir, "ct_moddepth_compare_grid_hs_tp_3x4.png"),
            title="$C_T$ vs $C_T'$ phase modulation depth",
            markers={"$C_T$ mod depth": "o", "$C_T'$ mod depth": "s"},
            x_col="HWindSpeed",
            x_offset=0.12,
            atol=ATOL,
            group_order=["$C_T$ mod depth", "$C_T'$ mod depth"],
            palette={"$C_T$ mod depth": "C0", "$C_T'$ mod depth": "C1"},
        )

        # D) Mod-depth ratio
        md_ratio_df = ct_seed_df[
            ["HWindSpeed", "WaveHs", "WaveTp",
            "phase_moddepth_ratio_CTp_over_CT_mean", "phase_moddepth_ratio_CTp_over_CT_std"]
        ].copy()
        md_ratio_df = md_ratio_df.rename(columns={
            "phase_moddepth_ratio_CTp_over_CT_mean": "MDRatio",
            "phase_moddepth_ratio_CTp_over_CT_std": "MDRatioStd",
        })
        md_ratio_df["Source"] = "$MD(C_T')/MD(C_T)$"

        plot_grid_hs_tp(
            data=md_ratio_df,
            tp_values=TP_VALUES,
            hs_values=HS_VALUES,
            group_col="Source",
            y_col="MDRatio",
            ystd_col="MDRatioStd",
            ylabel="Mod-depth ratio [-]",
            outfile=os.path.join(outdir, "ct_moddepth_ratio_grid_hs_tp_3x4.png"),
            title="Relative phase modulation: $MD(C_T')/MD(C_T)$",
            markers={"$MD(C_T')/MD(C_T)$": "D"},
            x_col="HWindSpeed",
            x_offset=0.0,
            atol=ATOL,
            group_order=["$MD(C_T')/MD(C_T)$"],
            palette={"$MD(C_T')/MD(C_T)$": "C4"},
            hline=1.0,
        )

        # ========================================================
        # NEW: phase-resolved plots with seed std bands
        # ========================================================
        ct_phase_raw = pd.read_csv(CT_PHASE_CSV_PATH)
        ct_phase_df = filter_by_tp_hs(ct_phase_raw, TP_VALUES, HS_VALUES, atol=ATOL)
        ct_phase_df = add_phase_relative_metrics(ct_phase_df)

        # CT(phi)
        plot_phase_grid_by_ws(
            data=ct_phase_df,
            tp_values=TP_VALUES,
            hs_values=HS_VALUES,
            y_col="CT_phase_ens_mean",
            ystd_col="CT_phase_ens_std",
            outfile=os.path.join(outdir, "ct_phase_grid_hs_tp_3x4.png"),
            title="$C_T$ vs phase (band = std across seeds)",
            ylabel="$C_T$ [-]",
            atol=ATOL,
            show_std_band=True,
            std_mode="std",
            n_col="n_seeds_phase",
        )

        # CT'(phi)
        plot_phase_grid_by_ws(
            data=ct_phase_df,
            tp_values=TP_VALUES,
            hs_values=HS_VALUES,
            y_col="CTp_phase_ens_mean",
            ystd_col="CTp_phase_ens_std",
            outfile=os.path.join(outdir, "ctp_phase_grid_hs_tp_3x4.png"),
            title="$C_T'$ vs phase (band = std across seeds)",
            ylabel="$C_T'$ [-]",
            atol=ATOL,
            show_std_band=True,
            std_mode="std",
            n_col="n_seeds_phase",
        )

        # Relative over phase: ratio
        plot_phase_grid_by_ws(
            data=ct_phase_df,
            tp_values=TP_VALUES,
            hs_values=HS_VALUES,
            y_col="CTp_over_CT_phase_mean",
            ystd_col="CTp_over_CT_phase_std",
            outfile=os.path.join(outdir, "ctp_over_ct_phase_grid_hs_tp_3x4.png"),
            title="Relative phase change: $C_T'/C_T$",
            ylabel="$C_T'/C_T$ [-]",
            atol=ATOL,
            show_std_band=True,
            std_mode="std",
            n_col="n_seeds_phase",
            hline=1.0,
        )

        # C_T scatter: x=wind, color=phase
        plot_phase_scatter_ws_grid(
            data=ct_phase_df,
            tp_values=TP_VALUES,
            hs_values=HS_VALUES,
            y_col="CT_phase_ens_mean",
            ystd_col="CT_phase_ens_std",
            outfile=os.path.join(outdir, "ct_phase_scatter_ws_colorphase_3x4.png"),
            title="$C_T$ vs Wind Speed (color = phase)",
            ylabel="$C_T$ [-]",
            x_jitter=0.10,
        )

        # C_T' scatter: x=wind, color=phase
        plot_phase_scatter_ws_grid(
            data=ct_phase_df,
            tp_values=TP_VALUES,
            hs_values=HS_VALUES,
            y_col="CTp_phase_ens_mean",
            ystd_col="CTp_phase_ens_std",
            outfile=os.path.join(outdir, "ctp_phase_scatter_ws_colorphase_3x4.png"),
            title="$C_T'$ vs Wind Speed (color = phase)",
            ylabel="$C_T'$ [-]",
            x_jitter=0.10,
        )

        # Relative change scatter: C_T'/C_T
        plot_phase_scatter_ws_grid(
            data=ct_phase_df,
            tp_values=TP_VALUES,
            hs_values=HS_VALUES,
            y_col="CTp_over_CT_phase_mean",
            ystd_col="CTp_over_CT_phase_std",
            outfile=os.path.join(outdir, "ctp_over_ct_phase_scatter_ws_colorphase_3x4.png"),
            title="Relative change vs Wind Speed (color = phase): $C_T'/C_T$",
            ylabel="$C_T'/C_T$ [-]",
            x_jitter=0.10,
            hline=1.0,
        )
    else:
        # plot simple figure
        plot_single_seastate_velocity_metrics(
            csv_path="psd_values_fast/condition_summary_stats_all_cases.csv",
            ct_csv_path="psd_values_fast/ct_condition_summary_stats_all_cases.csv",
            outdir="psd_values_fast",
            non_dim=True,
            D=fetch_data.D,   # or numeric value
        )