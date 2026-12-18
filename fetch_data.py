import re
import numpy as np
import pandas as pd
from io import StringIO
import matplotlib.pyplot as plt
import scipy.signal as ssig
from scipy.signal import find_peaks
import warnings
from collections import defaultdict

# ----------------------------
# Constants for data processing
# ----------------------------

NEEDED_COLS = [
    "Time",
    "PtfmSurge",
    "PtfmPitch",
    "PtfmYaw",
    "RtFldCt",
    "RtFldFxh",
    "RtVAvgxh",
    "RtVAvgyh",
    "BldPitch1",
    "BldPitch2",
    "BldPitch3",
    "RotSpeed",
]

RHO = 1.225
D = 240.0
R = 120.0
HUB = 150.0
A = np.pi * (R ** 2)
A = np.pi * R**2
DATA_PATH = "/projects/floatingweis/dzalkind/datasets/0_full_sweep_mediterranean/"
EPS = 1e-12

# ----------------------------
# Get data
# ----------------------------
def clean_line(line):
    return re.sub(r"\(\s*([^,]+),\s*([^)]+)\)", r"\2", line)

def load_outfile(file):
    with open(file, "r") as f:
        for _ in range(6):
            next(f)
        columns = f.readline().split()
        units = f.readline().split()

    usecols = [
        i for i, c in enumerate(columns)
        if c in NEEDED_COLS
    ]

    df = pd.read_csv(
        file,
        skiprows=8,
        sep=r"\s+",
        header=None,
        names=[columns[i] for i in usecols],
        usecols=usecols,
        engine="c",
    )

    df.attrs["units"] = {
        columns[i]: units[i]
        for i in usecols
    }

    return df

def get_cases(IECTurbc = 0.005):
    with open(DATA_PATH + "case_matrix_combined.txt") as f:
        lines = [clean_line(l.strip()) for l in f]

    cases = pd.read_csv(
        StringIO("\n".join(lines)),
        sep=r"\s+",
    )
    cases = cases[cases["IECTurbc"] == IECTurbc]
    print(f"Total cases (IECTurbc = {IECTurbc}): {len(cases)}")
    return cases

# ----------------------------
# Velocity + displacement helpers
# ----------------------------

def build_displacement(data, hub):
    t = np.asarray(data["Time"], dtype=float)
    pitch_deg = np.asarray(data["PtfmPitch"], dtype=float)
    surge = np.asarray(data["PtfmSurge"], dtype=float)
    x = surge + hub * np.sin(np.deg2rad(pitch_deg))
    return t, x

def calc_velocity(t, x, method="savgol", window=201, poly=3):
    dt = float(np.mean(np.diff(t)))

    if method == "gradient":
        return np.gradient(x, dt, edge_order=2)

    if method == "savgol":
        w = min(int(window), len(x) - (1 - len(x) % 2))
        if w < 5:
            warnings.warn(f"Window too small for savgol (w={w}); using gradient.")
            return np.gradient(x, dt, edge_order=2)
        if w % 2 == 0:
            w -= 1
        p = min(int(poly), w - 2)
        if p < 1:
            warnings.warn(f"Invalid savgol poly after clipping (p={p}); using gradient.")
            return np.gradient(x, dt, edge_order=2)

        return ssig.savgol_filter(
            x, window_length=w, polyorder=p, deriv=1, delta=dt, mode="interp"
        )

    warnings.warn(f"Unknown method '{method}'; using gradient.")
    return np.gradient(x, dt, edge_order=2)

# ----------------------------
# PSD helpers
# ----------------------------

def fft_psd_density(t, x):
    dt = float(np.mean(np.diff(t)))
    fs = 1.0 / dt
    n = len(x)

    X = np.fft.rfft(x - np.mean(x))
    f = np.fft.rfftfreq(n, d=dt)

    psd = (1.0 / (fs * n)) * np.abs(X) ** 2
    if n % 2 == 0:
        psd[1:-1] *= 2.0
    else:
        psd[1:] *= 2.0
    return f, psd

def welch_psd_density(t, x, nperseg=8192, overlap_frac=0.5):
    dt = float(np.mean(np.diff(t)))
    fs = 1.0 / dt

    nperseg_eff = min(int(nperseg), len(x))
    if nperseg_eff < 8:
        return np.array([np.nan]), np.array([np.nan])

    noverlap_eff = int(float(overlap_frac) * nperseg_eff)
    noverlap_eff = min(noverlap_eff, nperseg_eff - 1)

    # NOTE: no detrend here (per your preference)
    f, psd = ssig.welch(
        x,
        fs=fs,
        window="hann",
        nperseg=nperseg_eff,
        noverlap=noverlap_eff,
        scaling="density",
        detrend = "constant"
    )
    return f, psd

def band_metrics(f, Pxx, frange):
    m = (f >= frange[0]) & (f <= frange[1])
    if np.sum(m) < 2:
        return np.nan, np.nan
    fb = f[m]
    pb = Pxx[m]
    fpk = float(fb[np.argmax(pb)])
    var_band = float(np.trapezoid(pb, fb))
    Aeq = np.sqrt(2.0) * np.sqrt(max(var_band, 0.0))
    return fpk, Aeq

def max_excursion_from_mean(t, x, t_start=800, t_end=1000):
    m = (t >= t_start) & (t <= t_end)
    if np.sum(m) < 2:
        return np.nan
    xx = x[m]
    mean_x = np.mean(xx)
    return np.max(np.abs(xx - mean_x))

# ----------------------------
# Math helpers
# ----------------------------
def nanmean_std(a):
    a = np.asarray(a, dtype=float)
    a = a[np.isfinite(a)]
    n = a.size
    if n == 0:
        return np.nan, np.nan, 0
    if n == 1:
        return float(a[0]), np.nan, 1
    return float(np.mean(a)), float(np.std(a, ddof=1)), n

def pooled_nanmean_std(series_list):
    if len(series_list) == 0:
        return np.nan, np.nan, 0
    y = np.concatenate(
        [np.asarray(s, dtype=float).ravel() for s in series_list if s is not None and len(s) > 0]
    )
    return nanmean_std(y)

def safe_cv(x):
    x = np.asarray(x, float)
    m = np.nanmean(x)
    s = np.nanstd(x)
    if not np.isfinite(m) or abs(m) < EPS:
        return np.nan
    return s / abs(m)

def percent_fluctuation_series(x):
    x = np.asarray(x, float)
    m = np.nanmean(x)
    if not np.isfinite(m) or abs(m) < EPS:
        return np.full_like(x, np.nan)
    return 100.0 * (x - m) / abs(m)

def seed_variability_metrics(x, prefix):
    x = np.asarray(x, float)
    p = percent_fluctuation_series(x)
    return {
        f"{prefix}_mean": np.nanmean(x),
        f"{prefix}_std": np.nanstd(x),
        f"{prefix}_cv": safe_cv(x),
        f"{prefix}_pct_p95_p5": np.nanpercentile(p, 95) - np.nanpercentile(p, 5),
    }


# ----------------------------
# Phase-average helpers
# ----------------------------
def detect_peak_cycles_from_v(
    t,
    v,
    f_est,
    min_excursion_std=0.6,          # Minimum peak/trough excursion: 0.6 × signal standard deviation
    period_tol_frac=0.25,            # Accept cycle periods within ±25% of the expected period
    trough_midpoint_tol_frac=0.2,   # Allow trough timing error of ±20% of a full period (i.e. between 0.3 - 0.7)
):
    t = np.asarray(t, dtype=float)
    v = np.asarray(v, dtype=float)

    good = np.isfinite(t) & np.isfinite(v)
    t, v = t[good], v[good]

    if len(t) < 5 or not np.isfinite(f_est) or f_est <= 0:
        return [], np.array([], dtype=int), np.nan

    if not 0 <= period_tol_frac < 1:
        raise ValueError("period_tol_frac must satisfy 0 <= value < 1.")

    if not 0 <= trough_midpoint_tol_frac <= 1:
        raise ValueError(
            "trough_midpoint_tol_frac must satisfy 0 <= value <= 1."
        )

    dt = np.nanmedian(np.diff(t))
    if not np.isfinite(dt) or dt <= 0:
        return [], np.array([], dtype=int), np.nan

    Texp = 1.0 / f_est
    Tmin = (1.0 - period_tol_frac) * Texp
    Tmax = (1.0 + period_tol_frac) * Texp

    mean_v = np.mean(v)
    std_v = np.std(v)

    if not np.isfinite(std_v) or std_v <= 0:
        return [], np.array([], dtype=int), Texp

    min_excursion = min_excursion_std * std_v

    # No separate min_sep_frac parameter:
    # derive the minimum separation from the shortest accepted period.
    min_sep_samples = max(1, int(np.ceil(Tmin / dt)))

    peak_idx, _ = find_peaks(
        v,
        distance=min_sep_samples,
        prominence=min_excursion,
    )

    if len(peak_idx) < 2:
        return [], peak_idx, Texp

    cycles = []

    for i0, i1 in zip(peak_idx[:-1], peak_idx[1:]):
        Tc = t[i1] - t[i0]

        # Require the observed period to be close to the estimate.
        if not Tmin <= Tc <= Tmax:
            continue

        # Need at least one interior sample.
        if i1 <= i0 + 1:
            continue

        # The minimum between the peaks is the cycle's trough.
        tr = i0 + 1 + np.argmin(v[i0 + 1:i1])

        # Require a sufficiently deep trough and high peak relative to the signal mean.
        upper_excursion = min(v[i0] - mean_v, v[i1] - mean_v)
        lower_excursion = mean_v - v[tr]

        if min(upper_excursion, lower_excursion) < min_excursion:
            continue

        # Require the trough to occur near the temporal midpoint.
        t_mid = 0.5 * (t[i0] + t[i1])
        midpoint_error_frac = abs(t[tr] - t_mid) / Tc

        if midpoint_error_frac > trough_midpoint_tol_frac:
            continue
        cycles.append((i0, i1))

    return cycles, peak_idx, Texp


def bin_cycle_by_phase(t, y, i0, i1, n_bins=10):
    """
    Average one cycle into phase bins centered at 0, 1/n_bins, ..., (n_bins-1)/n_bins.

    The phase-zero bin includes samples immediately before the cycle start,
    so that phase 0 is the center rather than the left edge of the bin.
    """
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)

    t0 = t[i0]
    t1 = t[i1]
    Tc = t1 - t0

    centers = np.arange(n_bins) / n_bins
    edges = (np.arange(n_bins + 1) - 0.5) / n_bins

    yb = np.full(n_bins, np.nan)

    if not np.isfinite(Tc) or Tc <= 0:
        return centers, yb

    # Include half a phase bin before the cycle start.
    t_lower = t0 + edges[0] * Tc
    t_upper = t0 + edges[-1] * Tc

    use = (
        np.isfinite(t)
        & np.isfinite(y)
        & (t >= t_lower)
        & (t < t_upper)
    )

    phase = (t[use] - t0) / Tc
    yy = y[use]

    # Assign every sample to a phase bin.
    bin_idx = np.digitize(phase, edges, right=False) - 1

    for j in range(n_bins):
        in_bin = bin_idx == j
        if np.any(in_bin):
            yb[j] = np.mean(yy[in_bin])

    return centers, yb

def phase_profile_from_cycles(t, y, cycles, n_bins=10, return_cycles_matrix=False):
    t = np.asarray(t, dtype=float)
    y = np.asarray(y, dtype=float)

    centers = np.arange(n_bins) / n_bins
    profiles = []

    for i0, i1 in cycles:
        if i1 - i0 < 2:
            continue

        _, yb = bin_cycle_by_phase(t, y, i0, i1, n_bins=n_bins)

        if np.any(np.isfinite(yb)):
            profiles.append(yb)

    if not profiles:
        empty = np.full(n_bins, np.nan, dtype=float)
        counts = np.zeros(n_bins, dtype=int)
        if return_cycles_matrix:
            cyc = np.empty((0, n_bins), dtype=float)
            return centers, empty, empty.copy(), counts, cyc
        return centers, empty, empty.copy(), counts

    arr = np.asarray(profiles, dtype=float) # shape: (n_cycles_kept, n_bins)

    # Number of valid cycle averages in each phase bin
    n_per_bin = np.sum(np.isfinite(arr), axis=0)

    # Average behavior at each phase
    mean_profile = np.nanmean(arr, axis=0)

    # Cycle-to-cycle variability
    std_profile = np.full(n_bins, np.nan)
    valid_std = n_per_bin >= 2

    std_profile[valid_std] = np.nanstd(
        arr[:, valid_std],
        axis=0,
        ddof=1,
    )

    if return_cycles_matrix:
        return centers, mean_profile, std_profile, n_per_bin, arr
    return centers, mean_profile, std_profile, n_per_bin

def _as_bin_counts(ncy, n_bins):
    """Coerce ncy to shape (n_bins,) int array."""
    n = np.asarray(ncy)
    if n.ndim == 0:
        return np.full(int(n_bins), int(n), dtype=int)
    n = np.ravel(n)
    if n.size != int(n_bins):
        raise ValueError(f"Expected ncy of length {n_bins}, got {n.size}")
    n = np.where(np.isfinite(n), n, 0)
    return n.astype(int)

# ----------------------------
# Payload / Trace Collection
# ----------------------------
# TODO: check!!!

def merge_trace_payloads(payload_list):
    merged = defaultdict(lambda: {"psd": [], "savgol_vel": [], "phase_debug": []})
    for p in payload_list:
        for k, d in p.items():
            merged[k]["psd"].extend(d.get("psd", []))
            merged[k]["savgol_vel"].extend(d.get("savgol_vel", []))
            merged[k]["phase_debug"].extend(d.get("phase_debug", []))
    return dict(merged)

def make_phase_debug_payload_for_seed(
    phase_profile_cache,
    y_map,
    case_name,
    U, Hs, Tp,
    f_est, Texp,
    t0, v0,
    peak_idx, cycles,
    n_bins=10,
):
    cycle_periods = [t0[i1] - t0[i0] for i0, i1 in zip(peak_idx[:-1], peak_idx[1:])]

    series_dbg = {}
    for name, yy in y_map.items():
        centers, meanp, stdp, ncy, cyc_mat = _get_phase_profile(
            phase_profile_cache, t0, cycles, n_bins,
            name, yy, need_cycles_matrix=True,
        )
        series_dbg[name] = {
            "phase01": np.asarray(centers, dtype=float),
            "mean": np.asarray(meanp, dtype=float),
            "std": np.asarray(stdp, dtype=float),
            "n_cycles_per_bin": _as_bin_counts(ncy, n_bins),
            "cycles": cyc_mat,
        }

    return {
        "case_name": case_name,
        "HWindSpeed": U, "WaveHs": Hs, "WaveTp": Tp,
        "f_est": f_est,
        "T_expected": Texp,
        "t": t0,
        "v": v0,
        "peak_idx": np.asarray(peak_idx, dtype=int),
        "peak_t": t0[peak_idx] if len(peak_idx) else np.array([]),
        "candidate_cycle_periods": np.asarray(cycle_periods, dtype=float),
        "accepted_cycles_idx_pairs": list(cycles),
        "series": series_dbg,
    }

def _get_phase_profile(
        phase_profile_cache, t0, cycles, n_bins,
        name, y, need_cycles_matrix=False):
    # If cycles matrix is requested, compute/store full payload.
    # If not requested, compute/store light payload.
    # If light exists then later full is requested, recompute once with full and overwrite.
    cached = phase_profile_cache.get(name, None)

    if cached is not None:
        centers, meanp, stdp, ncy, cyc_mat = cached
        if (not need_cycles_matrix) or (cyc_mat is not None):
            return cached

    if need_cycles_matrix:
        centers, meanp, stdp, ncy, cyc_mat = phase_profile_from_cycles(
            t0, y, cycles, n_bins=n_bins, return_cycles_matrix=True
        )
    else:
        centers, meanp, stdp, ncy = phase_profile_from_cycles(
            t0, y, cycles, n_bins=n_bins
        )
        cyc_mat = None

    cached = (
        np.asarray(centers, dtype=float),
        np.asarray(meanp, dtype=float),
        np.asarray(stdp, dtype=float),
        np.asarray(ncy),
        None if cyc_mat is None else np.asarray(cyc_mat, dtype=float),
    )
    phase_profile_cache[name] = cached
    return cached

# ----------------------------
# Cache for CT calculation
# ----------------------------
_MISS = object()

class QuantizedModelCache:
    __slots__ = ("model", "ndigits", "scale", "_cache", "hits", "misses")

    def __init__(self, model, ndigits=5):
        self.model = model
        self.ndigits = ndigits
        self.scale = 10.0 ** ndigits
        self._cache = {}   # key: tuple(int quantized inputs) -> output scalar
        self.hits = 0
        self.misses = 0


def eval_cached_array_generic(cache, arrays, fn_compute, arg_names="inputs"):
    vals = [np.asarray(a, dtype=np.float64) for a in arrays]
    if not vals:
        raise ValueError("arrays must contain at least one input array")

    # All input arrays must align elementwise
    shape0 = vals[0].shape
    if any(v.shape != shape0 for v in vals[1:]):
        raise ValueError(f"{arg_names} must have the same shape")

    out = np.full(shape0, np.nan, dtype=np.float64)

    mask = np.isfinite(vals[0])
    for v in vals[1:]:
        mask &= np.isfinite(v)
    if not np.any(mask):
        return out

    # Compress to only valid rows (reduces work and keeps indexing clean)
    comp = [v[mask] for v in vals]

    # Build quantized integer keys (stable hashing for near-equal floats)
    # key component = round(value * 10**ndigits)
    s = cache.scale
    n = comp[0].size          # number of valid rows
    d = len(comp)             # number of key dimensions
    keys = np.empty((n, d), dtype=np.int64)
    for i, v in enumerate(comp):
        keys[:, i] = np.rint(v * s).astype(np.int64)

    # Deduplicate states:
    # uniq[j]      = j-th unique key row
    # first_idx[j] = first row in `comp` where uniq[j] appears
    # inv[r]       = which unique key row r maps to
    uniq, first_idx, inv = np.unique(keys, axis=0, return_index=True, return_inverse=True)
    counts = np.bincount(inv, minlength=uniq.shape[0])  # multiplicity of each unique key

    # Storage for one computed value per unique key
    uvals = np.empty(uniq.shape[0], dtype=np.float64)
    miss_u_idx = []  # unique-key indices missing from persistent cache

    get = cache._cache.get
    for j in range(uniq.shape[0]):
        k = tuple(int(x) for x in uniq[j])   # hashable dict key
        v = get(k, _MISS)                    # _MISS sentinel distinguishes "not found"
        if v is _MISS:
            miss_u_idx.append(j)
        else:
            uvals[j] = v
            # Every occurrence of this unique key is a hit
            cache.hits += int(counts[j])

    # Solve only cache misses, in one vectorized model call
    if miss_u_idx:
        miss_u_idx = np.asarray(miss_u_idx, dtype=np.int64)
        src = first_idx[miss_u_idx]  # representative valid-row per missing unique key

        # Gather miss inputs dimension-wise and evaluate model
        miss_inputs = [v[src] for v in comp]
        miss_vals = np.asarray(fn_compute(cache.model, *miss_inputs), dtype=np.float64).reshape(-1)

        # Allow scalar return and broadcast to all misses
        if miss_vals.size == 1 and miss_u_idx.size > 1:
            miss_vals = np.full(miss_u_idx.size, miss_vals.item(), dtype=np.float64)

        # Enforce one output per unique missing key
        if miss_vals.size != miss_u_idx.size:
            raise ValueError("fn_compute returned unexpected shape for misses")

        # Save miss results both locally (uvals) and in persistent cache dict
        for j, v in zip(miss_u_idx, miss_vals):
            k = tuple(int(x) for x in uniq[j])
            fv = float(v)
            uvals[j] = fv
            cache._cache[k] = fv

        # Miss count is unique misses only
        cache.misses += int(miss_u_idx.size)
        # Duplicates of newly computed keys within this same call are counted as hits
        cache.hits += int((counts[miss_u_idx] - 1).sum())

    # Expand unique-key values back to each valid row; invalid rows stay NaN
    out[mask] = uvals[inv]
    return out

