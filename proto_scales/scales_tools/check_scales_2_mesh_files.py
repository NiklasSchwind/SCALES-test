"""
Checks for the final SCALES-MESH gridcell files of `run_scales_2_mesh`:

    check_gridcell_stats_files   automatic consistency checks of the
                                 quantiles-by-ESM / quantiles-across-ESM files
    plot_gridcell_maps           maps of the mean and the quantile spread over a
                                 late period, per ESM and across ESMs
    plot_global_mean_vs_gsat     area-weighted global mean tas per ESM against
                                 the GSAT trajectories that forced SCALES
    plot_gridcell                time series (mean, median, quantile bands) at
                                 one grid cell, per ESM
    find_nonfinite               where a file holds NaN / inf, per ESM and year
    diagnose_negative_pr         how many / how negative / where monthly mesh pr < 0

    from proto_scales.scales_tools.check_scales_2_mesh_files import *
    df = check_gridcell_stats_files(by_esm_tas_nc, across_tas_nc)
    plot_gridcell_maps(by_esm_tas_nc, across_tas_nc, period=(2081, 2100), out_png="tas_maps.png")
    gsat, times, members = fm.get_gsat(scenario, climate_model, calibration)
    plot_global_mean_vs_gsat(by_esm_tas_nc, gsat, times["year"].values, out_png="gmt.png")
"""

import os
import warnings

import numpy as np
import pandas as pd
import xarray as xr


def _stat_var(ds):
    """Name of the quantile variable (the one with a `quantile` dim) in a stats file."""
    names = [v for v in ds.data_vars if "quantile" in ds[v].dims]
    if len(names) != 1:
        raise ValueError(f"expected one variable with a quantile dim, got {names}")
    return names[0]


# ── 4. automatic checks ──────────────────────────────────────────────────────

def check_gridcell_stats_files(by_esm_nc, across_nc, tol=1e-6, cdf_tol=0.02, year_chunk=10,
                               verbose=True):
    """
    Consistency checks of a quantiles-by-ESM and a quantiles-across-ESM file of
    the same variable and scenario (every grid cell and year, streamed).

    Checks
      grid            same year/quantile/lat/lon in both files; lon -180..180 and
                      lat ascending; quantile levels ascending
      nan_pattern     per ESM and year the field is all finite or all NaN, and the
                      NaN years are a tail (an ESM that ends early), not gaps
      n_esm           across file's n_esm equals the ESMs with data in that year;
                      across file is NaN exactly where n_esm == 0
      monotonic       quantiles non-decreasing along `quantile` (both files)
      mean_in_range   mean within [lowest, highest] quantile (WARN only: possible
                      for very skewed cells, but should be very rare)
      pooled_mean     across mean == mean over ESMs of the by-ESM means (exact for
                      equal realisations per ESM)
      pooled_quant    the across quantiles are those of the pooled ESMs: at the
                      across value x_k of level q_k, the mean over ESMs of each
                      ESM's CDF (interpolated from its by-ESM quantiles) should be
                      q_k. Reports the mean |error| in probability, worst interior
                      level (the first and last level are skipped: the CDF is
                      clipped there); FAIL above `cdf_tol`.

    Returns a DataFrame (check, status PASS/WARN/FAIL, detail) and prints it.
    """
    rows = []

    def add(check, ok, detail, warn_only=False):
        rows.append({"check": check,
                     "status": "PASS" if ok else ("WARN" if warn_only else "FAIL"),
                     "detail": detail})

    with xr.open_dataset(by_esm_nc) as B, xr.open_dataset(across_nc) as A:
        var = _stat_var(B)
        if _stat_var(A) != var:
            raise ValueError(f"variables differ: {var} vs {_stat_var(A)}")
        vm = f"{var}_mean"
        bq_da = B[var].transpose("esm", "quantile", "year", "lat", "lon")
        bm_da = B[vm].transpose("esm", "year", "lat", "lon")
        aq_da = A[var].transpose("quantile", "year", "lat", "lon")
        am_da = A[vm].transpose("year", "lat", "lon")
        esms = [str(e) for e in B["esm"].values]
        years = B["year"].values
        q = B["quantile"].values
        E, Y = len(esms), len(years)

        # --- grid
        same = all(np.array_equal(B[c].values, A[c].values)
                   for c in ("year", "quantile", "lat", "lon"))
        lon, lat = B["lon"].values, B["lat"].values
        add("grid: same coords in both files", same, "year, quantile, lat, lon")
        add("grid: lon -180..180 ascending",
            bool(lon.min() >= -180 and lon.max() <= 180 and np.all(np.diff(lon) > 0)),
            f"lon {lon.min():g}..{lon.max():g}")
        add("grid: lat ascending", bool(np.all(np.diff(lat) > 0)),
            f"lat {lat.min():g}..{lat.max():g}")
        add("grid: quantile levels ascending", bool(np.all(np.diff(q) > 0)),
            ", ".join(f"{x:g}" for x in q))
        sb, sa = B.attrs.get("scenario"), A.attrs.get("scenario")
        add("grid: same scenario attribute", sb == sa, f"{sb!r} / {sa!r}")
        if not same:
            return _report(rows, verbose)

        n_esm_file = A["n_esm"].values if "n_esm" in A else None
        state = np.zeros((E, Y), dtype=int)        # 0 finite, 1 all NaN, 2 partial NaN
        across_bad_nan = []
        n_esm_bad = []
        nonmono_b = nonmono_a = 0
        mean_out_b = mean_out_a = 0
        n_cells_b = n_cells_a = 0
        pooled_mean_err = 0.0
        cdf_err_sum = np.zeros(max(len(q) - 2, 0))
        n_cdf = 0

        for y0 in range(0, Y, year_chunk):
            y1 = min(Y, y0 + year_chunk)
            bq = bq_da.isel(year=slice(y0, y1)).values           # [E, Q, y, H, W]
            bm = bm_da.isel(year=slice(y0, y1)).values           # [E, y, H, W]
            aq = aq_da.isel(year=slice(y0, y1)).values           # [Q, y, H, W]
            am = am_da.isel(year=slice(y0, y1)).values           # [y, H, W]

            for k in range(y1 - y0):
                yi = y0 + k
                ok = []
                for e in range(E):
                    nan_q, nan_m = np.isnan(bq[e, :, k]), np.isnan(bm[e, k])
                    if nan_q.all() and nan_m.all():
                        state[e, yi] = 1
                    elif nan_q.any() or nan_m.any():
                        state[e, yi] = 2
                    else:
                        ok.append(e)
                        nonmono_b += int((np.diff(bq[e, :, k], axis=0) < -tol).sum())
                        mean_out_b += int(((bm[e, k] < bq[e, 0, k] - tol)
                                           | (bm[e, k] > bq[e, -1, k] + tol)).sum())
                        n_cells_b += bm[e, k].size

                if n_esm_file is not None and int(n_esm_file[yi]) != len(ok):
                    n_esm_bad.append(int(years[yi]))
                a_nan = np.isnan(aq[:, k]).all() and np.isnan(am[k]).all()
                a_fin = np.isfinite(aq[:, k]).all() and np.isfinite(am[k]).all()
                if (not ok and not a_nan) or (ok and not a_fin):
                    across_bad_nan.append(int(years[yi]))
                if not ok or not a_fin:
                    continue

                nonmono_a += int((np.diff(aq[:, k], axis=0) < -tol).sum())
                mean_out_a += int(((am[k] < aq[0, k] - tol) | (am[k] > aq[-1, k] + tol)).sum())
                n_cells_a += am[k].size
                scale = max(1.0, float(np.abs(am[k]).max()))
                pooled_mean_err = max(pooled_mean_err, float(
                    np.abs(am[k] - bm[ok, k].mean(axis=0)).max()) / scale)
                if len(q) >= 3:
                    F = _mixture_cdf(bq[ok, :, k], aq[1:-1, k], q)  # [Q-2, H, W]
                    cdf_err_sum += np.abs(F - q[1:-1, None, None]).sum(axis=(1, 2))
                    n_cdf += F[0].size

        # --- NaN pattern
        partial = [(esms[e], int(years[i])) for e, i in zip(*np.where(state == 2))]
        add("nan_pattern: no partially-NaN fields", not partial,
            f"{len(partial)} (esm, year) fields" + (f", e.g. {partial[:3]}" if partial else ""))
        gaps, ends = [], []
        for e in range(E):
            nan_years = np.where(state[e] == 1)[0]
            if len(nan_years) and not np.array_equal(nan_years, np.arange(nan_years[0], Y)):
                gaps.append(esms[e])
            last = np.where(state[e] == 0)[0]
            ends.append(f"{esms[e]} {int(years[last[-1]]) if len(last) else 'none'}")
        add("nan_pattern: NaN years only at the end", not gaps,
            "last year with data: " + ", ".join(ends) + (f"; gaps in {gaps}" if gaps else ""))

        # --- across vs by-ESM
        if n_esm_file is not None:
            add("n_esm: matches ESMs with data", not n_esm_bad,
                f"{len(n_esm_bad)} years differ" + (f", e.g. {n_esm_bad[:5]}" if n_esm_bad else ""))
        else:
            add("n_esm: present in across file", False, "no n_esm variable", warn_only=True)
        add("n_esm: across NaN exactly where no ESM", not across_bad_nan,
            f"{len(across_bad_nan)} years" + (f", e.g. {across_bad_nan[:5]}" if across_bad_nan else ""))

        # --- statistics
        add("monotonic: by-ESM quantiles", nonmono_b == 0, f"{nonmono_b} decreasing steps")
        add("monotonic: across quantiles", nonmono_a == 0, f"{nonmono_a} decreasing steps")
        add("mean_in_range: by-ESM", mean_out_b == 0,
            f"{mean_out_b} of {n_cells_b} cells outside [p{100*q[0]:g}, p{100*q[-1]:g}]",
            warn_only=True)
        add("mean_in_range: across", mean_out_a == 0,
            f"{mean_out_a} of {n_cells_a} cells outside [p{100*q[0]:g}, p{100*q[-1]:g}]",
            warn_only=True)
        add("pooled_mean: across = mean of by-ESM means", pooled_mean_err < 1e-5,
            f"max relative error {pooled_mean_err:.2e}")
        if n_cdf:
            err = cdf_err_sum / n_cdf
            w = int(np.argmax(err))
            add("pooled_quant: across = quantiles of pooled ESMs", err[w] < cdf_tol,
                f"mean |CDF error| worst at q={q[1 + w]:g}: {err[w]:.4f} "
                f"(all interior levels: {', '.join(f'{x:.3f}' for x in err)})")

    return _report(rows, verbose)


def _mixture_cdf(bq, x, q):
    """Mean over ESMs of each ESM's CDF at x, piecewise linear between its quantiles.

    bq [E, Q, H, W] by-ESM quantiles at levels q; x [K, H, W] -> [K, H, W],
    clipped to [q[0], q[-1]] outside the quantile range.
    """
    E, Q = bq.shape[:2]
    out = np.empty(x.shape, dtype=float)
    qq = np.asarray(q, dtype=float)
    for i in range(x.shape[0]):
        xi = x[i][None]                                              # [1, H, W]
        j = (bq <= xi[:, None]).sum(axis=1)                          # [E, H, W] in 0..Q
        jl, jh = np.clip(j - 1, 0, Q - 1), np.clip(j, 0, Q - 1)
        lo = np.take_along_axis(bq, jl[:, None], axis=1)[:, 0]
        hi = np.take_along_axis(bq, jh[:, None], axis=1)[:, 0]
        frac = np.where(hi > lo, (xi - lo) / np.where(hi > lo, hi - lo, 1.0), 0.0)
        F = qq[jl] + np.clip(frac, 0.0, 1.0) * (qq[jh] - qq[jl])
        out[i] = F.mean(axis=0)
    return out


def _report(rows, verbose):
    df = pd.DataFrame(rows)
    if verbose:
        with pd.option_context("display.max_colwidth", 120, "display.width", 200):
            print(df.to_string(index=False))
        n = df["status"].value_counts()
        print(f"\n{n.get('PASS', 0)} PASS, {n.get('WARN', 0)} WARN, {n.get('FAIL', 0)} FAIL")
    return df


# ── 1. maps ──────────────────────────────────────────────────────────────────

def _period_mean(da, years):
    sel = da.sel(year=da["year"][(da["year"] >= years[0]) & (da["year"] <= years[1])])
    n = sel.notnull().any([d for d in sel.dims if d in ("lat", "lon")]).sum("year")
    return sel.mean("year", skipna=True), n


def plot_gridcell_maps(by_esm_nc, across_nc, period=(2081, 2100), spread=(0.05, 0.95),
                       ref_nc=None, out_png=None, coastlines=True, robust=98):
    """
    Maps of the mean and the quantile spread over `period`, one column per ESM
    and one for all ESMs pooled.

    Rows: mean; spread p{hi} - p{lo}; and, if `ref_nc` (a reference file in the
    quantiles-across-ESM layout) is given, the reference mean and ours minus it.
    tas in K. pr shown as % change of the ratio to the baseline: mean
    100 (exp(mean log ratio) - 1) (geometric mean), spread 100 (exp(p_hi) - exp(p_lo)).
    ESMs without data in part of the period are averaged over the years they
    have (n years in the title).
    coastlines  draw coastlines (needs cartopy and Natural Earth data; plain
                axes without cartopy).
    robust      colour limits from this percentile of |values|.
    Returns the figure.
    """
    import matplotlib.pyplot as plt
    try:
        import cartopy.crs as ccrs
    except ImportError:
        ccrs = None

    with xr.open_dataset(by_esm_nc) as B, xr.open_dataset(across_nc) as A:
        var = _stat_var(B)
        lo, hi = spread
        cols = [str(e) for e in B["esm"].values] + ["all ESMs"]
        means, spreads, nyrs = [], [], []
        for src, idx in [(B, {"esm": e}) for e in range(B.sizes["esm"])] + [(A, {})]:
            m, n = _period_mean(src[f"{var}_mean"].isel(idx).load(), period)
            q = src[var].isel(idx).sel(quantile=[lo, hi], method="nearest").load()
            qm, _ = _period_mean(q, period)
            means.append(m)
            spreads.append(qm.isel(quantile=1) - qm.isel(quantile=0) if var == "tas" else
                           np.exp(qm.isel(quantile=1)) - np.exp(qm.isel(quantile=0)))
            nyrs.append(int(n))
        q_lo = float(A["quantile"].sel(quantile=lo, method="nearest"))
        q_hi = float(A["quantile"].sel(quantile=hi, method="nearest"))

        ref_m = None
        if ref_nc is not None:
            with xr.open_dataset(ref_nc) as R:
                ref_m, _ = _period_mean(R[f"{var}_mean"].load(), period)
            if float(ref_m["lon"].max()) > 180:
                ref_m = ref_m.assign_coords(lon=((ref_m["lon"] + 180) % 360) - 180).sortby("lon")
            ref_m, ours = xr.align(ref_m, means[-1], join="inner")
            if ref_m.size == 0:
                raise ValueError("reference grid does not overlap the SCALES-MESH grid")

    if var == "pr":
        to_plot = lambda x: 100.0 * (np.exp(x) - 1.0)          # noqa: E731
        means = [to_plot(m) for m in means]
        spreads = [100.0 * s for s in spreads]
        unit_m, unit_s, cmap_m = "% change (geometric mean)", "% points", "BrBG"
        if ref_m is not None:
            ref_m, ours = to_plot(ref_m), to_plot(ours)
    else:
        unit_m, unit_s, cmap_m = "K", "K", "RdBu_r"

    if ccrs is not None and coastlines:
        # cartopy downloads Natural Earth on first use, at draw time; fails offline
        try:
            from cartopy.io import shapereader
            shapereader.natural_earth(resolution="110m", category="physical", name="coastline")
        except Exception as err:                               # noqa: BLE001
            print(f"[warn] no coastlines ({type(err).__name__}: {err})", flush=True)
            coastlines = False

    n_rows = 2 + (ref_m is not None)
    sub_kw = {"projection": ccrs.Robinson()} if ccrs is not None else {}
    fig, axes = plt.subplots(n_rows, len(cols), figsize=(3.6 * len(cols), 2.3 * n_rows + 0.6),
                             subplot_kw=sub_kw, squeeze=False)

    def draw(ax, da, vmin, vmax, cmap, title):
        kw = dict(vmin=vmin, vmax=vmax, cmap=cmap, shading="auto")
        if ccrs is not None:
            kw["transform"] = ccrs.PlateCarree()
            ax.set_global()
            if coastlines:
                ax.coastlines(lw=0.4)
        else:
            ax.set_aspect("equal")
        im = ax.pcolormesh(da["lon"].values, da["lat"].values, da.values, **kw)
        ax.set_title(title, fontsize=9)
        return im

    def lim(arrs):
        v = np.concatenate([np.abs(np.asarray(a)).ravel() for a in arrs])
        v = v[np.isfinite(v)]
        return float(np.percentile(v, robust)) if v.size else 1.0

    vm = lim(means)
    vs = lim(spreads)
    # diverging scale around 0 only if there are negative values (e.g. no tas cooling)
    has_neg = any(float(np.nanmin(np.asarray(m))) < 0 for m in means if np.isfinite(m).any())
    vm_lo = -vm if has_neg else 0.0
    if not has_neg and var == "tas":
        cmap_m = "Reds"
    for j, c in enumerate(cols):
        t = f"{c} (n={nyrs[j]} yr)" if nyrs[j] != period[1] - period[0] + 1 else c
        im_m = draw(axes[0, j], means[j], vm_lo, vm, cmap_m, f"{t}\nmean")
        im_s = draw(axes[1, j], spreads[j], 0, vs, "viridis",
                    f"p{100*q_hi:g} - p{100*q_lo:g}")
    fig.colorbar(im_m, ax=axes[0].tolist(), shrink=0.8, label=f"{var} {unit_m}")
    fig.colorbar(im_s, ax=axes[1].tolist(), shrink=0.8, label=f"{var} spread {unit_s}")

    if ref_m is not None:
        diff = ours - ref_m
        vd = lim([diff])
        im_r = draw(axes[2, 0], ref_m, vm_lo, vm, cmap_m, "reference mean")
        im_d = draw(axes[2, 1], diff, -vd, vd, "RdBu_r" if var == "tas" else "BrBG",
                    "all ESMs - reference")
        for ax in axes[2, 2:]:
            ax.set_visible(False)
        fig.colorbar(im_d, ax=axes[2].tolist(), shrink=0.8, label=f"difference {unit_m}")

    fig.suptitle(f"{var}, {period[0]}-{period[1]} mean", fontsize=11)
    if out_png:
        fig.savefig(out_png, dpi=150, bbox_inches="tight")
        print(f"Saved -> {out_png}", flush=True)
    return fig


# ── 3. global mean vs GSAT ───────────────────────────────────────────────────

def global_mean(da):
    """Area-weighted (cos lat) global mean over lat/lon of a regular-grid field."""
    w = np.cos(np.deg2rad(da["lat"]))
    return da.weighted(w).mean(("lat", "lon"))


def plot_global_mean_vs_gsat(by_esm_nc, gsat, gsat_years, gsat_members=None, realisations=None,
                             gsat_baseline=None, band=(0.05, 0.95), out_png=None):
    """
    Area-weighted global mean of tas_mean per ESM against the GSAT that forced SCALES.

    by_esm_nc     tas quantiles-by-ESM file. Its tas_mean is the mean over
                  realisations, so its global mean is the realisation mean of the
                  global means (both are linear), and should follow the GSAT mean.
    gsat          [T, M] GSAT (e.g. from FastMIPPhase3.get_gsat; monthly with the
                  annual value repeated is fine, annual means are taken).
    gsat_years    year of each of the T rows (e.g. times["year"].values).
    gsat_members, realisations
                  optional: the M member names of gsat and the realisation names
                  in the SCALES files (concat file's `realisation` coord); gsat is
                  then cut to those realisations, so both sides average the same
                  members.
    gsat_baseline optional (y0, y1): subtract the GSAT mean over these years
                  (e.g. (1850, 1900), the baseline of the tas anomalies) if the
                  GSAT is not already relative to it.
    band          GSAT member quantile band to shade.

    Top: GSAT mean and band, global mean per ESM. Bottom: global mean - GSAT mean
    per ESM. Returns (fig, DataFrame of annual global means, GSAT mean and the
    differences).
    """
    import matplotlib.pyplot as plt

    gsat = np.asarray(gsat, dtype=float)
    if gsat.ndim == 1:
        gsat = gsat[:, None]
    gsat_years = np.asarray(gsat_years).astype(int)
    if len(gsat_years) != gsat.shape[0]:
        raise ValueError(f"{len(gsat_years)} years for {gsat.shape[0]} GSAT rows")
    if realisations is not None:
        if gsat_members is None:
            raise ValueError("realisations given: pass gsat_members too")
        pos = {str(m): i for i, m in enumerate(gsat_members)}
        missing = [str(r) for r in realisations if str(r) not in pos]
        if missing:
            raise KeyError(f"{len(missing)} realisations not in gsat_members, e.g. {missing[:3]}")
        gsat = gsat[:, [pos[str(r)] for r in realisations]]

    g = pd.DataFrame(gsat).groupby(gsat_years).mean()              # [Y, M] annual
    if gsat_baseline is not None:
        b = g.loc[gsat_baseline[0]:gsat_baseline[1]]
        if b.empty:
            raise ValueError(f"no GSAT years in baseline {gsat_baseline}")
        g = g - b.mean(axis=0)
    g_mean = g.mean(axis=1)
    g_lo, g_hi = g.quantile(band[0], axis=1), g.quantile(band[1], axis=1)

    with xr.open_dataset(by_esm_nc) as B:
        if "tas_mean" not in B:
            raise KeyError(f"{by_esm_nc} has no tas_mean")
        gm = global_mean(B["tas_mean"].load())                    # [esm, year]
        esms = [str(e) for e in B["esm"].values]
        years = B["year"].values.astype(int)

    df = pd.DataFrame({"year": years}).set_index("year")
    df["gsat_mean"] = g_mean.reindex(years).values
    for i, e in enumerate(esms):
        df[e] = gm.isel(esm=i).values
        df[f"{e}-gsat"] = df[e] - df["gsat_mean"]

    fig, (ax0, ax1) = plt.subplots(2, 1, figsize=(10, 7), sharex=True,
                                   gridspec_kw={"height_ratios": [2, 1]})
    yr = g.index.values
    sel = (yr >= years.min()) & (yr <= years.max())
    ax0.fill_between(yr[sel], g_lo.values[sel], g_hi.values[sel], color="0.8",
                     label=f"GSAT p{100*band[0]:g}-p{100*band[1]:g} ({g.shape[1]} members)")
    ax0.plot(yr[sel], g_mean.values[sel], color="k", lw=2.5, label="GSAT mean (forcing)")
    colors = plt.cm.tab10(np.arange(len(esms)) % 10)
    for e, c in zip(esms, colors):
        ax0.plot(years, df[e], color=c, lw=1.3, label=f"{e} global mean tas")
        d = df[f"{e}-gsat"]
        ax1.plot(years, d, color=c, lw=1.3,
                 label=f"{e}: mean {np.nanmean(d):+.2f} K, max |.| {np.nanmax(np.abs(d)):.2f} K")
    ax1.axhline(0, color="k", lw=0.8)
    ax0.set_ylabel("K")
    ax1.set_ylabel("global mean - GSAT [K]")
    ax1.set_xlabel("year")
    ax0.set_title("Global mean of tas_mean (cos-lat weighted) vs forcing GSAT")
    ax0.legend(fontsize=8)
    ax1.legend(fontsize=7, ncol=2)
    for ax in (ax0, ax1):
        ax.grid(alpha=0.3)
    fig.tight_layout()
    if out_png:
        fig.savefig(out_png, dpi=150, bbox_inches="tight")
        print(f"Saved -> {out_png}", flush=True)
    return fig, df


# ── single grid cell time series ─────────────────────────────────────────────

def _nearest_cell(ds, lat, lon):
    """Nearest grid cell, with lon matched in the file's convention (-180..180 or 0..360)."""
    lons = ds["lon"].values
    lon = float(lon)
    lon = ((lon + 180.0) % 360.0) - 180.0 if lons.min() < 0 else lon % 360.0
    i = int(np.abs(ds["lat"].values - float(lat)).argmin())
    dlon = np.abs(((lons - lon) + 180.0) % 360.0 - 180.0)
    j = int(dlon.argmin())
    return i, j


def plot_gridcell(nc, lat, lon, bands=((0.01, 0.99), (0.05, 0.95), (0.17, 0.83)),
                  pooled=True, n_realisations=0, years=None, out_png=None, seed=0):
    """
    Time series at the grid cell nearest to (lat, lon): mean, median and
    quantile bands over the realisations, one panel per ESM.

    nc               any SCALES-MESH gridcell file:
                     - selected-realisations (esm, realisation, year, lat, lon)
                       or a single-ESM file (realisation, year, lat, lon) from
                       `mesh_to_annual_mm_files` / `_anomaly_files`:
                       statistics computed here over the realisations;
                     - quantiles-by-ESM / quantiles-across-ESM files: the
                       stored quantiles and {var}_mean are plotted (bands must
                       be quantile levels in the file).
    lat, lon         degrees; lon in either -180..180 or 0..360.
    bands            (low, high) quantile pairs, drawn from wide/light to
                     narrow/dark.
    pooled           selected-realisations files with several ESMs: extra
                     panel with all ESMs' realisations pooled.
    n_realisations   also draw this many random single realisations (thin).
    years            (first, last) to restrict the x axis.
    For a multi-variable file (tas, pr from `mesh_to_annual_mm_files`) one row
    of panels per variable is drawn. Returns the figure.
    """
    import matplotlib.pyplot as plt
    from matplotlib.ticker import MaxNLocator

    ds = xr.open_dataset(nc)
    i, j = _nearest_cell(ds, lat, lon)
    cell = ds.isel(lat=i, lon=j)
    if years is not None:
        cell = cell.sel(year=slice(*years))
    clat, clon = float(ds["lat"][i]), float(ds["lon"][j])

    variables = [v for v in ("tas", "pr") if v in cell and "year" in cell[v].dims]
    if not variables:
        raise ValueError(f"no tas/pr variable with a year dim in {nc}")

    # panels: list of (title, dict(var -> stats DataArray with 'stat' coords))
    def stats_from_members(da):
        x = da.values  # [realisation, year] (NaN where an ESM has no data)
        with warnings.catch_warnings():           # all-NaN years of shorter ESMs
            warnings.simplefilter("ignore", RuntimeWarning)
            qs = sorted({q for b in bands for q in b} | {0.5})
            qv = np.nanquantile(x, qs, axis=0)
            return {"q": dict(zip(qs, qv)), "mean": np.nanmean(x, axis=0),
                    "members": x}

    def stats_from_file(da, mean):
        qs = da["quantile"].values
        out = {"q": {}, "mean": mean.values, "members": None}
        for q in sorted({q for b in bands for q in b} | {0.5}):
            k = np.where(np.isclose(qs, q))[0]
            if len(k):
                out["q"][q] = da.isel(quantile=int(k[0])).values
            else:
                print(f"[warn] quantile {q} not in {nc}", flush=True)
        return out

    panels = {}
    for var in variables:
        da = cell[var]
        if "quantile" in da.dims:
            mean = (cell[f"{var}_mean"] if f"{var}_mean" in cell
                    else xr.full_like(da.isel(quantile=0, drop=True), np.nan))
            if "esm" in da.dims:
                for e in da["esm"].values:
                    panels.setdefault(str(e), {})[var] = stats_from_file(
                        da.sel(esm=e), mean.sel(esm=e))
            else:
                panels.setdefault("across ESMs", {})[var] = stats_from_file(da, mean)
        else:
            if "esm" in da.dims:
                for e in da["esm"].values:
                    panels.setdefault(str(e), {})[var] = stats_from_members(
                        da.sel(esm=e).transpose("realisation", "year"))
                if pooled and da.sizes["esm"] > 1:
                    allm = da.transpose("esm", "realisation", "year").values.reshape(
                        -1, da.sizes["year"])
                    panels.setdefault("all ESMs pooled", {})[var] = stats_from_members(
                        xr.DataArray(allm, dims=("realisation", "year")))
            else:
                name = str(ds.attrs.get("esm", "realisations"))
                panels.setdefault(name, {})[var] = stats_from_members(
                    da.transpose("realisation", "year"))

    yrs = cell["year"].values
    names = list(panels)
    n_col = min(3, len(names))
    n_row_per_var = int(np.ceil(len(names) / n_col))
    fig, axes = plt.subplots(n_row_per_var * len(variables), n_col,
                             figsize=(5.2 * n_col, 3.4 * n_row_per_var * len(variables)),
                             squeeze=False, sharex=True)
    rng = np.random.default_rng(seed)
    alphas = np.linspace(0.15, 0.4, len(bands))
    for vi, var in enumerate(variables):
        units = ds[var].attrs.get("units", "")
        for k, name in enumerate(names):
            ax = axes[vi * n_row_per_var + k // n_col, k % n_col]
            st = panels[name].get(var)
            if st is None:
                ax.set_visible(False)
                continue
            for (lo, hi), a in zip(bands, alphas):
                if lo in st["q"] and hi in st["q"]:
                    ax.fill_between(yrs, st["q"][lo], st["q"][hi], color="C0", alpha=a,
                                    lw=0, label=f"{lo:g}-{hi:g}")
            if st["members"] is not None and n_realisations:
                pick = rng.choice(len(st["members"]),
                                  min(n_realisations, len(st["members"])), replace=False)
                for m in pick:
                    ax.plot(yrs, st["members"][m], color="grey", lw=0.5, alpha=0.6)
            if 0.5 in st["q"]:
                ax.plot(yrs, st["q"][0.5], color="C0", lw=1.6, label="median")
            ax.plot(yrs, st["mean"], color="C3", lw=1.2, ls="--", label="mean")
            if not (var == "pr" and units == "mm/day"):   # anomaly / log ratio: 0 = baseline
                ax.axhline(0, color="k", lw=0.5)
            ax.xaxis.set_major_locator(MaxNLocator(integer=True))
            ax.set_title(f"{var}  {name}", fontsize=10)
            ax.set_ylabel(units)
            ax.grid(alpha=0.3)
        for k in range(len(names), n_row_per_var * n_col):
            axes[vi * n_row_per_var + k // n_col, k % n_col].set_visible(False)
    axes[0, 0].legend(fontsize=7, loc="upper left")
    scen = ds.attrs.get("scenario", "")
    fig.suptitle(f"{os.path.basename(nc)}\n{scen}  cell lat {clat:.2f}, lon {clon:.2f} "
                 f"(requested {lat}, {lon})", fontsize=10)
    fig.tight_layout()
    if out_png:
        fig.savefig(out_png, dpi=130)
        print(f"Saved -> {out_png}", flush=True)
    ds.close()
    return fig


# ── non-finite values ────────────────────────────────────────────────────────

def find_nonfinite(nc, var=None, verbose=True):
    """
    Where a gridcell file holds NaN / inf: counts per ESM and year (streamed,
    one year at a time).

    nc    selected-realisations, per-ESM or quantile file.
    var   variable (default: tas or pr, whichever is in the file).
    Returns a DataFrame with columns esm, year, n_nan, n_posinf, n_neginf,
    n_total, all_nan (True = the whole year is missing, e.g. an ESM that ends
    earlier than the others); only rows with non-finite values.
    """
    with xr.open_dataset(nc) as ds:
        if var is None:
            var = next(v for v in ("pr", "tas") if v in ds)
        da = ds[var]
        esms = [str(e) for e in da["esm"].values] if "esm" in da.dims else [None]
        rows = []
        for e in esms:
            de = da.sel(esm=e) if e is not None else da
            for y in de["year"].values:
                x = de.sel(year=y).values
                n_nan, n_pi, n_ni = (int(np.isnan(x).sum()), int(np.isposinf(x).sum()),
                                     int(np.isneginf(x).sum()))
                if n_nan or n_pi or n_ni:
                    rows.append(dict(esm=e, year=int(y), n_nan=n_nan, n_posinf=n_pi,
                                     n_neginf=n_ni, n_total=x.size,
                                     all_nan=bool(n_nan == x.size)))
    df = pd.DataFrame(rows, columns=["esm", "year", "n_nan", "n_posinf", "n_neginf",
                                     "n_total", "all_nan"])
    if verbose:
        if df.empty:
            print(f"{os.path.basename(nc)}:{var}: all values finite")
        for e, g in df.groupby("esm", dropna=False):
            full, part = g[g.all_nan], g[~g.all_nan]
            msg = f"{os.path.basename(nc)}:{var} {e}:"
            if len(full):
                msg += f" {len(full)} whole years NaN ({full.year.min()}-{full.year.max()})"
            if len(part):
                msg += (f" {len(part)} years with scattered NaN/inf "
                        f"({part.year.min()}-{part.year.max()}; nan {part.n_nan.sum()}, "
                        f"+inf {part.n_posinf.sum()}, -inf {part.n_neginf.sum()})")
            print(msg)
    return df


# ── negative pr in the monthly mesh ──────────────────────────────────────────

def diagnose_negative_pr(mesh, pr_channel=1, tas_channel=0, lat=None, lon=None,
                         member_names=None, start_year=None, pr_limits=(-1.0, 60.0),
                         tas_limits=(180.0, 340.0), member_chunk=16, top=10, verbose=True):
    """
    How many monthly pr values of a mesh [T, M, C, H, W] are negative, how
    negative, and where (in mm/day; the mesh is in kg m-2 s-1), and which
    realisations hold implausible values (blow-ups).

    Also prints the range of both channels, to catch a channel mix-up or pr
    that is not absolute (anomaly / normalised).
    lat, lon      grid of the mesh (default the 2.5 deg grid of run_scales_2_mesh).
    member_names  M realisation names (default 0..M-1).
    start_year    year of the first month (assumed January), to report years;
                  default: years counted from 0.
    pr_limits     (low, high) mm/day; monthly pr outside is an outlier.
    tas_limits    (low, high) K; monthly tas outside is an outlier.
    Returns a dict with the summary, a DataFrame `top_cells` of the cells with
    the most negative months, `members` (outliers per realisation: counts,
    min/max of pr and tas, first and last outlier year, sorted by count) and
    `outlier_years` (outlier count per year).
    """
    T, M, C, H, W = mesh.shape
    if lat is None or lon is None:
        lat = np.arange(-88.75, 90.0, 2.5)
        lon = np.arange(1.25, 360.0, 2.5)
    names = np.asarray(member_names if member_names is not None else np.arange(M))
    if len(names) != M:
        raise ValueError(f"{len(names)} member names for M = {M}")
    year_of = (start_year or 0) + np.arange(T) // 12
    n_tot = T * M * H * W
    n_neg = n_nan = 0
    cnt_cell = np.zeros((H, W), np.int64)
    cnt_month = np.zeros(T, np.int64)
    mean_cell = np.zeros((H, W))
    edges = np.array([-np.inf, -1.0, -0.1, -0.01, -1e-3, -1e-6, 0.0])  # mm/day
    hist = np.zeros(len(edges) - 1, np.int64)
    # per member
    mem = {k: np.zeros(M, np.int64) for k in ("n_pr_low", "n_pr_high", "n_tas_low",
                                              "n_tas_high", "n_bad_months")}
    mem.update({k: np.full(M, np.nan) for k in ("pr_min", "pr_max", "tas_min", "tas_max")})
    first_bad, last_bad = np.full(M, -1), np.full(M, -1)
    bad_time = np.zeros(T, np.int64)
    bad_cell = np.zeros((H, W), np.int64)
    for m0 in range(0, M, member_chunk):
        m1 = min(M, m0 + member_chunk)
        p = np.asarray(mesh[:, m0:m1, pr_channel], dtype=np.float64) * 86400.0  # [T, m, H, W]
        t = np.asarray(mesh[:, m0:m1, tas_channel], dtype=np.float64)
        n_nan += int(np.isnan(p).sum())
        neg = p < 0
        n_neg += int(neg.sum())
        cnt_cell += neg.sum(axis=(0, 1))
        cnt_month += neg.sum(axis=(1, 2, 3))
        mean_cell += np.nansum(p, axis=(0, 1))
        hist += np.histogram(p[neg], bins=edges)[0]
        # outliers per member
        lo_p, hi_p = p < pr_limits[0], p > pr_limits[1]
        lo_t, hi_t = t < tas_limits[0], t > tas_limits[1]
        mem["n_pr_low"][m0:m1] = lo_p.sum(axis=(0, 2, 3))
        mem["n_pr_high"][m0:m1] = hi_p.sum(axis=(0, 2, 3))
        mem["n_tas_low"][m0:m1] = lo_t.sum(axis=(0, 2, 3))
        mem["n_tas_high"][m0:m1] = hi_t.sum(axis=(0, 2, 3))
        mem["pr_min"][m0:m1] = np.nanmin(p, axis=(0, 2, 3))
        mem["pr_max"][m0:m1] = np.nanmax(p, axis=(0, 2, 3))
        mem["tas_min"][m0:m1] = np.nanmin(t, axis=(0, 2, 3))
        mem["tas_max"][m0:m1] = np.nanmax(t, axis=(0, 2, 3))
        bad = lo_p | hi_p | lo_t | hi_t
        bad_tm = bad.any(axis=(2, 3))                     # [T, m]
        mem["n_bad_months"][m0:m1] = bad_tm.sum(axis=0)
        for k in range(m1 - m0):
            idx = np.flatnonzero(bad_tm[:, k])
            if len(idx):
                first_bad[m0 + k], last_bad[m0 + k] = idx[0], idx[-1]
        bad_time += bad.sum(axis=(1, 2, 3))
        bad_cell += bad.sum(axis=(0, 1))
    mean_cell /= T * M
    pmin, pmax = np.nanmin(mem["pr_min"]), np.nanmax(mem["pr_max"])
    tmin, tmax = np.nanmin(mem["tas_min"]), np.nanmax(mem["tas_max"])

    labels = ["< -1", "-1 .. -0.1", "-0.1 .. -0.01", "-0.01 .. -1e-3", "-1e-3 .. -1e-6",
              "-1e-6 .. 0"]
    order = np.argsort(cnt_cell, axis=None)[::-1][:top]
    ii, jj = np.unravel_index(order, cnt_cell.shape)
    cells = pd.DataFrame({"lat": lat[ii], "lon": lon[jj], "n_neg": cnt_cell[ii, jj],
                          "frac_of_cell": cnt_cell[ii, jj] / (T * M),
                          "mean_pr_mm_day": mean_cell[ii, jj]})
    cal = np.arange(T) % 12      # assumes the series starts in January
    by_cal_month = np.array([cnt_month[cal == k].sum() for k in range(12)])

    members = pd.DataFrame({"member": names, **mem})
    members["n_outliers"] = (members.n_pr_low + members.n_pr_high
                             + members.n_tas_low + members.n_tas_high)
    members["first_outlier_year"] = np.where(first_bad >= 0, year_of[first_bad], -1)
    members["last_outlier_year"] = np.where(last_bad >= 0, year_of[last_bad], -1)
    members = members.sort_values("n_outliers", ascending=False).reset_index(drop=True)
    yrs = np.unique(year_of)
    outlier_years = pd.Series([bad_time[year_of == y].sum() for y in yrs], index=yrs,
                              name="n_outliers")
    bi, bj = np.unravel_index(np.argsort(bad_cell, axis=None)[::-1][:top], bad_cell.shape)
    bad_cells = pd.DataFrame({"lat": lat[bi], "lon": lon[bj], "n_outliers": bad_cell[bi, bj]})
    bad_cells = bad_cells[bad_cells.n_outliers > 0]

    out = dict(n_total=n_tot, n_negative=n_neg, frac_negative=n_neg / n_tot, n_nan=n_nan,
               pr_range_mm_day=(pmin, pmax), tas_range=(tmin, tmax),
               cells_ever_negative=int((cnt_cell > 0).sum()), n_cells=H * W,
               hist=dict(zip(labels, hist.tolist())),
               neg_by_calendar_month=by_cal_month, top_cells=cells,
               members=members, outlier_years=outlier_years, outlier_cells=bad_cells)
    if verbose:
        print(f"mesh {mesh.shape}: {n_neg} of {n_tot} monthly pr values negative "
              f"({n_neg / n_tot:.3%}), {n_nan} NaN")
        print(f"pr range {pmin:.4g} .. {pmax:.4g} mm/day   tas range {tmin:.4g} .. {tmax:.4g}"
              "  (expect pr ~0..50 mm/day, tas ~200..320 K if absolute)")
        print(f"grid cells with any negative month: {out['cells_ever_negative']} of {H * W}")
        print("negative values by size (mm/day):")
        for k, v in out["hist"].items():
            print(f"  {k:>16}: {v:>12} ({v / max(n_neg, 1):.1%})")
        print("negatives per calendar month (Jan..Dec):", by_cal_month.tolist())
        print(f"cells with the most negative months:\n{cells.to_string(index=False)}")

        n_out = int(members.n_outliers.sum())
        print(f"\noutliers (pr outside {pr_limits} mm/day or tas outside {tas_limits} K): "
              f"{n_out} values")
        if n_out:
            hit = members[members.n_outliers > 0]
            share = hit.n_outliers.iloc[0] / n_out
            print(f"  in {len(hit)} of {M} realisations; the worst one "
                  f"({hit.member.iloc[0]}) holds {share:.1%} of them")
            cols = ["member", "n_outliers", "n_bad_months", "first_outlier_year",
                    "last_outlier_year", "pr_min", "pr_max", "tas_min", "tas_max"]
            print(hit[cols].head(top).to_string(index=False, float_format="%.4g"))
            yrs_hit = outlier_years[outlier_years > 0]
            print(f"  years with outliers: {len(yrs_hit)} of {len(yrs)} "
                  f"({yrs_hit.index.min()}-{yrs_hit.index.max()}); most in "
                  + ", ".join(f"{y} ({n})" for y, n in
                              yrs_hit.sort_values(ascending=False).head(5).items()))
            print(f"  cells with the most outliers:\n{bad_cells.to_string(index=False)}")
    return out
