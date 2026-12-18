"""Load FastMIP phase-3 GSAT CSVs and turn them into SCALES forcing input.

The CSVs are in wide IAMC-like format:
    model, scenario, region, variable, unit, ensemble_member, climate_model,
    calibration, '1750', ..., '2501'

Usage
-----
    from fastmip_phase3_data import FastMIPPhase3

    fm = FastMIPPhase3(["file1.csv", "file2.csv"])   # or a single path
    inv = fm.inventory()                             # what is available
    gsat, times, members = fm.get_gsat("ssp245", "MAGICCv7.6", "default")
    # gsat:    np.ndarray [T, M]  (monthly, each annual value repeated 12x)
    # times:   pd.DataFrame with columns year, month, time (decimal year), length T
    # members: list of ensemble_member names, length M
"""

from __future__ import annotations

import warnings
from pathlib import Path
from typing import Iterable

import numpy as np
import pandas as pd

ID_COLS = [
    "model", "scenario", "region", "variable", "unit",
    "ensemble_member", "climate_model", "calibration",
]
KEY_COLS = ["scenario", "climate_model", "calibration"]


METADATA_KEYS = ("author", "emulator", "emulator_version", "training_declaration",
                 "ESM_input_version")
DEFAULT_EMULATOR = "SCALES"
DEFAULT_EMULATOR_VERSION = "v2"

# Training data of the SCALES v2 (scales_dit) model used for the FastMIP runs:
# the scales_dit scenario list (proto_scales/scales_dit/configs/multi_esm.yaml)
# with ssp126 added and ssp245 removed. Every run is preceded by its baseline run
# (historical for SSPs, piControl otherwise; prepare_data.process_scenarios).
SCALES_TRAINING_ESMS = ("ACCESS-ESM1-5", "CanESM5", "IPSL-CM6A-LR", "MIROC6", "MPI-ESM1-2-LR")
SCALES_TRAINING_SCENARIOS = (
    "ssp126", "ssp370", "ssp460", "ssp585", "ssp534-over", "abrupt-4xco2",
    "esm-1pct-brch-750pgc-from-025", "esm-1pct-brch-1000pgc-from-025",
    "esm-1pct-brch-2000pgc-from-025",
    "flat10-from-025", "flat10-zec-from-025", "flat10-cdr-from-025",
)
SCALES_HELD_OUT_SCENARIOS = ("ssp245", "ssp119")
DEFAULT_TRAINING_DECLARATION = (
    f"{DEFAULT_EMULATOR} {DEFAULT_EMULATOR_VERSION} (scales_dit) trained on monthly regional (IPCC AR6) "
    f"tas and pr anomalies of the CMIP6 ESMs {', '.join(SCALES_TRAINING_ESMS)}, "
    f"all available members of the experiments {', '.join(SCALES_TRAINING_SCENARIOS)} "
    "(where an ESM provides them), each preceded by its baseline run (historical for "
    "SSPs, piControl otherwise). Not in the training data: "
    f"{', '.join(SCALES_HELD_OUT_SCENARIOS)}. "
    "Overshoot, flat10, ZECMIP or CDR runs seen in training: YES - overshoot "
    "(ssp534-over, flat10-cdr-from-025), flat10 (flat10-from-025, flat10-zec-from-025, "
    "flat10-cdr-from-025), ZECMIP (esm-1pct-brch-750/1000/2000pgc-from-025) and CDR / "
    "net-negative emissions (flat10-cdr-from-025, ssp534-over)."
)


def reference_period(coord) -> str:
    """First to last time step of a year (int) or cftime/datetime time coordinate:
    "2015-2100" for years, "2015-01 to 2100-12" for monthly times."""
    v = np.asarray(coord.values if hasattr(coord, "values") else coord)
    if v.size == 0:
        return "not specified"
    if np.issubdtype(v.dtype, np.integer):
        return f"{int(v.min())}-{int(v.max())}"
    first, last = min(v), max(v)
    return f"{first.year:04d}-{first.month:02d} to {last.year:04d}-{last.month:02d}"


def _file_metadata(n_realisations: int, period: str, inherited: dict | None = None,
                   defaults: dict | None = None, **given) -> dict:
    """Global attributes author, date, emulator, emulator_version,
    reference_period, n_realisations, training_declaration, ESM_input_version.

    period:     reference_period, from the time axis of the data written.

    given:      values passed by the caller (None = not given).
    inherited:  attributes of the input file; used where a value is not given.
    defaults:   used where a value is neither given nor inherited
                (emulator "SCALES", emulator_version "v2", training_declaration
                DEFAULT_TRAINING_DECLARATION).
    Values found nowhere are written as "not specified", with a warning.
    date is today's date (ISO), the creation date of the file.
    """
    import datetime

    inherited = inherited or {}
    defaults = {"emulator": DEFAULT_EMULATOR, "emulator_version": DEFAULT_EMULATOR_VERSION,
                "training_declaration": DEFAULT_TRAINING_DECLARATION, **(defaults or {})}
    meta, missing = {}, []
    for key in METADATA_KEYS:
        val = given.get(key)
        if val is None:
            val = inherited.get(key)
        if val is None:
            val = defaults.get(key)
        if val is None or val == "not specified":
            missing.append(key)
            val = "not specified"
        meta[key] = str(val)
    if missing:
        warnings.warn(f"metadata not given, written as 'not specified': {missing}")
    return {"author": meta["author"],
            "date": datetime.date.today().isoformat(),
            "emulator": meta["emulator"],
            "emulator_version": meta["emulator_version"],
            "reference_period": str(period),
            "n_realisations": np.int32(n_realisations),
            "training_declaration": meta["training_declaration"],
            "ESM_input_version": meta["ESM_input_version"]}


class FastMIPPhase3:
    def __init__(self, csv_files: str | Path | Iterable[str | Path], variable: str = "GSAT"):
        if isinstance(csv_files, (str, Path)):
            csv_files = [csv_files]
        frames = [pd.read_csv(f) for f in csv_files]
        df = pd.concat(frames, ignore_index=True)

        df = df[df["variable"] == variable]
        if df.empty:
            raise ValueError(f"No rows with variable == {variable!r}")

        self.year_cols = [c for c in df.columns if str(c).strip().isdigit()]
        self.years_all = np.array([int(c) for c in self.year_cols])

        # Duplicate rows (same key + member, e.g. from overlapping files) -> keep first
        dup = df.duplicated(KEY_COLS + ["ensemble_member"], keep="first")
        if dup.any():
            warnings.warn(f"Dropping {dup.sum()} duplicated (scenario, climate_model, "
                          "calibration, ensemble_member) rows")
            df = df[~dup]

        self.df = df.reset_index(drop=True)
        self.units = sorted(self.df["unit"].dropna().unique())

    # ------------------------------------------------------------------ info
    def scenarios(self) -> list[str]:
        return sorted(self.df["scenario"].unique())

    def climate_models(self) -> list[str]:
        return sorted(self.df["climate_model"].unique())

    def calibrations(self, climate_model: str | None = None) -> list[str]:
        d = self.df if climate_model is None else self.df[self.df["climate_model"] == climate_model]
        return sorted(d["calibration"].unique())

    def _valid_year_range(self, values: np.ndarray) -> tuple[int, int, int, int]:
        """values: [M, Y]. Returns (first, last) year where *all* members are valid,
        and (first, last) year where *any* member is valid."""
        all_ok = ~np.isnan(values).any(axis=0)
        any_ok = ~np.isnan(values).all(axis=0)
        if not any_ok.any():
            return (np.nan,) * 4
        ya = self.years_all[any_ok]
        if all_ok.any():
            yc = self.years_all[all_ok]
            return yc[0], yc[-1], ya[0], ya[-1]
        return np.nan, np.nan, ya[0], ya[-1]

    def inventory(self) -> pd.DataFrame:
        """One row per (scenario, climate_model, calibration) with ensemble size,
        member names and the available year range.

        first_year/last_year:         range where ALL members have data (what get_gsat uses)
        first_year_any/last_year_any: range where ANY member has data
        gaps:                         True if there are NaNs inside the common range
        """
        rows = []
        for key, g in self.df.groupby(KEY_COLS, sort=True):
            vals = g[self.year_cols].to_numpy(dtype=float)
            fy, ly, fya, lya = self._valid_year_range(vals)
            gaps = False
            if not np.isnan(fy):
                sel = (self.years_all >= fy) & (self.years_all <= ly)
                gaps = bool(np.isnan(vals[:, sel]).any())
            rows.append({
                **dict(zip(KEY_COLS, key)),
                "n_members": len(g),
                "first_year": fy, "last_year": ly,
                "first_year_any": fya, "last_year_any": lya,
                "gaps": gaps,
                "members": list(g["ensemble_member"]),
            })
        return pd.DataFrame(rows)

    def availability_matrix(self) -> pd.DataFrame:
        """Pivot: rows = (climate_model, calibration), columns = scenario,
        values = number of ensemble members (0 = not available)."""
        return (self.df.groupby(["climate_model", "calibration", "scenario"]).size()
                .unstack("scenario", fill_value=0))

    # ------------------------------------------------------------------ data
    def get_gsat(
        self,
        scenario: str,
        climate_model: str,
        calibration: str,
        start_year: int | None = None,
        end_year: int | None = None,
        members: Iterable | None = None,
        months_per_year: int = 12,
    ) -> tuple[np.ndarray, pd.DataFrame, list]:
        """Return GSAT as [T, M] monthly array (annual value repeated months_per_year times),
        the time axis, and the ensemble member names.

        By default the period is the range where all selected members have data.
        If start_year/end_year are given and any member is NaN in that range, raises.
        """
        g = self.df[(self.df["scenario"] == scenario)
                    & (self.df["climate_model"] == climate_model)
                    & (self.df["calibration"] == calibration)]
        if g.empty:
            raise KeyError(f"No data for scenario={scenario!r}, climate_model={climate_model!r}, "
                           f"calibration={calibration!r}. See .inventory().")
        if members is not None:
            members = list(members)
            g = g.set_index("ensemble_member").loc[members].reset_index()

        vals = g[self.year_cols].to_numpy(dtype=float)       # [M, Y]
        fy, ly, _, _ = self._valid_year_range(vals)
        start_year = fy if start_year is None else start_year
        end_year = ly if end_year is None else end_year
        if np.isnan(start_year) or np.isnan(end_year):
            raise ValueError("No common year range where all members have data; "
                             "select a subset via `members=`.")

        sel = (self.years_all >= start_year) & (self.years_all <= end_year)
        annual = vals[:, sel]                                 # [M, Y_sel]
        years = self.years_all[sel]
        if np.isnan(annual).any():
            bad = years[np.isnan(annual).any(axis=0)]
            raise ValueError(f"NaNs in {start_year}-{end_year} for years {bad.tolist()[:10]}"
                             f"{'...' if len(bad) > 10 else ''}")

        gsat = np.repeat(annual.T, months_per_year, axis=0)  # [T, M]
        month = np.tile(np.arange(1, months_per_year + 1), len(years))
        year = np.repeat(years, months_per_year)
        times = pd.DataFrame({
            "year": year,
            "month": month,
            "time": year + (month - 0.5) / months_per_year,  # mid-month decimal year
        })
        return gsat, times, list(g["ensemble_member"])

    # ------------------------------------------------------------------ plots
    @staticmethod
    def plot_scenario_region(
        data: dict,
        scenario: str,
        region: int | str,
        start_year: int,
        region_names: list[str] | None = None,
        show_monthly: bool = True,
        show_spread: bool = True,
        axes=None,
    ):
        """Plot one scenario for all ESMs in one region: member mean (monthly, faint)
        and annual mean of the member mean (bold), for tas and pr.

        data:         {esm: {scenario: array [members, time, channel, region]}};
                      channel 0 = tas, 1 = pr; monthly, starting in January of start_year
        region:       region index, or a name looked up in region_names
        show_spread:  shade +-1 std across members of the annual means
        Returns (fig, axes). ESMs without this scenario are skipped.
        """
        import matplotlib.pyplot as plt

        if isinstance(region, str):
            if region_names is None:
                raise ValueError("region given by name: pass region_names")
            r = list(region_names).index(region)
            rlabel = region
        else:
            r = int(region)
            rlabel = region_names[r] if region_names is not None else f"region {r}"

        if axes is None:
            fig, axes = plt.subplots(2, 1, figsize=(10, 7), sharex=True)
        else:
            fig = axes[0].figure

        esms = [e for e in data if scenario in data[e]]
        if not esms:
            raise KeyError(f"No ESM has scenario {scenario!r}")
        colors = plt.cm.tab10(np.linspace(0, 1, 10))

        for i, esm in enumerate(esms):
            x = np.asarray(data[esm][scenario])[..., r]       # [M, T, C]
            M, T, C = x.shape
            n_years = T // 12
            if T % 12:
                warnings.warn(f"{esm}: {T % 12} trailing months of an incomplete year "
                              "left out of the annual means")
            t_month = start_year + (np.arange(T) + 0.5) / 12
            years = start_year + np.arange(n_years)
            annual = x[:, :n_years * 12].reshape(M, n_years, 12, C).mean(axis=2)  # [M, Y, C]
            col = colors[i % 10]

            for c, ax in enumerate(axes[:2]):
                if show_monthly:
                    ax.plot(t_month, x[:, :, c].mean(axis=0), color=col, lw=0.5, alpha=0.3)
                am = annual[:, :, c].mean(axis=0)
                ax.plot(years + 0.5, am, color=col, lw=2, label=f"{esm} (n={M})")
                if show_spread and M > 1:
                    sd = annual[:, :, c].std(axis=0)
                    ax.fill_between(years + 0.5, am - sd, am + sd, color=col, alpha=0.15, lw=0)

        axes[0].set_ylabel("tas")
        axes[1].set_ylabel("pr")
        axes[1].set_xlabel("year")
        axes[0].set_title(f"{scenario} — {rlabel}: member mean (annual bold, monthly faint)")
        axes[0].legend(fontsize=8, ncol=2)
        for ax in axes[:2]:
            ax.grid(alpha=0.3)
        fig.tight_layout()
        return fig, axes

    # ------------------------------------------------------------------ save
    @staticmethod
    def save_esm_scenario_netcdf(
        data: dict,
        region_names: list[str],
        min_year: int,
        max_year: int,
        out_dir: str | Path,
        realisation_names: dict | None = None,
        pad_with_nan: bool = False,
        suffix: str = "tas_pr_monthly",
    ) -> list[Path]:
        """Save {esm: {scenario: array [members, time, channel, region]}} as one
        NetCDF per (esm, scenario), in the format of run_projections_and_save:
        variables tas/pr with dims (esm, realisation, time, region), cftime time axis.

        Data is monthly and starts in January of min_year; channel 0 = tas, 1 = pr.
        Months after December of max_year are dropped. ESMs that end before max_year
        are written up to their last month, or NaN-padded to max_year if pad_with_nan.
        realisation_names: optional {esm: {scenario: names}}; default "0", "1", ...
        Files: out_dir/{esm}_{scenario}_{suffix}.nc. Returns the written paths.
        """
        import cftime
        import xarray as xr

        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        n_months_max = (max_year - min_year + 1) * 12
        written = []

        for esm, scen_dict in data.items():
            for scenario, arr in scen_dict.items():
                x = np.asarray(arr, dtype=float)              # [M, T, C, R]
                if x.ndim != 4 or x.shape[2] < 2:
                    raise ValueError(f"{esm}/{scenario}: expected [members, time, channel>=2, "
                                     f"region], got {x.shape}")
                M, T, _, R = x.shape
                if R != len(region_names):
                    raise ValueError(f"{esm}/{scenario}: {R} regions but "
                                     f"{len(region_names)} region names")

                x = x[:, :n_months_max]
                n_valid = x.shape[1]
                if n_valid < n_months_max:
                    last = min_year + (n_valid - 1) // 12
                    warnings.warn(f"{esm}/{scenario}: data ends {last}-"
                                  f"{(n_valid - 1) % 12 + 1:02d}, before {max_year}-12"
                                  + (" (NaN-padded)" if pad_with_nan else ""))
                    if pad_with_nan:
                        pad = np.full((M, n_months_max - n_valid) + x.shape[2:], np.nan)
                        x = np.concatenate([x, pad], axis=1)
                T = x.shape[1]

                time_index = [cftime.DatetimeGregorian(min_year + k // 12, k % 12 + 1, 1)
                              for k in range(T)]
                names = None
                if realisation_names is not None:
                    names = realisation_names.get(esm, {}).get(scenario)
                names = np.array([str(i) for i in range(M)] if names is None else list(names))
                if len(names) != M:
                    raise ValueError(f"{esm}/{scenario}: {M} members but "
                                     f"{len(names)} realisation names")

                ds = xr.Dataset(
                    data_vars={
                        "tas": (["realisation", "time", "region"], x[:, :, 0, :],
                                {"long_name": "Near-surface air temperature anomaly",
                                 "units": "K"}),
                        "pr":  (["realisation", "time", "region"], x[:, :, 1, :],
                                {"long_name": "Precipitation flux", "units": "kg m-2 s-1"}),
                    },
                    coords={
                        "realisation": ("realisation", names),
                        "time":        ("time",        time_index),
                        "region":      ("region",      list(region_names)),
                        "esm":         esm,
                    },
                    attrs={"scenario": scenario,
                           "description": "SCALES monthly emulator output — FastMIP GMT projections",
                           "last_valid_month": str(time_index[min(n_valid, T) - 1])[:7]},
                ).expand_dims("esm")

                out_nc = out_dir / f"{esm}_{scenario}_{suffix}.nc"
                ds.to_netcdf(out_nc)
                written.append(out_nc)
                print(f"Saved {esm}/{scenario} {tuple(ds.tas.shape)} -> {out_nc}", flush=True)
        return written

    @staticmethod
    def concat_esm_region_files(
        files: dict,
        scenario_name: str,
        out_dir: str | Path,
        variables: Iterable[str] = ("tas", "pr"),
        annual: bool = True,
        author: str | None = None,
        training_declaration: str = DEFAULT_TRAINING_DECLARATION,
        esm_input_version: str | None = None,
        emulator: str = DEFAULT_EMULATOR,
        emulator_version: str = DEFAULT_EMULATOR_VERSION,
    ) -> dict:
        """Stack the per-ESM files of save_esm_scenario_netcdf for one scenario along esm.

        Data are written as float32. Global attributes author, date (today),
        n_realisations (realisations per ESM), emulator (default "SCALES"),
        emulator_version (default "v2"), reference_period (first-last year of the
        time axis, or first-last month for monthly files), training_declaration (default DEFAULT_TRAINING_DECLARATION:
        the SCALES v2 training data, incl. whether overshoot/flat10/ZECMIP/CDR
        runs were seen) and ESM_input_version (default: the ESMs of this
        scenario, from `files`); author not given is written as "not specified"
        with a warning.

        annual=True (default): annual means of the monthly data (12 months, equal
        weights, as the gridcell files), dims (esm, realisation, year, region) with
        an int `year` coord. Only complete years (all 12 months) are kept; a year
        in which an ESM runs out part-way is NaN for that ESM. annual=False keeps
        the monthly cftime `time` axis.

        files:          {esm: path} to {esm}_{scenario}_tas_pr_monthly.nc files.
        scenario_name:  used in the file names and the `scenario` attribute.
        out_dir:        destination folder (created).

        Writes one file per variable,
            out_dir/{var}_{scenario_name}_SCALES_region_selected-realisations.nc
        with `var` (esm, realisation, year|time, region). The time axis is the union
        over ESMs: periods an ESM does not cover are NaN; `last_valid_month` (esm)
        records where each ESM ends. Regions must be identical (same order) in every file. If the ESMs
        have different realisation names, the union is used (NaN where missing),
        with a warning.
        Returns {var: path}.
        """
        import xarray as xr

        if not files:
            raise ValueError("no files given")
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        esms = list(files)

        # --- consistency checks on the coordinates
        ref_regions, ref_real, last_valid, scen_attrs = None, None, [], set()
        for esm in esms:
            with xr.open_dataset(files[esm], use_cftime=True) as ds:
                missing = [v for v in variables if v not in ds]
                if missing:
                    raise KeyError(f"{files[esm]} has no {missing}")
                file_esm = ds["esm"].values.ravel()
                if len(file_esm) != 1 or str(file_esm[0]) != str(esm):
                    warnings.warn(f"{files[esm]}: esm coord {file_esm.tolist()} != key {esm!r}; "
                                  f"using {esm!r}")
                regions = ds["region"].values
                if ref_regions is None:
                    ref_regions, ref_real = regions, ds["realisation"].values
                elif not np.array_equal(regions, ref_regions):
                    raise ValueError(f"{esm}: regions differ from {esms[0]}")
                elif not np.array_equal(ds["realisation"].values, ref_real):
                    warnings.warn(f"{esm}: realisations differ from {esms[0]}; "
                                  "union used, NaN where missing")
                last_valid.append(str(ds.attrs.get("last_valid_month",
                                                   str(ds["time"].values[-1])[:7])))
                scen_attrs.add(str(ds.attrs.get("scenario", "")))
        if len(scen_attrs - {""}) > 1:
            warnings.warn(f"input files carry different scenario attributes: {sorted(scen_attrs)}")

        out = {}
        for var in variables:
            parts = []
            for esm in esms:
                with xr.open_dataset(files[esm], use_cftime=True) as ds:
                    da = ds[var]
                    if "esm" in da.dims:
                        da = da.isel(esm=0, drop=True)
                    else:
                        da = da.drop_vars("esm", errors="ignore")
                    parts.append(da.load().expand_dims(esm=[str(esm)]))
            da = xr.concat(parts, dim="esm", join="outer", fill_value=np.nan)
            da = da.transpose("esm", "realisation", "time", "region").sortby("time")
            da = da.reindex(region=ref_regions)                    # keep the input order
            da.attrs = dict(parts[0].attrs)
            if annual:
                year = da["time"].dt.year
                n = year.groupby(year).count()
                full = n["year"].values[n.values == 12]
                dropped = n["year"].values[n.values != 12]
                if len(dropped):
                    warnings.warn(f"{var}: incomplete years dropped (not 12 months): "
                                  f"{dropped.tolist()}")
                attrs = dict(da.attrs)
                da = (da.groupby(year).mean("time", skipna=False)   # NaN month -> NaN year
                        .sel(year=full).astype(da.dtype))
                da["year"] = da["year"].astype(np.int64)
                da = da.transpose("esm", "realisation", "year", "region")
                da.attrs = {**attrs, "cell_methods": "time: mean (annual, 12 months)"}

            da = da.astype(np.float32)                            # keeps attrs
            ds_out = da.to_dataset(name=var)
            ds_out = ds_out.assign_coords(last_valid_month=("esm", last_valid))
            ds_out.attrs = {
                **_file_metadata(da.sizes["realisation"],
                                 reference_period(da["year" if annual else "time"]),
                                 defaults={"ESM_input_version": ", ".join(map(str, esms))},
                                 author=author,
                                 training_declaration=training_declaration,
                                 ESM_input_version=esm_input_version,
                                 emulator=emulator,
                                 emulator_version=emulator_version),
                "scenario": scenario_name,
                "description": (f"SCALES {'annual' if annual else 'monthly'} emulator "
                                "output — FastMIP GMT projections"),
                "esms": ", ".join(map(str, esms)),
                "source_files": "; ".join(str(Path(files[e]).resolve()) for e in esms),
            }
            out_nc = out_dir / f"{var}_{scenario_name}_SCALES_regional_selected-realisations.nc"
            ds_out.to_netcdf(out_nc)
            out[var] = out_nc
            print(f"Saved {var} {tuple(da.shape)} -> {out_nc}", flush=True)
        return out

    @staticmethod
    def plot_region(
        files: dict,
        region: str,
        band: tuple = (0.05, 0.95),
        n_realisations: int = 0,
        years: tuple | None = None,
        out_png: str | Path | None = None,
        seed: int = 0,
    ):
        """Inspect one region of the concat_esm_region_files outputs.

        files:           {var: path}, e.g. the return value of concat_esm_region_files
                         (annual or monthly files; tas and/or pr).
        region:          region name, e.g. "WCE".
        band:            realisation quantile band shaded per ESM.
        n_realisations:  this many random realisations per ESM as faint lines.
        years:           optional (first, last) year to show.

        One panel per variable: per ESM the median over realisations and the band;
        black dashed: median over all ESMs' realisations pooled. Legend gives the
        last year with data per ESM. Returns (fig, axes).
        """
        import matplotlib.pyplot as plt
        import xarray as xr

        variables = list(files)
        fig, axes = plt.subplots(len(variables), 1, figsize=(10, 3.6 * len(variables)),
                                 sharex=True, squeeze=False)
        axes = axes[:, 0]
        rng = np.random.default_rng(seed)

        for ax, var in zip(axes, variables):
            with xr.open_dataset(files[var], use_cftime=True) as ds:
                if region not in ds["region"].values:
                    raise KeyError(f"region {region!r} not in {files[var]}; "
                                   f"available: {list(ds['region'].values)}")
                da = ds[var].sel(region=region).load()
                units = da.attrs.get("units", "")
            if "year" in da.dims:
                tdim, t = "year", da["year"].values.astype(float) + 0.5
            else:
                tdim = "time"
                t = np.array([d.year + (d.month - 0.5) / 12 for d in da["time"].values])
            sel = np.ones(len(t), bool)
            if years is not None:
                sel = (t >= years[0]) & (t < years[1] + 1)
            da, t = da.isel({tdim: np.where(sel)[0]}), t[sel]

            esms = [str(e) for e in da["esm"].values]
            colors = plt.cm.tab10(np.arange(len(esms)) % 10)
            for e, c in zip(esms, colors):
                x = da.sel(esm=e).transpose("realisation", tdim).values     # [M, T]
                valid = ~np.isnan(x).all(axis=0)
                if not valid.any():
                    continue
                if n_realisations:
                    rows = np.where(~np.isnan(x).all(axis=1))[0]
                    for r in rng.choice(rows, min(n_realisations, len(rows)), replace=False):
                        ax.plot(t, x[r], color=c, lw=0.4, alpha=0.25)
                lo, med, hi = np.nanquantile(x[:, valid], [band[0], 0.5, band[1]], axis=0)
                ax.fill_between(t[valid], lo, hi, color=c, alpha=0.15, lw=0)
                ax.plot(t[valid], med, color=c, lw=1.6,
                        label=f"{e} (n={x.shape[0]}, to {int(np.floor(t[valid][-1]))})")
            pooled = da.transpose("esm", "realisation", tdim).values.reshape(-1, len(t))
            ok = ~np.isnan(pooled).all(axis=0)
            if ok.any():
                ax.plot(t[ok], np.nanmedian(pooled[:, ok], axis=0), "k--", lw=1.6,
                        label="all ESMs pooled, median")
            ax.set_ylabel(f"{var} [{units}]" if units else var)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8, ncol=2)
        axes[0].set_title(f"{region}: median and p{100*band[0]:g}-p{100*band[1]:g} "
                          f"over realisations")
        axes[-1].set_xlabel("year")
        fig.tight_layout()
        if out_png:
            fig.savefig(out_png, dpi=150, bbox_inches="tight")
            print(f"Saved -> {out_png}", flush=True)
        return fig, axes

    STAT_QUANTILES = (0.01, 0.025, 0.05, 0.10, 0.17, 0.33, 0.5,
                      0.67, 0.83, 0.90, 0.95, 0.975, 0.99)

    @staticmethod
    def region_quantiles(
        files: dict,
        scenario_name: str,
        out_dir: str | Path,
        by_esm: bool = True,
        quantiles: Iterable[float] = STAT_QUANTILES,
        author: str | None = None,
        training_declaration: str | None = None,
        esm_input_version: str | None = None,
        emulator: str | None = None,
        emulator_version: str | None = None,
    ) -> dict:
        """Mean, standard deviation and quantiles over realisations of the
        concat_esm_region_files outputs (computed in float64, written as float32).

        Metadata (author, training_declaration, esm_input_version, emulator,
        emulator_version): None = taken from the input file's attributes, else
        the SCALES defaults (ESM_input_version: the file's esm coord). date
        is today's date; reference_period is the first-last year (or month) of
        the time axis; n_realisations is the number of realisations per ESM
        (across ESMs, see n_esm for how many ESMs are pooled in each year).

        files:      {var: path}, e.g. the return value of concat_esm_region_files.
        by_esm:     True: statistics per ESM; False: over all realisations of all
                    ESMs pooled (same number of realisations per ESM, so equal
                    weights).
        quantiles:  default 1, 2.5, 5, 10, 17, 33, 50 (median), 67, 83, 90, 95,
                    97.5, 99 %.

        Writes out_dir/{var}_{scenario_name}_SCALES_region_quantiles-by-ESM.nc
        (or ...-across-ESM.nc) with
            {var}       ([esm,] quantile, year|time, region)
            {var}_mean  ([esm,] year|time, region)
            {var}_std   ([esm,] year|time, region)  sample std (ddof=1)
        and, across ESMs, n_esm (year|time): the number of ESMs pooled. Where an
        ESM has no data (it ended early) it is left out of the pool; periods
        with no data at all are NaN. Returns {var: path}.
        """
        import xarray as xr

        quantiles = np.asarray(list(quantiles), dtype=float)
        if np.any(np.diff(quantiles) <= 0) or quantiles.min() < 0 or quantiles.max() > 1:
            raise ValueError(f"quantiles must be ascending in [0, 1], got {quantiles}")
        out_dir = Path(out_dir)
        out_dir.mkdir(parents=True, exist_ok=True)
        quantity = "quantiles-by-ESM" if by_esm else "quantiles-across-ESM"

        out = {}
        for var, path in files.items():
            with xr.open_dataset(path, use_cftime=True) as ds:
                da = ds[var].load()
                g_attrs = dict(ds.attrs)
                last_valid = ds["last_valid_month"] if "last_valid_month" in ds.coords else None
                if last_valid is not None:
                    last_valid = last_valid.load()
            tdim = "year" if "year" in da.dims else "time"
            da = da.transpose("esm", "realisation", tdim, "region")
            v_attrs = dict(da.attrs)
            x = da.values                                           # [E, M, T, R]
            E, M, T, R = x.shape

            with warnings.catch_warnings():
                warnings.simplefilter("ignore", RuntimeWarning)     # all-NaN slices
                if by_esm:
                    q_val = np.nanquantile(x, quantiles, axis=1)    # [Q, E, T, R]
                    q_val = np.moveaxis(q_val, 0, 1)                # [E, Q, T, R]
                    m_val = np.nanmean(x, axis=1)                   # [E, T, R]
                    s_val = np.nanstd(x, axis=1, ddof=1)            # [E, T, R]
                    lead = {"esm": da["esm"].values}
                else:
                    pooled = x.reshape(E * M, T, R)
                    q_val = np.nanquantile(pooled, quantiles, axis=0)  # [Q, T, R]
                    m_val = np.nanmean(pooled, axis=0)                 # [T, R]
                    s_val = np.nanstd(pooled, axis=0, ddof=1)          # [T, R]
                    lead = {}
                    n_esm = (~np.isnan(x).all(axis=(1, 3))).sum(axis=0)   # [T]

            coords = {**lead, "quantile": quantiles, tdim: da[tdim].values,
                      "region": da["region"].values}
            q_dims = list(lead) + ["quantile", tdim, "region"]
            m_dims = list(lead) + [tdim, "region"]
            how = "over realisations" + ("" if by_esm else " of all ESMs pooled")
            ds_out = xr.Dataset(
                {var: (q_dims, q_val.astype(np.float32),
                       {**v_attrs, "statistic": f"quantiles {how}"}),
                 f"{var}_mean": (m_dims, m_val.astype(np.float32),
                                 {**v_attrs, "statistic": f"mean {how}"}),
                 f"{var}_std": (m_dims, s_val.astype(np.float32),
                                {**v_attrs, "statistic": f"standard deviation {how} "
                                                         "(sample, ddof=1)"})},
                coords=coords,
            )
            if by_esm and last_valid is not None:
                ds_out = ds_out.assign_coords(last_valid_month=last_valid)
            if not by_esm:
                ds_out["n_esm"] = ((tdim,), n_esm.astype(np.int32),
                                   {"long_name": "number of ESMs pooled"})
                partial = np.where((n_esm > 0) & (n_esm < E))[0]
                if len(partial):
                    t = ds_out[tdim].values
                    print(f"[warn] {var}: not all ESMs pooled in {len(partial)} steps "
                          f"({t[partial[0]]} - {t[partial[-1]]}), see n_esm", flush=True)
            if var == "pr" and "log" in str(v_attrs.get("long_name", "")).lower():
                ds_out[f"{var}_mean"].attrs["note"] = "mean of the log ratio (geometric mean)"
            meta = _file_metadata(M, reference_period(ds_out[tdim]), inherited=g_attrs,
                                  defaults={"ESM_input_version":
                                            ", ".join(map(str, da["esm"].values))},
                                  author=author,
                                  training_declaration=training_declaration,
                                  ESM_input_version=esm_input_version,
                                  emulator=emulator,
                                  emulator_version=emulator_version)
            ds_out.attrs = {**{k: a for k, a in g_attrs.items() if k != "source_files"},
                            **meta,
                            "scenario": str(scenario_name), "quantity": quantity,
                            "source_file": str(Path(path).resolve())}

            out_nc = out_dir / f"{var}_{scenario_name}_SCALES_regional_{quantity}.nc"
            ds_out.to_netcdf(out_nc)
            out[var] = out_nc
            print(f"Saved {var} {dict(ds_out[var].sizes)} -> {out_nc}", flush=True)
        return out

    @staticmethod
    def plot_region_quantiles(
        files: dict,
        region: str,
        across_files: dict | None = None,
        bands: Iterable[tuple] = ((0.01, 0.99), (0.05, 0.95), (0.17, 0.83), (0.33, 0.67)),
        esm_band: tuple = (0.05, 0.95),
        show_mean: bool = True,
        years: tuple | None = None,
        out_png: str | Path | None = None,
    ):
        """Plot the region_quantiles results for one region, one panel per variable.

        files:         {var: path} of region_quantiles output, by-ESM or across-ESM
                       (detected from the esm dim).
          across-ESM:  fan chart: nested bands `bands` (lightest = widest), median
                       (solid) and mean (dashed); grey background where not all
                       ESMs are pooled (n_esm).
          by-ESM:      per ESM the median (solid), mean (dotted) and the `esm_band`
                       band; with `across_files` ({var: path} of the across-ESM
                       results) the pooled median (black) and its `esm_band`
                       (black dashed) are drawn on top.
        Bands whose levels are not in the file are skipped with a warning.
        years:         optional (first, last) year to show.
        Returns (fig, axes).
        """
        import matplotlib.pyplot as plt
        import xarray as xr

        def load(path, var):
            with xr.open_dataset(path, use_cftime=True) as ds:
                if region not in ds["region"].values:
                    raise KeyError(f"region {region!r} not in {path}; "
                                   f"available: {list(ds['region'].values)}")
                out = ds.sel(region=region).load()
            tdim = "year" if "year" in out.dims else "time"
            if tdim == "year":
                t = out["year"].values.astype(float) + 0.5
            else:
                t = np.array([d.year + (d.month - 0.5) / 12 for d in out["time"].values])
            if years is not None:
                keep = np.where((t >= years[0]) & (t < years[1] + 1))[0]
                out, t = out.isel({tdim: keep}), t[keep]
            return out, t

        def level(ds, var, qv):
            qs = ds["quantile"].values
            i = np.where(np.isclose(qs, qv))[0]
            return None if not len(i) else ds[var].isel(quantile=int(i[0]))

        def has(ds, var, lo, hi):
            ok = level(ds, var, lo) is not None and level(ds, var, hi) is not None
            if not ok:
                warnings.warn(f"band p{100*lo:g}-p{100*hi:g} not in the file, skipped")
            return ok

        variables = list(files)
        fig, axes = plt.subplots(len(variables), 1, figsize=(10, 3.8 * len(variables)),
                                 sharex=True, squeeze=False)
        axes = axes[:, 0]
        kind = None
        for ax, var in zip(axes, variables):
            ds, t = load(files[var], var)
            units = ds[var].attrs.get("units", "")
            if "esm" not in ds[var].dims:                       # ---- across: fan chart
                kind = "all ESMs pooled"
                bl = [b for b in bands if has(ds, var, *b)]
                bl = sorted(bl, key=lambda b: b[1] - b[0], reverse=True)
                for i, (lo, hi) in enumerate(bl):
                    ax.fill_between(t, level(ds, var, lo), level(ds, var, hi), lw=0,
                                    color=plt.cm.Blues(0.25 + 0.55 * i / max(1, len(bl) - 1)),
                                    label=f"p{100*lo:g}-p{100*hi:g}")
                med = level(ds, var, 0.5)
                if med is not None:
                    ax.plot(t, med, color="navy", lw=1.8, label="median")
                if show_mean:
                    ax.plot(t, ds[f"{var}_mean"], color="k", lw=1.2, ls="--", label="mean")
                if "n_esm" in ds:
                    n = ds["n_esm"].values
                    part = (n > 0) & (n < n.max())
                    if part.any():
                        ax.fill_between(t, 0, 1, where=part, transform=ax.get_xaxis_transform(),
                                        color="0.85", alpha=0.6, step="mid", lw=0, zorder=0,
                                        label=f"fewer ESMs (n_esm < {n.max()})")
            else:                                               # ---- by ESM
                kind = "per ESM"
                esms = [str(e) for e in ds["esm"].values]
                colors = plt.cm.tab10(np.arange(len(esms)) % 10)
                ok_band = has(ds, var, *esm_band)
                for e, c in zip(esms, colors):
                    d = ds.sel(esm=e)
                    med = level(d, var, 0.5)
                    if ok_band:
                        ax.fill_between(t, level(d, var, esm_band[0]), level(d, var, esm_band[1]),
                                        color=c, alpha=0.15, lw=0)
                    if med is not None:
                        ax.plot(t, med, color=c, lw=1.6, label=f"{e} median")
                    if show_mean:
                        ax.plot(t, d[f"{var}_mean"], color=c, lw=1.0, ls=":")
                if across_files is not None and var in across_files:
                    a, ta = load(across_files[var], var)
                    med = level(a, var, 0.5)
                    if med is not None:
                        ax.plot(ta, med, color="k", lw=2, label="all ESMs pooled, median")
                    if has(a, var, *esm_band):
                        for qv in esm_band:
                            ax.plot(ta, level(a, var, qv), color="k", lw=1, ls="--")
                if show_mean:
                    ax.plot([], [], color="0.4", ls=":", label="mean (dotted)")
                ax.plot([], [], color="0.4", lw=6, alpha=0.3,
                        label=f"p{100*esm_band[0]:g}-p{100*esm_band[1]:g}"
                              + (" (black dashed: pooled)" if across_files else ""))
            ax.set_ylabel(f"{var} [{units}]" if units else var)
            ax.grid(alpha=0.3)
            ax.legend(fontsize=8, ncol=2, loc="upper left")
        scen = str(ds.attrs.get("scenario", ""))
        axes[0].set_title(f"{region} {scen}: quantiles over realisations, {kind}".replace("  ", " "))
        axes[-1].set_xlabel("year")
        fig.tight_layout()
        if out_png:
            fig.savefig(out_png, dpi=150, bbox_inches="tight")
            print(f"Saved -> {out_png}", flush=True)
        return fig, axes
