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
