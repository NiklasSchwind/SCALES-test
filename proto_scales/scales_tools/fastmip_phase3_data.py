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
