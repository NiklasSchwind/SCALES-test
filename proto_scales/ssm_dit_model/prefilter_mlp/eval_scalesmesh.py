"""
Score the published ScalesMesh (SCALES-MESH v1.0) DiT emulations with our
held-out metric: sustained bias of the ensemble mean (signed max |30-yr
running mean of emulator - ESM ensemble mean|, SSP years from 2015); a region
fails if above max(thr, q0.9 split-half noise floor of the ESM ensemble),
thr 0.1 K for tas, none for pr. Same functions as `classify_regions` and
`ens_mean_bias`.

Data: Zenodo record 23034786, emulated_data.zip (2.4 GB). Only the requested
member is fetched (HTTP range requests on the zip, CRC checked), e.g.
emulated_data/ssp126_ACCESS-ESM1-5_emulated.npy: an object array of
[117, T] float arrays (rows: GMT, 58 tas, 58 pr; physical units; regions in
the alphabetical order of `load_trajectories`; GMT not shifted), 5 samples
per ESM member, in an order that is matched to our members via GMT.

    python -m proto_scales.ssm_dit_model.prefilter_mlp.eval_scalesmesh \
        --model_path /Users/vkain/data_models/data/scales_cmip6/ACCESS-ESM1-5 \
        --out proto_scales/ssm_dit_model/prefilter_mlp/results/scalesmesh_ssp126

Writes scalesmesh_<scen>_<var>.csv (sustained bias, mean bias from 2065,
noise floor, fail), bias_by_period_tas.csv and summary.txt into --out; the
downloaded file is kept in --cache.
"""
import argparse
import os
import struct
import subprocess
import zlib
import zipfile

import numpy as np
import pandas as pd

from proto_scales.ssm_dit_model.classify_regions import noise_floor, sustained_bias

ZENODO = "https://zenodo.org/api/records/23034786/files/emulated_data.zip/content"
MONTHS = 12


class _HTTPFile:
    """Read-only seekable file over HTTP range requests (curl), enough for
    zipfile to read the central directory."""

    def __init__(self, url):
        self.url, self.pos = url, 0
        head = subprocess.run(["curl", "-sIL", url], capture_output=True, text=True,
                              check=True).stdout.lower().splitlines()
        self.size = int([l.split(":")[1] for l in head if l.startswith("content-length")][-1])

    def seekable(self):
        return True

    def tell(self):
        return self.pos

    def seek(self, off, whence=0):
        self.pos = off if whence == 0 else self.pos + off if whence == 1 else self.size + off
        return self.pos

    def range(self, a, b):
        return subprocess.run(["curl", "-sL", "--retry", "5", "-r", f"{a}-{b}", self.url],
                              capture_output=True, check=True).stdout

    def read(self, n=-1):
        n = self.size - self.pos if n is None or n < 0 else n
        if n == 0 or self.pos >= self.size:
            return b""
        b = self.range(self.pos, min(self.size, self.pos + n) - 1)
        self.pos += len(b)
        return b


def fetch_member(member, dest, url=ZENODO):
    """Extract one member of the remote zip to `dest` without downloading the
    rest; the data are read in one range request and checked against the CRC."""
    if os.path.exists(dest):
        return dest
    f = _HTTPFile(url)
    info = zipfile.ZipFile(f).getinfo(member)
    hdr = f.range(info.header_offset, info.header_offset + 29)
    n, m = struct.unpack("<HH", hdr[26:30])
    start = info.header_offset + 30 + n + m
    tmp = dest + ".part"
    subprocess.run(["curl", "-sL", "--retry", "5", "-r",
                    f"{start}-{start + info.compress_size - 1}", "-o", tmp, url], check=True)
    data = open(tmp, "rb").read()
    out = zlib.decompressobj(-15).decompress(data) if info.compress_type == 8 else data
    if len(out) != info.file_size or zlib.crc32(out) != info.CRC:
        raise IOError(f"{member}: size/CRC mismatch after download")
    with open(dest, "wb") as fh:
        fh.write(out)
    os.remove(tmp)
    return dest


def load_emulated(path):
    """[S, 117, T] float32. The .npy holds numpy arrays only (checked: the
    pickle references numpy reconstruct/dtype and nothing else)."""
    e = np.load(path, allow_pickle=True)
    return np.stack([np.asarray(a, dtype=np.float32) for a in e])


def annual(x, Y):
    """[..., T, R] monthly -> [..., Y, R] annual means of the first Y years."""
    s = x[..., :Y * MONTHS, :]
    return s.reshape(*s.shape[:-2], Y, MONTHS, s.shape[-1]).mean(-2)


def main():
    p = argparse.ArgumentParser(description=__doc__.split("\n\n")[0])
    p.add_argument("--model_path", required=True, help="ESM data folder (load_trajectories)")
    p.add_argument("--esm", default="ACCESS-ESM1-5")
    p.add_argument("--scenario", default="ssp126")
    p.add_argument("--emulated", default=None, help="local .npy; default: fetch from Zenodo")
    p.add_argument("--cache", default="proto_scales/ssm_dit_model/prefilter_mlp/cache")
    p.add_argument("--out", required=True)
    p.add_argument("--start_year", type=int, default=1850)
    p.add_argument("--from_year", type=int, default=2015)
    p.add_argument("--window", type=int, default=30)
    p.add_argument("--thr", type=float, default=0.1)
    args = p.parse_args()
    from proto_scales.ssm_dit_model.eval_jepa_rollout import load_trajectories

    os.makedirs(args.out, exist_ok=True)
    os.makedirs(args.cache, exist_ok=True)
    name = f"{args.scenario}_{args.esm}_emulated.npy"
    path = args.emulated or fetch_member(f"emulated_data/{name}", os.path.join(args.cache, name))
    emu = load_emulated(path)                                       # [S, 117, T]
    trajs, regions = load_trajectories(args.model_path, [args.scenario])
    R = len(regions)
    if emu.shape[1] != 1 + 2 * R:
        raise ValueError(f"emulated rows {emu.shape[1]} != 1 + 2 x {R} regions")

    # members: our u is the GMT one month ahead (u[t] = gmt[t+1])
    u = np.stack([t["u"][:, 0] for t in trajs])
    L = min(u.shape[1], emu.shape[2] - 1)
    dist = np.abs(emu[:, 0, 1:L + 1][:, None] - u[None, :, :L]).mean(-1)  # [S, M]
    src = dist.argmin(1)
    if dist.min(1).max() > 1e-4:
        raise ValueError("an emulated GMT matches no ESM member")
    lines = [f"ScalesMesh DiT, {args.esm} {args.scenario}: {emu.shape[0]} samples of "
             f"{len(set(src))} of {len(trajs)} ESM members ({path})"]

    Y = min(L, len(trajs[0]["tas"])) // MONTHS
    years = args.start_year + np.arange(Y)
    rng = np.random.default_rng(0)
    rows = {"tas": slice(1, 1 + R), "pr": slice(1 + R, 1 + 2 * R)}
    units = {"tas": (1.0, "K", args.thr), "pr": (86400.0, "mm/day", 0.0)}
    for v in ("tas", "pr"):
        sc, unit, thr = units[v]
        esm = annual(np.stack([t[v] for t in trajs]), Y) * sc               # [M, Y, R]
        em = annual(emu[:, rows[v]].transpose(0, 2, 1), Y) * sc             # [S, Y, R]
        # region order check on the monthly ensemble means (the seasonal cycle
        # tells regions apart): each emulated row closest to the same ESM region
        mo_a = np.stack([t[v][:Y * MONTHS] for t in trajs]).mean(0)
        mo_b = emu[:, rows[v], :Y * MONTHS].mean(0).T
        if not (np.abs(mo_a[:, :, None] - mo_b[:, None, :]).mean(0).argmin(0) == np.arange(R)).all():
            raise ValueError(f"{v}: emulated region order differs from {regions[:4]}...")
        a, b = esm.mean(0), em.mean(0)
        floor = noise_floor(esm, args.scenario, args.window, args.from_year,
                            args.start_year, 50, 0.9, rng)
        sb = sustained_bias(b, a, args.scenario, args.window, args.from_year, args.start_year)
        late = (b - a)[years >= 2065].mean(0)
        fail = np.abs(sb) > np.maximum(thr, floor)
        df = pd.DataFrame({"sustained": sb, "mean_2065+": late, "noise_floor": floor,
                           "fail": fail}, index=pd.Index(regions, name="region"))
        df.to_csv(os.path.join(args.out, f"scalesmesh_{args.scenario}_{v}.csv"))
        o = df.reindex(df["sustained"].abs().sort_values(ascending=False).index)
        lines += [f"\n{v} [{unit}]: failing {int(fail.sum())} / {R} | median |sb| "
                  f"{np.median(np.abs(sb)):.3f} | max {np.abs(sb).max():.3f}",
                  ", ".join(f"{r} {x:+.2f}" for r, x in o.loc[o.fail, "sustained"].items())]
        if v == "tas":
            k = np.ones(args.window) / args.window
            d = b - a
            rm = np.stack([np.convolve(d[:, j], k, "valid") for j in range(R)], 1)
            c = years[args.window // 2: args.window // 2 + len(rm)]
            centres = [y for y in (1900, 1990, 2050, 2100, 2150, 2200, 2250) if y in c]
            per = pd.DataFrame({y: rm[c == y][0] for y in centres},
                               index=pd.Index(regions, name="region"))
            per.loc["median"] = per.median()
            per.round(3).to_csv(os.path.join(args.out, "bias_by_period_tas.csv"))
    txt = "\n".join(lines)
    print(txt)
    with open(os.path.join(args.out, "summary.txt"), "w") as f:
        f.write(txt + "\n")


if __name__ == "__main__":
    main()
