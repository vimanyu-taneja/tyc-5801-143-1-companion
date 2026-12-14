"""Check the visit and scale tables against local Gaia DR4 Golden Sample files.

sources.csv gives the catalogue values, source cohorts and fixed calibration splits.
The *_ref flags select reference stars. Each *_fold identifies stars held out together
during calibration. A value of -1 means there were no usable visits in that group.
"""
import argparse
import csv
from pathlib import Path

import numpy as np
import pyarrow as pa
import pyarrow.compute as pc
import pyarrow.parquet as pq

DATA = Path(__file__).resolve().parent / "data"
TARGET = 6839225004966740992
ARCHIVE = ("https://cdn.gea.esac.esa.int/Gaia/gdr4/Golden_sample/"
           "EpochImageGoldenSample/data/region=B313/sector_001/")
FILES = {
    "EpochImageGoldenSample_B313_001_001.parquet": 0,
    "EpochImageGoldenSample_B313_001_005.parquet": 1,
    "EpochImageGoldenSample_B313_001_006.parquet": 0,
    "EpochImageGoldenSample_B313_001_004.parquet": 1,
}
AF_STRIPS = 9
ROWS_PER_FIELD = 7
AL_SAMPLES = 18
AC_PIXELS = 12
AC_CENTER, AC_SCALE = 982, 940
SKY_MAPPER_SAMPLES = 40 * 6
BIAS_FALLBACK = 1 << 13
TDI_PERIOD_SECONDS = 982.8e-6
TRANSIT_TICK_SECONDS = 204.8e-6
SECONDS_PER_DAY = 86400
DUPLICATE_GAP_DAYS = 0.001
CALIBRATION_DAYS = 50
MIN_SCALE = 0.002
GEOMETRY = ["scan_pos_angle", "gates", "ccd_proc_flags", "sample_size_al"]
COLUMNS = GEOMETRY + ["source_id", "transit_id", "g_class", "sm_samples",
                      "af19_samples", "n_samp_al", "n_samp_ac", "background"]


def exposure_seconds(gate):
    """Active TDI lines per gate from Gaia DR4 documentation, Table 1.3."""
    if gate == 0:
        lines = 4494
    elif gate == 12:
        lines = 2900
    else:
        lines = 2**gate
    return lines * TDI_PERIOD_SECONDS


def profile(row):
    image = np.full((AF_STRIPS, AL_SAMPLES), np.nan, dtype="f4")
    peak = np.full(AF_STRIPS, np.nan, dtype="f4")
    for j, pixels in enumerate(row["af19_samples"][:AF_STRIPS], start=1):
        width = row["n_samp_ac"][j]
        gate, rate = row["gates"][j], row["background"][j]
        if width not in (AC_PIXELS // 2, AC_PIXELS) or row["n_samp_al"][j] != AL_SAMPLES:
            continue
        if gate is None or rate is None or not 0 <= gate <= 12:
            continue
        if pixels is None or len(pixels) != AL_SAMPLES * width:
            continue
        strip = np.array(pixels, float).reshape(AL_SAMPLES, width)
        pixels_per_sample = AC_PIXELS // width
        strip -= rate * exposure_seconds(gate) * pixels_per_sample
        image[j - 1] = strip.sum(axis=1)
        peak[j - 1] = strip.max()
    return image, peak


def extract(folder, catalog):
    selected = pa.array(catalog["source_id"])
    records, geometry, profiles, peaks = [], [], [], []
    counts = dict.fromkeys(catalog["source_id"], 0)
    for name, group in FILES.items():
        print(f"Reading {name}, row group {group}", flush=True)
        with pq.ParquetFile(folder / name, page_checksum_verification=True) as file:
            for batch in file.iter_batches(row_groups=[group], columns=COLUMNS, batch_size=512):
                match = pc.is_in(batch["source_id"], value_set=selected)
                for row in batch.filter(match).to_pylist():
                    sid = row["source_id"]
                    counts[sid] += 1
                    if row["g_class"] > 1 or len(row["sm_samples"] or []) != SKY_MAPPER_SAMPLES:
                        continue
                    image, peak = profile(row)
                    records.append((sid, row["transit_id"]))
                    geometry.append([row[k][1:1 + AF_STRIPS] for k in GEOMETRY])
                    profiles.append(image)
                    peaks.append(peak)
    np.testing.assert_array_equal(list(counts.values()), catalog["records"])
    if len(set(records)) != len(records):
        raise ValueError("Duplicate source and transit ID")
    sid, tid = np.array(records, dtype=np.int64).T
    order = np.lexsort((tid, sid))
    stars = catalog[np.searchsorted(catalog["source_id"], sid[order])]
    return (stars, tid[order], np.array(geometry, float)[order],
            np.array(profiles)[order], np.array(peaks)[order])


def scatter(y):
    """Median absolute deviation in Gaussian standard deviations."""
    return 1.4826 * np.nanmedian(abs(y - np.nanmedian(y, axis=0)), axis=0)


def calibration(x, y, groups, train):
    """Fit the instrument response on the training stars by robust ridge regression."""
    pred = np.broadcast_to(np.median(y[train], axis=0), y.shape).copy()
    effects = [np.zeros((g.max() + 1, y.shape[1])) for g, _ in groups]
    ridge = 0.15 * np.eye(x.shape[1])
    for clip_sigma in [9] * 2 + [5] * 7:
        residual = y - pred
        sigma = np.maximum(1e-4, scatter(residual[train]))
        use = train & (np.max(abs(residual / sigma), axis=1) < clip_sigma)
        b = x[use]
        pred += x @ np.linalg.solve(b.T @ b + ridge, b.T @ residual[use])
        for j, (group, penalty) in enumerate(groups):
            idx, old = group[use], effects[j]
            adjusted = y[use] - pred[use] + old[idx]
            sums = np.stack([np.bincount(idx, weights=v, minlength=len(old))
                             for v in adjusted.T], axis=1)
            counts = np.bincount(idx, minlength=len(old))[:, None]
            effects[j] = sums / (counts + penalty)
            pred += (effects[j] - old)[group]
    return pred


def corrected(stars, tid, day, gate, ccd, raw, first):
    z = np.fft.rfft(raw, axis=1)[:, :7]
    z /= z[:, :1]
    left = np.array([1, 1, 2, 2, 3])
    right = np.array([1, 2, 2, 3, 3])
    phase = np.angle(z[:, left] * z[:, right] * z[:, left + right].conj())
    log_amp = np.log(np.maximum(abs(z[:, 1:]), 1e-8 if first else 1e-6))
    y = np.column_stack([log_amp, phase])

    pos = -AL_SAMPLES * np.angle(z[:, 1])
    midpoint = (AL_SAMPLES - 1) / 2
    centre = np.clip((pos / (2 * np.pi)) % AL_SAMPLES - midpoint, -2.6, 2.6)
    ac_pixel = tid & 0xFFF
    ac = (ac_pixel - AC_CENTER) / AC_SCALE
    colour = np.clip(np.nan_to_num(stars["bp_rp"] - 1), -0.7, 1.5)
    mag = stars["g"]
    counts = raw.sum(axis=1)
    if first:
        g = np.clip(mag - np.median(mag), -2, 2)
        flux = np.log(np.maximum(counts, 1e4) / 1e6)
    else:
        g = np.clip(mag - 11, -0.8, 0.95)
        flux = np.log(np.clip(counts, 5e4, 4e6) / 1e6)
    x = np.column_stack([np.ones(len(tid)), colour, colour**2, ac, ac**2, centre,
                         centre**2, flux, flux**2, g, g**2, np.cos(pos), np.sin(pos),
                         np.cos(2*pos), np.sin(2*pos), np.cos(pos)*ac, np.sin(pos)*ac])
    field, row = (tid >> 15) & 3, (tid >> 12) & 7
    row = field * ROWS_PER_FIELD + row - 1
    epoch = (day / CALIBRATION_DAYS).astype(int)
    field_rows = 2 * ROWS_PER_FIELD
    # Each group index is paired with its ridge penalty.
    groups = [(gate, 3), (row * AF_STRIPS + ccd, 3), (epoch, 3),
              (gate * AF_STRIPS + ccd, 15), (gate * field_rows + row, 15),
              (epoch * AF_STRIPS + ccd, 40), (epoch * field_rows + row, 40)]
    if first:
        groups.append((np.zeros(len(tid), int), 40))

    detector = "af1" if first else "af2_9"
    ref = stars[detector + "_ref"].astype(bool)
    folds = stars[detector + "_fold"]
    if (folds < 0).any():
        raise ValueError(f"Missing calibration split for {detector}")
    residual = np.empty_like(y)
    for fold in np.unique(folds):
        test = folds == fold
        pred = calibration(x, y, groups, ref & ~test)
        residual[test] = y[test] - pred[test]
    return residual


def accepted_windows(geometry, raw, peak, first):
    angle, gate, flag, pitch = geometry.transpose(1, 0, 2)
    flux = raw.sum(axis=2)
    if first:
        long_exposure = (gate == 0) | ((gate >= 8) & (gate <= 12))
        ok = ((flag == BIAS_FALLBACK) & long_exposure & (peak > 1000)
              & (flux >= 2e4) & (flux <= 5e6) & np.isfinite(angle)
              & (pitch >= 58.8) & (pitch <= 59.05))
        ok[:, 1:] = False
    else:
        ok = ((flag == 0) & (gate >= 0) & (gate <= 12) & np.isfinite(angle + flux)
              & (flux > 1e4) & (peak > 1500))
        ok[:, 0] = False
    return ok


def reduce_group(stars, tid, geometry, raw, peak, first):
    """Keep the best window in each group of near-duplicate transits."""
    angle, gate = geometry[:, 0], geometry[:, 1]
    day = (tid >> 17) * TRANSIT_TICK_SECONDS / SECONDS_PER_DAY
    ok = accepted_windows(geometry, raw, peak, first)
    sid = stars["source_id"]
    ix = np.flatnonzero(ok.any(axis=1)) if first else np.arange(len(tid))
    gaps = (np.diff(sid[ix]) != 0) | (np.diff(day[ix]) >= DUPLICATE_GAP_DAYS)
    size = ok.sum(axis=1)
    keep = [chunk[np.argmax(size[chunk])] for chunk in np.split(ix, np.flatnonzero(gaps) + 1)]
    ok[~np.isin(np.arange(len(tid)), keep)] = False
    i, j = np.where(ok)

    epoch = day[i] - (day[i].min() if first else day.min())
    values = corrected(stars[i], tid[i], epoch, gate[i, j].astype(int), j, raw[i, j], first)
    if first:
        scale = scatter(values[stars["af1_ref"][i] == 1])
        use = i[sid[i] == TARGET]
        profiles = values[sid[i] == TARGET]
    else:
        cube = np.full((len(tid), AF_STRIPS, values.shape[1]), np.nan)
        cube[i, j] = values
        valid = ok.sum(axis=1) >= 3
        collapsed = np.nanmedian(cube[valid], axis=1)
        scale = scatter(collapsed[stars["ruwe"][valid] < 1.25])
        use = np.flatnonzero(valid & (sid == TARGET))
        profiles = collapsed[sid[valid] == TARGET]
    return scale, tid[use], day[use], angle[use, ok[use].argmax(axis=1)], profiles


def main(folder):
    catalog = np.genfromtxt(DATA / "sources.csv", delimiter=",", names=True,
                            dtype="i8,i1,i2,f4,f4,f4,i1,i1,i1,i1")
    catalog.sort(order="source_id")
    if len(catalog) != 589 or len(np.unique(catalog["source_id"])) != len(catalog):
        raise ValueError("Expected the 589 distinct sources in data/sources.csv")
    target = catalog[catalog["source_id"] == TARGET]
    if len(target) != 1 or target["af1_ref"][0] or target["af2_9_ref"][0]:
        raise ValueError("The target must be present and excluded from calibration")
    stars, tid, geom, raw, peak = extract(folder, catalog)
    raw = raw.astype(float)
    first = reduce_group(stars, tid, geom, raw, peak, True)
    # Fit AF2–9 within each cohort and average their scales. The target is in cohort 0.
    later = []
    for cohort in (0, 1):
        use = stars["cohort"] == cohort
        later.append(reduce_group(stars[use], tid[use], geom[use], raw[use], peak[use], False))
    scale = np.mean([r[0] for r in later], axis=0)
    with (DATA / "visits.csv").open() as f:
        rows = list(csv.reader(f))[1:]
    with (DATA / "scales.csv").open() as f:
        weights = {r[0]: np.array(r[1:], float) for r in list(csv.reader(f))[1:]}
    for name, result in [("AF1", first), ("AF2-9", (scale, *later[0][1:]))]:
        scale, ids, times, angles, features = result
        expected = [r for r in rows if r[0] == name]
        np.testing.assert_array_equal(ids, np.array([r[1] for r in expected], np.int64))
        actual = np.column_stack([times - later[0][2].min(), angles, features])
        np.testing.assert_allclose(actual, np.array([r[2:] for r in expected], float),
                                   atol=1e-8, rtol=1e-6)
        np.testing.assert_allclose(np.maximum(scale, MIN_SCALE), weights[name], atol=1e-8, rtol=1e-6)
        print(f"{name}: {len(ids)} visits and all 11 scales matched.")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("folder", type=Path, nargs="?")
    parser.add_argument("--sources", action="store_true", help="List the four public input URLs.")
    args = parser.parse_args()
    if args.sources:
        print("\n".join(ARCHIVE + name for name in FILES))
    elif args.folder:
        main(args.folder)
    else:
        parser.error("Specify a local Gaia directory or --sources")
