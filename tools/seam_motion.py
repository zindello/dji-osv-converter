#!/usr/bin/env python3
"""Seam quality in motion: the seam engines and morph directions, measured and shown.

``tools/ab_compare.py`` judges single frames. This renders a run of
consecutive frames of each test window at full 8K with every seam variant
(production's path at ``ee1e170``, the device engine, each with the legacy
and the corrected morph, and the seam stack off) and measures what a still
cannot show, over the seam belt only:

- **mismatch**: the seam stack's own figure, how far the two lenses still
  disagree in the blend band after the repair (10-bit codes, lower is
  better);
- **flicker**: the mean second difference in time of the belt's luma,
  ``|Y[t-1] - 2 Y[t] + Y[t+1]|`` (10-bit codes, lower is steadier). Scene
  motion and sensor noise are the same for every variant of the same frames,
  so a difference between variants is the seam: a path that jumps, a flow
  that shimmers;
- **sharpness**: the variance of the Laplacian of the belt's luma (higher is
  sharper; a blend of misaligned lenses is softer);
- where DJI Studio's export of the same frames exists, **SSIM and PSNR
  against DJI inside the belt** (half resolution, 8-bit luma, our tones
  matched to DJI's; higher is closer to DJI), and DJI's own flicker in the
  belt relative to the rest of its frame, beside ours.

The belt is split into the part within 60 degrees of the horizon ("mid") and
the rest ("polar"): at the nadir the camera's own mount sits centimetres from
both lenses and no seam can be right.

It also writes, per window, ``panel_<window>.mp4``: the two seam crossings at
the horizon, 1:1 pixels, production's path beside the device engine with the
legacy and the corrected morph, for judging the look in motion.

    python tools/seam_motion.py --out ab_out/seam_motion
    python tools/seam_motion.py --out ab_out/seam_motion --frames 90 --windows-named worst_f230

Levelling is "plain", so the seams stay at the meridians x = W/4 and 3W/4
and DJI's plain export is the frame-aligned reference. Everything under
``--out`` is footage-derived and must never be committed (``ab_out/`` is
gitignored). One stitcher is resident at a time.
"""

from __future__ import annotations

import argparse
import json
import logging
import sys
import time
from fractions import Fraction
from pathlib import Path

import cv2
import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))
sys.path.insert(0, str(ROOT / "tools"))

import ab_compare as ab  # noqa: E402
import validate_against_dji as vd  # noqa: E402
from dji_osv_converter import Stitcher360, iter_pairs  # noqa: E402
from dji_osv_converter.pipeline import clear_geometry_cache  # noqa: E402
from dji_osv_converter.stitch_gpu import p010_to_bgr, pick_device  # noqa: E402

log = logging.getLogger("seam_motion")

W, H = ab.W, ab.H
MID_LAT_DEG = 60.0

# The baseline is first: the DJI alignment and the paired differences hang off it.
VARIANTS = {
    "ee1e170": {"desc": "production at ee1e170: seam stack on the CPU (DIS flow), legacy morph",
                "kw": {"single_pass": True, "seam_engine": "cpu"}},
    "new": {"desc": "the candidate: seam stack on the device (Lucas-Kanade flow), legacy morph",
            "kw": {"single_pass": True, "seam_engine": "gpu"}},
    "new_corrected": {"desc": "device seam stack, seam_morph=\"corrected\" (opt-in)",
                      "kw": {"single_pass": True, "seam_engine": "gpu",
                             "seam_morph": "corrected"}},
    "cpu_corrected": {"desc": "CPU seam stack, seam_morph=\"corrected\" (opt-in)",
                      "kw": {"single_pass": True, "seam_engine": "cpu",
                             "seam_morph": "corrected"}},
    "seam_off": {"desc": "seam stack off (static blend): the scale of what the stack does",
                 "kw": {"single_pass": True, "seam_engine": "gpu", "seam_flow": False}},
}
PANEL = ("ee1e170", "new", "new_corrected")
PANEL_LABEL = {"ee1e170": "ee1e170 (production)", "new": "new engine, legacy morph",
               "new_corrected": "new engine, corrected morph"}
CELL_W, CELL_H = 640, 540
PANEL_REGIONS = ("seam_left", "seam_right")


# ---- measures ---------------------------------------------------------------

def belt_masks(h: int, w: int, band_rows: tuple[int, int], full_h: int = H) -> dict:
    """Bool masks of an (h, w) plain-levelled frame: belt mid, belt polar, outside.

    ``band_rows`` are the stitcher's seam rows at ``full_h``; the masks may be
    for a smaller frame of the same layout.
    """
    scale = h / full_h
    belt = ab.seam_mask(h, w, (band_rows[0] * scale, band_rows[1] * scale))
    lat = 90.0 - (np.arange(h) + 0.5) / h * 180.0
    mid_rows = (np.abs(lat) <= MID_LAT_DEG)[:, None]
    return {"mid": belt & mid_rows, "polar": belt & ~mid_rows, "outside": ~belt}


def flicker(prev: np.ndarray, cur: np.ndarray, nxt: np.ndarray) -> float:
    """Mean second difference in time of three samples of the same pixels."""
    d = prev.astype(np.int32) - 2 * cur.astype(np.int32) + nxt.astype(np.int32)
    return float(np.abs(d).mean())


def tone_match_grey(src: np.ndarray, ref: np.ndarray) -> np.ndarray:
    """Monotonic histogram match of an 8-bit grey image to another's tones.

    The one-channel form of ``validate_against_dji.match_tone``: it applies
    whatever 1-D curve best aligns the tones and cannot move a pixel.
    """
    a_cdf = np.cumsum(np.bincount(src.ravel(), minlength=256)).astype(np.float64) / src.size
    b_cdf = np.cumsum(np.bincount(ref.ravel(), minlength=256)).astype(np.float64) / ref.size
    lut = np.interp(a_cdf, b_cdf, np.arange(256))
    return np.clip(np.rint(lut), 0, 255).astype(np.uint8)[src]


def ssim_map(a: np.ndarray, b: np.ndarray) -> np.ndarray:
    """Per-pixel SSIM of two 8-bit grey images (Gaussian window, Wang et al.)."""
    a, b = a.astype(np.float32), b.astype(np.float32)
    c1, c2 = (0.01 * 255) ** 2, (0.03 * 255) ** 2
    win, sig = (11, 11), 1.5
    mu_a, mu_b = cv2.GaussianBlur(a, win, sig), cv2.GaussianBlur(b, win, sig)
    sa = cv2.GaussianBlur(a * a, win, sig) - mu_a * mu_a
    sb = cv2.GaussianBlur(b * b, win, sig) - mu_b * mu_b
    sab = cv2.GaussianBlur(a * b, win, sig) - mu_a * mu_b
    return ((2 * mu_a * mu_b + c1) * (2 * sab + c2)) / ((mu_a * mu_a + mu_b * mu_b + c1)
                                                        * (sa + sb + c2))


def psnr8(a: np.ndarray, b: np.ndarray) -> float:
    mse = float(((a.astype(np.float32) - b.astype(np.float32)) ** 2).mean())
    return float("inf") if mse < 1e-9 else float(10 * np.log10(255.0 ** 2 / mse))


def half_grey(Y: np.ndarray) -> np.ndarray:
    """A p010 luma plane as half-resolution 8-bit grey (limited range kept)."""
    y = cv2.resize(Y, (Y.shape[1] // 2, Y.shape[0] // 2), interpolation=cv2.INTER_AREA)
    return np.clip(np.rint(y.astype(np.float32) / 256.0), 0, 255).astype(np.uint8)


def half_bgr(Y: np.ndarray, UV: np.ndarray) -> np.ndarray:
    """p010 planes as half-resolution 8-bit BGR (for the DJI alignment)."""
    y = cv2.resize(Y, (Y.shape[1] // 2, Y.shape[0] // 2), interpolation=cv2.INTER_AREA)
    uv = np.empty((y.shape[0] // 2, y.shape[1]), np.uint16)
    uv[:, 0::2] = cv2.resize(UV[:, 0::2], (y.shape[1] // 2, y.shape[0] // 2),
                             interpolation=cv2.INTER_AREA)
    uv[:, 1::2] = cv2.resize(UV[:, 1::2], (y.shape[1] // 2, y.shape[0] // 2),
                             interpolation=cv2.INTER_AREA)
    return p010_to_bgr(y, uv)


def crop_bgr(Y: np.ndarray, UV: np.ndarray, centre: tuple[int, int],
             size: tuple[int, int] = (CELL_W, CELL_H)) -> np.ndarray:
    """A 1:1 crop of the output as 8-bit BGR, converted from the planes."""
    cw, ch = size
    x0 = int(np.clip(centre[0] - cw // 2, 0, Y.shape[1] - cw)) & ~1
    y0 = int(np.clip(centre[1] - ch // 2, 0, Y.shape[0] - ch)) & ~1
    return p010_to_bgr(np.ascontiguousarray(Y[y0:y0 + ch, x0:x0 + cw]),
                       np.ascontiguousarray(UV[y0 // 2:(y0 + ch) // 2, x0:x0 + cw]))


def summarise(series: list[float | None]) -> dict | None:
    v = np.array([x for x in series if x is not None], np.float64)
    if not v.size:
        return None
    return {"mean": float(v.mean()), "p95": float(np.percentile(v, 95)),
            "max": float(v.max()), "min": float(v.min()), "n": int(v.size)}


def paired(a: list[float | None], b: list[float | None], lower_is_better: bool) -> dict | None:
    """Frame by frame, ``b`` against ``a``: the mean difference and who wins."""
    d = np.array([y - x for x, y in zip(a, b) if x is not None and y is not None], np.float64)
    if not d.size:
        return None
    better = (d < 0) if lower_is_better else (d > 0)
    return {"mean_diff": float(d.mean()),
            "sem": float(d.std(ddof=1) / np.sqrt(d.size)) if d.size > 1 else 0.0,
            "frames_better_pct": 100.0 * float(better.mean()),
            "frames_equal_pct": 100.0 * float((d == 0).mean()), "n": int(d.size)}


# ---- the DJI reference --------------------------------------------------------

def dji_frames(path: str, start: int, count: int):
    """Frames ``start .. start+count-1`` of a DJI export, half-resolution 8-bit BGR."""
    import av
    with av.open(path) as c:
        v = c.streams.video[0]
        v.thread_type = "AUTO"
        for i, fr in enumerate(c.decode(v)):
            if i < start:
                continue
            if i >= start + count:
                return
            yield fr.to_ndarray(width=W // 2, height=H // 2, format="bgr24",
                                interpolation="AREA")


# ---- the run ------------------------------------------------------------------

def render_window(win: dict, vname: str, kw: dict, device: str, frames: int, dji: dict | None,
                  want_panel: bool) -> dict:
    """One variant over one window: per-frame measures, and the panel crops."""
    st = Stitcher360.from_file(win["clip"], width=W, height=H, levelling="plain")
    g = ab.build_stitcher(st, device, kw)
    seam = kw.get("seam_flow", "auto")
    out: dict = {"post": [], "pre": [], "engaged": [], "flicker_mid": [], "flicker_polar": [],
                 "sharp_mid": [], "crops": {r: [] for r in PANEL_REGIONS} if want_panel else {}}
    if dji is not None:
        out.update(dji_ssim_mid=[], dji_ssim_polar=[], dji_psnr_mid=[], dji_psnr_polar=[],
                   half_flicker_mid=[], half_flicker_outside=[])
    masks = half = None
    hist: list = []                                    # the last frames' belt luma
    hist_half: list = []
    n = 0
    for idx, f0, f1 in iter_pairs(win["clip"], start=win["frame"], count=frames,
                                  fmt="yuv420p10le"):
        Y, UV = g.stitch_yuv(f0, f1, st.levelling_for(idx), seam_flow=seam)
        s = g.seam_stats or {}
        if masks is None:
            m = belt_masks(H, W, g._sf_rows)
            masks = {k: np.flatnonzero(v) for k, v in m.items() if k != "outside"}
            mid2d = m["mid"]
            if dji is not None:
                half = belt_masks(H // 2, W // 2, g._sf_rows)
        out["pre"].append(s.get("pre"))
        out["post"].append(s.get("post") if s.get("flow") else s.get("pre"))
        out["engaged"].append(bool(s.get("flow")))
        y10 = Y >> 6
        flat = y10.ravel()
        hist.append({k: flat[i].astype(np.int16) for k, i in masks.items()})
        if len(hist) == 3:
            for k in ("mid", "polar"):
                out[f"flicker_{k}"].append(flicker(hist[0][k], hist[1][k], hist[2][k]))
            hist.pop(0)
        lap = cv2.Laplacian(y10.astype(np.float32), cv2.CV_32F)
        out["sharp_mid"].append(float(lap[mid2d].var()))
        if dji is not None:
            if "R" not in dji:                          # the baseline's first frame aligns
                ours = half_bgr(Y, UV)
                dji["R"], dji["score"] = vd.find_alignment(ours, dji["first_bgr"])
                log.info("  DJI alignment score %.4f", dji["score"])
                dji["grey"] = [cv2.cvtColor(vd.apply_rotation(b, dji["R"].T),
                                            cv2.COLOR_BGR2GRAY) for b in dji["bgr"]]
                dji["bgr"] = None                       # (kept only until aligned)
            ref = dji["grey"][n]
            mine = tone_match_grey(half_grey(Y), ref)
            sm = ssim_map(mine, ref)
            for k in ("mid", "polar"):
                out[f"dji_ssim_{k}"].append(float(sm[half[k]].mean()))
                out[f"dji_psnr_{k}"].append(psnr8(mine[half[k]], ref[half[k]]))
            hist_half.append({k: mine[half[k]].astype(np.int16) for k in ("mid", "outside")})
            if len(hist_half) == 3:
                for k in ("mid", "outside"):
                    out[f"half_flicker_{k}"].append(
                        flicker(hist_half[0][k], hist_half[1][k], hist_half[2][k]))
                hist_half.pop(0)
        if want_panel:
            for r in PANEL_REGIONS:
                out["crops"][r].append(crop_bgr(Y, UV, ab.REGIONS[r]))
        n += 1
    out["frames"] = n
    del g
    ab.free_device(device)
    return out


def dji_own_flicker(dji: dict, band_rows: tuple[int, int]) -> dict:
    """DJI's export: flicker in the belt and outside it, the same way as ours."""
    half = belt_masks(H // 2, W // 2, band_rows)
    out = {"mid": [], "outside": []}
    g = dji["grey"]
    for t in range(1, len(g) - 1):
        for k in out:
            out[k].append(flicker(g[t - 1][half[k]], g[t][half[k]], g[t + 1][half[k]]))
    return out


def write_panel(path: Path, crops: dict[str, dict[str, list]], rate: Fraction) -> None:
    """The seam crossings of the panel variants side by side, as H.264."""
    import av
    names = [v for v in PANEL if v in crops]
    n = min(len(crops[v][PANEL_REGIONS[0]]) for v in names)
    w, h = CELL_W * len(names), CELL_H * len(PANEL_REGIONS)
    codec = next(c for c in ("h264_videotoolbox", "libx264") if c in av.codecs_available)
    with av.open(str(path), "w") as out:
        vs = out.add_stream(codec, rate=rate)
        vs.width, vs.height, vs.pix_fmt = w, h, "yuv420p"
        vs.bit_rate = 40_000_000
        for t in range(n):
            canvas = np.zeros((h, w, 3), np.uint8)
            for r, region in enumerate(PANEL_REGIONS):
                for c, v in enumerate(names):
                    cell = crops[v][region][t].copy()
                    label = f"{PANEL_LABEL[v]} | {region.replace('_', ' ')}"
                    cell[:36] = 0                       # a strip for the label, off the seam
                    cv2.putText(cell, label, (10, 25), cv2.FONT_HERSHEY_SIMPLEX, 0.6,
                                (255, 255, 255), 1, cv2.LINE_AA)
                    canvas[r * CELL_H:(r + 1) * CELL_H, c * CELL_W:(c + 1) * CELL_W] = cell
            fr = av.VideoFrame.from_ndarray(canvas, format="bgr24")
            out.mux(vs.encode(fr.reformat(format="yuv420p")))
        out.mux(vs.encode())


# name, key, lower is better, unit, decimals
MEASURES = (
    ("mismatch before the stack", "pre", True, "10-bit codes", 2),
    ("mismatch after the stack", "post", True, "10-bit codes", 2),
    ("flicker, belt mid", "flicker_mid", True, "10-bit codes", 3),
    ("flicker, belt polar", "flicker_polar", True, "10-bit codes", 3),
    ("sharpness, belt mid", "sharp_mid", False, "Laplacian variance", 1),
    ("SSIM against DJI, belt mid", "dji_ssim_mid", False, "", 4),
    ("SSIM against DJI, belt polar", "dji_ssim_polar", False, "", 4),
    ("PSNR against DJI, belt mid", "dji_psnr_mid", False, "dB", 2),
    ("PSNR against DJI, belt polar", "dji_psnr_polar", False, "dB", 2),
)


def report(results: dict, frames: int) -> str:
    """The measures as Markdown: one table per window, then the paired verdicts."""
    L = [f"# Seam quality in motion ({frames} consecutive frames a window)", "",
         "Means over the frames; `p95` is the 95th percentile of the per-frame values "
         "(a pop shows there before it moves a mean). Lower is better for mismatch and "
         "flicker, higher for sharpness, SSIM and PSNR.", ""]
    for wn, res in results["windows"].items():
        names = list(res["variants"])
        L += [f"## {wn}: {res['role']}", "",
              "| measure | " + " | ".join(f"`{v}`" for v in names) + " |",
              "|---|" + "---:|" * len(names)]
        for title, key, _low, unit, dec in MEASURES:
            cells = []
            for v in names:
                s = res["variants"][v]["summary"].get(key)
                cells.append("" if s is None else f"{s['mean']:.{dec}f} (p95 {s['p95']:.{dec}f})")
            if any(cells):
                L.append(f"| {title}{', ' + unit if unit else ''} | " + " | ".join(cells) + " |")
        cells = [f"{100.0 * np.mean(res['variants'][v]['series']['engaged']):.0f} %"
                 for v in names]
        L.append("| frames the flow engaged on | " + " | ".join(cells) + " |")
        if res.get("dji"):
            d = res["dji"]
            L += ["", f"DJI's export of the same frames (alignment score {d['score']:.3f}), "
                  "half resolution, 8-bit: flicker in the belt (mid) relative to the rest of "
                  "the frame, DJI's own "
                  f"**{d['flicker_ratio']:.3f}**; ours: "
                  + ", ".join(f"`{v}` {res['variants'][v]['half_flicker_ratio']:.3f}"
                              for v in names) + "."]
        L += ["", "Frame by frame against `ee1e170` (mean difference, standard error of that "
              "mean, share of frames on which the variant is better):", "",
              "| measure | " + " | ".join(f"`{v}`" for v in names[1:]) + " |",
              "|---|" + "---|" * (len(names) - 1)]
        for title, key, low, _unit, dec in MEASURES:
            cells = []
            for v in names[1:]:
                p = res["variants"][v]["paired"].get(key)
                cells.append("" if p is None else
                             f"{p['mean_diff']:+.{dec}f} ± {p['sem']:.{dec}f}, better on "
                             f"{p['frames_better_pct']:.0f} %")
            if any(cells):
                L.append(f"| {title} ({'lower' if low else 'higher'} is better) | "
                         + " | ".join(cells) + " |")
        if "seam_off" in names:
            off = res["variants"]["seam_off"]["summary"]
            L += ["", "Flicker the seam repair adds over the static blend (belt mid / belt "
                  "polar, 10-bit codes): "
                  + ", ".join(
                      f"`{v}` {res['variants'][v]['summary']['flicker_mid']['mean'] - off['flicker_mid']['mean']:+.2f}"
                      f" / {res['variants'][v]['summary']['flicker_polar']['mean'] - off['flicker_polar']['mean']:+.2f}"
                      for v in names if v != "seam_off") + "."]
        L.append("")
    L += verdicts(results)
    return "\n".join(L)


def verdict(p: dict | None, lower_is_better: bool) -> str:
    """One paired comparison in a word: equal within two standard errors, or not."""
    if p is None or p.get("n", 2) < 2:               # one frame is not a comparison
        return ""
    if abs(p["mean_diff"]) <= 2.0 * p["sem"] or p["mean_diff"] == 0.0:
        return "equal"
    return "better" if (p["mean_diff"] < 0) == lower_is_better else "worse"


def verdicts(results: dict) -> list[str]:
    """Every window on one table per variant: the difference from ``ee1e170`` and a word."""
    L: list[str] = []
    names = [v for v in results.get("variants", {}) if v != "ee1e170"]
    if not names:
        names = sorted({v for res in results["windows"].values() for v in res["variants"]}
                       - {"ee1e170"})
    keys = [m for m in MEASURES if m[1] != "pre"]
    for v in names:
        table = {}
        for wn, res in results["windows"].items():
            paired_v = res["variants"].get(v, {}).get("paired") or {}
            table[wn] = [None if paired_v.get(key) is None else
                         f"{paired_v[key]['mean_diff']:+.{dec}f} "
                         f"{verdict(paired_v[key], low)}".rstrip()
                         for _title, key, low, _unit, dec in keys]
        cols = [i for i in range(len(keys)) if any(row[i] for row in table.values())]
        if not cols:
            continue
        L += [f"## `{v}` against `ee1e170`, every window", "",
              "Mean difference per frame, and a word: \"equal\" when the difference is within "
              "two standard errors of its mean (consecutive frames are not independent, so "
              "this errs towards calling a difference real).", "",
              "| window | " + " | ".join(keys[i][0] for i in cols) + " |",
              "|---|" + "---|" * len(cols),
              *(f"| {wn} | " + " | ".join(row[i] or "" for i in cols) + " |"
                for wn, row in table.items()), ""]
    return L


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("--out", default=str(ROOT / "ab_out" / "seam_motion"))
    ap.add_argument("--device", default=None, help="torch device (default: best)")
    ap.add_argument("--frames", type=int, default=60, help="consecutive frames a window")
    ap.add_argument("--windows", default=None, help="JSON list of windows (as ab_compare's)")
    ap.add_argument("--windows-named", nargs="*", default=None, help="subset of window names")
    ap.add_argument("--variants", nargs="*", default=None, help="subset of variant names")
    ap.add_argument("--no-dji", action="store_true", help="skip the DJI reference")
    ap.add_argument("--no-panel", action="store_true", help="write no panel video")
    ap.add_argument("--report-only", action="store_true",
                    help="rewrite report.md from the metrics.json already in --out")
    args = ap.parse_args()
    logging.basicConfig(level=logging.INFO, format="%(message)s")
    if args.report_only:
        results = json.loads((Path(args.out) / "metrics.json").read_text())
        (Path(args.out) / "report.md").write_text(report(results, results["frames"]))
        return 0
    if args.frames < 3:
        ap.error("--frames must be at least 3 (flicker needs three)")
    out = Path(args.out)
    out.mkdir(parents=True, exist_ok=True)
    device = args.device or pick_device()
    windows = json.loads(Path(args.windows).read_text()) if args.windows else ab.DEFAULT_WINDOWS
    if args.windows_named:
        windows = [w for w in windows if w["name"] in args.windows_named]
    variants = {k: v for k, v in VARIANTS.items() if not args.variants or k in args.variants}
    if "ee1e170" not in variants:
        raise SystemExit("the ee1e170 variant is required (everything is judged against it)")

    results: dict = {"generated": time.strftime("%Y-%m-%d %H:%M"), "device": str(device),
                     "frames": args.frames, "mid_lat_deg": MID_LAT_DEG,
                     "variants": {k: v["desc"] for k, v in variants.items()}, "windows": {}}
    for win in windows:
        wn = win["name"]
        log.info("%s (%s, frames %d to %d)", wn, Path(win["clip"]).name, win["frame"],
                 win["frame"] + args.frames - 1)
        dji = None
        if win.get("dji") and not args.no_dji:
            bgr = list(dji_frames(win["dji"], win["frame"], args.frames))
            dji = {"bgr": bgr, "first_bgr": bgr[0]}
        res: dict = {"role": win["role"], "clip": Path(win["clip"]).name, "start": win["frame"],
                     "variants": {}}
        crops: dict = {}
        band_rows = None
        for vname, var in variants.items():
            t0 = time.time()
            r = render_window(win, vname, var["kw"], device, args.frames, dji,
                              want_panel=not args.no_panel and vname in PANEL)
            if r["crops"]:
                crops[vname] = r.pop("crops")
            else:
                r.pop("crops")
            n = r.pop("frames")
            entry = {"series": r, "summary": {k: summarise(v) for k, v in r.items()
                                              if k != "engaged"}, "frames": n}
            if dji is not None:
                entry["half_flicker_ratio"] = (float(np.mean(r["half_flicker_mid"]))
                                               / float(np.mean(r["half_flicker_outside"])))
            base = res["variants"].get("ee1e170", {}).get("series")
            entry["paired"] = ({} if base is None else
                               {key: paired(base[key], r[key], low)
                                for _t, key, low, _u, _d in MEASURES if key in r})
            res["variants"][vname] = entry
            post = entry["summary"]["post"]
            log.info("  %-14s %d frames in %.0f s: mismatch %s, flicker mid %.3f", vname, n,
                     time.time() - t0, "n/a" if post is None else f"{post['mean']:.2f}",
                     entry["summary"]["flicker_mid"]["mean"])
            clear_geometry_cache()
        if dji is not None:
            st = Stitcher360.from_file(win["clip"], width=W, height=H, levelling="plain")
            g = ab.build_stitcher(st, device, variants["ee1e170"]["kw"])
            band_rows = g._sf_rows
            del g
            ab.free_device(device)
            own = dji_own_flicker(dji, band_rows)
            res["dji"] = {"score": float(dji["score"]), "flicker_mid": summarise(own["mid"]),
                          "flicker_outside": summarise(own["outside"]),
                          "flicker_ratio": float(np.mean(own["mid"]) / np.mean(own["outside"]))}
        if crops:
            import av
            with av.open(win["clip"]) as src:
                rate = Fraction(next(s for s in src.streams.video
                                     if s.codec_context.name != "mjpeg").average_rate)
            write_panel(out / f"panel_{wn}.mp4", crops, rate)
            log.info("  wrote %s", out / f"panel_{wn}.mp4")
        results["windows"][wn] = res
        (out / "metrics.json").write_text(json.dumps(results, indent=1))
        (out / "report.md").write_text(report(results, args.frames))
    log.info("wrote %s and %s", out / "report.md", out / "metrics.json")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
