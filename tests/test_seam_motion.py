"""The measures of ``tools/seam_motion.py``, on synthetic frames (no footage)."""

from __future__ import annotations

import sys
import tempfile
import unittest
from fractions import Fraction
from pathlib import Path

import numpy as np

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT / "tools"))

import seam_motion as sm  # noqa: E402


class TestBelt(unittest.TestCase):
    def test_the_belt_is_at_the_meridians_and_split_by_latitude(self):
        m = sm.belt_masks(180, 360, (1820, 2020))             # the rig frame's seam rows
        self.assertEqual(m["mid"].shape, (180, 360))
        self.assertFalse((m["mid"] & m["polar"]).any())
        self.assertTrue(((m["mid"] | m["polar"]) == ~m["outside"]).all())
        # The seams of a plain-levelled frame are at a quarter and three quarters.
        self.assertTrue(m["mid"][90, 90] and m["mid"][90, 270])
        self.assertFalse(m["mid"][90, 180] or m["mid"][90, 0])
        # Within 60 degrees of the horizon is "mid", the rest "polar".
        self.assertTrue(m["polar"][5, 90] and m["polar"][175, 90])
        self.assertFalse(m["mid"][5, 90])
        rows = np.flatnonzero(m["mid"].any(axis=1))
        self.assertEqual((rows[0], rows[-1]), (30, 149))

    def test_a_smaller_frame_gets_the_same_belt(self):
        full = sm.belt_masks(360, 720, (40, 320), full_h=360)
        half = sm.belt_masks(180, 360, (40, 320), full_h=360)
        for k in full:
            self.assertAlmostEqual(full[k].mean(), half[k].mean(), delta=0.01)


class TestMeasures(unittest.TestCase):
    def test_flicker_is_the_second_difference(self):
        a = np.full(100, 500, np.int16)
        self.assertEqual(sm.flicker(a, a, a), 0.0)
        self.assertEqual(sm.flicker(a, a + 10, a + 20), 0.0)       # steady motion is not flicker
        self.assertEqual(sm.flicker(a, a + 8, a), 16.0)            # a one-frame pop is
        big = np.full(10, 1023, np.uint16)                         # no wrap in narrow types
        self.assertEqual(sm.flicker(big, big * 0, big), 2046.0)

    def test_tone_match_moves_tones_not_pixels(self):
        rng = np.random.default_rng(1)
        ref = rng.integers(0, 256, (64, 64), dtype=np.uint8)
        darker = (ref * 0.5).astype(np.uint8)
        out = sm.tone_match_grey(darker, ref)
        self.assertLess(np.abs(out.astype(int) - ref.astype(int)).mean(), 2.0)
        self.assertGreater(np.abs(darker.astype(int) - ref.astype(int)).mean(), 30.0)
        # Monotonic: the order of any two pixels is kept.
        o = np.argsort(darker.ravel(), kind="stable")
        self.assertTrue((np.diff(out.ravel()[o].astype(int)) >= 0).all())

    def test_ssim_and_psnr(self):
        rng = np.random.default_rng(2)
        a = rng.integers(0, 256, (64, 64), dtype=np.uint8)
        self.assertAlmostEqual(float(sm.ssim_map(a, a).mean()), 1.0, places=5)
        self.assertEqual(sm.psnr8(a, a), float("inf"))
        b = rng.integers(0, 256, (64, 64), dtype=np.uint8)
        self.assertLess(float(sm.ssim_map(a, b).mean()), 0.2)
        near = np.clip(a.astype(int) + 4, 0, 255).astype(np.uint8)
        self.assertGreater(sm.psnr8(a, near), sm.psnr8(a, b))
        self.assertAlmostEqual(sm.psnr8(np.zeros((4, 4), np.uint8), np.full((4, 4), 255, np.uint8)),
                               0.0, places=5)

    def test_half_grey(self):
        y = np.full((8, 16), 512 << 6, np.uint16)
        g = sm.half_grey(y)
        self.assertEqual(g.shape, (4, 8))
        self.assertTrue((g == 128).all())

    def test_crop_is_one_to_one_and_stays_inside(self):
        y = np.full((1080, 1920), 512 << 6, np.uint16)
        uv = np.full((540, 1920), 512 << 6, np.uint16)
        for centre in ((0, 0), (960, 540), (1919, 1079)):
            self.assertEqual(sm.crop_bgr(y, uv, centre).shape, (sm.CELL_H, sm.CELL_W, 3))


class TestSummaries(unittest.TestCase):
    def test_summarise_skips_frames_without_a_value(self):
        s = sm.summarise([1.0, None, 3.0])
        self.assertEqual((s["mean"], s["max"], s["min"], s["n"]), (2.0, 3.0, 1.0, 2))
        self.assertIsNone(sm.summarise([None, None]))

    def test_paired_says_who_is_better(self):
        base, var = [10.0, 10.0, 10.0, None], [9.0, 8.0, 10.0, 1.0]
        low = sm.paired(base, var, lower_is_better=True)
        self.assertAlmostEqual(low["mean_diff"], -1.0)
        self.assertAlmostEqual(low["frames_better_pct"], 200 / 3)
        self.assertAlmostEqual(low["frames_equal_pct"], 100 / 3)
        self.assertEqual(low["n"], 3)
        high = sm.paired(base, var, lower_is_better=False)
        self.assertEqual(high["frames_better_pct"], 0.0)
        self.assertIsNone(sm.paired([None], [1.0], True))

    def test_a_verdict_is_a_word(self):
        self.assertEqual(sm.verdict(None, True), "")
        self.assertEqual(sm.verdict({"mean_diff": -1.0, "sem": 0.1}, True), "better")
        self.assertEqual(sm.verdict({"mean_diff": -1.0, "sem": 0.1}, False), "worse")
        self.assertEqual(sm.verdict({"mean_diff": 1.0, "sem": 0.1}, False), "better")
        self.assertEqual(sm.verdict({"mean_diff": 1.0, "sem": 0.6}, True), "equal")
        self.assertEqual(sm.verdict({"mean_diff": 0.0, "sem": 0.0}, True), "equal")
        self.assertEqual(sm.verdict({"mean_diff": -1.0, "sem": 0.0, "n": 1}, True), "")

    def test_the_baseline_is_first_and_on_the_panel(self):
        self.assertEqual(next(iter(sm.VARIANTS)), "ee1e170")
        self.assertEqual(sm.VARIANTS["ee1e170"]["kw"]["seam_engine"], "cpu")
        self.assertNotIn("seam_morph", sm.VARIANTS["ee1e170"]["kw"])
        self.assertNotIn("seam_morph", sm.VARIANTS["new"]["kw"])
        self.assertEqual(sm.VARIANTS["new_corrected"]["kw"]["seam_morph"], "corrected")
        self.assertTrue(set(sm.PANEL) <= set(sm.VARIANTS))


class TestReportAndPanel(unittest.TestCase):
    def _results(self) -> dict:
        def entry(shift: float, base: dict | None) -> dict:
            series = {"pre": [80.0, 81.0, 82.0], "post": [60.0 + shift, 61.0 + shift, 62.0 + shift],
                      "engaged": [True, True, False], "flicker_mid": [5.0 + shift],
                      "flicker_polar": [7.0], "sharp_mid": [600.0, 610.0, 620.0],
                      "dji_ssim_mid": [0.8, 0.81, 0.82], "dji_ssim_polar": [0.7, 0.7, 0.7],
                      "dji_psnr_mid": [23.0, 23.5, 24.0], "dji_psnr_polar": [22.0, 22.0, 22.0]}
            return {"series": series, "frames": 3, "half_flicker_ratio": 1.02,
                    "summary": {k: sm.summarise(v) for k, v in series.items() if k != "engaged"},
                    "paired": {} if base is None else {
                        key: sm.paired(base[key], series[key], low)
                        for _t, key, low, _u, _d in sm.MEASURES}}
        base = entry(0.0, None)
        return {"windows": {"w1": {
            "role": "a test window", "variants": {"ee1e170": base,
                                                  "new": entry(-2.0, base["series"])},
            "dji": {"score": 0.96, "flicker_ratio": 0.98}}}}

    def test_the_report(self):
        text = sm.report(self._results(), 3)
        self.assertIn("## w1: a test window", text)
        self.assertIn("| measure | `ee1e170` | `new` |", text)
        self.assertIn("| mismatch after the stack, 10-bit codes | 61.00 (p95 61.90) | "
                      "59.00 (p95 59.90) |", text)
        self.assertIn("| frames the flow engaged on | 67 % | 67 % |", text)
        self.assertIn("DJI's own **0.980**", text)
        self.assertIn("| mismatch after the stack (lower is better) | -2.00 ± 0.00, better on "
                      "100 % |", text)
        self.assertIn("SSIM against DJI, belt mid", text)
        self.assertIn("## `new` against `ee1e170`, every window", text)
        # (one flicker sample in this series: a difference, but no word for it)
        self.assertIn("| w1 | -2.00 better | -2.000 | +0.000 | +0.0 equal | +0.0000 equal |", text)

    def test_what_the_repair_adds_over_the_static_blend(self):
        res = self._results()
        w = res["windows"]["w1"]["variants"]
        w["seam_off"] = {"series": {"engaged": [False] * 3}, "frames": 3, "paired": {},
                         "half_flicker_ratio": 1.0,
                         "summary": {"flicker_mid": sm.summarise([4.0]),
                                     "flicker_polar": sm.summarise([6.5])}}
        text = sm.report(res, 3)
        self.assertIn("`ee1e170` +1.00 / +0.50, `new` -1.00 / +0.50.", text)

    def test_a_window_without_dji_has_no_dji_rows(self):
        res = self._results()
        w = res["windows"]["w1"]
        del w["dji"]
        for v in w["variants"].values():
            for k in [k for k in v["summary"] if k.startswith("dji_")]:
                v["summary"][k] = None
                v["paired"].pop(k, None)
        text = sm.report(res, 3)
        self.assertNotIn("against DJI", text)
        self.assertNotIn("DJI's own", text)

    def test_the_panel_is_three_columns_by_two_seams(self):
        import av
        crops = {v: {r: [np.full((sm.CELL_H, sm.CELL_W, 3), 60 + 60 * i, np.uint8)
                         for _ in range(4)] for r in sm.PANEL_REGIONS}
                 for i, v in enumerate(sm.PANEL)}
        with tempfile.TemporaryDirectory() as d:
            path = Path(d) / "panel.mp4"
            sm.write_panel(path, crops, Fraction(30000, 1001))
            with av.open(str(path)) as c:
                v = c.streams.video[0]
                frames = [f.to_ndarray(format="gray") for f in c.decode(v)]
        self.assertEqual(len(frames), 4)
        self.assertEqual(frames[0].shape, (sm.CELL_H * 2, sm.CELL_W * 3))
        # Each column is its own variant's picture: brighter left to right.
        means = [frames[0][100:500, c * sm.CELL_W + 100:(c + 1) * sm.CELL_W - 100].mean()
                 for c in range(3)]
        self.assertLess(means[0], means[1])
        self.assertLess(means[1], means[2])


if __name__ == "__main__":
    unittest.main()
