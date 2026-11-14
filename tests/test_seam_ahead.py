"""The seam stack off the stitch thread (seam_threads) and compiled (seam_compile).

- ``seam_threads``: a frame's seam stack launched on a worker thread ahead of
  its stitch gives the same bits as the in-line stitch, in any interleaving;
  the workers are named ``osv-seam`` and are gone after ``seam_stop()``; a
  worker's error reaches the stitch thread.
- ``video._look_ahead`` keeps source order, submits each pair as it arrives,
  yields it ``n`` places later and drains the tail.
- ``seam_compile`` falls back to the eager functions, and says so, where the
  compiled ones are unavailable or fail.
- the estimator timed in parts (``stage=``) is the same computation.
"""

import os
import threading
import unittest

import numpy as np

try:
    import torch
except ImportError:                                   # pragma: no cover
    torch = None

from dji_osv_converter import profile as _profile
from dji_osv_converter import video
from dji_osv_converter.constants import SEAM_OVERLAP_RATIO
from dji_osv_converter.profile import NullProfile
from dji_osv_converter.stitch_gpu import GpuStitcher
from tests import _rig


def _seam_threads():
    return sorted(t.name for t in threading.enumerate() if t.name.startswith("osv-seam"))


def _world(**kw):
    kw.setdefault("compile", False)
    return GpuStitcher(_rig.maps(_rig.WORLD_W, _rig.WORLD_H, _rig.WORLD_FW),
                       band_px=SEAM_OVERLAP_RATIO * _rig.WORLD_W,
                       width=_rig.WORLD_W, height=_rig.WORLD_H, device="cpu",
                       fisheye_size=(_rig.WORLD_FW, _rig.WORLD_FW),
                       single_pass=True, seam_engine="gpu", **kw)


@unittest.skipIf(torch is None, "torch not installed")
class TestSeamThreads(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.frames = [_rig.world_pair(s) for s in (0.0, 6.0, 3.0, 9.0, 1.5)]
        ref = _world()
        cls.want = [ref.stitch_yuv(*f, np.eye(3), seam_flow="auto") for f in cls.frames]
        cls.stats = []
        for f in cls.frames:
            ref.stitch_yuv(*f, np.eye(3), seam_flow="auto")
            cls.stats.append(ref.seam_stats)

    def tearDown(self):
        self.assertEqual(_seam_threads(), [])

    def test_validates(self):
        with self.assertRaises(ValueError):
            _world(seam_threads=-1)

    def test_declines_when_there_is_nothing_to_run_ahead(self):
        f = self.frames[1]
        self.assertIsNone(_world().seam_submit(*f, "auto"))                 # no threads
        self.assertIsNone(_world(seam_threads=2).seam_submit(*f, False))    # seam off
        cpu = GpuStitcher(_rig.maps(), band_px=_rig.band_px(), width=_rig.W, height=_rig.H,
                          device="cpu", fisheye_size=(_rig.FW, _rig.FH), compile=False,
                          single_pass=True, seam_engine="cpu", seam_threads=2)
        self.assertIsNone(cpu.seam_submit(*_rig.fisheye_pair(seed=3), "auto"))
        self.assertEqual(_seam_threads(), [])

    def test_ahead_is_bit_identical_to_in_line(self):
        for n in (1, 3):
            g = _world(seam_threads=n)
            try:
                # every frame's stack is launched before the first is stitched
                handles = [g.seam_submit(*f, "auto") for f in self.frames]
                self.assertEqual(len(_seam_threads()), min(n, len(self.frames)))
                for k, h in enumerate(handles):
                    Y, UV = g.stitch_yuv(None, None, np.eye(3), seam_flow="auto",
                                         seam_ahead=h)
                    np.testing.assert_array_equal(Y, self.want[k][0], f"{n} threads, frame {k}")
                    np.testing.assert_array_equal(UV, self.want[k][1])
                    self.assertEqual(g.seam_stats, self.stats[k])
            finally:
                g.seam_stop()

    def test_in_line_frames_still_work_beside_ahead_ones(self):
        g = _world(seam_threads=2)
        try:
            h = g.seam_submit(*self.frames[1], "auto")
            Y, _ = g.stitch_yuv(*self.frames[3], np.eye(3), seam_flow="auto")
            np.testing.assert_array_equal(Y, self.want[3][0])
            Y, _ = g.stitch_yuv(None, None, np.eye(3), seam_flow="auto", seam_ahead=h)
            np.testing.assert_array_equal(Y, self.want[1][0])
        finally:
            g.seam_stop()

    def test_a_worker_error_reaches_the_stitch_thread(self):
        g = _world(seam_threads=1)
        try:
            g._sp_init()

            def boom(*a):
                raise RuntimeError("seam worker broke")

            g._seam_fns["dyn"] = boom
            h = g.seam_submit(*self.frames[1], "auto")
            with self.assertRaisesRegex(RuntimeError, "seam worker broke"):
                g.stitch_yuv(None, None, np.eye(3), seam_flow="auto", seam_ahead=h)
        finally:
            g.seam_stop()

    def test_stop_ends_the_threads_and_can_be_repeated(self):
        g = _world(seam_threads=2)
        for f in self.frames[:3]:
            g.seam_submit(*f, "auto")
        self.assertTrue(_seam_threads())
        g.seam_stop()
        self.assertEqual(_seam_threads(), [])
        g.seam_stop()
        # and the stitcher is usable again: a new pool on the next submit
        h = g.seam_submit(*self.frames[1], "auto")
        Y, _ = g.stitch_yuv(None, None, np.eye(3), seam_flow="auto", seam_ahead=h)
        np.testing.assert_array_equal(Y, self.want[1][0])
        g.seam_stop()


class TestLookAhead(unittest.TestCase):
    def _run(self, n, total, submit=None):
        log = []

        def default(f0, f1):
            log.append(("submit", f0))
            return ("h", f0)

        out = []
        for idx, f0, f1, h in video._look_ahead(
                iter((i, f"a{i}", f"b{i}") for i in range(total)),
                submit or default, n, NullProfile()):
            log.append(("stitch", idx))
            out.append((idx, f0, f1, h))
        return out, log

    def test_no_threads_passes_pairs_straight_through(self):
        out, log = self._run(0, 3)
        self.assertEqual(out, [(i, f"a{i}", f"b{i}", None) for i in range(3)])
        self.assertEqual(log, [("stitch", 0), ("stitch", 1), ("stitch", 2)])

    def test_each_pair_is_stitched_n_places_after_its_submit(self):
        out, log = self._run(2, 5)
        self.assertEqual(out, [(i, None, None, ("h", f"a{i}")) for i in range(5)])
        self.assertEqual(log, [
            ("submit", "a0"), ("submit", "a1"), ("submit", "a2"), ("stitch", 0),
            ("submit", "a3"), ("stitch", 1), ("submit", "a4"), ("stitch", 2),
            ("stitch", 3), ("stitch", 4)])

    def test_a_clip_shorter_than_the_look_ahead_drains(self):
        out, _ = self._run(3, 2)
        self.assertEqual([o[0] for o in out], [0, 1])

    def test_a_submit_that_declines_keeps_the_frames(self):
        out, _ = self._run(2, 3, submit=lambda f0, f1: None)
        self.assertEqual(out, [(i, f"a{i}", f"b{i}", None) for i in range(3)])


@unittest.skipIf(torch is None, "torch not installed")
class TestSeamCompile(unittest.TestCase):
    def setUp(self):
        self.pair = _rig.world_pair(6.0)

    def test_off_by_default(self):
        g = _world()
        g._sp_init()
        self.assertFalse(g.seam_compile)
        self.assertFalse(g.seam_compiled)
        self.assertIsNone(g.seam_compile_error)

    def test_without_torch_compile_it_runs_eager_and_says_so(self):
        want = _world().stitch_yuv(*self.pair, np.eye(3), seam_flow="auto")
        g = _world(seam_compile=True)                  # compile=False: no inductor
        with self.assertLogs("dji_osv_converter.stitch_gpu", "WARNING"):
            got = g.stitch_yuv(*self.pair, np.eye(3), seam_flow="auto")
        self.assertFalse(g.seam_compiled)
        self.assertIn("torch.compile is off", g.seam_compile_error)
        np.testing.assert_array_equal(got[0], want[0])

    def test_a_compiled_kernel_that_fails_falls_back_for_good(self):
        want = _world().stitch_yuv(*self.pair, np.eye(3), seam_flow="auto")
        g = _world()
        g._sp_init()
        calls = []

        def broken(*a):
            calls.append(1)
            raise RuntimeError("no compiler")

        g._seam_fns = {"est": broken, "dyn": broken}
        g.seam_compiled = True
        with self.assertLogs("dji_osv_converter.stitch_gpu", "WARNING"):
            got = g.stitch_yuv(*self.pair, np.eye(3), seam_flow="auto")
        np.testing.assert_array_equal(got[0], want[0])
        self.assertFalse(g.seam_compiled)
        self.assertIn("no compiler", g.seam_compile_error)
        g.stitch_yuv(*self.pair, np.eye(3), seam_flow="auto")
        self.assertEqual(len(calls), 1)                # not tried again

    @unittest.skipUnless(os.environ.get("OSV_TEST_COMPILE"),
                         "set OSV_TEST_COMPILE=1 (compiles two graphs: about a minute)")
    def test_compiled_matches_eager_to_rounding(self):
        want = _world().stitch_yuv(*self.pair, np.eye(3), seam_flow="auto")
        g = _world(seam_compile=True, compile=True)
        got = g.stitch_yuv(*self.pair, np.eye(3), seam_flow="auto")
        self.assertTrue(g.seam_compiled, g.seam_compile_error)
        d = np.abs(got[0].astype(np.int64) - want[0].astype(np.int64)) // 64
        self.assertLessEqual(int(d.max()), 2)
        self.assertLess(float((d > 0).mean()), 0.01)


@unittest.skipIf(torch is None, "torch not installed")
class TestEstimatorStages(unittest.TestCase):
    def test_timed_in_parts_is_the_same_computation(self):
        g = _world()
        g._sp_init()
        gen = torch.Generator().manual_seed(5)
        s = g._seam
        Ya = torch.rand((1, 1, s.bh, s.W), generator=gen) * 800 + 100
        Yb = (Ya.roll(3, -1) + torch.rand((1, 1, s.bh, s.W), generator=gen) * 20)
        plain = s.estimate(Ya, Yb, True)
        p = _profile.Profile(mode="events")
        staged = s.estimate(Ya, Yb, True, stage=p.stage)
        for k in plain:
            self.assertTrue(torch.equal(plain[k], staged[k]), k)
        self.assertEqual(sorted(k for k in p._acc if k.startswith("st.est_")),
                         ["st.est_gate", "st.est_lk", "st.est_photo", "st.est_up"])


if __name__ == "__main__":
    unittest.main()
