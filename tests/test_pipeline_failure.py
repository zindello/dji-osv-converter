"""A conversion that fails must stop its threads and let go of what it took.

The osv worker is one long-lived process converting file after file on a
shared card: a failed conversion that leaves decode or encode threads behind
keeps their sessions and their frames for the life of the process (V100
run 2: the profiler raised at frame 30 and the bench child was still alive
half an hour later).

These run the real stage threads on real libav encoders (small frames,
software codec), with the failure injected at each stage in turn.
"""

import gc
from fractions import Fraction
import tempfile
import threading
import time
import unittest
import weakref
from pathlib import Path
from unittest import mock

import av
import numpy as np

from dji_osv_converter import constants, decode, nvdec, video
from dji_osv_converter.profile import NullProfile

W, H, FPS, CHUNK = 64, 48, 30, 5
PROMPT_S = 5.0          # "promptly": a few polls, not the 30 s stop deadline


def _osv_threads():
    return sorted(t.name for t in threading.enumerate() if t.name.startswith("osv-"))


def _picture(i):
    return np.full((H * 3 // 2, W), (i * 7) % 255, np.uint8)


def _build(result):
    return av.VideoFrame.from_ndarray(result, format="yuv420p")


class Boom(RuntimeError):
    pass


class _Session:
    """A session context the tests can watch (libav's cannot be weak-referenced)
    and break: ``fail_at`` is the encode call that raises."""

    def __init__(self, fail_at=None):
        ctx = av.CodecContext.create("mpeg4", "w")
        ctx.width, ctx.height, ctx.pix_fmt = W, H, "yuv420p"
        ctx.time_base = Fraction(1, FPS)
        ctx.framerate = FPS
        ctx.flags |= av.codec.context.Flags.global_header
        self._ctx, self._fail_at, self.calls = ctx, fail_at, 0

    @property
    def extradata(self):
        return self._ctx.extradata

    def encode(self, fr):
        self.calls += 1
        if self._fail_at is not None and fr is not None and self.calls == self._fail_at:
            raise Boom("the session broke")
        return self._ctx.encode(fr)


class _Rig:
    """An output container and the stage threads of one layout."""

    def __init__(self, tmp, layout, build=_build, new_session=_Session, out=None):
        self.path = Path(tmp) / f"{layout}.mp4"
        self.out = av.open(str(self.path), "w", format="mp4")
        self.vs = self.out.add_stream("mpeg4", rate=FPS)
        self.vs.width, self.vs.height, self.vs.pix_fmt = W, H, "yuv420p"
        self.multi = layout == "sessions"
        self.stages = video._EncodeStages(
            layout, out=out(self.out) if out else self.out, vs=self.vs, prof=NullProfile(),
            build_frame=build, n_sess=2, chunk=CHUNK, new_session=new_session)
        self.stages.start()

    def run(self, n):
        for i in range(n):
            self.stages.feed(i, _picture(i))
        self.stages.finish()

    def close(self):
        if not self.multi:
            for pkt in self.vs.encode():
                self.out.mux(pkt)
        self.out.close()

    def frames(self):
        with av.open(str(self.path)) as c:
            return sum(1 for _ in c.demux(video=0) if _.size)


LAYOUTS = ("encode", "build", "sessions")


class TestEncodeStages(unittest.TestCase):
    def setUp(self):
        self.tmp = tempfile.TemporaryDirectory()
        self.addCleanup(self.tmp.cleanup)
        self.assertEqual(_osv_threads(), [])

    def test_every_layout_writes_every_frame_and_ends_its_threads(self):
        for layout in LAYOUTS:
            with self.subTest(layout=layout):
                rig = _Rig(self.tmp.name, layout)
                rig.run(23)                       # 4.6 chunks: a short last one
                rig.close()
                self.assertEqual(rig.frames(), 23)
                self.assertEqual(_osv_threads(), [])
                self.assertEqual(rig.stages.stop(), [])

    def _fails(self, rig, n=200):
        """Feed until the stages' error reaches the stitch thread."""
        t0 = time.monotonic()
        with self.assertRaises(Boom) as cm:
            rig.run(n)
        self.assertLess(time.monotonic() - t0, PROMPT_S)
        self.assertEqual(rig.stages.stop(), [])
        self.assertLess(time.monotonic() - t0, PROMPT_S)
        self.assertEqual(_osv_threads(), [])
        for q in rig.stages._queues:
            self.assertTrue(q.empty())
        rig.out.close()
        return cm.exception

    def test_a_failing_frame_build_reaches_the_stitch_thread(self):
        def build(result):
            if int(result[0, 0]) == (7 * 7) % 255:
                raise Boom("the builder broke")
            return _build(result)

        for layout in LAYOUTS:
            with self.subTest(layout=layout):
                e = self._fails(_Rig(self.tmp.name, layout, build=build))
                self.assertIn("the builder broke", str(e))

    def test_a_failing_session_stops_the_others(self):
        made = []

        def new_session():
            made.append(_Session(fail_at=3 if not made else None))
            return made[-1]

        e = self._fails(_Rig(self.tmp.name, "sessions", new_session=new_session))
        self.assertIn("the session broke", str(e))
        self.assertEqual(len(made), 2)

    def test_a_session_that_cannot_open_is_an_error_not_a_hang(self):
        def new_session():
            raise Boom("no encoder session to be had")

        # the builder keeps going until the session queues fill: without the
        # abort it would wait there forever
        e = self._fails(_Rig(self.tmp.name, "sessions", new_session=new_session))
        self.assertIn("no encoder session", str(e))

    def test_a_failing_muxer_stops_the_sessions(self):
        class BadOut:
            def __init__(self, out):
                self._out, self.n = out, 0

            def mux(self, pkt):
                self.n += 1
                if self.n == 4:
                    raise Boom("the disk is full")
                self._out.mux(pkt)

        for layout in LAYOUTS:
            with self.subTest(layout=layout):
                e = self._fails(_Rig(self.tmp.name, layout, out=BadOut))
                self.assertIn("the disk is full", str(e))

    def test_the_stitch_thread_failing_stops_every_stage(self):
        for layout in LAYOUTS:
            with self.subTest(layout=layout):
                rig = _Rig(self.tmp.name, layout)
                for i in range(12):
                    rig.stages.feed(i, _picture(i))
                t0 = time.monotonic()             # ... and the main loop raises here
                self.assertEqual(rig.stages.stop(), [])
                self.assertLess(time.monotonic() - t0, PROMPT_S)
                self.assertEqual(_osv_threads(), [])
                self.assertEqual(rig.stages.errors, [])
                rig.out.close()

    def test_a_failed_session_is_released_while_its_error_is_still_held(self):
        seen = []

        def new_session():
            s = _Session(fail_at=2)
            seen.append(weakref.ref(s))
            return s

        rig = _Rig(self.tmp.name, "sessions", new_session=new_session)
        try:
            rig.run(200)
            self.fail("no error")
        except Boom as e:
            held = e                               # as a caller logging it would
        rig.stages.stop()
        gc.collect()
        self.assertEqual([r() for r in seen], [None, None])
        self.assertIsNotNone(held.__traceback__)   # where it broke is still known
        rig.out.close()

    def test_a_stage_stuck_in_a_native_call_is_named(self):
        release = threading.Event()

        def build(result):
            release.wait(30)                       # an encoder call that will not return
            return _build(result)

        rig = _Rig(self.tmp.name, "build", build=build)
        rig.stages.feed(0, _picture(0))
        self.assertEqual(rig.stages.stop(timeout=0.5), ["osv-build"])
        release.set()
        self.assertEqual(rig.stages.stop(), [])
        rig.out.close()

    def test_feeding_after_a_stop_raises_instead_of_blocking(self):
        rig = _Rig(self.tmp.name, "encode")
        rig.stages.stop()
        with self.assertRaises(video._Aborted):
            for i in range(20):
                rig.stages.feed(i, _picture(i))
        rig.out.close()

    def test_the_d2h_slots_outnumber_what_a_dead_stage_can_hold(self):
        # stitch_yuv_async waits on a free pinned slot with no way to be
        # told that a stage died; feed() notices first only while a dead
        # builder (1 frame) plus a full stage queue plus the frame being
        # fed still leave a slot
        self.assertGreaterEqual(constants.ASYNC_D2H_SLOTS,
                                constants.PIPELINE_QUEUE_FRAMES + 2)


class TestConvertGivesBack(unittest.TestCase):
    """``_convert``: whatever ``_convert_run`` raises, its undo list runs."""

    def _run(self, body):
        with mock.patch.object(video, "_convert_run", body):
            return video._convert("in.osv", "out.mp4", NullProfile(), False)

    def test_undo_runs_newest_first_and_the_error_is_the_original(self):
        order = []

        def body(undo, *a, **kw):
            for name in ("source", "output", "encode threads", "decoder"):
                undo.append((name, lambda name=name: order.append(name)))
            raise Boom("at frame 30")

        with self.assertLogs("dji_osv_converter.video", "ERROR") as logs:
            with self.assertRaises(Boom) as cm:
                self._run(body)
        self.assertEqual(order, ["decoder", "encode threads", "output", "source"])
        self.assertIn("at frame 30", str(cm.exception))
        self.assertIn("at frame 30", logs.output[0])

    def test_one_undo_failing_does_not_skip_the_rest(self):
        order = []

        def bad():
            raise OSError("cannot close")

        def body(undo, *a, **kw):
            undo.append(("source", lambda: order.append("source")))
            undo.append(("output", bad))
            undo.append(("decoder", lambda: order.append("decoder")))
            raise Boom("first")

        with self.assertLogs("dji_osv_converter.video", "WARNING") as logs:
            with self.assertRaises(Boom):
                self._run(body)
        self.assertEqual(order, ["decoder", "source"])
        self.assertTrue(any("output" in line and "cannot close" in line
                            for line in logs.output))

    def test_nothing_is_undone_when_the_run_succeeds(self):
        order = []

        def body(undo, *a, **kw):
            undo.append(("source", lambda: order.append("source")))
            return "out.mp4"

        self.assertEqual(self._run(body), "out.mp4")
        self.assertEqual(order, [])

    def test_the_exception_does_not_keep_the_run_alive(self):
        class Encoder:                             # stands for vs, out, the frames
            pass

        seen = []

        def body(undo, *a, **kw):
            enc = Encoder()
            seen.append(weakref.ref(enc))
            undo.append(("output", lambda: enc))   # the undo list holds it too
            raise Boom("held by the caller")

        with self.assertLogs("dji_osv_converter.video", "ERROR"):
            try:
                self._run(body)
                self.fail("no error")
            except Boom as e:
                held = e                           # assertRaises would drop its traceback
        gc.collect()
        self.assertIsNone(seen[0]())
        self.assertIsNotNone(held.__traceback__)

    def test_a_keyboard_interrupt_is_cleaned_up_after_too(self):
        order = []

        def body(undo, *a, **kw):
            undo.append(("decoder", lambda: order.append("decoder")))
            raise KeyboardInterrupt()

        with self.assertLogs("dji_osv_converter.video", "ERROR"):
            with self.assertRaises(KeyboardInterrupt):
                self._run(body)
        self.assertEqual(order, ["decoder"])


class TestDecoderStops(unittest.TestCase):
    def setUp(self):
        self.assertEqual(_osv_threads(), [])

    def _endless(self, state):
        try:
            i = 0
            while True:
                yield i
                i += 1
        finally:
            state["closed_on"] = threading.current_thread().name

    def test_a_consumer_that_stops_early_stops_the_decode_thread(self):
        state = {}
        it = decode.prefetch(self._endless(state), size=2)
        self.assertEqual([next(it), next(it), next(it)], [0, 1, 2])
        time.sleep(0.1)                            # the worker is now blocked on a full queue
        t0 = time.monotonic()
        it.close()
        self.assertLess(time.monotonic() - t0, PROMPT_S)
        self.assertEqual(_osv_threads(), [])
        # closed on its own thread, not left to the garbage collector
        self.assertEqual(state["closed_on"], "osv-prefetch")

    def test_everything_is_yielded_and_the_thread_ends(self):
        self.assertEqual(list(decode.prefetch(iter(range(50)), size=2)), list(range(50)))
        self.assertEqual(_osv_threads(), [])

    def test_a_decode_error_reaches_the_consumer_and_the_thread_ends(self):
        def gen():
            yield 1
            raise Boom("moov atom not found")

        it = decode.prefetch(gen(), size=2)
        self.assertEqual(next(it), 1)
        with self.assertRaises(Boom):
            next(it)
        self.assertEqual(_osv_threads(), [])

    def test_the_two_stream_workers_are_stopped_and_waited_for(self):
        ended = []

        def worker(path, si, start, count, q, stop):
            i = 0
            while nvdec._queue_put(q, (i, f"frame{si}"), stop):
                i += 1
            ended.append(si)

        it = decode._iter_pairs_threaded("x.osv", 0, None, worker)
        self.assertEqual(next(it), (0, "frame0", "frame1"))
        self.assertEqual(next(it), (1, "frame0", "frame1"))
        t0 = time.monotonic()
        it.close()
        self.assertLess(time.monotonic() - t0, PROMPT_S)
        self.assertEqual(sorted(ended), [0, 1])
        self.assertEqual(_osv_threads(), [])

    def test_a_worker_error_reaches_the_consumer_and_both_workers_end(self):
        def worker(path, si, start, count, q, stop):
            nvdec._queue_put(q, (0, "frame"), stop)
            if si == 1:
                nvdec._queue_put(q, Boom("cuvid: decoder died"), stop)
            while nvdec._queue_put(q, (1, "frame"), stop):
                pass

        it = decode._iter_pairs_threaded("x.osv", 0, None, worker)
        self.assertEqual(next(it)[0], 0)
        with self.assertRaises(Boom):
            next(it)
        self.assertEqual(_osv_threads(), [])


class TestStitcherAfterAFailure(unittest.TestCase):
    def test_abandon_async_forgets_the_slot_pool(self):
        from dji_osv_converter import stitch_gpu
        if stitch_gpu.torch is None:
            self.skipTest("torch not installed")
        g = object.__new__(stitch_gpu.GpuStitcher)
        g.dev = stitch_gpu.torch.device("cpu")
        g._out_pool, g._down_stream = object(), object()   # a pool some slots never came back to
        g.abandon_async()
        self.assertIsNone(g._out_pool)
        self.assertIsNone(g._down_stream)

    def test_the_pool_is_forgotten_even_if_the_device_cannot_be_waited_for(self):
        from dji_osv_converter import stitch_gpu
        if stitch_gpu.torch is None:
            self.skipTest("torch not installed")
        g = object.__new__(stitch_gpu.GpuStitcher)
        g.dev = mock.Mock(type="cuda")
        g._out_pool, g._down_stream = object(), object()
        with mock.patch.object(stitch_gpu.torch.cuda, "synchronize",
                               side_effect=RuntimeError("CUDA error: unspecified launch failure")):
            with self.assertRaises(RuntimeError):
                g.abandon_async()
        self.assertIsNone(g._out_pool)


if __name__ == "__main__":
    unittest.main()
