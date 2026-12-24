"""Packets from standalone encoder sessions keep the clip's frame rate in the MP4.

The multi-session NVENC path encodes on CodecContexts that aren't the output
stream's own, then muxes their packets into the stream. The MP4 muxer rewrites
the stream's time base when the header is written (1/30000 at 29.97 fps), so a
packet that doesn't state its own base had its frame numbers written as raw
ticks: 8K masters claimed 30000 fps and lasted a tenth of a second. This uses
libx264 in place of NVENC; the muxing is the same.
"""
import io
import unittest
from fractions import Fraction

import av
import numpy as np

from dji_osv_converter.video import mux_session_packet

FPS = Fraction(30000, 1001)
FRAMES = 60


def _encode_with_session(mux, session_tb_from_stream=False):
    buf = io.BytesIO()
    out = av.open(buf, "w", format="mp4")
    vs = out.add_stream("libx264", rate=FPS)
    vs.width, vs.height, vs.pix_fmt = 64, 32, "yuv420p"
    vs.time_base = Fraction(FPS.denominator, FPS.numerator)
    out.start_encoding()  # header written: the muxer picks its own time base now
    tb = Fraction(FPS.denominator, FPS.numerator)
    ctx = av.CodecContext.create("libx264", "w")
    ctx.width, ctx.height, ctx.pix_fmt = 64, 32, "yuv420p"
    # The old code gave each session the stream's time base, read after the
    # header was written: the muxer's 1/30000, not one tick per frame.
    ctx.time_base = vs.time_base if session_tb_from_stream else tb
    ctx.framerate = FPS
    ctx.options = {"bf": "0"}
    ctx.flags |= av.codec.context.Flags.global_header
    packets = []
    for i in range(FRAMES):
        fr = av.VideoFrame.from_ndarray(np.full((32, 64, 3), i % 255, np.uint8), format="rgb24").reformat(format="yuv420p")
        fr.pts = i
        packets += ctx.encode(fr)
    packets += ctx.encode(None)
    vs.codec_context.extradata = bytes(ctx.extradata or b"")
    for pkt in packets:
        mux(out, vs, pkt, tb)
    out.close()
    buf.seek(0)
    with av.open(buf) as inp:
        s = inp.streams.video[0]
        pts = [p.pts for p in inp.demux(s) if p.pts is not None]
        return s.time_base, sorted(pts)


def _old_mux(out, stream, pkt, time_base):
    pkt.stream = stream
    out.mux(pkt)


class SessionMuxTest(unittest.TestCase):
    def test_frames_step_one_frame_apart(self):
        tb, pts = _encode_with_session(mux_session_packet)
        steps = {b - a for a, b in zip(pts, pts[1:])}
        self.assertEqual(len(pts), FRAMES)
        self.assertEqual(steps, {round(Fraction(1) / FPS / tb)})
        self.assertAlmostEqual(float((pts[-1] - pts[0]) * tb), (FRAMES - 1) / float(FPS), places=3)

    def test_the_old_muxing_wrote_frame_numbers_as_ticks(self):
        tb, pts = _encode_with_session(_old_mux, session_tb_from_stream=True)
        if tb == Fraction(FPS.denominator, FPS.numerator):
            self.skipTest("this libav keeps the frame time base, so the old bug can't show")
        self.assertEqual({b - a for a, b in zip(pts, pts[1:])}, {1})


if __name__ == "__main__":
    unittest.main()
