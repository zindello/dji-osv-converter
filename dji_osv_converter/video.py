"""Convert a DJI Osmo 360 ``.OSV`` to an equirectangular 360 MP4.

Ties the pieces together: stream-decode both fisheyes (VideoToolbox when
available), stitch each frame with mount-corrected levelling, encode to HEVC
in-process (auto-selecting the best HEVC encoder present: VideoToolbox on
macOS, NVENC on CUDA boxes, ``libx265`` anywhere), copy the audio without
re-encoding, and tag the result as 360 (spherical metadata).

    from dji_osv_converter.video import convert
    convert("CAM_....OSV", "out.mp4", count=300)     # first 300 frames

Everything is derived from the OSV; the ffmpeg binary is never invoked.
"""

from __future__ import annotations

import collections
import logging
import os
import queue
import threading
import time
import traceback
from fractions import Fraction
from pathlib import Path

import av
import numpy as np

from .constants import (BITRATE_BPP, ENC_CHUNK_SECONDS, PIPELINE_QUEUE_FRAMES,
                        gpu_engines,
                        PIPELINE_POLL_S, PIPELINE_STOP_S)
from .pipeline import Stitcher360
from .decode import iter_pairs, prefetch, gpu_decode_fmt
from .spherical import inject_spherical
from . import profile as _profile
from . import stitch_gpu

logger = logging.getLogger(__name__)


def set_compile_cache_dir(path: str | Path | None) -> None:
    """Point torch.compile's on-disk caches at a persistent directory.

    The level-grid and pack kernels are torch.compile'd per process (~28 s
    on the V100, ~3 s on an M3). Inductor's FX-graph cache and Triton's
    kernel cache make a warm start a second or two - but they live under
    the temp dir by default, which a container loses on restart. Call this
    BEFORE the first compile (inductor pins the directory on first use);
    an existing TORCHINDUCTOR_CACHE_DIR / TRITON_CACHE_DIR in the
    environment is honoured and never overridden by a None here.
    """
    if path is None:
        return
    path = str(Path(path))
    os.environ["TORCHINDUCTOR_CACHE_DIR"] = os.path.join(path, "inductor")
    os.environ["TRITON_CACHE_DIR"] = os.path.join(path, "triton")
    for d in ("inductor", "triton"):
        os.makedirs(os.path.join(path, d), exist_ok=True)


# One GpuStitcher kept alive across convert() calls: its device tensors
# (grids, weights, compiled kernels) depend only on the rig geometry and the
# stitch options, so the next file from the same camera skips the whole GPU
# setup. Bounded to one entry (an 8K stitcher holds ~1-2 GB of statics).
_GPU_CACHE: dict = {}


def _gpu_stitcher(stitcher: "Stitcher360", maps, width, height, lsc, use_rs, gpu_fmt,
                  yuv_range, single_pass, lens_interp, reuse: bool,
                  seam_engine: str | None = None, seam_morph: str = "legacy",
                  seam_compile: bool = False, seam_threads: int = 0):
    alpha = 1.0 if lsc is True else (0.0 if not lsc else float(lsc))
    key = (stitcher.geometry_key(), width, height, alpha, bool(use_rs), gpu_fmt,
           yuv_range, bool(single_pass), lens_interp, seam_engine, seam_morph,
           bool(seam_compile), int(seam_threads), stitch_gpu.pick_device())
    if reuse and _GPU_CACHE.get("key") == key:
        return _GPU_CACHE["stitcher"]
    g = stitch_gpu.GpuStitcher(
        maps, band_px=stitcher.seam_overlap_ratio * width,
        width=width, height=height,
        lsc_gain=stitcher.lsc_gains(alpha) if alpha > 0 else None,
        rs_tables=stitcher.rs_tables() if use_rs else None,
        fisheye_size=(stitcher.calibs[0].width, stitcher.calibs[0].height),
        input_fmt=gpu_fmt, yuv_range=yuv_range,
        single_pass=single_pass, lens_interp=lens_interp,
        seam_engine=seam_engine, seam_morph=seam_morph,
        seam_compile=seam_compile, seam_threads=seam_threads)
    if reuse:
        _GPU_CACHE.clear()
        _GPU_CACHE.update(key=key, stitcher=g)
    return g


def clear_gpu_cache() -> None:
    """Drop the cached GpuStitcher (frees its device memory)."""
    _GPU_CACHE.clear()


def _default_codec(allow_software: bool = False) -> str:
    """First available hardware HEVC encoder on this machine.

    VideoToolbox (macOS) > NVENC (NVIDIA/CUDA boxes). ``libx265`` is chosen
    only with ``allow_software=True``: an 8K software encode runs at a few
    frames per MINUTE on the target hosts, so a silent fallback (the old
    behaviour) turns a lost NVENC into a days-long job nobody asked for.
    Pass ``codec="libx265"`` explicitly to use it deliberately.
    """
    for name in ("hevc_videotoolbox", "hevc_nvenc"):
        try:
            av.codec.Codec(name, "w")
            return name
        except Exception:
            continue
    if allow_software:
        return "libx265"
    raise RuntimeError("no hardware HEVC encoder (hevc_videotoolbox / hevc_nvenc) "
                       "is available; pass codec='libx265' or allow_software=True "
                       "to accept a software encode")


# Colour description fields carried from the source to the output; the OSV
# is tagged BT.709 limited range (prim/trc/matrix 1, range 1) and the output
# was previously untagged (players guessed BT.709 for UHD; Resolve/YouTube
# prefer explicit tags, DJI's own export carries them).
_COLOUR_FIELDS = ("color_range", "color_primaries", "color_trc", "colorspace")


def _source_colour(cc) -> dict:
    """The source codec context's colour description, zeros/unspecified dropped."""
    out = {}
    for f in _COLOUR_FIELDS:
        try:
            v = int(getattr(cc, f))
        except (TypeError, ValueError, AttributeError):
            continue
        # 0 = unspecified range; 2 = unspecified primaries/trc/matrix
        if (f == "color_range" and v != 0) or (f != "color_range" and v not in (0, 2)):
            out[f] = v
    return out


def _apply_colour(cc, tags: dict) -> None:
    for f, v in tags.items():
        try:
            setattr(cc, f, v)
        except (AttributeError, ValueError):
            pass


def _yuv_range(cc) -> str:
    """'limited' or 'full' from the source's declared range (0 = assume limited)."""
    try:
        return "full" if int(cc.color_range) == 2 else "limited"
    except (TypeError, ValueError, AttributeError):
        return "limited"


def encoder_options(codec: str, *, preset: str | None = None, tune: str | None = None,
                    aq: bool | None = None, lookahead: int | None = None,
                    multipass: str | None = None, rc: str | None = None,
                    extra: dict | None = None) -> dict:
    """libav private options for the video encoder. ``None`` = libav default.

    Everything here changes the encoder only, never the stitched frames.
    For NVENC: ``preset`` p1..p7 (p7 slowest/best), ``tune`` hq/ll/ull,
    ``aq`` enables spatial + temporal adaptive quantisation, ``lookahead``
    sets ``rc-lookahead`` frames, ``multipass`` disabled/qres/fullres,
    ``rc`` vbr/cbr/constqp. Which of these pay at 0.25 bpp on an 8K
    panorama can only be measured on the NVIDIA box (see IMPROVEMENTS.md
    for the exact test); the defaults are unchanged until then.
    For software/VideoToolbox encoders only ``extra`` applies.
    """
    opts: dict = {}
    if "nvenc" in codec:
        if preset:
            opts["preset"] = preset
        if tune:
            opts["tune"] = tune
        if aq is not None:
            opts["spatial-aq"] = "1" if aq else "0"
            opts["temporal-aq"] = "1" if aq else "0"
        if lookahead is not None:
            opts["rc-lookahead"] = str(int(lookahead))
        if multipass:
            opts["multipass"] = multipass
        if rc:
            opts["rc"] = rc
    if extra:
        opts.update({k: str(v) for k, v in extra.items()})
    return opts


def _open_output(path: str) -> "av.container.OutputContainer":
    """Open the output as an MP4 regardless of its extension.

    PyAV guesses the container from the extension; a temporary name such as
    ``out.mp4.partial`` (what a worker writes before publishing) would fail
    or mux something else. The converter always produces an MP4, so say so.
    """
    return av.open(path, "w", format="mp4")


def _p010_av_frame(width: int, height: int, planes) -> "av.VideoFrame":
    """A p010le ``av.VideoFrame`` filled from ``(Y, UV)`` uint16 planes.

    Y is (height, width) and UV (height // 2, width), numpy arrays or CPU
    torch tensors. PyAV cannot build this format from an array
    (``VideoFrame.from_ndarray`` rejects ``p010le``), so the frame is
    allocated and its planes filled. ``tools/v100_bench.py`` builds its
    encoder test frame with this same function.
    """
    Y, UV = planes
    fr = av.VideoFrame(width, height, "p010le")
    torch = stitch_gpu.torch
    for plane, data in zip(fr.planes, (Y, UV)):
        buf = np.frombuffer(plane, np.uint16).reshape(plane.height, plane.line_size // 2)
        if torch is not None:
            # torch's memcpy releases the GIL; numpy's does not, and an
            # 88 MB/frame GIL hold here stalls the stitch thread's kernel
            # launches (measured as the pipeline's limiter on the V100).
            src = data if isinstance(data, torch.Tensor) else torch.from_numpy(data)
            torch.from_numpy(buf)[:, :src.shape[1]].copy_(src)
        else:
            buf[:, :data.shape[1]] = data
    return fr


def _pick_pix_fmt(codec: str, bit10: bool) -> str:
    # Hardware encoders take the packed 10-bit layout (which is also exactly
    # what GpuStitcher emits); software encoders take planar.
    if "videotoolbox" in codec or "nvenc" in codec:
        return "p010le" if bit10 else "nv12"
    return "yuv420p10le" if bit10 else "yuv420p"


def convert(input_osv: str | Path, output_mp4: str | Path, *,
            width: int = 7680, height: int = 3840,
            start: int = 0, count: int | None = None,
            codec: str | None = None, bit10: bool = True,
            bitrate: int | None = None, bpp: float | None = None,
            hardware: bool = True, multiband: bool = False, exposure: bool = False,
            exposure_wb: bool = False, levelling: str = "plain", lsc: bool | float = False,
            seam_flow: bool | str = "auto",
            audio: bool = True, spherical: bool = True, gpu: bool = True,
            pipeline: bool | None = None, enc_sessions: int | None = None,
            allow_software: bool = False, enc_options: dict | None = None,
            colour_tags: bool = True, enc_inflight_frames: int | None = None,
            single_pass: bool = False, lens_interp: str = "bilinear",
            seam_engine: str | None = None, seam_morph: str = "legacy",
            seam_compile: bool = False, seam_threads: int = 0,
            reuse: bool = True, compile_cache_dir: str | Path | None = None,
            profile: bool | str = True, progress=None) -> str:
    """Stitch an OSV to an equirectangular 360 MP4 and return the output path.

    ``count`` limits the number of frames (None = whole clip); ``start`` skips
    to a frame. ``codec`` is any PyAV video encoder ("hevc_videotoolbox",
    "libx265", "hevc_nvenc", ...); None (default) auto-selects the best HEVC
    encoder present on this machine. ``progress(done, total)`` is called per
    frame if given.

    ``exposure`` (inter-lens exposure match) and ``lsc`` (factory devignette)
    both default OFF: the OSV fisheyes are already ISP-processed in-camera
    (devignetted AND exposure-matched), so applying our own corrections on top
    DOUBLE-corrects and paints a bright/dark arc across the overlap band -
    clearly visible against sky, absent from DJI's own export. Measured: the
    true delivered vignette is ~flat (0-8%) vs the factory curve's 24%, and the
    exposure match pushes the inter-lens sky step from +1.6 to +28 (10-bit).
    Leaving both off matches DJI and also drops ~60 ms/frame. Re-enable only for
    footage that is NOT already ISP-corrected (a different camera/source).

    ``multiband`` defaults off for video: the linear feathered blend is visually
    indistinguishable from multi-band on this (aligned, ISP-matched) footage and
    ~1s/frame cheaper. Turn it on for the last ounce of seam quality on stills.

    ``seam_flow`` fixes the seam where the two lenses genuinely disagree:
    an inter-lens photometric match (asymmetric lighting leaves a real
    mismatch, worst in dark content), an optical-flow morph (parallax on
    NEAR objects - the lenses sit a few cm apart; a bar ~1 m away steps
    visibly at the seam), and a narrow dynamic seam gated to real parallax.
    The default "auto" detects per frame what is needed and costs only the
    detector (~16 ms) on frames that need nothing; True forces the full
    stack every frame (~+100 ms); False disables (the static blend).

    ``enc_sessions`` (None = auto): number of parallel NVENC encoder sessions.
    A single HEVC session runs on ONE of the GPU's NVENC engines; multi-engine
    parts (e.g. V100: 3) leave the others idle while the session is the
    pipeline's limiter. >1 encodes GOP-aligned chunks round-robin on
    independent sessions and re-serializes the closed-GOP bitstreams at mux
    (B-frames forced off so dts stays monotonic across seams). Auto reads the
    card's engine count from ``constants.GPU_ENGINES`` (unknown cards: 1);
    any count still produces correct output (sessions timeslice the engine).

    ``allow_software``: with ``codec=None`` only hardware encoders are
    auto-selected; a box without one raises instead of silently encoding 8K
    on the CPU. ``enc_options`` are libav encoder options (see
    :func:`encoder_options`); ``bpp`` overrides ``constants.BITRATE_BPP`` for
    the rate-driven hardware encoders (``bitrate`` wins if both are given).
    ``colour_tags`` copies the source's colour range/primaries/transfer/matrix
    onto the output (default on; False restores the untagged output). The
    stitch clamps to the source's declared range (limited by default, full
    when the source says so). ``enc_inflight_frames`` caps the 8K frames held
    across the encoder-session queues (None = one chunk + 2 x the stage
    queue, ~6 GB at 8K p010 - the old bound was per session, i.e. 3x that).

    ``lsc`` may also be a float alpha in (0, 1]: a PARTIAL lens-shading
    correction, the factory curve raised to ``alpha`` (``True`` = 1.0, the
    full curve, which double-corrects ISP footage). The justified default is
    0 (off); see IMPROVEMENTS.md for the measured residual falloff.

    ``single_pass`` (GPU path): compose the levelling with the lens maps so
    every output pixel is interpolated once instead of twice (sharper, no
    pole singularity at the front/back centres, exact wrap column); the
    seam stack still runs, on band-only warps. ``lens_interp``: "bilinear"
    (default), "bicubic" (torch's a=-0.75 kernel: sharpening character) or
    "catmull" (Catmull-Rom, accurate, ~9x the warp cost) - see
    :class:`~dji_osv_converter.stitch_gpu.GpuStitcher`.

    ``seam_engine`` (single-pass GPU path): where the seam stack runs.
    "gpu" does all of it on the device and folds the result into the
    sampling maps, so the stitch thread never waits on the GPU and no
    OpenCV runs per frame; "cpu" is the earlier path (numpy + OpenCV on the
    stitch thread, two device syncs per frame). None (default) picks "gpu"
    on CUDA and MPS. The two differ only inside the seam band, and only by
    the optical flow (Lucas-Kanade on the device against OpenCV's DIS) -
    see PERFORMANCE.md. ``seam_morph``: "legacy" (default) is the band
    morph as shipped; "corrected" swaps the two flows so each lens is
    moved TOWARDS the other, which is what the morph was meant to do and
    measurably lowers the band mismatch - it changes the look of the seam
    on parallax frames, so it is opt-in (PERFORMANCE.md, "The morph
    direction").

    ``seam_threads`` (device seam engine, pipeline on): run each frame's
    seam stack on one of this many worker threads while the stitch thread
    samples and blends the frame that many places earlier. Same kernels on
    the same values: the output is bit-identical to ``seam_threads=0``
    (the default). ``seam_compile`` (device seam engine): run the seam
    estimator and the seam path as two ``torch.compile`` graphs (about 50
    kernel launches a frame where the eager stack needs about 550). The
    fused kernels round differently, so the band differs from the eager
    engine's at rounding level: opt-in, off by default, and it falls back
    to eager with a warning where it cannot compile (the profile's
    ``seam_compiled`` says which ran). PERFORMANCE.md, "Real time".

    ``reuse`` (default on) keeps the built rig geometry and the GpuStitcher
    alive across calls in this process, so converting many files from the
    same camera pays the setup once (:class:`Converter` wraps this);
    ``compile_cache_dir`` persists torch.compile's caches across processes
    (see :func:`set_compile_cache_dir`).

    ``profile`` (default on): per-stage timing, logged at the end of the
    conversion as one ``osv-profile: {json}`` line plus an ``osv-mem:
    {json}`` line with the peak resident and GPU memory (see
    :mod:`~dji_osv_converter.profile`; also returned by
    ``profile.last_profile()``). It costs a few microseconds per stage and
    adds no device sync. ``"print"`` also prints both lines to stdout;
    ``"sync"`` synchronises the device at every GPU stage boundary for
    exact attribution (a diagnostic: it serialises the pipeline); False
    turns it off. Only one conversion per process is profiled at a time.

    The output is always muxed as MP4 regardless of the path's extension
    (temporary names such as ``out.mp4.partial`` are fine).
    """
    kw = {k: v for k, v in locals().items()
          if k not in ("input_osv", "output_mp4", "profile")}
    prof = None
    if profile and not _profile.active().enabled:
        prof = _profile.Profile(mode="sync" if profile == "sync" else "events")
        prof.share("decode.nvdec", "decode.clone", "decode.wait",
                   "decode.stage_pinned", "enc.idle", "enc.encode")
        _profile.activate(prof)
    try:
        return _convert(str(input_osv), str(output_mp4),
                        prof if prof is not None else _profile.NullProfile(),
                        profile == "print", **kw)
    finally:
        if prof is not None:
            _profile.activate(None)


class _Aborted(Exception):
    """Raised inside a pipeline thread when the conversion is being abandoned."""


class _EncodeStages:
    """The threads downstream of the stitch: frame build, encode, mux.

    Three layouts, chosen by :func:`convert`:

    ``"encode"``    one thread builds the frame, encodes and muxes it (MPS and
                    the CPU stitch: the M3 numbers were recorded with it).
    ``"build"``     builder -> encoder. On CUDA the frame build (event wait +
                    pinned->AVFrame copy, ~18 ms) and the encode call (~35 ms
                    - libav nvenc re-uploads the frame internally) are each
                    big enough to deserve their own thread (measured 59 ->
                    ~40 ms/frame).
    ``"sessions"``  builder -> ``n_sess`` NVENC sessions -> muxer. One HEVC
                    session occupies ONE NVENC engine (the V100 has three; a
                    lone session pegs its engine at ~59 ms/frame on real
                    content while the others idle). Frames go to ``n_sess``
                    independent sessions in GOP-sized chunks; each chunk is a
                    closed GOP (leading forced IDR, B-frames off so dts stays
                    monotonic across seams) and the muxer re-serialises the
                    chunks in order. Sessions with identical settings emit
                    identical SPS/PPS, so one extradata serves the whole
                    track.

    **Failure.** No thread here blocks without looking up: every queue wait
    polls :attr:`abort` (``constants.PIPELINE_POLL_S``). A stage that raises
    records its error and sets ``abort``, so the others stop where they are
    instead of waiting for work that will never come, and :meth:`feed` /
    :meth:`finish` raise that error on the stitch thread. :meth:`stop`
    abandons the run from outside (the stitch thread failed). A stopped
    thread drops its encoder session and its frames with its stack: the
    frames of a failed thread are cleared too, so the exception that travels
    to the caller keeps none of them alive.
    """

    _END = object()

    def __init__(self, layout: str, *, out, vs, prof, build_frame, n_sess: int = 1,
                 chunk: int = 1, inflight_frames: int | None = None, new_session=None):
        if layout not in ("encode", "build", "sessions"):
            raise ValueError(f"unknown encode layout {layout!r}")
        self.layout = layout
        self.abort = threading.Event()
        self.errors: list[BaseException] = []
        self.threads: list[threading.Thread] = []
        self._out, self._vs, self._prof = out, vs, prof
        self._build_frame = build_frame
        self._n_sess, self._chunk, self._new_session = n_sess, chunk, new_session
        self.enc_q: "queue.Queue" = queue.Queue(maxsize=PIPELINE_QUEUE_FRAMES)
        self._queues = [self.enc_q]
        if layout == "build":
            self._frame_q: "queue.Queue" = queue.Queue(maxsize=PIPELINE_QUEUE_FRAMES)
            self._queues.append(self._frame_q)
        elif layout == "sessions":
            self._sess_qs = [queue.Queue(maxsize=chunk + 2 * PIPELINE_QUEUE_FRAMES)
                             for _ in range(n_sess)]
            self._mux_q: "queue.Queue" = queue.Queue()
            self._queues += [*self._sess_qs, self._mux_q]
            # Total 8K frames alive across ALL session queues. Steady state
            # is ~1 deep per session; this bounds the worst case (a stalled
            # encoder) to one chunk's worth instead of one per session
            # (3 x 68 x 88 MB = 18 GB before). Acquired by the builder,
            # released by the session that encoded the frame.
            self._inflight = threading.Semaphore(
                inflight_frames or (chunk + 2 * PIPELINE_QUEUE_FRAMES))

    # -- waits that give up when the run is abandoned ----------------------

    def _get(self, q):
        while True:
            if self.abort.is_set():
                raise _Aborted()
            try:
                return q.get(timeout=PIPELINE_POLL_S)
            except queue.Empty:
                continue

    def _put(self, q, item) -> None:
        while True:
            if self.abort.is_set():
                raise _Aborted()
            try:
                q.put(item, timeout=PIPELINE_POLL_S)
                return
            except queue.Full:
                continue

    def _acquire(self, sem) -> None:
        while not sem.acquire(timeout=PIPELINE_POLL_S):
            if self.abort.is_set():
                raise _Aborted()

    def _guard(self, fn, *args) -> None:
        try:
            fn(*args)
        except _Aborted:
            pass
        except BaseException as e:                 # noqa: BLE001 - reported on the stitch thread
            # the thread's stack would otherwise live on in the traceback,
            # with its encoder session and 8K frames
            traceback.clear_frames(e.__traceback__)
            self.errors.append(e)
            self.abort.set()

    # -- the stitch thread's side -----------------------------------------

    def start(self) -> None:
        if self.layout == "sessions":
            plan = [("osv-build", self._builder_sessions, ())]
            plan += [(f"osv-enc-{k}", self._session, (k,)) for k in range(self._n_sess)]
            plan += [("osv-mux", self._muxer, ())]
        elif self.layout == "build":
            plan = [("osv-build", self._builder, ()), ("osv-enc", self._encoder, ())]
        else:
            plan = [("osv-enc", self._build_encode, ())]
        self.threads = [threading.Thread(target=self._guard, args=(fn, *a), name=name,
                                         daemon=True) for name, fn, a in plan]
        for t in self.threads:
            t.start()

    def _to_stages(self, item) -> None:
        # Bounded put that keeps checking for a dead consumer: a stage
        # thread that died leaves its queue full forever, and a plain put()
        # would deadlock the producer instead of surfacing the error (seen
        # live when a builder exception killed the run).
        while True:
            if self.abort.is_set():
                raise self.errors[0] if self.errors else _Aborted()
            try:
                self.enc_q.put(item, timeout=PIPELINE_POLL_S)
                return
            except queue.Full:
                continue

    def feed(self, pts: int, result) -> None:
        """Hand one stitched frame over; raises the first error of a stage."""
        self._to_stages((pts, result))

    def finish(self) -> None:
        """End of input: let the stages drain and end; raise the first error."""
        self._to_stages(self._END)
        for t in self.threads:
            while t.is_alive():
                t.join(PIPELINE_POLL_S)
        if self.errors:
            raise self.errors[0]

    def stop(self, timeout: float = PIPELINE_STOP_S) -> list[str]:
        """Abandon the run: stop every stage and drop what was queued.

        Returns the names of the threads still running after ``timeout``
        seconds (stuck inside a native call); normally none.
        """
        self.abort.set()
        deadline = time.monotonic() + timeout
        for t in self.threads:
            if t.ident is not None:
                t.join(max(0.0, deadline - time.monotonic()))
        stuck = [t.name for t in self.threads if t.is_alive()]
        for q in self._queues:
            while True:
                try:
                    q.get_nowait()
                except queue.Empty:
                    break
        return stuck

    # -- the stages --------------------------------------------------------

    def _encode_mux(self, fr) -> None:
        with self._prof.stage("enc.encode"):
            pkts = list(self._vs.encode(fr))
        with self._prof.stage("mux.write"):
            for pkt in pkts:
                self._out.mux(pkt)

    def _build_encode(self) -> None:               # layout "encode"
        while True:
            with self._prof.stage("enc.idle"):
                item = self._get(self.enc_q)
            if item is self._END:
                return
            fr = self._build_frame(item[1])
            fr.pts = item[0]
            self._encode_mux(fr)

    def _builder(self) -> None:                    # layout "build"
        while True:
            with self._prof.stage("build.idle"):
                item = self._get(self.enc_q)
            if item is self._END:
                self._put(self._frame_q, self._END)
                return
            fr = self._build_frame(item[1])
            fr.pts = item[0]
            with self._prof.stage("build.wait"):
                self._put(self._frame_q, fr)

    def _encoder(self) -> None:                    # layout "build"
        while True:
            with self._prof.stage("enc.idle"):
                fr = self._get(self._frame_q)
            if fr is self._END:
                return
            self._encode_mux(fr)

    def _builder_sessions(self) -> None:
        while True:
            with self._prof.stage("build.idle"):
                item = self._get(self.enc_q)
            if item is self._END:
                for q in self._sess_qs:
                    self._put(q, self._END)
                return
            pts, result = item
            with self._prof.stage("build.wait"):
                self._acquire(self._inflight)
            fr = self._build_frame(result)
            fr.pts = pts
            with self._prof.stage("build.wait"):
                self._put(self._sess_qs[(pts // self._chunk) % self._n_sess], fr)

    def _session(self, k: int) -> None:
        # ONE persistent session per worker - NVENC session creation costs
        # enough that churning one per chunk measurably LOSES (~20 ms/frame
        # on the short benchmark). Chunk starts get a forced IDR instead,
        # which keeps every chunk closed; with bf=0 the packet stream is in
        # pts order, so a packet from a later chunk proves the earlier ones
        # are complete.
        chunk, mux_q, prof = self._chunk, self._mux_q, self._prof
        pending: dict[int, list] = {}

        def emit_before(cid):
            for c in sorted(c for c in pending if c < cid):
                mux_q.put((c, pending.pop(c)))

        ctx = self._new_session()
        while True:
            with prof.stage("enc.idle"):
                fr = self._get(self._sess_qs[k])
            if fr is self._END:
                for pkt in ctx.encode(None):
                    pending.setdefault(pkt.pts // chunk, []).append(pkt)
                emit_before(float("inf"))
                mux_q.put((self._END, bytes(ctx.extradata or b"")))
                return
            if fr.pts % chunk == 0:
                # chunk start -> forced IDR (closed chunk)
                fr.pict_type = av.video.frame.PictureType.I
            try:
                with prof.stage("enc.encode"):
                    pkts = list(ctx.encode(fr))
            finally:
                del fr
                self._inflight.release()
            for pkt in pkts:
                cid = pkt.pts // chunk
                pending.setdefault(cid, []).append(pkt)
                emit_before(cid)

    def _muxer(self) -> None:
        vs, out = self._vs, self._out
        expected, buf, ends, xset = 0, {}, 0, False

        def drain():
            nonlocal expected
            while expected in buf:
                for pkt in buf.pop(expected):
                    pkt.stream = vs
                    out.mux(pkt)
                expected += 1

        while ends < self._n_sess:
            with self._prof.stage("mux.idle"):
                cid, payload = self._get(self._mux_q)
            if cid is self._END:
                ends += 1
                if not xset and payload:
                    vs.codec_context.extradata = payload
                    xset = True
                continue
            buf[cid] = payload
            with self._prof.stage("mux.write"):
                drain()
        drain()


def _convert(input_osv, output_mp4, prof, prof_print, **kw) -> str:
    """Run :func:`_convert_run`; if it raises, give back what it had taken.

    A conversion that fails must leave nothing behind: the worker that calls
    this is one long-lived process doing file after file on a shared card.
    ``_convert_run`` lists how to undo each thing it acquires (decoder
    threads, encode threads, the output, the device's pinned slots, the
    source); on any exception those run newest first, each on its own so one
    failing does not skip the rest, and the exception is raised again. Its
    traceback keeps the file and line of every frame but not their locals
    (``traceback.clear_frames``): otherwise the exception itself would hold
    the encoder, the containers and the frames in flight for as long as the
    caller kept it.
    """
    undo: list = []
    try:
        return _convert_run(undo, input_osv, output_mp4, prof, prof_print, **kw)
    except BaseException as e:
        logger.error("conversion of %s failed (%s: %s): stopping its threads and "
                     "releasing the encoder", input_osv, type(e).__name__, e)
        _give_back(undo)
        traceback.clear_frames(e.__traceback__)
        raise
    finally:
        undo.clear()


def _give_back(undo: list) -> None:
    # its own function: this frame, unlike _convert's, is not part of the
    # traceback, so the last callback it ran is not kept either
    for what, fn in reversed(undo):
        try:
            fn()
        except BaseException as e:                 # noqa: BLE001 - the first error is the one raised
            logger.warning("while releasing %s after the failure: %s: %s",
                           what, type(e).__name__, e)
    undo.clear()


def _look_ahead(pairs, submit, n: int, prof):
    """Yield ``(idx, f0, f1, handle)`` in source order, for the stitch thread.

    With ``n`` seam worker threads, each pair is handed to ``submit`` (the
    stitcher's ``seam_submit``) as it arrives and yielded ``n`` places
    later, so its seam stack has that long to be launched; the tail drains
    at end of stream. A submitted pair lives on in its handle's planes, so
    its decoded frames (and their pinned slots) are let go at once and the
    yield carries None for them. ``n`` = 0, or a ``submit`` that declines
    (returns None), yields each pair as it arrives with no handle.
    """
    ahead: collections.deque = collections.deque()
    while True:
        with prof.stage("main.idle"):            # waiting for the decoder
            item = next(pairs, None)
        if item is None:
            break
        idx, f0, f1 = item
        h = None
        if n:
            with prof.stage("main.seam_submit"):
                h = submit(f0, f1)
        ahead.append((idx, f0, f1, None) if h is None else (idx, None, None, h))
        del item, f0, f1
        if h is not None and len(ahead) <= n:
            continue
        yield ahead.popleft()
    while ahead:
        yield ahead.popleft()


def _convert_run(undo, input_osv, output_mp4, prof, prof_print, *, width, height, start, count,
             codec, bit10, bitrate, bpp, hardware, multiband, exposure, exposure_wb,
             levelling, lsc, seam_flow, audio, spherical, gpu, pipeline, enc_sessions,
             allow_software, enc_options, colour_tags, enc_inflight_frames,
             single_pass, lens_interp, seam_engine, seam_morph, seam_compile,
             seam_threads, reuse, compile_cache_dir, progress) -> str:
    set_compile_cache_dir(compile_cache_dir)
    if codec is None:
        codec = _default_codec(allow_software)
    stitcher = Stitcher360.from_file(input_osv, width=width, height=height,
                                     levelling=levelling)

    # The GPU (CUDA or Apple MPS) runs the whole stitch on-device - several x
    # the CPU linear path. It uses linear blending (multiband forces the CPU
    # path). Falls back to CPU if torch/GPU is unavailable.
    use_gpu = gpu and not multiband and stitch_gpu.available()
    # Rolling-shutter correction is OFF: what looked like readout jello was the
    # old rocksteady composition applying its correction about a tumbling axis.
    # With the fixed bridge-conjugated rocksteady formula the rendered jitter is 0.027
    # deg/frame calm / 0.071 moving (DJI: 0.046 / 0.118) and every RS
    # configuration measurably WORSENS it (0.06-0.15). The full RS pipeline
    # (tau/Jacobian tables, high-rate track, per-pixel grid shift) remains in
    # place behind this flag for future non-DJI sources.
    use_rs = False
    if use_gpu:
        # 10-bit YUV in the decoder's cheapest layout: device-resident NVDEC
        # frames ("cuda", zero decode PCIe traffic), NVDEC-native p010, or
        # planar. Probed BEFORE the GpuStitcher touches torch/CUDA - the
        # shared-primary-context hwdevice can't be created afterwards.
        gpu_fmt = gpu_decode_fmt(hardware, input_osv)

    src = av.open(input_osv)
    undo.append(("the source", src.close))
    vid = next(s for s in src.streams.video if s.codec_context.name != "mjpeg")
    src_colour = _source_colour(vid.codec_context)
    yuv_range = _yuv_range(vid.codec_context)

    if use_gpu:
        maps, _ = stitcher.maps_for()
        gpu_stitch = _gpu_stitcher(stitcher, maps, width, height, lsc, use_rs, gpu_fmt,
                                   yuv_range, single_pass, lens_interp, reuse,
                                   seam_engine=seam_engine, seam_morph=seam_morph,
                                   seam_compile=seam_compile,
                                   seam_threads=seam_threads)
        # after the threads have stopped: wait for the device, then forget
        # the pinned output slots the failed run still held
        undo.append(("the device", gpu_stitch.abandon_async))
        # (undone first, being appended last: the seam workers stop before
        # the device is waited for)
        undo.append(("the seam threads", gpu_stitch.seam_stop))
        if prof.enabled:
            try:
                prof.set_device(gpu_stitch.dev)
                _profile.reset_gpu_peaks(gpu_stitch.dev)
            except Exception as e:                 # noqa: BLE001 - never fatal
                logger.warning("profile: no device figures (%s: %s)", type(e).__name__, e)
    fps = Fraction(vid.average_rate).limit_denominator(90000)
    total = vid.frames or 0
    n_frames = count if count is not None else (total - start if total else None)
    a_src = src.streams.audio[0] if (audio and src.streams.audio) else None

    out = _open_output(output_mp4)
    stuck: list[str] = []                # encode threads that would not stop

    def _close_output():
        if stuck:
            # a thread may be inside out.mux() or the encoder: closing under
            # it would trade a leak for a crash
            raise RuntimeError("left open: " + ", ".join(stuck) + " still running")
        out.close()

    undo.append(("the output", _close_output))
    vs = out.add_stream(codec, rate=fps)
    vs.width, vs.height = width, height
    vs.pix_fmt = _pick_pix_fmt(codec, bit10)
    # One tick per frame at the TRUE rate: 29.97 must not collapse to 1/30 or
    # the video plays 1.001x fast and drifts against its audio.
    vs.time_base = Fraction(fps.denominator, fps.numerator)
    # Tag HEVC as hvc1 (parameter sets in the sample description) rather than the
    # libav default hev1 (in-band): macOS QuickLook/Finder/QuickTime only decode
    # hvc1, so hev1 gives no thumbnail and won't play there. DJI uses hvc1.
    if "hevc" in codec or "h265" in codec:
        try:
            vs.codec_tag = "hvc1"
        except (AttributeError, ValueError):
            vs.codec_context.codec_tag = int.from_bytes(b"hvc1", "little")
    if bitrate:
        vs.bit_rate = bitrate
    elif "videotoolbox" in codec or "nvenc" in codec:
        # Hardware encoders are rate-driven, not quality-driven.
        vs.bit_rate = int(width * height * float(fps) * (bpp or BITRATE_BPP))
    else:
        vs.options = {"crf": "18"}
    enc_opts = dict(enc_options or {})
    if enc_opts:
        vs.options = {**(vs.options or {}), **enc_opts}
    if colour_tags:
        _apply_colour(vs.codec_context, src_colour)

    a_out = out.add_stream_from_template(a_src) if a_src is not None else None

    # Audio first (small); libav interleaves it with the video that follows.
    if a_out is not None:
        t0, t1 = start / float(fps), (start + (n_frames or 0)) / float(fps)
        for pkt in src.demux(a_src):
            if pkt.dts is None:
                continue
            t = float(pkt.pts * a_src.time_base) if pkt.pts is not None else 0.0
            if t < t0:
                continue
            if n_frames is not None and t >= t1:
                break
            pkt.pts = int(round((t - t0) / a_src.time_base))
            pkt.dts = pkt.pts
            pkt.stream = a_out
            out.mux(pkt)

    # The GPU path stays 10-bit YUV end to end: decode in the platform's
    # cheapest 10-bit layout (planar, or NVDEC-native p010), stitch on-device,
    # emit p010le planes straight to the encoder - no CPU colour conversion,
    # no 8-bit truncation. The CPU path stays 8-bit BGR.
    dec_fmt = gpu_fmt if use_gpu else "bgr24"

    def _stitch(idx, f0, f1, gpu_async=False, seam_ahead=None):
        prof.frame_begin()
        with prof.stage("main.levelling"):
            R = stitcher.levelling_for(idx)
        with prof.stage("main.stitch"):
            if use_gpu:
                rs = stitcher.rs_args_for(idx) if use_rs else None
                fn = gpu_stitch.stitch_yuv_async if gpu_async else gpu_stitch.stitch_yuv
                return fn(f0, f1, R, exposure=exposure, wb=exposure_wb, rs=rs,
                          seam_flow=seam_flow,        # (Y, UV) p010, or a handle
                          seam_ahead=seam_ahead)
            return stitcher.stitch(f0, f1, frame=idx, exposure=exposure,
                                   multiband=multiband, flow=bool(seam_flow))

    def _p010_frame(planes) -> "av.VideoFrame":
        return _p010_av_frame(width, height, planes)

    def _build_frame(result) -> "av.VideoFrame":
        if use_gpu:
            if isinstance(result, stitch_gpu._AsyncPlanes):
                # blocks until the side-stream D2H lands, then copies out of
                # the pinned slot (the copy into the AVFrame happens anyway)
                with prof.stage("build.wait_d2h"):
                    planes = result.planes()
                with prof.stage("build.copy"):
                    fr = _p010_frame(planes)
                result.release()
            else:
                with prof.stage("build.copy"):
                    fr = _p010_frame(result)
            if vs.pix_fmt != "p010le":
                # Software encoders (libx265) take planar yuv420p10le; the
                # p010le->planar repack is lossless (same 10-bit samples).
                fr = fr.reformat(format=vs.pix_fmt)
            return fr
        return av.VideoFrame.from_ndarray(np.ascontiguousarray(result),
                                          format="bgr24").reformat(format=vs.pix_fmt)

    def _encode(pts, result):
        fr = _build_frame(result)
        fr.pts = pts
        with prof.stage("enc.encode"):
            pkts = list(vs.encode(fr))
        with prof.stage("mux.write"):
            for pkt in pkts:
                out.mux(pkt)

    # Overlap decode / stitch / encode on separate threads. Pays whenever the
    # stitch runs on a GPU: decode (~53 ms, VideoToolbox/libav) then hides
    # under the stitch. Measured on M3/MPS: 104 -> 73 ms/frame (this flipped
    # from a loss to a win once the stitch dropped under decode+encode).
    # On the CPU path every concurrency variant measured is a REGRESSION -
    # stage overlap 912 -> 1078 ms, frame-parallel stitch threads 0.79x at 2 -
    # because numpy/OpenCV already saturate the cores; CPU stays serial.
    # (Also measured: moving the D2H fetch to the encoder thread on MPS is a
    # loss, 63 -> 74 ms - cross-thread .cpu() serializes on the kernel queue.)
    if pipeline is None:
        pipeline = use_gpu

    done = 0
    multi_enc = False
    n_sess = 1
    if pipeline:
        gpu_async = use_gpu and gpu_stitch.async_d2h
        n_sess = enc_sessions
        if n_sess is None:
            if gpu_async and "nvenc" in codec:
                # Per-card engine count (constants.GPU_ENGINES) - one HEVC
                # session saturates one NVENC engine.
                name = stitch_gpu.torch.cuda.get_device_name(gpu_stitch.dev)
                n_sess = max(1, gpu_engines(name)["nvenc"])
            else:
                n_sess = 1
        multi_enc = gpu_async and n_sess > 1 and "nvenc" in codec
        if multi_enc:
            def _new_session():
                ctx = av.CodecContext.create(codec, "w")
                ctx.width, ctx.height = width, height
                ctx.pix_fmt = vs.pix_fmt
                ctx.time_base = vs.time_base
                ctx.framerate = fps
                ctx.bit_rate = vs.bit_rate
                ctx.options = {"bf": "0", "forced-idr": "1", **enc_opts}
                if colour_tags:
                    _apply_colour(ctx, src_colour)
                ctx.flags |= av.codec.context.Flags.global_header
                return ctx

            stages = _EncodeStages(
                "sessions", out=out, vs=vs, prof=prof, build_frame=_build_frame,
                n_sess=n_sess, chunk=max(1, int(round(ENC_CHUNK_SECONDS * float(fps)))),
                inflight_frames=enc_inflight_frames, new_session=_new_session)
        else:
            stages = _EncodeStages("build" if gpu_async else "encode", out=out, vs=vs,
                                   prof=prof, build_frame=_build_frame)

        def _stop_stages():
            stuck[:] = stages.stop()
            if stuck:
                raise RuntimeError(f"{', '.join(stuck)} still running after "
                                   f"{PIPELINE_STOP_S:g} s")

        undo.append(("the encode threads", _stop_stages))
        stages.start()
        # On CUDA the downstream threads receive async handles: the packed
        # planes travel device->pinned-host on a side stream while the
        # default stream is already stitching the next frame (MPS cannot -
        # one kernel queue - so it keeps the synchronous fetch).
        pool = gpu_stitch.input_pool() if use_gpu else None
        pairs = prefetch(iter_pairs(input_osv, start=start, count=count,
                                    fmt=dec_fmt, hardware=hardware,
                                    alloc=pool.alloc if pool else None),
                         size=PIPELINE_QUEUE_FRAMES)
        undo.append(("the decoder", pairs.close))
        ahead_n = (gpu_stitch.seam_threads
                   if use_gpu and not exposure and not use_rs else 0)
        for idx, f0, f1, h in _look_ahead(
                pairs, lambda a, b: gpu_stitch.seam_submit(a, b, seam_flow),
                ahead_n, prof):
            result = _stitch(idx, f0, f1, gpu_async=gpu_async, seam_ahead=h)
            f0 = f1 = h = None
            with prof.stage("main.wait"):            # encoder side is behind
                stages.feed(done, result)
            prof.frame_end()
            done += 1
            if progress:
                progress(done, n_frames)
        stages.finish()
        if use_gpu:
            gpu_stitch.seam_stop()
    else:
        pairs = iter_pairs(input_osv, start=start, count=count,
                           fmt=dec_fmt, hardware=hardware)
        undo.append(("the decoder", pairs.close))
        for idx, f0, f1 in pairs:
            _encode(done, _stitch(idx, f0, f1))
            prof.frame_end()
            done += 1
            if progress:
                progress(done, n_frames)

    if not multi_enc:
        for pkt in vs.encode():   # flush encoder (unused in multi-session)
            out.mux(pkt)
    out.close()
    src.close()

    if spherical:
        inject_spherical(output_mp4)
    logger.info("wrote %s: %d frames %dx%d %s %s%s", output_mp4, done, width, height,
                codec, str(gpu_stitch.dev) if use_gpu else "CPU",
                " +audio" if a_out is not None else "")
    if prof.enabled:
        # the file is written: a profile that cannot be reported is a
        # warning, never a failed conversion
        try:
            dev = gpu_stitch.dev if use_gpu else None
            prof.note(width=width, height=height, bit10=bool(bit10), codec=codec,
                      device=str(dev) if dev is not None else "cpu",
                      decode=dec_fmt, enc_sessions=n_sess if multi_enc else 1,
                      levelling=levelling, single_pass=bool(single_pass),
                      lens_interp=lens_interp, seam_flow=seam_flow,
                      seam_engine=getattr(gpu_stitch, "seam_engine", None) if use_gpu else "cpu",
                      seam_morph=seam_morph,
                      seam_threads=(getattr(gpu_stitch, "seam_threads", 0)
                                    if use_gpu and pipeline else 0),
                      seam_compile=bool(use_gpu and getattr(gpu_stitch, "seam_compiled", False)),
                      pipeline=bool(pipeline))
            err = getattr(gpu_stitch, "seam_compile_error", None) if use_gpu else None
            if err:
                prof.note(seam_compile_error=err)
            _profile.publish(prof.finish(), _profile.memory_report(dev), emit=prof_print)
        except Exception as e:                     # noqa: BLE001
            logger.warning("profile: no report (%s: %s)", type(e).__name__, e)
    return output_mp4


class Converter:
    """Convert many files in one long-lived process with the setup paid once.

        conv = Converter(levelling="rocksteady_horizon", compile_cache_dir="/offcuts/cache")
        for src, dst in jobs:
            conv.convert(src, dst)

    Any :func:`convert` keyword can be given here as a default and
    overridden per call. The rig geometry and the GPU stitcher are reused
    while the camera calibration and stitch options stay the same (a change
    rebuilds them transparently). ``close()`` drops the caches.
    """

    def __init__(self, **defaults):
        self.defaults = dict(defaults)
        self.defaults.setdefault("reuse", True)
        set_compile_cache_dir(self.defaults.get("compile_cache_dir"))

    def convert(self, input_osv, output_mp4, **overrides) -> str:
        kw = {**self.defaults, **overrides}
        return convert(input_osv, output_mp4, **kw)

    def close(self) -> None:
        from .pipeline import clear_geometry_cache
        clear_geometry_cache()
        clear_gpu_cache()

    def __enter__(self):
        return self

    def __exit__(self, *a):
        self.close()


__all__ = ["convert", "Converter", "encoder_options", "set_compile_cache_dir",
           "clear_gpu_cache"]
