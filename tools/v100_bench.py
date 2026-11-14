#!/usr/bin/env python3
"""Benchmark the conversion on the real NVIDIA card and write a Markdown report.

Written for the production box (Tesla V100, CUDA 12.x userspace, PyAV with
``hevc_cuvid``/``hevc_nvenc``), where nothing in PERFORMANCE.md could be
measured. One clip, a few hundred frames, several variants; each variant
runs in its own process (fresh peak-memory counters, and the device decode
has to be probed before torch starts CUDA) while this process samples NVML
every 0.5 s.

    python tools/v100_bench.py /path/to/CLIP.OSV --report /path/to/report.md
    python tools/v100_bench.py CLIP.OSV --report report.md --frames 450 --all
    python tools/v100_bench.py CLIP.OSV --report report.md --variants baseline new
    python tools/v100_bench.py --code-id      # which source this copy is

Variants (the first three are the comparison PERFORMANCE.md asks for):

  baseline       production as it ran at ee1e170: the seam stack on the CPU
  new            the new default (the seam stack on the card)
  new_seam_off   the new default with seam_flow off: the stitch without seam work
  new_sync       ``new`` with the profile in sync mode: true GPU ms per stage
                 (the card is synchronised around every stage, so its fps is
                 not the pipeline's)
  baseline_sync  the same for the baseline
  ref_static     plain levelling, two-pass, seam off: the layout that measured
                 28 fps on this card in August; shows whether the box still does

and with ``--all`` (or named in ``--variants``):

  new_fault      the new default with an exception raised inside the conversion
                 (in its progress callback, past the profile's warm-up):
                 ``convert()`` must raise it within seconds and leave no
                 thread behind, and the same conversion must then run in the
                 same process, as the next file would in the osv worker. The
                 figures reported are that second conversion's.
  new_dp16       dynamic-seam block of 16 columns instead of 64 on CUDA
  new_corrected  seam_morph="corrected" (opt-in look change)
  new_p010       decode through hevc_cuvid to system memory instead of to the device
  new_enc1       one NVENC session instead of three
  new_enc2, new_seam_off_enc2
                 two NVENC sessions (one is a 27 fps cap; three take 2.5 GB
                 more of the card than one)
  new_t1, new_t2, new_t3
                 seam_threads: each frame's seam stack launched on a worker
                 thread ahead of its stitch (bit-identical output)
  new_compile, new_compile_sync
                 seam_compile: the seam estimator and path as two compiled
                 graphs (rounding-level differences in the band)
  new_compile_t2, new_t2_enc2, new_compile_t2_enc2
                 the combinations
  new_blur_matrix
                 every seam blur as a matrix product (none through cuDNN)
  probe_decode   no conversion: the clip's two streams decoded as convert()
                 decodes them and dropped. The decoder's own ceiling.
  check_threads, check_compile, check_blur
                 no conversion: frames spread over the clip stitched by the
                 default engine and by the variant's, and the two outputs
                 compared code for code. ``check_threads`` must find no
                 difference; the other two report what they find.

The report's "Steady state" table gives each variant's speed against the
clip's own frame rate and NVML's utilisation over the measured frames only.
``--keep-only NAME ...`` keeps just those variants' converted files (for a
look at the output, e.g. ``new`` beside ``new_corrected``).

Nothing falls back quietly. Before any variant runs, a preflight makes every
check it can and the run stops with a non-zero exit that names **each** check
that failed, not just the first: the clip, NVML, the report and output
folders, the variants' arguments against ``convert()``, NVDEC on this clip,
CUDA and a kernel on the card, the ``hevc_nvenc`` encoder, and 8K 10-bit
frames through it. A variant then fails if its profile shows a decode path
other than NVDEC, an encoder other than ``hevc_nvenc`` or a device other
than CUDA, if a harness switch it asked for was never reached, if NVML gave
no sample or saw no decode or encode activity, if the conversion left a
thread of its own running, or if it runs past ``--timeout``, produces no
first frame in five minutes or makes no progress for ``--stall`` seconds
after it. Every output file is written under ``--out-dir`` and removed again
(that one file, by its path) unless ``--keep`` is given.

A run keeps its evidence:

- Every child's whole log is written, as the child runs, to a folder beside
  the report (``<report name>_logs/<variant>.log``).
- A variant that is stuck gets its threads' stacks written into that log
  before it is killed: the kernel's view of each native thread where
  ``/proc`` gives it, then every Python thread's stack (``faulthandler``, on
  a signal from this process). What it had already reported is kept: a
  child that wrote an error and then would not exit is reported with that
  error.
- The end of the log of every failed variant is printed and goes into the
  report, and each variant's figures are printed as one
  ``v100_bench-result: {json}`` line, so the job's own log carries them.
- The report is written before the first variant and again after each one
  (whole each time, never half-written), and says how far the run got. A
  benchmark that is asked to stop (SIGTERM) first gets the running child's
  stacks, as above, and marks the report; one that is killed outright still
  leaves the report and the logs as they stood.
- A child leaves with ``os._exit`` once its result is on disk: the
  measurement is over, and an interpreter shutting down with CUDA, NVDEC and
  NVENC open is not something to wait on.

With the default limits a variant that hangs costs about two minutes past
its last frame (five if it never produced one; fifteen for a variant that
compiles the seam kernels first). ``--all`` is every variant, 26 of them:
about three quarters of an hour of card time when nothing fails (run 4 took
90 s a variant), an hour and twenty minutes if every variant hangs a second
into its frames, as five did on the V100, and longer than that only if
variants never produce a frame at all. A run that wants an answer sooner
names its variants.
"""

from __future__ import annotations

import argparse
import hashlib
import inspect
import json
import os
import platform
import shutil
import signal
import subprocess
import sys
import tempfile
import threading
import time
from fractions import Fraction
from pathlib import Path

ROOT = Path(__file__).resolve().parent.parent
sys.path.insert(0, str(ROOT))

SAMPLE_S = 0.5
PREFLIGHT_TIMEOUT_S = 300.0       # the probes take seconds; this only bounds a hang
# One variant's limit. On the V100, 450 frames took 84 s (13.6 fps, sync
# mode) and 155 s (4.3 fps) in all; a longer run gets a second a frame.
VARIANT_TIMEOUT_S = 600.0
VARIANT_S_PER_FRAME = 1.0
VARIANT_SETUP_S = 150.0
STALL_S = 120.0                   # once frames are coming: none for this long is a hang
FIRST_FRAME_S = 300.0             # and no first frame after this long is one too
COMPILE_EXTRA_S = 600.0           # more of both limits for a variant that compiles the seam
PROGRESS_EVERY_S = 0.25           # how fresh the frame count the parent reads is
CHECK_FRAMES = 12                 # frames a check_* variant compares, spread over the run
DUMP_WAIT_S = 3.0                 # for a stuck child to write its stacks before the kill
TAIL_LINES = 25
TAIL_LINES_FAILED = 400           # a failure's log: the traceback and every thread's stack
RESULT_PREFIX = "v100_bench-result: "
STUCK_SIGNAL = getattr(signal, "SIGUSR1", None)
FAULT_FRAME = 45                  # past the profile's warm-up (30), where run 2 died
FAULT_RETURN_S = 10.0             # convert() must raise the injected error within this
FAULT_PAUSE_S = 2.0               # NVML is watched for this long after the failure, twice
OWN_THREADS = "osv-"              # every thread the converter starts is named so

# Josh's production settings (offcuts' 360 converter); every variant starts here.
PRODUCTION = dict(levelling="rocksteady_horizon", width=7680, height=3840, bit10=True,
                  single_pass=True, lens_interp="bilinear", seam_flow="auto",
                  allow_software=False, codec="hevc_nvenc", hardware=True)

# name -> (description, convert() overrides, harness switches)
VARIANTS = {
    "baseline": ("ee1e170 path: seam stack on the CPU", {"seam_engine": "cpu"}, {}),
    "new": ("new default: seam stack on the card", {}, {}),
    "new_seam_off": ("new default, seam_flow off", {"seam_flow": False}, {}),
    "new_sync": ("new default, sync-mode profile (GPU ms per stage; fps not comparable)",
                 {"profile": "sync"}, {}),
    "baseline_sync": ("ee1e170 path, sync-mode profile (fps not comparable)",
                      {"seam_engine": "cpu", "profile": "sync"}, {}),
    "ref_static": ("plain levelling, two-pass, seam off (the 28 fps layout of August)",
                   {"levelling": "plain", "single_pass": False, "seam_flow": False}, {}),
    "new_fault": ("new default, an exception injected mid-run, then the same conversion "
                  "again in the same process (its figures)", {}, {"fault_frame": FAULT_FRAME}),
    "new_dp16": ("new default, dynamic-seam block 16", {}, {"dp_block": 16}),
    "new_corrected": ("new default, seam_morph=corrected (opt-in look change)",
                      {"seam_morph": "corrected"}, {}),
    "new_p010": ("new default, decode via hevc_cuvid to system memory", {},
                 {"decode": "p010le"}),
    "new_enc1": ("new default, one NVENC session", {"enc_sessions": 1}, {}),
    "new_enc2": ("new default, two NVENC sessions", {"enc_sessions": 2}, {}),
    "new_seam_off_enc2": ("new default, seam_flow off, two NVENC sessions",
                          {"seam_flow": False, "enc_sessions": 2}, {}),
    "new_t1": ("new default, seam stack on 1 worker thread ahead of the stitch",
               {"seam_threads": 1}, {}),
    "new_t2": ("new default, seam stack on 2 worker threads ahead of the stitch",
               {"seam_threads": 2}, {}),
    "new_t3": ("new default, seam stack on 3 worker threads ahead of the stitch",
               {"seam_threads": 3}, {}),
    "new_compile": ("new default, seam estimator and path compiled (seam_compile)",
                    {"seam_compile": True}, {}),
    "new_compile_sync": ("seam_compile, sync-mode profile (fps not comparable)",
                         {"seam_compile": True, "profile": "sync"}, {}),
    "new_compile_t2": ("seam_compile on 2 worker threads",
                       {"seam_compile": True, "seam_threads": 2}, {}),
    "new_t2_enc2": ("2 seam worker threads, two NVENC sessions",
                    {"seam_threads": 2, "enc_sessions": 2}, {}),
    "new_compile_t2_enc2": ("seam_compile on 2 worker threads, two NVENC sessions",
                            {"seam_compile": True, "seam_threads": 2, "enc_sessions": 2}, {}),
    "new_blur_matrix": ("new default, every seam blur as a matrix product (no cuDNN)", {},
                        {"blur_matrix_max": 4096}),
    "probe_decode": ("no conversion: both streams decoded as convert() decodes them, "
                     "and dropped (the decoder's ceiling)", {}, {"probe": "decode"}),
    "check_threads": ("no conversion: output of seam_threads=2 against the default engine's, "
                      "code for code (must be identical)", {"seam_threads": 2},
                      {"probe": "check"}),
    "check_compile": ("no conversion: output of seam_compile against the default engine's, "
                      "code for code", {"seam_compile": True}, {"probe": "check"}),
    "check_blur": ("no conversion: output with every seam blur as a matrix product against "
                   "the default engine's, code for code", {},
                   {"probe": "check", "blur_matrix_max": 4096}),
}
DEFAULT = ["baseline", "new", "new_seam_off", "new_sync", "baseline_sync", "ref_static"]
SWITCHES = ("decode", "dp_block", "fault_frame", "blur_matrix_max", "probe")
#: check_* variants whose two outputs must not differ at all
MUST_MATCH = ("check_threads",)

# What the harness reaches into the package for, by name: checked in the
# preflight, so a rename is reported before the card's time is spent.
PACKAGE_NAMES = (("video", "convert"), ("video", "gpu_decode_fmt"),
                 ("video", "_p010_av_frame"), ("video", "_pick_pix_fmt"),
                 ("decode", "gpu_decode_fmt"), ("nvdec", "cuvid_usable"),
                 ("seam_gpu", "SeamGpu"), ("profile", "last_profile"),
                 ("profile", "format_table"), ("constants", "BITRATE_BPP"),
                 ("video", "_gpu_stitcher"), ("video", "_yuv_range"),
                 ("decode", "iter_pairs"), ("decode", "prefetch"),
                 ("pipeline", "Stitcher360"), ("profile", "Profile"),
                 ("profile", "memory_report"), ("constants", "PIPELINE_QUEUE_FRAMES"))

# The pynvml (nvidia-ml-py) names the sampler calls.
NVML_CALLS = ("nvmlInit", "nvmlDeviceGetCount", "nvmlDeviceGetHandleByIndex",
              "nvmlDeviceGetName", "nvmlDeviceGetUUID", "nvmlSystemGetDriverVersion",
              "nvmlDeviceGetMemoryInfo", "nvmlDeviceGetUtilizationRates",
              "nvmlDeviceGetEncoderUtilization", "nvmlDeviceGetDecoderUtilization",
              "NVMLError")


class BenchError(RuntimeError):
    """Something the benchmark needs is missing: reported, never worked around."""


def code_id() -> str:
    """Short digest of the source this copy runs (the package and this file).

    The harness is often unpacked into an image with no git checkout; the
    digest says which source that was. Compare it with ``--code-id`` run in
    the repository at the commit that was meant to ship.
    """
    h = hashlib.sha256()
    files = sorted((ROOT / "dji_osv_converter").glob("*.py")) + [Path(__file__).resolve()]
    for f in files:
        h.update(f.name.encode())
        h.update(f.read_bytes())
    return h.hexdigest()[:12]


def convert_kwargs(name: str, frames: int, start: int, production: dict | None = None) -> dict:
    """The arguments ``convert()`` gets for a variant."""
    kw = dict(PRODUCTION if production is None else production,
              start=start, count=frames, profile=True)
    kw.update(VARIANTS[name][1])
    return kw


def static_problems(names: list[str]) -> list[str]:
    """What is wrong between this harness and the package, without running anything."""
    import importlib
    bad, mods = [], {}
    for mod, attr in PACKAGE_NAMES:
        if mod not in mods:
            try:
                mods[mod] = importlib.import_module(f"dji_osv_converter.{mod}")
            except Exception as e:
                mods[mod] = None
                bad.append(f"dji_osv_converter.{mod} does not import: {type(e).__name__}: {e}")
        if mods[mod] is not None and not hasattr(mods[mod], attr):
            bad.append(f"dji_osv_converter.{mod}.{attr} does not exist (the harness uses it)")
    conv = getattr(mods.get("video"), "convert", None)
    params = inspect.signature(conv).parameters if conv is not None else None
    for name in names:
        if params is not None:
            unknown = sorted(set(convert_kwargs(name, 1, 0)) - set(params))
            if unknown:
                bad.append(f"variant {name}: convert() takes no argument named "
                           f"{', '.join(unknown)}")
        unknown = sorted(set(VARIANTS[name][2]) - set(SWITCHES))
        if unknown:
            bad.append(f"variant {name}: the harness has no switch named {', '.join(unknown)}")
    return bad


# ---------------------------------------------------------------- child side

def _need_cuda():
    import torch
    if not torch.cuda.is_available():
        raise BenchError("CUDA is not available to torch (torch.cuda.is_available() is False)")
    return torch


def card_info(torch) -> dict:
    """What torch says the card is."""
    major, minor = torch.cuda.get_device_capability(0)
    return {"gpu": torch.cuda.get_device_name(0), "capability": f"{major}.{minor}",
            "total_mib": round(torch.cuda.get_device_properties(0).total_memory / 2 ** 20),
            "arch_list": torch.cuda.get_arch_list()}


def kernel_check(torch, device: str = "cuda", card: dict | None = None) -> None:
    """A kernel runs on the device and gives the right answer."""
    try:
        x = torch.arange(1024, device=device, dtype=torch.float32)
        got = float((x * 2.0).sum().item())
    except Exception as e:
        why = ""
        if card and card.get("arch_list"):
            arch = "sm_" + card["capability"].replace(".", "")
            if arch not in card["arch_list"]:
                why = (f" (this torch build has no kernels for {arch}; it was built for "
                       f"{' '.join(card['arch_list'])})")
        raise BenchError(f"a kernel did not run on {device}: "
                         f"{type(e).__name__}: {e}{why}") from e
    if got != 1023.0 * 1024.0:
        raise BenchError(f"a kernel on {device} gave a wrong answer "
                         f"({got}, not {1023.0 * 1024.0})")


def _decode_probe(clip: str, want: str | None = None) -> str:
    """The NVDEC arrangement for this clip, probed before torch starts CUDA.

    ``want="p010le"`` (the ``new_p010`` variant) asks only for hevc_cuvid and
    leaves the device-frame probe, which keeps a decoder open, alone.
    """
    from dji_osv_converter import nvdec
    if want == "p010le":
        if nvdec.cuvid_usable(clip):
            return want
        raise BenchError(f"NVDEC (hevc_cuvid to system memory) cannot decode {clip}")
    from dji_osv_converter.decode import gpu_decode_fmt
    fmt = gpu_decode_fmt(True, clip)
    if fmt == "cuda":
        return fmt
    if fmt == "p010le" and nvdec.cuvid_usable(clip):
        return fmt
    raise BenchError(f"NVDEC cannot decode {clip}: neither device frames nor hevc_cuvid work "
                     f"(gpu_decode_fmt gave {fmt!r})")


def p010_test_frame(w: int, h: int, level: int = 512):
    """A flat grey p010le frame, built by the converter's own frame builder.

    (Not ``av.VideoFrame.from_ndarray``: PyAV has no p010le path there, which
    is what stopped the first run on the card.)
    """
    import numpy as np
    from dji_osv_converter import video
    Y = np.full((h, w), level << 6, np.uint16)
    UV = np.full((h // 2, w), 512 << 6, np.uint16)
    return video._p010_av_frame(w, h, (Y, UV))


def encode_probe(codec: str, w: int, h: int, frames: int = 2) -> int:
    """Encode a few 10-bit frames in memory with an encoder session set up the
    way ``convert()`` sets its own up; returns the bytes that came out."""
    import av
    from dji_osv_converter import video
    from dji_osv_converter.constants import BITRATE_BPP
    ctx = av.CodecContext.create(codec, "w")
    ctx.width, ctx.height = w, h
    ctx.pix_fmt = video._pick_pix_fmt(codec, True)
    ctx.time_base = Fraction(1, 30)
    ctx.framerate = Fraction(30, 1)
    ctx.bit_rate = int(w * h * 30 * BITRATE_BPP)
    ctx.options = {"bf": "0", "forced-idr": "1"}
    ctx.flags |= av.codec.context.Flags.global_header
    size = 0
    for i in range(frames):
        fr = p010_test_frame(w, h)
        fr.pts = i
        if i == 0:
            fr.pict_type = av.video.frame.PictureType.I
        size += sum(pkt.size for pkt in ctx.encode(fr))
    size += sum(pkt.size for pkt in ctx.encode(None))
    if not size:
        raise BenchError(f"{codec} took {frames} frames of {w}x{h} and returned no packet")
    return size


def child_preflight(clip: str, names: list[str]) -> dict:
    """Make every check; return what was learnt and every check that failed."""
    info: dict = {"python": platform.python_version(), "cpus": os.cpu_count(),
                  "affinity": (len(os.sched_getaffinity(0))
                               if hasattr(os, "sched_getaffinity") else None)}
    errors: list[str] = []

    def check(what: str, fn):
        try:
            return True, fn()
        except BenchError as e:
            errors.append(str(e))
        except Exception as e:
            errors.append(f"{what}: {type(e).__name__}: {e}")
        return False, None

    errors += static_problems(names)

    # NVDEC first: the device-frame probe must run before torch starts CUDA
    ok, fmt = check("the NVDEC probe failed", lambda: _decode_probe(clip))
    if ok:
        info["decode"] = fmt
    if any(VARIANTS[n][2].get("decode") == "p010le" for n in names):
        check("the hevc_cuvid probe failed", lambda: _decode_probe(clip, "p010le"))

    try:
        import torch
    except Exception as e:
        errors.append(f"torch does not import: {type(e).__name__}: {e}")
    else:
        info.update(torch=torch.__version__, torch_cuda=torch.version.cuda)
        ok, _ = check("CUDA did not start", _need_cuda)
        if ok:
            ok, card = check("torch could not describe the card", lambda: card_info(torch))
            if ok:
                info.update(card)
            check("the CUDA kernel check failed", lambda: kernel_check(torch, "cuda", card))

    w, h, codec = PRODUCTION["width"], PRODUCTION["height"], PRODUCTION["codec"]
    try:
        import av
    except Exception as e:
        errors.append(f"PyAV does not import: {type(e).__name__}: {e}")
    else:
        info.update(pyav=av.__version__,
                    libavcodec=".".join(map(str, av.library_versions.get("libavcodec", ()))))
        ok, rate = check("the clip's frame rate could not be read", lambda: clip_rate(clip))
        if ok:
            info["clip_fps"] = rate
        frame_ok, _ = check(f"a {w}x{h} p010le frame could not be built",
                            lambda: p010_test_frame(w, h))
        codec_ok, _ = check(f"this PyAV build has no {codec} encoder",
                            lambda: av.codec.Codec(codec, "w"))
        if frame_ok and codec_ok:
            check(f"NVENC could not encode a {w}x{h} 10-bit frame",
                  lambda: encode_probe(codec, w, h))
        else:
            errors.append(f"NVENC was not tried on a {w}x{h} 10-bit frame "
                          "(no encoder or no frame, see above)")
    return {"info": info, "errors": errors}


def apply_switches(sw: dict, applied: list) -> None:
    """Set a variant's harness-only switches on the real modules.

    Each one appends to ``applied`` when the conversion actually reaches it,
    so a switch that silently did nothing can be told from one that worked.
    """
    from dji_osv_converter import seam_gpu, video
    if sw.get("decode"):
        want = sw["decode"]

        def forced_fmt(*_a, **_k):
            applied.append(("decode", want))
            return want
        video.gpu_decode_fmt = forced_fmt           # convert() reads it from the module
    if sw.get("dp_block"):
        block, init = int(sw["dp_block"]), seam_gpu.SeamGpu.__init__

        def init_with_block(self, *a, **k):
            init(self, *a, **k)
            self.dp_block = block                   # read by seam_path on every frame
            applied.append(("dp_block", block))
        seam_gpu.SeamGpu.__init__ = init_with_block
    if sw.get("blur_matrix_max") and sw.get("probe") != "check":
        # (a check builds both engines and sets this on one of them itself)
        most, init2 = int(sw["blur_matrix_max"]), seam_gpu.SeamGpu.__init__

        def init_with_blur(self, *a, **k):
            init2(self, *a, **k)
            self.blur_matrix_max = most             # read by blur on every call
            applied.append(("blur_matrix_max", most))
        seam_gpu.SeamGpu.__init__ = init_with_blur


def switch_problems(sw: dict, applied: list) -> list[str]:
    """Switches a variant asked for that the conversion never reached."""
    ints = ("dp_block", "fault_frame", "blur_matrix_max")
    want = [(k, int(v) if k in ints else v) for k, v in sw.items()]
    return [f"the harness switch {k}={v!r} was never reached by the conversion"
            for k, v in want if (k, v) not in applied]


def progress_writer(path: str | None, every: float = PROGRESS_EVERY_S):
    """A ``convert(progress=...)`` callback that keeps the frame count in a file.

    The parent reads it to tell a variant that is still producing frames
    from one that has stopped (``--stall``), and to tell the NVML samples of
    the measured frames from those of the set-up. A small write at most
    every ``every`` seconds; never raises into the conversion.
    """
    if not path:
        return None
    last = [0.0]

    def progress(done, total):
        now = time.monotonic()
        if done == 1 or done == total or now - last[0] >= every:
            last[0] = now
            try:
                with open(path, "w") as f:
                    f.write(f"{done}\n")
            except OSError:
                pass
    return progress


def own_threads(before=()) -> list[str]:
    """Names of the converter's threads still alive (not counting ``before``)."""
    return sorted(t.name for t in threading.enumerate()
                  if t not in before and t.is_alive() and t.name.startswith(OWN_THREADS))


def run_conversion(name: str, clip: str, out: str, frames: int, start: int,
                   production: dict | None = None, progress=None) -> dict:
    """One conversion with the variant's arguments; its profile and memory."""
    from dji_osv_converter import profile, video
    kw = convert_kwargs(name, frames, start, production)
    if progress is not None:
        kw["progress"] = progress
    t0 = time.time()
    video.convert(clip, out, **kw)
    total = time.time() - t0
    rep = profile.last_profile()
    if rep is None:
        raise BenchError("the conversion published no profile")
    return {"profile": rep["profile"], "memory": rep["memory"], "total_s": round(total, 2),
            "table": profile.format_table(rep["profile"]), "out_bytes": os.path.getsize(out),
            "threads_left": own_threads()}


class Injected(Exception):
    """The exception ``new_fault`` raises inside a conversion."""


def run_fault(name: str, clip: str, out: str, frames: int, start: int, at: int,
              applied: list, production: dict | None = None, progress=None) -> dict:
    """A conversion with an exception raised in it after frame ``at``.

    ``convert()`` has to raise that exception, soon, and leave none of its
    threads alive. Returns what happened and, under ``problems``, each way
    it fell short.
    """
    from dji_osv_converter import video
    want = at
    at = max(1, min(at, frames // 2))               # a short run still gets its fault
    kw = convert_kwargs(name, frames, start, production)
    before = set(threading.enumerate())
    seen: dict = {}
    pause = FAULT_PAUSE_S

    def bomb(done, total):
        if progress is not None:
            progress(done, total)
        if done == at:
            applied.append(("fault_frame", want))
            seen["raised"] = time.monotonic()
            raise Injected(f"injected by the benchmark after frame {at}")

    got: dict = {"frame": at, "problems": []}
    kw["progress"] = bomb
    try:
        video.convert(clip, out, **kw)
        got["problems"].append(f"an exception was raised in the conversion after frame {at}, "
                               "and convert() returned as if nothing had happened")
    except Injected:
        got["returned_s"] = round(time.monotonic() - seen["raised"], 3)
        if got["returned_s"] > FAULT_RETURN_S:
            got["problems"].append(f"convert() took {got['returned_s']:.1f} s to raise the "
                                   f"injected exception (limit {FAULT_RETURN_S:g} s)")
    except Exception as e:
        got["problems"].append(f"convert() raised {type(e).__name__}: {e} instead of the "
                               "injected exception")
    got["threads_left"] = own_threads(before)
    if got["threads_left"]:
        got["problems"].append("the failed conversion left threads running: "
                               + ", ".join(got["threads_left"]))
    # What the failed run still holds on the card. The parent's NVML samples
    # taken in these two windows say (encoder sessions, memory): the first
    # as the failure left things, the second after a garbage collection, in
    # case anything was only waiting for one.
    import gc

    def held(key):
        try:
            import torch
            if torch.cuda.is_available():
                got[key] = round(torch.cuda.memory_allocated() / 2 ** 20, 1)
        except Exception:
            pass
    held("gpu_alloc_mib")
    t0 = time.time()
    time.sleep(pause)
    t1 = time.time()
    got["collected"] = gc.collect()
    held("gpu_alloc_mib_after_gc")
    time.sleep(pause)
    got["windows"] = {"after": [t0, t1], "after_gc": [t1, time.time()]}
    return got


def fault_windows(fault: dict, samples: list[dict]) -> None:
    """Add what NVML saw in the pauses after an injected failure (parent side)."""
    for label, (a, b) in (fault.get("windows") or {}).items():
        inside = [x for x in samples if a <= x.get("t", 0) <= b]
        for key in ("encs", "mem"):
            st = _stats(inside, key)
            if st is not None:
                fault[f"{key}_{label}"] = st["max"]


def clip_rate(clip: str) -> float:
    """The clip's own frame rate: what "real time" is for it."""
    import av
    with av.open(clip) as src:
        vid = next(s for s in src.streams.video if s.codec_context.name != "mjpeg")
        rate = float(Fraction(vid.average_rate))
    if not rate > 0:
        raise BenchError(f"{clip} gives no frame rate")
    return round(rate, 3)


def run_decode_probe(clip: str, frames: int, start: int, fmt: str, progress=None) -> dict:
    """Both streams decoded the way ``convert()`` decodes them, and dropped.

    Nothing stitches or encodes, so the rate is what the decoder can deliver
    with the card to itself: the ceiling of every variant that decodes this
    way. The result has a conversion's shape (a profile with the decode
    stages and ``main.idle``, the wait for each pair).
    """
    from dji_osv_converter import decode, profile
    from dji_osv_converter.constants import PIPELINE_QUEUE_FRAMES
    prof = profile.Profile(mode="events")
    prof.share("decode.nvdec", "decode.clone", "decode.wait", "decode.stage_pinned")
    profile.activate(prof)
    t0 = time.time()
    pairs = decode.prefetch(decode.iter_pairs(clip, start=start, count=frames, fmt=fmt,
                                              hardware=True), size=PIPELINE_QUEUE_FRAMES)
    done = 0
    try:
        while True:
            prof.frame_begin()
            with prof.stage("main.idle"):
                item = next(pairs, None)
            if item is None:
                break
            del item                                 # the frames are let go at once
            prof.frame_end()
            done += 1
            if progress:
                progress(done, frames)
    finally:
        pairs.close()
        profile.activate(None)
    prof.note(device="none (decode only)", codec="none", decode=fmt, probe="decode")
    rep = prof.finish()
    return {"profile": rep, "memory": profile.memory_report(None),
            "total_s": round(time.time() - t0, 2), "table": profile.format_table(rep),
            "out_bytes": 0, "threads_left": own_threads()}


def _code_diff(a, b) -> dict:
    """Two planes of 10-bit codes (p010: value << 6) compared."""
    import numpy as np
    d = np.abs((a >> 6).astype(np.int32) - (b >> 6).astype(np.int32))
    rows = np.flatnonzero(d.any(axis=1))
    n = int(np.count_nonzero(d))
    return {"differ": n, "of": int(d.size), "max": int(d.max()),
            "mean_where": round(float(d.sum()) / n, 3) if n else 0.0,
            "rows": [int(rows[0]), int(rows[-1])] if rows.size else None,
            "over_1": int(np.count_nonzero(d > 1)), "over_4": int(np.count_nonzero(d > 4))}


def _merge_diff(tot: dict | None, d: dict) -> dict:
    if tot is None:
        return dict(d, frames=1, frames_differ=int(d["differ"] > 0), _sum=d["mean_where"] * d["differ"])
    for k in ("differ", "of", "over_1", "over_4"):
        tot[k] += d[k]
    tot["max"] = max(tot["max"], d["max"])
    tot["_sum"] += d["mean_where"] * d["differ"]
    tot["mean_where"] = round(tot["_sum"] / tot["differ"], 3) if tot["differ"] else 0.0
    if d["rows"]:
        r = tot["rows"]
        tot["rows"] = d["rows"] if r is None else [min(r[0], d["rows"][0]), max(r[1], d["rows"][1])]
    tot["frames"] += 1
    tot["frames_differ"] += int(d["differ"] > 0)
    return tot


def run_check(name: str, clip: str, frames: int, start: int, fmt: str, applied: list,
              production: dict | None = None, progress=None, n_check: int = CHECK_FRAMES) -> dict:
    """The same frames through the default engine and the variant's, compared.

    Two stitchers on the card: the default one, and one with the variant's
    seam options (and switches). ``n_check`` frames spread over the run are
    stitched by both, synchronously, and the two outputs compared as 10-bit
    codes: how many differ, by how much, and over which output rows. The
    default engine also stitches each of those frames a second time, and
    that pair is compared the same way (``planes_self``): what the card
    itself varies by from one run of the same kernels to the next, which is
    nothing where its kernels are deterministic. Numbers only: no frame is
    kept.
    """
    from dji_osv_converter import decode, profile, video
    from dji_osv_converter.pipeline import Stitcher360
    import av
    kw = convert_kwargs(name, frames, start, production)
    sw = VARIANTS[name][2]
    w, h = kw["width"], kw["height"]
    t0 = time.time()
    rig = Stitcher360.from_file(clip, width=w, height=h, levelling=kw["levelling"])
    with av.open(clip) as src:
        vid = next(s for s in src.streams.video if s.codec_context.name != "mjpeg")
        yuv_range = video._yuv_range(vid.codec_context)
    maps, _ = rig.maps_for()
    opts = {k: kw[k] for k in ("seam_engine", "seam_morph", "seam_compile", "seam_threads")
            if k in kw}

    def make(**o):
        return video._gpu_stitcher(rig, maps, w, h, False, False, fmt, yuv_range,
                                   kw["single_pass"], kw["lens_interp"], False, **o)
    ref, alt = make(), make(**opts)
    if sw.get("blur_matrix_max"):
        alt._sp_init()
        alt._seam.blur_matrix_max = int(sw["blur_matrix_max"])
        applied.append(("blur_matrix_max", int(sw["blur_matrix_max"])))
    step = max(1, frames // max(1, n_check))
    planes: dict = {"Y": None, "UV": None}
    again: dict = {"Y": None, "UV": None}
    stats = {"ref": [], "alt": []}
    done = 0
    pairs = decode.iter_pairs(clip, start=start, count=frames, fmt=fmt, hardware=True)
    try:
        for k, (idx, f0, f1) in enumerate(pairs):
            if progress:
                progress(k + 1, frames)
            if k % step or done >= n_check:
                continue
            R = rig.levelling_for(idx)
            a = [p.copy() for p in ref.stitch_yuv(f0, f1, R, seam_flow=kw["seam_flow"])]
            stats["ref"].append(ref.seam_stats)
            a2 = ref.stitch_yuv(f0, f1, R, seam_flow=kw["seam_flow"])
            for key, pa, pb in (("Y", a[0], a2[0]), ("UV", a[1], a2[1])):
                again[key] = _merge_diff(again[key], _code_diff(pa, pb))
            del a2
            ahead = alt.seam_submit(f0, f1, kw["seam_flow"])
            b = alt.stitch_yuv(f0, f1, R, seam_flow=kw["seam_flow"], seam_ahead=ahead)
            stats["alt"].append(alt.seam_stats)
            for key, pa, pb in (("Y", a[0], b[0]), ("UV", a[1], b[1])):
                planes[key] = _merge_diff(planes[key], _code_diff(pa, pb))
            done += 1
    finally:
        pairs.close()
        alt.seam_stop()
    if not done:
        raise BenchError("the check compared no frame")
    for d in (*planes.values(), *again.values()):
        d.pop("_sum", None)

    def mean(side, key):
        v = [float(s[key]) for s in stats[side] if s and s.get(key) is not None]
        return round(sum(v) / len(v), 4) if v else None
    check = {"frames": done, "step": step, "planes": planes, "planes_self": again,
             "mismatch": {side: {"pre": mean(side, "pre"), "post": mean(side, "post"),
                                 "flow_frames": sum(1 for s in stats[side] if s and s.get("flow"))}
                          for side in ("ref", "alt")},
             "options": dict(opts, seam_compile=bool(alt.seam_compiled),
                             seam_threads=alt.seam_threads if ahead is not None else 0),
             "seam_compile_error": alt.seam_compile_error}
    return {"check": check, "memory": profile.memory_report(alt.dev),
            "total_s": round(time.time() - t0, 2), "threads_left": own_threads()}


def check_problems(name: str, check: dict) -> list[str]:
    """Why a check's comparison is not the one the variant asked for, or failed."""
    over, bad = VARIANTS[name][1], []
    for key in ("seam_compile", "seam_threads"):
        if key in over and check["options"].get(key) != over[key]:
            bad.append(f"{key} ran as {check['options'].get(key)!r}, the variant asked for "
                       f"{over[key]!r}"
                       + (f" ({check['seam_compile_error']})"
                          if key == "seam_compile" and check.get("seam_compile_error") else ""))
    if name in MUST_MATCH:
        for key, d in check["planes"].items():
            own = (check.get("planes_self") or {}).get(key) or {"differ": 0, "max": 0}
            # the same output, to within what the default engine differs from itself by
            if d["differ"] > 2 * own["differ"] or d["max"] > own["max"]:
                bad.append(f"{key}: {d['differ']} of {d['of']} codes differ (max {d['max']}) "
                           "where the two engines must give the same output (the default "
                           f"engine run twice: {own['differ']} differ, max {own['max']})")
    return bad


def card_problems(p: dict, fmt: str) -> list[str]:
    """Why a finished conversion's profile is not a run on the card."""
    cfg, bad = p["config"], []
    if not str(cfg.get("device", "")).startswith("cuda"):
        bad.append(f"stitch device is {cfg.get('device')!r}, not CUDA")
    if cfg.get("codec") != "hevc_nvenc":
        bad.append(f"encoder is {cfg.get('codec')!r}, not hevc_nvenc")
    if cfg.get("decode") != fmt or "decode.nvdec" not in p["stages"] or "decode.hw" in p["stages"]:
        bad.append(f"decode did not run on NVDEC as {fmt!r} (format {cfg.get('decode')!r}, "
                   f"stages {sorted(k for k in p['stages'] if k.startswith('decode.'))})")
    return bad


def override_problems(name: str, p: dict) -> list[str]:
    """Settings a variant asked for that its profile says it did not run with."""
    over, cfg, bad = VARIANTS[name][1], p["config"], []
    for key, want in over.items():
        if key == "profile":
            if p["mode"] != want:
                bad.append(f"profile mode is {p['mode']!r}, the variant asked for {want!r}")
        elif key in cfg and cfg[key] != want:
            bad.append(f"{key} ran as {cfg[key]!r}, the variant asked for {want!r}")
    return bad


def child_variant(name: str, clip: str, out: str, frames: int, start: int,
                  progress_file: str | None = None) -> dict:
    sw = VARIANTS[name][2]
    fmt = _decode_probe(clip, sw.get("decode"))     # before torch touches CUDA
    applied: list = []
    apply_switches(sw, applied)
    _need_cuda()
    progress = progress_writer(progress_file)
    if sw.get("probe"):
        if sw["probe"] == "decode":
            res = run_decode_probe(clip, frames, start, fmt, progress=progress)
            bad = card_problems(res["profile"], fmt)[2:]      # the decode check only
        else:
            res = run_check(name, clip, frames, start, fmt, applied, progress=progress)
            bad = check_problems(name, res["check"])
        applied.append(("probe", sw["probe"]))
        bad += switch_problems(sw, applied)
        if res["threads_left"]:
            bad.append("it left threads running: " + ", ".join(res["threads_left"]))
        if bad:
            raise BenchError("; ".join(bad))
        res["switches"] = sorted(set(applied))
        return res
    fault = None
    if sw.get("fault_frame"):
        fault = run_fault(name, clip, out, frames, start, int(sw["fault_frame"]), applied,
                          progress=progress)
        if fault["problems"]:
            # no second conversion on top of a first that did not clean up
            raise BenchError("; ".join(fault["problems"]))
    res = run_conversion(name, clip, out, frames, start, progress=progress)
    bad = (card_problems(res["profile"], fmt) + override_problems(name, res["profile"])
           + switch_problems(sw, applied))
    if res["threads_left"]:
        bad.append("the conversion left threads running: " + ", ".join(res["threads_left"]))
    if bad:
        raise BenchError("; ".join(bad))
    res["switches"] = sorted(set(applied))
    if fault is not None:
        res["fault"] = fault
    return res


def child_setup() -> None:
    """Make this process able to say where it is stuck, or where it crashed."""
    import faulthandler
    try:
        faulthandler.enable(all_threads=True)        # SIGSEGV, SIGABRT, ...: stacks to the log
        if STUCK_SIGNAL is not None:
            # the parent sends this before it kills a child that ran out of time
            faulthandler.register(STUCK_SIGNAL, all_threads=True)
    except Exception as e:                           # a stderr that is not a real file
        print(f"v100_bench: this process cannot dump its stacks ({type(e).__name__}: {e})",
              file=sys.stderr, flush=True)


def write_result(path: str, res: dict) -> None:
    """The child's result, whole or not at all (the parent may read at any time)."""
    part = f"{path}.part"
    with open(part, "w") as f:
        f.write(json.dumps(res))
        f.flush()
        os.fsync(f.fileno())
    os.replace(part, path)


def child_main(args, leave=os._exit) -> int:
    child_setup()
    try:
        if args.child == "preflight":
            res = child_preflight(args.clip, args.variants or list(VARIANTS))
        else:
            res = child_variant(args.child, args.clip, args.out, args.frames, args.start,
                                args.progress)
    except BenchError as e:
        res = {"error": str(e)}
    except BaseException as e:                       # a crash is a result too
        import traceback
        res = {"error": f"{type(e).__name__}: {e}", "traceback": traceback.format_exc()}
        traceback.print_exc()                        # and into the log, for the tail
    write_result(args.json, res)
    code = 2 if (res.get("error") or res.get("errors")) else 0
    # The result is on disk and the measurement is over. Leave without the
    # interpreter's shutdown: with CUDA, NVDEC and NVENC open in this process
    # that is where a child can hang with nothing left to report (V100 run 2).
    sys.stdout.flush()
    sys.stderr.flush()
    leave(code)
    return code


# --------------------------------------------------------------- parent side

class Nvml:
    """NVML handle of the one card the benchmark runs on."""

    def __init__(self, index: int | None):
        try:
            import pynvml
        except ImportError as e:
            raise BenchError("pynvml is not installed: utilisation cannot be sampled") from e
        missing = [n for n in NVML_CALLS if not hasattr(pynvml, n)]
        if missing:
            raise BenchError(f"this pynvml has no {', '.join(missing)}: install nvidia-ml-py")
        self.n = pynvml
        s = lambda v: v.decode() if isinstance(v, bytes) else str(v)
        try:
            pynvml.nvmlInit()
            count = pynvml.nvmlDeviceGetCount()
            if count == 0:
                raise BenchError("NVML sees no GPU")
            if index is None and count > 1:
                raise BenchError(f"NVML sees {count} GPUs: pass --gpu INDEX (the benchmark "
                                 "pins its processes to that card)")
            if index is not None and not 0 <= index < count:
                raise BenchError(f"--gpu {index}: NVML sees {count} GPU(s), numbered from 0")
            self.index = index or 0
            self.count = count
            self.h = pynvml.nvmlDeviceGetHandleByIndex(self.index)
            self.name = s(pynvml.nvmlDeviceGetName(self.h))
            self.uuid = s(pynvml.nvmlDeviceGetUUID(self.h))
            self.driver = s(pynvml.nvmlSystemGetDriverVersion())
        except pynvml.NVMLError as e:
            raise BenchError(f"NVML did not initialise: {type(e).__name__}: {e}") from e
        #: metric -> why it could not be read (the first failure)
        self.unreadable: dict[str, str] = {}
        #: the same for a metric the run can do without
        self.unavailable: dict[str, str] = {}

    def sample(self) -> dict:
        """One reading; a metric NVML will not give is left out and noted."""
        n, out = self.n, {}
        for key, fn in (("mem", lambda: n.nvmlDeviceGetMemoryInfo(self.h).used / 2 ** 20),
                        ("sm", lambda: n.nvmlDeviceGetUtilizationRates(self.h).gpu),
                        ("membus", lambda: n.nvmlDeviceGetUtilizationRates(self.h).memory),
                        ("enc", lambda: n.nvmlDeviceGetEncoderUtilization(self.h)[0]),
                        ("dec", lambda: n.nvmlDeviceGetDecoderUtilization(self.h)[0])):
            try:
                out[key] = float(fn())
            except Exception as e:                   # NVMLError, or a changed return type
                self.unreadable.setdefault(key, f"{type(e).__name__}: {e}")
        # Optional: how many NVENC sessions are open on the card. Nothing
        # depends on it but the report (sessions a failed conversion left).
        if "encs" not in self.unavailable:
            try:
                out["encs"] = float(n.nvmlDeviceGetEncoderStats(self.h)[0])
            except Exception as e:
                self.unavailable["encs"] = f"{type(e).__name__}: {e}"
        return out


def steady(samples: list[dict], frames: int, warmup: int = 30) -> list[dict]:
    """The samples taken while the measured frames were being converted.

    A sample carries the frame count its process had reported when it was
    taken; set-up (no frame yet), the profile's warm-up frames and whatever
    follows the last frame are left out.
    """
    return [s for s in samples if warmup <= s.get("frame", -1) < frames]


def _stats(samples: list[dict], key: str) -> dict | None:
    v = [s[key] for s in samples if key in s]
    if not v:
        return None
    v.sort()
    return {"mean": sum(v) / len(v), "p50": v[len(v) // 2], "max": v[-1], "n": len(v)}


def proc_threads(pid: int, root: str = "/proc") -> list[str]:
    """Linux: every native thread of a process, its state and where it sleeps.

    Python's own stack dump cannot see a thread inside a driver call; the
    kernel can (``wchan`` is the kernel function a sleeping thread waits
    in). Best effort: an empty list where ``/proc`` does not have it.
    """
    out = []
    try:
        tids = sorted(os.listdir(f"{root}/{pid}/task"), key=int)
    except (OSError, ValueError):
        return out
    for tid in tids:
        base = f"{root}/{pid}/task/{tid}"
        try:
            stat = Path(base, "stat").read_text()
        except OSError:
            continue
        name = stat[stat.find("(") + 1:stat.rfind(")")]
        state = stat[stat.rfind(")") + 1:].split()[:1]
        try:
            wchan = Path(base, "wchan").read_text().strip()
        except OSError:
            wchan = ""
        out.append(f"  thread {tid} {name!r}: state {state[0] if state else '?'}"
                   + (f", in {wchan}" if wchan and wchan != "0" else ""))
    return out


def stop_stuck(proc, log: str, why: str) -> str:
    """Get a stuck child's stacks into its log, then kill it; returns how it went."""
    lines = [f"v100_bench: {why}; pid {proc.pid}"]
    native = proc_threads(proc.pid)
    if native:
        lines += ["v100_bench: its native threads (kernel view):", *native]
    how = "killed"
    if STUCK_SIGNAL is not None:
        lines.append("v100_bench: its Python threads (faulthandler), if it can still say:")
    try:
        with open(log, "a") as f:
            f.write("\n".join(lines) + "\n")
    except OSError:
        pass
    if STUCK_SIGNAL is not None and proc.poll() is None:
        proc.send_signal(STUCK_SIGNAL)
        try:
            proc.wait(timeout=DUMP_WAIT_S)
            # the default action of the signal: nothing was listening for it
            how = ("it ended on the stack-dump signal without a dump (its interpreter "
                   "was already shutting down, or never set the handler up)")
        except subprocess.TimeoutExpired:
            how = "its threads' stacks are in its log; killed"
    if proc.poll() is None:
        proc.kill()
    proc.wait()
    return how


def _read_progress(path: str) -> int | None:
    try:
        return int(Path(path).read_text().strip() or 0)
    except (OSError, ValueError):
        return None


def run_child(argv: list[str], env: dict, nvml: Nvml | None, timeout: float,
              script: str | Path | None = None, stall: float | None = None,
              first: float | None = None,
              log: str | Path | None = None) -> tuple[dict, list[dict], str]:
    """Run one child; sample NVML while it lives. Returns (result, samples, log tail).

    A child still running after ``timeout`` seconds, or (with ``stall``) one
    whose frame count has not moved for that long once frames were coming,
    or (with ``first``) one with no frame at all after that long, has its
    threads' stacks written to its log and is killed. Whatever it had
    reported by then is kept, with the time-out added to it. The log is
    written to ``log`` as the child runs, when that is given, and so
    outlives this process.

    The child stays in this process's group, so whatever stops the benchmark
    by its group stops the child (and frees the card) too.
    """
    script = str(Path(__file__).resolve() if script is None else script)
    with tempfile.TemporaryDirectory(prefix="v100_bench_") as td:
        js = os.path.join(td, "result.json")
        log = os.path.join(td, "child.log") if log is None else str(log)
        open(log, "w").close()                       # this run's log only
        progress = os.path.join(td, "progress")
        samples: list[dict] = []
        done = threading.Event()

        def sampler():
            while not done.wait(SAMPLE_S):
                s = nvml.sample()
                s["t"] = time.time()
                at = _read_progress(progress)
                if at is not None:
                    s["frame"] = at
                samples.append(s)

        th = threading.Thread(target=sampler, daemon=True) if nvml else None
        stuck = None
        with open(log, "a") as lf:                   # append: this process adds to it too
            proc = subprocess.Popen([sys.executable, script, *argv, "--json", js,
                                     "--progress", progress],
                                    env=env, stdout=lf, stderr=subprocess.STDOUT)
            if th:
                th.start()
            t0 = time.monotonic()
            frame, t_frame = None, t0
            try:
                while True:
                    try:
                        rc = proc.wait(timeout=min(SAMPLE_S, 0.5))
                        break
                    except subprocess.TimeoutExpired:
                        pass
                    now = time.monotonic()
                    why = None
                    if now - t0 > timeout:
                        why = f"still running after {timeout:g} s (--timeout)"
                    elif stall:
                        at = _read_progress(progress)
                        if at != frame:
                            frame, t_frame = at, now
                        elif at is not None and now - t_frame > stall:
                            why = (f"no progress in the {stall:g} s since frame {at} was "
                                   "reported (--stall)")
                        elif at is None and first and now - t0 > first:
                            why = f"no frame finished in its first {first:g} s"
                    if why:
                        stuck = f"{why}: {stop_stuck(proc, log, why)}"
                        rc = proc.returncode
                        break
            except BaseException:
                # the benchmark itself is being stopped: leave the child's
                # stacks in the log all the same, and no child behind
                if proc.poll() is None:
                    stuck = "the benchmark was stopped while it ran: " + stop_stuck(
                        proc, log, "the benchmark was stopped")
                    with open(log, errors="replace") as f:
                        print("".join(f.readlines()[-TAIL_LINES_FAILED:]), file=sys.stderr,
                              flush=True)
                raise
            finally:
                done.set()
                if th:
                    th.join()
        res = None
        if os.path.exists(js):
            try:
                res = json.loads(Path(js).read_text())
            except ValueError:
                res = None
        if stuck:
            if not isinstance(res, dict):
                res = {"error": stuck}
            elif res.get("error") or res.get("errors"):
                said = res.get("error") or "; ".join(res["errors"])
                res["error"] = f"{said}; and then the process did not exit ({stuck})"
            else:
                fps = (res.get("profile") or {}).get("fps")
                res["error"] = ("its result was written" + (f" ({fps} fps)" if fps else "")
                                + f" but the process did not exit ({stuck})")
            res["stuck"] = stuck
        elif not isinstance(res, dict):
            res = {"error": f"the process exited with code {rc} before writing a result"}
        elif rc != 0 and not (res.get("error") or res.get("errors")):
            res["error"] = f"the process exited with code {rc}"
        failed = bool(res.get("error") or res.get("errors"))
        with open(log, errors="replace") as lf:
            tail = "".join(lf.readlines()[-(TAIL_LINES_FAILED if failed else TAIL_LINES):])
        return res, samples, tail


def result_line(name: str, res: dict, samples: list[dict]) -> str:
    """One variant's figures as a single line of JSON, for the job's log."""
    d: dict = {"variant": name, "ok": "error" not in res}
    for key in ("error", "stuck", "profile", "memory", "total_s", "out_bytes", "switches",
                "fault", "check"):
        if key in res:
            d[key] = res[key]
    nv = {}
    for key in ("mem", "sm", "enc", "dec", "membus", "encs"):
        st = _stats(samples, key)
        if st is not None:
            nv[key] = {"mean": round(st["mean"], 1), "max": round(st["max"], 1), "n": st["n"]}
    d["nvml"] = nv
    prof = res.get("profile") or {}
    frames = prof.get("frames")
    if frames:
        st = {}
        for key in ("sm", "enc", "dec", "membus"):
            s = _stats(steady(samples, frames, prof.get("warmup_frames", 0)), key)
            if s is not None:
                st[key] = {"mean": round(s["mean"], 1), "max": round(s["max"], 1), "n": s["n"]}
        d["nvml_steady"] = st
    return RESULT_PREFIX + json.dumps(d, separators=(",", ":"))


def variant_timeout(frames: int) -> float:
    """The default limit for one variant of ``frames`` frames."""
    return max(VARIANT_TIMEOUT_S, VARIANT_SETUP_S + frames * VARIANT_S_PER_FRAME)


def compile_extra(name: str) -> float:
    """More time, in total and to the first frame, for a variant that compiles."""
    return COMPILE_EXTRA_S if VARIANTS[name][1].get("seam_compile") else 0.0


def check_table(c: dict) -> list[str]:
    """A check_* variant's comparison as report lines."""
    L = [f"{c['frames']} frames compared (every {c['step']}th of the run), as 10-bit codes. "
         f"The variant's engine ran with `{json.dumps(c['options'], sort_keys=True)}`. "
         "The two engines may differ only where the seam band lands in the output, which "
         "the levelling moves from frame to frame (`rows` is the span over all frames). "
         "\"Default engine run twice\" is the same frames through the default engine a "
         "second time: what the card varies by on its own.", "",
         "| plane | codes that differ | of | share | frames with a difference | largest "
         "difference | mean where they differ | more than 1 code | more than 4 codes | rows |",
         "|---|---:|---:|---:|---:|---:|---:|---:|---:|---|"]
    for what, planes in (("", c["planes"]),
                         (", default engine run twice", c.get("planes_self") or {})):
        for key, d in planes.items():
            rows = "none" if not d["rows"] else f"{d['rows'][0]} to {d['rows'][1]}"
            L.append(f"| {key}{what} | {d['differ']} | {d['of']} | "
                     f"{100.0 * d['differ'] / d['of']:.4f} % | "
                     f"{d['frames_differ']} of {d['frames']} | {d['max']} | {d['mean_where']} | "
                     f"{d['over_1']} | {d['over_4']} | {rows} |")
    m = c["mismatch"]
    L += ["", "Band mismatch (mean absolute luma difference between the lenses in the blend "
          "band, 10-bit codes; the seam stack's own measure), mean over those frames:", "",
          "| engine | before | after | frames the flow engaged on |", "|---|---:|---:|---:|",
          f"| default | {_f(m['ref']['pre'], 3)} | {_f(m['ref']['post'], 3)} | "
          f"{m['ref']['flow_frames']} |",
          f"| the variant's | {_f(m['alt']['pre'], 3)} | {_f(m['alt']['post'], 3)} | "
          f"{m['alt']['flow_frames']} |", ""]
    return L


def preflight_argv(clip: str, names: list[str]) -> list[str]:
    return ["--child", "preflight", clip, "--variants", *names]


def variant_argv(name: str, clip: str, out: str | Path, frames: int, start: int) -> list[str]:
    return ["--child", name, clip, "--out", str(out), "--frames", str(frames),
            "--start", str(start)]


def _f(v, d=1, dash="n/a"):
    return dash if v is None else f"{v:.{d}f}"


def _util(st: dict | None) -> str:
    return "unreadable" if st is None else f"{st['mean']:.0f} / {st['max']:.0f}"


def write_report(path: Path, head: dict, pre: dict, rows: list[dict], failures: list[str]) -> None:
    L = [f"# Conversion benchmark on {head['gpu']}", "",
         f"Written by `tools/v100_bench.py` on {head['when']}.", "",
         "| | |", "|---|---|",
         f"| clip | `{head['clip']}`, {head['frames']} frames from frame {head['start']} |",
         f"| code | {head['code']} |",
         f"| card | {head['gpu']} ({head['uuid']}), compute capability {pre.get('capability')}, "
         f"{pre.get('total_mib')} MiB, driver {head['driver']} |",
         f"| userspace | torch {pre.get('torch')} (CUDA {pre.get('torch_cuda')}; kernels for "
         f"{' '.join(pre.get('arch_list') or [])}), PyAV {pre.get('pyav')} "
         f"(libavcodec {pre.get('libavcodec')}), Python {pre.get('python')} |",
         f"| host | {platform.node()}, {platform.machine()}, {pre.get('cpus')} CPUs seen, "
         f"{pre.get('affinity')} usable |",
         f"| decode arrangement | `{pre.get('decode')}` "
         "(`cuda` = NVDEC frames stay on the card; `p010le` = hevc_cuvid to system memory) |",
         f"| card memory in use before the first variant | {_f(head['idle_mib'], 0)} MiB |",
         f"| this report | {head.get('status', 'complete')} |",
         f"| each variant's whole log | `{head.get('logs')}` |", "",
         "Settings: Josh's production settings (`rocksteady_horizon`, 7680x3840, 10-bit, "
         "`single_pass`, bilinear, `seam_flow=\"auto\"`, `hevc_nvenc`, no software fallback) "
         "except where a variant says otherwise.", ""]
    if failures:
        L += ["## Failures", ""] + [f"- **{f}**" for f in failures] + [""]
    L += ["## Summary", "",
          "fps and ms/frame are steady-state (the profile leaves out the warm-up frames). "
          "Utilisation is NVML's, sampled every 0.5 s while the variant's process was alive "
          "(set-up included), shown as mean / max in per cent. \"Card peak\" is NVML's used "
          "memory (`nvmlDeviceGetMemoryInfo().used`), everything on the card included; the "
          "torch columns are this process's allocator.", "",
          "| variant | fps | ms/frame | CPU cores | set-up s | card peak MiB | torch peak "
          "alloc / reserved MiB | peak RSS MiB | SM % | NVENC % | NVDEC % | memory bus % |",
          "|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        if "error" in r["res"]:
            L.append(f"| `{r['name']}` | failed | | | | | | | | | | |")
            continue
        if "check" in r["res"]:
            L.append(f"| `{r['name']}` | a check: see its section | | | | | | | | | | |")
            continue
        p, m, s = r["res"]["profile"], r["res"]["memory"], r["samples"]
        mem = _stats(s, "mem")
        L.append(f"| `{r['name']}` | {p['fps']:.2f} | {p['ms_per_frame']:.1f} | "
                 f"{p['cpu_cores']:.2f} | {p['setup_s']:.1f} | "
                 f"{_f(mem and mem['max'], 0)} | {_f(m.get('gpu_peak_alloc_mib'), 0)} / "
                 f"{_f(m.get('gpu_peak_reserved_mib'), 0)} | {_f(m.get('peak_rss_mib'), 0)} | "
                 f"{_util(_stats(s, 'sm'))} | {_util(_stats(s, 'enc'))} | "
                 f"{_util(_stats(s, 'dec'))} | {_util(_stats(s, 'membus'))} |")
    L.append("")
    rate = pre.get("clip_fps")
    L += ["## Steady state", "",
          (f"The clip is {rate:g} fps: real time is {1000.0 / rate:.1f} ms a frame. "
           if rate else "The clip's frame rate could not be read. ")
          + "Utilisation here is over the measured frames only (the samples taken after the "
          "profile's warm-up frames and before the last frame; a sample is placed by the "
          f"frame count its process had reported, which is up to {PROGRESS_EVERY_S:g} s old), "
          "mean / max in per cent.", "",
          "| variant | fps | x real time | SM % | NVENC % | NVDEC % | memory bus % | samples |",
          "|---|---:|---:|---:|---:|---:|---:|---:|"]
    for r in rows:
        if "error" in r["res"] or "profile" not in r["res"]:
            continue
        p = r["res"]["profile"]
        s = steady(r["samples"], p["frames"], p.get("warmup_frames", 0))
        L.append(f"| `{r['name']}` | {p['fps']:.2f} | "
                 f"{_f(p['fps'] / rate if rate else None, 2)} | {_util(_stats(s, 'sm'))} | "
                 f"{_util(_stats(s, 'enc'))} | {_util(_stats(s, 'dec'))} | "
                 f"{_util(_stats(s, 'membus'))} | {len(s)} |")
    L.append("")
    for r in rows:
        L += [f"## `{r['name']}`: {VARIANTS[r['name']][0]}", ""]
        if "error" in r["res"]:
            L += [f"**Failed: {r['res']['error']}**", ""]
            if "profile" in r["res"]:
                fp = r["res"]["profile"]
                L += [f"Its conversion did finish: {fp['fps']:.2f} fps, "
                      f"{fp['ms_per_frame']:.1f} ms/frame over {fp['frames']} frames "
                      f"(profile mode `{fp['mode']}`).", "", r["res"].get("table", ""), ""]
            L += ["Last lines of its log:", "", "```", r["tail"].rstrip(), "```", ""]
            continue
        if "check" in r["res"]:
            L += [f"{r['res']['total_s']} s in all, {len(r['samples'])} NVML samples.", ""]
            L += check_table(r["res"]["check"])
            continue
        p = r["res"]["profile"]
        L += [f"{p['frames']} frames ({p['warmup_frames']} warm-up left out), profile mode "
              f"`{p['mode']}`, {r['res']['total_s']} s in all, output "
              f"{r['res']['out_bytes'] / 2 ** 20:.0f} MiB, {len(r['samples'])} NVML samples.", ""]
        encs = _stats(r["samples"], "encs")
        if encs is not None:
            L += [f"NVENC sessions open on the card: at most {encs['max']:.0f} at once "
                  f"({encs['n']} samples).", ""]
        ft = r["res"].get("fault")
        if ft:
            L += [f"Before this conversion, the same one was run with an exception raised in "
                  f"it after frame {ft['frame']}: `convert()` raised it "
                  f"{_f(ft.get('returned_s'), 3)} s later, with "
                  f"{len(ft.get('threads_left') or [])} of its threads still alive. The "
                  "figures above and below are of the conversion that followed in the same "
                  "process, so its set-up is the warm one.", "",
                  "What the failed conversion still held, as NVML and torch saw it in the "
                  f"{FAULT_PAUSE_S:g} s after it and in the {FAULT_PAUSE_S:g} s after a garbage "
                  f"collection (which found {ft.get('collected', 'n/a')} objects):", "",
                  "| | after the failure | after a collection |", "|---|---|---|",
                  f"| NVENC sessions open (NVML, most seen) | {_f(ft.get('encs_after'), 0)} | "
                  f"{_f(ft.get('encs_after_gc'), 0)} |",
                  f"| card memory in use (NVML, MiB) | {_f(ft.get('mem_after'), 0)} | "
                  f"{_f(ft.get('mem_after_gc'), 0)} |",
                  f"| allocated by torch (MiB; the cached stitcher's tables stay) | "
                  f"{_f(ft.get('gpu_alloc_mib'), 0)} | "
                  f"{_f(ft.get('gpu_alloc_mib_after_gc'), 0)} |", ""]
        if p.get("faults"):
            L += ["**The profile recorded faults** (the conversion carried on): "
                  + "; ".join(f"`{f}`" for f in p["faults"]) + ".", ""]
        if r["res"].get("switches"):
            L += ["Harness switches the conversion ran with: "
                  + ", ".join(f"`{k}={v}`" for k, v in r["res"]["switches"]) + ".", ""]
        L += ["Milliseconds per frame. `wall` is time on the stage's own thread, `cpu` that "
              "thread's CPU time (`wall` - `cpu` is time blocked), `gpu` the stitch stream's "
              "time for the stage: exact in sync mode; in events mode the time on the stream "
              "between this stage's last kernel and the previous stage's.", "",
              r["res"]["table"], "",
              "Configuration: `" + json.dumps(p["config"], sort_keys=True) + "`", ""]
    part = path.with_name(path.name + ".part")       # whole or not at all: a run that is
    part.write_text("\n".join(L))                    # stopped mid-write keeps the last one
    os.replace(part, path)


def _code_label() -> str:
    try:
        rev = subprocess.run(["git", "-C", str(ROOT), "describe", "--always", "--dirty"],
                             capture_output=True, text=True, check=True).stdout.strip()
        where = f"`{rev}`"
    except Exception:
        from dji_osv_converter import __version__ as v
        where = f"dji_osv_converter {v}, no git checkout"
    return f"{where}, source digest `{code_id()}` (`tools/v100_bench.py --code-id`)"


def folder_problems(report: Path, out_dir: Path, frames: int, files: int) -> list[str]:
    """The report and output folders exist, can be written, and have the room."""
    from dji_osv_converter.constants import BITRATE_BPP
    bad = []
    for what, d in (("report", report.parent), ("output", out_dir)):
        try:
            d.mkdir(parents=True, exist_ok=True)
        except OSError as e:
            bad.append(f"the {what} folder {d} cannot be created: {e}")
            continue
        if not os.access(d, os.W_OK | os.X_OK):
            bad.append(f"the {what} folder {d} is not writable")
    if out_dir.is_dir():
        # the encoder is rate-driven: bits per pixel x pixels x frames, half as much again
        need = int(PRODUCTION["width"] * PRODUCTION["height"] * BITRATE_BPP / 8
                   * frames * files * 1.5)
        free = shutil.disk_usage(out_dir).free
        if free < need:
            bad.append(f"the output folder {out_dir} has {free / 2 ** 20:.0f} MiB free; "
                       f"{files} file(s) of {frames} frames need about {need / 2 ** 20:.0f} MiB")
    return bad


def main() -> int:
    ap = argparse.ArgumentParser(description=__doc__.splitlines()[0])
    ap.add_argument("clip", nargs="?", help="a DJI .OSV file")
    ap.add_argument("--report", help="Markdown report to write (required)")
    ap.add_argument("--frames", type=int, default=450)
    ap.add_argument("--start", type=int, default=0, help="first frame")
    ap.add_argument("--variants", nargs="*", default=None, help=f"from: {' '.join(VARIANTS)}")
    ap.add_argument("--all", action="store_true", help="every variant, diagnostics included")
    ap.add_argument("--gpu", type=int, default=None,
                    help="NVML index of the card (needed only when several are visible)")
    ap.add_argument("--out-dir", default=None,
                    help="where the converted files go (default: a new temporary folder)")
    ap.add_argument("--keep", action="store_true", help="keep the converted files")
    ap.add_argument("--keep-only", nargs="*", default=[], metavar="VARIANT",
                    help="keep the converted files of these variants only")
    ap.add_argument("--timeout", type=float, default=None,
                    help="seconds one variant may run before it is killed and reported "
                         f"(default {VARIANT_TIMEOUT_S:.0f}, or {VARIANT_SETUP_S:.0f} plus "
                         f"{VARIANT_S_PER_FRAME:g} a frame if that is more)")
    ap.add_argument("--stall", type=float, default=STALL_S,
                    help="seconds a variant may go without finishing a frame, once frames "
                         f"are coming, before it is killed and reported (default {STALL_S:.0f}; "
                         f"0 turns this and the {FIRST_FRAME_S:.0f} s limit on the first frame "
                         "off)")
    ap.add_argument("--code-id", action="store_true",
                    help="print the digest of this copy's source and exit")
    ap.add_argument("--child", help=argparse.SUPPRESS)
    ap.add_argument("--out", help=argparse.SUPPRESS)
    ap.add_argument("--json", help=argparse.SUPPRESS)
    ap.add_argument("--progress", help=argparse.SUPPRESS)
    args = ap.parse_args()
    if args.code_id:
        print(code_id())
        return 0
    if not args.clip:
        ap.error("a clip is required")
    if args.child:
        return child_main(args)
    if not args.report:
        ap.error("--report is required")
    names = list(VARIANTS) if args.all else (args.variants or DEFAULT)
    unknown = [n for n in names if n not in VARIANTS]
    if unknown:
        ap.error(f"unknown variants: {unknown}")
    not_run = [n for n in args.keep_only if n not in names]
    if not_run:
        ap.error(f"--keep-only names variants that are not being run: {not_run}")
    if args.timeout is None:
        args.timeout = variant_timeout(args.frames)
    if args.frames < 1 or args.start < 0 or args.timeout <= 0 or args.stall < 0:
        ap.error("--frames must be at least 1, --start at least 0, --timeout positive and "
                 "--stall not negative")

    def stopped(signum, _frame):
        raise KeyboardInterrupt(f"signal {signum}")
    try:
        # A job being stopped is asked first (SIGTERM): take that as the cue
        # to get the running child's stacks out and write the report.
        old = signal.signal(signal.SIGTERM, stopped)
    except (ValueError, OSError):                    # not the main thread
        old = None
    try:
        return run(args, names)
    finally:
        if old is not None:
            signal.signal(signal.SIGTERM, old)


def run(args, names: list[str]) -> int:
    """The parent: preflight, each variant in its own process, the report."""
    clip = str(Path(args.clip).resolve())
    report = Path(args.report).resolve()

    # ---- preflight: every check is made, and every failure is named
    print(f"v100_bench: source digest {code_id()}; preflight ...", flush=True)
    problems: list[str] = []
    if not os.path.isfile(clip):
        problems.append(f"no such clip: {clip}")
    nvml = None
    try:
        nvml = Nvml(args.gpu)
    except BenchError as e:
        problems.append(str(e))
    env = dict(os.environ)
    if nvml is not None and nvml.count > 1:
        env["CUDA_VISIBLE_DEVICES"] = nvml.uuid      # torch and FFmpeg both follow it
    env.setdefault("PYTHONUNBUFFERED", "1")
    out_dir = Path(args.out_dir) if args.out_dir else Path(tempfile.mkdtemp(prefix="v100_bench_"))
    keep_only = set(getattr(args, "keep_only", None) or ())

    def kept(name: str) -> bool:
        return bool(args.keep) or name in keep_only

    def drop_own_folder():
        # the temporary folder this run made, and only once it is empty again
        if not args.out_dir and not args.keep and not keep_only:
            try:
                out_dir.rmdir()
            except OSError:
                pass
    problems += folder_problems(report, out_dir, args.frames,
                                1 + len([n for n in names if kept(n)]))
    # Every child's log is written beside the report as the child runs, so
    # it is there whatever happens to this process.
    log_dir = report.with_name(report.stem + "_logs")
    try:
        log_dir.mkdir(exist_ok=True)
    except OSError as e:
        problems.append(f"cannot make the log folder {log_dir}: {e}")
        log_dir = None

    def log_of(name: str):
        return None if log_dir is None else log_dir / f"{name}.log"
    idle = None
    if nvml is not None:
        print(f"v100_bench: {nvml.name} ({nvml.uuid}), driver {nvml.driver}", flush=True)
        idle = nvml.sample().get("mem")
        for key, why in sorted(nvml.unreadable.items()):
            print(f"v100_bench: warning: NVML cannot read '{key}' here ({why})",
                  file=sys.stderr, flush=True)
    pre, _s, tail = run_child(preflight_argv(clip, names), env, None, PREFLIGHT_TIMEOUT_S,
                              log=log_of("preflight"))
    if "error" in pre:                               # the preflight itself died
        problems.append(f"the preflight process failed: {pre['error']}")
    problems += pre.get("errors", [])
    if problems:
        if tail.strip():
            print(tail, file=sys.stderr)
        drop_own_folder()
        raise SystemExit(f"v100_bench: FAILED preflight: {len(problems)} check(s) failed:\n"
                         + "\n".join(f"  - {p}" for p in problems))
    pre = pre["info"]
    print(f"v100_bench: preflight ok: decode {pre['decode']}, torch {pre['torch']}", flush=True)

    head = {"gpu": nvml.name, "uuid": nvml.uuid, "driver": nvml.driver, "clip": clip,
            "frames": args.frames, "start": args.start, "code": _code_label(),
            "when": time.strftime("%Y-%m-%d %H:%M %Z"), "idle_mib": idle,
            "logs": str(log_dir)}

    rows, failures = [], []

    def report_now(state: str) -> None:
        head["status"] = state
        write_report(report, head, pre, rows, failures)

    # a run that is stopped during the first variant still leaves a report
    report_now(f"in progress: none of the {len(names)} variants has finished "
               f"({', '.join(names)})")
    print(f"v100_bench: {len(names)} variants, each limited to {args.timeout:g} s"
          + (f", to {FIRST_FRAME_S:g} s for its first frame and to {args.stall:g} s without "
             "progress after it" if args.stall else "")
          + f"; report (rewritten after each): {report}; logs: {log_dir}", flush=True)
    for i, name in enumerate(names):
        out = out_dir / f"v100_bench_{name}.mp4"
        print(f"v100_bench: {name}: {VARIANTS[name][0]} ...", flush=True)
        try:
            res, samples, tail = run_child(
                variant_argv(name, clip, out, args.frames, args.start), env, nvml,
                args.timeout + compile_extra(name), stall=args.stall or None,
                first=FIRST_FRAME_S + compile_extra(name) if args.stall else None,
                log=log_of(name))
        except KeyboardInterrupt as e:
            failures.append(f"{name}: the benchmark was stopped while it ran ({e}); its log, "
                            f"with its threads' stacks: {log_of(name)}")
            report_now(f"stopped ({e}) during `{name}`, variant {i + 1} of {len(names)}; "
                       f"not finished: {', '.join(names[i:])}")
            if not kept(name) and out.exists():
                out.unlink()                         # the one file this variant wrote
            drop_own_folder()
            print(f"v100_bench: STOPPED during {name}; report written to {report}",
                  file=sys.stderr, flush=True)
            raise SystemExit(1)
        if res.get("fault"):
            fault_windows(res["fault"], samples)
        if "error" not in res:
            # the engines must have been seen working, not just selected
            bad = [] if samples else ["NVML gave no sample while the variant ran"]
            probe = VARIANTS[name][2].get("probe")
            for key, what in (("dec", "NVDEC"), ("enc", "NVENC")):
                if probe and (key == "enc" or probe == "check"):
                    continue                         # nothing encodes; a check decodes little
                st = _stats(samples, key)
                if st is not None and st["max"] <= 0:
                    bad.append(f"{what} utilisation was 0 % in all {st['n']} samples: "
                               "the work did not run on the card's engine")
            if bad:
                res["error"] = "; ".join(bad)
        if "error" in res:
            failures.append(f"{name}: {res['error']}")
            print(f"v100_bench: {name} FAILED: {res['error']}", file=sys.stderr, flush=True)
            if tail.strip():
                print(f"v100_bench: {name}: the end of its log:\n{tail.rstrip()}\n"
                      f"v100_bench: {name}: end of log", file=sys.stderr, flush=True)
        elif "check" in res:
            print(f"v100_bench: {name}: " + "; ".join(
                f"{k} {d['differ']} of {d['of']} codes differ (max {d['max']})"
                for k, d in res["check"]["planes"].items()), flush=True)
        else:
            p = res["profile"]
            print(f"v100_bench: {name}: {p['fps']:.2f} fps, {p['ms_per_frame']:.1f} ms/frame",
                  flush=True)
        print(result_line(name, res, samples), flush=True)
        rows.append({"name": name, "res": res, "samples": samples, "tail": tail})
        if not kept(name) and out.exists():
            out.unlink()                             # the one file this variant wrote
        left = names[i + 1:]
        report_now(f"in progress: {i + 1} of {len(names)} variants done"
                   + (f"; still to run: {', '.join(left)}" if left else ""))
    for key, why in sorted(nvml.unreadable.items()):
        failures.append(f"NVML could not read '{key}' on this driver/container ({why}): "
                        "that column is empty, and the engine check for it was not made")
    for key, why in sorted(nvml.unavailable.items()):
        print(f"v100_bench: note: NVML does not give '{key}' here ({why}); the report "
              "goes without it", flush=True)
    report_now(f"complete: {len(names)} variants, {len([r for r in rows if 'error' in r['res']])} "
               "failed")
    drop_own_folder()
    if args.keep or keep_only:
        print(f"v100_bench: converted files kept in {out_dir}"
              + ("" if args.keep else f" ({', '.join(sorted(keep_only))})"), flush=True)
    print(f"v100_bench: report written to {report}", flush=True)
    if failures:
        print("v100_bench: FAILED:\n  " + "\n  ".join(failures), file=sys.stderr)
        return 1
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
