# Performance: why production ran at 4.5 fps, and what changed

Branch `fable/gpu-offload`, from `ee1e170` (the commit production runs).
Written 13–15 November 2026.

**Read this first.** The document was written in three steps and keeps all
three. The analysis and the predictions ("Where the 222 ms went" to "Memory")
were made on the development Mac (M3, 8 cores, Apple MPS, VideoToolbox) before
anything had run on an NVIDIA card; they are left as written, with what the
card then said beside them. The card's own measurements are under "On the V100
so far" (four runs of `tools/v100_bench.py`, 14 November). "Real time" is the
work since: Josh's goal of 15 November, what the measurements say stands in
the way, and the candidates that are in the code but **have not run on the
card yet**. Every number says which machine it came from; an estimate is
called an estimate.

## Summary

- Production's 222 ms per frame is spent on **one thread**: the stitch thread.
  Decode, frame building, encode and mux run on their own threads and wait for
  it. The stitch thread does two things the 28 fps pipeline of August did not:
  it runs the seam repair on the CPU (OpenCV and numpy, with five downloads
  from the card that each stop and wait for it), and it runs a heavier
  single-pass sampler.
- The seam repair now runs **on the card, in torch**, with no download, no
  upload and no wait in the frame (`seam_engine="gpu"`, the default on CUDA and
  MPS). The CPU version is still there (`seam_engine="cpu"`).
- Measured on the M3 at production settings: **3.34 → 5.65 fps** end to end
  (299 → 177 ms per frame); the stitch thread's CPU time fell from 43.2 to
  9.9 ms per frame. Seam off is 9.35 fps on the same machine.
- **Measured on the V100 at production settings: 4.44 → 18.57 fps** (225.2 →
  53.8 ms per frame; run 4, 450 frames), inside the lease (card peak
  10,416 MiB of 12,000). The prediction had been 10–14 fps.
- **The goal is now real time: the clips are 29.97 fps, so 33.4 ms per frame.**
  With the seam repair off the same pipeline runs at 31.1 fps, and there it is
  the card's one NVDEC engine that sets the pace, not the stitch: the ceiling
  on this card is about 31–32 fps, 4 to 6 % above real time. With the seam
  repair on, the limiter is the stitch thread, and most of what it does is
  launch the seam repair's several hundred small kernels (36.6 ms of CPU time
  a frame on that one thread; the card itself is busy less than half the
  time). "Real time" has the diagnosis, the two opt-in ways of taking those
  launches off the critical path (`seam_threads`, bit-identical output;
  `seam_compile`, rounding-level differences), and the benchmark variants that
  will say on the card whether either reaches 30 fps.
- Output outside the seam belt is **bit-identical** to `ee1e170`. Inside the
  belt the pixels differ, because the optical flow is a different algorithm.
  Measured in motion it is as steady and as sharp as the CPU version, and it
  leaves slightly more mismatch across the join (0.5 to 6 %) on every window:
  close, not identical, and Josh's to judge. Numbers and the viewer are under
  "Quality".
- A bug in the shipped seam repair turned up on the way: the morph moves each
  lens *away* from the other. The fix is opt-in (`seam_morph="corrected"`),
  because it changes the look. It costs nothing in speed on the card (18.65
  against 18.57 fps). See "The morph direction".
- The seam has now been measured **in motion** as well as on stills, for both
  engines and both morph directions: "Quality", "In motion".

## Where the 222 ms went

### The pipeline, thread by thread

At `ee1e170` on the CUDA box a conversion runs these threads:

| Thread | Work per frame | Where | Host↔device copies |
|---|---|---|---|
| decode worker × 2 (one per lens) | demux; NVDEC decodes into the card's memory; planes cloned off the surface pool | CPU (demux), NVDEC engine, GPU (clone) | H2D: the compressed stream, 0.29 MB per lens (70 Mbit/s at 29.97 fps). No frame copy: frames stay on the card (`decode="cuda"`) |
| **stitch (the critical path)** | levelling lookup; unpack p010; level grid; seam repair; sample both lenses; blend; pack to p010; start the download | GPU kernels launched from Python, plus the CPU seam stack | D2H, each one a full wait for the card: two luma strips for the photometric estimate (2 × 175 KB), two greys for the flow (2 × 700 KB), the seam cost (657 KB), the band index count. H2D: offsets, two flow fields (2 × 350 KB), the seam weights |
| (side stream) | output download into a pinned slot | GPU copy engine | D2H 88.5 MB (Y 59.0 + UV 29.5), 7–9 ms at PCIe 3's 10–12 GB/s, not on the stitch thread |
| frame builder | copy the pinned slot into an `AVFrame` | CPU | host copy 88.5 MB (18 ms, measured on the V100 host in August) |
| encoder session × 3 | `hevc_nvenc` | CPU (libav's upload), NVENC engines | H2D 88.5 MB inside libavcodec, pageable; about 35 ms per call (measured, August); the three persistent sessions take the ~2 s chunks in turn |
| muxer | reorder and write | CPU | D2H: the bitstream, well under 1 MB |

With `decode="p010le"` (the fallback when the device-frame probe fails) the
decode workers instead download each lens (2 × 44.2 MB D2H inside hevc_cuvid)
and upload it again from pinned memory (2 × 44.2 MB H2D): 177 MB more per
frame across PCIe, 15–18 ms of copy-engine time, still off the stitch thread.
The profile line's `decode` field says which arrangement a run used.

### Per-stage accounting of the stitch thread

Columns: *M3* is measured on the Mac with the profile in sync mode (the device
is synchronised around every stage, so the time is that stage's alone), clip
`0017` from frame 1150, 70 frames, production settings. *CPU* is the thread's
CPU time inside the stage. *V100* is the prediction for the production box.

Scaling used, and why:

- **CPU work × 2.0–2.5.** The Ivy Bridge Xeons are 2–2.5 times slower per core
  than the M3 on numpy and OpenCV (the figure given for this host). The
  dynamic programme is a Python loop over 960 columns, interpreter-bound, so
  if anything it sits at the top of that range.
- **GPU kernels × 0.46–0.54 of the M3's time.** This ratio is *calibrated, not
  measured*: it is the value that makes this table add up to the observed
  222 ms. An independent check: in August the V100 ran the two-pass stitch at
  36 ms per frame with the SM at 80 % (≤ 29 ms of kernels), where the M3 needs
  40.5 ms for the same kernels: a ratio of at most 0.71. So 0.5 is plausible
  but not established.

| Stage (`ee1e170`, seam on the CPU) | Runs on | M3 ms | of which CPU | V100 + Ivy Bridge, predicted ms |
|---|---|---:|---:|---:|
| `st.split` unpack 2 × p010 to float planes | GPU | 19.0 | 0.6 | 9–10 |
| `st.level_grid` per-frame rotation grid | GPU (compiled) | 8.6 | 0.3 | 4–5 |
| `st.seam_warp` both lenses onto the band | GPU | 6.8 | 0.9 | 3–4 |
| `st.seam_est` download; photometric offsets (numpy); DIS flow × 2 (OpenCV); upload | **CPU** + 2 waits | 26.9 | 22.7 | 47–59 |
| `st.seam_fields` smooth and upsample the flow | GPU | 26.3 | 0.8 | 12–14 |
| `st.seam_dp` download cost; seam path (numpy loop); upload | **CPU** + 1 wait | 22.5 | 15.8 | 35–43 |
| `st.band_index` `nonzero` over the band (a wait) and sparse map build | GPU + 1 wait | 40.2 | 0.2 | 18–22 |
| `st.sample` both lenses, luma and chroma | GPU | 95.9 | 0.4 | 44–52 |
| `st.blend` | GPU | 37.5 | 0.2 | 17–20 |
| `st.pack` to p010 | GPU (compiled) | 8.0 | 0.1 | 4 |
| `st.d2h` | GPU copy | 7.9 | 0.2 | 0 (asynchronous on CUDA) |
| Python and torch launching about 300 kernels | CPU | (in the rows above) | 4.1 | 8–10 |
| **Total** | | **301.9** | 42.6 | **201–243, centred on 222 by construction** |

What this model says and does not say:

- It reaches 222 ms only because the GPU ratio was fitted to it. With the
  ratio left at the 0.71 upper bound from August the same table gives
  265–285 ms, so the uncalibrated model *overshoots* by a fifth to a quarter. The split
  between "CPU seam stack" (roughly 80–100 ms) and "GPU kernels" (roughly
  115–135 ms) is therefore uncertain by tens of milliseconds either way.
- A check that needs no new code: if the model is right, the SM utilisation
  of a production run at `ee1e170` is about **53–61 %**, and the process uses
  about one core on the stitch thread (CUDA's waits spin) plus under one core
  across the builder, encoders and OpenCV's flow threads, which matches the
  observed "about two cores".
- Three things the Mac cannot show, any of which would move the split: decode
  running as `p010le` rather than `cuda`; the allocator churning on the CPU
  path's variable-size sparse tensors (the 9–11 GB swing in production points
  that way); and the GIL being held by the builder's and encoders' copies
  while the stitch thread wants to launch kernels. The profile line reports
  all three (`decode`, `osv-mem`, and `wall` against `cpu` per stage).

## What changed

`git log ee1e170..fable/gpu-offload` lists the commits.

**1. Per-stage timing, always on** (`dji_osv_converter/profile.py`). Every
conversion logs two lines:

    osv-profile: {"frames": 450, "fps": ..., "ms_per_frame": ..., "cpu_cores": ..., "stages": {...}, "config": {...}}
    osv-mem: {"peak_rss_mib": ..., "gpu_peak_alloc_mib": ..., "gpu_peak_reserved_mib": ...}

Each stage has `wall`, `cpu` (that thread's CPU time, so `wall − cpu` is time
blocked) and, for GPU stages on CUDA, `gpu` from CUDA events resolved lazily,
with no synchronisation added. It costs a few microseconds per stage.
`convert(profile="sync")` gives exact per-stage GPU time at the price of
serialising the pipeline; `profile=False` turns it off.

**2. The seam stack in torch** (`dji_osv_converter/seam_gpu.py`). The three
CPU pieces, ported to run on the stitcher's device:

- *Photometric offsets*: the same algorithm as the numpy version, to within
  0.02 of a 10-bit level.
- *Optical flow*: OpenCV's DIS has no torch equivalent, so this is a new
  estimator: both directions in one batch, coarse to fine, mean-normalised
  Lucas–Kanade with a Gaussian window, then the same forward–backward gate and
  anisotropic smoothing as before. See "The flow".
- *Seam path*: the exact minimum-cost path of the CPU version (the test
  compares it with a reference dynamic programme on six shapes), computed in
  parallel: single-column steps are composed pairwise into blocks, then the
  blocks are walked in order. That is 255 kernel launches a frame with blocks
  of 64 columns (the CUDA setting) and 526 with blocks of 16 (MPS, where it
  measured fastest), instead of a 960-iteration Python loop on the host.
- The `auto` decisions (is the photometric correction needed, does the flow
  engage) are 0/1 tensors multiplied in, so the host never reads a value back.

**3. The application folded into the single-pass maps**
(`dji_osv_converter/stitch_gpu.py`, `seam_engine="gpu"`). The CPU path built a
sparse set of band pixels each frame (`nonzero`, a wait, and tensors whose
size changes every frame). The new path rewrites the band rows of each lens's
persistent sampling map in place and keeps one persistent two-channel map for
the blend weight and the photometric correction, so every tensor has a fixed
shape and the frame has no host round trip. `seam_stats` is resolved lazily,
only when someone reads it.

**4. No stream synchronisation in the frame.** A `torch.tensor(...,
device="cuda")` built per frame is a pageable host→device copy, and that
synchronises the stream. With one at the start of a frame, the next frame's
seam phase (hundreds of tiny kernels, limited by how fast the host can launch
them) cannot overlap the previous frame's heavy kernels. The new path's scale
factors are built once and the level grid's rotation is filled by scalar.

**5. Options, with Josh's defaults unchanged.**

| Option | Default | Meaning |
|---|---|---|
| `seam_engine` | `None`: `"gpu"` on CUDA and MPS with `single_pass`, else `"cpu"` | where the seam stack runs |
| `seam_morph` | `"legacy"` | `"corrected"` fixes the morph direction (changes the look) |
| `seam_threads` | `0` | worker threads that run the seam stack ahead of the stitch; bit-identical output ("Real time") |
| `seam_compile` | `False` | the seam estimator and path as compiled graphs; rounding-level differences in the belt ("Real time") |
| `profile` | `True` | the two log lines |

Levelling, resolution, bit depth, `single_pass`, `lens_interp`, `seam_flow`,
`allow_software`, the compile cache, spherical metadata and audio passthrough
are untouched.

### What moved to the GPU, what stayed, and why

| Work | Before | Now |
|---|---|---|
| Photometric offsets | CPU (numpy), after a download | GPU |
| Optical flow, both directions | CPU (OpenCV DIS), after a download | GPU (Lucas–Kanade in torch) |
| Seam path | CPU (numpy loop), after a download | GPU (parallel min-plus) |
| Seam gate, feather, morph fields | GPU, with sparse indexing and a wait | GPU, fixed shapes, no wait |
| Decode | NVDEC into device memory (already) | unchanged |
| p010 unpack, colour handling, level grid, sampling, blend, p010 pack | GPU (already) | unchanged |
| Output download | asynchronous, pinned, side stream (already) | unchanged |
| Frame build (88.5 MB host copy) | CPU, own thread | **stays**: libav's NVENC wants a system-memory frame; see below |
| NVENC upload inside libavcodec | CPU + PCIe, three session threads | **stays**: see below |
| Demux, mux, audio passthrough | CPU | stays: byte shuffling, under 2 ms a frame |
| Levelling lookup | CPU, 0.2 ms | stays: nine floats per frame |

### Evaluated and not adopted

- **Encoding from device memory** (CUDA frames into `hevc_nvenc`, which would
  remove the download, the builder's copy and libav's upload: 265 MB of
  copies per frame). Stock PyAV can already do it, and it was measured on this
  V100 in August: **2.7 times slower per call** (55 ms against 20 ms), because
  Volta's NVENC pays more to map a CUDA resource each frame than it saves on
  the upload (`tools/hwframe_encode_probe.py`, `docs/architecture.md`). The
  cost is in the encoder's resource mapping, not in PyAV, so PyNvVideoCodec's
  encoder would pay it too (that last step is an inference; it was not run).
  All three copies are off the stitch thread already. Worth re-probing on the
  T10 (Turing), where mapping is cheap.
- **PyNvVideoCodec for decode.** What it offers, frames as device tensors, the
  code already has through PyAV's hardware frames at the engine's full speed
  (25 ms per pair, the NVDEC wall). It would add a native dependency whose
  wheels have not been checked on a CPU without AVX2. Not run: no CUDA here.
- **torchaudio's CUDA decoder/encoder.** As far as I know its media I/O was
  removed in torchaudio 2.9 in favour of TorchCodec, whose decoder returns
  8-bit RGB and would throw away the 10-bit source. This is from memory of
  those projects' documentation: it was not looked up or run in this work, so
  treat it as a reason not to spend time there, not as a finding.
- **More CUDA streams and queues.** The pipeline already has a decode stream
  per lens, a download stream and bounded queues between every stage. The
  stitch itself is one dependency chain per frame; a second stitch stream
  would only interleave two frames on the same SMs. On the Mac, with the seam
  stack on the device, every other stage idles waiting for the stitch (the
  encoder thread's `enc.idle` was 169 ms of a 183 ms frame in the last run),
  so queues are not what limits it.
- **`torch.compile` for the seam stack.** Not done: the kernels are tiny and
  launch-bound, compile time would add to the 60 s set-up, and there was no
  sm_70 card to measure on. The existing compiled kernels (level grid, pack)
  are unchanged. If the V100 report shows `st.seam_est` and `st.seam_dp` with
  `cpu` close to `wall` and large, this is the next thing to try.

## Before and after

### M3, production settings, measured

End to end (`convert()`, clip `0017`, 100 frames from frame 1150, pipelined):

| | fps | ms/frame | stitch thread CPU ms/frame | peak RSS MiB | MPS allocated / driver pool MiB |
|---|---:|---:|---:|---:|---:|
| `ee1e170` path (`seam_engine="cpu"`) | 3.34 | 299.4 | 43.2 | 5,070 | 1,561 / 6,153 |
| new default (`seam_engine="gpu"`) | **5.65** | **177.0** | **9.9** | 3,960 | 1,815 / 4,132 |
| new default, `seam_flow=False` | 9.35 | 106.9 | 1.7 | 5,693 | 1,794 / 4,105 |

Per stage, sync mode (70 frames; milliseconds per frame, the stage's own time):

| Stage | `ee1e170` path | New default | Note |
|---|---:|---:|---|
| `st.split` | 19.0 | 17.7 | |
| `st.level_grid` | 8.6 | 8.3 | |
| `st.seam_warp` | 6.8 | 2.2 | |
| `st.seam_est` | 26.9 (22.7 CPU) | 18.1 (3.9 CPU) | on MPS the new one is limited by per-kernel overhead, not arithmetic |
| `st.seam_fields` | 26.3 | 12.5 | |
| `st.seam_dp` | 22.5 (15.8 CPU) | 25.0 (1.9 CPU) | the same: 526 tiny kernels at MPS's ~45 µs each |
| `st.band_index` / `st.band_write` | 40.2 | 9.0 | |
| `st.sample` | 95.9 | 53.0 | the sparse seam application was inside this stage |
| `st.blend` | 37.5 | 25.0 | |
| `st.pack` | 8.0 | 8.4 | |
| `st.d2h` | 7.9 | 11.0 | |
| **Stitch thread, wall / CPU** | **299.6 / 42.6** | **190.3 / 8.4** | |
| **Frame** | 301.9 (3.31 fps) | 192.4 (5.20 fps) | |

### Predicted V100 speed

All estimates. Using the calibrated GPU ratio (0.46–0.54 of the M3's time) and
the CPU factor (2.0–2.5):

| Part of the new frame | M3 measured ms | V100 predicted ms | Basis |
|---|---:|---:|---|
| Sampler: split, level grid, sample, blend, pack | 112.4 | 52–61 | GPU ratio |
| Seam, the heavy kernels: warp, fields, band write | 23.7 | 11–13 | GPU ratio |
| Seam, the tiny kernels: estimator and seam path, under 730 launches | 43.1 | 7–10 on the card | ~10 µs of card time per tiny kernel (an assumption, not a measurement); MPS's ~45 µs each does not carry over |
| Host: launching about 800 kernels | 8.4 CPU | 13–20 CPU, overlapping the card's work | 8 µs per launch on the M3 × 2.0–2.5 |
| **Stitch stream per frame** | 190.3 | **70–84, or 83–104 if the launches cannot overlap** | |

So **10–14 fps, most likely about 12**, against 4.5 (the table's extremes are
9.6 and 14.3). With `seam_flow` off:
52–61 ms on the card plus launches, **15–19 fps**. If the V100 is faster
relative to the M3 than the calibration assumes (possible: these kernels are
memory-bound and the V100 has several times the M3's memory bandwidth), the
numbers improve towards the decode ceiling of about 28 fps, and no further.

The prediction is wrong in a known direction if any of these hold, and the
harness shows each: the compiled level grid synchronises the stream when
called with Python floats (then `st.level_grid` shows `wall` far above `cpu`);
launches cost more than 25 µs each on this host (then `st.seam_est` and
`st.seam_dp` show tens of milliseconds of `cpu`); or decode is not running as
`cuda`.

**What the card said (run 4).** 18.57 fps, not 10–14, and the prediction was
wrong twice, in opposite directions:

| Part of the new frame | predicted ms | measured ms on the V100 |
|---|---:|---:|
| Sampler: split, level grid, sample, blend, pack (card time) | 52–61 | **17.1** (`new_sync`) |
| Seam, the heavy kernels: warp, fields, band write (card time) | 11–13 | **3.0** |
| Host: launching the frame's kernels (stitch thread's CPU time) | 13–20 | **36.6** |
| Stitch thread per frame | 70–84 | **50.0** |
| With `seam_flow` off | 15–19 fps | **31.1 fps** |

The V100 is about three times faster against the M3 on the full-frame kernels
than the calibration assumed (they are memory-bound, as the paragraph above
allowed), and a kernel launch on the Ivy Bridge host costs about 43 µs of CPU
time, not 16–20 (31.7 ms for the seam stack's roughly 730 launches). So the
frame on the card is no longer waiting for arithmetic. It is waiting for
Python to hand the card its work. "Real time" starts from there.

### Memory

Not measurable here: MPS keeps no peak counters and the Mac has none of the
NVDEC and NVENC allocations. What can be said:

- The new path adds 254 MiB of persistent tensors (1,561 → 1,815 MiB allocated
  on MPS: the two-channel weight-and-correction map and the band statics).
- It removes the per-frame variable-size sparse tensors. The MPS driver pool,
  the allocator's high-water mark, fell by 2,021 MiB (6,153 → 4,132).
- Production's peak at `ee1e170` was 11,263 MiB on the card. If none of the
  transient saving carries over to CUDA the new peak is about 11,520 MiB; if
  all of it does, about 9,250 MiB. **Both are inside the 12,000 MiB lease**,
  the first with less than 500 MiB to spare. This is an estimate until the
  harness's "card peak" column is read.

**Measured on the card (run 4):** `baseline` peaks at 11,088 MiB, `new` at
**10,416 MiB**, 1,584 MiB inside the lease; this process's torch allocator
peaks at 3,862 MiB allocated and 4,528 reserved, so more than half of the
card's figure is NVDEC, the NVENC sessions and the CUDA context. One NVENC
session instead of three peaks at 7,862 MiB: each session costs about
1,270 MiB of the card.

## The flow

OpenCV's DIS flow runs only on the CPU. The replacement is a pyramidal
Lucas–Kanade solver written for this job: band-sized greys (91 × 1920 at 8K),
`SEAM_LK_LEVELS = 2` levels, `SEAM_LK_ITERS = 3` iterations a level, a
Gaussian window (`SEAM_LK_WINDOW_SIGMA = 4.0`), mean-normalised patches so a
brightness difference between the lenses is not read as motion, and a damping
term (`SEAM_LK_DAMP = 4.0`) that leaves low-texture areas alone. The constants
were chosen by a sweep on the five test windows (recorded in `constants.py`).

Measured on the five windows, 10-bit levels of inner-band mismatch after the
morph (lower is better), and the mean flow magnitude in pixels:

| Window | DIS, corrected morph | LK, corrected morph | DIS, legacy morph | LK, legacy morph | DIS mean flow | LK mean flow |
|---|---:|---:|---:|---:|---:|---:|
| base_f10 | 45.62 | **44.10** | 57.28 | 57.80 | 1.83 | 3.57 |
| worst_f230 | 42.74 | **42.07** | 56.66 | 56.58 | 3.80 | 4.77 |
| light_0011_f10 | 38.49 | **33.70** | 45.70 | 48.61 | 3.10 | 6.01 |
| dark_0021_f1349 | 58.63 | **57.30** | 86.98 | 87.99 | 3.80 | 3.83 |
| normal_0017_f1229 | 26.96 | **25.93** | 34.47 | 34.95 | 2.42 | 3.40 |

With the morph applied in the right direction, LK aligns the lenses slightly
better than DIS on every window. Under the shipped (legacy) direction a larger
flow moves the lenses further the wrong way, so LK's figure is up to 3 levels
worse on one window (light) and within about 1 elsewhere. LK's flows are
larger than DIS's on every window (last two columns); that is what the
numbers above reward under the corrected morph and punish under the legacy
one. The unit test gives it a known shift of (3, 1) px in both directions and
requires a mean error under 0.35 px.

## The morph direction

The seam repair is meant to warp each lens half-way towards the other. At
`ee1e170` it warps each lens half-way **away**: the two flow fields are used
the wrong way round. Evidence:

- Real footage, mean inner-band mismatch in 10-bit levels:

  | Window | Raw | Photometric only | Shipped morph | Flows swapped |
  |---|---:|---:|---:|---:|
  | base_f10 | 75.50 | 52.45 | 57.29 | **45.62** |
  | worst_f230 | 56.12 | 52.40 | 56.68 | **42.71** |
  | light_0011_f10 | 47.43 | 42.82 | 45.68 | **38.53** |
  | dark_0021_f1349 | 78.90 | 75.65 | 86.96 | **58.63** |
  | normal_0017_f1229 | 35.58 | 32.22 | 34.46 | **26.95** |

  The shipped morph is worse than doing nothing after the photometric step on
  every window; swapped, it is better on every window.
- Synthetic rig, one world seen by both lenses with lens 1 displaced 6 px
  (`tests/test_seam_engine.py`, `test_morph_direction`): mismatch 69.07
  before; 99.39 after the shipped morph; 32.87 after the corrected one.
- Against DJI's own export (SSIM, the two windows that have one): shipped
  0.8346 and 0.8027; seam stack off 0.8378 and 0.8081; corrected 0.8389 and
  0.8057 (CPU engine).

The seam *path* still hides most of this, which is why it went unseen. The
fix changes the look of every clip, so it is **off by default**:
`seam_morph="corrected"` on either engine. Recommendation: look at the
`cpu_corrected` and `gpu_corrected` rows in the viewer and, if Josh agrees,
make it the default.

## Quality

Tool: `tools/ab_compare.py --set perf`, at full 8K on the five standing
windows (light, dark, normal, and the two with a DJI Studio export), plain
levelling so the seams sit at fixed places. The baseline is production's path
at `ee1e170`. Viewer: **`ab_out/perf_ab/index.html`** (gitignored; open it in
a browser). Pick `baseline` as A and `gpu_engine` as B.

New default against the `ee1e170` path. "Belt" is the 30 % of the frame within
the seam band; levels are 10-bit:

| Window | Outside the belt, max ΔY | Belt PSNR Y dB | Belt mean ΔY | Belt pixels > 4 levels | SSIM, seam crops L / R | Sharpness, seam crops L / R (old → new) | Mismatch after the stack (old → new) |
|---|---:|---:|---:|---:|---:|---:|---:|
| base_f10 | **0** | 31.60 | 4.95 | 12.3 % | 0.9986 / 0.9985 | 69 / 37 → 69 / 37 | 57.29 → 57.80 |
| worst_f230 | **0** | 40.22 | 1.96 | 8.5 % | 0.9971 / 0.9907 | 277 / 436 → 277 / 435 | 56.68 → 56.58 |
| light_0011_f10 | **0** | 34.33 | 2.60 | 9.1 % | 0.9904 / 0.9997 | 464 / 2 → 463 / 2 | 45.68 → 48.61 |
| dark_0021_f1349 | **0** | 25.25 | 12.90 | 20.1 % | 0.9894 / 0.9678 | 146 / 427 → 147 / 423 | 86.96 → 87.99 |
| normal_0017_f1229 | **0** | 24.93 | 11.28 | 10.4 % | 0.9885 / 0.9941 | 77 / 118 → 77 / 118 | 34.46 → 34.95 |

Whole-frame PSNR against the old output: Y 36.8 / 45.4 / 39.5 / 30.4 / 30.1 dB,
UV 51.5 / 59.4 / 57.0 / 50.6 / 44.6 dB, in the same order.

Against DJI's export (old → new): base_f10 SSIM 0.8346 → 0.8335, PSNR 23.68 →
23.53 dB, NCC 0.9582 → 0.9568; worst_f230 SSIM 0.8027 → 0.8027, PSNR 25.44 →
25.45 dB, NCC 0.9728 → 0.9729.

How to read that:

- **Outside the belt nothing changed**, to the bit, on every window. With
  `seam_flow` off the two engines are bit-identical everywhere (unit test).
- Inside the belt the engines disagree, and the low PSNR on the dark and
  normal windows needs explaining. On the normal window the median difference
  is 0 levels, the 90th percentile 6, the 99th 362: the mean is carried by
  under 1 % of pixels. They are at the nadir, where the camera's own mount
  sits centimetres from both lenses and no seam can be right; the two engines
  put the join through it at different places, and the projection stretches
  that across the bottom rows. At the horizon the two outputs are
  indistinguishable by eye (checked on crops of the normal window).
- For scale: switching the seam stack off moves the belt by 15.6 / 10.9 / 9.1
  / 17.0 / 11.8 levels on the same windows. The engines differ from each
  other by less than that on every window.
- The application path itself is exact. With the CPU's DIS flow injected into
  the new path the output matches the old to 85.7 dB (Y) and 100.8 dB (UV),
  at most 3 levels, on base_f10; 83.9 and 99.2 dB on the normal window. The
  differences in the table are the flow algorithm, nothing else.
- The honest negatives: against DJI on base_f10 the new default is 0.001 SSIM
  and 0.15 dB lower, and the post-stack mismatch is up to 3 levels higher
  (light). Both follow from the legacy morph direction amplifying LK's larger
  flow; with `seam_morph="corrected"` the new engine has the lowest mismatch
  on all five windows.

That table is five single frames. The seam has since been measured over
consecutive frames, below.

### In motion

Tool: `tools/seam_motion.py` (15 Nov). It renders 60 consecutive frames (two
seconds) of each of the five standing windows at full 8K, plain levelling, on
the Mac (MPS), once per variant:

| Variant | Flow engine | Morph | What it is |
|---|---|---|---|
| `ee1e170` | CPU (DIS) | legacy | production today |
| `new` | GPU (LK) | legacy | this branch's default: the candidate |
| `new_corrected` | GPU (LK) | corrected | the candidate with `seam_morph="corrected"` |
| `cpu_corrected` | CPU (DIS) | corrected | the morph fix on production's engine, to tell the engine from the morph |
| `seam_off` | none | none | the static blend, as a floor |

Measured on every frame, in the seam belt only, split into the part within
60° of the horizon ("mid") and the rest ("polar", the zenith and the nadir
where the mount is):

- **Mismatch after the stack**: mean absolute difference between the two
  lenses along the join once the repair has run, in 10-bit codes. What the
  stack exists to lower.
- **Flicker**: mean |Y[t-1] - 2·Y[t] + Y[t+1]|, in 10-bit codes. A seam that
  jumps from frame to frame raises it; steady motion does not. The footage is
  not stabilised here, so the absolute value is mostly the scene: only the
  difference between variants on the same frames means anything.
- **Sharpness**: variance of the Laplacian. A repair that smears the belt
  lowers it.
- **Against DJI's export**, where one exists (base_f10, worst_f230): SSIM and
  PSNR in the belt, at half resolution and 8 bits, DJI's frame rotated into
  our layout and tone-matched first. A weak instrument (the two pipelines
  differ in colour and sharpening everywhere, SSIM 0.58 to 0.81), usable for
  differences between our variants and for nothing absolute.

Each variant is compared with `ee1e170` frame by frame; a difference is called
"equal" when its mean is within two standard errors. Consecutive frames are
not independent, so that test is generous to small differences: it calls real
some things that are not. Everything is in `ab_out/seam_motion/report.md`
(the tables below are its means) and `metrics.json` (every frame).

Mismatch after the stack (before it, in brackets), 10-bit codes, lower is
better:

| Window | before | `ee1e170` | `new` | `new_corrected` | `cpu_corrected` |
|---|---:|---:|---:|---:|---:|
| base_f10 | (79.81) | 63.88 | 64.71 | **47.00** | 49.52 |
| worst_f230 (tumble) | (54.23) | 54.74 | 55.18 | **40.94** | 42.01 |
| light_0011_f10 | (37.80) | 36.95 | 39.17 | **27.97** | 32.04 |
| dark_0021_f1349 | (87.33) | 93.89 | 94.35 | 63.09 | **62.98** |
| normal_0017_f1229 | (34.99) | 32.25 | 32.97 | **25.41** | 26.25 |

Flicker, 10-bit codes, lower is better, belt mid / belt polar:

| Window | `ee1e170` | `new` | `new_corrected` | `cpu_corrected` | `seam_off` |
|---|---:|---:|---:|---:|---:|
| base_f10 | 75.58 / 37.01 | 75.26 / 34.83 | 74.11 / 36.05 | 74.04 / 35.64 | 71.93 / 27.90 |
| worst_f230 | 95.73 / 36.95 | 95.75 / 36.25 | 96.77 / 35.92 | 96.60 / 34.83 | 94.30 / 29.05 |
| light_0011_f10 | 59.66 / 49.57 | 59.50 / 49.77 | 60.01 / 48.71 | 60.07 / 50.07 | 58.66 / 43.79 |
| dark_0021_f1349 | 208.84 / 203.45 | 208.57 / 205.03 | 209.22 / 201.11 | 209.18 / 202.08 | 204.25 / 189.52 |
| normal_0017_f1229 | 36.30 / 39.21 | 35.96 / 21.29 | 35.80 / 19.80 | 35.97 / 35.11 | 35.02 / 18.91 |

Sharpness, belt mid, higher is better:

| Window | `ee1e170` | `new` | `new_corrected` | `cpu_corrected` | `seam_off` |
|---|---:|---:|---:|---:|---:|
| base_f10 | 951.5 | 949.2 | 927.4 | 929.8 | 887.1 |
| worst_f230 | 2277.7 | 2274.3 | 2233.2 | 2227.0 | 2162.5 |
| light_0011_f10 | 1922.4 | 1918.7 | 1928.3 | 1926.3 | 1854.0 |
| dark_0021_f1349 | 4902.5 | 4893.8 | 4808.6 | 4799.4 | 4498.6 |
| normal_0017_f1229 | 901.3 | 899.7 | 901.8 | 904.0 | 882.6 |

Against DJI's export, belt mid / belt polar, higher is better:

| Window, measure | `ee1e170` | `new` | `new_corrected` | `cpu_corrected` | `seam_off` |
|---|---:|---:|---:|---:|---:|
| base_f10, SSIM | 0.6418 / 0.7968 | 0.6421 / 0.7925 | 0.6397 / 0.7967 | 0.6400 / 0.7964 | 0.6452 / 0.8090 |
| base_f10, PSNR dB | 19.38 / 21.22 | 19.33 / 21.02 | 19.46 / 21.22 | 19.46 / 21.22 | 19.58 / 21.69 |
| worst_f230, SSIM | 0.5829 / 0.7894 | 0.5837 / 0.7841 | 0.5809 / 0.7950 | 0.5815 / 0.7873 | 0.5816 / 0.8112 |
| worst_f230, PSNR dB | 19.41 / 21.97 | 19.41 / 21.56 | 19.41 / 22.32 | 19.40 / 21.87 | 19.48 / 23.70 |

DJI's own flicker in the belt relative to the rest of its frame, on the same
frames: 1.070 on base_f10 and 0.981 on worst_f230. Ours: `ee1e170` 1.106 and
0.981, `new` 1.102 and 0.981, `new_corrected` 1.084 and 0.991, `seam_off`
1.053 and 0.968.

**The candidate (`new`) against production (`ee1e170`), plainly:**

| Window | Mismatch after the stack | Flicker, mid | Flicker, polar | Sharpness | Against DJI |
|---|---|---|---|---|---|
| base_f10 | **worse**, +0.84 codes (1.3 %) | equal | better, -2.2 | equal | mid: SSIM equal, PSNR -0.05 dB worse; polar: **worse**, -0.004 SSIM, -0.20 dB |
| worst_f230 | **worse**, +0.44 (0.8 %) | equal | equal | worse, -0.15 % | mid: SSIM +0.0008 better, PSNR equal; polar: **worse**, -0.005 SSIM, -0.41 dB |
| light_0011_f10 | **worse**, +2.22 (6.0 %) | better, -0.15 | equal | worse, -0.19 % | no export |
| dark_0021_f1349 | **worse**, +0.46 (0.5 %) | better, -0.27 | equal | equal | no export |
| normal_0017_f1229 | **worse**, +0.72 (2.2 %) | equal | better, -17.9 (39.2 → 21.3) | worse, -0.18 % | no export |

So the candidate is **not equal everywhere**. It is as steady as production
or steadier on every window, and much steadier at the poles of the normal
window, where production's CPU flow adds 20 codes of flicker to the static
blend and the GPU flow adds 2. It is as sharp to within 0.2 %. But it leaves
slightly more mismatch across the join on all five windows (0.4 to 2.2 codes,
0.5 to 6 %, on 70 to 97 % of frames), and near the poles it sits slightly
further from DJI's export on both windows that have one. Those are small, they
are in the direction of "worse", and whether they can be seen is Josh's call
from the panels: the numbers do not say the candidate is free.

The cause is known and is the same one the stills showed: the legacy morph
moves each lens away from the other, so a larger flow (LK finds more than DIS
on these scenes) leaves a larger mismatch. With the morph corrected the order
reverses, on the same engine.

**The corrected morph (`new_corrected`) against production, plainly:**

| Window | Mismatch after the stack | Flicker, mid | Flicker, polar | Sharpness | Against DJI |
|---|---|---|---|---|---|
| base_f10 | **better**, -16.9 codes (26 %) | better, -1.47 | equal | **worse**, -2.5 % | mid: SSIM -0.002 worse, PSNR equal; polar: equal |
| worst_f230 | **better**, -13.8 (25 %) | **worse**, +1.05 (1.1 %) | equal | **worse**, -2.0 % | mid: SSIM -0.002 worse, PSNR equal; polar: better, +0.006 SSIM, +0.35 dB |
| light_0011_f10 | **better**, -9.0 (24 %) | **worse**, +0.35 (0.6 %) | equal | better, +0.3 % | no export |
| dark_0021_f1349 | **better**, -30.8 (33 %) | **worse**, +0.38 (0.2 %) | better, -2.3 | **worse**, -1.9 % | no export |
| normal_0017_f1229 | **better**, -6.8 (21 %) | better, -0.49 | better, -19.4 | equal | no export |

The corrected morph lowers the mismatch on every one of the 300 frames, by a
fifth to a third. It pays for that with about 2 % of belt sharpness on three
windows and a little more flicker at mid latitudes on the three stress
windows (light, dark, tumble), and it is no closer to DJI at mid latitudes.
It is a different look, not a free win, which is why it stays opt-in and why
the choice is Josh's. `cpu_corrected` moves the same way as `new_corrected`
on mismatch, mid-latitude flicker and sharpness on every window, so those
differences are the morph, not the engine. The steadier poles on the normal
window are the engine: the CPU flow flickers there with either morph (39.2
legacy, 35.1 corrected, against 18.9 for the static blend).

Two things the floor says. The static blend (`seam_off`) has the least
flicker and is the closest to DJI on most of the DJI measures, and it is 2 to
8 % softer in the belt and leaves the whole mismatch in place; the repair
buys sharpness and alignment with a few codes of flicker (mid +0.8 to +5.0,
polar +0.9 to +20, depending on window and variant). And on the dark and
tumble windows the legacy morph leaves the mismatch where it found it or
worse (dark 87.3 → 93.9, tumble 54.2 → 54.7), on either engine: on that
footage only the corrected morph improves the join.

To look, not read: `ab_out/seam_motion/panel_<window>.mp4` (gitignored), one
per window. Three columns, `ee1e170` | `new` | `new_corrected`, two rows (the
left and the right seam), 640 × 540 crops at 1:1 pixels, 60 frames at the
clip's rate. Longer ones (150 frames, five seconds) for the three stress
windows are in `ab_out/seam_motion_long/`, with their own report. Over those
150 frames the verdicts are the same: `new` against `ee1e170`, mismatch +0.32
(tumble), +0.75 (light), +0.38 (dark) codes worse, flicker equal on all
three, sharpness equal on two and 0.2 % lower on light; `new_corrected`,
mismatch -12.5, -9.9, -30.4 better, mid-latitude flicker +1.09, +0.16, +0.38
worse, polar flicker equal (tumble) or better (light, dark), sharpness
-2.2 % (tumble) and -2.3 % (dark), equal on light.

What this does not settle:

- It ran on the Mac. The engine is the same code on the card, but MPS is not
  bit-deterministic and the card's output has not been compared with the
  Mac's; the next card run's outputs, kept with `--keep-only new
  new_corrected`, are the card's own.
- Plain levelling, not `rocksteady_horizon`. With stabilisation the seam
  moves across the output, so a residual that sits still here sweeps there.
  The card's kept outputs are at production settings.
- Two seconds a window, five windows, four clips.
- No measure here is a person's eye. A 1 % change in flicker or 2 % in
  Laplacian variance may be invisible or may be the thing Josh notices.

## On the V100 so far

The harness has been run on the card four times, by the offcuts bench Job
(14 November). The first two did not finish, and each found a fault that the
Mac could not show; the third and fourth ran clean, and their figures are at
the end of this section.

**Run 1** stopped in the preflight, on a PyAV call that had only ever been
stubbed in the tests. Fixed in `98119d9`; the preflight has passed since.

**Run 2** (14 November, at `3dd556c`, 450 frames a variant). The preflight
passed: NVDEC into device memory, torch 2.14.1+cu126, an 8K 10-bit
`hevc_nvenc` session. Then:

| variant | profile mode | result |
|---|---|---|
| `new_sync` | sync | **13.57 fps, 73.7 ms per frame** (84 s in all) |
| `baseline_sync` | sync | **4.32 fps, 231.6 ms per frame** (155 s in all) |
| `baseline`, `new`, `new_seam_off`, `ref_static`, `new_dp16` | events | hung; killed at the 1800 s limit |

Those two lines were all run 2 measured, and they come
from the Job's log: the per-stage tables were lost with the run. They are
sync-mode figures, so the card was made to wait around every stage; the
pipeline's own speed is not known yet. What they do show is the seam work
leaving the stitch thread on the real card: 231.6 → 73.7 ms per frame, 3.1
times, against a predicted 222 → about 83. The baseline's 4.32 fps in sync
mode sits beside production's 4.5 fps, as expected of a path that already
waited for the card five times a frame.

**Why the other five hung.** Every variant that hung had the profile in
events mode; both that ran had it in sync mode; production at `ee1e170`, with
no profile, does not hang. The cause, in two parts:

1. *The profile raised into the conversion.* In events mode on CUDA the
   profile marks the stream with `torch.cuda.Event`s and reads them later. At
   the end of the warm-up (frame 30) it read every pending event at once,
   including the frame the card had not finished. `elapsed_time` on such an
   event does not wait: it raises (`CUDA error: device not ready`). Sync mode
   records no events, and the Mac never takes the CUDA branch, which is why
   neither showed it. Reproduced off the card with a stand-in `torch.cuda`
   whose events complete late (`tests/test_profile.py`, `TestCudaEvents`:
   fails at `3dd556c` with exactly that error).
2. *A conversion that raised cleaned nothing up.* The exception left
   `convert()` with the decode threads, the frame builder and the three
   encoder threads alive, blocked on their queues and holding NVDEC, the NVENC
   sessions and their frames. The process then never exited. Where exactly it
   stuck (the interpreter's shutdown, or a driver call under it) is **not
   known**: the harness of that run threw the child's log away. The harness
   now keeps it, with every thread's stack.

**What was done** (commits `d0a3672` to the head of the branch):

- *The profile cannot take a conversion down.* An event is read only once
  `query()` says the card has passed it; nothing is forced at the warm-up; a
  frame's events are settled when the whole frame is. If the card falls more
  than 120 frames behind the profile, or anything in the profile raises, the
  GPU timeline is switched off and the fault is recorded in the report
  (`faults`); every entry point of the profile that the pipeline calls
  catches its own exceptions. The conversion carries on either way.
- *A conversion that raises gives everything back, then re-raises.*
  `convert()` stops the decode threads, the builder, the encoder sessions and
  the muxer (each waits on its queue in 0.25 s steps and checks an abort
  flag), joins them (30 s at most, and says which are stuck if any are),
  closes the source and the output, resets the cached stitcher's download
  slots, and drops the traceback's hold on the encoder contexts and frames.
  This matters more in the osv worker than in the harness: one process
  converts file after file, and before this a failed file left its threads on
  the card and its download slots taken, so the *next* file waited forever.
- *The harness keeps its evidence*; see "Reproducing".

Measured on the Mac (MPS, pipelined, 3840×1920): an exception raised at frame
45 came out of `convert()` 0.26 s later with none of the converter's threads
left, no PyAV container, context or frame alive even before a garbage
collection, and the same conversion then ran to the end in the same process
(90 frames). Throughput is unchanged by the abort checks: 6.26 and 6.89 fps
against 6.31 and 6.83 at `3dd556c` (8K, 150 frames, two runs each).

**Run 3** (at `5be3c41`, three variants) was the first clean one: `baseline`
4.30 fps, `new` 18.45 fps, and `new_fault` proved the clean-up on the card: the
injected exception came out of `convert()` in 0.519 s with none of the
converter's threads and no NVENC session left, and the same conversion then
ran in the same process at 18.80 fps.

**Run 4** (at `5be3c41`, source digest `b0374ee0cb2a`, all 11 variants, none
failed, 995 s). The clip is 29.97 fps, 450 frames from frame 0, at production
settings except where the variant says otherwise; fps is steady state (30
warm-up frames left out); utilisation is NVML's over the whole process, set-up
included, so it understates the steady state (the harness now reports the
steady state separately).

| variant | fps | ms/frame | CPU cores | card peak MiB | SM % mean / max | NVDEC % mean / max |
|---|---:|---:|---:|---:|---:|---:|
| `baseline` (the `ee1e170` path) | 4.44 | 225.2 | 1.89 | 11088 | 14 / 54 | 7 / 90 |
| **`new`** | **18.57** | **53.8** | 3.85 | 10416 | 20 / 74 | 15 / 63 |
| `new_seam_off` | 31.11 | 32.1 | 5.12 | 10362 | 16 / 92 | 18 / 100 |
| `ref_static` (plain, two-pass, seam off: the layout of August) | 31.84 | 31.4 | 5.32 | 9118 | 14 / 85 | 17 / 100 |
| `new_sync` (sync profile; fps not comparable) | 13.18 | 75.9 | 2.67 | 10190 | 19 / 60 | 11 / 41 |
| `baseline_sync` (sync profile; fps not comparable) | 4.30 | 232.7 | 1.78 | 10996 | 15 / 31 | 7 / 54 |
| `new_fault` (after the injected fault) | 18.84 | 53.1 | 3.94 | 11336 | 19 / 73 | 14 / 59 |
| `new_corrected` (`seam_morph="corrected"`) | 18.65 | 53.6 | 3.75 | 10416 | 19 / 72 | 14 / 60 |
| `new_dp16` (seam path in blocks of 16, not 64) | 16.37 | 61.1 | 3.54 | 10070 | 17 / 54 | 14 / 98 |
| `new_p010` (decode to system memory) | 18.43 | 54.3 | 5.14 | 9556 | 23 / 87 | 14 / 61 |
| `new_enc1` (one NVENC session) | 19.84 | 50.4 | 3.93 | 7862 | 20 / 70 | 15 / 56 |

The stitch thread, per frame, `baseline` → `new`: `main.stitch` 222.3 → 50.0 ms
of wall time (180.8 → 36.6 ms of it CPU time on that thread). Its seam stages
(wall): `st.seam_est` 75.2 → 24.1, `st.seam_dp` 108.1 → 18.0, `st.seam_warp`
23.8 → 0.2, `st.seam_fields` 4.6 → 1.2.

What run 4 settled:

- **The seam repair moved to the card is 4.2 times faster end to end**, in the
  lease, with the clean-up proven. Predictions 1 to 5 of "Not verified without
  the V100" are now measurements.
- **The ceiling is higher than this document said.** `ref_static`, the layout
  that measured 28 fps in August, runs at 31.8 fps, and `new_seam_off` at 31.1:
  production's single-pass sampler and the rocksteady levelling cost 0.7 ms a
  frame over the August layout. At that speed NVDEC utilisation peaks at
  100 %, each decode thread spends 25.7 of its 32.1 ms a frame inside the
  decoder, and the stitch thread waits for frames 20.3 ms a frame.
- **`seam_morph="corrected"` costs nothing**: 18.65 against 18.57 fps.
- **`SEAM_DP_BLOCK_CUDA = 64` stays.** Blocks of 16 are slower on the card
  (16.37 fps), not faster: more launches, on a host where launches are the
  cost.
- **Decoding to system memory is no faster** (18.43 fps) and costs 1.3 more
  CPU cores. `decode="cuda"` stays.
- **One NVENC session is faster than three while the stitch is the limiter**
  (19.84 against 18.57 fps, 2,554 MiB less of the card, 2,790 MiB less host
  memory), but one session takes 36.6 ms a frame: it would cap the pipeline at
  27 fps. Three stay the default; two are a candidate ("Real time").
- PyAV's fourth, idle NVENC session (item 10 of "Not verified") is real: NVML
  saw four sessions open in every three-session variant, one in `new_enc1`.

## Real time

Josh, 15 November: "don't lose quality and get it to run realtime or better."
Nothing in this section has run on the card. It is the diagnosis from run 4,
the candidates that follow from it, and the benchmark variants that will
measure them in one run.

### The target

Every `.OSV` on hand is **29.97 fps** (30000/1001): the clip the card runs,
the sample clips, and every clip the five test windows come from. Real time
is therefore **33.4 ms per frame**, steady state, on the V100, at production
settings (`rocksteady_horizon`, 7680×3840, 10-bit, `single_pass`,
`hevc_nvenc`), inside the 12,000 MiB lease. The harness now reads the clip's
rate and reports every variant against it. A clip recorded at a higher rate
at the same lens resolution would be beyond this card's decoder whatever the
stitch did (below).

### What the pipeline waits on

Per frame, per thread, from run 4's tables (`wall` − `cpu` is time blocked):

| thread | `new` (53.8 ms a frame) | `new_seam_off` (32.1 ms a frame) |
|---|---|---|
| decode × 2 | 20.8 ms each in the decoder, **29.2 ms each waiting for the stitch** | **25.7 ms each in the decoder**, 3.1 cloning, 0.05 waiting |
| stitch | **50.0 ms stitching, 36.6 of it CPU time**; waiting for frames 0.02 | 7.4 ms stitching, **20.3 waiting for frames** |
| frame builder | 19.4 waiting for the download, 9.8 copying, 20.4 idle | 11.1 waiting for the download, 13.6 copying, 0.7 idle |
| encoder × 3 | 44.2 ms a frame between them, 138.8 idle | 54.0 ms a frame between them, 47.0 idle |
| the card (NVML) | SM busy about 47 % of the time (estimate, below) | NVDEC peaks at 100 % |

Two different things set the pace:

1. **With the seam repair off, the decoder.** The card has one NVDEC engine
   and two 3840×3840 10-bit streams at 70 Mbit/s each. Both decode threads sit
   inside the decoder for 80 % of every frame and nothing waits for anything
   else. That is **31.1 fps (31.8 in the August layout): 4 to 6 % above real
   time**, and it is the ceiling of this card whatever the stitch does. Whether
   it is the engine itself or the way the converter drives it is what the
   `probe_decode` variant measures (both streams decoded exactly as
   `convert()` decodes them, and dropped).
2. **With the seam repair on, one Python thread.** The stitch thread is busy
   50.0 ms a frame and never waits for a frame. 36.6 ms of that is CPU time,
   against 4.9 ms with the seam off: **31.7 ms a frame goes on launching the
   seam stack's roughly 730 small kernels, about 43 µs each** on this host
   (Ivy Bridge, eager PyTorch). The other 13.4 ms the thread is
   blocked; on what (the interpreter lock, held in turn by the seven other
   threads, or the driver) the profile does not say.

The card is not what the frame waits for. NVML's SM utilisation averaged 20 %
over the whole `new` process and 16 % over `new_seam_off`, set-up included.
Taking the set-up (39 s of each) as idle, that is about 47 % and 52 % in the
steady state, or about 25 and 17 ms of kernel time a frame: so **the seam
stack's arithmetic is of the order of 8 ms a frame on the card, and the whole
frame's about 25 ms, inside the 33.4 ms budget**. These three figures are
estimates (the set-up was not idle, so they are upper bounds on the busy
share, and "busy" is NVML's any-kernel-running, not load). Sync mode cannot
give the figure either: there a stage's "GPU" time includes the time to launch
it, which is why `new_sync` shows 42.8 ms for the estimator and the path. The
harness now samples NVML against the frame counter and reports the steady
state on its own, and `new_compile_sync` measures the fused kernels directly.

So real time needs three things at once: the seam's launches off the critical
path, the seam's kernels not slowing the decoder or the sampler they share
the card with, and the decoder's own 4 to 6 % of headroom. The first is what
the candidates below do. The second and third are what the card has to say.

### The candidates

Both are options of `convert()` and `GpuStitcher`, **off by default**; with
them off the code path is the one run 4 measured.

**`seam_threads=N`: the seam stack runs ahead, on worker threads.** The seam
stack reads nothing but the frame's two luma planes and the stitcher's
statics, keeps no state from frame to frame, and never waits for the card. So
a frame's stack can be launched as soon as the frame is decoded, on one of
`N` worker threads (`osv-seam`), while the stitch thread samples and blends
the frame `N` places earlier and then only writes the finished band into its
maps. Per frame it is the same kernels on the same values in the same order:
**the output is bit-identical** to `seam_threads=0`. Tested on the CPU device,
which is deterministic, plane for plane over consecutive frames
(`tests/test_seam_ahead.py`), and the harness's `check_threads` proves it on
the card. A failed conversion stops the workers with the rest (no `osv-*`
thread may outlive a conversion; tested). Each frame in flight keeps its
split planes on the card, so the card's peak rises with `N`: the "card peak"
column says by how much. Expected (estimates): one worker makes the seam
thread the limiter at about 43 ms, about 23 fps; with two or three the seam
is off the critical path and the pipeline goes to the decoder's ceiling **if
kernel launches scale across threads**. PyTorch releases the interpreter lock
inside each launch but not around it, and how much of the 43 µs is which is
not known: that is what `new_t1`, `new_t2` and `new_t3` measure. On the Mac
the option runs end to end through `convert()` and changes nothing in speed,
as expected there (MPS has one command queue and is bound by the GPU).

**`seam_compile=True`: the estimator and the seam path as two compiled
graphs.** `torch.compile` fuses the stack's small element-wise kernels: about
50 launches a frame where the eager stack needs about 550. The first call of
each is made eagerly, so the engine's lazy caches are filled before the trace
(otherwise the trace walks into numpy and recompiles as they fill); where the
graphs cannot be compiled or a compiled call fails, the stitcher says so
once, records it (`seam_compile_error`, in the profile and the report) and
runs the eager kernels from then on. **Not bit-identical:** fused kernels
contract multiply-adds and round differently. Measured on the Mac (CPU
device, one frame): the flow differs by at most 0.0007 px (of up to 60), the
blend weights by at most 8·10⁻⁷; `check_compile` reports the output's
difference on the card, code for code, beside the card's own run-to-run
floor. It is opt-in for that reason and stays so unless the check comes back
at the floor. Compiling costs set-up time (6 s and 12 s for the two graphs on
the Mac; unknown on the card's host, so the harness gives a compiling variant
600 s more on both of its limits). Expected (estimate): the seam's host cost
falls from 31.7 ms to a few, and the frame to the ceiling without any worker
thread, if the fused kernels are as cheap on the card as the ones they
replace.

The two combine (`new_compile_t2`).

**Two NVENC sessions instead of three** (`enc_sessions=2`, an existing
option; the default stays three). One session was faster than three in run 4
and gave back 2.5 GB of the card, but takes 36.6 ms a frame and would cap the
pipeline at 27 fps. Two give back about 1.3 GB (worth having if worker
threads raise the peak) and have 67 ms of encoder time a frame at real time
against the 44 to 54 ms a frame the three used: `new_enc2`,
`new_seam_off_enc2` and the two combined variants say whether that holds at
the ceiling. The encoder's settings and bitrate are the same in every case.

**Nothing here touches the output's settings.** Resolution, bit depth,
bitrate and encoder settings, and the seam repair's coverage are the same in
every candidate. The quality rule for a candidate is: bit-identical to what
it replaces (`seam_threads`, two sessions' frames into the same encoder
settings), or measured (`seam_compile`, by `check_compile`).

### What the next card run decides

All on one commit; `tools/v100_bench.py` has 26 variants now and a run names
the ones it wants. The 19 for this question:

| variant | what it should show |
|---|---|
| `new`, `new_seam_off`, `new_corrected` | the same-run references (run 4: 18.6, 31.1, 18.7 fps), now with the estimator's four parts as their own stages (`st.est_photo`, `st.est_lk`, `st.est_gate`, `st.est_up`) and the steady-state NVML figures |
| `new_sync` | card time per stage, the estimator's parts included |
| `probe_decode` | the decoder's ceiling with nothing else on the card: if well above 31 fps, the stitch and the encoders are taking decode capacity and there is more headroom to find; if about 31, the engine is the wall |
| `new_t1`, `new_t2`, `new_t3` | whether launches scale across threads: about 23 fps for one worker; **30 fps or more for two or three is real time with bit-identical output** |
| `check_threads` | must be zero differences beyond the card's own floor, or the variant fails |
| `new_compile`, `new_compile_sync` | the fused seam: fps, the compile's set-up time on this host, and its true card time per stage |
| `check_compile` | how far the compiled band is from the eager one, code for code |
| `new_compile_t2` | both together |
| `new_enc2`, `new_seam_off_enc2`, `new_t2_enc2`, `new_compile_t2_enc2` | whether two sessions keep up at the ceiling, and the memory they give back |
| `new_blur_matrix`, `check_blur` | a side question: the estimator's wide blurs as matrix products instead of cuDNN convolutions (a harness switch, not an option) |

    python tools/v100_bench.py CLIP.OSV --report REPORT.md \
        --variants new new_sync new_seam_off new_corrected probe_decode \
                   new_t1 new_t2 new_t3 check_threads \
                   new_compile new_compile_sync new_compile_t2 check_compile \
                   new_enc2 new_seam_off_enc2 new_t2_enc2 new_compile_t2_enc2 \
                   new_blur_matrix check_blur \
        --keep-only new new_corrected

`--keep-only` keeps those two converted files and removes the rest as usual:
the same clip, frames and encoder with the legacy and the corrected morph,
for Josh to judge the two looks in motion at production settings.

Reading the result: if `new_t2` or `new_t3` is at 30 fps or more with
`check_threads` clean and the card inside the lease, real time is reached
with no change to any pixel, and `seam_threads` can become the default on
CUDA. If only the compiled variants get there, the trade is
`check_compile`'s numbers, and it is Josh's call. If nothing gets within the
decoder's 4 to 6 %, the next step is not in the stitch: see "Next steps".

### What the harness gained for this

- **Probes** (`probe_decode`): a variant that is not a conversion. It decodes
  both streams through the converter's own decode path for the same frames
  and reports frames per second, the decode threads' stages and NVML.
- **Checks** (`check_threads`, `check_compile`, `check_blur`): 12 frames
  spread over the run, stitched by the default engine and by the variant's,
  compared code for code in 10-bit (how many codes differ, the largest
  difference, where: in the belt or outside). Each frame is also stitched a
  second time by the default engine, which gives the device's own run-to-run
  floor. That floor is zero on the CPU device and **not zero on MPS** (the
  same stitcher on the same frame twice differs by one code in about 500 of
  88 million luma values, anywhere in the frame), so a check that must match
  is judged against the floor, and the report prints both. What the floor is
  on CUDA is one of the things the run will say.
- **Steady state**: every NVML sample is stamped with the frame counter, and
  the report has a second table for the measured frames only (utilisation,
  memory), beside the whole-process one.
- **The estimator's parts** as stages when the profile is on, so the next
  table says which part of `st.seam_est` the time is in.
- `--keep-only` (above); the clip's frame rate in the report, and every
  variant's fps against it.

### Tried, and not the way

- **Smaller seam-path blocks** (`dp_block=16`): slower on the card (16.4
  against 18.6 fps). Fewer, larger launches are what this host wants.
- **Decoding to system memory** (`new_p010`): no faster, 1.3 more cores.
- **One NVENC session**: faster while the stitch is the limiter, a 27 fps cap
  once it is not.
- **Predicting the card from the Mac.** The M3 calibration was out by a
  factor of three on the full-frame kernels and by a factor of two the other
  way on the launches ("Predicted V100 speed"). MPS is also bound by the GPU
  where the V100 is bound by the host, so neither candidate shows any gain on
  the Mac (`seam_threads=2`: 90 frames through `convert()`, same speed) and
  none was expected. The Mac proves correctness here, not speed.
- **Comparing MPS outputs for exact equality.** They are not exactly
  repeatable (above); the first local run of `check_threads` "failed" on
  880 codes that the default engine also changes against itself. Hence the
  floor.

## Tests

`python -m unittest discover -s tests`: 227 tests, 5 skipped (one CUDA only,
three that need `nvidia-ml-py`, which the Mac's environment doesn't have, and
the compiled-seam comparison, which takes a C++ compiler and half a minute and
runs with `OSV_TEST_COMPILE=1`), on torch-CPU and MPS. New: `tests/test_profile.py` (22, with the late CUDA events
of run 2), `tests/test_pipeline_failure.py` (22: every thread layout of the
encode side run on real libav encoders and failed at each stage, the decode
threads, the undo order of a failed `convert()`), `tests/test_seam_gpu.py`
(13: blur, photometric offsets against numpy, seam-path optimality at block
sizes 2, 16 and 64, gate and path against the CPU code, flow recovery), `tests/test_seam_engine.py`
(13: options, seam-off bit-identity, band restore, application against the CPU
path, morph direction, rotation invariance), `tests/test_v100_bench.py` (74:
the harness's own functions against the real package, real PyAV frames and a
real hardware encoder session, real child processes, among them children that
hang and a benchmark that is stopped and killed while one does,
`nvidia-ml-py`'s names and types when it is importable, and now the checks
with their floor, the steady-state figures, the clip's rate and `--keep-only`),
`tests/test_seam_ahead.py` (15: `seam_threads` bit-identical to the in-line
stitch on the deterministic CPU device, in-line and ahead frames mixed, a
worker's error reaching the stitch thread, the threads ending; the look-ahead's
order and its tail; `seam_compile` off by default, falling back for good where
it cannot compile or a compiled call fails, and matching eager to rounding;
the estimator timed in parts being the same computation) and
`tests/test_seam_motion.py` (15: the motion tool's belt, flicker, tone match,
SSIM, summaries, report and panel, on synthetic frames).

## Reproducing

All from the repository root, with the project's virtual environment.

    # tests
    python -m unittest discover -s tests

    # a conversion at production settings; the two log lines appear at the end
    python - <<'EOF'
    import logging; logging.basicConfig(level=logging.INFO)
    from dji_osv_converter.video import convert
    convert("CLIP.OSV", "out.mp4", levelling="rocksteady_horizon", single_pass=True,
            seam_flow="auto", count=100,
            seam_engine="cpu")        # the ee1e170 path; drop this line for the new default
    EOF
    # add profile="sync" for the per-stage GPU times of the tables above

    # quality A/B and the viewer (five windows × five variants at 8K)
    python tools/ab_compare.py --set perf --out ab_out/perf_ab
    open ab_out/perf_ab/index.html

    # the seam in motion: 60 frames a window, five variants, the measures and
    # one side-by-side panel video a window (about 25 minutes on the M3)
    python tools/seam_motion.py --out ab_out/seam_motion
    open ab_out/seam_motion/report.md ab_out/seam_motion/panel_worst_f230.mp4

    # on the V100 (inside the converter's image, holding the GPU lease)
    python tools/v100_bench.py /path/to/CLIP.OSV --report /path/to/v100_report.md
    # every variant, all 26 (about three quarters of an hour of card time; run 4
    # took 90 s a variant). A run that wants an answer names its variants: the
    # list for the real-time question is under "What the next card run decides".
    python tools/v100_bench.py /path/to/CLIP.OSV --report /path/to/v100_report.md --all
    # which source a copy of the harness is (the report prints the same digest)
    python tools/v100_bench.py --code-id

`v100_bench.py` runs 450 frames per variant, each variant in its own process,
and writes its converted files to a new temporary folder (or `--out-dir`),
removing each one when its variant ends unless `--keep` is given, or the
variant is named in `--keep-only`.

Before the first variant it makes every preflight check and, if any fail,
stops with all of them named in one message: the clip, NVML and the card index,
the report and output folders and their free space, the package's names and
`convert()`'s arguments for the chosen variants, NVDEC on the clip, CUDA, a
kernel on the card, an 8K 10-bit frame built the way the converter builds
them, and that frame through an `hevc_nvenc` session set up as the converter
sets its own up.

A variant fails if its profile shows any other device, decoder or encoder, or
a setting other than the one the variant asked for; if a harness switch
(`new_p010`'s decode format, `new_dp16`'s block size) was never reached by the
conversion; if NVML gave no sample, or NVDEC or NVENC utilisation never left
zero; if the conversion left one of its own threads running; or if it is
stuck: still running after `--timeout` seconds (default 600; the two variants
that ran on the card took 84 s and 155 s), no first frame after 300 s, or no
progress for `--stall` seconds (default 120) after that. A stuck variant is
killed, so a hang cannot hold the card, but not before its stacks are taken.

`new_fault` (with `--all`) tests the clean-up on the card: it raises an
exception inside a conversion at frame 45, requires `convert()` to raise it
within 10 s with none of its threads left, then watches NVML for 2 s (and for
2 s more after a garbage collection) for encoder sessions and memory the
failed run still holds, and then runs the same conversion again in the same
process. Its fps is that second conversion's.

What a run leaves behind, whatever happens to it:

- each child's whole log, written as it runs, in `<report name>_logs/` beside
  the report;
- for a stuck variant, in that log: the kernel's view of every native thread
  (state, and the kernel function it sleeps in, where `/proc` gives it), then
  every Python thread's stack from `faulthandler`;
- on the benchmark's own output: the end of the log of every failed variant,
  and one `v100_bench-result: {json}` line per variant with its whole profile;
- the report, rewritten after every variant and marked with how far the run
  got. Asked to stop (SIGTERM), the benchmark takes the running child's
  stacks first and marks the report "stopped".

## Not verified without the V100

**Settled by runs 3 and 4** (the list this section used to be): the device
seam engine on CUDA, sm_70 and cu126; every timing, with the prediction wrong
in both directions ("Predicted V100 speed"); the peak, 10,416 MiB; the seam
path's block size (64 stays); that nothing in the frame synchronises the
stream (`st.level_grid` 0.63 ms of wall for 0.53 of CPU); the harness's own
card paths, `new_p010` and `new_dp16` included; the fixes for run 2, with
`new_fault` showing a failed conversion give back its threads and NVENC
sessions and the next one run in the same process; and PyAV's fourth, idle
NVENC session, which is real. Seam stability in motion has been measured on
the Mac ("In motion"). Where the children of run 2 stuck after their
exception was never found, and nothing has hung since.

**Still open, all of it in "Real time":**

1. **`seam_threads` on CUDA**: whether kernel launches scale across Python
   threads on this host (the whole case for it), the card's peak with frames
   in flight, and bit-identity on the card (`check_threads`). Off the card it
   is proven bit-identical on the CPU device and runs end to end on MPS.
2. **`seam_compile` on CUDA**: that the two graphs compile for sm_70 under
   cu126 on this host at all (the level grid's compiled kernel does, so the
   toolchain is there), how long that takes, what the fused kernels cost on
   the card, and how far their output is from the eager engine's
   (`check_compile`). Off the card: compiled and compared on the CPU device
   only.
3. **Whether the card's outputs repeat exactly** from run to run. MPS's do
   not. If CUDA's do not either, "bit-identical" for `seam_threads` means
   "within the same floor as two runs of the default engine", and the check
   reports it that way.
4. **The decoder's ceiling by itself** (`probe_decode`), and with it whether
   4 to 6 % is all the headroom there is.
5. **Two NVENC sessions at the ceiling.**
6. The harness's probe and check paths on the card. Off it they were run for
   real on a local clip (MPS, VideoToolbox), and through the whole harness
   with stand-ins in the tests.
7. Every expected figure in "Real time". They are estimates from run 4's
   tables, not measurements.

## Next steps, in order of expected gain

1. **Run the 19 variants** of "What the next card run decides", keeping the
   `new` and `new_corrected` files for Josh. Everything below depends on it.
2. If `new_t2` or `new_t3` reaches 30 fps with `check_threads` clean:
   `seam_threads` becomes the default on CUDA (same pixels, so no look to
   judge), and offcuts' pin can move once Josh has chosen the morph.
3. If launches do not scale across threads and the compiled seam is not
   acceptable or not fast enough: cut the launch count in the eager code.
   The next table's `st.est_*` stages say which part of the estimator to
   start with; the Lucas-Kanade iterations and the path's block loop are
   where most of the 550 launches are.
4. **More headroom than the decoder's 4 to 6 % needs decode capacity, not
   stitch work.** The card has one NVDEC engine for two 3840×3840 streams.
   The options are a second engine (the T10 when it is in, or one lens
   decoded on another card and copied across), which is a hardware and
   lease question for Josh, not something this branch can do. If
   `probe_decode` comes back well above 31 fps the picture changes: then the
   decoder is being slowed by what shares the card with it, and that can be
   worked on.
5. The sampler (17 ms of card time a frame) and fusing blend and pack matter
   only if the card itself becomes the limiter, which run 4 says it is not.
