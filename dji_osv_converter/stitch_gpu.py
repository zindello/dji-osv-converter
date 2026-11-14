"""GPU stitch - the whole pipeline resident on the device (PyTorch).

``stitcher.py`` is the CPU reference; this runs warp -> exposure -> linear
blend -> levelling entirely on the GPU, so the only CPU<->GPU transfers are one
fisheye pair up and one panorama down per frame. ``grid_sample`` is the remap
(warp and the levelling rotation); everything else is elementwise / conv tensor
ops. Output matches the CPU path to bilinear/rounding.

Backend-agnostic: uses CUDA (NVIDIA) when present, else Apple MPS (Metal), else
falls back to CPU tensors. The stitch math is identical on all three - only the
device changes. Construct only when ``available()`` is true.
"""

from __future__ import annotations

import numpy as np

try:
    import torch
    import torch.nn.functional as F
except Exception:                       # torch not installed
    torch = None
    F = None

from .calibration import CameraMap
from .stitcher import seam_weights
from .orientation import directions
from . import profile as _profile


def pick_device(prefer: str | None = None) -> str | None:
    """Best available torch device name: 'cuda' > 'mps' > None (torch absent)."""
    if torch is None:
        return None
    if prefer and prefer != "auto":
        return prefer
    if torch.cuda.is_available():
        return "cuda"
    if getattr(torch.backends, "mps", None) and torch.backends.mps.is_available():
        return "mps"
    return "cpu"


def default_seam_engine(device) -> str:
    """Where the seam stack runs by default on ``device`` ("gpu" or "cpu").

    On a GPU the device engine wins by removing the per-frame host syncs
    and the host work between them; on the torch CPU device there is no
    queue to keep busy and OpenCV's DIS is the faster flow.
    """
    return "cpu" if torch.device(device).type == "cpu" else "gpu"


def available(prefer: str | None = None) -> bool:
    dev = pick_device(prefer)
    return dev is not None and dev != "cpu"


def _sync(device) -> None:
    if device.type == "cuda":
        torch.cuda.synchronize()
    elif device.type == "mps":
        torch.mps.synchronize()


class _PinnedSlot:
    """One pinned staging buffer for a p010 fisheye (Y + interleaved UV).

    ``Y``/``UV`` are numpy views the decode worker fills; ``event`` fences
    reuse (recorded after the slot's H2D copy is queued, waited by alloc).
    """

    def __init__(self, fh: int, fw: int):
        self.tY = torch.empty((fh, fw), dtype=torch.uint16).pin_memory()
        self.tUV = torch.empty((fh // 2, fw), dtype=torch.uint16).pin_memory()
        self.Y, self.UV = self.tY.numpy(), self.tUV.numpy()
        self.event = None


class PinnedInputPool:
    """Round-robin ring of pinned fisheye slots handed to the decode workers.

    The staging copy (decoded plane -> pinned) runs on the decode threads,
    which have headroom; the stitch thread then uploads with a true async
    copy on a side stream instead of a ~9 ms/plane pageable transfer. The
    ring is sized past the deepest queue chain so alloc() rarely waits.
    """

    def __init__(self, fh: int, fw: int, slots: int | None = None):
        from .constants import PINNED_INPUT_SLOTS
        slots = PINNED_INPUT_SLOTS if slots is None else slots
        import threading
        self._slots = [_PinnedSlot(fh, fw) for _ in range(slots)]
        self._i = 0
        self._lock = threading.Lock()

    def alloc(self) -> _PinnedSlot:
        with self._lock:
            slot = self._slots[self._i]
            self._i = (self._i + 1) % len(self._slots)
        if slot.event is not None:
            slot.event.synchronize()      # previous upload finished; reusable
            slot.event = None
        return slot


class _AsyncPlanes:
    """In-flight stitched frame: its D2H copy is running on a side stream.

    ``planes()`` blocks until the copy completes and returns (Y, UV) uint16
    arrays viewing pinned memory — valid until ``release()``, which returns
    the slot to the stitcher's pool. Holding the device tensors until the
    event has synchronized is what makes freeing them safe.
    """

    def __init__(self, pool, slot, event, dev_refs):
        self._pool, self._slot, self._event = pool, slot, event
        self._dev_refs = dev_refs

    def planes(self):
        self._event.synchronize()
        self._dev_refs = None
        return self._slot[0].numpy(), self._slot[1].numpy()

    def release(self):
        self._pool.put(self._slot)
        self._slot = None


class _SeamAhead:
    """A frame whose seam stack is running on a worker thread.

    ``planes`` are the frame's split planes (Y0, UV0, Y1, UV1); ``result()``
    waits for the worker and returns what ``_sp_seam_apply`` takes, or raises
    what the worker raised.
    """

    __slots__ = ("planes", "_future")

    def __init__(self, planes, future):
        self.planes, self._future = planes, future

    def result(self):
        return self._future.result()


class GpuStitcher:
    """GPU-resident remap grids, masks and weights for one OSV geometry.

    ``device`` may be "cuda", "mps", "cpu", or None/"auto" to pick the best.
    """

    def __init__(self, cams: list[CameraMap], band_px: float,
                 width: int, height: int, device: str | None = None,
                 lsc_gain: list[np.ndarray] | None = None,
                 rs_tables=None, fisheye_size: tuple[int, int] = (3840, 3840),
                 input_fmt: str = "yuv420p10le", yuv_range: str = "limited",
                 compile: bool = True, single_pass: bool = False,
                 lens_interp: str = "bilinear", seam_engine: str | None = None,
                 seam_morph: str = "legacy", seam_compile: bool = False,
                 seam_threads: int = 0):
        """
        ``single_pass``: compose the per-frame levelling with the static lens
        maps so each output pixel samples its fisheye ONCE (see
        :meth:`_stitch_single_pass`). ``lens_interp`` for the luma lens
        sample (chroma stays bilinear): ``"bilinear"``; ``"bicubic"`` -
        torch's native cubic convolution, a = -0.75 (the OpenCV INTER_CUBIC
        kernel): NOT a more accurate interpolator but a mildly sharpening
        one - it beats bilinear on fine texture (period <~ 12 px) and is
        slightly LESS accurate on smooth content (sub-LSB), with overshoot
        at hard edges (clamped by the pack); ``"catmull"`` - Catmull-Rom,
        a = -0.5, the third-order-accurate cubic (beats bilinear everywhere,
        no sharpening character), built from 9 bilinear fetches so it costs
        ~9x a bilinear warp - an option for quality renders, not the
        unattended default.

        ``seam_engine`` (single-pass stitch): where the seam stack runs.
        ``"cpu"`` - the reference path: OpenCV on the host (two device->host
        syncs a frame, the GPU idle meanwhile), fields applied sparsely.
        ``"gpu"`` - the whole stack on the device with no host sync
        (:mod:`seam_gpu`), fields folded into the lens maps' band rows.
        None picks per device (:func:`default_seam_engine`).

        ``seam_compile`` (device engine): run the seam estimator and the
        seam path as two ``torch.compile`` graphs, about 50 kernel launches
        a frame where the eager stack needs about 550. Off by default: the
        fused kernels round differently from the eager ones (differences
        of the order of 1e-3 px in the flow), so the band is close to but
        not bit-identical with the eager engine's. Falls back to eager,
        with a warning and ``seam_compile_error`` set, if it cannot compile.

        ``seam_threads`` (device engine): worker threads that run frames'
        seam stacks ahead of their stitch (:meth:`seam_submit`). 0 (the
        default) runs the stack in line. Bit-identical either way.

        ``seam_morph``: which flow moves which lens in the band morph.
        ``"legacy"`` (the default: the shipped behaviour) samples lens A at
        ``p + t0 * f_ab`` and lens B at ``p + t1 * f_ba``. With
        ``a(p) ~ b(p + f_ab(p))`` that moves each lens AWAY from the other
        (measured: it raises the band mismatch on every test window, see
        PERFORMANCE.md); ``"corrected"`` swaps the two flows so the lenses
        meet. Kept opt-in because it changes the look of the output.
        """
        if torch is None:
            raise RuntimeError("torch is not installed")
        if lens_interp not in ("bilinear", "bicubic", "catmull"):
            raise ValueError("lens_interp must be 'bilinear', 'bicubic' or 'catmull', "
                             f"not {lens_interp!r}")
        if seam_morph not in ("legacy", "corrected"):
            raise ValueError(f"seam_morph must be 'legacy' or 'corrected', not {seam_morph!r}")
        self.seam_morph = seam_morph
        if int(seam_threads) < 0:
            raise ValueError(f"seam_threads must be 0 or more, not {seam_threads!r}")
        # both serve the device engine only (see _sp_init_gpu, seam_submit)
        self.seam_compile = bool(seam_compile)
        self.seam_threads = int(seam_threads)
        self.seam_compiled = False    # the compiled seam kernels are in use
        self.seam_compile_error: str | None = None
        self._seam_pool = None        # worker threads, started by seam_submit
        self.single_pass = bool(single_pass)
        self.lens_interp = lens_interp
        self._sp = None               # single-pass statics, built on first use
        self._cams = cams
        # Diagnostics of the last stitch's seam band (10-bit units): the
        # inter-lens mean |A-B| over the inner blend band before the seam
        # stack (``pre``) and after morph (``post``, None when the flow did
        # not engage), plus which parts engaged. Read by tools/ab_compare.py.
        self._seam_stats: dict | None = None
        dev = pick_device(device)
        self.dev = torch.device(dev)
        if seam_engine is None:
            seam_engine = default_seam_engine(dev)
        if seam_engine not in ("cpu", "gpu"):
            raise ValueError(f"seam_engine must be 'cpu' or 'gpu', not {seam_engine!r}")
        # the device engine serves the single-pass stitch; the two-pass
        # stitch keeps the reference path
        self.seam_engine = seam_engine if self.single_pass else "cpu"
        self._seam = None             # seam_gpu.SeamGpu, built on first use
        self._band_dirty = False      # the maps' band rows hold a frame's morph
        self.W, self.H = width, height
        if input_fmt not in ("yuv420p10le", "p010le", "cuda"):
            raise ValueError(f"unsupported input_fmt {input_fmt!r}")
        # Sample range of the 10-bit planes, from the source's declared
        # colour range: limited (BT.709 video levels, what the Osmo 360
        # records: Y 64-940, C 64-960) or full (0-1023). The clamp in the
        # pack and every black-level centring use these; a full-range source
        # through the old fixed 64-940 clamp would have been crushed silently.
        if yuv_range not in ("limited", "full"):
            raise ValueError(f"yuv_range must be 'limited' or 'full', not {yuv_range!r}")
        self.yuv_range = yuv_range
        self.y_lo, self.y_hi, self.c_hi = ((64.0, 940.0, 960.0) if yuv_range == "limited"
                                           else (0.0, 1023.0, 1023.0))
        self._compile = compile
        # p010 input (NVDEC's native layout): samples top-aligned (value <<
        # 6, exact to undo in fp32) with interleaved chroma rows; _split_yuv
        # unpacks on-device, which is free next to a CPU swscale. "cuda" is
        # the same layout already resident on the GPU (decode-to-device):
        # (Y, UV) torch uint16 tensors, no upload at all.
        self.input_p010 = input_fmt == "p010le"
        self.input_cuda = input_fmt == "cuda"
        self._down_stream = None      # lazy: see _ensure_async / stitch_yuv_async
        self._out_pool = None
        self._up_stream = None        # lazy: side stream for pinned H2D

        # warp grids: map_x/map_y (pixel coords in the source fisheye) -> the
        # normalised [-1, 1] sampling grid grid_sample expects, uploaded once.
        self.grid = []
        self.valid = []
        self.fw, self.fh = fisheye_size          # from the OSV calibration
        for c in cams:
            gx = torch.from_numpy(2.0 * c.map_x / (self.fw - 1) - 1.0)
            gy = torch.from_numpy(2.0 * c.map_y / (self.fh - 1) - 1.0)
            self.grid.append(torch.stack([gx, gy], -1).unsqueeze(0).to(self.dev))
            v = torch.from_numpy(c.valid.astype(np.float32))[None, None].to(self.dev)
            self.valid.append(v)

        w = seam_weights(cams, band_px).astype(np.float32)           # (H, W) in [0,1]
        self.w3 = torch.from_numpy(w)[None, None].to(self.dev)       # (1,1,H,W)
        # Seam-flow band bounds (even-aligned for the half-res chroma), inner
        # blend-band mask (at 1/4 width, for the dynamic-seam cost) and lens
        # orientation. The per-frame flow statics build lazily on first use.
        from .stitcher import band_rows
        r0, r1 = band_rows(w)
        r0, r1 = r0 - r0 % 2, r1 + r1 % 2
        self._sf_rows = (r0, r1)
        wcb = w[r0:r1]
        inner = (wcb > 0.001) & (wcb < 0.999)
        self._sf_inner4 = inner.reshape(inner.shape[0], -1, 4).all(axis=2)
        self._sf_cam0_top = bool(wcb[0].mean() >= 0.5)
        self._sf = None
        # static overlap mask, pooled to 1/8 (exposure works at low res)
        self.ov8 = F.avg_pool2d(self.valid[0] * self.valid[1], 8)

        # --- YUV-native (4:2:0) statics ---
        # Chroma runs at half res, so it needs the warp grid and the seam weight
        # at half res. DECIMATE the grid (stride-2 slice), never interpolate it:
        # the levelling/warp grids carry a +-1 longitude-wrap discontinuity, and
        # averaging across it corrupts the wrap meridian.
        self.grid_half = [g[:, ::2, ::2, :].contiguous() for g in self.grid]
        self.w3h = F.avg_pool2d(self.w3, 2)                          # (1,1,H/2,W/2)
        # BT.709 limited-range centred YUV<->RGB matrices; used only by the opt-in
        # per-channel white-balance exposure path (_expose_wb).
        self._Minv = torch.tensor(                                   # centred YUV -> RGB
            [[1.164384, 0.0, 1.792741],
             [1.164384, -0.213249, -0.532909],
             [1.164384, 2.112402, 0.0]], dtype=torch.float32, device=self.dev)
        self._M = torch.tensor(                                      # RGB -> centred YUV
            [[0.182586, 0.614231, 0.062007],
             [-0.100644, -0.338572, 0.439216],
             [0.439216, -0.398942, -0.040274]], dtype=torch.float32, device=self.dev)

        # The level-grid build was 48% of the whole stitch (91 ms at 8K on MPS):
        # 15 separate elementwise kernels for the rotation plus a no-op
        # remainder (atan2 already returns [-pi, pi]) and a 16 ms stack.
        # torch.compile fuses the computation; the equirect direction field is
        # SEPARABLE - d = [cos(lat)sin(lon), sin(lat), -cos(lat)cos(lon)] - so
        # the fused kernel reads four 1-D sin/cos tables (~90 KB) instead of
        # three precomputed (H*W,) components (354 MB): 13.5 -> 5.7 ms at 8K.
        # Scalars are passed as floats so a changing rotation never retriggers
        # compilation.
        # Precision: recomputing the products in f32 in-kernel (vs the f64
        # precompute) shifts gx by at most 7e-5 - only where the SAMPLED
        # pano's pole (the lens optical axis) lands, where atan2 amplifies the
        # ~1-ulp ray error as the sampled cos(lat) -> 0. There, adjacent
        # sample columns are near-duplicates of the same physical direction,
        # so old and new both sample valid values. Measured over spread
        # frames: <= 0.0004% of output pixels differ by >= 1 10-bit LSB
        # (isolated singles; calm frames bit-exact), chroma bit-identical.
        # The old wrap-meridian note still applies (gx = +1 vs -1: same
        # longitude - 1 px in 59M).
        lon = (np.arange(width, dtype=np.float64) / width - 0.5) * 2 * np.pi
        lat = (0.5 - np.arange(height, dtype=np.float64) / height) * np.pi
        as32 = lambda a: torch.from_numpy(a.astype(np.float32)).to(self.dev)
        sl, cl = as32(np.sin(lon)), as32(np.cos(lon))                # (W,)
        sa, ca = as32(np.sin(lat))[:, None], as32(np.cos(lat))[:, None]  # (H,1)

        def _grid_math(r00, r01, r02, r10, r11, r12, r20, r21, r22):
            dx = ca * sl
            dy = sa
            dz = -(ca * cl)
            nx = dx * r00 + dy * r01 + dz * r02
            ny = dx * r10 + dy * r11 + dz * r12
            nz = dx * r20 + dy * r21 + dz * r22
            gx = torch.atan2(nx, -nz) * (1.0 / np.pi)
            gy = torch.asin(ny.clamp(-1, 1)) * (-2.0 / np.pi)
            return torch.stack([gx, gy], -1)

        self._grid_fused = None
        self._d3 = None          # (3, H*W) rays, built lazily for the fallback
        if compile:
            try:
                fn = torch.compile(_grid_math)
                fn(1.0, 0.0, 0.0, 0.0, 1.0, 0.0, 0.0, 0.0, 1.0)   # compile now
                self._grid_fused = fn
            except Exception:                # inductor unavailable: matmul path
                pass
        else:
            self._grid_fused = _grid_math    # eager, same math

        # p010 pack: fuse the clamp/scale/permute float math (the uint16 cast
        # can't be compiled - inductor's MPS backend lacks the dtype - so it
        # stays an eager kernel). 20 -> 10 ms at 8K, bit-identical.
        y_lo, y_hi, c_hi = self.y_lo, self.y_hi, self.c_hi

        def _pack_math(Y, UV):
            Yp = Y[0, 0].clamp(y_lo, y_hi) * 64.0 + 0.5
            UVp = (UV[0].permute(1, 2, 0).reshape(UV.shape[2], -1)
                   .clamp(y_lo, c_hi) * 64.0 + 0.5)
            return Yp, UVp

        self._pack_fused = _pack_math        # eager, same math
        if compile:
            try:
                pf = torch.compile(_pack_math)
                pf(torch.zeros(1, 1, height, width, device=self.dev),
                   torch.zeros(1, 2, height // 2, width // 2, device=self.dev))
                self._pack_fused = pf
            except Exception:
                pass
        # Direct float->uint16 cast halves the device->host transfer vs the old
        # int32 route (37 -> 21 ms measured) and is bit-identical. Probe it:
        # torch's uint16 is "limited support" and not every backend casts.
        try:
            torch.zeros(2, device=self.dev).to(torch.uint16).cpu()
            self._u16 = True
        except Exception:
            self._u16 = False

        # Factory lens-shading (devignette) gain per lens, in equirect space -
        # multiplied into each warped lens before the blend to lift the vignetted
        # rim at the seam. Full res for Y, pooled to half for chroma. None = off.
        self.lsc_Y = self.lsc_UV = None
        if lsc_gain is not None:
            self.lsc_Y = [torch.from_numpy(np.ascontiguousarray(g))[None, None].to(self.dev)
                          for g in lsc_gain]
            self.lsc_UV = [F.avg_pool2d(g, 2) for g in self.lsc_Y]

        # Rolling-shutter statics (pipeline.Stitcher360.rs_tables): per lens the
        # source-row time fraction tau (h,w) and the sensor-shift Jacobian
        # J (h,w,2,3) px/rad, at reduced res. None = RS correction off.
        self.rs_tau = self.rs_J = None
        if rs_tables is not None:
            self.rs_tau = [torch.from_numpy(np.ascontiguousarray(t)).to(self.dev)
                           for t, _ in rs_tables]
            self.rs_J = [torch.from_numpy(np.ascontiguousarray(j)).to(self.dev)
                         for _, j in rs_tables]

    @property
    def seam_stats(self) -> dict | None:
        """Diagnostics of the last stitch's seam band (see ``__init__``).

        The device engine leaves them as device scalars so the stitch never
        waits on the GPU; reading this property fetches them (one sync).
        """
        st = self._seam_stats
        if st is not None and st.get("_dev") is not None:
            pre, photo, flow, post = (float(v) for v in torch.stack(st["_dev"]).cpu())
            st = {"pre": pre, "photo": photo > 0.5, "flow": flow > 0.5,
                  "post": post if flow > 0.5 else None}
            self._seam_stats = st
        return st

    @seam_stats.setter
    def seam_stats(self, value: dict | None) -> None:
        self._seam_stats = value

    def _level_grid(self, R: np.ndarray) -> "torch.Tensor":
        """Full-res sampling grid (1,H,W,2) for rotating the equirect by R.

        The rotated ray is d' = R @ dirs; gx = atan2/pi (already in [-1,1] - no
        wrap remainder needed), gy = -2*asin/pi. Fused via torch.compile when
        available, else one (3,3)@(3,N) matmul + trig.
        """
        r = [float(v) for v in np.asarray(R, dtype=np.float64).flatten()]
        if self._grid_fused is not None:
            return self._grid_fused(*r).view(1, self.H, self.W, 2)
        if self._d3 is None:
            d = directions(self.H, self.W).reshape(-1, 3).astype(np.float32)
            self._d3 = torch.from_numpy(np.ascontiguousarray(d.T)).to(self.dev)
            self._Rt = torch.zeros(9, device=self.dev)
        # nine scalar fills, not torch.tensor(R, device=...): a pageable
        # host->device copy synchronises the CUDA stream, and this is the
        # first thing a frame does
        Rt = self._Rt
        for k, v in enumerate(r):
            Rt[k].fill_(v)
        n = Rt.view(3, 3) @ self._d3
        gx = torch.atan2(n[0], -n[2]) * (1.0 / np.pi)
        gy = torch.asin(n[1].clamp(-1, 1)) * (-2.0 / np.pi)
        return torch.stack([gx, gy], -1).view(1, self.H, self.W, 2)

    def level(self, pano, R: np.ndarray):
        """Rotate the equirect by R via grid_sample, with longitude wrap."""
        grid = self._level_grid(R)
        return F.grid_sample(pano, grid, mode="bilinear",
                             align_corners=True, padding_mode="border")

    # ---- 10-bit YUV-native path (BT.709 limited range) ----------------------
    #   in : yuv420p10le packed uint16 (H*3/2, W); out: p010le planes (Y, UV).
    #   The whole stitch stays in 4:2:0 YUV - no RGB round-trip. warp, blend and
    #   levelling are linear/resampling ops that work directly on the Y and
    #   half-res UV planes, so the ~180ms/frame of YUV<->RGB conversion is gone
    #   and chroma is never up- then down-sampled (sharper). Luma Y is warped at
    #   full res, chroma UV at half res on the decimated grids.

    def _split_yuv(self, packed):
        fh, fw = self.fh, self.fw
        if self.input_cuda:
            # (Y, UV) uint16 tensors already on-device (decode-to-device);
            # same p010 unpack as below, minus any transfer.
            Yd, UVd = packed
            cur = torch.cuda.current_stream()
            Yd.record_stream(cur)
            UVd.record_stream(cur)
            Y = (Yd.float() * (1.0 / 64.0)).view(1, 1, fh, fw)
            uv = UVd.float() * (1.0 / 64.0)
            U = uv[:, 0::2].unsqueeze(0).unsqueeze(0)
            V = uv[:, 1::2].unsqueeze(0).unsqueeze(0)
            return Y, U, V
        if self.input_p010:
            if isinstance(packed, _PinnedSlot):
                # Pinned staging (filled by the decode worker): the H2D runs
                # non-blocking on a side stream and overlaps the previous
                # frame's kernels; the slot's event fences its reuse.
                if self._up_stream is None:
                    self._up_stream = torch.cuda.Stream()
                cur = torch.cuda.current_stream()
                with torch.cuda.stream(self._up_stream):
                    Yd = packed.tY.to(self.dev, non_blocking=True)
                    UVd = packed.tUV.to(self.dev, non_blocking=True)
                    ev = torch.cuda.Event()
                    ev.record()
                packed.event = ev
                cur.wait_event(ev)
                Yd.record_stream(cur)
                UVd.record_stream(cur)
                Y = (Yd.float() * (1.0 / 64.0)).view(1, 1, fh, fw)
                uv = UVd.float() * (1.0 / 64.0)
            else:
                # (Y, UV) p010 plane views straight from the decoder
                # (top-aligned uint16, interleaved chroma), pageable upload.
                Ynp, UVnp = packed
                Y = (torch.from_numpy(Ynp).to(self.dev).float() * (1.0 / 64.0)
                     ).view(1, 1, fh, fw)
                uv = torch.from_numpy(UVnp).to(self.dev).float() * (1.0 / 64.0)
            U = uv[:, 0::2].unsqueeze(0).unsqueeze(0)
            V = uv[:, 1::2].unsqueeze(0).unsqueeze(0)
            return Y, U, V
        t = torch.from_numpy(np.ascontiguousarray(packed)).to(self.dev).float()
        Y = t[:fh].view(1, 1, fh, fw)
        U = t[fh:fh + fh // 4].reshape(1, 1, fh // 2, fw // 2)
        V = t[fh + fh // 4:fh + fh // 2].reshape(1, 1, fh // 2, fw // 2)
        return Y, U, V

    def _rs_grids(self, i: int, rs_theta: "torch.Tensor", t0: float, scale: float):
        """Rolling-shutter-adjusted warp grids for lens ``i``.

        Each output pixel's ray was captured at sub-frame time t0 + scale*tau;
        the linearised correction shifts its sensor sample by J @ theta(t).
        """
        th = rs_theta                                       # (S,3) radians
        S = th.shape[0]
        t = ((t0 + scale * self.rs_tau[i]).clamp(0, 1) * (S - 1))
        i0 = t.floor().long().clamp(0, S - 2)
        fr = (t - i0.float()).unsqueeze(-1)
        thp = th[i0] * (1 - fr) + th[i0 + 1] * fr           # (h,w,3)
        shift = torch.einsum("hwct,hwt->hwc", self.rs_J[i], thp)   # (h,w,2) px
        shift = (shift * (2.0 / (self.fw - 1))).permute(2, 0, 1).unsqueeze(0)  # normalized
        sh_f = F.interpolate(shift, size=(self.H, self.W), mode="bilinear",
                             align_corners=False).permute(0, 2, 3, 1)
        sh_h = F.interpolate(shift, size=(self.H // 2, self.W // 2), mode="bilinear",
                             align_corners=False).permute(0, 2, 3, 1)
        return self.grid[i] + sh_f, self.grid_half[i] + sh_h

    def _sample_luma(self, img, grid):
        """Sample a (1,1,h,w) plane at a normalised grid per ``lens_interp``."""
        if self.lens_interp == "catmull":
            return self._sample_catmull(img, grid)
        return F.grid_sample(img, grid, mode=self.lens_interp, align_corners=True,
                             padding_mode="zeros")

    @staticmethod
    def _sample_catmull(img, grid):
        """Catmull-Rom (a = -0.5) cubic sampling via 9 bilinear fetches.

        Per axis the four cubic taps collapse to three bilinear ones: the
        two inner taps (weights w1, w2, both >= 0 and summing to >= 1) are
        one bilinear fetch at fraction w2/(w1+w2), the outer taps (w0, w3
        <= 0) are fetched on their own. 3 x 3 fetches reproduce the exact
        16-tap kernel. align_corners=True, zeros outside the plane.
        """
        _, _, h, w = img.shape

        def taps(p, n):
            i = torch.floor(p)
            t = p - i
            t2, t3 = t * t, t * t * t
            w0 = -0.5 * t3 + t2 - 0.5 * t
            w1 = 1.5 * t3 - 2.5 * t2 + 1.0
            w2 = -1.5 * t3 + 2.0 * t2 + 0.5 * t
            w3 = 0.5 * t3 - 0.5 * t2
            w12 = w1 + w2
            scale = 2.0 / (n - 1)
            pos = [(i - 1.0) * scale - 1.0, (i + w2 / w12) * scale - 1.0,
                   (i + 2.0) * scale - 1.0]
            return pos, [w0, w12, w3]

        xs, wx = taps((grid[..., 0] + 1.0) * (0.5 * (w - 1)), w)
        ys, wy = taps((grid[..., 1] + 1.0) * (0.5 * (h - 1)), h)
        out = None
        for a in range(3):
            for b in range(3):
                g = torch.stack([xs[a], ys[b]], -1)
                s = F.grid_sample(img, g, mode="bilinear", align_corners=True,
                                  padding_mode="zeros") * (wx[a] * wy[b]).unsqueeze(1)
                out = s if out is None else out + s
        return out

    def _warp_planes(self, packed: np.ndarray, i: int, rs=None):
        """Warp one fisheye's YUV -> (Yw (1,1,H,W), UVw (1,2,H/2,W/2)).

        Applies the factory lens-shading gain (devignette) if present, and the
        rolling-shutter grid adjustment when ``rs`` = (theta, t0, scale) is
        given (see pipeline.Stitcher360.rs_args_for).
        """
        Y, U, V = self._split_yuv(packed)
        gY, gUV = self.grid[i], self.grid_half[i]
        if rs is not None and self.rs_tau is not None:
            gY, gUV = self._rs_grids(i, *rs)
        Yw = self._sample_luma(Y, gY)
        UVw = F.grid_sample(torch.cat([U, V], 1), gUV,
                            mode="bilinear", align_corners=True, padding_mode="zeros")
        if self.lsc_Y is not None:
            Yw = (Yw - self.y_lo) * self.lsc_Y[i] + self.y_lo
            UVw = (UVw - 512.0) * self.lsc_UV[i] + 512.0
        return Yw, UVw

    # ---- seam parallax flow (opt-in) ----------------------------------------

    def _sf_init(self):
        """Statics for the band-limited seam-flow morph (built on first use)."""
        r0, r1 = self._sf_rows
        H, W = self.H, self.W
        wc = self.w3[:, :, r0:r1, :]
        band = 4.0 * wc * (1.0 - wc)                     # 0 at edges, 1 mid-band
        t0, t1 = (1.0 - wc) * band, wc * band            # per-lens morph ramps
        ys = torch.linspace(-1.0, 1.0, H, device=self.dev)[r0:r1]
        xs = torch.linspace(-1.0, 1.0, W, device=self.dev)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        base = torch.stack([gx, gy], -1).unsqueeze(0)    # (1,bh,W,2), full-plane coords
        ysh = torch.linspace(-1.0, 1.0, H // 2, device=self.dev)[r0 // 2:r1 // 2]
        xsh = torch.linspace(-1.0, 1.0, W // 2, device=self.dev)
        gyh, gxh = torch.meshgrid(ysh, xsh, indexing="ij")
        baseh = torch.stack([gxh, gyh], -1).unsqueeze(0)
        # Vertical ramp for the glare offset: 1 across the inner blend band,
        # falling linearly to 0 at the outer margin edges.
        bh = r1 - r0
        rows = np.where(self._sf_inner4.any(axis=1))[0]
        ri0, ri1 = int(rows.min()), int(rows.max())
        rp = np.ones(bh, dtype=np.float32)
        if ri0 > 0:
            rp[:ri0] = np.linspace(0.0, 1.0, ri0, endpoint=False)
        if ri1 < bh - 1:
            rp[ri1 + 1:] = np.linspace(1.0, 0.0, bh - ri1 - 1)
        ramp = torch.from_numpy(rp).to(self.dev)[:, None]
        self._sf = dict(t0=t0, t1=t1, t0h=t0[:, :, ::2, ::2], t1h=t1[:, :, ::2, ::2],
                        base=base, baseh=baseh, ramp=ramp)

    def _seam_flow_apply(self, Ya, UVa, Yb, UVb, auto: bool = False):
        """Morph both lenses toward each other inside the blend band.

        The flow itself runs on the CPU (Farneback on a ~90x1920 gray pair,
        see stitcher.seam_flow_small); only tiny fields cross the bus, and the
        band resample is two small grid_samples per lens on-device.

        ``auto=True`` engages each part only when its detector fires (see
        constants.SEAM_AUTO_*): the photometric fix above SEAM_AUTO_PHOTO_T,
        the flow morph + dynamic seam when any column's disagreement clears
        SEAM_DYN_GATE_LO. May return ``(..., None, None)`` = use the static
        blend weights.
        """
        import cv2
        from .stitcher import seam_flow_small
        from .constants import SEAM_FLOW_MAX_SHIFT_PX, SEAM_FLOW_SCALE
        if self._sf is None:
            self._sf_init()
        sf = self._sf
        r0, r1 = self._sf_rows
        H, W = self.H, self.W

        # Veiling-glare correction (see constants.SEAM_OFFSET_*): with bright
        # lights into one lens the ISP leaves an ADDITIVE shadow-lift at the
        # seam (+20/1024 measured). Estimate a per-column offset from
        # geometrically AGREEING overlap pixels, split it across both lenses,
        # ramped to zero at the band margins - the lenses meet exactly at the
        # seam and each fades into its own uncorrected interior. Runs before
        # flow/seam so the mismatch pollutes neither.
        from .constants import SEAM_OFFSET_AGREE_T, SEAM_OFFSET_SIGMA
        from .stitcher import seam_luma_offsets
        # ONE device->host sync feeds both the photometric estimator and the
        # flow grays (a second pooled download mid-pipeline stalls the MPS
        # queue - measured +100 ms on the whole stitch).
        an4 = F.avg_pool2d(Ya[:, :, r0:r1], (1, 4))
        bn4 = F.avg_pool2d(Yb[:, :, r0:r1], (1, 4))
        est = self._seam_estimate(an4, bn4, auto, pre=self._band_mismatch(Ya[:, :, r0:r1],
                                                                          Yb[:, :, r0:r1]))
        if est["photo"] is not None:
            lut_t, sp = est["photo"]
            sp = F.interpolate(sp, size=(r1 - r0, W), mode="bilinear",
                               align_corners=False)[0, 0]
            ramp = sf["ramp"]                             # (bh,1): 0 edges, 1 in band
            for plane, sgn in ((Ya, 1.0), (Yb, -1.0)):
                band = plane[:, :, r0:r1]
                corr = lut_t[band.clamp(0, 1023).long()] + sp
                plane[:, :, r0:r1] = band + sgn * corr * ramp
        if est["flow"] is None:
            return Ya, UVa, Yb, UVb, None, None
        f01s, f10s, sh, sw = est["flow"]
        if self.seam_morph == "corrected":
            f01s, f10s = f10s, f01s
        bh = r1 - r0

        def up(f, size, w_full, h_full):
            t = torch.from_numpy(np.ascontiguousarray(f)).to(self.dev)
            t = t.permute(2, 0, 1).unsqueeze(0)          # (1,2,sh,sw)
            t = F.interpolate(t, size=size, mode="bilinear", align_corners=False)
            fx = (t[:, 0] * (W / sw)).clamp(-SEAM_FLOW_MAX_SHIFT_PX, SEAM_FLOW_MAX_SHIFT_PX)
            fy = (t[:, 1] * (bh / sh)).clamp(-SEAM_FLOW_MAX_SHIFT_PX, SEAM_FLOW_MAX_SHIFT_PX)
            # full-res px -> normalized coords of the sampled (h_full, w_full) plane
            return torch.stack([fx * (2.0 / (w_full - 1)),
                                fy * (2.0 / (h_full - 1))], -1)

        o01 = up(f01s, (bh, W), W, H)
        o10 = up(f10s, (bh, W), W, H)
        o01h = up(f01s * 0.5, (bh // 2, W // 2), W // 2, H // 2)
        o10h = up(f10s * 0.5, (bh // 2, W // 2), W // 2, H // 2)
        t0, t1 = sf["t0"].permute(0, 2, 3, 1), sf["t1"].permute(0, 2, 3, 1)
        t0h, t1h = sf["t0h"].permute(0, 2, 3, 1), sf["t1h"].permute(0, 2, 3, 1)
        gs = lambda img, grid: F.grid_sample(img, grid, mode="bilinear",
                                             align_corners=True, padding_mode="border")
        Ya[:, :, r0:r1] = gs(Ya, sf["base"] + o01 * t0)
        Yb[:, :, r0:r1] = gs(Yb, sf["base"] + o10 * t1)
        UVa[:, :, r0 // 2:r1 // 2] = gs(UVa, sf["baseh"] + o01h * t0h)
        UVb[:, :, r0 // 2:r1 // 2] = gs(UVb, sf["baseh"] + o10h * t1h)

        # Dynamic seam: flow aligns what both lenses see, but near an object
        # they see different SIDES of it (occlusion), and the wide cross-fade
        # dissolves it into the background. Route a min-disagreement path
        # through the morphed band and feather narrowly around it - GATED to
        # the columns where the lenses actually disagree; elsewhere the
        # static wide fade stays (a narrow cut there draws a visible ring).
        from .stitcher import seam_gate, seam_path
        from .constants import SEAM_DYN_FEATHER_PX
        d4 = F.avg_pool2d((Ya[:, :, r0:r1] - Yb[:, :, r0:r1]).abs(), (1, 4))[0, 0]
        cost = d4.cpu().numpy().astype(np.float32) * 0.25       # 10-bit -> 8-bit
        self.seam_stats["post"] = float(cost[self._sf_inner4].mean() * 4.0)
        seam = seam_path(np.where(self._sf_inner4, cost, 1e6).astype(np.float32), W)
        gate = seam_gate(cost, self._sf_inner4, W)
        seam_t = torch.from_numpy(seam).to(self.dev)
        g_t = torch.from_numpy(gate).to(self.dev)[None, :]
        yy = torch.arange(bh, device=self.dev, dtype=torch.float32)[:, None]
        wd = (0.5 + (seam_t[None, :] - yy) / SEAM_DYN_FEATHER_PX).clamp(0, 1)
        if not self._sf_cam0_top:
            wd = 1.0 - wd
        wd = g_t * wd + (1.0 - g_t) * self.w3[0, 0, r0:r1]
        wd = wd[None, None]
        return Ya, UVa, Yb, UVb, wd, F.avg_pool2d(wd, 2)

    def _band_mismatch(self, Ya_band, Yb_band) -> float:
        """Mean |A-B| (10-bit) over the inner blend band, abs-then-pooled (1,4)."""
        d4 = F.avg_pool2d((Ya_band - Yb_band).abs(), (1, 4))[0, 0]
        inner = torch.from_numpy(self._sf_inner4).to(d4.device)
        return float(d4[inner].mean()) if bool(inner.any()) else 0.0

    def _seam_estimate(self, an4, bn4, auto: bool, pre: float = 0.0) -> dict:
        """CPU side of the seam stack from the two lenses' pooled band crops.

        ``an4``/``bn4`` are (1,1,bh,W/4) device tensors (the blend band of
        each warped lens, pooled 4x along the row). ONE device->host sync
        feeds both the photometric estimator and the flow grays (a second
        pooled download mid-pipeline stalls the MPS queue - measured +100 ms
        on the whole stitch). Returns ``photo`` = (lut_t (1024,), sp
        (1,1,bh,W/4) device tensors, both already halved for the split
        apply) or None, and ``flow`` = (f01s, f10s, sh, sw) small-res px
        fields or None (auto mode: the detector said no parallax).
        """
        from .stitcher import seam_flow_small, seam_luma_offsets
        from .constants import (SEAM_AUTO_PHOTO_T, SEAM_DYN_GATE_LO, SEAM_FLOW_SCALE,
                                SEAM_OFFSET_AGREE_T, SEAM_OFFSET_SIGMA)
        ab = torch.cat([an4, bn4], 0).cpu().numpy()
        an, bn = ab[0, 0], ab[1, 0]
        # ``pre``: mean |A-B| over the inner band BEFORE the stack, pooled
        # the same way as ``post`` (abs then pool) so the two compare.
        self.seam_stats = {"pre": float(pre), "photo": False, "flow": False, "post": None}
        lut, spatial = seam_luma_offsets(an, bn, self._sf_inner4,
                                         lo=self.y_lo, hi=self.y_hi, n_lut=1024,
                                         sigma=SEAM_OFFSET_SIGMA,
                                         agree_t=SEAM_OFFSET_AGREE_T)
        need_photo = (not auto) or (np.abs(lut).max() > SEAM_AUTO_PHOTO_T
                                    or np.abs(spatial).max() > SEAM_AUTO_PHOTO_T)
        photo = None
        if not need_photo:
            lut = np.zeros_like(lut)
            spatial = np.zeros_like(spatial)
        else:
            photo = (torch.from_numpy(0.5 * lut).to(self.dev),
                     torch.from_numpy(0.5 * spatial).to(self.dev)[None, None])
            self.seam_stats["photo"] = True
        # Flow grays on the CPU from the same pooled data, correction applied
        # (10-bit centred Y -> 8-bit gray for DIS; the small pool-order
        # difference vs pooling the corrected full-res planes is negligible
        # for flow). Assumes SEAM_FLOW_SCALE == the estimator's 1/4 pooling.
        k = max(int(round(1.0 / SEAM_FLOW_SCALE)), 1)
        cA = an + 0.5 * (lut[np.clip(an.astype(np.int64), 0, 1023)] + spatial)
        cB = bn - 0.5 * (lut[np.clip(bn.astype(np.int64), 0, 1023)] + spatial)
        if auto:
            # Parallax detector: engage flow + dynamic seam only when some
            # column's mean disagreement clears the gate's own threshold -
            # below it the gate would zero the dynamic seam anyway.
            d = np.abs(cB - cA) * self._sf_inner4
            col = d.sum(0) / np.maximum(self._sf_inner4.sum(0), 1)
            if col.max() * 0.25 < SEAM_DYN_GATE_LO:      # 10-bit -> 8-bit
                return {"photo": photo, "flow": None}
        bh4 = (cA.shape[0] // k) * k
        pr = lambda x: x[:bh4].reshape(bh4 // k, k, x.shape[1]).mean(1)
        ga = np.clip(pr(cA) * 0.25, 0, 255).astype(np.uint8)
        gb = np.clip(pr(cB) * 0.25, 0, 255).astype(np.uint8)
        f01s, f10s = seam_flow_small(ga, gb)             # small-res px units
        sh, sw = ga.shape
        self.seam_stats["flow"] = True
        return {"photo": photo, "flow": (f01s, f10s, sh, sw)}

    # ---- single-pass resample --------------------------------------------
    #
    # The two-pass stitch warps each fisheye into the rig equirect, blends,
    # then rotates the blended pano by the per-frame R with a second
    # grid_sample: every output pixel is interpolated twice (bilinear MTF
    # multiplies: cos^2 instead of cos), and the second pass carries the
    # asin pole singularity exactly where the lens axes land (the front and
    # back centres of the output). It also sampled the pano with a
    # (W-1)/W stretch (grid_sample's align_corners=True maps +-1 onto the
    # edge pixel CENTRES while the pano's pixel for longitude lon is
    # lon/2pi*W + W/2, not *(W-1)) and clamped the wrap column instead of
    # wrapping it.
    #
    # Here the static lens maps (fisheye pixel per rig direction) are padded
    # by one wrapped column and one pole row to (H+1, W+1), so the level
    # grid - gx = lon/pi, gy = -2 lat/pi - indexes them EXACTLY under
    # align_corners=True (pixel x = (gx+1)/2 * W, no stretch, wrap column
    # real). Per frame: sample each lens's uv map at the level grid (the map
    # is a smooth function of direction, so interpolating it is safe), then
    # sample the fisheye ONCE at that uv. Weights are sampled the same way.
    # The seam stack keeps working in the rig band: the band rows of each
    # lens are warped (cheap: ~1/8 of the sphere) for the detectors, and
    # the resulting fields - flow morph, photometric offset, dynamic seam
    # weights - are sampled at the output's rig coordinates and applied to
    # the once-sampled pixels, so the band too is interpolated once instead
    # of three times (warp, morph, level).

    def _sp_init(self):
        H, W = self.H, self.W
        dev = self.dev

        def pad_hw(t):
            """(1,C,H,W) -> (1,C,H+1,W+1): wrap column, then the pole row."""
            t = torch.cat([t, t[:, :, :, :1]], 3)
            # Row H is the south pole (lat = -pi/2): one direction for every
            # column, so the map is the same value across the row. Linear
            # extrapolation from the last two rows reaches it: in the lens
            # the pixel offset from the axis is linear in the polar angle,
            # which is linear in the row (u ~ f*theta*cos(lon) with theta -> 0
            # at the pole); the -1 fill of the other lens extrapolates to -1.
            return torch.cat([t, 2.0 * t[:, :, -1:] - t[:, :, -2:-1]], 2)

        def pad_hw_rep(t):
            t = torch.cat([t, t[:, :, :, :1]], 3)
            return torch.cat([t, t[:, :, -1:]], 2)

        uv_pad = []
        for c in self._cams:
            uv = torch.from_numpy(np.stack([c.map_x, c.map_y], 0).astype(np.float32))
            uv_pad.append(pad_hw(uv[None].to(dev)).contiguous())
        w_pad = pad_hw_rep(self.w3).contiguous()
        lsc_pad = None
        if self.lsc_Y is not None:
            lsc_pad = [pad_hw_rep(g).contiguous() for g in self.lsc_Y]
        r0, r1 = self._sf_rows
        bh = r1 - r0
        if self.seam_engine == "gpu":
            self._sp_init_gpu(uv_pad, w_pad, lsc_pad)
            uv_pad = w_pad = lsc_pad = None      # owned by the engine's maps
        self._sp = dict(uv=uv_pad, w=w_pad, lsc=lsc_pad, bh=bh,
                        # band-field sampling: rows r0..r1-1 of the rig pano
                        # -> normalised [-1,1] over the (bh) band rows
                        band_scale=float(H) / max(bh - 1, 1),
                        band_shift=-(2.0 * r0 / max(bh - 1, 1)) - 1.0)

        # lens px (1,2,h,w) -> normalised sampling grid (1,h,w,2): three
        # eager elementwise kernels over an 8K tensor on MPS cost more than
        # the gather they feed; fuse them when inductor is available.
        def _uv_to_grid(uv, sx, sy, oy):
            return torch.stack([uv[:, 0] * sx - 1.0, (uv[:, 1] - oy) * sy - 1.0], -1)

        self._sp["to_grid"] = _uv_to_grid
        if self._compile:
            try:
                fn = torch.compile(_uv_to_grid, dynamic=True)
                fn(torch.zeros(1, 2, 8, 8, device=dev), 1.0, 1.0, 0.0)
                self._sp["to_grid"] = fn
            except Exception:
                pass

    # ---- single-pass, seam stack on the device ---------------------------
    #
    # seam_engine="gpu". The reference path above estimates the seam fields
    # on the host (two device->host syncs a frame, with ~40 ms of OpenCV on
    # an M3 between them and the GPU idle), then applies them SPARSELY: a
    # nonzero() over the frame (a third sync, and a different tensor size
    # every frame), point gathers, a clone of the level grid per lens and
    # indexed updates.
    #
    # Here nothing leaves the device and every shape is static. The fields
    # are folded into the things the frame samples anyway:
    #
    # - the flow morph: each lens's padded map (lens px per rig direction)
    #   has its band rows REWRITTEN each frame with the static map sampled
    #   at (p + ramped flow offset). The full-frame gather of that map at
    #   the level grid then lands on the morphed lens pixel with no extra
    #   full-frame work: no grid clone, no index_put;
    # - the photometric offset and the dynamic seam: one persistent
    #   two-channel map [w, c] whose band rows are rewritten with the
    #   frame's blend weight and the blended correction
    #   c = w*cA - (1-w)*cB, so that lerp(Yb - cB, Ya + cA, w) is
    #   lerp(Yb, Ya, w) + c: one gather replaces the weight gather.
    #
    # ``seam_flow="auto"`` multiplies its detectors' 0/1 results into the
    # fields instead of branching on them, so the stitch thread never waits
    # for the device. Differences from the reference path, all inside the
    # band: the flow is seam_gpu's Lucas-Kanade, not DIS; the offsets and
    # corrections are composed in rig space and interpolated (the reference
    # interpolates the fields, then composes); the photometric LUT is read
    # at the rig-band sample instead of the output sample; morph offsets
    # wrap across the +-180 degree meridian instead of clamping at it.

    def _sp_init_gpu(self, uv_pad, w_pad, lsc_pad):
        from .constants import SEAM_FLOW_MAX_SHIFT_PX
        from .seam_gpu import SeamGpu
        if self._sf is None:
            self._sf_init()
        H, W, dev = self.H, self.W, self.dev
        r0, r1 = self._sf_rows
        bh = r1 - r0
        maps = [torch.cat([uv_pad[i], lsc_pad[i]], 1).contiguous() if lsc_pad is not None
                else uv_pad[i] for i in range(len(uv_pad))]
        # static source for the band rewrite: the band rows plus the reach
        # of the largest morph offset, wrapped in longitude
        m = int(np.ceil(SEAM_FLOW_MAX_SHIFT_PX)) + 4
        s0, s1 = max(r0 - m, 0), min(r1 + m, H + 1)
        src = [torch.cat([mp[:, :, s0:s1, W - m:W], mp[:, :, s0:s1, :W],
                          mp[:, :, s0:s1, :m]], 3).contiguous() for mp in maps]
        sw_, sh_ = W + 2 * m, s1 - s0
        xs = (torch.arange(W, device=dev, dtype=torch.float32) + m) * (2.0 / (sw_ - 1)) - 1.0
        ys = (torch.arange(r0, r1, device=dev, dtype=torch.float32) - s0) * (2.0 / (sh_ - 1)) - 1.0
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        ysc = torch.linspace(-1.0, 1.0, bh, device=dev)
        xsc = torch.linspace(-1.0, 1.0, W, device=dev)
        gyc, gxc = torch.meshgrid(ysc, xsc, indexing="ij")
        nrm = lambda a, b: torch.tensor([a, b], device=dev).view(1, 1, 1, 2)
        self._spg = dict(
            maps=maps, src=src, lsc=lsc_pad is not None,
            src_rows=(r0 - s0, r1 - s0), src_pad=m,
            src_base=torch.stack([gx, gy], -1)[None],
            src_norm=nrm(2.0 / (sw_ - 1), 2.0 / (sh_ - 1)),
            crop_base=torch.stack([gxc, gyc], -1)[None],
            crop_norm=nrm(2.0 / (W - 1), 2.0 / max(bh - 1, 1)),
            # [blend weight, blended photometric correction]
            wc=torch.cat([w_pad, torch.zeros_like(w_pad)], 1).contiguous(),
            w_band=w_pad[:, :, r0:r1].clone(),
            grid_band=[g[:, r0:r1].contiguous() for g in self.grid])
        self._seam = SeamGpu(self._sf_inner4, self.w3[0, 0, r0:r1], self._sf_cam0_top,
                             self.y_lo, self.y_hi, dev)
        self._seam_fns = {"est": self._seam.estimate, "dyn": self._seam.dynamic}
        self._seam_warm: set = set()
        if self.seam_compile and self._compile:
            # One fused graph each for the estimator and the seam path: about
            # 50 kernels a frame where the eager stack launches about 550
            # (PERFORMANCE.md, "Real time"). Compiled lazily, on the first
            # frame; _seam_call falls back to the eager functions for good if
            # that fails. Not bit-identical to eager (fused float rounding).
            try:
                self._seam_fns = {"est": torch.compile(self._seam.estimate),
                                  "dyn": torch.compile(self._seam.dynamic)}
                self.seam_compiled = True
            except Exception as e:           # inductor unavailable
                self._seam_compile_failed(e)
        elif self.seam_compile:
            self._seam_compile_failed(RuntimeError("torch.compile is off for this stitcher"))

    def _seam_compile_failed(self, e: BaseException) -> None:
        import logging
        self.seam_compiled = False
        self.seam_compile_error = f"{type(e).__name__}: {e}"[:400]
        self._seam_fns = {"est": self._seam.estimate, "dyn": self._seam.dynamic}
        logging.getLogger(__name__).warning(
            "seam_compile: the compiled seam kernels are not available (%s); "
            "running the eager ones", self.seam_compile_error)

    def _seam_call(self, which: str, *args):
        """The estimator ("est") or the seam path ("dyn"), compiled if asked."""
        if not self.seam_compiled:
            return self._seam_fns[which](*args)
        if which not in self._seam_warm:
            # One eager call first: it fills the engine's lazy caches (blur
            # matrices, kernels, the path's diagonals), which the trace
            # would otherwise walk into (numpy, graph breaks) and then
            # recompile for as they fill.
            getattr(self._seam, "estimate" if which == "est" else "dynamic")(*args)
            self._seam_warm.add(which)
        try:
            return self._seam_fns[which](*args)
        except Exception as e:               # compile or guard failure: eager from here on
            self._seam_compile_failed(e)
            return self._seam_fns[which](*args)

    def _sp_band_restore(self):
        """Put the static values back into the maps' band rows."""
        g = self._spg
        r0, r1 = self._sf_rows
        q0, q1 = g["src_rows"]
        m, W = g["src_pad"], self.W
        for mp, src in zip(g["maps"], g["src"]):
            mp[:, :, r0:r1, :W] = src[:, :, q0:q1, m:m + W]
            mp[:, :, r0:r1, W] = src[:, :, q0:q1, m]
        g["wc"][:, :1, r0:r1] = g["w_band"]
        g["wc"][:, 1:, r0:r1] = 0.0
        self._band_dirty = False

    def _sp_seam_gpu(self, Y0, Y1, auto: bool):
        """Run the seam stack on the device and fold it into the maps' band rows."""
        self._sp_seam_apply(self._sp_seam_compute(Y0, Y1, auto))

    def _sp_seam_compute(self, Y0, Y1, auto: bool, gpu: bool = True):
        """The seam stack for one frame: its band fields, nothing written.

        Reads only the frame's two luma planes and statics, so it may run on
        a worker thread ahead of the frame's stitch (``seam_submit``; then
        ``gpu=False``: the GPU timeline belongs to the stitch thread).
        Returns ``(band, [map band of lens 0, of lens 1], stats)`` for
        :meth:`_sp_seam_apply`.
        """
        g, sf = self._spg, self._sf
        r0, r1 = self._sf_rows
        bh, W = r1 - r0, self.W
        gs = lambda img, grid: F.grid_sample(img, grid, mode="bilinear",
                                             align_corners=True, padding_mode="border")
        prof = _profile.active()
        with prof.stage("st.seam_warp", gpu=gpu):
            # band-only rig warps (bilinear: the detectors were tuned on it)
            Ya = gs(Y0, g["grid_band"][0])
            Yb = gs(Y1, g["grid_band"][1])
        if gpu and prof.enabled and not self.seam_compiled:
            # in line and eager: the estimator's four parts are timed apart
            # (st.est_*), the same calls in the same order
            est = self._seam.estimate(Ya, Yb, auto, stage=prof.stage)
        else:
            with prof.stage("st.seam_est", gpu=gpu):
                est = self._seam_call("est", Ya, Yb, auto)
        with prof.stage("st.seam_fields", gpu=gpu):
            fl = est["flow"]                                         # (2,2,bh,W) px
            fa, fb = ((fl[1:2], fl[0:1]) if self.seam_morph == "corrected"
                      else (fl[0:1], fl[1:2]))
            oa = (fa * sf["t0"]).permute(0, 2, 3, 1)                 # (1,bh,W,2)
            ob = (fb * sf["t1"]).permute(0, 2, 3, 1)
            Ma = gs(Ya, g["crop_base"] + oa * g["crop_norm"])
            Mb = gs(Yb, g["crop_base"] + ob * g["crop_norm"])
            sp = F.interpolate(est["sp"], size=(bh, W), mode="bilinear", align_corners=False)
            lut, ramp = est["lut"], sf["ramp"]
            ca = (lut[Ma.clamp(0, 1023).long()] + sp) * ramp
            cb = (lut[Mb.clamp(0, 1023).long()] + sp) * ramp
        with prof.stage("st.seam_dp", gpu=gpu):
            wd, post = self._seam_call("dyn", Ma + ca, Mb - cb, est["engaged"])
        with prof.stage("st.seam_band", gpu=gpu):
            band = torch.cat([wd, torch.lerp(-cb, ca, wd)], 1)       # [w, w*ca - (1-w)*cb]
            mbs = [gs(src, g["src_base"] + o * g["src_norm"])        # (1,C,bh,W)
                   for src, o in zip(g["src"], (oa, ob))]
        return band, mbs, [est["pre"], est["photo"], est["engaged"], post]

    def _sp_seam_apply(self, res) -> None:
        """Write a frame's seam fields into the maps' band rows (stitch thread)."""
        band, mbs, stats = res
        g = self._spg
        r0, r1 = self._sf_rows
        W = self.W
        with _profile.active().stage("st.band_write", gpu=True):
            wc = g["wc"]
            wc[:, :, r0:r1, :W] = band
            wc[:, :, r0:r1, W] = band[:, :, :, 0]
            for mp, mb in zip(g["maps"], mbs):
                mp[:, :, r0:r1, :W] = mb
                mp[:, :, r0:r1, W] = mb[:, :, :, 0]
            self._band_dirty = True
        self._seam_stats = {"_dev": stats}

    # ---- the seam stack ahead of the stitch, on worker threads ------------

    def seam_submit(self, y0, y1, seam_flow=False):
        """Start a frame's seam stack on a worker thread; None if not in use.

        With ``seam_threads`` > 0 and the device engine, the caller hands in
        each decoded pair as it arrives and stitches it a few frames later,
        passing the handle back as ``seam_ahead``. The seam stack is a chain
        of several hundred small kernel launches that depends on nothing but
        the frame, so frames' chains can be launched side by side while the
        stitch thread samples and blends an earlier frame. Same kernels on
        the same values in the same order per frame: the output is
        bit-identical to the in-line stitch. The planes are split here, on
        the caller's thread, and kept in the handle for the stitch.
        """
        if (not seam_flow or self.seam_threads < 1 or self.seam_engine != "gpu"
                or not self.single_pass):
            return None
        if self._sp is None:
            self._sp_init()
        prof = _profile.active()
        with prof.stage("st.split"):           # between frames: host times only
            Y0, U0, V0 = self._split_yuv(y0)
            Y1, U1, V1 = self._split_yuv(y1)
            planes = (Y0, torch.cat([U0, V0], 1), Y1, torch.cat([U1, V1], 1))
        if self._seam_pool is None:
            from concurrent.futures import ThreadPoolExecutor
            prof.share("st.seam_warp", "st.seam_est", "st.seam_fields", "st.seam_dp",
                       "st.seam_band", "seam.work")
            self._seam_pool = ThreadPoolExecutor(self.seam_threads,
                                                 thread_name_prefix="osv-seam")
        auto = seam_flow == "auto"

        def work():
            with _profile.active().stage("seam.work"):
                return self._sp_seam_compute(Y0, Y1, auto, gpu=False)

        return _SeamAhead(planes, self._seam_pool.submit(work))

    def seam_stop(self) -> None:
        """Stop the seam worker threads (end of a conversion, or its failure).

        Frames not started are dropped; one in flight is a few dozen
        milliseconds of launches and is waited for.
        """
        pool, self._seam_pool = self._seam_pool, None
        if pool is not None:
            pool.shutdown(wait=True, cancel_futures=True)

    def _stitch_single_pass_gpu(self, y0, y1, R: np.ndarray, seam_flow=False,
                                seam_ahead=None):
        """Single-pass stitch with the seam stack on the device (see above)."""
        if self._sp is None:
            self._sp_init()
        prof = _profile.active()
        g = self._spg
        if seam_ahead is not None:
            Y0, UV0, Y1, UV1 = seam_ahead.planes
        else:
            with prof.stage("st.split", gpu=True):
                Y0, U0, V0 = self._split_yuv(y0)
                Y1, U1, V1 = self._split_yuv(y1)
                UV0, UV1 = torch.cat([U0, V0], 1), torch.cat([U1, V1], 1)
        with prof.stage("st.level_grid", gpu=True):
            gf = self._level_grid(R)                                 # (1,H,W,2)
        if seam_ahead is not None:
            with prof.stage("st.seam_wait"):                         # the worker is behind
                res = seam_ahead.result()
            self._sp_seam_apply(res)
        elif seam_flow:
            self._sp_seam_gpu(Y0, Y1, auto=(seam_flow == "auto"))
        elif self._band_dirty:
            self._sp_band_restore()
        fw, fh = float(self.fw), float(self.fh)
        to_grid = self._sp["to_grid"]
        gsb = lambda img, grid: F.grid_sample(img, grid, mode="bilinear",
                                              align_corners=True, padding_mode="border")
        planes = []
        with prof.stage("st.sample", gpu=True):
            for i, (Y, UV) in enumerate(((Y0, UV0), (Y1, UV1))):
                m = gsb(g["maps"][i], gf)                            # (1,C,H,W): lens px (+gain)
                Ys = self._sample_luma(Y, to_grid(m[:, :2], 2.0 / (fw - 1), 2.0 / (fh - 1), 0.0))
                # chroma reads the same map at the decimated grid: the
                # stride-2 slice of the full-res gather is that sample
                # exactly (4:2:0 "left" siting as in _sp_sample_lens)
                mh = m[:, :, ::2, ::2]
                UVs = F.grid_sample(UV, to_grid(mh[:, :2].contiguous(), 1.0 / (fw / 2 - 1),
                                                1.0 / (fh / 2 - 1), 0.5),
                                    mode="bilinear", align_corners=True, padding_mode="zeros")
                if g["lsc"]:
                    Ys = (Ys - self.y_lo) * m[:, 2:3] + self.y_lo
                    UVs = (UVs - 512.0) * mh[:, 2:3] + 512.0
                planes.append((Ys, UVs))
                del m, mh
        (Ya, UVa), (Yb, UVb) = planes
        with prof.stage("st.blend", gpu=True):
            if seam_flow:
                wcs = gsb(g["wc"], gf)                               # (1,2,H,W)
                w = wcs[:, :1]
                Y = torch.lerp(Yb, Ya, w).add_(wcs[:, 1:2])
            else:
                w = gsb(g["wc"][:, :1], gf)
                Y = torch.lerp(Yb, Ya, w)
            UV = torch.lerp(UVb, UVa, F.avg_pool2d(w, 2))            # as the two-pass w3h
        return Y, UV

    def _sp_band_grid(self, g):
        """Level grid (1,h,w,2) -> grid over a (bh, W+1) band field, zero outside."""
        sp = self._sp
        gy = (g[..., 1] + 1.0) * sp["band_scale"] + sp["band_shift"]
        return torch.stack([g[..., 0], gy], -1)

    def _sp_pad_band(self, t):
        """(1,C,bh,W) band field -> (1,C,bh,W+1) with the wrap column."""
        return torch.cat([t, t[:, :, :, :1]], 3).contiguous()

    def _sp_sample_lens(self, Y, UV, i, g, gh):
        """Sample lens ``i`` once at rig grids g (full) / gh (half-res chroma)."""
        sp = self._sp
        fw, fh = float(self.fw), float(self.fh)
        to_grid = sp["to_grid"]
        uv = F.grid_sample(sp["uv"][i], g, mode="bilinear", align_corners=True,
                           padding_mode="border")                   # (1,2,H,W) lens px
        gl = to_grid(uv, 2.0 / (fw - 1), 2.0 / (fh - 1), 0.0)
        Ys = self._sample_luma(Y, gl)
        uvh = F.grid_sample(sp["uv"][i], gh, mode="bilinear", align_corners=True,
                            padding_mode="border")
        # 4:2:0 chroma, MPEG-2 "left" siting: chroma sample (i, j) sits at
        # luma (2i, 2j + 0.5), so luma px (u, v) -> chroma px (u/2, (v-0.5)/2).
        glh = to_grid(uvh, 1.0 / (fw / 2 - 1), 1.0 / (fh / 2 - 1), 0.5)
        UVs = F.grid_sample(UV, glh, mode="bilinear", align_corners=True,
                            padding_mode="zeros")
        if sp["lsc"] is not None:
            gain = F.grid_sample(sp["lsc"][i], g, mode="bilinear", align_corners=True,
                                 padding_mode="border")
            gainh = gain[:, :, ::2, ::2]
            Ys = (Ys - self.y_lo) * gain + self.y_lo
            UVs = (UVs - 512.0) * gainh + 512.0
        return Ys, UVs

    def _sp_seam_fields(self, Y0, UV0, Y1, UV1, auto: bool):
        """Run the seam stack on band-only rig warps; return fields to apply.

        Returns None (nothing engaged), else a dict with ``flow`` (two
        (1,2,bh,W+1) morph offsets in rig px, already ramped by the blend
        weights, or None), ``photo`` (lut_t (1024,), (1,1,bh,W+1) ramped
        spatial offset, (1,1,bh,W+1) ramp) or None, and ``wd`` (the
        (1,1,bh,W+1) dynamic-minus-static weight delta) or None.
        """
        if self._sf is None:
            self._sf_init()
        r0, r1 = self._sf_rows
        gs = lambda img, grid: F.grid_sample(img, grid, mode="bilinear",
                                             align_corners=True, padding_mode="border")
        prof = _profile.active()
        # band-only rig warps (bilinear: the detectors were tuned on it)
        with prof.stage("st.seam_warp", gpu=True):
            Ya = gs(Y0, self.grid[0][:, r0:r1])
            Yb = gs(Y1, self.grid[1][:, r0:r1])
            an4, bn4 = F.avg_pool2d(Ya, (1, 4)), F.avg_pool2d(Yb, (1, 4))
            pre = self._band_mismatch(Ya, Yb)                        # host sync
        with prof.stage("st.seam_est", gpu=True):                    # download + CPU
            est = self._seam_estimate(an4, bn4, auto, pre=pre)
        with prof.stage("st.seam_fields", gpu=True):
            out, morphed = self._sp_fields_from_estimate(est, Ya, Yb)
        if morphed is not None:
            with prof.stage("st.seam_dp", gpu=True):                 # download + CPU
                out["wd"] = self._sp_dynamic_seam_cpu(*morphed)
        return out

    def _sp_fields_from_estimate(self, est, Ya, Yb):
        """Device fields from the CPU estimate (photometric + flow morph).

        Returns ``(fields | None, (Ma, Mb) | None)``: the morphed band crops
        feed the dynamic seam when the flow engaged.
        """
        from .constants import SEAM_FLOW_MAX_SHIFT_PX
        sf = self._sf
        r0, r1 = self._sf_rows
        bh, W = r1 - r0, self.W
        gs = lambda img, grid: F.grid_sample(img, grid, mode="bilinear",
                                             align_corners=True, padding_mode="border")
        out = {"flow": None, "photo": None, "wd": None}
        ramp = sf["ramp"]                                            # (bh,1)
        if est["photo"] is not None:
            lut_t, sp = est["photo"]
            sp = F.interpolate(sp, size=(bh, W), mode="bilinear", align_corners=False)
            out["photo"] = (lut_t, self._sp_pad_band(sp * ramp),
                            self._sp_pad_band(ramp.expand(bh, W)[None, None]))
            for plane, sgn in ((Ya, 1.0), (Yb, -1.0)):
                plane += sgn * (lut_t[plane.clamp(0, 1023).long()] + sp[0, 0]) * ramp
        if est["flow"] is None:
            return (out if out["photo"] is not None else None), None
        f01s, f10s, sh, sw = est["flow"]

        def up_px(f):
            t = torch.from_numpy(np.ascontiguousarray(f)).to(self.dev)
            t = t.permute(2, 0, 1).unsqueeze(0)                      # (1,2,sh,sw)
            t = F.interpolate(t, size=(bh, W), mode="bilinear", align_corners=False)
            fx = (t[:, 0] * (W / sw)).clamp(-SEAM_FLOW_MAX_SHIFT_PX, SEAM_FLOW_MAX_SHIFT_PX)
            fy = (t[:, 1] * (bh / sh)).clamp(-SEAM_FLOW_MAX_SHIFT_PX, SEAM_FLOW_MAX_SHIFT_PX)
            return torch.stack([fx, fy], 1)                         # (1,2,bh,W) px

        if self.seam_morph == "corrected":
            f01s, f10s = f10s, f01s
        o01 = up_px(f01s) * sf["t0"]
        o10 = up_px(f10s) * sf["t1"]
        out["flow"] = (self._sp_pad_band(o01), self._sp_pad_band(o10))
        # the dynamic seam needs the MORPHED band disagreement: morph the band
        # crops (crop-local grid) the way the two-pass path morphs the planes
        ys = torch.linspace(-1.0, 1.0, bh, device=self.dev)
        xs = torch.linspace(-1.0, 1.0, W, device=self.dev)
        gy, gx = torch.meshgrid(ys, xs, indexing="ij")
        base = torch.stack([gx, gy], -1).unsqueeze(0)
        to_n = lambda o: torch.stack([o[:, 0] * (2.0 / (W - 1)),
                                      o[:, 1] * (2.0 / (bh - 1))], -1)
        Ma = gs(Ya, base + to_n(o01))
        Mb = gs(Yb, base + to_n(o10))
        return out, (Ma, Mb)

    def _sp_dynamic_seam_cpu(self, Ma, Mb):
        """Dynamic-minus-static weight delta (1,1,bh,W+1): the DP on the host."""
        from .stitcher import seam_gate, seam_path
        from .constants import SEAM_DYN_FEATHER_PX
        r0, r1 = self._sf_rows
        bh, W = r1 - r0, self.W
        d4 = F.avg_pool2d((Ma - Mb).abs(), (1, 4))[0, 0]
        cost = d4.cpu().numpy().astype(np.float32) * 0.25           # 10-bit -> 8-bit
        self.seam_stats["post"] = float(cost[self._sf_inner4].mean() * 4.0)
        seam = seam_path(np.where(self._sf_inner4, cost, 1e6).astype(np.float32), W)
        gate = seam_gate(cost, self._sf_inner4, W)
        seam_t = torch.from_numpy(seam).to(self.dev)
        g_t = torch.from_numpy(gate).to(self.dev)[None, :]
        yy = torch.arange(bh, device=self.dev, dtype=torch.float32)[:, None]
        wd = (0.5 + (seam_t[None, :] - yy) / SEAM_DYN_FEATHER_PX).clamp(0, 1)
        if not self._sf_cam0_top:
            wd = 1.0 - wd
        wstat = self.w3[0, 0, r0:r1]
        wd = g_t * wd + (1.0 - g_t) * wstat
        return self._sp_pad_band((wd - wstat)[None, None])

    def _stitch_single_pass(self, y0, y1, R: np.ndarray, seam_flow=False, seam_ahead=None):
        """One interpolation per lens per output pixel (see the notes above).

        The seam fields are applied SPARSELY: only output pixels whose rig
        coordinate falls inside the band (13-30% of the sphere, a ring)
        gather the flow/photometric/dynamic-weight fields, via point grids
        and index_put. Dense application cost ~8 full-frame gathers (+290
        ms on an M3 whose GPU one 8K frame already saturates); sparse is a
        nonzero() plus work proportional to the band.
        """
        if self.seam_engine == "gpu":
            return self._stitch_single_pass_gpu(y0, y1, R, seam_flow=seam_flow,
                                                seam_ahead=seam_ahead)
        if self._sp is None:
            self._sp_init()
        prof = _profile.active()
        with prof.stage("st.split", gpu=True):
            Y0, U0, V0 = self._split_yuv(y0)
            Y1, U1, V1 = self._split_yuv(y1)
            UV0, UV1 = torch.cat([U0, V0], 1), torch.cat([U1, V1], 1)
        with prof.stage("st.level_grid", gpu=True):
            gf = self._level_grid(R)                                 # (1,H,W,2)
        fields = None
        if seam_flow:
            fields = self._sp_seam_fields(Y0, UV0, Y1, UV1, auto=(seam_flow == "auto"))
        H, W = self.H, self.W
        band = None
        if fields is not None:
            with prof.stage("st.band_index", gpu=True):              # nonzero: host sync
                gb = self._sp_band_grid(gf)                          # (1,H,W,2)
                inb = gb[0, :, :, 1].abs() <= 1.0
                ys, xs = inb.nonzero(as_tuple=True)
                if ys.numel():
                    pts = gb[0][ys, xs].view(1, 1, -1, 2)            # (1,1,N,2)
                    at = lambda t: F.grid_sample(t, pts, mode="bilinear",
                                                 align_corners=True,
                                                 padding_mode="zeros")[0, :, 0]   # (C,N)
                    band = (ys, xs, at)
        planes = []
        with prof.stage("st.sample", gpu=True):
            for i, (Y, UV) in enumerate(((Y0, UV0), (Y1, UV1))):
                g = gf
                if band is not None and fields["flow"] is not None:
                    ys, xs, at = band
                    off = at(fields["flow"][i])                      # (2,N) rig px
                    g = gf.clone()
                    g[0, ys, xs, 0] += off[0] * (2.0 / W)
                    g[0, ys, xs, 1] += off[1] * (2.0 / H)
                gh = g[:, ::2, ::2, :].contiguous()
                planes.append(self._sp_sample_lens(Y, UV, i, g, gh))
        (Ya, UVa), (Yb, UVb) = planes
        with prof.stage("st.blend", gpu=True):
            if band is not None and fields["photo"] is not None:
                ys, xs, at = band
                lut_t, sp_f, ramp_f = fields["photo"]
                spf, rmp = at(sp_f)[0], at(ramp_f)[0]                # (N,)
                ya, yb = Ya[0, 0, ys, xs], Yb[0, 0, ys, xs]
                Ya[0, 0, ys, xs] = ya + (lut_t[ya.clamp(0, 1023).long()] * rmp + spf)
                Yb[0, 0, ys, xs] = yb - (lut_t[yb.clamp(0, 1023).long()] * rmp + spf)
            w = F.grid_sample(self._sp["w"], gf, mode="bilinear", align_corners=True,
                              padding_mode="border")
            if band is not None and fields["wd"] is not None:
                ys, xs, at = band
                w[0, 0, ys, xs] += at(fields["wd"])[0]
            Y = torch.lerp(Yb, Ya, w)
            UV = torch.lerp(UVb, UVa, F.avg_pool2d(w, 2))  # as the two-pass w3h
        return Y, UV

    def _spatial_gain(self, Ya, Yb, max_gain: float):
        """Smooth luma gain field from the overlap, at low res.

        Returns the global luma gain ``gl`` (scalar), the low-res ``lit`` mask,
        its sum ``den``, and the four upsampled scalar spatial gain maps
        (full/half res, for image a/b): g = exp(-/+ 0.5 * logratio).
        """
        lo, hi = np.log(1 / max_gain), np.log(max_gain)
        thr = 6.0 * 1023.0 / 255.0
        a_s = F.avg_pool2d(Ya, 8)
        b_s = F.avg_pool2d(Yb, 8)
        lit = ((self.ov8 > 0.5) & (a_s > thr) & (b_s > thr)).float()
        den = lit.sum().clamp_min(1)
        lma = (a_s * lit).sum()
        lmb = (b_s * lit).sum()
        ratio = torch.where((lma > 1e-3) & (lmb > 1e-3), lmb / lma,
                            torch.ones((), device=self.dev))
        gl = ratio.sqrt().clamp(1 / max_gain, max_gain)
        logr = torch.log(((a_s * gl) / (b_s / gl).clamp_min(1e-3)).clamp(1e-3, 1e3)) * lit
        num = F.avg_pool2d(logr, 4)
        dn = F.avg_pool2d(lit, 4).clamp_min(1e-6)
        num = F.avg_pool2d(num, 15, 1, 7)
        dn = F.avg_pool2d(dn, 15, 1, 7).clamp_min(1e-6)
        lr = (num / dn).clamp(lo, hi)
        s0, s1 = torch.exp(-0.5 * lr), torch.exp(0.5 * lr)
        up = lambda s, sz: F.interpolate(s, size=sz, mode="bilinear", align_corners=False)
        full, half = (self.H, self.W), (self.H // 2, self.W // 2)
        return gl, lit, den, a_s, b_s, (up(s0, full), up(s0, half),
                                        up(s1, full), up(s1, half))

    def _scale_centred(self, Y, UV, gY, gUV):
        """Apply a (broadcastable) gain to centred Y and UV planes."""
        lo = self.y_lo
        return (Y - lo) * gY + lo, (UV - 512.0) * gUV + 512.0

    def _expose_luma(self, Ya, UVa, Yb, UVb, max_gain=1.6):
        """Luma-only exposure: one scalar gain field per image (the default)."""
        gl, _, _, _, _, (s0f, s0h, s1f, s1h) = self._spatial_gain(Ya, Yb, max_gain)
        Ya, UVa = self._scale_centred(Ya, UVa, gl * s0f, gl * s0h)
        Yb, UVb = self._scale_centred(Yb, UVb, (1 / gl) * s1f, (1 / gl) * s1h)
        return Ya, UVa, Yb, UVb

    def _apply_wb(self, Y, UV, C, sf, sh):
        """Scalar spatial gain s(x,y) then a constant per-channel matrix C, in YUV.

        C = M @ diag(gain) @ M^-1 is the RGB per-channel gain expressed in centred
        YUV. The Y cross-terms need chroma at full res; that correction is tiny and
        smooth, so the half-res U/V are bilinear-upsampled just for it.
        """
        lo = self.y_lo
        y = Y - lo
        u = UV[:, 0:1] - 512.0
        v = UV[:, 1:2] - 512.0
        # Y's chroma cross-term is a single smooth channel; build it at half res
        # and upsample once (rather than upsampling U and V separately).
        cross = F.interpolate(C[0, 1] * u + C[0, 2] * v, size=(self.H, self.W),
                              mode="bilinear", align_corners=False)
        yh = F.avg_pool2d(y, 2)
        yp = C[0, 0] * y + cross
        up = C[1, 0] * yh + C[1, 1] * u + C[1, 2] * v
        vp = C[2, 0] * yh + C[2, 1] * u + C[2, 2] * v
        return yp * sf + lo, torch.cat([up * sh + 512.0, vp * sh + 512.0], 1)

    def _expose_wb(self, Ya, UVa, Yb, UVb, max_gain=1.6):
        """Per-channel white-balance exposure (opt-in): luma spatial gain plus a
        constant per-channel gain, matching the RGB path's lens-colour match."""
        _, lit, den, a_s, b_s, (s0f, s0h, s1f, s1h) = self._spatial_gain(Ya, Yb, max_gain)
        # per-channel global gain from the low-res overlap, in RGB
        UVa_s, UVb_s = F.avg_pool2d(UVa, 4), F.avg_pool2d(UVb, 4)   # UV half -> 1/8

        def to_rgb(Ys, UVs):
            y, u, v = Ys - self.y_lo, UVs[:, 0:1] - 512.0, UVs[:, 1:2] - 512.0
            return torch.cat([1.164384 * y + 1.792741 * v,
                              1.164384 * y - 0.213249 * u - 0.532909 * v,
                              1.164384 * y + 2.112402 * u], 1)

        ma = (to_rgb(a_s, UVa_s) * lit).sum((0, 2, 3)) / den
        mb = (to_rgb(b_s, UVb_s) * lit).sum((0, 2, 3)) / den
        ratio = torch.where((ma > 1e-3) & (mb > 1e-3), mb / ma, torch.ones_like(ma))
        ga = ratio.sqrt().clamp(1 / max_gain, max_gain)            # (3,) per channel
        Ca = self._M @ torch.diag(ga) @ self._Minv
        Cb = self._M @ torch.diag(1.0 / ga) @ self._Minv
        Ya, UVa = self._apply_wb(Ya, UVa, Ca, s0f, s0h)
        Yb, UVb = self._apply_wb(Yb, UVb, Cb, s1f, s1h)
        return Ya, UVa, Yb, UVb

    def _pack_p010(self, Y, UV):
        """(Y (1,1,H,W), UV (1,2,H/2,W/2)) -> p010le planes, top-aligned uint16.

        +0.5-truncate == round-half-up for these positive values (1 LSB of
        16-bit at exact ties vs round-half-even); skips the separate round
        and second clamp kernels. Range is guaranteed by the first clamp.
        The float math is torch.compile-fused; the cast goes straight to
        uint16 where the backend supports it (halves the D2H bytes vs int32).
        """
        prof = _profile.active()
        with prof.stage("st.pack", gpu=True):
            Yp, UVp = self._pack_fused(Y, UV)
            if self._u16:
                Yp, UVp = Yp.to(torch.uint16), UVp.to(torch.uint16)
            else:
                Yp, UVp = Yp.to(torch.int32), UVp.to(torch.int32)
        with prof.stage("st.d2h", gpu=True):             # synchronous fetch
            if self._u16:
                return Yp.cpu().numpy(), UVp.cpu().numpy()
            to = lambda t: t.cpu().numpy().astype(np.uint16)
            return to(Yp), to(UVp)

    def _stitch_dev(self, y0: np.ndarray, y1: np.ndarray, R: np.ndarray,
                    exposure: bool = False, wb: bool = False, rs=None,
                    seam_flow=False, seam_ahead=None):
        """The full stitch, minus the device->host fetch: (Y, UV) on-device."""
        if self.single_pass and not exposure and (rs is None or self.rs_tau is None):
            # The exposure matcher and the RS grids work on full rig panos,
            # which the single-pass path never materialises; they fall back
            # to the two-pass stitch (both are off by default).
            return self._stitch_single_pass(y0, y1, R, seam_flow=seam_flow,
                                            seam_ahead=seam_ahead)
        if rs is not None and self.rs_tau is not None:
            th = torch.from_numpy(np.ascontiguousarray(rs[0])).to(self.dev)
            rs = (th, rs[1], rs[2])
        else:
            rs = None
        prof = _profile.active()
        with prof.stage("st.warp", gpu=True):
            Ya, UVa = self._warp_planes(y0, 0, rs)
            Yb, UVb = self._warp_planes(y1, 1, rs)
        sfw = None
        if seam_flow:
            with prof.stage("st.seam", gpu=True):        # two-pass seam stack (CPU est.)
                Ya, UVa, Yb, UVb, wd, wdh = self._seam_flow_apply(
                    Ya, UVa, Yb, UVb, auto=(seam_flow == "auto"))
            sfw = (wd, wdh) if wd is not None else None
        if exposure:
            expose = self._expose_wb if wb else self._expose_luma
            Ya, UVa, Yb, UVb = expose(Ya, UVa, Yb, UVb)
        with prof.stage("st.blend", gpu=True):
            Y = torch.lerp(Yb, Ya, self.w3)   # fused blend (see blend())
            UV = torch.lerp(UVb, UVa, self.w3h)
            if sfw is not None:               # narrow dynamic seam in the band
                r0, r1 = self._sf_rows
                Y[:, :, r0:r1] = torch.lerp(Yb[:, :, r0:r1], Ya[:, :, r0:r1], sfw[0])
                UV[:, :, r0 // 2:r1 // 2] = torch.lerp(UVb[:, :, r0 // 2:r1 // 2],
                                                       UVa[:, :, r0 // 2:r1 // 2], sfw[1])
        if not np.allclose(R, np.eye(3), atol=1e-9):
            with prof.stage("st.level", gpu=True):
                gf = self._level_grid(R)
                gh = gf[:, ::2, ::2, :].contiguous()
                Y = F.grid_sample(Y, gf, mode="bilinear", align_corners=True,
                                  padding_mode="border")
                UV = F.grid_sample(UV, gh, mode="bilinear", align_corners=True,
                                   padding_mode="border")
        return Y, UV

    def stitch_yuv(self, y0: np.ndarray, y1: np.ndarray, R: np.ndarray,
                   exposure: bool = False, wb: bool = False, rs=None,
                   seam_flow=False, seam_ahead=None):
        """Stitch a 10-bit YUV fisheye pair -> p010le planes (Y, UV) for encode.

        ``wb=True`` uses the per-channel white-balance exposure match (matches the
        two lenses' colour, ~15ms/frame dearer); the default luma-only match is
        the shipping path. ``rs`` = (theta (S,3), t0, scale) enables per-pixel
        rolling-shutter correction (pipeline.Stitcher360.rs_args_for).
        ``seam_flow``: True runs the full seam stack every frame (photometric
        match + flow morph + gated dynamic seam); "auto" runs a cheap
        per-frame detector and engages each part only when needed (the
        recommended default - see constants.SEAM_AUTO_*); False = static
        blend only.
        """
        return self._pack_p010(*self._stitch_dev(y0, y1, R, exposure, wb, rs,
                                                 seam_flow=seam_flow,
                                                 seam_ahead=seam_ahead))

    @property
    def async_d2h(self) -> bool:
        """True when ``stitch_yuv_async`` is available (CUDA + uint16 cast)."""
        return self.dev.type == "cuda" and self._u16

    def input_pool(self, slots: int | None = None) -> "PinnedInputPool | None":
        """A pinned staging pool for the decoder to fill (CUDA p010 path only).

        Pass its ``alloc`` to ``iter_pairs``; None where it wouldn't help.
        """
        if self.dev.type != "cuda" or not self.input_p010:
            return None
        return PinnedInputPool(self.fh, self.fw, slots)

    def _ensure_async(self, slots: int | None = None):
        if self._down_stream is None:
            import queue as _queue
            from .constants import ASYNC_D2H_SLOTS
            slots = ASYNC_D2H_SLOTS if slots is None else slots
            self._down_stream = torch.cuda.Stream()
            self._out_pool = _queue.Queue()
            for _ in range(slots):
                self._out_pool.put(
                    (torch.empty((self.H, self.W), dtype=torch.uint16).pin_memory(),
                     torch.empty((self.H // 2, self.W), dtype=torch.uint16).pin_memory()))

    def abandon_async(self) -> None:
        """After a failed conversion: wait for the device, forget the D2H slots.

        Frames of the failed run that were never released still hold pinned
        slots of the pool; this stitcher is kept for the next file
        (``reuse``), which would find the pool short and wait on it forever
        (``st.wait_slot``). The next ``stitch_yuv_async`` builds a fresh pool
        and stream. The device is synchronised first, so no copy is still
        writing into a slot when its memory goes.
        """
        try:
            if self.dev.type == "cuda":
                torch.cuda.synchronize(self.dev)
            elif self.dev.type == "mps":
                torch.mps.synchronize()
        finally:
            self._out_pool = None
            self._down_stream = None

    def stitch_yuv_async(self, y0: np.ndarray, y1: np.ndarray, R: np.ndarray,
                         exposure: bool = False, wb: bool = False, rs=None,
                         seam_flow=False, seam_ahead=None):
        """``stitch_yuv``, but the D2H copy runs on a side stream (CUDA only).

        The packed planes are copied into pinned host memory by the copy
        engine while the default stream starts the next frame's kernels —
        on MPS the single kernel queue forbids this, on CUDA it hides the
        whole fetch (~26 ms pageable at 8K on PCIe V100). Returns a handle:
        ``planes()`` blocks until the copy lands, ``release()`` returns the
        pinned slot to the pool. Backpressure comes from the slot pool —
        callers must release each handle after consuming it.
        """
        prof = _profile.active()
        Y, UV = self._stitch_dev(y0, y1, R, exposure, wb, rs,
                                 seam_flow=seam_flow, seam_ahead=seam_ahead)
        with prof.stage("st.pack", gpu=True):
            Yp, UVp = self._pack_fused(Y, UV)
            Yd, UVd = Yp.to(torch.uint16), UVp.to(torch.uint16)
        self._ensure_async()
        with prof.stage("st.wait_slot"):                 # all pinned D2H slots in use
            slot = self._out_pool.get()
        with prof.stage("st.d2h_launch"):
            done = torch.cuda.Event()
            self._down_stream.wait_stream(torch.cuda.current_stream())
            with torch.cuda.stream(self._down_stream):
                slot[0].copy_(Yd, non_blocking=True)
                slot[1].copy_(UVd, non_blocking=True)
                done.record()
        return _AsyncPlanes(self._out_pool, slot, done, (Yd, UVd))


def p010_to_bgr(Y: np.ndarray, UV: np.ndarray) -> np.ndarray:
    """Convert stitch_yuv's p010le planes to 8-bit BGR (BT.709 limited range).

    Convenience for consumers that want stills or previews from the GPU
    stitch without knowing the p010 layout (top-aligned uint16, interleaved
    half-res chroma). For video, feed the planes to the encoder untouched.
    """
    import cv2
    h, w = Y.shape
    Yf = Y.astype(np.float32) / 64.0
    UVf = UV.astype(np.float32) / 64.0
    U = cv2.resize(UVf[:, 0::2], (w, h))
    V = cv2.resize(UVf[:, 1::2], (w, h))
    y, u, v = Yf - 64.0, U - 512.0, V - 512.0
    bgr = np.stack([1.164384 * y + 2.112402 * u,
                    1.164384 * y - 0.213249 * u - 0.532909 * v,
                    1.164384 * y + 1.792741 * v], -1)
    return np.clip(bgr / 1023.0 * 255.0, 0, 255).astype(np.uint8)


__all__ = ["available", "pick_device", "GpuStitcher", "p010_to_bgr"]
