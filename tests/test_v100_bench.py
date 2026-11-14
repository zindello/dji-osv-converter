"""tools/v100_bench.py: everything that runs without an NVIDIA card, for real.

The benchmark itself can only run on the card. Its first run there stopped
in the preflight on a PyAV call that had only ever been stubbed, so these
tests use the real thing wherever a card is not needed: real PyAV frames
and a real hardware encoder where the host has one, the real package
modules for the harness's switches and argument names, real child
processes, the real profile for the report, and the real ``nvidia-ml-py``
when it is installed. Only NVML's answers and the conversion itself are
faked, and the tests that fake them say so.
"""

import contextlib
import functools
import importlib.util
import inspect
import io
import json
import os
import signal
import subprocess
import sys
import tempfile
import textwrap
import time
import types
import unittest
from fractions import Fraction
from pathlib import Path
from unittest import mock

import av
import numpy as np

try:
    import torch
except Exception:                     # pragma: no cover
    torch = None

from dji_osv_converter import decode, nvdec, profile, seam_gpu, video

ROOT = Path(__file__).resolve().parent.parent
TOOL = ROOT / "tools" / "v100_bench.py"
_spec = importlib.util.spec_from_file_location("v100_bench", TOOL)
vb = importlib.util.module_from_spec(_spec)
_spec.loader.exec_module(vb)

NVIDIA = sys.platform == "linux" and Path("/dev/nvidiactl").exists()
HAVE_PYNVML = importlib.util.find_spec("pynvml") is not None
W8K, H8K = vb.PRODUCTION["width"], vb.PRODUCTION["height"]


def _hw_hevc_encoder():
    """A hardware HEVC encoder this host really has (takes p010le), or None."""
    for codec in ("hevc_nvenc",) if NVIDIA else ("hevc_videotoolbox",):
        try:
            av.codec.Codec(codec, "w")
        except Exception:
            continue
        if codec == "hevc_videotoolbox" and sys.platform != "darwin":
            continue
        return codec
    return None


def _fake_pynvml(count=1, dec=40.0, enc=30.0):
    """NVML's answers, faked (names and return shapes as nvidia-ml-py has them;
    ``TestRealPynvml`` checks those against the real module)."""
    m = types.ModuleType("pynvml")
    m.NVMLError = type("NVMLError", (Exception,), {})
    m.nvmlInit = lambda: None
    m.nvmlDeviceGetCount = lambda: count
    m.nvmlDeviceGetHandleByIndex = lambda i: i
    m.nvmlDeviceGetName = lambda h: "Tesla V100-PCIE-16GB"
    m.nvmlDeviceGetUUID = lambda h: f"GPU-fake-{h}"
    m.nvmlSystemGetDriverVersion = lambda: "580.178.04"
    m.nvmlDeviceGetMemoryInfo = lambda h: types.SimpleNamespace(used=551 * 2 ** 20)
    m.nvmlDeviceGetUtilizationRates = lambda h: types.SimpleNamespace(gpu=80, memory=35)
    m.nvmlDeviceGetEncoderUtilization = lambda h: [enc, 500]
    m.nvmlDeviceGetDecoderUtilization = lambda h: [dec, 500]
    m.nvmlDeviceGetEncoderStats = lambda h: [3, 30, 1000]
    return m


def _real_result(mode="events", **notes):
    """A variant's result built by the real profile, as ``run_conversion`` builds it."""
    p = profile.Profile(mode=mode, warmup=1)
    for _ in range(4):
        p.frame_begin()
        with p.stage("decode.nvdec"):
            time.sleep(0.001)
        with p.stage("main.stitch"):
            time.sleep(0.002)
        p.frame_end()
    cfg = dict(device="cuda:0", codec="hevc_nvenc", decode="cuda", enc_sessions=3)
    cfg.update(notes)
    p.note(**cfg)
    rep = p.finish()
    return {"profile": rep, "memory": profile.memory_report(None), "total_s": 1.25,
            "table": profile.format_table(rep), "out_bytes": 50 * 2 ** 20}


def _run_main(argv, pynvml):
    """``main()`` with NVML faked; returns (exit code or SystemExit code, stdout, stderr)."""
    out, err = io.StringIO(), io.StringIO()
    with mock.patch.dict(sys.modules, {"pynvml": pynvml}), \
            mock.patch.object(sys, "argv", ["v100_bench.py", *argv]), \
            contextlib.redirect_stdout(out), contextlib.redirect_stderr(err):
        try:
            code = vb.main()
        except SystemExit as e:
            code = e.code
    return code, out.getvalue(), err.getvalue()


class TestTestFrame(unittest.TestCase):
    """The encoder's test frame: real PyAV, no encoder needed."""

    def test_8k_p010_frame_is_built_and_filled(self):
        fr = vb.p010_test_frame(W8K, H8K, level=300)
        self.assertEqual((fr.format.name, fr.width, fr.height), ("p010le", W8K, H8K))
        y, uv = (np.frombuffer(pl, np.uint16).reshape(pl.height, pl.line_size // 2)
                 for pl in fr.planes)
        self.assertEqual(y.shape[0], H8K)
        self.assertEqual(uv.shape[0], H8K // 2)
        self.assertTrue((y[:, :W8K] == 300 << 6).all())
        self.assertTrue((uv[:, :W8K] == 512 << 6).all())

    def test_it_is_the_converters_own_builder(self):
        """The harness must build its frame the way convert() does."""
        with mock.patch.object(video, "_p010_av_frame", wraps=video._p010_av_frame) as spy:
            vb.p010_test_frame(64, 32)
        self.assertEqual(spy.call_count, 1)
        self.assertIn("return _p010_av_frame(width, height, planes)",
                      inspect.getsource(video._convert_run))

    def test_builder_copies_the_planes(self):
        """Odd line sizes and both plane sources (numpy, CPU tensors)."""
        rng = np.random.default_rng(0)
        for w, h in ((64, 32), (250, 130), (1918, 1078)):
            Y = (rng.integers(0, 1024, (h, w)) << 6).astype(np.uint16)
            UV = (rng.integers(0, 1024, (h // 2, w)) << 6).astype(np.uint16)
            sources = [(Y, UV)]
            if torch is not None:
                sources.append((torch.from_numpy(Y), torch.from_numpy(UV)))
            for planes in sources:
                fr = video._p010_av_frame(w, h, planes)
                got = [np.frombuffer(pl, np.uint16).reshape(pl.height, pl.line_size // 2)
                       for pl in fr.planes]
                np.testing.assert_array_equal(got[0][:, :w], Y)
                np.testing.assert_array_equal(got[1][:, :w], UV)

    def test_encode_probe_with_a_real_hardware_encoder(self):
        codec = _hw_hevc_encoder()
        if codec is None:
            self.skipTest("no hardware HEVC encoder on this host")
        self.assertGreater(vb.encode_probe(codec, W8K, H8K), 0)

    def test_encode_probe_without_the_encoder(self):
        with self.assertRaises(Exception) as cm:
            vb.encode_probe("no_such_encoder", 64, 32)
        self.assertIn("no_such_encoder", str(cm.exception))


class TestAgainstThePackage(unittest.TestCase):
    """The names and arguments the harness uses exist in the real package."""

    def test_every_variant_is_sound(self):
        self.assertEqual(vb.static_problems(list(vb.VARIANTS)), [])

    def test_a_wrong_argument_switch_or_name_is_named(self):
        bad = dict(vb.VARIANTS, typo=("", {"seam_engin": "cpu"}, {"dp_blok": 16}))
        with mock.patch.object(vb, "VARIANTS", bad), \
                mock.patch.object(vb, "PACKAGE_NAMES", vb.PACKAGE_NAMES + (("video", "nope"),)):
            got = vb.static_problems(["new", "typo"])
        self.assertEqual(len(got), 3)
        self.assertTrue(any("video.nope" in g for g in got))
        self.assertTrue(any("variant typo" in g and "seam_engin" in g for g in got))
        self.assertTrue(any("variant typo" in g and "dp_blok" in g for g in got))

    def test_variants_are_production_plus_overrides(self):
        self.assertEqual(vb.PRODUCTION["levelling"], "rocksteady_horizon")
        self.assertFalse(vb.PRODUCTION["allow_software"])
        self.assertEqual(vb.VARIANTS["baseline"][1], {"seam_engine": "cpu"})
        self.assertEqual(vb.VARIANTS["new"][1], {})
        self.assertIs(vb.VARIANTS["new_seam_off"][1]["seam_flow"], False)
        for name in vb.DEFAULT:
            self.assertIn(name, vb.VARIANTS)
        kw = vb.convert_kwargs("new", 450, 7)
        self.assertEqual(kw, dict(vb.PRODUCTION, start=7, count=450, profile=True))
        kw = vb.convert_kwargs("baseline_sync", 10, 0, dict(vb.PRODUCTION, codec="x"))
        self.assertEqual((kw["profile"], kw["seam_engine"], kw["codec"]), ("sync", "cpu", "x"))

    def test_the_profile_carries_what_the_checks_read(self):
        note = inspect.getsource(video._convert_run)
        note = note[note.index("prof.note("):]
        keys = {"device", "codec", "decode"}
        for _d, over, _sw in vb.VARIANTS.values():
            keys |= set(over) - {"profile"}
        for key in sorted(keys):
            self.assertIn(f"{key}=", note, key)
        self.assertIn('"decode.nvdec"', inspect.getsource(nvdec.cuda_worker))
        self.assertIn('"decode.nvdec"', inspect.getsource(nvdec.cuvid_worker))
        self.assertIn('"decode.hw"', inspect.getsource(decode))
        mem = inspect.getsource(profile.memory_report)
        report = inspect.getsource(vb.write_report)
        for key in ("peak_rss_mib", "gpu_peak_alloc_mib", "gpu_peak_reserved_mib"):
            self.assertIn(key, mem)
            self.assertIn(key, report)


class TestSwitches(unittest.TestCase):
    """The harness-only switches, set on the real modules."""

    def test_decode_switch_replaces_what_convert_reads(self):
        self.assertIn("gpu_decode_fmt", video._convert_run.__code__.co_names)
        applied = []
        with mock.patch.object(video, "gpu_decode_fmt", video.gpu_decode_fmt):
            vb.apply_switches({"decode": "p010le"}, applied)
            self.assertEqual(vb.switch_problems({"decode": "p010le"}, applied),
                             ["the harness switch decode='p010le' was never reached "
                              "by the conversion"])
            self.assertEqual(video.gpu_decode_fmt(True, "/some/clip.OSV"), "p010le")
            self.assertEqual(vb.switch_problems({"decode": "p010le"}, applied), [])
        self.assertIs(video.gpu_decode_fmt, decode.gpu_decode_fmt)

    @unittest.skipIf(torch is None, "torch not installed")
    def test_dp_block_switch_on_a_real_seam_stack(self):
        from tests.test_seam_gpu import _reference_path_cost, _seam
        applied = []
        with mock.patch.object(seam_gpu.SeamGpu, "__init__", seam_gpu.SeamGpu.__init__):
            vb.apply_switches({"dp_block": 8}, applied)
            self.assertEqual(len(vb.switch_problems({"dp_block": 8}, applied)), 1)
            s, _ = _seam()
        self.assertEqual(s.dp_block, 8)
        self.assertEqual(applied, [("dp_block", 8)])
        self.assertEqual(vb.switch_problems({"dp_block": 8}, applied), [])
        # the seam it finds with that block is still the optimal one
        cs = np.random.default_rng(4).uniform(0, 50, (96, 500)).astype(np.float32)
        path = s.seam_path(torch.from_numpy(cs)).numpy()
        self.assertLessEqual(np.abs(np.diff(path)).max(), 1)
        got = cs[path, np.arange(cs.shape[1])].astype(np.float64).sum()
        self.assertAlmostEqual(got, _reference_path_cost(cs), delta=1e-3 * got)
        # and a stack built after the switch is gone has the package's block again
        self.assertNotEqual(_seam()[0].dp_block, 8)

    @unittest.skipIf(torch is None, "torch not installed")
    def test_dp_block_switch_is_reached_through_the_stitcher(self):
        from dji_osv_converter.stitch_gpu import GpuStitcher
        from tests import _rig
        f0, f1 = _rig.fisheye_pair(seed=3)
        applied = []
        with mock.patch.object(seam_gpu.SeamGpu, "__init__", seam_gpu.SeamGpu.__init__):
            vb.apply_switches({"dp_block": 16}, applied)
            g = GpuStitcher(_rig.maps(), band_px=_rig.band_px(), width=_rig.W, height=_rig.H,
                            device="cpu", fisheye_size=(_rig.FW, _rig.FH), compile=False,
                            single_pass=True, seam_engine="gpu")
            g.stitch_yuv(f0, f1, np.eye(3), seam_flow=True)
        self.assertEqual(applied, [("dp_block", 16)])
        self.assertEqual(g._seam.dp_block, 16)


class TestCardChecks(unittest.TestCase):
    def test_a_run_on_the_card_passes(self):
        p = _real_result()["profile"]
        self.assertEqual(vb.card_problems(p, "cuda"), [])

    def test_each_departure_is_named(self):
        p = _real_result(device="mps", codec="hevc_videotoolbox", decode="yuv420p10le")["profile"]
        p["stages"]["decode.hw"] = p["stages"].pop("decode.nvdec")
        got = vb.card_problems(p, "cuda")
        self.assertEqual(len(got), 3)
        self.assertIn("'mps'", got[0])
        self.assertIn("'hevc_videotoolbox'", got[1])
        self.assertIn("decode.hw", got[2])
        # NVDEC, but not the arrangement that was asked for
        p = _real_result(decode="cuda")["profile"]
        self.assertEqual(len(vb.card_problems(p, "p010le")), 1)

    def test_a_variant_must_run_as_asked(self):
        ok = _real_result(seam_engine="cpu")["profile"]
        self.assertEqual(vb.override_problems("baseline", ok), [])
        self.assertIn("seam_engine ran as 'gpu'", vb.override_problems(
            "baseline", _real_result(seam_engine="gpu")["profile"])[0])
        self.assertIn("enc_sessions ran as 3", vb.override_problems(
            "new_enc1", _real_result(enc_sessions=3)["profile"])[0])
        self.assertIn("profile mode", vb.override_problems("new_sync", ok)[0])
        self.assertEqual(vb.override_problems(
            "new_sync", _real_result(mode="sync")["profile"]), [])


@unittest.skipIf(torch is None, "torch not installed")
class TestKernelCheck(unittest.TestCase):
    def test_a_kernel_runs_on_every_device_this_host_has(self):
        devices = ["cpu"]
        if torch.cuda.is_available():
            devices.append("cuda")
        elif torch.backends.mps.is_available():
            devices.append("mps")
        for dev in devices:
            vb.kernel_check(torch, dev)

    @unittest.skipIf(NVIDIA, "this machine has an NVIDIA card")
    def test_a_kernel_that_cannot_run_says_why(self):
        with self.assertRaisesRegex(vb.BenchError, "a kernel did not run on cuda"):
            vb.kernel_check(torch, "cuda")
        card = {"capability": "7.0", "arch_list": ["sm_75", "sm_80"]}
        with self.assertRaisesRegex(vb.BenchError, "no kernels for sm_70; it was built for "
                                                   "sm_75 sm_80"):
            vb.kernel_check(torch, "cuda", card)
        card = {"capability": "7.0", "arch_list": ["sm_60", "sm_70"]}
        with self.assertRaises(vb.BenchError) as cm:
            vb.kernel_check(torch, "cuda", card)
        self.assertNotIn("no kernels", str(cm.exception))

    def test_a_wrong_answer_is_an_error(self):
        wrong = types.SimpleNamespace(
            float32=torch.float32,
            arange=lambda n, device, dtype: torch.arange(n - 1, device=device, dtype=dtype))
        with self.assertRaisesRegex(vb.BenchError, "wrong answer"):
            vb.kernel_check(wrong, "cpu")


@unittest.skipIf(NVIDIA, "this machine has an NVIDIA card")
class TestPreflightOffTheCard(unittest.TestCase):
    """On a host without the card every card check fails, and each is named."""

    WANT = ("NVDEC cannot decode", "hevc_cuvid to system memory", "CUDA is not available",
            "no hevc_nvenc encoder", "NVENC was not tried",
            "the clip's frame rate could not be read")

    def test_no_nvdec_is_an_error(self):
        with self.assertRaisesRegex(vb.BenchError, "NVDEC"):
            vb._decode_probe("/nonexistent/clip.OSV")
        with self.assertRaisesRegex(vb.BenchError, "hevc_cuvid"):
            vb._decode_probe("/nonexistent/clip.OSV", "p010le")

    def test_preflight_names_every_failing_check(self):
        res = vb.child_preflight("/nonexistent/clip.OSV", ["new", "new_p010"])
        for want in self.WANT:
            self.assertEqual(sum(want in e for e in res["errors"]), 1, (want, res["errors"]))
        self.assertEqual(len(res["errors"]), len(self.WANT))
        self.assertEqual(res["info"]["pyav"], av.__version__)
        # the hevc_cuvid check is made only for a variant that needs it
        res = vb.child_preflight("/nonexistent/clip.OSV", ["new"])
        self.assertFalse(any("hevc_cuvid to system memory" in e for e in res["errors"]))

    def test_a_failing_frame_or_encode_is_one_more_named_check(self):
        """What stopped the first run on the card: reported beside the others."""
        def boom(w, h, level=512):
            raise ValueError("Conversion from numpy array with format `p010le` "
                             "is not yet supported")
        with mock.patch.object(vb, "p010_test_frame", boom):
            res = vb.child_preflight("/nonexistent/clip.OSV", ["new"])
        self.assertTrue(any("p010le frame could not be built: ValueError" in e
                            for e in res["errors"]))
        self.assertTrue(any("NVDEC" in e for e in res["errors"]))
        self.assertTrue(any("CUDA" in e for e in res["errors"]))

    def test_real_preflight_process(self):
        with tempfile.TemporaryDirectory() as td:
            clip = os.path.join(td, "clip.OSV")
            Path(clip).write_bytes(b"")
            res, samples, _tail = vb.run_child(
                vb.preflight_argv(clip, list(vb.VARIANTS)), dict(os.environ), None, 120)
        self.assertEqual(samples, [])
        self.assertNotIn("error", res)
        for want in self.WANT:
            self.assertTrue(any(want in e for e in res["errors"]), (want, res["errors"]))

    def test_real_variant_processes_refuse(self):
        """Every variant's command line parses, and stops at the NVDEC probe."""
        with tempfile.TemporaryDirectory() as td:
            clip = os.path.join(td, "clip.OSV")
            Path(clip).write_bytes(b"")
            for name in vb.VARIANTS:
                out = os.path.join(td, f"{name}.mp4")
                res, _s, _t = vb.run_child(vb.variant_argv(name, clip, out, 5, 2),
                                           dict(os.environ), None, 120)
                want = ("hevc_cuvid to system memory" if name == "new_p010"
                        else "NVDEC cannot decode")
                self.assertIn(want, res["error"], name)
                self.assertFalse(os.path.exists(out))

    def test_run_stops_at_preflight_and_names_everything(self):
        """The whole command: NVML failing, no clip, no card - one message, all of it."""
        fake = _fake_pynvml()

        def no_library():
            raise fake.NVMLError("NVML Shared Library Not Found")
        fake.nvmlInit = no_library
        with tempfile.TemporaryDirectory() as td:
            report = os.path.join(td, "reports", "report.md")
            blocked = os.path.join(td, "a_file")
            Path(blocked).write_bytes(b"")
            code, _out, _err = _run_main(
                [os.path.join(td, "missing.OSV"), "--report", report, "--all",
                 "--out-dir", os.path.join(blocked, "out")], fake)
            self.assertFalse(os.path.exists(report))
        self.assertIsInstance(code, str)
        self.assertIn("FAILED preflight", code)
        for want in ("no such clip", "NVML did not initialise", "cannot be created",
                     *self.WANT):
            self.assertIn(want, code)
        self.assertIn(f"{code.count(chr(10))} check(s) failed", code)

    def test_run_stops_at_preflight_with_nvml_up(self):
        with tempfile.TemporaryDirectory() as td:
            clip = os.path.join(td, "clip.OSV")
            Path(clip).write_bytes(b"")
            report = os.path.join(td, "report.md")
            code, out, _err = _run_main([clip, "--report", report, "--variants", "new",
                                         "--out-dir", td], _fake_pynvml())
            self.assertFalse(os.path.exists(report))
        self.assertIn("FAILED preflight: 5 check(s) failed", code)
        self.assertIn("Tesla V100-PCIE-16GB (GPU-fake-0), driver 580.178.04", out)


class TestNvml(unittest.TestCase):
    def test_no_pynvml_is_an_error(self):
        with mock.patch.dict(sys.modules, {"pynvml": None}):
            with self.assertRaisesRegex(vb.BenchError, "pynvml"):
                vb.Nvml(None)

    def test_several_cards_need_an_index_in_range(self):
        with mock.patch.dict(sys.modules, {"pynvml": _fake_pynvml(count=3)}):
            with self.assertRaisesRegex(vb.BenchError, "--gpu INDEX"):
                vb.Nvml(None)
            with self.assertRaisesRegex(vb.BenchError, "--gpu 3: NVML sees 3"):
                vb.Nvml(3)
            self.assertEqual(vb.Nvml(2).uuid, "GPU-fake-2")

    def test_bytes_and_str_names(self):
        fake = _fake_pynvml()
        fake.nvmlDeviceGetName = lambda h: b"Tesla V100-PCIE-16GB"     # older pynvml
        with mock.patch.dict(sys.modules, {"pynvml": fake}):
            n = vb.Nvml(None)
        self.assertEqual((n.name, n.driver), ("Tesla V100-PCIE-16GB", "580.178.04"))

    def test_a_pynvml_without_a_call_is_named(self):
        fake = _fake_pynvml()
        del fake.nvmlDeviceGetEncoderUtilization
        with mock.patch.dict(sys.modules, {"pynvml": fake}):
            with self.assertRaisesRegex(vb.BenchError, "nvmlDeviceGetEncoderUtilization"):
                vb.Nvml(None)

    def test_an_nvml_error_at_any_step_is_a_refusal(self):
        for call in ("nvmlInit", "nvmlDeviceGetHandleByIndex", "nvmlDeviceGetUUID"):
            fake = _fake_pynvml()

            def boom(*a, _fake=fake):
                raise _fake.NVMLError("Insufficient Permissions")
            setattr(fake, call, boom)
            with mock.patch.dict(sys.modules, {"pynvml": fake}):
                with self.assertRaisesRegex(vb.BenchError, "NVML did not initialise"):
                    vb.Nvml(None)

    def test_sampler_notes_what_it_cannot_read_and_carries_on(self):
        fake = _fake_pynvml()

        def not_supported(h):
            raise fake.NVMLError("Not Supported")
        fake.nvmlDeviceGetDecoderUtilization = not_supported
        fake.nvmlDeviceGetMemoryInfo = lambda h: None           # a changed return type
        with mock.patch.dict(sys.modules, {"pynvml": fake}):
            n = vb.Nvml(None)
            s = n.sample()
            n.sample()
        self.assertEqual(s, {"sm": 80.0, "membus": 35.0, "enc": 30.0, "encs": 3.0})
        self.assertEqual(sorted(n.unreadable), ["dec", "mem"])
        self.assertEqual(n.unreadable["dec"], "NVMLError: Not Supported")
        self.assertIn("AttributeError", n.unreadable["mem"])
        self.assertEqual(n.unavailable, {})

    def test_the_session_count_is_optional(self):
        # an NVML that will not give it costs the run nothing but that line
        fake, asked = _fake_pynvml(), []

        def not_supported(h):
            asked.append(h)
            raise fake.NVMLError("Not Supported")
        fake.nvmlDeviceGetEncoderStats = not_supported
        older = _fake_pynvml()
        del older.nvmlDeviceGetEncoderStats
        for mod, why in ((fake, "NVMLError: Not Supported"), (older, "AttributeError")):
            with mock.patch.dict(sys.modules, {"pynvml": mod}):
                n = vb.Nvml(None)
                got = [n.sample() for _ in range(3)]
            self.assertEqual(sorted(got[2]), ["dec", "enc", "mem", "membus", "sm"])
            self.assertEqual(n.unreadable, {})
            self.assertIn(why, n.unavailable["encs"])
        self.assertEqual(len(asked), 1)                   # and it is not asked again


@unittest.skipUnless(HAVE_PYNVML, "nvidia-ml-py is not installed")
class TestRealPynvml(unittest.TestCase):
    """The real nvidia-ml-py: the names, arguments and fields the sampler uses."""

    def test_names_arguments_and_fields(self):
        import pynvml
        for name in vb.NVML_CALLS:
            self.assertTrue(hasattr(pynvml, name), name)
        self.assertTrue(issubclass(pynvml.NVMLError, Exception))

        def required(fn):
            return [p.name for p in inspect.signature(fn).parameters.values()
                    if p.default is p.empty]
        self.assertEqual(required(pynvml.nvmlInit), [])
        self.assertEqual(required(pynvml.nvmlDeviceGetCount), [])
        self.assertEqual(required(pynvml.nvmlSystemGetDriverVersion), [])
        self.assertEqual(required(pynvml.nvmlDeviceGetHandleByIndex), ["index"])
        for name in ("nvmlDeviceGetName", "nvmlDeviceGetUUID", "nvmlDeviceGetMemoryInfo",
                     "nvmlDeviceGetUtilizationRates", "nvmlDeviceGetEncoderUtilization",
                     "nvmlDeviceGetDecoderUtilization", "nvmlDeviceGetEncoderStats"):
            self.assertEqual(required(getattr(pynvml, name)), ["handle"], name)
        self.assertIn("used", [f[0] for f in pynvml.c_nvmlMemory_t._fields_])
        fields = [f[0] for f in pynvml.c_nvmlUtilization_t._fields_]
        self.assertIn("gpu", fields)
        self.assertIn("memory", fields)

    @unittest.skipIf(NVIDIA, "this machine has an NVIDIA card")
    def test_no_driver_is_a_refusal(self):
        with self.assertRaisesRegex(vb.BenchError, "NVML did not initialise"):
            vb.Nvml(None)

    @unittest.skipUnless(NVIDIA, "needs the NVIDIA driver")
    def test_sample_on_the_card(self):
        import pynvml
        pynvml.nvmlInit()
        n = vb.Nvml(0)
        s = n.sample()
        self.assertIsInstance(n.name, str)
        self.assertGreater(s["mem"], 0.0)
        self.assertEqual(sorted(s), ["dec", "enc", "mem", "membus", "sm"], n.unreadable)


class TestRunChild(unittest.TestCase):
    """Real child processes that are not the benchmark."""

    def _script(self, td, body, setup=False):
        p = Path(td) / "child.py"
        p.write_text((textwrap.dedent(self.SETUP) if setup else "") + textwrap.dedent(body))
        return p

    # what a child of the harness does first (``child_setup``), for the
    # stand-in children here
    SETUP = f"""
        import importlib.util
        spec = importlib.util.spec_from_file_location("v100_bench", {str(TOOL)!r})
        vb = importlib.util.module_from_spec(spec)
        spec.loader.exec_module(vb)
        vb.child_setup()
    """

    def test_a_hung_child_leaves_its_stacks_and_is_killed(self):
        ticks = []
        nvml = types.SimpleNamespace(sample=lambda: ticks.append(1) or {"mem": 1.0})
        with tempfile.TemporaryDirectory() as td, mock.patch.object(vb, "SAMPLE_S", 0.05):
            script = self._script(td, """
                import threading, time
                def stuck_in_the_encoder():
                    threading.Event().wait()
                threading.Thread(target=stuck_in_the_encoder, name="osv-enc-1",
                                 daemon=True).start()
                def stuck_in_the_main_loop():
                    print("started", flush=True)
                    time.sleep(120)
                stuck_in_the_main_loop()
            """, setup=True)
            log = Path(td) / "logs" / "it.log"
            log.parent.mkdir()
            t0 = time.time()
            res, samples, tail = vb.run_child([], dict(os.environ), nvml, 1.5, script=script,
                                              log=log)
            kept = log.read_text()
        self.assertLess(time.time() - t0, 30)
        self.assertEqual(res["error"], "still running after 1.5 s (--timeout): its threads' "
                                       "stacks are in its log; killed")
        self.assertEqual(res["stuck"], res["error"])
        self.assertGreater(len(samples), 3)
        self.assertEqual(len(samples), len(ticks))
        # every thread's stack, by function, in the tail and in the log that is kept
        for text in (tail, kept):
            self.assertIn("started", text)
            self.assertIn("still running after 1.5 s (--timeout); pid", text)
            self.assertIn("stuck_in_the_main_loop", text)
            self.assertIn("stuck_in_the_encoder", text)
            self.assertIn("most recent call first", text)

    def test_a_hung_child_that_cannot_say_where_is_still_killed(self):
        # no handler for the stack-dump signal: an interpreter that is already
        # shutting down, or a child that never got as far as setting it up
        with tempfile.TemporaryDirectory() as td:
            script = self._script(td, """
                import time
                print("started", flush=True)
                time.sleep(120)
            """)
            res, _s, tail = vb.run_child([], dict(os.environ), None, 1.0, script=script)
        self.assertRegex(res["error"], r"^still running after 1 s \(--timeout\): it ended on "
                                       r"the stack-dump signal without a dump")
        self.assertIn("started", tail)

    def test_what_a_child_reported_before_it_hung_is_kept(self):
        # run 2 on the V100: the child's own error was replaced by "killed"
        with tempfile.TemporaryDirectory() as td:
            script = self._script(td, """
                import sys, time
                vb.write_result(sys.argv[sys.argv.index("--json") + 1],
                                {"error": "RuntimeError: CUDA error: device not ready",
                                 "traceback": "Traceback ..."})
                time.sleep(120)
            """, setup=True)
            res, _s, tail = vb.run_child([], dict(os.environ), None, 1.0, script=script)
            self.assertRegex(res["error"],
                             r"^RuntimeError: CUDA error: device not ready; and then the "
                             r"process did not exit \(still running after 1 s \(--timeout\): "
                             r"its threads' stacks are in its log; killed\)$")
            self.assertEqual(res["traceback"], "Traceback ...")
            self.assertIn("most recent call first", tail)
            # and a result: the figures are kept, and the variant still fails
            script = self._script(td, """
                import sys, time
                vb.write_result(sys.argv[sys.argv.index("--json") + 1],
                                {"profile": {"fps": 13.57}, "total_s": 84.0})
                time.sleep(120)
            """, setup=True)
            res, _s, _t = vb.run_child([], dict(os.environ), None, 1.0, script=script)
        self.assertRegex(res["error"], r"^its result was written \(13.57 fps\) but the "
                                       r"process did not exit \(still running after 1 s")
        self.assertEqual(res["profile"], {"fps": 13.57})

    def test_a_child_that_stops_producing_frames_is_not_waited_for(self):
        with tempfile.TemporaryDirectory() as td:
            script = self._script(td, """
                import sys, time
                progress = vb.progress_writer(sys.argv[sys.argv.index("--progress") + 1],
                                              every=0.0)
                for done in (1, 2, 3):
                    time.sleep(0.2)
                    progress(done, 450)
                time.sleep(120)
            """, setup=True)
            t0 = time.time()
            res, _s, tail = vb.run_child([], dict(os.environ), None, 600, script=script,
                                         stall=1.0, first=60.0)
            self.assertLess(time.time() - t0, 30)
            self.assertRegex(res["error"], r"^no progress in the 1 s since frame 3 was reported "
                                           r"\(--stall\): its threads' stacks are in its log")
            self.assertIn("most recent call first", tail)
            # and one that never produces its first
            script = self._script(td, """
                import time
                time.sleep(120)
            """, setup=True)
            t0 = time.time()
            res, _s, _t = vb.run_child([], dict(os.environ), None, 600, script=script,
                                       stall=60.0, first=1.0)
            self.assertLess(time.time() - t0, 30)
            self.assertRegex(res["error"], r"^no frame finished in its first 1 s: ")
            # a child that keeps going is left alone
            script = self._script(td, """
                import sys, time
                progress = vb.progress_writer(sys.argv[sys.argv.index("--progress") + 1],
                                              every=0.0)
                for done in range(1, 9):
                    time.sleep(0.4)
                    progress(done, 8)
                vb.write_result(sys.argv[sys.argv.index("--json") + 1], {"profile": {}})
            """, setup=True)
            res, _s, _t = vb.run_child([], dict(os.environ), None, 600, script=script,
                                       stall=1.5, first=5.0)
        self.assertEqual(res, {"profile": {}})

    def test_a_stopped_benchmark_takes_its_child_with_it(self):
        with tempfile.TemporaryDirectory() as td:
            script = self._script(td, """
                import os, sys, time
                def stuck_here():
                    open(sys.argv[sys.argv.index("--progress") + 1] + ".pid", "w").write(
                        str(os.getpid()))
                    time.sleep(120)
                stuck_here()
            """, setup=True)
            log = Path(td) / "it.log"
            seen = {}
            real = vb._read_progress

            def stop_once_it_runs(path):             # stands in for SIGTERM's handler
                if os.path.exists(path + ".pid"):
                    seen["pid"] = int(Path(path + ".pid").read_text() or 0)
                    if seen["pid"]:
                        raise KeyboardInterrupt("signal 15")
                return real(path)
            err = io.StringIO()
            with mock.patch.object(vb, "_read_progress", stop_once_it_runs), \
                    contextlib.redirect_stderr(err), self.assertRaises(KeyboardInterrupt):
                vb.run_child([], dict(os.environ), None, 600, script=script, stall=60.0,
                             log=log)
            kept = log.read_text()
        self.assertIn("the benchmark was stopped; pid", kept)
        self.assertIn("stuck_here", kept)
        self.assertIn("stuck_here", err.getvalue())
        with self.assertRaises(ProcessLookupError):  # and the child is gone
            os.kill(seen["pid"], 0)

    def test_native_threads_from_proc(self):
        with tempfile.TemporaryDirectory() as td:
            for tid, stat, wchan in (
                    ("41", "41 (python3) S 1 41 41 0 -1", "0"),
                    ("57", "57 (osv-enc-1 (x)) S 1 41 41 0 -1", "nv_wait_for_event"),
                    ("43", "43 (pt_main_thread) R 1 41 41 0 -1", None)):
                d = Path(td, "41", "task", tid)
                d.mkdir(parents=True)
                (d / "stat").write_text(stat)
                if wchan is not None:
                    (d / "wchan").write_text(wchan)
            self.assertEqual(vb.proc_threads(41, root=td), [
                "  thread 41 'python3': state S",
                "  thread 43 'pt_main_thread': state R",
                "  thread 57 'osv-enc-1 (x)': state S, in nv_wait_for_event"])
            self.assertEqual(vb.proc_threads(42, root=td), [])     # no such process
        self.assertIsInstance(vb.proc_threads(os.getpid()), list)   # whatever this host has

    def test_a_child_that_dies_or_writes_rubbish(self):
        with tempfile.TemporaryDirectory() as td:
            script = self._script(td, """
                import sys
                print("about to die", flush=True)
                sys.exit(3)
            """)
            res, _s, tail = vb.run_child([], dict(os.environ), None, 60, script=script)
            self.assertIn("exited with code 3 before writing a result", res["error"])
            self.assertIn("about to die", tail)
            script = self._script(td, """
                import sys
                open(sys.argv[sys.argv.index("--json") + 1], "w").write("{not json")
            """)
            res, _s, _t = vb.run_child([], dict(os.environ), None, 60, script=script)
            self.assertIn("before writing a result", res["error"])
            script = self._script(td, """
                import sys
                open(sys.argv[sys.argv.index("--json") + 1], "w").write('{"profile": {}}')
                sys.exit(1)
            """)
            res, _s, _t = vb.run_child([], dict(os.environ), None, 60, script=script)
            self.assertEqual(res["error"], "the process exited with code 1")


class TestChildSide(unittest.TestCase):
    def _args(self, td, child="new"):
        return types.SimpleNamespace(child=child, clip="clip.OSV", out=os.path.join(td, "o.mp4"),
                                     frames=4, start=0, variants=None, progress=None,
                                     json=os.path.join(td, "result.json"))

    def test_the_result_is_on_disk_before_the_child_leaves(self):
        with tempfile.TemporaryDirectory() as td:
            args, seen = self._args(td), []

            def leave(code):
                seen.append((code, json.loads(Path(args.json).read_text())))
            err = io.StringIO()
            with mock.patch.object(vb, "child_variant", side_effect=ZeroDivisionError("boom")), \
                    contextlib.redirect_stderr(err):              # no descriptor: no dumps,
                self.assertEqual(vb.child_main(args, leave=leave), 2)   # and it carries on
            self.assertIn("this process cannot dump its stacks", err.getvalue())
            self.assertEqual(seen.pop()[0], 2)
            err = io.StringIO()
            with mock.patch.object(vb, "child_variant", side_effect=ZeroDivisionError("boom")), \
                    mock.patch.object(vb, "child_setup"), contextlib.redirect_stderr(err):
                self.assertEqual(vb.child_main(args, leave=leave), 2)
            self.assertEqual(seen[0][0], 2)
            self.assertEqual(seen[0][1]["error"], "ZeroDivisionError: boom")
            self.assertIn("ZeroDivisionError: boom", seen[0][1]["traceback"])
            self.assertIn("ZeroDivisionError: boom", err.getvalue())    # and in its log
            with mock.patch.object(vb, "child_variant", return_value={"profile": {}}), \
                    mock.patch.object(vb, "child_setup"):
                self.assertEqual(vb.child_main(args, leave=leave), 0)
            self.assertEqual(seen[1], (0, {"profile": {}}))
            with mock.patch.object(vb, "child_variant", side_effect=vb.BenchError("no card")), \
                    mock.patch.object(vb, "child_setup"):
                self.assertEqual(vb.child_main(args, leave=leave), 2)
            self.assertEqual(seen[2], (2, {"error": "no card"}))
            self.assertEqual(os.listdir(td), ["result.json"])           # no part file left
        self.assertIs(inspect.signature(vb.child_main).parameters["leave"].default, os._exit)

    def test_progress_file(self):
        with tempfile.TemporaryDirectory() as td:
            path = os.path.join(td, "progress")
            self.assertIsNone(vb.progress_writer(None))
            self.assertIsNone(vb._read_progress(path))
            progress = vb.progress_writer(path, every=3600.0)
            progress(1, 450)
            self.assertEqual(vb._read_progress(path), 1)
            progress(2, 450)                              # too soon: not written
            self.assertEqual(vb._read_progress(path), 1)
            progress(450, 450)                            # the last frame always is
            self.assertEqual(vb._read_progress(path), 450)
            vb.progress_writer(os.path.join(td, "no", "such", "folder"))(1, 2)   # never raises

    def test_own_threads(self):
        go = __import__("threading").Event()
        th = [__import__("threading").Thread(target=go.wait, name=n, daemon=True)
              for n in ("osv-enc-1", "osv-build", "dis_0")]
        before = vb.own_threads()
        for x in th:
            x.start()
        try:
            self.assertEqual(vb.own_threads(), sorted(before + ["osv-build", "osv-enc-1"]))
            self.assertEqual(vb.own_threads(before=th[:1]), sorted(before + ["osv-build"]))
        finally:
            go.set()
            for x in th:
                x.join()
        self.assertEqual(vb.own_threads(), before)


class TestInjectedFault(unittest.TestCase):
    """``run_fault`` against stand-in conversions that clean up, or do not."""

    def _run(self, convert, frames=450):
        applied = []
        with mock.patch.object(video, "convert", convert), \
                mock.patch.object(vb, "FAULT_PAUSE_S", 0.05):
            got = vb.run_fault("new", "clip.OSV", "out.mp4", frames, 0, vb.FAULT_FRAME, applied)
        return got, applied

    @staticmethod
    def _frames(kw, n=None):
        for done in range(1, (n or kw["count"]) + 1):
            kw["progress"](done, kw["count"])

    def test_a_conversion_that_cleans_up(self):
        seen = {}

        def convert(clip, out, **kw):
            seen.update(kw)
            self._frames(kw)
        got, applied = self._run(convert)
        self.assertEqual(got["problems"], [])
        self.assertEqual(got["frame"], vb.FAULT_FRAME)
        self.assertGreater(vb.FAULT_FRAME, 30)            # past the profile's warm-up
        self.assertLess(got["returned_s"], 1.0)
        self.assertEqual(got["threads_left"], [])
        self.assertEqual(applied, [("fault_frame", vb.FAULT_FRAME)])
        self.assertEqual(vb.switch_problems({"fault_frame": vb.FAULT_FRAME}, applied), [])
        (a0, a1), (b0, b1) = got["windows"]["after"], got["windows"]["after_gc"]
        self.assertTrue(a0 < a1 == b0 < b1)
        self.assertIsInstance(got["collected"], int)
        # the conversion itself is the variant's: production's arguments, profiled
        self.assertEqual(seen["codec"], "hevc_nvenc")
        self.assertIs(seen["profile"], True)
        # a run shorter than the fault frame still gets its fault
        got, applied = self._run(convert, frames=4)
        self.assertEqual((got["frame"], got["problems"]), (2, []))
        self.assertEqual(applied, [("fault_frame", vb.FAULT_FRAME)])

    def test_each_way_of_falling_short_is_named(self):
        def swallows(clip, out, **kw):
            try:
                self._frames(kw)
            except vb.Injected:
                pass
        got, _a = self._run(swallows)
        self.assertIn("convert() returned as if nothing had happened", got["problems"][0])

        def another(clip, out, **kw):
            try:
                self._frames(kw)
            except vb.Injected:
                raise RuntimeError("the encoder went away") from None
        got, _a = self._run(another)
        self.assertIn("convert() raised RuntimeError: the encoder went away instead",
                      got["problems"][0])

        threading = __import__("threading")
        go = threading.Event()

        def leaks(clip, out, **kw):
            threading.Thread(target=go.wait, name="osv-enc-2", daemon=True).start()
            self._frames(kw)
        try:
            got, _a = self._run(leaks)
        finally:
            go.set()
        self.assertEqual(got["threads_left"], ["osv-enc-2"])
        self.assertEqual(got["problems"],
                         ["the failed conversion left threads running: osv-enc-2"])

        def slow(clip, out, **kw):
            try:
                self._frames(kw)
            finally:
                time.sleep(0.2)
        with mock.patch.object(vb, "FAULT_RETURN_S", 0.1):
            got, _a = self._run(slow)
        self.assertRegex(got["problems"][0], r"convert\(\) took 0\.\d s to raise the injected "
                                             r"exception \(limit 0\.1 s\)")

    def test_what_nvml_saw_after_the_failure(self):
        fault = {"windows": {"after": [100.0, 102.0], "after_gc": [102.0, 104.0]}}
        samples = [{"t": 99.5, "encs": 4.0, "mem": 9000.0},      # still converting
                   {"t": 100.5, "encs": 1.0, "mem": 2100.0}, {"t": 101.5, "encs": 0.0,
                                                               "mem": 2050.0},
                   {"t": 102.5, "encs": 0.0, "mem": 2000.0}, {"t": 103.5, "mem": 2000.0},
                   {"t": 104.5, "encs": 3.0, "mem": 8000.0}]     # the second conversion
        vb.fault_windows(fault, samples)
        self.assertEqual((fault["encs_after"], fault["encs_after_gc"]), (1.0, 0.0))
        self.assertEqual((fault["mem_after"], fault["mem_after_gc"]), (2100.0, 2000.0))
        bare = {"windows": {"after": [0.0, 1.0]}}
        vb.fault_windows(bare, samples)                   # no sample in the window: no claim
        self.assertEqual(sorted(bare), ["windows"])


# The children of TestWholeRun: the real harness with the three things only the
# card has (NVDEC, CUDA, the conversion) replaced. The conversion is a stand-in
# that publishes a real profile and writes a file, and - like a conversion that
# ignored them - never touches the harness switches.
_SHIM = '''
import functools, importlib.util, os, sys, threading, time
from pathlib import Path
spec = importlib.util.spec_from_file_location("v100_bench", {tool!r})
vb = importlib.util.module_from_spec(spec)
spec.loader.exec_module(vb)
from dji_osv_converter import profile, video

@functools.wraps(video.convert)                  # the real signature, for the preflight
def convert(clip, out, **kw):
    mode = kw["profile"] if isinstance(kw["profile"], str) else "events"
    p = profile.Profile(mode=mode, warmup=1)
    for i in range(4):
        p.frame_begin()
        with p.stage("decode.nvdec"):
            time.sleep(0.01)
        with p.stage("main.stitch"):
            time.sleep(0.02)
        p.frame_end()
        if kw.get("progress"):
            kw["progress"](i + 1, 4)
        if i == 1 and HANG:
            hang_like_run_2()
    p.note(device="cuda:0", codec=kw["codec"], decode="cuda",
           enc_sessions=kw.get("enc_sessions") or 3, levelling=kw["levelling"],
           single_pass=kw["single_pass"], seam_flow=kw["seam_flow"],
           seam_engine=kw.get("seam_engine") or "gpu",
           seam_morph=kw.get("seam_morph", "legacy"),
           seam_threads=kw.get("seam_threads", 0),
           seam_compile=bool(kw.get("seam_compile")) and not NO_COMPILE)
    Path(out).write_bytes(b"x" * 4096)
    profile.publish(p.finish(), profile.memory_report(None))
    if LEFT:
        # not a daemon: an interpreter leaving the ordinary way would wait for it
        threading.Thread(target=waiting_for_a_frame, name=LEFT).start()

# SHIM_HANG=variant[,variant]: that child's conversion stops after frame 2,
# with an encoder thread of its own waiting too
HANG = "--child" in sys.argv and sys.argv[sys.argv.index("--child") + 1] in os.environ.get(
    "SHIM_HANG", "").split(",")

# SHIM_LEAVES=name: every conversion leaves a thread of that name running
LEFT = os.environ.get("SHIM_LEAVES")

# SHIM_NO_COMPILE=1: the seam kernels are not compiled, whatever is asked for
NO_COMPILE = bool(os.environ.get("SHIM_NO_COMPILE"))

# SHIM_CHECK_DIFFERS=n: the two engines of a check differ in n luma codes
DIFFERS = int(os.environ.get("SHIM_CHECK_DIFFERS", "0"))

def decode_probe(clip, frames, start, fmt, progress=None):
    """The decode probe's stand-in: a real profile of the decode stages alone."""
    p = profile.Profile(mode="events", warmup=1)
    for i in range(frames):
        p.frame_begin()
        with p.stage("decode.nvdec"):
            time.sleep(0.01)
        with p.stage("main.idle"):
            time.sleep(0.01)
        p.frame_end()
        if progress:
            progress(i + 1, frames)
    p.note(device="none (decode only)", codec="none", decode=fmt, probe="decode")
    rep = p.finish()
    return {{"profile": rep, "memory": profile.memory_report(None), "total_s": 0.1,
            "table": profile.format_table(rep), "out_bytes": 0, "threads_left": []}}

def check(name, clip, frames, start, fmt, applied, production=None, progress=None,
          n_check=vb.CHECK_FRAMES):
    """The check's stand-in: the comparison's shape; like the conversion's, it
    never touches a harness switch."""
    over = vb.VARIANTS[name][1]
    for i in range(frames):
        time.sleep(0.01)
        if progress:
            progress(i + 1, frames)
    def plane(of, differ):
        return {{"differ": differ, "of": of, "max": int(differ > 0), "over_1": 0, "over_4": 0,
                "mean_where": float(differ > 0), "rows": [1900, 1930] if differ else None,
                "frames": 2, "frames_differ": int(differ > 0)}}
    side = {{"pre": 3.25, "post": 1.5, "flow_frames": 2}}
    return {{"check": {{"frames": 2, "step": 2,
                      "planes": {{"Y": plane(2000, DIFFERS), "UV": plane(1000, 0)}},
                      "planes_self": {{"Y": plane(2000, 0), "UV": plane(1000, 0)}},
                      "mismatch": {{"ref": side, "alt": side}},
                      "options": {{"seam_threads": over.get("seam_threads", 0),
                                  "seam_compile": bool(over.get("seam_compile"))
                                  and not NO_COMPILE}},
                      "seam_compile_error": "no compiler here" if NO_COMPILE else None}},
            "memory": profile.memory_report(None), "total_s": 0.1, "threads_left": []}}

def waiting_for_a_frame():
    threading.Event().wait()

def hang_like_run_2():
    threading.Thread(target=waiting_for_a_frame, name="osv-enc-0", daemon=True).start()
    print("shim: frame 2 done, and now nothing", flush=True)
    time.sleep(600)

video.convert = convert
vb.run_decode_probe = decode_probe
vb.run_check = check
vb._decode_probe = lambda clip, want=None: want or "cuda"
vb._need_cuda = lambda: None
vb.child_preflight = lambda clip, names: {{
    "info": {{"decode": "cuda", "torch": "2.14.1+cu126", "capability": "7.0"}},
    "errors": vb.static_problems(names)}}
raise SystemExit(vb.main())
'''


class TestWholeRun(unittest.TestCase):
    """``main()`` from the command line to the report, through real processes.

    NVML's answers are faked and the children's conversion is a stand-in
    (see ``_SHIM``); the argument handling, the processes, the sampler, the
    checks, the clean-up and the report are the real ones.
    """

    def _run(self, td, argv, pynvml):
        shim = Path(td) / "shim.py"
        shim.write_text(_SHIM.format(tool=str(TOOL)))
        clip = os.path.join(td, "clip.OSV")
        Path(clip).write_bytes(b"")
        report = os.path.join(td, "report.md")
        with mock.patch.object(vb, "run_child", functools.partial(vb.run_child, script=shim)), \
                mock.patch.object(vb, "SAMPLE_S", 0.05):
            code, out, err = _run_main([clip, "--report", report, "--frames", "4", *argv],
                                       pynvml)
        return code, out, err, Path(report).read_text() if os.path.exists(report) else None

    def test_all_variants(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = os.path.join(td, "out")
            code, out, err, report = self._run(td, ["--all", "--out-dir", out_dir],
                                               _fake_pynvml())
            left = os.listdir(out_dir)
            logs = {p.name: p.read_text() for p in Path(td, "report_logs").iterdir()}
        self.assertEqual(code, 1, err)
        self.assertEqual(left, [])                        # each output removed again
        # the stand-ins never touch a harness switch: those four variants fail
        ok = [n for n in vb.VARIANTS
              if n not in ("new_dp16", "new_p010", "new_blur_matrix", "check_blur")]
        checks = [n for n in ok if n.startswith("check_")]
        self.assertEqual(checks, ["check_threads", "check_compile"])
        for name in ok:
            if name in checks:
                self.assertIn(f"v100_bench: {name}: Y 0 of 2000 codes differ (max 0); "
                              "UV 0 of 1000 codes differ (max 0)", out)
                self.assertIn(f"| `{name}` | a check: see its section |", report)
                continue
            self.assertRegex(out, rf"v100_bench: {name}: \d+\.\d\d fps")
            self.assertRegex(report, rf"\| `{name}` \| \d+\.\d\d \| \d+\.\d \|")
        # the job's log alone carries every variant's figures
        lines = [json.loads(ln[len(vb.RESULT_PREFIX):]) for ln in out.splitlines()
                 if ln.startswith(vb.RESULT_PREFIX)]
        self.assertEqual([d["variant"] for d in lines], list(vb.VARIANTS))
        self.assertEqual([d["variant"] for d in lines if d["ok"]], ok)
        by = {d["variant"]: d for d in lines}
        self.assertEqual(by["new"]["profile"]["config"]["seam_engine"], "gpu")
        self.assertIn("main.stitch", by["new"]["profile"]["stages"])
        self.assertEqual(by["new"]["nvml"]["encs"]["max"], 3.0)
        self.assertIn("never reached", by["new_dp16"]["error"])
        # the injected failure: raised, cleaned up, and the same conversion run again
        ft = by["new_fault"]["fault"]
        self.assertEqual((ft["frame"], ft["problems"], ft["threads_left"]), (2, [], []))
        self.assertEqual(by["new_fault"]["switches"], [["fault_frame", vb.FAULT_FRAME]])
        self.assertEqual((ft["encs_after"], ft["encs_after_gc"]), (3.0, 3.0))   # the fake's
        self.assertIn("with an exception raised in it after frame 2: `convert()` raised it "
                      "0.000 s later, with 0 of its threads still alive", report)
        self.assertIn("| NVENC sessions open (NVML, most seen) | 3 | 3 |", report)
        self.assertIn(f"| this report | complete: {len(vb.VARIANTS)} variants, 4 failed |",
                      report)
        # the new options are checked against what the conversion says it ran with
        self.assertEqual(by["new_t2"]["profile"]["config"]["seam_threads"], 2)
        self.assertIs(by["new_compile"]["profile"]["config"]["seam_compile"], True)
        # the decode probe: a profile, no output, and no encoder expected of it
        self.assertEqual(by["probe_decode"]["out_bytes"], 0)
        self.assertEqual(by["probe_decode"]["switches"], [["probe", "decode"]])
        self.assertIn("main.idle", by["probe_decode"]["profile"]["stages"])
        # a check: numbers only, in the job's log and in the report
        ck = by["check_threads"]["check"]
        self.assertEqual((ck["planes"]["Y"]["differ"], ck["options"]["seam_threads"]), (0, 2))
        self.assertIn("2 frames compared (every 2th of the run), as 10-bit codes.", report)
        self.assertIn("| Y | 0 | 2000 | 0.0000 % | 0 of 2 | 0 | 0.0 | 0 | 0 | none |", report)
        self.assertIn("| UV, default engine run twice | 0 | 1000 | 0.0000 % |", report)
        self.assertIn("| default | 3.250 | 1.500 | 2 |", report)
        self.assertIn("check_blur: the harness switch blur_matrix_max=4096 was never reached",
                      err)
        self.assertIn("new_blur_matrix: the harness switch blur_matrix_max=4096 was never "
                      "reached", err)
        # steady state: the clip's rate is not known to the stand-in preflight
        self.assertIn("## Steady state", report)
        self.assertIn("The clip's frame rate could not be read.", report)
        # every child's whole log is kept beside the report, and a failure's is printed
        self.assertEqual(sorted(logs), sorted(f"{n}.log" for n in ("preflight", *vb.VARIANTS)))
        self.assertIn(f"| each variant's whole log | `{Path(td).resolve() / 'report_logs'}` |",
                      report)
        # a switch the conversion never reached is a failure, not a quiet no-op
        self.assertIn("new_dp16: the harness switch dp_block=16 was never reached", err)
        self.assertIn("new_p010: decode did not run on NVDEC as 'p010le'", err)
        self.assertIn("the harness switch decode='p010le' was never reached", err)
        self.assertEqual(report.count("| failed |"), 4)
        self.assertIn("## Failures", report)
        self.assertIn("profile mode `sync`", report)
        self.assertIn(f"source digest `{vb.code_id()}`", report)
        self.assertIn("| card memory in use before the first variant | 551 MiB |", report)
        self.assertRegex(report, r"\| `new` \|.*\| 551 \| n/a / n/a \| \d+ \| 80 / 80 \| "
                                 r"30 / 30 \| 40 / 40 \| 35 / 35 \|")

    def test_a_variant_that_hangs_costs_its_limit_and_leaves_its_stacks(self):
        """V100 run 2, off the card: events-mode variants hang, the others do not."""
        with tempfile.TemporaryDirectory() as td, \
                mock.patch.dict(os.environ, {"SHIM_HANG": "baseline,new_seam_off"}):
            t0 = time.time()
            code, out, err, report = self._run(
                td, ["--variants", "baseline", "new", "new_seam_off", "--out-dir", td,
                     "--stall", "1.5"], _fake_pynvml())
            took = time.time() - t0
            log = Path(td, "report_logs", "baseline.log").read_text()
        self.assertEqual(code, 1)
        self.assertLess(took, 60)
        self.assertRegex(out, r"v100_bench: new: \d+\.\d\d fps")       # the rest still ran
        for name in ("baseline", "new_seam_off"):
            self.assertRegex(err, rf"v100_bench: {name} FAILED: no progress in the 1\.5 s "
                                  r"since frame [12] was reported \(--stall\): its threads' "
                                  r"stacks are in its log; killed")
            self.assertIn(f"v100_bench: {name}: the end of its log:", err)
            self.assertIn(f"| `{name}` | failed |", report)
        # where it was: both threads, by function, in the job's output, the report and the log
        for text in (err, report, log):
            self.assertIn("shim: frame 2 done, and now nothing", text)
            self.assertIn("hang_like_run_2", text)
            self.assertIn("waiting_for_a_frame", text)
        self.assertEqual(err.count("hang_like_run_2"), 2 * log.count("hang_like_run_2"))
        self.assertNotIn("the end of its log", out)
        self.assertIn("| this report | complete: 3 variants, 2 failed |", report)
        lines = [json.loads(ln[len(vb.RESULT_PREFIX):]) for ln in out.splitlines()
                 if ln.startswith(vb.RESULT_PREFIX)]
        self.assertEqual([(d["variant"], d["ok"]) for d in lines],
                         [("baseline", False), ("new", True), ("new_seam_off", False)])
        self.assertIn("--stall", lines[0]["stuck"])

    def test_the_time_limit_is_per_variant(self):
        with tempfile.TemporaryDirectory() as td, \
                mock.patch.dict(os.environ, {"SHIM_HANG": "new"}):
            code, _out, err, report = self._run(
                td, ["--variants", "new", "--out-dir", td, "--stall", "0", "--timeout", "4"],
                _fake_pynvml())
        self.assertEqual(code, 1)
        self.assertIn("new FAILED: still running after 4 s (--timeout): its threads' stacks "
                      "are in its log; killed", err)
        self.assertIn("hang_like_run_2", report)

    def test_a_child_does_not_wait_for_its_threads_to_leave(self):
        # the result is on disk: the child leaves, whatever is still running in it
        with tempfile.TemporaryDirectory() as td, \
                mock.patch.dict(os.environ, {"SHIM_LEAVES": "not-ours"}):
            t0 = time.time()
            code, _out, err, _report = self._run(
                td, ["--variants", "new", "--out-dir", td, "--timeout", "30"], _fake_pynvml())
            self.assertEqual(code, 0, err)
            self.assertLess(time.time() - t0, 20)
        # one of the converter's own left behind is a failure, by name
        with tempfile.TemporaryDirectory() as td, \
                mock.patch.dict(os.environ, {"SHIM_LEAVES": "osv-enc-2"}):
            code, _out, err, _report = self._run(
                td, ["--variants", "new", "new_fault", "--out-dir", td, "--timeout", "30"],
                _fake_pynvml())
        self.assertEqual(code, 1)
        self.assertIn("new FAILED: the conversion left threads running: osv-enc-2", err)
        self.assertIn("new_fault FAILED: the conversion left threads running: osv-enc-2", err)

    def test_idle_engines_and_unreadable_counters_fail_the_run(self):
        fake = _fake_pynvml(enc=0.0)

        def not_supported(h):
            raise fake.NVMLError("Not Supported")
        fake.nvmlDeviceGetDecoderUtilization = not_supported
        with tempfile.TemporaryDirectory() as td:
            code, _out, err, report = self._run(td, ["--variants", "new", "--out-dir", td], fake)
        self.assertEqual(code, 1)
        self.assertRegex(err, r"new: NVENC utilisation was 0 % in all \d+ samples")
        self.assertIn("NVML could not read 'dec' on this driver/container "
                      "(NVMLError: Not Supported)", err)
        self.assertIn("| `new` | failed |", report)

    def test_a_check_that_is_not_the_one_asked_for_fails(self):
        """Engines that must agree and do not; a compile that did not happen."""
        with tempfile.TemporaryDirectory() as td, \
                mock.patch.dict(os.environ, {"SHIM_CHECK_DIFFERS": "7", "SHIM_NO_COMPILE": "1"}):
            code, out, err, report = self._run(
                td, ["--variants", "check_threads", "check_compile", "new_compile", "new_t2",
                     "--out-dir", td], _fake_pynvml())
        self.assertEqual(code, 1)
        self.assertIn("check_threads FAILED: Y: 7 of 2000 codes differ (max 1) where the two "
                      "engines must give the same output (the default engine run twice: 0 "
                      "differ, max 0)", err)
        self.assertIn("check_compile FAILED: seam_compile ran as False, the variant asked for "
                      "True (no compiler here)", err)
        self.assertIn("new_compile FAILED: seam_compile ran as False, the variant asked for "
                      "True", err)
        self.assertRegex(out, r"v100_bench: new_t2: \d+\.\d\d fps")
        self.assertIn("| this report | complete: 4 variants, 3 failed |", report)

    def test_only_the_named_files_are_kept(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = os.path.join(td, "out")
            code, out, err, report = self._run(
                td, ["--variants", "baseline", "new", "new_corrected", "probe_decode",
                     "--keep-only", "new", "new_corrected", "--out-dir", out_dir],
                _fake_pynvml())
            left = sorted(os.listdir(out_dir))
        self.assertEqual(code, 0, err)
        self.assertEqual(left, ["v100_bench_new.mp4", "v100_bench_new_corrected.mp4"])
        self.assertIn("converted files kept in", out)
        self.assertIn("(new, new_corrected)", out)
        # the probe decodes and nothing else: no encoder is expected of it
        self.assertRegex(out, r"v100_bench: probe_decode: \d+\.\d\d fps")
        self.assertRegex(report, r"\| `probe_decode` \| \d+\.\d\d \|")

    def test_a_clean_run_exits_zero_and_keeps_files_when_asked(self):
        with tempfile.TemporaryDirectory() as td:
            out_dir = os.path.join(td, "out")
            code, out, err, report = self._run(
                td, ["--variants", "baseline", "new", "--keep", "--out-dir", out_dir],
                _fake_pynvml())
            left = sorted(os.listdir(out_dir))
        self.assertEqual(code, 0, err)
        self.assertEqual(left, ["v100_bench_baseline.mp4", "v100_bench_new.mp4"])
        self.assertNotIn("## Failures", report)
        self.assertIn("converted files kept in", out)


_PARENT = '''
import functools, sys
sys.path.insert(0, {tests!r})
import test_v100_bench as t
sys.modules["pynvml"] = t._fake_pynvml()
t.vb.SAMPLE_S = 0.05
t.vb.run_child = functools.partial(t.vb.run_child, script={shim!r})
raise SystemExit(t.vb.main())
'''


@unittest.skipIf(sys.platform == "win32", "POSIX signals")
class TestStoppedRun(unittest.TestCase):
    """The benchmark as a real process that is stopped while a variant hangs.

    Run 2 on the V100 ended this way (the job's limit), with no report and
    no child log. NVML's answers and the conversion are the stand-ins of
    ``TestWholeRun``; the processes and the signals are real.
    """

    def _start(self, td):
        td = Path(td)
        (td / "shim.py").write_text(_SHIM.format(tool=str(TOOL)))
        (td / "parent.py").write_text(_PARENT.format(tests=str(ROOT / "tests"),
                                                     shim=str(td / "shim.py")))
        (td / "clip.OSV").write_bytes(b"")
        proc = subprocess.Popen(
            [sys.executable, str(td / "parent.py"), str(td / "clip.OSV"), "--report",
             str(td / "report.md"), "--frames", "4", "--out-dir", str(td / "out"),
             "--variants", "baseline", "new", "new_sync", "--timeout", "600", "--stall", "0"],
            env=dict(os.environ, SHIM_HANG="new"), stdout=subprocess.PIPE,
            stderr=subprocess.PIPE, text=True, start_new_session=True)
        self.addCleanup(self._gone, proc)
        log = td / "report_logs" / "new.log"
        end = time.time() + 120
        while time.time() < end and proc.poll() is None:
            if log.exists() and "and now nothing" in log.read_text():
                break
            time.sleep(0.1)
        else:
            self.fail(f"the second variant never got to its hang: {proc.communicate()}")
        return proc, td, log

    @staticmethod
    def _gone(proc):
        try:
            os.killpg(proc.pid, signal.SIGKILL)           # the harness and any child of it
        except ProcessLookupError:
            pass
        proc.wait()
        for f in (proc.stdout, proc.stderr):
            f.close()

    def test_the_report_is_on_disk_while_it_runs_and_survives_a_kill(self):
        with tempfile.TemporaryDirectory() as td:
            proc, td, log = self._start(td)
            os.killpg(proc.pid, signal.SIGKILL)           # no chance to write anything
            proc.wait()
            report = (td / "report.md").read_text()
            self.assertIn("| this report | in progress: 1 of 3 variants done; still to run: "
                          "new, new_sync |", report)
            self.assertRegex(report, r"\| `baseline` \| \d+\.\d\d \| \d+\.\d \|")
            self.assertIn("shim: frame 2 done, and now nothing", log.read_text())
            self.assertEqual(sorted(p.name for p in (td / "report_logs").iterdir()),
                             ["baseline.log", "new.log", "preflight.log"])

    def test_asked_to_stop_it_leaves_the_stacks_and_the_report(self):
        with tempfile.TemporaryDirectory() as td:
            proc, td, log = self._start(td)
            t0 = time.time()
            proc.send_signal(signal.SIGTERM)              # how a job is stopped
            out, err = proc.communicate(timeout=60)
            self.assertLess(time.time() - t0, 30)
            self.assertEqual(proc.returncode, 1)
            report = (td / "report.md").read_text()
            kept = log.read_text()
            self.assertEqual(os.listdir(td / "out"), [])  # the unfinished file is not left
        self.assertIn("v100_bench: STOPPED during new; report written to", err)
        for text in (err, kept):
            self.assertIn("the benchmark was stopped; pid", text)
            self.assertIn("hang_like_run_2", text)
            self.assertIn("waiting_for_a_frame", text)
        self.assertIn("| this report | stopped (signal 15) during `new`, variant 2 of 3; "
                      "not finished: new, new_sync |", report)
        self.assertRegex(report, r"\| `baseline` \| \d+\.\d\d \| \d+\.\d \|")
        self.assertIn("new: the benchmark was stopped while it ran (signal 15); its log, with "
                      "its threads' stacks:", report)
        self.assertIn('v100_bench-result: {"variant":"baseline","ok":true', out)


class TestReport(unittest.TestCase):
    HEAD = {"gpu": "Tesla V100-PCIE-16GB", "uuid": "GPU-x", "driver": "580.178.04",
            "clip": "/clip.OSV", "frames": 450, "start": 0, "code": "`abc1234`",
            "when": "2026-11-14 10:00", "idle_mib": 551.0}
    PRE = {"decode": "cuda", "capability": "7.0", "total_mib": 16384, "torch": "2.14.1+cu126",
           "torch_cuda": "12.6", "arch_list": ["sm_60", "sm_70"], "pyav": "19.0.2",
           "libavcodec": "62.11.100", "python": "3.12.15", "cpus": 40, "affinity": 6}

    def test_stats(self):
        s = [{"sm": 10.0}, {"sm": 30.0}, {"sm": 20.0}, {"mem": 1.0}]
        st = vb._stats(s, "sm")
        self.assertEqual((st["mean"], st["p50"], st["max"], st["n"]), (20.0, 20.0, 30.0, 3))
        self.assertIsNone(vb._stats(s, "dec"))

    def test_report_from_a_real_profile(self):
        res = _real_result(seam_engine="gpu")
        res["memory"].update(gpu_peak_alloc_mib=6000.0, gpu_peak_reserved_mib=7000.0)
        res["switches"] = [["dp_block", 16]]              # as it comes back through JSON
        res = json.loads(json.dumps(res))
        p = res["profile"]
        samples = [{"mem": 9000.0 + i, "sm": 80.0, "enc": 30.0, "membus": 35.0}
                   for i in range(4)]
        done = _real_result(seam_engine="gpu")           # finished, then would not exit
        done["error"] = "its result was written (13.57 fps) but the process did not exit"
        rows = [{"name": "new_dp16", "res": res, "samples": samples, "tail": ""},
                {"name": "new", "res": {"error": "NVDEC utilisation was 0 %"}, "samples": [],
                 "tail": "Traceback ...\nRuntimeError: boom\n"},
                {"name": "new_sync", "res": done, "samples": [], "tail": "Thread 0x01\n"}]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "report.md"
            vb.write_report(path, dict(self.HEAD, idle_mib=None), self.PRE, rows,
                            ["new: NVDEC utilisation was 0 %"])
            text = path.read_text()
        rss = res["memory"]["peak_rss_mib"]
        self.assertIn(f"| `new_dp16` | {p['fps']:.2f} | {p['ms_per_frame']:.1f} | "
                      f"{p['cpu_cores']:.2f} | {p['setup_s']:.1f} | 9003 | 6000 / 7000 | "
                      f"{rss:.0f} | 80 / 80 | 30 / 30 | unreadable | 35 / 35 |", text)
        self.assertIn("| card memory in use before the first variant | n/a MiB |", text)
        self.assertIn("4 frames (1 warm-up left out), profile mode `events`", text)
        self.assertIn("Harness switches the conversion ran with: `dp_block=16`.", text)
        self.assertIn(f"| `main.stitch` | {p['stages']['main.stitch']['wall']:.2f} |", text)
        self.assertIn('"seam_engine": "gpu"', text)
        self.assertIn("| `new` | failed |", text)
        self.assertIn("## Failures", text)
        self.assertIn("RuntimeError: boom", text)
        self.assertIn("kernels for sm_60 sm_70", text)
        self.assertIn("| this report | complete |", text)
        # a variant that measured and then hung is failed, with what it measured
        dp = done["profile"]
        self.assertIn("| `new_sync` | failed |", text)
        self.assertIn(f"Its conversion did finish: {dp['fps']:.2f} fps, "
                      f"{dp['ms_per_frame']:.1f} ms/frame over 4 frames", text)
        self.assertIn("Thread 0x01", text)
        self.assertFalse(path.with_name("report.md.part").exists())

    def test_profile_faults_and_status_are_shown(self):
        res = _real_result()
        res["profile"]["faults"] = ["GPU timeline switched off at frame_end: RuntimeError: x"]
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "report.md"
            vb.write_report(path, dict(self.HEAD, status="in progress: 1 of 6 variants done",
                                       logs="/reports/report_logs"), self.PRE,
                            [{"name": "new", "res": res, "samples": [{"encs": 4.0}],
                              "tail": ""}], [])
            text = path.read_text()
        self.assertIn("**The profile recorded faults** (the conversion carried on): "
                      "`GPU timeline switched off at frame_end: RuntimeError: x`.", text)
        self.assertIn("| this report | in progress: 1 of 6 variants done |", text)
        self.assertIn("| each variant's whole log | `/reports/report_logs` |", text)
        self.assertIn("NVENC sessions open on the card: at most 4 at once (1 samples).", text)


class TestChecks(unittest.TestCase):
    """What a ``check_*`` variant measures, and what it is failed for."""

    @staticmethod
    def _plane(differ=0, most=0, of=1000):
        return {"differ": differ, "of": of, "max": most, "mean_where": float(most),
                "rows": [10, 12] if differ else None, "over_1": 0, "over_4": 0,
                "frames": 3, "frames_differ": min(differ, 3)}

    def _check(self, y=(0, 0), own=(0, 0), **options):
        return {"frames": 3, "step": 150, "planes": {"Y": self._plane(*y), "UV": self._plane()},
                "planes_self": {"Y": self._plane(*own), "UV": self._plane()},
                "mismatch": {"ref": {"pre": 41.0, "post": 30.5, "flow_frames": 3},
                             "alt": {"pre": 41.0, "post": 30.25, "flow_frames": 2}},
                "options": options, "seam_compile_error": None}

    def test_codes_are_compared_as_10_bit(self):
        a = np.full((6, 8), 512 << 6, np.uint16)
        b = a.copy()
        self.assertEqual(vb._code_diff(a, b), {"differ": 0, "of": 48, "max": 0, "mean_where": 0.0,
                                               "rows": None, "over_1": 0, "over_4": 0})
        b[2, 1] += 1 << 6                                 # one code
        b[4, 5] -= 6 << 6                                 # six codes, the other way
        b[4, 6] += 2 << 6
        b[0, 0] += 1                                      # below the 10 bits: not a code
        d = vb._code_diff(a, b)
        self.assertEqual(d, {"differ": 3, "of": 48, "max": 6, "mean_where": 3.0,
                             "rows": [2, 4], "over_1": 2, "over_4": 1})
        # frames are added up: counts summed, the largest kept, the rows widened
        b2 = a.copy()
        b2[5, 0] += 9 << 6
        tot = vb._merge_diff(None, d)
        tot = vb._merge_diff(tot, vb._code_diff(a, a))
        tot = vb._merge_diff(tot, vb._code_diff(a, b2))
        tot.pop("_sum")
        self.assertEqual(tot, {"differ": 4, "of": 144, "max": 9, "mean_where": 4.5,
                               "rows": [2, 5], "over_1": 3, "over_4": 2, "frames": 3,
                               "frames_differ": 2})

    def test_engines_that_must_match(self):
        ok = self._check(seam_threads=2, seam_compile=False)
        self.assertEqual(vb.check_problems("check_threads", ok), [])
        # one code anywhere is a failure where the card is deterministic...
        bad = vb.check_problems("check_threads", self._check(y=(1, 1), seam_threads=2))
        self.assertEqual(len(bad), 1)
        self.assertIn("Y: 1 of 1000 codes differ (max 1) where the two engines must give the "
                      "same output (the default engine run twice: 0 differ, max 0)", bad[0])
        # ... and where it is not (MPS: the same kernels differ run to run), the
        # variant may differ by what the default engine differs from itself by
        noisy = self._check(y=(500, 1), own=(430, 1), seam_threads=2)
        self.assertEqual(vb.check_problems("check_threads", noisy), [])
        self.assertEqual(len(vb.check_problems(
            "check_threads", self._check(y=(500, 2), own=(430, 1), seam_threads=2))), 1)
        self.assertEqual(len(vb.check_problems(
            "check_threads", self._check(y=(900, 1), own=(430, 1), seam_threads=2))), 1)
        # the engine must have run as the variant says
        self.assertEqual(vb.check_problems("check_threads", self._check(seam_threads=0)),
                         ["seam_threads ran as 0, the variant asked for 2"])

    def test_a_compile_that_did_not_happen_is_named(self):
        c = self._check(y=(40, 2), seam_compile=False)
        c["seam_compile_error"] = "RuntimeError: no C compiler"
        self.assertEqual(vb.check_problems("check_compile", c),
                         ["seam_compile ran as False, the variant asked for True "
                          "(RuntimeError: no C compiler)"])
        # differences are what this check is for: reported, not failed
        self.assertEqual(vb.check_problems("check_compile",
                                           self._check(y=(40, 2), seam_compile=True)), [])
        self.assertEqual(vb.check_problems("check_blur", self._check(y=(40, 2))), [])

    def test_the_table(self):
        text = "\n".join(vb.check_table(self._check(y=(40, 2), seam_compile=True)))
        self.assertIn("3 frames compared (every 150th of the run), as 10-bit codes.", text)
        self.assertIn('`{"seam_compile": true}`', text)
        self.assertIn("| Y | 40 | 1000 | 4.0000 % | 3 of 3 | 2 | 2.0 | 0 | 0 | 10 to 12 |", text)
        self.assertIn("| UV | 0 | 1000 | 0.0000 % | 0 of 3 | 0 | 0.0 | 0 | 0 | none |", text)
        self.assertIn("| Y, default engine run twice | 0 | 1000 |", text)
        self.assertIn("| default | 41.000 | 30.500 | 3 |", text)
        self.assertIn("| the variant's | 41.000 | 30.250 | 2 |", text)
        self.assertIn("10-bit codes", text)

    def test_a_check_in_the_report_and_the_log_line(self):
        res = {"check": self._check(seam_threads=2), "memory": {"peak_rss_mib": 5000.0},
               "total_s": 61.5, "switches": [["probe", "check"]]}
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "report.md"
            vb.write_report(path, TestReport.HEAD, dict(TestReport.PRE, clip_fps=29.97),
                            [{"name": "check_threads", "res": res, "samples": [{"sm": 5.0}],
                              "tail": ""}], [])
            text = path.read_text()
        self.assertIn("| `check_threads` | a check: see its section |", text)
        self.assertIn("61.5 s in all, 1 NVML samples.", text)
        self.assertIn("| Y | 0 | 1000 | 0.0000 % |", text)
        self.assertIn("The clip is 29.97 fps: real time is 33.4 ms a frame.", text)
        line = json.loads(vb.result_line("check_threads", res, [])[len(vb.RESULT_PREFIX):])
        self.assertEqual(line["check"]["planes"]["Y"]["differ"], 0)
        self.assertNotIn("nvml_steady", line)

    @unittest.skipIf(torch is None, "torch not installed")
    def test_blur_switch_on_a_real_seam_stack(self):
        from tests.test_seam_gpu import _seam
        applied = []
        with mock.patch.object(seam_gpu.SeamGpu, "__init__", seam_gpu.SeamGpu.__init__):
            sw = {"blur_matrix_max": 4096}
            vb.apply_switches(sw, applied)
            self.assertEqual(len(vb.switch_problems(sw, applied)), 1)
            s, _ = _seam()
            self.assertEqual(vb.switch_problems(sw, applied), [])
            # a check sets it on one of its two engines itself: nothing is patched
            before = seam_gpu.SeamGpu.__init__
            vb.apply_switches({"probe": "check", "blur_matrix_max": 4096}, [])
            self.assertIs(seam_gpu.SeamGpu.__init__, before)
        self.assertEqual(s.blur_matrix_max, 4096)
        self.assertEqual(_seam()[0].blur_matrix_max, seam_gpu._BLUR_MATRIX_MAX)
        # the blur it switches between gives the same picture either way
        x = torch.from_numpy(np.random.default_rng(2).uniform(
            0, 1, (1, 1, 48, 2048)).astype(np.float32))
        ref = _seam()[0].blur(x, sx=3.0, sy=2.0)
        self.assertLess(float((s.blur(x, sx=3.0, sy=2.0) - ref).abs().max()), 1e-5)


class TestSteadyState(unittest.TestCase):
    def test_only_the_measured_frames_count(self):
        samples = [{"sm": 0.0}, {"sm": 1.0, "frame": 0}, {"sm": 2.0, "frame": 29},
                   {"sm": 60.0, "frame": 30}, {"sm": 80.0, "frame": 449},
                   {"sm": 3.0, "frame": 450}]
        self.assertEqual([s["sm"] for s in vb.steady(samples, 450)], [60.0, 80.0])
        self.assertEqual([s["sm"] for s in vb.steady(samples, 450, 0)], [1.0, 2.0, 60.0, 80.0])
        self.assertEqual(vb.steady([{"sm": 1.0}], 450), [])

    def test_the_log_line_and_the_report_use_the_profile_warm_up(self):
        res = json.loads(json.dumps(_real_result(seam_engine="gpu")))
        p = res["profile"]
        self.assertEqual((p["frames"], p["warmup_frames"]), (4, 1))
        samples = [{"sm": 5.0, "dec": 1.0}, {"sm": 10.0, "dec": 50.0, "frame": 0},
                   {"sm": 40.0, "dec": 90.0, "frame": 1}, {"sm": 60.0, "dec": 100.0, "frame": 3},
                   {"sm": 20.0, "dec": 2.0, "frame": 4}]
        line = json.loads(vb.result_line("new", res, samples)[len(vb.RESULT_PREFIX):])
        self.assertEqual(line["nvml_steady"]["sm"], {"mean": 50.0, "max": 60.0, "n": 2})
        self.assertEqual(line["nvml_steady"]["dec"], {"mean": 95.0, "max": 100.0, "n": 2})
        self.assertEqual(line["nvml"]["sm"]["n"], 5)
        with tempfile.TemporaryDirectory() as td:
            path = Path(td) / "report.md"
            vb.write_report(path, TestReport.HEAD, dict(TestReport.PRE, clip_fps=29.97),
                            [{"name": "new", "res": res, "samples": samples, "tail": ""}], [])
            text = path.read_text()
        self.assertIn("The clip is 29.97 fps: real time is 33.4 ms a frame.", text)
        self.assertIn(f"| `new` | {p['fps']:.2f} | {p['fps'] / 29.97:.2f} | 50 / 60 | "
                      "unreadable | 95 / 100 | unreadable | 2 |", text)

    def test_the_clip_rate(self):
        with tempfile.TemporaryDirectory() as td:
            clip = os.path.join(td, "clip.mp4")
            with av.open(clip, "w") as out:
                vs = out.add_stream("mpeg4", rate=Fraction(30000, 1001))
                vs.width, vs.height, vs.pix_fmt = 64, 64, "yuv420p"
                for _ in range(5):
                    fr = av.VideoFrame.from_ndarray(np.zeros((64, 64, 3), np.uint8), "rgb24")
                    out.mux(vs.encode(fr))
                out.mux(vs.encode())
            self.assertEqual(vb.clip_rate(clip), 29.97)
        with self.assertRaises(Exception):
            vb.clip_rate("/nonexistent/clip.OSV")


class TestCommandLine(unittest.TestCase):
    def test_code_id(self):
        code, out, _err = _run_main(["--code-id"], None)
        self.assertEqual(code, 0)
        self.assertEqual(out.strip(), vb.code_id())
        self.assertRegex(vb.code_id(), r"^[0-9a-f]{12}$")

    def test_bad_arguments_are_refused_before_anything_runs(self):
        for argv in (["clip.OSV"], ["--report", "r.md"],
                     ["clip.OSV", "--report", "r.md", "--variants", "new", "newish"],
                     ["clip.OSV", "--report", "r.md", "--variants", "new", "--keep-only",
                      "new_corrected"],
                     ["clip.OSV", "--report", "r.md", "--frames", "0"],
                     ["clip.OSV", "--report", "r.md", "--timeout", "0"],
                     ["clip.OSV", "--report", "r.md", "--stall", "-1"]):
            code, _out, err = _run_main(argv, _fake_pynvml())
            self.assertEqual(code, 2, argv)
            self.assertIn("error:", err)

    def test_limits_are_sized_to_the_card(self):
        # run 2: 84 s and 155 s for 450 frames; a hang must not cost half an hour
        self.assertEqual(vb.variant_timeout(450), 600.0)
        self.assertEqual(vb.variant_timeout(30), 600.0)
        self.assertEqual(vb.variant_timeout(1800), 1950.0)
        self.assertLessEqual(vb.FIRST_FRAME_S, vb.VARIANT_TIMEOUT_S)
        self.assertLess(vb.STALL_S, vb.FIRST_FRAME_S)
        # a variant hanging at frame 30, as five did, costs about three minutes; all 26
        # doing so (the worst --all that still starts its frames) an hour and a half at most
        self.assertLess(60 + vb.STALL_S + vb.DUMP_WAIT_S, 200)
        self.assertEqual(len(vb.VARIANTS), 26)
        self.assertLess(len(vb.VARIANTS) * (60 + vb.STALL_S + vb.DUMP_WAIT_S), 3600 * 1.5)
        # a variant that compiles the seam kernels gets longer, to its first frame and in all
        self.assertEqual(vb.compile_extra("new"), 0.0)
        self.assertEqual(vb.compile_extra("new_compile_t2"), vb.COMPILE_EXTRA_S)
        self.assertEqual(vb.compile_extra("check_compile"), vb.COMPILE_EXTRA_S)

    def test_folders(self):
        with tempfile.TemporaryDirectory() as td:
            td = Path(td)
            self.assertEqual(vb.folder_problems(td / "a" / "report.md", td / "b", 450, 1), [])
            self.assertTrue((td / "a").is_dir() and (td / "b").is_dir())
            (td / "file").write_bytes(b"")
            got = vb.folder_problems(td / "file" / "report.md", td / "b", 450, 1)
            self.assertEqual(len(got), 1)
            self.assertIn("report folder", got[0])
            got = vb.folder_problems(td / "report.md", td / "b", 10 ** 9, 10)
            self.assertEqual(len(got), 1)
            self.assertIn("MiB free", got[0])


if __name__ == "__main__":
    unittest.main()
