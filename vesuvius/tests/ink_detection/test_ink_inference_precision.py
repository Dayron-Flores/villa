import pytest
import torch

from vesuvius.ink_detection.inference import infer, infer_full3d_tifxyz, inference_runtime


@pytest.mark.parametrize("authored", ["no", "False", False, "off", "none", "disabled", "float32", "fp32"])
def test_explicit_no_amp_is_distinct_from_missing(authored):
    cfg = {"config": {"mixed_precision": authored}}
    assert inference_runtime.resolve_amp_dtype("auto", cfg) is torch.float32
    assert inference_runtime.resolve_amp_dtype("fp16", cfg) is torch.float16
    assert inference_runtime.resolve_amp_dtype("default", cfg) is None


def test_legacy_defaults_and_overrides():
    assert inference_runtime.resolve_amp_dtype("auto", {}) is None
    assert inference_runtime.resolve_amp_dtype("auto", {"config": {"mixed_precision": None}}) is None
    cfg = {"config": {"mixed_precision": "bf16"}}
    assert inference_runtime.resolve_amp_dtype("auto", cfg) is torch.bfloat16
    assert inference_runtime.resolve_amp_dtype("fp32", cfg) is torch.float32
    assert infer.parse_args(["--amp-dtype", "fp32"]).amp_dtype == "fp32"
    args = infer_full3d_tifxyz.parse_args(["surface", "model.pth", "out", "--amp-dtype", "fp32"])
    assert args.amp_dtype == "fp32"


def test_autocast_request(monkeypatch):
    monkeypatch.setattr(torch, "autocast", lambda device, **kw: (device, kw))
    cm = inference_runtime.cuda_inference_autocast
    assert cm(torch.float32) == ("cuda", {"enabled": False})
    assert cm(None) == ("cuda", {"dtype": None})
    assert cm(torch.bfloat16) == ("cuda", {"dtype": torch.bfloat16})


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_disabled_autocast_inside_outer_context():
    x = torch.ones((4, 4), device="cuda")
    with torch.autocast("cuda", dtype=torch.float16):
        with inference_runtime.cuda_inference_autocast(torch.float32):
            assert (x @ x).dtype == torch.float32
        assert (x @ x).dtype == torch.float16


def test_per_member_contract(monkeypatch):
    cfg = {"patch_size": 4, "input_depth": 3, "preprocessing": "tifxyz_robust"}
    def init(path, **kw):
        return infer.ConfiguredModel(
            model=torch.nn.Identity(), **cfg,
            amp_dtype=torch.float32 if str(path) == "a" else torch.float16,
        )
    monkeypatch.setattr(infer, "configure_single_model", init)
    args = ["input", "a", "out", "--ensemble-checkpoint", "b"]
    with pytest.raises(ValueError, match="amp_dtype"):
        infer.configure_model(infer.parse_args(args))
    model = infer.configure_model(infer.parse_args(args + ["--ensemble-member-amp"]))
    assert [m.dtype for m in model.model.members] == [torch.float32, torch.float16]
    assert model.amp_dtype == torch.float32
    with pytest.raises(SystemExit):
        infer.parse_args(args + ["--ensemble-member-amp", "--amp-dtype", "fp16"])


@pytest.mark.skipif(not torch.cuda.is_available(), reason="requires CUDA")
def test_independent_member_dtypes_on_cuda():
    class Probe(torch.nn.Module):
        def forward(self, x):
            y = x @ x
            self.seen = y.dtype
            return y

    probes = [Probe(), Probe(), Probe()]
    expected = [torch.float16, torch.float32, torch.bfloat16]
    if not torch.cuda.is_bf16_supported():
        expected[-1] = torch.float16
    members = [infer._MemberAutocast(m, d) for m, d in zip(probes, expected)]
    with torch.autocast("cuda", dtype=torch.float16):
        out = infer.ProbabilityMeanEnsemble(members)(torch.ones((8, 8), device="cuda"))
    assert [p.seen for p in probes] == expected
    assert out.dtype == torch.float32
