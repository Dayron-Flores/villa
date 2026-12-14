import numpy as np
import pytest

from vesuvius.ink_detection.inference import infer


def test_raw_requires_opt_in_and_respects_checkpoint():
    flag = infer.parse_args(["--allow-raw-input"])
    convert = infer.flat_preprocessing_from_config
    cfg = infer.NormalizationConfig.from_value("none")
    with pytest.raises(ValueError):
        convert(cfg)
    assert convert(cfg, allow_raw=flag.allow_raw_input) == "raw_float32"
    robust = infer.NormalizationConfig.from_value("robust_mad")
    assert convert(robust, allow_raw=True) == "tifxyz_robust"


@pytest.mark.parametrize("dtype", [np.uint8, np.uint16, np.float32])
def test_raw_native_units_with_padding_and_reverse(dtype):
    x = np.arange(60).reshape(3, 4, 5).astype(dtype)
    if dtype != np.uint8:
        x = x + 510
    if dtype == np.float32:
        x = x - 520.25
    r = infer.FlatPatchReader(input_path="", resolution="0", depth_axis_first=True,
                              height=4, width=5, layer_indices=np.array([2, 1, 0]),
                              output_depth=5, preprocessing="raw_float32")
    r._array = x
    patch = r.read(0, 0, 6, 6)
    out = infer.normalize_flat_patch(patch.transpose(2, 0, 1), "raw_float32")
    expected = np.zeros((5, 6, 6), np.float32)
    expected[1:4, :4, :5] = x[::-1]
    assert out.dtype == np.float32
    np.testing.assert_array_equal(out, expected)
