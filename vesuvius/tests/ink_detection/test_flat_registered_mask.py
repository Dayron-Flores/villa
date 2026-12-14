from pathlib import Path

import numpy as np
import pytest
import tifffile

from vesuvius.ink_detection.inference.infer import load_grayscale_mask, parse_args


@pytest.mark.parametrize("scale", [1, 2, 4])
@pytest.mark.parametrize("mode", ["all", "any"])
def test_registered_mask_matches_literal_blocks(tmp_path, scale, mode):
    path = tmp_path / "mask.tif"
    values = np.arange(6 * scale * scale, dtype=np.uint16).reshape(2 * scale, 3 * scale)
    values[values % 3 == 2] = 0
    values[:scale, :scale] = 1200
    values[-scale:, -scale:] = 0
    tifffile.imwrite(path, values, photometric="minisblack")
    observed = load_grayscale_mask(path, (2, 3), pool=mode)
    reduce = all if mode == "all" else any
    expected = [[reduce(values[y*scale:(y+1)*scale, x*scale:(x+1)*scale].flat)
                 for x in range(3)] for y in range(2)]
    np.testing.assert_array_equal(observed, expected)
    np.testing.assert_array_equal(load_grayscale_mask(path, (2, 3)), values[:2, :3] != 0)


@pytest.mark.parametrize("shape", [(3, 5), (4, 9), (8, 8), (2, 2)])
def test_bad_mask_scale_rejected(tmp_path, shape):
    path = tmp_path / "mask.tif"
    tifffile.imwrite(path, np.ones(shape, np.uint8))
    with pytest.raises(ValueError, match="same integer scale"):
        load_grayscale_mask(path, (2, 3), pool="all")


def test_mask_options_are_explicit():
    args = parse_args(["--mask-pool", "any", "--mask-path", "high.tif"])
    assert args.mask_pool == "any" and args.mask_path == Path("high.tif")
    with pytest.raises(SystemExit):
        parse_args(["--mask-pool", "all"])
    with pytest.raises(SystemExit):
        parse_args(["--mask-path", "f.tif", "--folder", "folder", "--mask-pool", "all"])
