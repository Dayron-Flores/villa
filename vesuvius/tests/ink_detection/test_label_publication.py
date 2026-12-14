"""Directory publication tests for the label converter."""
from pathlib import Path

import numpy as np
import pytest
import tifffile
from vc_reader.reader import open_group
from vesuvius.ink_detection.preprocessing import create_label_zarrs as conv


def inventory(folder):
    return {f.relative_to(folder): f.read_bytes() for f in folder.rglob("*") if f.is_file()}


@pytest.mark.parametrize("ext", [".png", ".tif"])
@pytest.mark.parametrize("prior", [False, True])
def test_interrupted_labels_leave_no_partial_or_replaced_pyramid(tmp_path, monkeypatch, prior, ext):
    src = tmp_path / ("w_inklabels" + ext)
    out = src.with_suffix(".zarr")
    x = np.arange(63, dtype=np.uint8).reshape((7, 9))

    def store(a):
        if ext == ".png":
            import cv2
            assert cv2.imwrite(str(src), a)
        else:
            tifffile.imwrite(src, a)

    if prior:
        store(x)
        conv.convert_image(src, levels=3)
    old = inventory(out)
    store(255 - x)
    with monkeypatch.context() as mp:
        def fail(*args, **kwargs):
            raise OSError("interrupted reduction")
        mp.setattr(conv, "write_pyramid_level", fail)
        with pytest.raises(OSError, match="interrupted reduction"):
            conv.convert_image(src, levels=3, overwrite=prior)
    assert out.exists() == prior
    assert inventory(out) == old
    assert not list(tmp_path.glob(".label-stage-*"))
    assert conv.convert_image(src, levels=3, overwrite=prior)["status"] == "written"
    group = open_group(out)
    assert group.attrs["multiscales"][0]["name"] == out.stem
    for level in range(3):
        stride = 2 ** level
        np.testing.assert_array_equal(group[str(level)][32], (255 - x)[::stride, ::stride])


@pytest.mark.parametrize("restore", [False, True])
def test_preserve_last_known_good_after_failed_rename(tmp_path, monkeypatch, restore):
    out = tmp_path / "w_inklabels.zarr"
    x = np.arange(63, dtype=np.uint8).reshape(7, 9)
    conv.write_label_pyramid(x, out, levels=2)
    good = inventory(out)
    rename = Path.rename

    def fail(source, target):
        if target == out and (not restore or source.name == out.name):
            raise OSError("publish failure")
        return rename(source, target)

    monkeypatch.setattr(Path, "rename", fail)
    with pytest.raises(OSError, match="publish failure"):
        conv.write_label_pyramid(255 - x, out, levels=2, overwrite=True)
    if restore:
        assert inventory(out) == good
        assert not list(tmp_path.glob(".label-stage-*"))
    else:
        saved = list(tmp_path.glob(".label-stage-*/previous-w_inklabels.zarr"))
        assert len(saved) == 1 and inventory(saved[0]) == good
