"""Regression tests for rectangular sampling, coarse discovery and exclusion masks."""

from dataclasses import replace
from pathlib import Path

import numpy as np
import pytest

from vesuvius.ink_detection.config import InkDataConfig
from vesuvius.ink_detection.data import patch_finding_default as default
from vesuvius.ink_detection.data.patch_cache import (
    load_patch_cache,
    patch_finding_cache_token,
    save_patch_cache,
)
from vesuvius.ink_detection.types import Patch, Segment


def make_segment(root, shape=(4, 4), coverage=0., subtiling=False, overlap=1.):
    cfg = InkDataConfig.from_mapping({
        "mode": "flat",
        "patch_size": [3, *shape],
        "patch_overlap": overlap,
        "patch_min_labeled_coverage": coverage,
        "image_normalization": "none",
        "out_dir": str(root),
        "dataloader_workers": 1,
        "patch_finding_type": "subtiling" if subtiling else "default",
        "patch_finding_filter_empty_tile": True,
        "datasets": [{"segments_path": str(root), "volume_scale": 0}],
    })
    return Segment(cfg, cfg.datasets[0], 0, "test", root, "test",
                   Path("ct"), Path("ink"), Path("sup"), Path("val"))


def arrays(h, w):
    def volume(depth, positive):
        a = np.zeros((depth,h,w), dtype=np.uint8)
        if positive:
            a[depth//2] = 255
        return a
    return {"ct": volume(7, True), "ink": volume(3, True),
            "sup": volume(5, True), "val": volume(1, False)}


@pytest.mark.parametrize("height,width", [(6, 2), (2, 6), (4, 4)])
@pytest.mark.parametrize("unlabeled", [True, False])
def test_stride_scales_each_axis(tmp_path, height, width, unlabeled):
    seg = make_segment(tmp_path, shape=(height,width))
    store = arrays(12, 12)
    finder = default.find_segment_patches
    if unlabeled:
        seg = replace(seg, validation_mask=None, supervision_mask=None, inklabels=None)
        finder = default.find_segment_unlabeled_patches
    train, val = finder(seg, lambda path, level: store[str(path)])
    assert not val
    assert [p.bbox[1:3] for p in train] == [
        (y, x) for y in range(0,12,height) for x in range(0,12,width)
    ]
    assert all(p.bbox[0] == 2 for p in train)


def test_anisotropic_scan_scale(tmp_path):
    seg = make_segment(tmp_path, shape=(4,4))
    cfg = seg.data_config
    seg = replace(seg, data_config=replace(cfg,patch_finding=replace(cfg.patch_finding,scan_scale=1)))
    stores = [arrays(8,12), arrays(4,4)]
    train, _ = default.find_segment_patches(seg, lambda path, level: stores[level][str(path)])
    assert [p.bbox[1:3] for p in train] == [(y,x) for y in (0,4) for x in (0,3,6,9)]



@pytest.mark.parametrize("unlabeled", [True, False])
def test_grid_cache_distinguishes_rectangular_and_rescaled(tmp_path,unlabeled):
    seg = make_segment(tmp_path)
    cfg = replace(seg.data_config,discovery_mode="unlabeled" if unlabeled else "labeled")
    assert "-xy" not in patch_finding_cache_token(cfg)
    assert "-xy" in patch_finding_cache_token(replace(cfg,patch_size=(3,8,2)))
    changed = replace(cfg,patch_finding=replace(cfg.patch_finding,scan_scale=1))
    assert "-xy" in patch_finding_cache_token(changed)

@pytest.mark.parametrize("kind", ["sup","val"])
def test_coarse_blank_does_not_authorize_masked_sample(tmp_path, kind):
    seg = make_segment(tmp_path, shape=(4,4))
    cfg = seg.data_config
    seg = replace(seg, data_config=replace(cfg,patch_finding=replace(cfg.patch_finding,scan_scale=1)))
    stores = [arrays(4,8), arrays(2,4)]
    for item in stores:
        item['sup'][:] = 0
    mask = stores[0][kind]
    mask[mask.shape[0]//2, 1, 1] = 255
    train, _ = default.find_segment_unlabeled_patches(seg, lambda path, level: stores[level][str(path)])
    assert [p.bbox[2] for p in train] == [4]


def test_coarse_without_masks_keeps_both_windows(tmp_path):
    seg = make_segment(tmp_path, shape=(4,4))
    cfg = seg.data_config
    seg = replace(seg, validation_mask=None, supervision_mask=None,
                  data_config=replace(cfg,patch_finding=replace(cfg.patch_finding,scan_scale=1)))
    stores = [arrays(4,8), arrays(2,4)]
    train, _ = default.find_segment_unlabeled_patches(seg, lambda path, level: stores[level][str(path)])
    assert [p.bbox[2] for p in train] == [0,4]


@pytest.mark.parametrize("mode", ["labeled", "unlabeled"])
@pytest.mark.parametrize(
    "original,requested",
    [((3, 6, 2), (3, 2, 6)), ((3, 4, 4), (3, 8, 8)), ((3, 4, 4), (5, 4, 4))],
)
def test_explicit_patch_cache_rejects_changed_shape(tmp_path, mode, original, requested):
    path = tmp_path / "shared.json"
    segment = make_segment(tmp_path, shape=original[1:])
    cfg = replace(segment.data_config, patch_cache_filename=path, discovery_mode=mode)
    segment = replace(segment, data_config=cfg)
    patch = Patch(segment, (0, 0, 0, *original), is_unlabeled=mode == "unlabeled")
    save_patch_cache(path, [patch])
    loaded = load_patch_cache(path, config=cfg, segments=[segment])
    assert loaded is not None and [p.bbox for p in loaded] == [patch.bbox]
    changed = replace(cfg, patch_size=requested)
    new_segment = replace(segment, data_config=changed)
    assert load_patch_cache(path, config=changed, segments=[new_segment]) is None
