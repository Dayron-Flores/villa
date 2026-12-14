"""Partial state dictionaries remain supported when they actually load parameters."""
from collections import OrderedDict

import pytest
import torch
from torch import nn

from vesuvius.ink_detection.inference.infer import load_flat_inference_state


@pytest.mark.parametrize("prefix", ["", "module.", "_orig_mod.", "module._orig_mod.", "_orig_mod.module."])
def test_wrapped_state_restored_without_mutating_input(prefix):
    model = nn.Linear(2, 1)
    state = OrderedDict([(prefix + "weight", torch.ones_like(model.weight))])
    before = list(state)
    result = load_flat_inference_state(model, state)
    assert list(state) == before
    assert result.missing_keys == ["bias"] and result.unexpected_keys == []
    torch.testing.assert_close(model.weight, torch.ones_like(model.weight))


def test_native_module_name_takes_precedence():
    model = nn.Module()
    model.module = nn.Linear(2, 1)
    state = {"module.weight": torch.ones_like(model.module.weight)}
    result = load_flat_inference_state(model, state)
    assert result.missing_keys == ["module.bias"]
    torch.testing.assert_close(model.module.weight, state["module.weight"])


def test_torch_compile_export_restored():
    source = nn.Sequential(nn.Linear(4, 2), nn.BatchNorm1d(2))
    state = torch.compile(source, backend="eager").state_dict()
    before = list(state._metadata)
    target = nn.Sequential(nn.Linear(4, 2), nn.BatchNorm1d(2))
    result = load_flat_inference_state(target, state)
    assert not result.unexpected_keys and not result.missing_keys
    assert list(state._metadata) == before
    torch.testing.assert_close(source.state_dict(), target.state_dict())


@pytest.mark.parametrize("state", [{"wrong.weight": torch.ones(3)}, {"running_var": torch.ones(3)}])
def test_unmatched_and_buffer_only_state_refused(state):
    with pytest.raises(ValueError, match="No model parameters"):
        load_flat_inference_state(nn.BatchNorm1d(3), state)


@pytest.mark.parametrize("prefix", ["", "_orig_mod."])
def test_partial_state_accepts_noncanonical_shared_parameter(prefix):
    shared = nn.Linear(1, 1, bias=False)
    model = nn.Sequential(shared, shared)
    state = {prefix + "1.weight": torch.ones_like(shared.weight)}
    result = load_flat_inference_state(model, state)
    assert result.missing_keys == ["0.weight"] and not result.unexpected_keys
    torch.testing.assert_close(shared.weight, torch.ones_like(shared.weight))
