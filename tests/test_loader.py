"""Tests for the unified loader."""

import torch
import pytest
import tempfile
import os
from model_clinic._loader import load_state_dict, build_meta, save_state_dict


class TestLoadStateDict:

    @pytest.mark.parametrize("checkpoint", [
        {"epoch": 12, "loss": 1.0},
        {"epoch": torch.tensor(12), "layer.0.neuron_age": torch.ones(5)},
        {"state_dict": {"epoch": 12}},
        {"model_type": "composite"},
        {"weight": torch.empty(0)},
    ])
    def test_no_model_weights(self, tmp_path, checkpoint):
        path = tmp_path / "metadata.pt"
        torch.save(checkpoint, path)
        with pytest.raises(ValueError, match="no model weights"):
            load_state_dict(path)

    def test_load_generic_checkpoint(self, tmp_path):
        sd = {"weight": torch.randn(32, 32), "bias": torch.randn(32)}
        path = tmp_path / "model.pt"
        torch.save({"model_state_dict": sd}, str(path))

        loaded, meta = load_state_dict(str(path))
        assert "weight" in loaded
        assert "bias" in loaded
        assert loaded["weight"].shape == (32, 32)

    def test_load_flat_checkpoint(self, tmp_path):
        sd = {"weight": torch.randn(32, 32), "bias": torch.randn(32)}
        path = tmp_path / "model.pt"
        torch.save(sd, str(path))

        loaded, meta = load_state_dict(str(path))
        assert "weight" in loaded

    def test_load_composite_checkpoint(self, tmp_path):
        ck = {
            "model_type": "ATLESQwen",
            "wrapper_state_dict": {
                "gate": torch.tensor(-3.0),
                "layers": {"0.weight": torch.randn(64, 64)},
            },
            "memory_state_dict": {"keys": torch.randn(256, 64)},
        }
        path = tmp_path / "model.pt"
        torch.save(ck, str(path))

        loaded, meta = load_state_dict(str(path))
        assert "wrapper/gate" in loaded
        assert "wrapper/layers/0.weight" in loaded
        assert "memory_state_dict/keys" in loaded


class TestBuildMeta:

    def test_infer_shape(self, tiny_state_dict):
        meta = build_meta(tiny_state_dict)
        assert meta.hidden_size == 64
        assert meta.num_layers == 2
        assert meta.vocab_size == 100
        assert meta.num_tensors == len(tiny_state_dict)


class TestSaveStateDict:

    def test_safetensors_round_trip_and_format_conversion(self, tmp_path):
        st = pytest.importorskip("safetensors.torch")
        from safetensors import safe_open

        source = tmp_path / "original.safetensors"
        treated = tmp_path / "treated.safetensors"
        pt = tmp_path / "weights.pt"
        st.save_file({"a": torch.ones(3), "b": torch.zeros(2)}, str(source),
                     metadata={"format": "pt"})
        save_state_dict({"a": torch.full((3,), 2.)}, source, treated)
        with safe_open(str(treated), framework="pt") as saved:
            assert saved.metadata() == {"format": "pt"}
            assert saved.get_tensor("a").tolist() == [2., 2., 2.]
            assert saved.get_tensor("b").tolist() == [0., 0.]
        weights, _ = load_state_dict(treated)
        # "a" is unchanged from the source, so the patched count is 0.
        assert save_state_dict({"a": weights["a"]}, treated, pt) == 0
        assert save_state_dict({"a": torch.full((3,), 9.)}, treated, tmp_path / "weights2.pt") == 1
        converted = torch.load(pt, weights_only=True)
        assert torch.equal(converted["a"], weights["a"])
        assert torch.equal(converted["b"], weights["b"])
        weights["alias"] = weights["a"]
        save_state_dict(weights, pt, treated)
        assert torch.equal(st.load_file(str(treated))["alias"], weights["a"])

    def test_save_and_reload(self, tmp_path):
        sd = {"weight": torch.randn(32, 32), "bias": torch.randn(32)}
        orig_path = tmp_path / "original.pt"
        torch.save({"model_state_dict": sd}, str(orig_path))

        # Modify
        modified_sd, _ = load_state_dict(str(orig_path))
        modified_sd["weight"] = torch.zeros(32, 32)

        # Save
        out_path = tmp_path / "treated.pt"
        save_state_dict(modified_sd, str(orig_path), str(out_path))

        # Reload and verify
        reloaded, _ = load_state_dict(str(out_path))
        assert torch.allclose(reloaded["weight"], torch.zeros(32, 32))
