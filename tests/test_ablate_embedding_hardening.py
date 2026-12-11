"""Hardening tests: OOB token ids, NaN vectors and empty vocabularies in ablate / embedding_map."""

import math
import threading
from types import SimpleNamespace

import numpy as np
import pytest

pytest.importorskip("torch")
pytest.importorskip("transformers")
import torch  # noqa: E402

from model_clinic._tools import ablate, embedding_map as em  # noqa: E402


def matrix_source(matrix):
    array = np.asarray(matrix, dtype=np.float32)
    return SimpleNamespace(shape=array.shape, read=lambda a, b: array[a:b])


# ------------------------------------------------------------------ neighbors()
MATRIX = np.array([[1, 0], [0, 1], [1, 1], [2, 0]], dtype=np.float32)
NORMS = np.linalg.norm(MATRIX, axis=1)


def test_neighbors_rejects_out_of_range_and_non_int_rows():
    source = matrix_source(MATRIX)
    for bad in (-1, 4, 999, True, 1.0, "1", None):
        with pytest.raises(ValueError, match="Unknown token id"):
            em.neighbors(source, bad, NORMS)


def test_neighbors_empty_vocabulary_is_a_clear_error_not_a_crash():
    with pytest.raises(ValueError, match="Unknown token id"):
        em.neighbors(matrix_source(np.zeros((0, 2))), 0, np.zeros(0))


def test_neighbors_rejects_bad_k_and_accepts_zero_and_oversized_k():
    source = matrix_source(MATRIX)
    for bad in (-1, -100, 1.5, True, "3"):
        with pytest.raises(ValueError, match="k must be"):
            em.neighbors(source, 0, NORMS, k=bad)
    assert em.neighbors(source, 0, NORMS, k=0) == []
    assert len(em.neighbors(source, 0, NORMS, k=999)) == 3  # everyone but itself
    assert em.neighbors(matrix_source(MATRIX[:1]), 0, NORMS[:1]) == []  # single-token vocab


def test_neighbors_rejects_mismatched_norms():
    with pytest.raises(ValueError, match="row norms"):
        em.neighbors(matrix_source(MATRIX), 0, NORMS[:2])
    with pytest.raises(ValueError, match="row norms"):
        em.neighbors(matrix_source(MATRIX), 0, None)


def test_neighbors_scores_are_finite_for_nan_and_inf_rows():
    matrix = np.array([[1, 0], [np.nan, 0], [np.inf, 0], [0, 1], [1, 1]], dtype=np.float32)
    norms = np.array([1.0, np.nan, np.inf, 1.0, np.sqrt(2)], dtype=np.float32)
    source = matrix_source(matrix)
    for target in (3, 1, 2):  # ordinary, NaN and inf targets alike
        found = em.neighbors(source, target, norms, k=4)
        assert all(math.isfinite(score) and -1.0 <= score <= 1.0 for _, score in found)
        assert all(i != target for i, _ in found)
    # the NaN/inf rows score 0 against an ordinary target, they never sort as NaN
    scores = dict(em.neighbors(source, 0, norms, k=4))
    assert scores[1] == 0.0 and scores[2] == 0.0
    assert scores[4] > scores[3]


def test_neighbors_still_ranks_by_cosine():
    found = em.neighbors(matrix_source(MATRIX), 0, NORMS, k=2)
    assert [i for i, _ in found] == [3, 2]
    assert found[0][1] == pytest.approx(1.0) and found[1][1] == pytest.approx(2 ** -0.5)


def test_neighbors_pruning_never_returns_nan_scores():
    rng = np.random.default_rng(0)
    matrix = rng.standard_normal((500, 8)).astype(np.float32)
    matrix[::37] = np.nan
    norms = np.linalg.norm(np.nan_to_num(matrix), axis=1)
    found = em.neighbors(matrix_source(matrix), 0, norms, k=24)
    assert len(found) == 24
    assert all(math.isfinite(s) for _, s in found)
    assert [s for _, s in found] == sorted((s for _, s in found), reverse=True)


# ------------------------------------------------------------------ read() spans
def test_gguf_read_clamps_past_the_end_and_rejects_negative_spans():
    source = object.__new__(em.GGUFEmbedding)
    source.rows, source.dim, source.type_name = 3, 2, "F32"
    source.data = np.frombuffer(np.arange(6, dtype="<f4").tobytes(), np.uint8).reshape(3, 8)
    assert source.read(0, 999).shape == (3, 2)
    assert source.read(99, 100).shape == (0, 2)
    assert source.read(3, 3).shape == (0, 2)
    for bad in ((-1, 2), (2, 1), (1.5, 2), (True, 2)):
        with pytest.raises(ValueError, match="Read span"):
            source.read(*bad)


def test_safetensors_read_clamps_past_the_end_and_rejects_negative_spans():
    matrix = np.arange(6, dtype=np.float32).reshape(3, 2)
    source = object.__new__(em.SafetensorsEmbedding)
    source.rows, source.dim, source.dtype = 3, 2, "F32"
    source.data = matrix.astype("<f4").view(np.uint8).reshape(3, 8)
    assert np.array_equal(source.read(0, 999), matrix)
    assert source.read(99, 100).shape == (0, 2)
    with pytest.raises(ValueError, match="Read span"):
        source.read(-1, 2)


def test_loaded_read_clamps_and_rejects_negative_spans():
    weight = torch.arange(6, dtype=torch.float32).reshape(3, 2)
    checkpoint = SimpleNamespace(
        model=SimpleNamespace(get_input_embeddings=lambda: SimpleNamespace(weight=weight)), source="x")
    source = em.LoadedEmbedding(checkpoint, 1, threading.Lock())
    assert source.read(0, 999).shape == (3, 2)
    with pytest.raises(ValueError, match="Read span"):
        source.read(-1, 2)


# ------------------------------------------------------------------ MapService.token / status / chunk / bounds
def make_service(result, source):
    service = em.MapService([], None, catalog=object())
    service.maps["key"] = (result, source)
    return service


def base_result(matrix, norms=None, coords=None, kinds=None, texts=None):
    array = np.asarray(matrix, dtype=np.float32)
    rows = array.shape[0]
    return {
        "rows": rows, "dim": array.shape[1], "method": "pca", "describe": "fake",
        "explained": [0.5, 0.25], "cached": False, "seconds": 0.0,
        "coords": np.zeros((rows, 2), dtype=np.float32) if coords is None else coords,
        "norms": np.linalg.norm(array, axis=1) if norms is None else norms,
        "kinds": np.zeros(rows, dtype=np.uint8) if kinds is None else kinds,
        "texts": [f"t{i}" for i in range(rows)] if texts is None else texts,
    }


def test_token_rejects_oob_and_bad_k():
    service = make_service(base_result(MATRIX), matrix_source(MATRIX))
    for bad in (-1, 4, 999, True, 1.0, "0"):
        with pytest.raises(ValueError, match="Unknown token id"):
            service.token("key", bad)
    with pytest.raises(ValueError, match="k must be"):
        service.token("key", 0, k=-1)


def test_token_sanitizes_nan_vector_norm_coords_and_kind():
    matrix = np.array([[np.nan, np.inf], [1, 0], [0, 1]], dtype=np.float32)
    result = base_result(
        matrix,
        norms=np.array([np.nan, 1.0, 1.0], dtype=np.float32),
        coords=np.array([[np.nan, np.inf], [1, 2], [3, 4]], dtype=np.float32),
        kinds=np.array([99, 0, 0], dtype=np.uint8),
    )
    token = make_service(result, matrix_source(matrix)).token("key", 0)
    assert token["vector"] == [0.0, 0.0]
    assert token["norm"] == 0.0 and token["x"] == 0.0 and token["y"] == 0.0
    assert token["kind"] == em.KINDS[0]
    assert all(math.isfinite(n["score"]) for n in token["neighbors"])


def test_token_handles_one_column_coords():
    result = base_result(MATRIX, coords=np.array([[1.0], [2.0], [3.0], [4.0]], dtype=np.float32))
    token = make_service(result, matrix_source(MATRIX)).token("key", 1)
    assert token["x"] == 2.0 and token["y"] == 0.0


def test_token_filters_oob_self_duplicate_and_nonfinite_remote_neighbors():
    remote = SimpleNamespace(
        remote=True,
        token_info=lambda tid, k: (
            [float("nan"), 1.0],
            [(999, 0.5), (tid, 1.0), (2, float("nan")), (2, 0.2), (3, 2.0), (1, 0.5)],
        ),
    )
    result = base_result(MATRIX)
    token = make_service(result, remote).token("key", 0, k=24)
    assert token["vector"] == [0.0, 1.0]
    assert [(n["id"], n["score"]) for n in token["neighbors"]] == [(2, 0.0), (3, 1.0), (1, 0.5)]


def test_token_empty_read_back_is_a_clear_error():
    source = SimpleNamespace(shape=(3, 2), read=lambda a, b: np.zeros((0, 2), dtype=np.float32))
    service = make_service(base_result(MATRIX[:3]), source)
    with pytest.raises(ValueError, match="Unknown token id"):
        service.token("key", 0)


def test_status_and_bounds_survive_empty_and_nan_maps():
    empty = base_result(np.zeros((0, 2), dtype=np.float32), coords=np.zeros((0, 2)))
    empty["explained"] = [float("nan"), float("inf")]
    empty["norms"] = np.zeros(0, dtype=np.float32)
    status = make_service(empty, matrix_source(np.zeros((0, 2)))).status("key")
    assert status["normRange"] == [0.0, 0.0] and status["bounds"] == [0, 0, 1, 1]
    assert status["explained"] == [0.0, 0.0]

    assert em.bounds(None) == [0, 0, 1, 1]
    single = em.bounds(np.array([[1.0], [2.0], [3.0]]))  # one-column coords: y mirrors x
    assert single[0] == single[1] and single[2] == single[3] and all(map(math.isfinite, single))
    mixed = em.bounds(np.array([[np.nan, np.inf], [1.0, 2.0]]))
    assert all(map(math.isfinite, mixed))


def test_chunk_handles_one_column_coords_and_nan_values():
    result = base_result(
        MATRIX[:3],
        coords=np.array([[np.nan], [1.0], [np.inf]], dtype=np.float32),
        norms=np.array([np.nan, 1.0, 2.0], dtype=np.float32),
    )
    data = make_service(result, matrix_source(MATRIX[:3])).chunk("key", 0, 3)
    assert len(data) == 13 * 3
    xs = np.frombuffer(data, "<f4", 3, 0)
    ys = np.frombuffer(data, "<f4", 3, 12)
    norms = np.frombuffer(data, "<f4", 3, 24)
    assert np.allclose(xs, [0, 1, 0]) and np.allclose(ys, [0, 0, 0]) and np.allclose(norms, [0, 1, 2])


# ------------------------------------------------------------------ ablate.py
def bare_model(layers):
    return SimpleNamespace(model=SimpleNamespace(layers=layers),
                           config=SimpleNamespace(num_attention_heads=2, hidden_size=4))


@pytest.mark.parametrize("bad_layer", [-1, 1, 999, True, 0.0, "0"])
def test_ablate_heads_rejects_oob_layer_instead_of_wrapping(bad_layer):
    with pytest.raises(ValueError, match="out of range for 1 layers"):
        ablate.ablate_heads(bare_model([object()]), None, "cpu", bad_layer, ["prompt"])


def test_ablate_rejects_empty_layer_list_and_empty_prompts():
    with pytest.raises(ValueError, match="out of range for 0 layers"):
        ablate.ablate_heads(bare_model([]), None, "cpu", 0, ["prompt"])
    with pytest.raises(ValueError, match="out of range for 0 layers"):
        ablate.ablate_neurons(bare_model([]), None, "cpu", 0, ["prompt"])
    for fn in (ablate.ablate_heads, ablate.ablate_neurons):
        with pytest.raises(ValueError, match="At least one prompt"):
            fn(bare_model([object()]), None, "cpu", 0, [])
    with pytest.raises(ValueError, match="At least one prompt"):
        ablate.ablate_layers(bare_model([]), None, "cpu", [])


def test_ablate_layers_with_no_layers_returns_an_empty_baseline_result(monkeypatch):
    monkeypatch.setattr(ablate, "eval_generation", lambda *a, **kw: (3, 5, []))
    monkeypatch.setattr(ablate, "eval_perplexity", lambda *a, **kw: 12.0)
    results, score, ppl = ablate.ablate_layers(bare_model([]), None, "cpu", ["prompt"])
    assert results == [] and score == 3 and ppl == 12.0


def test_ablate_heads_rejects_zero_or_bool_head_counts():
    model = bare_model([object()])
    for heads in (0, -1, True, 2.0):
        model.config.num_attention_heads = heads
        with pytest.raises(ValueError, match="num_attention_heads"):
            ablate.ablate_heads(model, None, "cpu", 0, ["prompt"])


def _linear(rows, cols):
    return SimpleNamespace(
        weight=SimpleNamespace(data=torch.ones(rows, cols), shape=(rows, cols)), bias=None)


def test_ablate_heads_inf_perplexity_gives_zero_change_not_nan(monkeypatch):
    attn = SimpleNamespace(q_proj=_linear(4, 4), k_proj=_linear(4, 4), v_proj=_linear(4, 4),
                           o_proj=_linear(4, 4))
    layer = SimpleNamespace(self_attn=attn)
    monkeypatch.setattr(ablate, "eval_generation", lambda *a, **kw: (2, 2, []))
    monkeypatch.setattr(ablate, "eval_perplexity", lambda *a, **kw: float("inf"))
    results, _, base_ppl = ablate.ablate_heads(bare_model([layer]), None, "cpu", 0, ["prompt"])
    assert math.isinf(base_ppl)
    assert all(r["ppl_change"] == 0.0 for r in results)
    assert torch.equal(attn.q_proj.weight.data, torch.ones(4, 4))  # restored after each head


class _Encoded(dict):
    def to(self, device):
        return self


class _FakeTokenizer:
    def apply_chat_template(self, messages, tokenize=False, add_generation_prompt=True):
        return "prompt"

    def __call__(self, text, return_tensors=None):
        return _Encoded(input_ids=torch.tensor([[1, 2, 3, 4, 5]]))


class _LossModel:
    def __init__(self, losses):
        self.losses = list(losses)

    def eval(self):
        return self

    def __call__(self, input_ids=None, labels=None):
        return SimpleNamespace(loss=torch.tensor(self.losses.pop(0)))


def test_eval_perplexity_skips_nan_losses_and_returns_inf_when_none_score():
    model = _LossModel([float("nan"), 2.0])
    assert ablate.eval_perplexity(model, _FakeTokenizer(), "cpu", ["a", "b"]) == pytest.approx(
        round(math.exp(2.0), 2))
    assert ablate.eval_perplexity(_LossModel([float("nan")]), _FakeTokenizer(), "cpu", ["a"]) == float("inf")
    assert ablate.eval_perplexity(_LossModel([]), _FakeTokenizer(), "cpu", []) == float("inf")


class _FakeMLP:
    def __init__(self, activation, fire=True):
        self.activation, self.fire = activation, fire
        self.down_proj = _linear(2, 4)
        self.hook_fn, self.removed = None, False

    def register_forward_hook(self, fn):
        self.hook_fn = fn
        return SimpleNamespace(remove=lambda: setattr(self, "removed", True))

    def __call__(self):
        if self.fire:
            self.hook_fn(self, None, self.activation)


class _NeuronModel:
    def __init__(self, mlp):
        self.mlp = mlp
        self.model = SimpleNamespace(layers=[SimpleNamespace(mlp=mlp)])

    def eval(self):
        return self

    def __call__(self, input_ids=None):
        self.mlp()


def _patch_evals(monkeypatch, ppl=float("inf")):
    monkeypatch.setattr(ablate, "eval_generation", lambda *a, **kw: (1, 1, []))
    monkeypatch.setattr(ablate, "eval_perplexity", lambda *a, **kw: ppl)


def test_ablate_neurons_rejects_non_positive_top_n(monkeypatch):
    _patch_evals(monkeypatch)
    model = _NeuronModel(_FakeMLP(torch.zeros(1, 2, 4)))
    for bad in (0, -1, -20, True, 2.5):
        with pytest.raises(ValueError, match="top_n"):
            ablate.ablate_neurons(model, _FakeTokenizer(), "cpu", 0, ["p"], top_n=bad)


def test_ablate_neurons_nan_activation_does_not_rank_first(monkeypatch):
    _patch_evals(monkeypatch)
    # neuron 0 is all-NaN (torch sorts NaN first descending), neuron 2 fires hardest
    activation = torch.tensor([[[float("nan"), 1.0, 5.0, -3.0],
                                [float("nan"), 0.5, 2.0, 1.0]]])
    mlp = _FakeMLP(activation)
    results, _, _ = ablate.ablate_neurons(_NeuronModel(mlp), _FakeTokenizer(), "cpu", 0,
                                          ["p"], top_n=3)
    assert [r["neuron"] for r in results] == [2, 3, 1]
    assert [r["max_activation"] for r in results] == [5.0, 3.0, 1.0]
    assert all(r["ppl_change"] == 0.0 for r in results)  # inf baseline vs inf ablated
    assert mlp.removed and torch.equal(mlp.down_proj.weight.data, torch.ones(2, 4))


def test_ablate_neurons_hook_never_firing_and_empty_activations_are_clear_errors(monkeypatch):
    _patch_evals(monkeypatch)
    silent = _FakeMLP(torch.zeros(1, 2, 4), fire=False)
    with pytest.raises(ValueError, match="hook never fired"):
        ablate.ablate_neurons(_NeuronModel(silent), _FakeTokenizer(), "cpu", 0, ["p"])
    assert silent.removed  # hook is not leaked on the error path

    empty = _FakeMLP(torch.zeros(1, 0, 4))
    with pytest.raises(ValueError, match="no tokens"):
        ablate.ablate_neurons(_NeuronModel(empty), _FakeTokenizer(), "cpu", 0, ["p"])
