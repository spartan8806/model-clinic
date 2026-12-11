"""Hardening for Checkpoint/token_graph: empty vocab, bad types, NaN/JSON, paths."""

import json
import os
import threading
from pathlib import Path
from types import SimpleNamespace

import pytest
import torch

from model_clinic._tools import token_graph
from model_clinic._tools.checkpoint import Checkpoint


# ------------------------------------------------------------------ fakes
class FakeTokenizer:
    def __init__(self, labels=None, decode_map=None, encode_map=None, vocab=None,
                 special_ids=None, decode_value=None):
        self.labels = labels or {}
        self.decode_map = decode_map or {}
        self.encode_map = encode_map or {}
        self._vocab = vocab
        self.all_special_ids = [] if special_ids is None else special_ids
        self._decode_value = decode_value

    def get_vocab(self):
        if self._vocab is not None:
            return self._vocab
        return {v: k for k, v in self.labels.items()}

    def encode(self, text, add_special_tokens=False):
        value = self.encode_map.get(text, [])
        return None if value is None else list(value)

    def decode(self, ids, **_kwargs):
        if self._decode_value is not None:
            return self._decode_value
        return self.decode_map.get(ids[0], "")


def make_checkpoint(labels, weight, *, tokenizer=None, output_weight=None):
    checkpoint = object.__new__(Checkpoint)
    checkpoint.labels = labels
    checkpoint.special_ids = set()
    checkpoint._vocab_index = None
    checkpoint._vocab_index_lock = threading.Lock()
    input_layer = SimpleNamespace(weight=weight)
    output_layer = SimpleNamespace(
        weight=weight.clone() if output_weight is None else output_weight)
    checkpoint.model = SimpleNamespace(
        get_input_embeddings=lambda: input_layer,
        get_output_embeddings=lambda: output_layer,
    )
    checkpoint.tokenizer = tokenizer or FakeTokenizer(
        labels, decode_map={i: str(i) for i in labels})
    return checkpoint


LABELS = {i: chr(ord("a") + i) for i in range(4)}


def eye4():
    return torch.eye(4)


# ------------------------------------------------------------------ inspect validation
@pytest.mark.parametrize("limit", [-1, 0, 1.5, float("nan"), True, "3", None])
def test_inspect_rejects_bad_limit(limit):
    checkpoint = make_checkpoint(dict(LABELS), eye4())
    with pytest.raises(ValueError, match="positive integer"):
        checkpoint.inspect("input", 0, limit=limit)


@pytest.mark.parametrize("token_id", [1.0, True, "1", None, float("nan")])
def test_inspect_rejects_non_int_token_id(token_id):
    checkpoint = make_checkpoint(dict(LABELS), eye4())
    with pytest.raises(ValueError, match="must be an integer"):
        checkpoint.inspect("input", token_id)


@pytest.mark.parametrize("table", ["bogus", "", "INPUT", None, 42, ["input"]])
def test_inspect_rejects_unknown_table(table):
    checkpoint = make_checkpoint(dict(LABELS), eye4())
    with pytest.raises(ValueError, match="Unknown embedding table"):
        checkpoint.inspect(table, 0)


def test_inspect_out_of_range_and_empty_table():
    checkpoint = make_checkpoint(dict(LABELS), eye4())
    for token_id in (-1, 4, 99):
        with pytest.raises(ValueError, match="has no row"):
            checkpoint.inspect("input", token_id)
    empty = make_checkpoint({0: "a"}, torch.empty((0, 4)))
    with pytest.raises(ValueError, match="has no row"):
        empty.inspect("input", 0)


def test_inspect_empty_vocabulary():
    checkpoint = make_checkpoint({}, eye4())
    with pytest.raises(ValueError, match="empty vocabulary"):
        checkpoint.inspect("input", 0)
    with pytest.raises(ValueError, match="empty vocabulary"):
        checkpoint.resolve("#0")


def test_inspect_non_float_weights():
    checkpoint = make_checkpoint(dict(LABELS), torch.ones((4, 4), dtype=torch.int32))
    with pytest.raises(ValueError, match="floating-point"):
        checkpoint.inspect("input", 0)


def test_inspect_zero_width_row_is_graceful():
    checkpoint = make_checkpoint({0: "a"}, torch.empty((1, 0)))
    token_id, row, neighbors, links, _decoded = checkpoint.inspect("input", 0)
    assert (token_id, row, neighbors, links) == (0, [], [], [])


# ------------------------------------------------------------------ NaN handling
@pytest.mark.parametrize("bad", [float("nan"), float("inf"), float("-inf")])
def test_inspect_non_finite_selected_row_raises(bad):
    weight = eye4()
    weight[0, 1] = bad
    checkpoint = make_checkpoint(dict(LABELS), weight)
    with pytest.raises(ValueError, match="non-finite"):
        checkpoint.inspect("input", 0)


def test_inspect_filters_nan_and_zero_neighbor_rows():
    weight = torch.tensor([
        [1.0, 0.0],
        [1.0, 0.0],
        [float("nan"), 0.0],
        [0.0, 0.0],
    ])
    checkpoint = make_checkpoint(dict(LABELS), weight)
    _token_id, _row, neighbors, links, _decoded = checkpoint.inspect("input", 0)
    assert neighbors == [(1.0, 1)]
    assert links == []
    json.dumps(neighbors, allow_nan=False)  # strict-JSON safe


def test_inspect_neighbors_and_links_are_json_safe():
    weight = torch.tensor([[1.0, 0.0], [1.0, 0.0], [1.0, 0.0], [0.0, 1.0]])
    checkpoint = make_checkpoint(dict(LABELS), weight)
    _token_id, row, neighbors, links, _decoded = checkpoint.inspect("input", 0)
    assert sorted(token for _score, token in neighbors) == [1, 2]
    assert links == [(0, 1)]
    json.dumps({"row": row, "neighbors": neighbors, "links": links}, allow_nan=False)


def test_workspace_graph_of_nan_row_raises_instead_of_bad_json():
    from model_clinic._tools.graph_workspace import Workspace

    weight = eye4()
    weight[0, 0] = float("nan")
    workspace = Workspace()
    workspace.checkpoint = make_checkpoint(dict(LABELS), weight)
    with pytest.raises(ValueError, match="non-finite"):
        workspace.graph("input", 0, 12)


# ------------------------------------------------------------------ edit validation
@pytest.mark.parametrize("token_id", [-1, 99, 1.0, True, "0", None])
def test_edit_rejects_bad_token_without_mutating(token_id):
    weight = eye4()
    original = weight.clone()
    checkpoint = make_checkpoint(dict(LABELS), weight)
    with pytest.raises(ValueError):
        checkpoint.edit("input", token_id, [9.0, 9.0, 9.0, 9.0])
    assert torch.equal(weight, original)


@pytest.mark.parametrize("kwargs", [
    {"table": "bogus"}, {"limit": -1}, {"limit": 0}, {"limit": float("nan")},
])
def test_edit_rejects_bad_table_or_limit_without_mutating(kwargs):
    weight = eye4()
    original = weight.clone()
    checkpoint = make_checkpoint(dict(LABELS), weight)
    call = {"table": "input", "token_id": 0, "vector": [9.0, 9.0, 9.0, 9.0]}
    call.update(kwargs)
    with pytest.raises(ValueError):
        checkpoint.edit(**call)
    assert torch.equal(weight, original)


def test_edit_non_finite_vector_does_not_mutate():
    weight = eye4()
    original = weight.clone()
    checkpoint = make_checkpoint(dict(LABELS), weight)
    with pytest.raises(ValueError, match="finite"):
        checkpoint.edit("input", 0, [float("nan"), 0.0, 0.0, 0.0])
    assert torch.equal(weight, original)


def test_edit_valid_vector_applies():
    weight = eye4()
    checkpoint = make_checkpoint(dict(LABELS), weight)
    token_id, row, _neighbors, _links, _decoded = checkpoint.edit(
        "input", 0, [0.0, 1.0, 0.0, 0.0])
    assert token_id == 0
    assert row == [0.0, 1.0, 0.0, 0.0]
    assert weight[0].tolist() == row


# ------------------------------------------------------------------ resolve
@pytest.mark.parametrize("query", ["#", "#x", "#1.5", "", None, 42, b"#1"])
def test_resolve_rejects_malformed_query(query):
    checkpoint = make_checkpoint(dict(LABELS), eye4())
    with pytest.raises(ValueError):
        checkpoint.resolve(query)


def test_resolve_ids_and_text():
    tokenizer = FakeTokenizer(dict(LABELS), encode_map={"a": [0], "ab": [0, 1], "zzz": []})
    checkpoint = make_checkpoint(dict(LABELS), eye4(), tokenizer=tokenizer)
    assert checkpoint.resolve("#1") == 1
    assert checkpoint.resolve("# 1") == 1
    assert checkpoint.resolve("a") == 0
    with pytest.raises(ValueError, match="Unknown token ID #99"):
        checkpoint.resolve("#99")
    with pytest.raises(ValueError, match="single token"):
        checkpoint.resolve("ab")
    with pytest.raises(ValueError, match="single token"):
        checkpoint.resolve("zzz")


def test_resolve_encode_returning_none():
    tokenizer = FakeTokenizer(dict(LABELS), encode_map={"a": None})
    checkpoint = make_checkpoint(dict(LABELS), eye4(), tokenizer=tokenizer)
    with pytest.raises(ValueError, match="single token"):
        checkpoint.resolve("a")


# ------------------------------------------------------------------ vocab index
def test_vocab_index_tolerates_none_decode_and_non_string_label():
    tokenizer = FakeTokenizer({0: 123, 1: "Bee"}, decode_value=None)
    checkpoint = make_checkpoint({0: 123, 1: "Bee"}, eye4(), tokenizer=tokenizer)
    ids, entries, _positions = checkpoint.vocab_index()
    assert ids == [0, 1]
    assert entries[0] == (0, "", "", "123")
    assert entries[1][3] == "bee"


def test_vocab_index_skips_non_int_label_keys():
    checkpoint = make_checkpoint({"x": "X", 0: "a"}, eye4())
    ids, _entries, _positions = checkpoint.vocab_index()
    assert ids == [0]


def test_vocab_index_empty_labels_returns_empty_index():
    checkpoint = make_checkpoint({}, eye4())
    assert checkpoint.vocab_index() == ([], [], {})


# ------------------------------------------------------------------ construction / paths
def _patch_transformers(monkeypatch, tokenizer, seen):
    class FakeAutoTokenizer:
        @classmethod
        def from_pretrained(cls, source, trust_remote_code=False):
            seen["tokenizer_source"] = source
            return tokenizer

    class FakeAutoModel:
        @classmethod
        def from_pretrained(cls, source, trust_remote_code=False, torch_dtype=None):
            seen["model_source"] = source
            return SimpleNamespace(to=lambda device: None)

    monkeypatch.setattr("transformers.AutoTokenizer", FakeAutoTokenizer)
    monkeypatch.setattr("transformers.AutoModelForCausalLM", FakeAutoModel)


@pytest.mark.parametrize("source", ["", "   ", None, 42])
def test_checkpoint_rejects_empty_or_typed_source(source, monkeypatch):
    seen = {}
    _patch_transformers(monkeypatch, FakeTokenizer({0: "a"}), seen)
    with pytest.raises(ValueError, match="local checkpoint folder"):
        Checkpoint(source)
    assert seen == {}


def test_checkpoint_rejects_empty_vocabulary(monkeypatch):
    _patch_transformers(monkeypatch, FakeTokenizer(vocab={}), {})
    with pytest.raises(ValueError, match="empty vocabulary"):
        Checkpoint("some-model")


def test_checkpoint_strips_source_and_accepts_path(monkeypatch, tmp_path):
    seen = {}
    _patch_transformers(monkeypatch, FakeTokenizer({0: "a"}), seen)
    checkpoint = Checkpoint("  some-model  ")
    assert seen["tokenizer_source"] == "some-model"
    assert checkpoint.source == "some-model"
    seen.clear()
    Checkpoint(Path(tmp_path / "local-model"))
    assert seen["tokenizer_source"] == str(tmp_path / "local-model")
    seen.clear()
    Checkpoint("~/model-x")
    assert seen["tokenizer_source"] == os.path.expanduser("~/model-x")


@pytest.mark.parametrize("device", [None, "", 0])
def test_checkpoint_rejects_bad_device(device, monkeypatch):
    seen = {}
    _patch_transformers(monkeypatch, FakeTokenizer({0: "a"}), seen)
    with pytest.raises(ValueError, match="device"):
        Checkpoint("some-model", device=device)
    assert seen == {}


def test_checkpoint_coerces_vocab_ids_and_special_ids(monkeypatch):
    tokenizer = FakeTokenizer(
        vocab={"a": 0, "b": True, "c": "x", 123: 2}, special_ids=[0, True, "z", 2])
    _patch_transformers(monkeypatch, tokenizer, {})
    checkpoint = Checkpoint("some-model")
    assert checkpoint.labels == {0: "a", 2: "123"}
    assert checkpoint.special_ids == {0, 2}


# ------------------------------------------------------------------ token_graph (Tk methods, fake widgets)
class FakeWidget:
    def __init__(self, text="", get_value=None):
        self.text = text
        self.kwargs = {}
        self.calls = []
        self._get_value = get_value

    def configure(self, **kwargs):
        self.kwargs.update(kwargs)
        if "text" in kwargs:
            self.text = kwargs["text"]

    def delete(self, *_args):
        self.calls.append(("delete",))

    def insert(self, *_args):
        self.calls.append(("insert",) + _args)

    def set(self, *_args):
        self.calls.append(("set",) + _args)

    def get(self, *_args):
        return self._get_value


def make_window(**overrides):
    window = object.__new__(token_graph.GraphWindow)
    window.checkpoint = SimpleNamespace(labels={0: "a"}, special_ids=set())
    window.selection = None
    window.neighbors = []
    window.links = []
    window.title = FakeWidget()
    window.description = FakeWidget()
    window.status = FakeWidget()
    window.query = FakeWidget()
    window.table = FakeWidget()
    window.vector = FakeWidget()
    window.root = object()
    window.rendered = []
    window.render_editor = lambda text: window.rendered.append(text)
    window.draw = lambda: None
    for key, value in overrides.items():
        setattr(window, key, value)
    return window


def test_show_rejects_nan_vector_before_touching_ui():
    window = make_window()
    with pytest.raises(ValueError, match="Out of range float"):
        window.show("input", (0, [float("nan"), 1.0], [], [], "a"))
    assert window.selection is None
    assert window.rendered == []


def test_show_tolerates_token_missing_from_labels():
    window = make_window()
    window.show("output", (99, [1.0, 2.0], [], [], "x"))
    assert window.selection == ("output", 99)
    assert window.rendered == [json.dumps([1.0, 2.0], allow_nan=False)]


def test_draw_skips_bad_links_and_non_finite_scores():
    class FakeCanvas:
        def __init__(self):
            self.lines = []
            self.texts = []

        def delete(self, *_args):
            pass

        def winfo_width(self):
            return 400

        def winfo_height(self):
            return 300

        def create_line(self, *args, **kwargs):
            self.lines.append((args, kwargs))

        def create_oval(self, *args, **kwargs):
            pass

        def create_text(self, *args, **kwargs):
            self.texts.append((args, kwargs))

        def tag_bind(self, *_args):
            pass

    window = make_window()
    window.canvas = FakeCanvas()
    window.selection = ("input", 0)
    window.neighbors = [(float("nan"), 1), (0.5, 99)]
    window.links = [(0, 1), (0, 5), (True, 1), ("x", 1)]
    window.draw = lambda: token_graph.GraphWindow.draw(window)
    window.draw()
    # One in-range link plus two spokes; the NaN spoke must be width 1, never NaN.
    widths = [kwargs.get("width") for _args, kwargs in window.canvas.lines]
    assert widths[:2] == [1, 2.0]
    assert len(window.canvas.lines) == 3
    assert all(width == width for width in widths)  # no NaN widths


def test_node_tolerates_missing_label_and_nan_score():
    window = make_window()
    texts = []
    window.canvas = SimpleNamespace(
        create_oval=lambda *a, **k: None,
        create_text=lambda *a, **k: texts.append(k.get("text", a)),
        tag_bind=lambda *a, **k: None,
    )
    window.node(10, 10, 99, float("nan"))
    assert texts and "#99" in texts[0]


def test_apply_rejects_nan_constant_and_non_array(monkeypatch):
    errors = []
    monkeypatch.setattr(token_graph, "messagebox",
                        SimpleNamespace(showerror=lambda *a, **k: errors.append(a)))
    submitted = []
    for text in ("[NaN, 1.0]", "[Infinity]", '{"a": 1}', "3"):
        window = make_window(selection=("input", 0))
        window.vector = FakeWidget(get_value=text)
        window.submit = lambda *a, **k: submitted.append(a)
        window.apply()
    assert len(errors) == 4
    assert submitted == []


def test_apply_without_selection_is_noop(monkeypatch):
    monkeypatch.setattr(token_graph, "messagebox",
                        SimpleNamespace(showerror=lambda *a, **k: pytest.fail("unexpected")))
    window = make_window(selection=None)
    window.apply()  # must not raise


def test_apply_valid_array_submits_edit(monkeypatch):
    monkeypatch.setattr(token_graph, "messagebox",
                        SimpleNamespace(showerror=lambda *a, **k: pytest.fail("unexpected")))
    submitted = []
    window = make_window(selection=("input", 0))
    window.vector = FakeWidget(get_value="[1.0, 2.0]")
    window.submit = lambda label, action, done: submitted.append((label, action, done))
    window.apply()
    assert len(submitted) == 1


def test_load_with_empty_vocabulary_stops_before_min(monkeypatch):
    fake_checkpoint = SimpleNamespace(
        labels={}, special_ids=set(), model=object(),
        tokenizer=FakeTokenizer({}, encode_map={"hello": [0]}))
    monkeypatch.setattr(token_graph, "Checkpoint", lambda source: fake_checkpoint)
    window = make_window()
    window.source = FakeWidget(get_value="some-model")
    window.pending = None
    window.edited = False
    window.discard_draft = lambda: True
    window.find = lambda: pytest.fail("find must not run for an empty vocabulary")
    window.submit = lambda _label, action, done: done(action())
    window.load()
    assert "empty vocabulary" in window.status.text
    assert "empty vocabulary" in window.description.text
    assert ("insert", 0, "#0") not in window.query.calls


def test_save_resolves_destination_path(monkeypatch, tmp_path):
    saved = {}

    def fake_write_checkpoint(model, tokenizer, destination):
        saved["destination"] = destination

    monkeypatch.setattr(token_graph, "write_checkpoint", fake_write_checkpoint)
    monkeypatch.setattr(
        token_graph, "filedialog",
        SimpleNamespace(asksaveasfilename=lambda parent=None, title=None: f"{tmp_path}/sub/../out"))
    window = make_window()
    window.checkpoint = SimpleNamespace(model=object(), tokenizer=object(), labels={0: "a"})
    window.vector = SimpleNamespace(edit_modified=lambda: False)
    actions = []
    window.submit = lambda _label, action, _done: actions.append(action)
    window.save()
    assert len(actions) == 1
    actions[0]()
    assert saved["destination"] == (tmp_path / "out").resolve()
