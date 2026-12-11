"""Hardening tests: malformed llama.cpp / tokenizer payloads must fail cleanly.

Every payload here is server- (or tokenizer-) controlled JSON of some shape a
real llama.cpp variant, a proxy, or a restarted server could plausibly
produce. The contract is a user-facing ValueError (or a failed connection
attempt), never a bare KeyError/TypeError/AttributeError/OverflowError.
"""

import io
import json
import math
from types import SimpleNamespace
from urllib.error import HTTPError

import pytest

from model_clinic._tools.live_trace import MAX_CONTEXT, _limit_or_default, decoder_blocks, prompt_ids, trace_step
from model_clinic._tools.llama_trace import (
    LlamaTrace,
    explain_llama_http_error,
    probe_thinking_levels,
    thinking_levels_from_props,
)


def http_error(body, code=500):
    if isinstance(body, str):
        body = body.encode()
    elif not isinstance(body, (bytes, bytearray)):
        body = json.dumps(body).encode()
    return HTTPError("http://127.0.0.1/x", code, "err", hdrs=None, fp=io.BytesIO(body))


def trace():
    """A LlamaTrace that never touched the network (alias skips connect())."""
    client = LlamaTrace("http://127.0.0.1:9999", model_alias="m")
    client.aliases = ()
    return client


def stub_request(client, payloads):
    client.request = lambda path, data=None: payloads[path]
    return client


# ---------------------------------------------------------------- explain

def test_explain_keeps_jinja_message_from_nested_error():
    error = http_error({"error": {"message": "noise Jinja Exception: bad effort."}})
    text = explain_llama_http_error(error, "/apply-template")
    assert "bad effort." in text and "HTTP 500" in text


def test_explain_keeps_plain_text_body():
    text = explain_llama_http_error(http_error("server exploded\ntry again"), "/completion")
    assert "server exploded try again" in text


def test_explain_handles_json_string_body():
    text = explain_llama_http_error(http_error(json.dumps("Jinja Exception: boom")), "/x")
    assert text.endswith("boom")


@pytest.mark.parametrize("body", [
    ["boom"],
    {"error": {"message": 42}},
    {"error": "boom"},
    {"error": {"message": None}},
    42,
    None,
])
def test_explain_survives_odd_json_shapes(body):
    text = explain_llama_http_error(http_error(body), "/x")
    assert text.startswith("llama.cpp returned HTTP 500 for /x")


def test_explain_survives_str_body_and_missing_code():
    assert "oops" in explain_llama_http_error(
        SimpleNamespace(code=500, read=lambda *a: "oops"), "/x")
    text = explain_llama_http_error(SimpleNamespace(read=lambda *a: b"{}"), "/x")
    assert "HTTP unknown for /x" in text


def test_explain_never_raises_when_body_unreadable():
    def boom(*_a):
        raise RuntimeError("connection reset")

    text = explain_llama_http_error(SimpleNamespace(code=503, read=boom), "/x")
    assert text == "llama.cpp returned HTTP 503 for /x."


def test_explain_truncates_huge_body():
    text = explain_llama_http_error(http_error("word " * 5000), "/x")
    assert len(text) < 400 and text.endswith("…")


def test_explain_empty_body_keeps_period_form():
    assert explain_llama_http_error(http_error(b""), "/props") == \
        "llama.cpp returned HTTP 500 for /props."


# ---------------------------------------------------------------- probe / levels

def test_probe_treats_transport_and_parse_failures_as_could_not_ask():
    for exc in (TypeError("bad url"), RecursionError("deep"), AttributeError("nope")):
        def fetch(*_a, exc=exc, **_k):
            raise exc

        assert probe_thinking_levels(fetch, "http://127.0.0.1") is None


def test_probe_still_skips_http_rejections():
    def fetch(_url, _path, data=None, timeout=8):
        if data["chat_template_kwargs"]["reasoning_effort"] != "low":
            raise HTTPError(_url, 500, "err", hdrs=None, fp=io.BytesIO(b"{}"))
        return {"prompt": "ok"}

    assert probe_thinking_levels(fetch, "http://127.0.0.1") == ["low"]


@pytest.mark.parametrize("props", [None, [], "x", 5, 3.5,
                                   {"chat_template_caps": []},
                                   {"chat_template_caps": None},
                                   {"chat_template_caps": {"reasoning_effort_levels": "low"}},
                                   {"chat_template_caps": {"reasoning_effort_levels": {"low": 1}}}])
def test_levels_reject_non_dict_shapes(props):
    assert thinking_levels_from_props(props) is None


def test_levels_ignore_unhashable_and_non_str_entries():
    props = {"chat_template_caps": {
        "reasoning_effort_levels": [["low"], {"a": 1}, None, 5, "low", "high"],
        "reasoning_effort_rejected": [1, None, ["high"], ["low"]],
    }}
    assert thinking_levels_from_props(props) == ["low", "high"]


def test_levels_ignore_non_list_rejected():
    props = {"chat_template_caps": {
        "reasoning_effort_levels": ["low", "high"],
        "reasoning_effort_rejected": "low",
    }}
    assert thinking_levels_from_props(props) == ["low", "high"]


def test_levels_bound_huge_lists():
    props = {"chat_template_caps": {
        "reasoning_effort_levels": [f"lvl{i}" for i in range(5000)],
    }}
    levels = thinking_levels_from_props(props)
    assert len(levels) == 128 and levels[0] == "lvl0"
    dupes = {"chat_template_caps": {"reasoning_effort_levels": ["low"] * 10000}}
    assert thinking_levels_from_props(dupes) == ["low"]


# ---------------------------------------------------------------- /props application

def test_apply_props_rejects_non_dict_without_mutating():
    client = trace()
    before = (client.url, client.model, client.model_path, client.limit, client.revision)
    for props in (None, [], "x", 7):
        assert client._apply_props("http://127.0.0.1:9999", props, True) is False
    assert (client.url, client.model, client.model_path, client.limit, client.revision) == before


@pytest.mark.parametrize("settings", [None, [], "x", 5, {}, {"n_ctx": None}])
def test_apply_props_tolerates_bad_generation_settings(settings):
    client = trace()
    props = {"model_path": "/m.gguf", "default_generation_settings": settings,
             "chat_template_caps": {"reasoning_effort_levels": []}}
    assert client._apply_props("http://127.0.0.1:9999", props, True) is True
    assert client.limit == MAX_CONTEXT


@pytest.mark.parametrize("n_ctx,expected", [
    (float("inf"), MAX_CONTEXT), (float("nan"), MAX_CONTEXT), (-5, MAX_CONTEXT),
    (0, MAX_CONTEXT), (True, MAX_CONTEXT), ("junk", MAX_CONTEXT), ([4096], MAX_CONTEXT),
    ({"x": 1}, MAX_CONTEXT), (8192, 8192), ("8192", 8192), (8192.0, 8192),
])
def test_apply_props_sanitises_n_ctx(n_ctx, expected):
    client = trace()
    props = {"model_path": "/m.gguf", "default_generation_settings": {"n_ctx": n_ctx},
             "chat_template_caps": {"reasoning_effort_levels": []}}
    assert client._apply_props("http://127.0.0.1:9999", props, True) is True
    assert client.limit == expected


def test_apply_props_sanitises_unhashable_model_path_and_alias():
    client = trace()
    client.fetch = lambda *a, **k: (_ for _ in ()).throw(OSError("down"))
    props = {"model_alias": ["x"], "model_path": ["m"], "chat_template": "x"}
    assert client._apply_props("http://127.0.0.1:9999", props, True) is True
    assert client.model_path is None and client.model == "m"
    assert client.thinking_levels is None  # probe could not be asked


def test_apply_props_ignores_non_str_eos_token():
    client = trace()
    client.request = lambda *a, **k: (_ for _ in ()).throw(AssertionError("must not tokenize"))
    props = {"model_path": "/m.gguf", "eos_token": 123,
             "chat_template_caps": {"reasoning_effort_levels": []}}
    assert client._apply_props("http://127.0.0.1:9999", props, True) is True
    assert client.eos == set()


def test_apply_props_survives_eos_tokenize_failure():
    client = trace()
    stub_request(client, {"/tokenize": {"nope": True}})
    props = {"model_path": "/m.gguf", "eos_token": "<eos>",
             "chat_template_caps": {"reasoning_effort_levels": []}}
    assert client._apply_props("http://127.0.0.1:9999", props, True) is True
    assert client.eos == set()


def test_apply_props_records_eos_ids():
    client = trace()
    stub_request(client, {"/tokenize": {"tokens": [{"id": 2, "piece": "<eos>"}]}})
    props = {"model_path": "/m.gguf", "eos_token": "<eos>",
             "chat_template_caps": {"reasoning_effort_levels": []}}
    assert client._apply_props("http://127.0.0.1:9999", props, True) is True
    assert client.eos == {2}


def test_apply_props_probes_and_caches_by_sanitised_path():
    client = trace()

    def fetch(_url, _path, data=None, timeout=8):
        if data["chat_template_kwargs"]["reasoning_effort"] != "low":
            raise HTTPError(_url, 500, "err", hdrs=None, fp=io.BytesIO(b"{}"))
        return {"prompt": "ok"}

    client.fetch = fetch
    props = {"model_path": ["m"], "chat_template": "x"}  # no caps -> probe
    assert client._apply_props("http://127.0.0.1:9999", props, True) is True
    assert client.thinking_levels == ["low"]
    assert client._probed_levels == {"": ["low"]}


# ---------------------------------------------------------------- reconnect

def offline_fetch(*_a, **_k):
    raise OSError("down")


def test_connect_once_swallows_rebind_runtime_errors():
    client = trace()
    client.fetch = offline_fetch
    client.rebind = lambda: (_ for _ in ()).throw(RuntimeError("ssh died"))
    assert client._connect_once(True) is False
    with pytest.raises(ValueError, match="Could not reach"):
        client.connect()


def test_connect_once_preserves_no_longer_running_message():
    client = trace()
    client.fetch = offline_fetch
    client.rebind = lambda: (_ for _ in ()).throw(
        ValueError("sample-model-alt is no longer running on gpu-host"))
    with pytest.raises(ValueError, match="no longer running"):
        client._connect_once(True)


@pytest.mark.parametrize("rebound", [123, "", None, [], 4.5])
def test_connect_once_rejects_non_url_rebind_results(rebound):
    client = trace()
    client.fetch = offline_fetch
    client.rebind = lambda: rebound
    assert client._connect_once(True) is False


@pytest.mark.parametrize("props", [[1, 2], None, "x", 7])
def test_connect_once_tolerates_non_dict_props(props):
    client = trace()
    client.fetch = lambda *a, **k: props
    assert client._connect_once(True) is False


def test_connect_once_tolerates_recursion_error_from_fetch():
    client = trace()
    client.fetch = lambda *a, **k: (_ for _ in ()).throw(RecursionError("deep"))
    assert client._connect_once(True) is False


def test_connect_once_falls_through_to_next_server(monkeypatch):
    client = LlamaTrace("http://127.0.0.1:9999", model_alias="m")
    monkeypatch.setattr(LlamaTrace, "server_urls",
                        staticmethod(lambda: ["http://127.0.0.1:8888"]))

    def fetch(url, _path, data=None, timeout=2):
        if url == client.url:
            return [1, 2, 3]  # malformed /props from the first server
        return {"model_alias": "m", "model_path": "/m.gguf",
                "chat_template_caps": {"reasoning_effort_levels": []}}

    client.fetch = fetch
    assert client._connect_once(True) is True
    assert client.url == "http://127.0.0.1:8888"


# ---------------------------------------------------------------- request wrapper

@pytest.mark.parametrize("exc", [ValueError("Expecting value"), RecursionError("deep"),
                                 TypeError("bad url"), OSError("down")])
def test_request_wraps_transport_failures_as_value_error(exc):
    client = trace()
    client.fetch = lambda *a, **k: (_ for _ in ()).throw(exc)
    with pytest.raises(ValueError):
        client.request("/props")


# ---------------------------------------------------------------- tokenize / detokenize

def test_tokenize_valid_pieces_and_cache():
    client = trace()
    stub_request(client, {"/tokenize": {"tokens": [
        {"id": 104, "piece": "h"}, {"id": 105, "piece": [105]}]}})
    assert client.tokenize("hi") == [104, 105]
    assert client.tokens[104] == {"id": 104, "piece": "h", "text": "h"}
    assert client.tokens[105] == {"id": 105, "piece": "i", "text": "i", "bytes": [105]}


@pytest.mark.parametrize("response", [
    {}, [], None, "x", {"tokens": None}, {"tokens": {"a": 1}}, {"tokens": "ab"},
    {"tokens": [1]}, {"tokens": ["ab"]}, {"tokens": [None]},
    {"tokens": [{"piece": "a"}]}, {"tokens": [{"id": 1}]},
    {"tokens": [{"id": 1.0, "piece": "a"}]}, {"tokens": [{"id": True, "piece": "a"}]},
    {"tokens": [{"id": -1, "piece": "a"}]}, {"tokens": [{"id": "1", "piece": "a"}]},
    {"tokens": [{"id": 1, "piece": 5}]}, {"tokens": [{"id": 1, "piece": None}]},
    {"tokens": [{"id": 1, "piece": {"a": 1}}]},
    {"tokens": [{"id": 1, "piece": [300]}]}, {"tokens": [{"id": 1, "piece": [-1]}]},
    {"tokens": [{"id": 1, "piece": ["a"]}]}, {"tokens": [{"id": 1, "piece": [True]}]},
    {"tokens": [{"id": 1, "piece": [1.5]}]},
])
def test_tokenize_rejects_malformed_responses(response):
    client = trace()
    stub_request(client, {"/tokenize": response})
    with pytest.raises(ValueError):
        client.tokenize("hi")


def test_tokenize_does_not_cache_partial_results():
    client = trace()
    stub_request(client, {"/tokenize": {"tokens": [
        {"id": 1, "piece": "a"}, {"id": 2, "piece": [999]}]}})
    with pytest.raises(ValueError):
        client.tokenize("hi")
    assert client.tokens == {}


def test_tokenize_empty_token_list():
    client = trace()
    stub_request(client, {"/tokenize": {"tokens": []}})
    assert client.tokenize("hi") == []


@pytest.mark.parametrize("response", [[1], None, "x", {}, {"content": 5}, {"content": None}])
def test_describe_rejects_malformed_detokenize(response):
    client = trace()
    stub_request(client, {"/detokenize": response})
    with pytest.raises(ValueError, match="does not know token"):
        client.describe(3)


def test_describe_caches_valid_content():
    client = trace()
    stub_request(client, {"/detokenize": {"content": " <eos>"}})
    assert client.describe(3)["text"] == " <eos>"
    assert client.tokens[3]["piece"] == " <eos>"


# ---------------------------------------------------------------- start / step

def test_start_rejects_malformed_rendered_prompt():
    for rendered in ({}, [], {"prompt": ["x"]}, {"prompt": None}, {"prompt": 5}):
        client = trace()
        client.chat = True
        client.connect = lambda **k: None
        stub_request(client, {"/apply-template": rendered})
        with pytest.raises(ValueError, match="rendered prompt"):
            client.start("hi", "chat")


def step_client(completion, detokenized=None):
    client = trace()
    client.tokens = {1: {"id": 1, "text": "a", "piece": "a"},
                     2: {"id": 2, "text": "b", "piece": "b"}}

    def request(path, data=None):
        return completion if path == "/completion" else detokenized

    client.request = request
    return client


def candidates_payload(candidates, key="completion_probabilities"):
    return {key: [{"top_logprobs": candidates}]}


GOOD_CANDIDATES = [{"id": 7, "token": "A", "logprob": -0.5}]


def test_step_valid_payload_unchanged():
    client = step_client(candidates_payload(GOOD_CANDIDATES))
    result = client.step([1, 2], 2, reconnect=False)
    assert result["choices"][0]["id"] == 7
    assert result["choices"][0]["probability"] == pytest.approx(math.exp(-0.5))
    assert result["completion"] == ""


def test_step_probs_fallback_and_minus_inf_logprob():
    payload = candidates_payload([{"id": 7, "token": "A", "logprob": float("-inf")}], key="probs")
    client = step_client(payload)
    result = client.step([1], 1, reconnect=False)
    assert result["choices"][0]["probability"] == 0.0
    assert result["choices"][0]["logProbability"] == float("-inf")


@pytest.mark.parametrize("completion", [
    [], None, "x", 5, {},
    {"completion_probabilities": {}},
    {"completion_probabilities": "x"},
    {"completion_probabilities": [None]},
    {"completion_probabilities": ["x"]},
    {"completion_probabilities": [{"top_logprobs": {}}]},
    {"completion_probabilities": [{"top_logprobs": []}]},
    {"completion_probabilities": [{"top_logprobs": "x"}]},
    {"completion_probabilities": [{"top_logprobs": [None]}]},
    {"completion_probabilities": [{"top_logprobs": ["x"]}]},
    candidates_payload([{"token": "A", "logprob": -1}]),
    candidates_payload([{"id": 7, "logprob": -1}]),
    candidates_payload([{"id": 7, "token": "A"}]),
    candidates_payload([{"id": "7", "token": "A", "logprob": -1}]),
    candidates_payload([{"id": 7.0, "token": "A", "logprob": -1}]),
    candidates_payload([{"id": True, "token": "A", "logprob": -1}]),
    candidates_payload([{"id": -1, "token": "A", "logprob": -1}]),
    candidates_payload([{"id": 7, "token": 5, "logprob": -1}]),
    candidates_payload([{"id": 7, "token": None, "logprob": -1}]),
    candidates_payload([{"id": 7, "token": [300], "logprob": -1}]),
    candidates_payload([{"id": 7, "token": "A", "logprob": "x"}]),
    candidates_payload([{"id": 7, "token": "A", "logprob": None}]),
    candidates_payload([{"id": 7, "token": "A", "logprob": True}]),
    candidates_payload([{"id": 7, "token": "A", "logprob": float("nan")}]),
    candidates_payload([{"id": 7, "token": "A", "logprob": float("inf")}]),
    candidates_payload([{"id": 7, "token": "A", "logprob": 1000}]),
    candidates_payload([{"id": 7, "token": "A", "logprob": 10 ** 400}]),
])
def test_step_rejects_malformed_completions(completion):
    client = step_client(completion)
    with pytest.raises(ValueError):
        client.step([1, 2], 1, reconnect=False)


@pytest.mark.parametrize("detokenized", [{}, [], None, {"content": 5}, {"content": None}])
def test_step_rejects_malformed_detokenize(detokenized):
    client = step_client(candidates_payload(GOOD_CANDIDATES), detokenized=detokenized)
    with pytest.raises(ValueError, match="generated text"):
        client.step([1, 2], 1, reconnect=False)


def test_step_accepts_byte_list_candidate_token():
    client = step_client(candidates_payload([{"id": 7, "token": [104], "logprob": -1.0}]))
    result = client.step([1], 1, reconnect=False)
    assert result["choices"][0]["text"] == "h"
    assert client.tokens[7]["bytes"] == [104]


# ---------------------------------------------------------------- constructor

@pytest.mark.parametrize("url", [None, 123, [], b"http://127.0.0.1", "http://[::1", "http://198.51.100.42:8080"])
def test_ctor_rejects_bad_urls_with_value_error(url):
    with pytest.raises(ValueError):
        LlamaTrace(url, model_alias="m")


@pytest.mark.parametrize("alias", [5, ["m"], {"a": 1}, 4.5])
def test_ctor_rejects_non_str_alias(alias):
    with pytest.raises(ValueError):
        LlamaTrace("http://127.0.0.1:9999", model_alias=alias)


# ---------------------------------------------------------------- live_trace side

class FakeTokenizer:
    chat_template = "x"

    def __init__(self, encoded):
        self.encoded = encoded

    def encode(self, _text, add_special_tokens=False):
        return self.encoded

    def apply_chat_template(self, _messages, tokenize=True, add_generation_prompt=True):
        return self.encoded


@pytest.mark.parametrize("encoded,expected", [
    ([1, 2], [1, 2]),
    ((1, 2), [1, 2]),
    ({"input_ids": [3, 4]}, [3, 4]),
    ([], []),
])
def test_prompt_ids_accepts_well_formed(encoded, expected):
    assert prompt_ids(SimpleNamespace(tokenizer=FakeTokenizer(encoded)), "hi", "raw") == expected
    assert prompt_ids(SimpleNamespace(tokenizer=FakeTokenizer(encoded)), "hi", "chat") == expected


@pytest.mark.parametrize("encoded", [
    None, "ab", 5, {}, {"input_ids": None}, {"input_ids": "ab"},
    [1.0, 2], [True], [-1], ["1"], [[1, 2]], [None],
])
def test_prompt_ids_rejects_malformed(encoded):
    with pytest.raises(ValueError):
        prompt_ids(SimpleNamespace(tokenizer=FakeTokenizer(encoded)), "hi", "raw")


def test_decoder_blocks_skips_malformed_stacks():
    good = ["block"]
    model = SimpleNamespace(base_model=SimpleNamespace(layers=5, h=good))
    assert decoder_blocks(model) is good
    model = SimpleNamespace(base_model=SimpleNamespace(layers={"a": 1}, blocks="abc"))
    with pytest.raises(ValueError, match="decoder block stack"):
        decoder_blocks(model)


@pytest.mark.parametrize("value,expected", [
    (8192, 8192), ("8192", 8192), (8192.9, 8192),
    (float("inf"), MAX_CONTEXT), (float("nan"), MAX_CONTEXT), (0.5, MAX_CONTEXT),
    (-1, MAX_CONTEXT), (0, MAX_CONTEXT), (True, MAX_CONTEXT), (None, MAX_CONTEXT),
    ("junk", MAX_CONTEXT), ([], MAX_CONTEXT),
])
def test_limit_or_default(value, expected):
    assert _limit_or_default(value) == expected


@pytest.mark.parametrize("configured", ["4096", -5, None, float("inf"), True])
def test_trace_step_survives_odd_max_position_embeddings(configured):
    # Limit sanitisation happens before the (here unsupported) block stack is
    # consulted, so the failure must be the architecture ValueError, never a
    # TypeError from comparing against a string/bool/inf limit.
    model = SimpleNamespace(
        get_input_embeddings=lambda: SimpleNamespace(weight=[0] * 8),
        config=SimpleNamespace(max_position_embeddings=configured),
        base_model=SimpleNamespace(layers=[]),
    )
    checkpoint = SimpleNamespace(model=model, tokenizer=FakeTokenizer([1]))
    with pytest.raises(ValueError, match="decoder block stack"):
        trace_step(checkpoint, [1], 1)
