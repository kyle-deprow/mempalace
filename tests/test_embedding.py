import sys
from types import SimpleNamespace

import pytest

import mempalace.embedding as embedding


@pytest.fixture(autouse=True)
def isolate_embedding_state(monkeypatch):
    monkeypatch.setattr(embedding, "_EF_CACHE", {})
    monkeypatch.setattr(embedding, "_WARNED", set())
    monkeypatch.setattr(embedding, "_DIM_CACHE", {})


def _install_fake_fastembed(monkeypatch):
    class _FakeVector:
        def __init__(self, values):
            self._values = values

        def tolist(self):
            return self._values

    class _FakeTextEmbedding:
        instances = []

        def __init__(self, model_name, **kwargs):
            self.model_name = model_name
            self.kwargs = kwargs
            self.calls = []
            self.instances.append(self)

        def embed(self, input, batch_size=32):  # noqa: A002
            self.calls.append(("embed", list(input), batch_size))
            return [_FakeVector([1, 2, 3]) for _ in input]

        def query_embed(self, input, batch_size=32):  # noqa: A002
            self.calls.append(("query_embed", list(input), batch_size))
            return [_FakeVector([4, 5, 6]) for _ in input]

        def passage_embed(self, input, batch_size=32):  # noqa: A002
            self.calls.append(("passage_embed", list(input), batch_size))
            return [_FakeVector([7, 8, 9]) for _ in input]

    monkeypatch.setitem(sys.modules, "fastembed", SimpleNamespace(TextEmbedding=_FakeTextEmbedding))
    return _FakeTextEmbedding


def test_auto_picks_cuda(monkeypatch):
    monkeypatch.setattr(
        "onnxruntime.get_available_providers",
        lambda: ["CUDAExecutionProvider", "CPUExecutionProvider"],
    )

    assert embedding._resolve_providers("auto") == (
        ["CUDAExecutionProvider", "CPUExecutionProvider"],
        "cuda",
    )


def test_auto_falls_to_cpu(monkeypatch):
    monkeypatch.setattr("onnxruntime.get_available_providers", lambda: ["CPUExecutionProvider"])

    assert embedding._resolve_providers("auto") == (["CPUExecutionProvider"], "cpu")


def test_cuda_missing_warns_with_gpu_extra(monkeypatch, caplog):
    monkeypatch.setattr("onnxruntime.get_available_providers", lambda: ["CPUExecutionProvider"])

    assert embedding._resolve_providers("cuda") == (["CPUExecutionProvider"], "cpu")
    assert "mempalace[gpu]" in caplog.text


def test_coreml_missing_warns_with_coreml_extra(monkeypatch, caplog):
    monkeypatch.setattr("onnxruntime.get_available_providers", lambda: ["CPUExecutionProvider"])

    assert embedding._resolve_providers("coreml") == (["CPUExecutionProvider"], "cpu")
    assert "mempalace[coreml]" in caplog.text


def test_dml_missing_warns_with_dml_extra(monkeypatch, caplog):
    monkeypatch.setattr("onnxruntime.get_available_providers", lambda: ["CPUExecutionProvider"])

    assert embedding._resolve_providers("dml") == (["CPUExecutionProvider"], "cpu")
    assert "mempalace[dml]" in caplog.text


def test_unknown_device_warns_once(monkeypatch, caplog):
    monkeypatch.setattr("onnxruntime.get_available_providers", lambda: ["CPUExecutionProvider"])

    assert embedding._resolve_providers("bogus") == (["CPUExecutionProvider"], "cpu")
    assert embedding._resolve_providers("bogus") == (["CPUExecutionProvider"], "cpu")
    assert caplog.text.count("Unknown embedding_device") == 1


def test_onnxruntime_import_error_falls_back_to_cpu(monkeypatch):
    import builtins

    real_import = builtins.__import__

    def fake_import(name, *args, **kwargs):
        if name == "onnxruntime":
            raise ImportError("missing")
        return real_import(name, *args, **kwargs)

    monkeypatch.setattr(builtins, "__import__", fake_import)

    assert embedding._resolve_providers("cuda") == (["CPUExecutionProvider"], "cpu")


def test_get_embedding_function_caches_by_resolved_provider_tuple(monkeypatch):
    class DummyEF:
        def __init__(self, preferred_providers, intra_op_num_threads=0):
            self.preferred_providers = preferred_providers

    monkeypatch.setattr(embedding, "_build_ef_class", lambda: DummyEF)
    monkeypatch.setattr(
        embedding, "_resolve_providers", lambda device: (["CPUExecutionProvider"], "cpu")
    )

    first = embedding.get_embedding_function("cpu", "minilm")
    second = embedding.get_embedding_function("auto", "minilm")

    assert first is second
    assert first.preferred_providers == ["CPUExecutionProvider"]


def test_intra_op_session_options_caps_threads():
    so = embedding._intra_op_session_options(3)
    assert so is not None
    assert so.intra_op_num_threads == 3


def test_intra_op_session_options_uncapped_returns_none():
    assert embedding._intra_op_session_options(0) is None
    assert embedding._intra_op_session_options(-1) is None


def test_get_embedding_function_threads_cap_passed_to_minilm_ef(monkeypatch):
    captured = {}

    class DummyEF:
        def __init__(self, preferred_providers, intra_op_num_threads=0):
            captured["threads"] = intra_op_num_threads

    monkeypatch.setattr(embedding, "_build_ef_class", lambda: DummyEF)
    monkeypatch.setattr(
        embedding, "_resolve_providers", lambda device: (["CPUExecutionProvider"], "cpu")
    )
    monkeypatch.setattr(embedding, "_resolve_intra_op_threads", lambda: 2)

    embedding.get_embedding_function("cpu", "minilm")

    assert captured["threads"] == 2


def test_get_embedding_function_threads_cap_passed_to_embeddinggemma(monkeypatch):
    captured = {}

    class DummyGemma:
        def __init__(self, preferred_providers=None, intra_op_num_threads=0):
            captured["threads"] = intra_op_num_threads

    monkeypatch.setattr(embedding, "EmbeddinggemmaONNX", DummyGemma)
    monkeypatch.setattr(
        embedding, "_resolve_providers", lambda device: (["CPUExecutionProvider"], "cpu")
    )
    monkeypatch.setattr(embedding, "_resolve_intra_op_threads", lambda: 4)

    embedding.get_embedding_function("cpu", "embeddinggemma")

    assert captured["threads"] == 4


def test_unknown_embedding_model_raises_without_minilm_fallback(monkeypatch):
    def fail_build_minilm():
        raise AssertionError("MiniLM fallback should not be built for unknown models")

    monkeypatch.setattr(embedding, "_build_ef_class", fail_build_minilm)
    monkeypatch.setattr(
        embedding, "_resolve_providers", lambda device: (["CPUExecutionProvider"], "cpu")
    )

    with pytest.raises(ValueError, match="unknown embedding_model 'bogus'"):
        embedding.get_embedding_function("cpu", "bogus")

    with pytest.raises(ValueError, match="unknown embedding_model 'bogus'"):
        embedding.current_model_name("bogus")


@pytest.mark.parametrize(
    ("model", "fastembed_name", "ef_name"),
    [
        ("bge-base", "BAAI/bge-base-en-v1.5", "fastembed_bge_base"),
        ("bge-large", "BAAI/bge-large-en-v1.5", "fastembed_bge_large"),
        ("nomic", "nomic-ai/nomic-embed-text-v1.5", "fastembed_nomic"),
        ("mxbai", "mixedbread-ai/mxbai-embed-large-v1", "fastembed_mxbai"),
    ],
)
def test_fastembed_models_use_text_embedding_without_eager_download(
    monkeypatch, model, fastembed_name, ef_name
):
    fake_text_embedding = _install_fake_fastembed(monkeypatch)
    monkeypatch.setattr(
        embedding, "_resolve_providers", lambda device: (["CPUExecutionProvider"], "cpu")
    )
    monkeypatch.setattr(embedding, "_resolve_intra_op_threads", lambda: 5)

    ef = embedding.get_embedding_function("cpu", model)

    assert isinstance(ef, embedding.FastEmbedTextEmbeddingFunction)
    assert ef.name() == ef_name
    assert fake_text_embedding.instances == []

    assert ef(["alpha"]) == [[7.0, 8.0, 9.0]]
    assert len(fake_text_embedding.instances) == 1
    assert fake_text_embedding.instances[0].model_name == fastembed_name
    assert fake_text_embedding.instances[0].kwargs == {
        "providers": ["CPUExecutionProvider"],
        "threads": 5,
    }


def test_fastembed_query_and_document_methods_use_fastembed_prefix_paths(monkeypatch):
    fake_text_embedding = _install_fake_fastembed(monkeypatch)

    ef = embedding.FastEmbedTextEmbeddingFunction(
        "bge-base",
        "BAAI/bge-base-en-v1.5",
        batch_size=7,
    )

    assert ef.embed_query(["question"]) == [[4.0, 5.0, 6.0]]
    assert ef.embed_documents(["document"]) == [[7.0, 8.0, 9.0]]
    assert ef("bare string") == [[7.0, 8.0, 9.0]]
    assert ef([]) == []

    instance = fake_text_embedding.instances[0]
    assert instance.calls == [
        ("query_embed", ["question"], 7),
        ("passage_embed", ["document"], 7),
        ("passage_embed", ["bare string"], 7),
    ]


def test_fastembed_missing_dependency_raises_helpful_error(monkeypatch):
    monkeypatch.setitem(sys.modules, "fastembed", None)

    ef = embedding.FastEmbedTextEmbeddingFunction("nomic", "nomic-ai/nomic-embed-text-v1.5")

    with pytest.raises(ImportError, match=r"mempalace\[fastembed\]"):
        ef(["anything"])


def test_minilm_ef_model_override_applies_thread_cap(monkeypatch):
    """The ``_MempalaceONNX.model`` override must construct the ORT session
    with the configured ``intra_op_num_threads`` (#1068). We stub
    ``InferenceSession`` to capture the ``SessionOptions`` it receives, so the
    test never downloads or loads the real model."""
    import onnxruntime as ort

    captured = {}

    def fake_session(model_path, providers=None, sess_options=None):
        captured["sess_options"] = sess_options
        captured["providers"] = providers
        return object()

    monkeypatch.setattr(ort, "InferenceSession", fake_session)

    ef_cls = embedding._build_ef_class()
    ef = ef_cls(preferred_providers=["CPUExecutionProvider"], intra_op_num_threads=2)
    _ = ef.model  # triggers the cached_property build

    assert captured["sess_options"] is not None
    assert captured["sess_options"].intra_op_num_threads == 2
    assert "CoreMLExecutionProvider" not in captured["providers"]


def test_minilm_ef_model_override_falls_back_when_uncapped(monkeypatch):
    """With no cap (0), the override must defer to the parent build via
    ``super().model`` — not reach into ``cached_property`` internals (#1068
    review). Proves super() resolves the parent descriptor without error."""
    import onnxruntime as ort

    captured = {}

    def fake_session(model_path, providers=None, sess_options=None):
        captured["sess_options"] = sess_options
        return object()

    monkeypatch.setattr(ort, "InferenceSession", fake_session)

    ef_cls = embedding._build_ef_class()
    ef = ef_cls(preferred_providers=["CPUExecutionProvider"], intra_op_num_threads=0)
    session = ef.model  # cap <= 0 → super().model (upstream builder)

    assert session is not None
    # Upstream leaves intra_op at ORT's default (0 = unset), confirming we
    # deferred to it rather than applying our cap.
    assert captured["sess_options"].intra_op_num_threads == 0


def test_describe_device_uses_resolved_effective_device(monkeypatch):
    monkeypatch.setattr(
        embedding,
        "_resolve_providers",
        lambda device: (["CUDAExecutionProvider", "CPUExecutionProvider"], "cuda"),
    )

    assert embedding.describe_device("auto") == "cuda"
