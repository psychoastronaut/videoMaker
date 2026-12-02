"""Free the GPU on exit: videoMaker asks Ollama to unload the models it uses (keep_alive=0) so the
runner stops holding VRAM after the pipeline finishes, without touching another app's models."""

from __future__ import annotations

import httpx
import pytest

from src import cli


def test_ollama_roots_strip_v1_suffix() -> None:
    roots = cli._ollama_roots({"llm": {"base_url": "http://localhost:11434/v1"}})
    assert "http://localhost:11434" in roots and all("/v1" not in r for r in roots)


def test_llm_model_bases_strip_tags_and_gather_roles() -> None:
    cfg = {"llm": {"model": "qwen2.5:14b-instruct", "package_model": "qwen2.5:7b"},
           "semantic": {"ollama": {"caption_model": "qwen2.5vl:3b", "embed_model": "nomic-embed-text"}},
           "vision": {"model": "qwen2.5vl:3b"}}
    bases = cli._llm_model_bases(cfg)
    assert {"qwen2.5", "qwen2.5vl", "nomic-embed-text"} <= bases


def test_free_gpu_unloads_only_videomaker_models(monkeypatch: pytest.MonkeyPatch) -> None:
    posts: list[dict] = []

    class Resp:
        def __init__(self, data: dict) -> None:
            self._d = data

        def json(self) -> dict:
            return self._d

    monkeypatch.setattr(httpx, "get", lambda url, timeout=None: Resp(
        {"models": [{"model": "qwen2.5:14b-instruct"}, {"model": "someone-else:7b"}]}))
    monkeypatch.setattr(httpx, "post", lambda url, json=None, timeout=None: posts.append(json) or Resp({}))

    freed = cli.free_gpu({"llm": {"model": "qwen2.5:14b-instruct",
                                  "base_url": "http://localhost:11434/v1"}})
    assert freed == ["qwen2.5:14b-instruct"]          # our model unloaded
    assert all(p["keep_alive"] == 0 for p in posts)    # via keep_alive=0
    assert "someone-else:7b" not in freed              # another app's model left alone


def test_free_gpu_survives_ollama_down(monkeypatch: pytest.MonkeyPatch) -> None:
    def boom(*a, **k):
        raise httpx.ConnectError("refused")

    monkeypatch.setattr(httpx, "get", boom)
    assert cli.free_gpu({"llm": {"model": "x", "base_url": "http://localhost:11434/v1"}}) == []
