"""Regression: boot warmup / `warm` op must perform a real generation.

voxcpm 4b8dd4440 `_generate_with_prompt_cache` binds `latent_pred` only inside
`while retry_badcase_times < retry_badcase_max_times`, so max_times=0 means zero
attempts and `UnboundLocalError: latent_pred` (the 2026-12-07 crash-loop on
image sha-a38713e). The plain fake in test_synth_batch does not model that loop,
so this file uses a strict fake that mirrors the library's control flow.
"""
from __future__ import annotations

import sys
import types
from pathlib import Path

import numpy as np

WORKER_ROOT = Path(__file__).resolve().parents[1]
if str(WORKER_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKER_ROOT))

import tests.test_synth_batch as _base_test  # noqa: E402
import handler as worker_handler  # noqa: E402
from tests.test_audit_r1_r3_worker import _make_wav_b64  # noqa: E402


class _LibraryFaithfulInner(_base_test._FakeInnerModel):
    """Mirrors voxcpm2._generate_with_prompt_cache's retry-loop control flow."""

    def __init__(self, *a, **kw):
        super().__init__(*a, **kw)
        self.real_generations = 0

    def generate_with_prompt_cache(
        self,
        *,
        target_text,
        prompt_cache,
        min_len=2,
        max_len=2000,
        inference_timesteps=10,
        cfg_value=2.0,
        retry_badcase=False,
        retry_badcase_max_times=3,
        retry_badcase_ratio_threshold=6.0,
        seed=None,
        **kw,
    ):
        retry_badcase_times = 0
        while retry_badcase_times < retry_badcase_max_times:
            self.real_generations += 1
            latent_pred = super().generate_with_prompt_cache(
                target_text=target_text, prompt_cache=prompt_cache, seed=seed
            )
            if retry_badcase:
                break  # (badcase retry not exercised here)
            break
        # Same failure mode as the library when the loop body never ran.
        return latent_pred  # noqa: F821 - UnboundLocalError when loop skipped


class _StrictFake:
    def __init__(self):
        self.tts_model = _LibraryFaithfulInner()


def _patch(monkeypatch, fake):
    monkeypatch.setattr(worker_handler, "load_model", lambda: fake)
    monkeypatch.setitem(sys.modules, "voxcpm", types.SimpleNamespace(__version__="test-pin"))
    monkeypatch.setattr(
        worker_handler.subprocess,
        "run",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("fallback to RIFF")),
    )


def test_warm_gen_config_is_never_degenerate():
    assert worker_handler._WARM_GEN_KWARGS["retry_badcase_max_times"] >= 1


def test_boot_warmup_performs_one_real_generation(monkeypatch):
    fake = _StrictFake()
    _patch(monkeypatch, fake)
    worker_handler._warmup_startup(fake)  # must not raise UnboundLocalError
    assert fake.tts_model.real_generations == 1


def test_warm_op_with_reference_performs_one_real_generation(monkeypatch):
    fake = _StrictFake()
    _patch(monkeypatch, fake)
    worker_handler._PROMPT_CACHE_LRU.clear()
    res = worker_handler.handler(
        {"input": {"op": "warm", "reference": _make_wav_b64()}}
    )
    worker_handler._PROMPT_CACHE_LRU.clear()
    assert res.get("ok") is True, res
    assert res["warmed_prompt_cache"] is True
    assert fake.tts_model.real_generations == 1


def test_strict_fake_reproduces_original_crash():
    inner = _LibraryFaithfulInner()
    try:
        inner.generate_with_prompt_cache(
            target_text="x", prompt_cache={"cache_id": 1}, retry_badcase_max_times=0
        )
    except UnboundLocalError:
        return
    raise AssertionError("strict fake must raise UnboundLocalError for max_times=0")


def test_ordinary_generation_config_unchanged():
    """Request path keeps retry_badcase_max_times=3 (non-batch behaviour untouched)."""
    fake = _StrictFake()
    seen: list[dict] = []
    orig = fake.tts_model.generate_with_prompt_cache

    def _spy(**kw):
        seen.append(kw)
        return orig(**kw)

    fake.tts_model.generate_with_prompt_cache = _spy
    import pytest

    mp = pytest.MonkeyPatch()
    try:
        _patch(mp, fake)
        sr, wav = worker_handler._generate_impl(
            "hello world", "", None, False, "", 2.0, True, False
        )
    finally:
        mp.undo()
    assert isinstance(wav, np.ndarray) and wav.size
    assert seen and all(k["retry_badcase_max_times"] == 3 for k in seen)
    assert all(k["retry_badcase"] is True and k["max_len"] == 4096 for k in seen)
