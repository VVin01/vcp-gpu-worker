"""Audit R1+R3 regression tests for vcp-gpu-worker (D4-1 warm cache + C3-1 output_too_large GPU seconds)."""
from __future__ import annotations

import base64
import hashlib
import io
import os
import sys
import tempfile
import time
import types
import wave
from pathlib import Path

import numpy as np
import pytest

WORKER_ROOT = Path(__file__).resolve().parents[1]
if str(WORKER_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKER_ROOT))

# Reuse test_synth_batch's offline runtime setup if torch/runpod are not installed
import tests.test_synth_batch as _base_test  # noqa: F401,E402
import handler as worker_handler  # noqa: E402


def _make_wav_b64(dur_s: float = 0.2, sr: int = 16000) -> dict:
    buf = io.BytesIO()
    n = int(dur_s * sr)
    pcm = (np.sin(np.linspace(0, 20, n)) * 8000).astype("<i2")
    with wave.open(buf, "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(sr)
        wf.writeframes(pcm.tobytes())
    raw = buf.getvalue()
    return {
        "fmt": "wav",
        "b64": base64.b64encode(raw).decode(),
        "sha256": hashlib.sha256(raw).hexdigest(),
    }


@pytest.fixture(autouse=True)
def _reset_state():
    worker_handler._PROMPT_CACHE_LRU.clear()
    worker_handler._first_job_pending = True
    worker_handler._cold_start_s = 9.5
    yield
    worker_handler._PROMPT_CACHE_LRU.clear()


def test_d4_1_warm_with_reference_populates_prompt_cache_runs_dummy_pass_and_holds(monkeypatch):
    fake = _base_test._FakeVoxCPM()
    monkeypatch.setattr(worker_handler, "load_model", lambda: fake)
    monkeypatch.setitem(sys.modules, "voxcpm", types.SimpleNamespace(__version__="test-pin"))
    monkeypatch.setattr(
        worker_handler.subprocess,
        "run",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("fallback to RIFF")),
    )

    ref = _make_wav_b64()
    t0 = time.perf_counter()
    warm_res = worker_handler.handler({
        "input": {
            "op": "warm",
            "reference": ref,
            "warm_hold_ms": 120,
        }
    })
    elapsed = time.perf_counter() - t0

    assert warm_res["ok"] is True
    assert warm_res["warmed_prompt_cache"] is True
    assert elapsed >= 0.10
    assert len(worker_handler._PROMPT_CACHE_LRU) == 1
    assert len(fake.tts_model.build_calls) == 1
    assert len(fake.tts_model.gen_calls) == 1
    # Warm must NOT consume _first_job_pending cold-start attribution
    assert worker_handler._first_job_pending is True

    # Follow-up synth_batch with same reference hits warm _PROMPT_CACHE_LRU (0 extra build_prompt_cache calls)
    batch_res = worker_handler.handler({
        "input": {
            "op": "synth_batch",
            "items": [{"id": "s1", "segment_index": 0, "text": "စမ်းသပ် စာကြောင်း။"}],
            "reference": ref,
            "seed": 42,
        }
    })
    assert batch_res["ok"] is True
    assert batch_res["cold_start_s"] == 9.5
    assert len(fake.tts_model.build_calls) == 1


def test_d4_1_warm_without_reference_and_startup_warmup(monkeypatch):
    fake = _base_test._FakeVoxCPM()
    monkeypatch.setattr(worker_handler, "load_model", lambda: fake)
    monkeypatch.setitem(sys.modules, "voxcpm", types.SimpleNamespace(__version__="test-pin"))

    warm_plain = worker_handler.handler({"input": {"op": "warm"}})
    assert warm_plain["ok"] is True
    assert warm_plain["warmed_prompt_cache"] is False
    assert len(worker_handler._PROMPT_CACHE_LRU) == 0
    assert len(fake.tts_model.build_calls) == 0

    tmp_root = tempfile.gettempdir()
    before_boot = {p for p in os.listdir(tmp_root) if p.startswith("vcp_boot_warm_")}
    worker_handler._warmup_startup(fake)
    after_boot = {p for p in os.listdir(tmp_root) if p.startswith("vcp_boot_warm_")}
    assert len(fake.tts_model.build_calls) == 1
    assert len(fake.tts_model.gen_calls) == 1
    assert len(worker_handler._PROMPT_CACHE_LRU) == 0
    assert after_boot == before_boot


def test_c3_1_output_too_large_reports_gpu_seconds_used(monkeypatch):
    fake = _base_test._FakeVoxCPM()
    orig_gen = fake.tts_model.generate_with_prompt_cache

    def _slow_gen(**kw):
        time.sleep(0.03)
        return orig_gen(**kw)

    fake.tts_model.generate_with_prompt_cache = _slow_gen
    monkeypatch.setattr(worker_handler, "load_model", lambda: fake)
    monkeypatch.setitem(sys.modules, "voxcpm", types.SimpleNamespace(__version__="test-pin"))
    monkeypatch.setattr(
        worker_handler.subprocess,
        "run",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("fallback to RIFF")),
    )

    ref = _make_wav_b64()
    # Allow item 0 to fit, trip cumulative cap on item 1
    monkeypatch.setattr(worker_handler, "MAX_OUTPUT_B64", 9000)
    monkeypatch.setattr(worker_handler, "_BATCH_JSON_HEADROOM_BYTES", 2500)

    res = worker_handler.handler({
        "input": {
            "op": "synth_batch",
            "items": [
                {"id": "s0", "segment_index": 0, "text": "ပထမ စာကြောင်း။"},
                {"id": "s1", "segment_index": 1, "text": "ဒုတိယ စာကြောင်း။"},
            ],
            "reference": ref,
        }
    })
    assert res["error"].startswith("[output_too_large]")
    assert float(res["gpu_seconds_used"]) >= 0.02
    assert res["items_completed"] >= 0
    assert worker_handler._first_job_pending is True

    # Scalar synth output_too_large also includes gpu_seconds_used
    monkeypatch.setattr(worker_handler, "MAX_OUTPUT_B64", 100)
    scalar_res = worker_handler.handler({
        "input": {
            "op": "synth",
            "text": "စမ်းသပ်။",
            "reference": ref,
        }
    })
    assert scalar_res["error"].startswith("[output_too_large]")
    assert float(scalar_res["gpu_seconds_used"]) >= 0.02
