"""Unit tests for vcp-gpu-worker handler ops (synth, warm, synth_batch)."""
from __future__ import annotations

import base64
import hashlib
import io
import os
import sys
import tempfile
import types
import wave
from pathlib import Path
from unittest.mock import patch

import numpy as np
import pytest

WORKER_ROOT = Path(__file__).resolve().parents[1]
if str(WORKER_ROOT) not in sys.path:
    sys.path.insert(0, str(WORKER_ROOT))


def _install_fake_runtime():
    """Stub torch, soundfile (if absent), runpod, and voxcpm for offline CPU tests."""
    if "runpod" not in sys.modules:
        rp = types.ModuleType("runpod")
        rp.serverless = types.SimpleNamespace(start=lambda cfg: None)
        sys.modules["runpod"] = rp
    if "torch" not in sys.modules:
        class _FakeCudaOOM(Exception):
            pass

        class _NullCtx:
            def __enter__(self):
                return self

            def __exit__(self, *args):
                return False

        class _FakeTensor:
            pass

        t = types.ModuleType("torch")
        t.__version__ = "2.11.0-test"
        t.Tensor = _FakeTensor
        t.cuda = types.SimpleNamespace(
            is_available=lambda: False,
            empty_cache=lambda: None,
            get_device_name=lambda idx=0: "test-cpu",
            OutOfMemoryError=_FakeCudaOOM,
        )
        t.inference_mode = lambda: _NullCtx()
        t.manual_seed = lambda seed: None
        sys.modules["torch"] = t
    if "torchaudio" not in sys.modules:
        ta = types.ModuleType("torchaudio")
        ta.load = lambda *a, **kw: (np.zeros((1, 1600), dtype=np.float32), 16000)
        sys.modules["torchaudio"] = ta
    if "soundfile" not in sys.modules:
        try:
            import soundfile  # noqa: F401
        except ImportError:
            sf_mod = types.ModuleType("soundfile")

            def _fake_read(fp, *args, **kwargs):
                return np.zeros(1600, dtype=np.float32), 16000

            def _fake_write(buf, data, sr, format="FLAC", subtype="PCM_16"):
                arr = np.asarray(data, dtype=np.int16)
                buf.write(b"fLaC" + arr.tobytes()[:max(64, min(len(arr) * 2, 4096))])

            sf_mod.read = _fake_read
            sf_mod.write = _fake_write
            sys.modules["soundfile"] = sf_mod


_install_fake_runtime()

import handler as worker_handler  # noqa: E402


class _FakeInnerModel:
    def __init__(self, sample_rate: int = 44100):
        self.sample_rate = sample_rate
        self.build_calls: list[dict] = []
        self.gen_calls: list[dict] = []

    def build_prompt_cache(self, *, prompt_text=None, prompt_wav_path=None, reference_wav_path=None):
        self.build_calls.append({
            "prompt_text": prompt_text,
            "prompt_wav_path": prompt_wav_path,
            "reference_wav_path": reference_wav_path,
        })
        return {"cache_id": len(self.build_calls), "ref": reference_wav_path}

    def generate_with_prompt_cache(self, *, target_text, prompt_cache, seed=None, **kw):
        self.gen_calls.append({"target_text": target_text, "seed": seed, "cache_id": prompt_cache["cache_id"] if prompt_cache else None})
        n = 4410
        val = 0.25 if seed is None else (0.15 + ((int(seed) % 17) * 0.02))
        t = np.linspace(0, 1, n, endpoint=False, dtype=np.float32)
        return np.sin(2.0 * np.pi * (220.0 + (int(seed or 0) % 50)) * t).astype(np.float32) * val


class _FakeVoxCPM:
    def __init__(self, sample_rate: int = 44100):
        self.tts_model = _FakeInnerModel(sample_rate=sample_rate)

    def generate(self, **kw):
        return self.tts_model.generate_with_prompt_cache(
            target_text=kw.get("text", ""), prompt_cache=None, seed=kw.get("seed")
        )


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
    return {"fmt": "wav", "b64": base64.b64encode(raw).decode(), "sha256": hashlib.sha256(raw).hexdigest()}


@pytest.fixture(autouse=True)
def _reset_worker_caches():
    worker_handler._PROMPT_CACHE_LRU.clear()
    worker_handler._first_job_pending = True
    worker_handler._cold_start_s = 12.3
    yield
    worker_handler._PROMPT_CACHE_LRU.clear()


def test_warm_and_scalar_synth_backward_compatible(monkeypatch):
    fake = _FakeVoxCPM()
    monkeypatch.setattr(worker_handler, "load_model", lambda: fake)
    monkeypatch.setitem(sys.modules, "voxcpm", types.SimpleNamespace(__version__="test-pin"))
    # Avoid subprocess dependency on systems where ffmpeg ref decode hits fallback on RIFF wav
    monkeypatch.setattr(
        worker_handler.subprocess,
        "run",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("fallback to RIFF")),
    )

    warm = worker_handler.handler({"input": {"op": "warm"}})
    assert warm["ok"] is True

    ref = _make_wav_b64()
    res = worker_handler.handler({
        "input": {
            "op": "synth",
            "text": "မင်္ဂလာပါ။",
            "seed": 42,
            "reference": ref,
        }
    })
    assert res["ok"] is True
    assert res["format"] == "flac"
    assert res["cold_start_s"] == 12.3
    assert len(fake.tts_model.build_calls) == 1
    assert "ref_in.bin" not in (fake.tts_model.build_calls[0]["reference_wav_path"] or "")


def test_synth_batch_caches_ref_once_and_preserves_seed_across_splits(monkeypatch):
    fake = _FakeVoxCPM()
    monkeypatch.setattr(worker_handler, "load_model", lambda: fake)
    monkeypatch.setitem(sys.modules, "voxcpm", types.SimpleNamespace(__version__="test-pin"))
    monkeypatch.setattr(
        worker_handler.subprocess,
        "run",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("fallback to RIFF")),
    )

    ref = _make_wav_b64()
    items = [
        {"id": f"seg_{i:04d}", "segment_index": i, "text": f"စာကြောင်း {i}။ ဒုတိယစာကြောင်း။"}
        for i in range(10)
    ]

    full_out = worker_handler.handler({
        "input": {
            "op": "synth_batch",
            "items": items,
            "seed": 100,
            "reference": ref,
        }
    })
    assert full_out["ok"] is True
    assert full_out["op"] == "synth_batch"
    assert full_out["count"] == 10
    # Reference resolved & cached exactly ONCE for all 10 items
    assert len(fake.tts_model.build_calls) == 1
    assert len(fake.tts_model.gen_calls) == 20  # 2 sentences per segment
    assert [r["segment_index"] for r in full_out["results"]] == list(range(10))
    assert all(r["format"] == "flac" and r["ok"] for r in full_out["results"])

    # Splitting the batch 5 + 5 with a cold cache must emit identical seeds and audio hashes
    worker_handler._PROMPT_CACHE_LRU.clear()
    fake.tts_model.gen_calls.clear()
    split_a = worker_handler.handler({"input": {"op": "synth_batch", "items": items[:5], "seed": 100, "reference": ref}})
    split_b = worker_handler.handler({"input": {"op": "synth_batch", "items": items[5:], "seed": 100, "reference": ref}})
    assert split_a["ok"] and split_b["ok"]
    merged_hashes = [r["pcm16_sha256"] for r in split_a["results"] + split_b["results"]]
    assert merged_hashes == [r["pcm16_sha256"] for r in full_out["results"]]


def test_synth_batch_isolated_temp_dir_and_output_too_large(monkeypatch):
    fake = _FakeVoxCPM()
    monkeypatch.setattr(worker_handler, "load_model", lambda: fake)
    monkeypatch.setitem(sys.modules, "voxcpm", types.SimpleNamespace(__version__="test-pin"))
    monkeypatch.setattr(
        worker_handler.subprocess,
        "run",
        lambda *a, **kw: (_ for _ in ()).throw(RuntimeError("fallback to RIFF")),
    )

    tmp_root = tempfile.gettempdir()
    for fixed_name in ("ref_in.bin", "ref.wav"):
        assert not os.path.exists(os.path.join(tmp_root, fixed_name))

    before_dirs = {p for p in os.listdir(tmp_root) if p.startswith("vcp_ref_")}
    ref = _make_wav_b64()
    bad_empty = worker_handler.handler({"input": {"op": "synth_batch", "items": []}})
    assert bad_empty["error"].startswith("[empty]")

    monkeypatch.setattr(worker_handler, "MAX_OUTPUT_B64", 1200)
    oversized = worker_handler.handler({
        "input": {
            "op": "synth_batch",
            "items": [{"id": "s1", "segment_index": 0, "text": "မင်္ဂလာပါ။"}],
            "reference": ref,
        }
    })
    assert oversized["error"].startswith("[output_too_large]")
    # cold_start_s must NOT be consumed when the job errors with output_too_large
    assert worker_handler._first_job_pending is True
    after_dirs = {p for p in os.listdir(tmp_root) if p.startswith("vcp_ref_")}
    assert after_dirs == before_dirs


def test_synth_batch_real_ffmpeg_decode_lru_reuse_and_bad_input(monkeypatch):
    fake = _FakeVoxCPM()
    monkeypatch.setattr(worker_handler, "load_model", lambda: fake)
    monkeypatch.setitem(sys.modules, "voxcpm", types.SimpleNamespace(__version__="test-pin"))

    assert worker_handler.handler({"input": {"op": "synth_batch", "items": "bad"}})["error"].startswith("[bad_input]")
    assert worker_handler.handler({"input": {"op": "synth_batch", "items": [{"text": "  "}]}})["error"].startswith("[empty]")

    ref = _make_wav_b64(dur_s=0.15)
    tmp_root = tempfile.gettempdir()
    before_dirs = {p for p in os.listdir(tmp_root) if p.startswith("vcp_ref_")}

    out1 = worker_handler.handler({
        "input": {
            "op": "synth_batch",
            "items": [
                {"id": "a", "segment_index": 2, "text": "စမ်းသပ် ၁။", "seed": 777},
                {"id": "b", "segment_index": 3, "text": "စမ်းသပ် ၂။"},
            ],
            "seed": 100,
            "reference": ref,
        }
    })
    assert out1["ok"] is True
    assert fake.tts_model.gen_calls[0]["seed"] == 777
    assert fake.tts_model.gen_calls[1]["seed"] == 100 + 3 * worker_handler._SEED_SEGMENT_STRIDE
    assert len(fake.tts_model.build_calls) == 1

    # Second batch call with identical ref reuses warm _PROMPT_CACHE_LRU (zero rebuilds)
    out2 = worker_handler.handler({
        "input": {
            "op": "synth_batch",
            "items": [{"id": "c", "segment_index": 4, "text": "စမ်းသပ် ၃။"}],
            "seed": 100,
            "reference": ref,
        }
    })
    assert out2["ok"] is True
    assert len(fake.tts_model.build_calls) == 1
    assert not os.path.exists(os.path.join(tmp_root, "ref_in.bin"))
    assert not os.path.exists(os.path.join(tmp_root, "ref.wav"))
    assert {p for p in os.listdir(tmp_root) if p.startswith("vcp_ref_")} == before_dirs
