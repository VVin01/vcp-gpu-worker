"""Voice Clone Pro — RunPod Serverless worker for VoxCPM2.

Design: gpu_tier_design_report.md (2026-11-29), Round 1.
The synthesis core is a faithful port of the proven HF Space app
(session_space/app.py): model openbmb/VoxCPM2 at the Space's pinned
voxcpm commit, load_denoiser=False, cfg 2.0, inference_timesteps 15,
sentence-chunked generate() loop, 0.5 s joins, peak norm 0.95.
The Gradio/ZeroGPU shell is replaced by a RunPod handler; the model
loads ONCE at process start, followed by one warm-up generate.

Contract
  IN  {op: "synth"|"warm", text, control_instruction, cfg_value=2.0,
       do_normalize=true, use_prompt_text, prompt_text, seed?,
       reference: {fmt: "wav"|"flac", b64, sha256} | null}
  IN  {op: "synth_batch", items: [{id?, segment_index?, text, seed?, control_instruction?}],
       control_instruction?, cfg_value=2.0, do_normalize=true, use_prompt_text,
       prompt_text, seed?, reference: {fmt: "wav"|"flac", b64, sha256} | null}
  OUT {ok, audio_b64, format: "flac", sample_rate, samples, duration_s,
       gpu_seconds_used, pcm16_sha256, worker_id, gpu_name,
       cold_start_s (first job on this worker only), versions}
  OUT (synth_batch)
      {ok, op: "synth_batch", results: [{id, segment_index, ok, audio_b64, format,
       sample_rate, samples, duration_s, pcm16_sha256}], count, sample_rate,
       total_duration_s, gpu_seconds_used, worker_id, gpu_name, cold_start_s?, versions}
  ERR {"error": "[bad_input|empty|oom|cuda|output_too_large|internal] ...",
       "refresh_worker"?: true}

No mastering and no tempo change happen here; both stay on the VPS.
Logs carry lengths and hashes only, never text or reference audio.
"""

import base64
from collections import OrderedDict
import gc
import hashlib
import inspect
import io
import json
import os
import re
import shutil
import subprocess
import tempfile
import time
from typing import Any

if os.path.isdir("/app") and os.access("/app", os.W_OK):
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/app/.inductor_cache")
    os.environ.setdefault("TRITON_CACHE_DIR", "/app/.triton_cache")
    os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")

import numpy as np
import runpod
import soundfile as sf
import torch

MODEL_ID = "openbmb/VoxCPM2"
MAX_OUTPUT_B64 = 7 * 1024 * 1024  # hard ceiling per the design report
_PROMPT_CACHE_MAX = 16
_PROMPT_CACHE_LRU: OrderedDict[tuple[str, bool, str], dict] = OrderedDict()

_PROCESS_T0 = time.perf_counter()
_cold_start_s = None
_first_job_pending = True
_SEED_SEGMENT_STRIDE = 1000
_BATCH_JSON_HEADROOM_BYTES = 4096


# Soundfile-based torchaudio.load patch kept for parity; torch.compile stays
# enabled on persistent RunPod workers so VoxCPM2Model.optimize() captures
# reduce-overhead CUDA graphs.
def _patch_torchaudio_load():
    import torchaudio

    def safe_torchaudio_load(filepath, *args, **kwargs):
        data, sr = sf.read(filepath)
        if data.ndim > 1:
            data = data.mean(axis=1)
        return torch.from_numpy(data).float().unsqueeze(0), sr

    torchaudio.load = safe_torchaudio_load


_patch_torchaudio_load()

_model = None


def _assert_prompt_cache_api(tts_model) -> None:
    """Fail fast at worker boot if a future voxcpm pin changes prompt-cache APIs."""
    inner = getattr(tts_model, "tts_model", None)
    assert inner is not None, "VoxCPM instance missing .tts_model"
    build_fn = getattr(inner, "build_prompt_cache", None)
    gen_fn = getattr(inner, "generate_with_prompt_cache", None)
    assert callable(build_fn), "VoxCPM2Model missing callable build_prompt_cache"
    assert callable(gen_fn), "VoxCPM2Model missing callable generate_with_prompt_cache"

    build_params = set(inspect.signature(build_fn).parameters)
    expected_build = {"prompt_text", "prompt_wav_path", "reference_wav_path"}
    assert expected_build <= build_params, (
        f"build_prompt_cache signature mismatch: missing {sorted(expected_build - build_params)}"
    )

    gen_sig_target = gen_fn
    gen_params_obj = inspect.signature(gen_fn).parameters
    if "target_text" not in gen_params_obj and callable(
        getattr(inner, "_generate_with_prompt_cache", None)
    ):
        gen_sig_target = inner._generate_with_prompt_cache
    gen_params = set(inspect.signature(gen_sig_target).parameters)
    expected_gen = {
        "target_text",
        "prompt_cache",
        "min_len",
        "max_len",
        "inference_timesteps",
        "cfg_value",
        "retry_badcase",
        "retry_badcase_max_times",
        "retry_badcase_ratio_threshold",
        "seed",
    }
    assert expected_gen <= gen_params, (
        f"generate_with_prompt_cache signature mismatch: missing {sorted(expected_gen - gen_params)}"
    )


def _optimize_stateless_only(tts_model) -> None:
    """R2b fallback (VCP_COMPILE_SCOPE=stateless): compile only stateless LocEnc + LocDiT."""
    inner = tts_model.tts_model
    inner._feat_encoder_raw = inner.feat_encoder
    inner.feat_encoder = torch.compile(
        inner.feat_encoder, mode="reduce-overhead", fullgraph=True
    )
    inner.feat_decoder.estimator = torch.compile(
        inner.feat_decoder.estimator, mode="reduce-overhead", fullgraph=True
    )
    inner.generate(
        target_text="Hello, this is the first test sentence.",
        max_len=10,
        inference_timesteps=15,
        cfg_value=2.0,
    )


def load_model():
    global _model
    if _model is None:
        from voxcpm import VoxCPM

        scope = (os.environ.get("VCP_COMPILE_SCOPE") or "full").strip().lower()
        print(f"Loading VoxCPM model (compile_scope={scope})...")
        if scope == "stateless":
            _model = VoxCPM.from_pretrained(
                MODEL_ID, load_denoiser=False, optimize=False
            )
            _optimize_stateless_only(_model)
        elif scope == "off":
            _model = VoxCPM.from_pretrained(
                MODEL_ID, load_denoiser=False, optimize=False
            )
        else:
            _model = VoxCPM.from_pretrained(
                MODEL_ID, load_denoiser=False, optimize=True
            )
        _assert_prompt_cache_api(_model)
        print("Model loaded.")
    return _model


def split_text(text: str) -> list[str]:
    clean = re.sub(r"\[.*?\]", "", text or "")
    clean = re.sub(r"\(.*?\)", "", clean)
    smart = (
        clean.replace("။", "။\n")
        .replace(".", ".\n")
        .replace("?", "?\n")
        .replace("!", "!\n")
    )
    return [t.strip() for t in smart.split("\n") if t.strip()]


def _write_reference_bytes(raw: bytes) -> tuple[str, str]:
    """Decode raw reference bytes to a 16 kHz mono WAV inside an isolated temp dir."""
    tmp_dir = tempfile.mkdtemp(prefix="vcp_ref_")
    ref_hash = hashlib.sha256(raw).hexdigest()[:16]
    src = os.path.join(tmp_dir, f"{ref_hash}_in.bin")
    dst = os.path.join(tmp_dir, f"{ref_hash}.wav")
    try:
        with open(src, "wb") as fh:
            fh.write(raw)
        try:
            subprocess.run(
                ["ffmpeg", "-y", "-i", src, "-ac", "1", "-ar", "16000", dst],
                check=True,
                capture_output=True,
                timeout=60,
            )
            return dst, tmp_dir
        except Exception:
            if raw[:4] == b"RIFF":
                with open(dst, "wb") as fh:
                    fh.write(raw)
                return dst, tmp_dir
            raise
    except Exception:
        shutil.rmtree(tmp_dir, ignore_errors=True)
        raise


def _write_reference(ref: dict | None) -> tuple[str | None, str | None]:
    """Decode the reference payload to an isolated 16 kHz mono WAV file."""
    if not ref or not ref.get("b64"):
        return None, None
    raw = base64.b64decode(ref["b64"])
    if not raw:
        return None, None
    return _write_reference_bytes(raw)


def _cleanup_reference_tmp(tmp_dir: str | None = None) -> None:
    if not tmp_dir:
        return
    shutil.rmtree(tmp_dir, ignore_errors=True)


def _resolve_prompt_cache(
    tts_model,
    ref: dict | None,
    use_prompt_text: bool,
    prompt_text_input: str,
) -> dict | None:
    """Return a cached or freshly built prompt_cache for the reference payload.

    LRU key uses sha256 computed over the received reference bytes (never the
    caller's sha256 field), paired with (use_prompt_text, prompt_text).
    """
    if not ref or not ref.get("b64"):
        return None
    raw = base64.b64decode(ref["b64"])
    if not raw:
        return None
    ref_sha256 = hashlib.sha256(raw).hexdigest()
    use_pt = bool(use_prompt_text)
    pt_clean = (prompt_text_input or "").strip()
    eff_use_pt = bool(use_pt and pt_clean)
    key = (ref_sha256, use_pt, pt_clean)

    if key in _PROMPT_CACHE_LRU:
        _PROMPT_CACHE_LRU.move_to_end(key)
        print(
            "ref_cache status=hit sha256=%s lru_size=%d"
            % (ref_sha256[:12], len(_PROMPT_CACHE_LRU))
        )
        return _PROMPT_CACHE_LRU[key]

    tmp_dir: str | None = None
    try:
        ref_path, tmp_dir = _write_reference_bytes(raw)
        with torch.inference_mode():
            cache = tts_model.tts_model.build_prompt_cache(
                prompt_text=pt_clean if eff_use_pt else None,
                prompt_wav_path=ref_path if eff_use_pt else None,
                reference_wav_path=ref_path,
            )
    finally:
        _cleanup_reference_tmp(tmp_dir)

    _PROMPT_CACHE_LRU[key] = cache
    while len(_PROMPT_CACHE_LRU) > _PROMPT_CACHE_MAX:
        _PROMPT_CACHE_LRU.popitem(last=False)
    print(
        "ref_cache status=miss sha256=%s lru_size=%d"
        % (ref_sha256[:12], len(_PROMPT_CACHE_LRU))
    )
    return cache


def _generate_impl(
    text_input,
    control_instruction,
    reference_wav_path_input,
    use_prompt_text,
    prompt_text_input,
    cfg_value_input,
    do_normalize,
    denoise,
    *,
    prompt_cache_override: dict | None = None,
    has_ref_override: bool | None = None,
    seed: int | None = None,
    bypass_prompt_cache: bool = False,
):
    """Synthesis body with intra-call prompt_cache reuse (bit-exact with VoxCPM.generate)."""
    tts_model = load_model()
    sample_rate = int(tts_model.tts_model.sample_rate)

    text = (text_input or "").strip()
    if do_normalize:
        text = re.sub(r"\s+", " ", text)
    if not text:
        return (sample_rate, np.zeros(100, dtype=np.float32))

    ref_audio = reference_wav_path_input
    has_ref = (
        bool(has_ref_override)
        if has_ref_override is not None
        else (bool(ref_audio) and os.path.exists(ref_audio))
    )

    cache_gen_kwargs = {
        "min_len": 2,
        "max_len": 4096,
        "inference_timesteps": 10,
        "cfg_value": float(cfg_value_input or 2.0),
        "retry_badcase": True,
        "retry_badcase_max_times": 3,
        "retry_badcase_ratio_threshold": 6.0,
    }
    style = None
    fixed_prompt_cache = prompt_cache_override
    legacy_ref_kwargs: dict = {}

    if has_ref:
        eff_use_pt = bool(
            use_prompt_text and prompt_text_input and prompt_text_input.strip()
        )
        pt_clean = prompt_text_input.strip() if eff_use_pt else None
        if bypass_prompt_cache:
            legacy_ref_kwargs["reference_wav_path"] = ref_audio
            if eff_use_pt:
                legacy_ref_kwargs["prompt_wav_path"] = ref_audio
                legacy_ref_kwargs["prompt_text"] = pt_clean
        elif fixed_prompt_cache is None:
            with torch.inference_mode():
                fixed_prompt_cache = tts_model.tts_model.build_prompt_cache(
                    prompt_text=pt_clean,
                    prompt_wav_path=ref_audio if eff_use_pt else None,
                    reference_wav_path=ref_audio,
                )
    else:
        style = (control_instruction or "").strip() or None

    silence = np.zeros(int(sample_rate * 0.5), dtype=np.float32)
    parts: list[np.ndarray] = []
    chunks = split_text(text)
    sent_idx = 0
    for i, chunk in enumerate(chunks):
        if len(chunk) < 2:
            continue
        safe_text = f"({style}) {chunk}" if style else chunk
        safe_text = safe_text + " "
        norm_text = re.sub(r"\s+", " ", safe_text.replace("\n", " "))
        step_seed = (int(seed) + sent_idx) if seed is not None else None
        sent_idx += 1
        with torch.inference_mode():
            if bypass_prompt_cache:
                wav = tts_model.generate(
                    text=safe_text,
                    cfg_value=cache_gen_kwargs["cfg_value"],
                    inference_timesteps=cache_gen_kwargs["inference_timesteps"],
                    seed=step_seed,
                    **legacy_ref_kwargs,
                )
            else:
                wav = tts_model.tts_model.generate_with_prompt_cache(
                    target_text=norm_text,
                    prompt_cache=fixed_prompt_cache,
                    seed=step_seed,
                    **cache_gen_kwargs,
                )
        if isinstance(wav, tuple):
            wav = wav[0]
        if isinstance(wav, torch.Tensor):
            wav = wav.detach().cpu().numpy()
        wav = wav.astype(np.float32).flatten()
        peak = np.max(np.abs(wav)) if wav.size else 0.0
        if peak > 0:
            wav = (wav / peak) * 0.95
        parts.append(wav)
        if i < len(chunks) - 1:
            parts.append(silence)

    if torch.cuda.is_available():
        torch.cuda.empty_cache()
    gc.collect()

    if not parts:
        return (sample_rate, np.zeros(100, dtype=np.float32))
    return (sample_rate, np.concatenate(parts))


def _versions() -> dict:
    import voxcpm

    return {
        "torch": torch.__version__,
        "voxcpm": getattr(voxcpm, "__version__", "git-4b8dd4440"),
        "model": MODEL_ID,
    }


def _gpu_name() -> str:
    if torch.cuda.is_available():
        return torch.cuda.get_device_name(0)
    return "cpu"


def _encode_flac_b64(wav: np.ndarray, sample_rate: int) -> tuple[str, int, str]:
    """Convert float32 waveform to PCM_16 FLAC base64 + sha256 (matching Gradio)."""
    pcm16 = (np.clip(wav, -1.0, 1.0) * 32767).astype(np.int16)
    buf = io.BytesIO()
    sf.write(buf, pcm16, sample_rate, format="FLAC", subtype="PCM_16")
    audio_b64 = base64.b64encode(buf.getvalue()).decode()
    sha = hashlib.sha256(pcm16.tobytes()).hexdigest()
    return audio_b64, int(len(pcm16)), sha


def _derive_batch_item_seed(base_seed: int | None, item_seed: Any, seg_index: int) -> int | None:
    """Derive a deterministic per-item seed anchored by segment_index."""
    if item_seed is not None:
        return int(item_seed)
    if base_seed is not None:
        return int(base_seed) + int(seg_index) * _SEED_SEGMENT_STRIDE
    return None


def _prepare_reference_inputs(
    tts_model,
    ref_input: dict | None,
    use_pt: bool,
    prompt_text: str,
    bypass_cache: bool,
) -> tuple[dict | None, str | None, bool, str | None]:
    """Resolve prompt_cache (or isolated ref_path on bypass) once per handler call."""
    if bypass_cache:
        ref_path, ref_tmp_dir = _write_reference(ref_input)
        has_ref = bool(ref_path) and os.path.exists(ref_path)
        return None, ref_path, has_ref, ref_tmp_dir
    prompt_cache = _resolve_prompt_cache(tts_model, ref_input, use_pt, prompt_text)
    return prompt_cache, None, (prompt_cache is not None), None


def _map_synth_exception(exc: Exception) -> dict:
    if isinstance(exc, torch.cuda.OutOfMemoryError):
        return {"error": f"[oom] {exc}", "refresh_worker": True}
    if isinstance(exc, RuntimeError):
        kind = "cuda" if "cuda" in str(exc).lower() else "internal"
        out = {"error": f"[{kind}] {exc}"}
        if kind == "cuda":
            out["refresh_worker"] = True
        return out
    return {"error": f"[internal] {exc}"}


def _handle_synth_batch(inp: dict) -> dict:
    """Synthesize a batch of ~10-12 recap segments sharing one reference prompt cache."""
    global _first_job_pending
    items_raw = inp.get("items")
    if items_raw is None:
        return {"error": "[empty] no batch items"}
    if not isinstance(items_raw, list):
        return {"error": "[bad_input] items must be a list"}
    if not items_raw:
        return {"error": "[empty] batch items empty"}

    normalized_items: list[dict] = []
    total_chars = 0
    for idx, item in enumerate(items_raw):
        if not isinstance(item, dict):
            return {"error": f"[bad_input] item {idx} must be an object"}
        text = str(item.get("text") or "")
        if not text.strip():
            return {"error": f"[empty] batch item {idx} has empty text"}
        seg_idx_raw = item.get("segment_index")
        seg_idx = int(seg_idx_raw) if seg_idx_raw is not None else idx
        item_id = item.get("id")
        normalized_items.append({
            "id": str(item_id) if item_id is not None else str(seg_idx),
            "segment_index": seg_idx,
            "text": text,
            "seed": item.get("seed"),
            "control_instruction": item.get("control_instruction"),
        })
        total_chars += len(text)

    base_seed_raw = inp.get("seed")
    base_seed = int(base_seed_raw) if base_seed_raw is not None else None
    ref_input = inp.get("reference")
    use_pt = bool(inp.get("use_prompt_text"))
    prompt_text = inp.get("prompt_text") or ""
    bypass_cache = bool(inp.get("_bypass_prompt_cache"))
    default_ctrl = inp.get("control_instruction") or ""
    cfg_value = inp.get("cfg_value") or 2.0
    do_normalize = bool(inp.get("do_normalize", True))
    denoise = bool(inp.get("denoise"))

    t0 = time.perf_counter()
    results: list[dict] = []
    sample_rate = 0
    running_b64_bytes = 0
    ref_tmp_dir: str | None = None
    try:
        tts_model = load_model()
        prompt_cache, ref_path, has_ref, ref_tmp_dir = _prepare_reference_inputs(
            tts_model, ref_input, use_pt, prompt_text, bypass_cache
        )
        for item in normalized_items:
            item_seed = _derive_batch_item_seed(base_seed, item["seed"], item["segment_index"])
            if item_seed is not None:
                torch.manual_seed(item_seed)
            item_ctrl = item["control_instruction"] if item["control_instruction"] is not None else default_ctrl
            sr, wav = _generate_impl(
                item["text"],
                item_ctrl,
                ref_path,
                use_pt,
                prompt_text,
                cfg_value,
                do_normalize,
                denoise,
                prompt_cache_override=prompt_cache,
                has_ref_override=has_ref,
                seed=item_seed,
                bypass_prompt_cache=bypass_cache,
            )
            sample_rate = sr
            seg_b64, samples, sha = _encode_flac_b64(wav, sr)
            running_b64_bytes += len(seg_b64)
            if len(seg_b64) > MAX_OUTPUT_B64 or running_b64_bytes > (MAX_OUTPUT_B64 - _BATCH_JSON_HEADROOM_BYTES):
                wasted_gpu_s = round(max(0.001, time.perf_counter() - t0), 3)
                return {
                    "error": f"[output_too_large] batch result exceeds 7 MB base64 at item {len(results)}",
                    "gpu_seconds_used": wasted_gpu_s,
                    "items_completed": len(results),
                    "worker_id": os.environ.get("RUNPOD_POD_ID", "local"),
                }
            results.append({
                "id": item["id"],
                "segment_index": item["segment_index"],
                "ok": True,
                "audio_b64": seg_b64,
                "format": "flac",
                "sample_rate": sr,
                "samples": samples,
                "duration_s": round(samples / float(sr), 2) if sr else 0.0,
                "pcm16_sha256": sha,
            })
    except Exception as exc:  # noqa: BLE001 - typed error surface by design
        return _map_synth_exception(exc)
    finally:
        if ref_tmp_dir:
            _cleanup_reference_tmp(ref_tmp_dir)

    gpu_seconds_used = round(max(0.0, time.perf_counter() - t0), 2)
    total_dur = round(sum(r["duration_s"] for r in results), 2)
    out = {
        "ok": True,
        "op": "synth_batch",
        "results": results,
        "count": len(results),
        "sample_rate": sample_rate,
        "total_duration_s": total_dur,
        "gpu_seconds_used": gpu_seconds_used,
        "worker_id": os.environ.get("RUNPOD_POD_ID", "local"),
        "gpu_name": _gpu_name(),
        "versions": _versions(),
    }
    if _first_job_pending:
        out["cold_start_s"] = _cold_start_s
    encoded_json_len = len(json.dumps(out, separators=(",", ":")).encode("utf-8"))
    if encoded_json_len > MAX_OUTPUT_B64:
        return {
            "error": "[output_too_large] batch result exceeds 7 MB base64",
            "gpu_seconds_used": round(max(0.001, time.perf_counter() - t0), 3),
            "items_completed": len(results),
            "worker_id": os.environ.get("RUNPOD_POD_ID", "local"),
        }
    if _first_job_pending:
        _first_job_pending = False
    print(
        "synth_batch count=%d chars=%d ref=%s dur=%.2fs gpu_s=%.2f json_b=%d"
        % (len(results), total_chars, bool(ref_input), total_dur, gpu_seconds_used, encoded_json_len)
    )
    return out


# Dummy-generation config shared by the `warm` op and the boot warmup.
#
# voxcpm's `_generate_with_prompt_cache` runs its decode loop as
#     while retry_badcase_times < retry_badcase_max_times: ...
# and `latent_pred` is only bound inside that loop, so despite its name
# `retry_badcase_max_times` is the total number of ATTEMPTS: 0 means zero
# generation steps and an UnboundLocalError at `audio_vae.decode(latent_pred)`.
# With retry_badcase=False the loop `break`s after the first attempt, so 1 gives
# exactly one real generation and no retries. Never set this below 1.
_WARM_GEN_KWARGS: dict = {
    "min_len": 2,
    "max_len": 16,
    "inference_timesteps": 10,
    "cfg_value": 2.0,
    "retry_badcase": False,
    "retry_badcase_max_times": 1,
    "retry_badcase_ratio_threshold": 6.0,
}


def _handle_warm(inp: dict) -> dict:
    """Warm worker model, optional voice prompt cache + CUDA graph pass, and hold window."""
    t_warm0 = time.perf_counter()
    tts_model = load_model()
    ref_input = inp.get("reference")
    use_pt = bool(inp.get("use_prompt_text"))
    prompt_text = inp.get("prompt_text") or ""
    try:
        hold_ms = max(0, min(2000, int(inp.get("warm_hold_ms") or 0)))
    except (TypeError, ValueError):
        hold_ms = 0

    warmed_cache = False
    if isinstance(ref_input, dict) and ref_input.get("b64"):
        prompt_cache = _resolve_prompt_cache(tts_model, ref_input, use_pt, prompt_text)
        if prompt_cache is not None:
            with torch.inference_mode():
                tts_model.tts_model.generate_with_prompt_cache(
                    target_text="မင်္ဂလာပါ။ ",
                    prompt_cache=prompt_cache,
                    seed=1,
                    **_WARM_GEN_KWARGS,
                )
            warmed_cache = True
            if torch.cuda.is_available():
                torch.cuda.empty_cache()

    if hold_ms > 0:
        rem_s = (hold_ms / 1000.0) - (time.perf_counter() - t_warm0)
        if rem_s > 0:
            time.sleep(rem_s)

    return {
        "ok": True,
        "warmed_prompt_cache": warmed_cache,
        "worker_id": os.environ.get("RUNPOD_POD_ID", "local"),
        "gpu_name": _gpu_name(),
        "versions": _versions(),
    }


def _warmup_startup(tts_model) -> None:
    """Compile and warm generate_with_prompt_cache at worker boot (outside job billing)."""
    import wave

    tmp_dir = tempfile.mkdtemp(prefix="vcp_boot_warm_")
    try:
        warm_wav = os.path.join(tmp_dir, "boot_warm.wav")
        sr = 16000
        n = int(0.25 * sr)
        pcm = (np.sin(np.linspace(0.0, 20.0, n)) * 6000.0).astype("<i2")
        with wave.open(warm_wav, "wb") as wf:
            wf.setnchannels(1)
            wf.setsampwidth(2)
            wf.setframerate(sr)
            wf.writeframes(pcm.tobytes())
        with torch.inference_mode():
            boot_cache = tts_model.tts_model.build_prompt_cache(
                prompt_text=None,
                prompt_wav_path=None,
                reference_wav_path=warm_wav,
            )
            tts_model.tts_model.generate_with_prompt_cache(
                target_text="မင်္ဂလာပါ။ ",
                prompt_cache=boot_cache,
                seed=1,
                **_WARM_GEN_KWARGS,
            )
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    finally:
        shutil.rmtree(tmp_dir, ignore_errors=True)


def handler(job):
    global _first_job_pending
    inp = job.get("input") or {}
    op = inp.get("op") or "synth"

    if op == "warm":
        try:
            return _handle_warm(inp)
        except Exception as exc:  # noqa: BLE001
            return _map_synth_exception(exc)

    if op == "synth_batch":
        return _handle_synth_batch(inp)

    if op != "synth":
        return {"error": f"[bad_input] unknown op: {op}"}

    text = inp.get("text") or ""
    if not text.strip():
        return {"error": "[empty] no text"}

    seed_raw = inp.get("seed")
    seed = int(seed_raw) if seed_raw is not None else None
    if seed is not None:
        torch.manual_seed(seed)

    ref_input = inp.get("reference")
    use_pt = bool(inp.get("use_prompt_text"))
    prompt_text = inp.get("prompt_text") or ""
    bypass_cache = bool(inp.get("_bypass_prompt_cache"))

    t0 = time.perf_counter()
    ref_tmp_dir: str | None = None
    try:
        tts_model = load_model()
        prompt_cache, ref_path, has_ref, ref_tmp_dir = _prepare_reference_inputs(
            tts_model, ref_input, use_pt, prompt_text, bypass_cache
        )
        sample_rate, wav = _generate_impl(
            text,
            inp.get("control_instruction") or "",
            ref_path,
            use_pt,
            prompt_text,
            inp.get("cfg_value") or 2.0,
            bool(inp.get("do_normalize", True)),
            bool(inp.get("denoise")),
            prompt_cache_override=prompt_cache,
            has_ref_override=has_ref,
            seed=seed,
            bypass_prompt_cache=bypass_cache,
        )
    except Exception as exc:  # noqa: BLE001 - typed error surface by design
        return _map_synth_exception(exc)
    finally:
        if ref_tmp_dir:
            _cleanup_reference_tmp(ref_tmp_dir)
    gpu_seconds_used = round(max(0.0, time.perf_counter() - t0), 2)

    audio_b64, samples, pcm16_sha256 = _encode_flac_b64(wav, sample_rate)
    if len(audio_b64) > MAX_OUTPUT_B64:
        return {
            "error": "[output_too_large] slice result exceeds 7 MB base64",
            "gpu_seconds_used": round(max(0.001, gpu_seconds_used or (time.perf_counter() - t0)), 3),
            "worker_id": os.environ.get("RUNPOD_POD_ID", "local"),
        }

    out = {
        "ok": True,
        "audio_b64": audio_b64,
        "format": "flac",
        "sample_rate": sample_rate,
        "samples": samples,
        "duration_s": round(samples / float(sample_rate), 2),
        "gpu_seconds_used": gpu_seconds_used,
        "pcm16_sha256": pcm16_sha256,
        "worker_id": os.environ.get("RUNPOD_POD_ID", "local"),
        "gpu_name": _gpu_name(),
        "versions": _versions(),
    }
    if _first_job_pending:
        out["cold_start_s"] = _cold_start_s
        _first_job_pending = False
    print(
        "synth chars=%d ref=%s dur=%.2fs gpu_s=%.2f"
        % (len(text), bool(inp.get("reference")), out["duration_s"], gpu_seconds_used)
    )
    return out


if __name__ == "__main__":
    # Load at process start (billed as worker init, not inside a job).
    # VoxCPM.__init__(optimize=True) runs one 10-patch warm-up pass internally;
    # _warmup_startup also warms build_prompt_cache + generate_with_prompt_cache.
    _boot_model = load_model()
    _warmup_startup(_boot_model)
    _cold_start_s = round(time.perf_counter() - _PROCESS_T0, 2)
    print(f"Worker ready. cold_start_s={_cold_start_s}")

    runpod.serverless.start({"handler": handler})
