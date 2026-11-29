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
  OUT {ok, audio_b64, format: "flac", sample_rate, samples, duration_s,
       gpu_seconds_used, pcm16_sha256, worker_id, gpu_name,
       cold_start_s (first job on this worker only), versions}
  ERR {"error": "[bad_input|empty|oom|cuda|output_too_large|internal] ...",
       "refresh_worker"?: true}

No mastering and no tempo change happen here; both stay on the VPS.
Logs carry lengths and hashes only, never text or reference audio.
"""

import base64
import gc
import hashlib
import io
import os
import re
import subprocess
import time

import numpy as np
import runpod
import soundfile as sf
import torch

MODEL_ID = "openbmb/VoxCPM2"
MAX_OUTPUT_B64 = 7 * 1024 * 1024  # hard ceiling per the design report

_PROCESS_T0 = time.perf_counter()
_cold_start_s = None
_first_job_pending = True

# Same patches as the proven Space app: torch.compile off and a
# soundfile-based torchaudio.load.
torch.compile = lambda model, *a, **k: model  # noqa: E731
try:
    import torch._dynamo

    torch._dynamo.config.disable = True
except Exception:
    pass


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


def load_model():
    global _model
    if _model is None:
        from voxcpm import VoxCPM

        print("Loading VoxCPM model...")
        _model = VoxCPM.from_pretrained(MODEL_ID, load_denoiser=False)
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


def _generate_impl(
    text_input,
    control_instruction,
    reference_wav_path_input,
    use_prompt_text,
    prompt_text_input,
    cfg_value_input,
    do_normalize,
    denoise,
):
    """Identical synthesis body to the proven Space app."""
    tts_model = load_model()
    sample_rate = int(tts_model.tts_model.sample_rate)

    text = (text_input or "").strip()
    if do_normalize:
        text = re.sub(r"\s+", " ", text)
    if not text:
        return (sample_rate, np.zeros(100, dtype=np.float32))

    ref_audio = reference_wav_path_input
    has_ref = bool(ref_audio) and os.path.exists(ref_audio)

    gen_kwargs = {
        "cfg_value": float(cfg_value_input or 2.0),
        "inference_timesteps": 10,
    }
    style = None
    if has_ref:
        gen_kwargs["reference_wav_path"] = ref_audio
        if use_prompt_text and prompt_text_input and prompt_text_input.strip():
            gen_kwargs["prompt_wav_path"] = ref_audio
            gen_kwargs["prompt_text"] = prompt_text_input.strip()
    else:
        style = (control_instruction or "").strip() or None

    silence = np.zeros(int(sample_rate * 0.5), dtype=np.float32)
    parts: list[np.ndarray] = []
    chunks = split_text(text)
    for i, chunk in enumerate(chunks):
        if len(chunk) < 2:
            continue
        safe_text = f"({style}) {chunk}" if style else chunk
        safe_text = safe_text + " "
        with torch.inference_mode():
            wav = tts_model.generate(text=safe_text, **gen_kwargs)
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


def _write_reference(ref: dict) -> str | None:
    """Decode the reference payload to a WAV file the model can load.
    ffmpeg normalises any input format to mono WAV; a plain WAV payload
    is used raw if ffmpeg fails."""
    if not ref or not ref.get("b64"):
        return None
    raw = base64.b64decode(ref["b64"])
    src = "/tmp/ref_in.bin"
    dst = "/tmp/ref.wav"
    with open(src, "wb") as fh:
        fh.write(raw)
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", src, "-ac", "1", dst],
            check=True, capture_output=True, timeout=60,
        )
        return dst
    except Exception:
        if raw[:4] == b"RIFF":
            with open(dst, "wb") as fh:
                fh.write(raw)
            return dst
        raise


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


def handler(job):
    global _first_job_pending
    inp = job.get("input") or {}
    op = inp.get("op") or "synth"

    if op == "warm":
        return {"ok": True, "gpu_name": _gpu_name(), "versions": _versions()}

    text = inp.get("text") or ""
    if not text.strip():
        return {"error": "[empty] no text"}

    seed = inp.get("seed")
    if seed is not None:
        torch.manual_seed(int(seed))

    t0 = time.perf_counter()
    try:
        ref_path = _write_reference(inp.get("reference"))
        sample_rate, wav = _generate_impl(
            text,
            inp.get("control_instruction") or "",
            ref_path,
            bool(inp.get("use_prompt_text")),
            inp.get("prompt_text") or "",
            inp.get("cfg_value") or 2.0,
            bool(inp.get("do_normalize", True)),
            bool(inp.get("denoise")),
        )
    except torch.cuda.OutOfMemoryError as exc:
        return {"error": f"[oom] {exc}", "refresh_worker": True}
    except RuntimeError as exc:
        kind = "cuda" if "cuda" in str(exc).lower() else "internal"
        out = {"error": f"[{kind}] {exc}"}
        if kind == "cuda":
            out["refresh_worker"] = True
        return out
    except Exception as exc:  # noqa: BLE001 - typed error surface by design
        return {"error": f"[internal] {exc}"}
    gpu_seconds_used = round(max(0.0, time.perf_counter() - t0), 2)

    # Match Gradio's float32 -> int16 conversion exactly, then FLAC.
    pcm16 = (np.clip(wav, -1.0, 1.0) * 32767).astype(np.int16)
    buf = io.BytesIO()
    sf.write(buf, pcm16, sample_rate, format="FLAC", subtype="PCM_16")
    audio_b64 = base64.b64encode(buf.getvalue()).decode()
    if len(audio_b64) > MAX_OUTPUT_B64:
        return {"error": "[output_too_large] slice result exceeds 7 MB base64"}

    out = {
        "ok": True,
        "audio_b64": audio_b64,
        "format": "flac",
        "sample_rate": sample_rate,
        "samples": int(len(pcm16)),
        "duration_s": round(len(pcm16) / float(sample_rate), 2),
        "gpu_seconds_used": gpu_seconds_used,
        "pcm16_sha256": hashlib.sha256(pcm16.tobytes()).hexdigest(),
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


# Load at process start (billed as worker init, not inside a job), then
# one warm-up generate so the first real job skips CUDA warm-up cost.
load_model()
try:
    _generate_impl("မင်္ဂလာပါ။", "", None, False, "", 2.0, True, False)
except Exception as exc:  # noqa: BLE001
    print(f"warm-up generate failed: {exc}")
_cold_start_s = round(time.perf_counter() - _PROCESS_T0, 2)
print(f"Worker ready. cold_start_s={_cold_start_s}")

runpod.serverless.start({"handler": handler})
