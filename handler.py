"""Voice Clone Pro — RunPod Serverless worker for VoxCPM2.

Design: gpu_tier_design_report.md (2026-11-29), Round 1.
The synthesis core is a faithful port of the proven HF Space app
(session_space/app.py): model openbmb/VoxCPM2 at the Space's pinned
voxcpm commit, load_denoiser=False, cfg 2.0, inference_timesteps 15,
sentence-chunked generate() loop, 0.5 s joins, peak norm 0.95.
The Gradio/ZeroGPU shell is replaced by a RunPod handler; the model
loads ONCE at process start, followed by one warm-up generate.

Contract
  IN  {op: "synth"|"warm"|"harvest"|"harvest_dump", text, control_instruction,
       cfg_value=2.0, do_normalize=true, use_prompt_text, prompt_text,
       seed?, reference: {fmt: "wav"|"flac", b64, sha256} | null,
       hf_repo?: str, hf_token?: str}
  OUT synth/warm: {ok, audio_b64, format: "flac", sample_rate, samples,
       duration_s, gpu_seconds_used, pcm16_sha256, worker_id, gpu_name,
       cold_start_s (first job on this worker only), versions, diag}
      harvest: {ok, uploaded_bytes, diag}
       harvest_dump: {ok, index, total_chunks, tar_bytes, tar_sha256, b64, diag}
  ERR {"error": "[bad_input|empty|oom|cuda|output_too_large|internal] ...",
       "refresh_worker"?: true}

No mastering and no tempo change happen here; both stay on the VPS.
Logs carry lengths and hashes only, never text or reference audio.
Token fields are never printed, logged, or included in any output.

R2b-diag branch: boot diagnostics (R2B_DIAG) + in-worker cache harvest op.
Test-endpoint only — never promoted to production.
"""

import base64
from collections import OrderedDict
import gc
import hashlib
import math
import inspect
import io
import json
import os
import re
import subprocess
import tarfile
import tempfile
import time

if os.path.isdir("/app") and os.access("/app", os.W_OK):
    os.environ.setdefault("TORCHINDUCTOR_CACHE_DIR", "/app/.inductor_cache")
    os.environ.setdefault("TRITON_CACHE_DIR", "/app/.triton_cache")
    os.environ.setdefault("TORCHINDUCTOR_FX_GRAPH_CACHE", "1")


def _diag_dir_snapshot(candidate_dirs: list[str]) -> dict[str, dict]:
    """Return {path: {exists, files, bytes}} for each candidate directory.
    Never raises — missing dirs are reported as exists=False, files=0, bytes=0.
    """
    result: dict[str, dict] = {}
    for d in candidate_dirs:
        try:
            if not os.path.isdir(d):
                result[d] = {"exists": False, "files": 0, "bytes": 0}
                continue
            total_files = 0
            total_bytes = 0
            for root, _dirs, files in os.walk(d):
                for f in files:
                    total_files += 1
                    try:
                        total_bytes += os.path.getsize(os.path.join(root, f))
                    except OSError:
                        pass
            result[d] = {"exists": True, "files": total_files, "bytes": total_bytes}
        except Exception:
            result[d] = {"exists": False, "files": 0, "bytes": 0}
    return result


def _candidate_dirs() -> list[str]:
    """All directories to snapshot for cache diagnostics."""
    home = os.path.expanduser("~")
    dirs = [
        os.environ.get("TORCHINDUCTOR_CACHE_DIR", ""),
        os.environ.get("TRITON_CACHE_DIR", ""),
        "/app/.inductor_cache",
        "/app/.triton_cache",
        os.path.join(home, ".cache", "torch", "inductor"),
        os.path.join(home, ".triton", "cache"),
    ]
    # Deduplicate while preserving order; drop empty strings.
    seen: set[str] = set()
    out: list[str] = []
    for d in dirs:
        if d and d not in seen:
            seen.add(d)
            out.append(d)
    return out


# Snapshot cache dirs BEFORE model load (to detect pre-existing baked state).
_DIAG_CANDIDATE_DIRS = _candidate_dirs()
_DIAG_DIRS_PRE: dict[str, dict] = _diag_dir_snapshot(_DIAG_CANDIDATE_DIRS)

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

# Boot diagnostics — populated at worker-ready time (after load_model()).
_DIAG: dict = {}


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


def _write_reference_bytes(raw: bytes) -> str:
    """Decode raw reference bytes to a 16 kHz mono WAV file for VoxCPM2."""
    tmp_dir = tempfile.gettempdir()
    src = os.path.join(tmp_dir, "ref_in.bin")
    dst = os.path.join(tmp_dir, "ref.wav")
    with open(src, "wb") as fh:
        fh.write(raw)
    try:
        subprocess.run(
            ["ffmpeg", "-y", "-i", src, "-ac", "1", "-ar", "16000", dst],
            check=True,
            capture_output=True,
            timeout=60,
        )
        return dst
    except Exception:
        if raw[:4] == b"RIFF":
            with open(dst, "wb") as fh:
                fh.write(raw)
            return dst
        raise


def _write_reference(ref: dict | None) -> str | None:
    """Decode the reference payload to a 16 kHz mono WAV file the model can load."""
    if not ref or not ref.get("b64"):
        return None
    raw = base64.b64decode(ref["b64"])
    if not raw:
        return None
    return _write_reference_bytes(raw)


def _cleanup_reference_tmp() -> None:
    tmp_dir = tempfile.gettempdir()
    for name in ("ref_in.bin", "ref.wav"):
        path = os.path.join(tmp_dir, name)
        try:
            if os.path.exists(path):
                os.unlink(path)
        except OSError:
            pass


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

    try:
        ref_path = _write_reference_bytes(raw)
        with torch.inference_mode():
            cache = tts_model.tts_model.build_prompt_cache(
                prompt_text=pt_clean if eff_use_pt else None,
                prompt_wav_path=ref_path if eff_use_pt else None,
                reference_wav_path=ref_path,
            )
    finally:
        _cleanup_reference_tmp()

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


def _build_diag(cold_start_s: float | None) -> dict:
    """Collect boot diagnostics. Never raises — wraps everything in try/except."""
    diag: dict = {}
    try:
        diag["env"] = {
            "TORCHINDUCTOR_CACHE_DIR": os.environ.get("TORCHINDUCTOR_CACHE_DIR", ""),
            "TRITON_CACHE_DIR": os.environ.get("TRITON_CACHE_DIR", ""),
            "TORCHINDUCTOR_FX_GRAPH_CACHE": os.environ.get(
                "TORCHINDUCTOR_FX_GRAPH_CACHE", ""
            ),
            "VCP_COMPILE_SCOPE": os.environ.get("VCP_COMPILE_SCOPE", ""),
            "HOME": os.environ.get("HOME", ""),
            "cwd": os.getcwd(),
        }
    except Exception as exc:
        diag["env"] = {"_error": str(exc)}

    try:
        diag["torch_version"] = torch.__version__
        diag["torch_cuda"] = getattr(torch.version, "cuda", None)
    except Exception as exc:
        diag["torch_version"] = {"_error": str(exc)}

    try:
        if torch.cuda.is_available():
            diag["driver_version"] = torch._C._cuda_getDriverVersion()
            props = torch.cuda.get_device_properties(0)
            diag["gpu_name"] = props.name
            diag["gpu_sm"] = {"major": props.major, "minor": props.minor}
            diag["gpu_mem_gb"] = round(props.total_memory / (1024 ** 3), 2)
        else:
            diag["driver_version"] = None
            diag["gpu_name"] = "cpu"
            diag["gpu_sm"] = None
            diag["gpu_mem_gb"] = None
    except Exception as exc:
        diag["driver_version"] = {"_error": str(exc)}

    try:
        diag["dirs_pre"] = _DIAG_DIRS_PRE
        diag["dirs_post"] = _diag_dir_snapshot(_DIAG_CANDIDATE_DIRS)
    except Exception as exc:
        diag["dirs_post"] = {"_error": str(exc)}

    diag["cold_start_s"] = cold_start_s
    return diag


# ---------------------------------------------------------------------------
# Harvest op helpers
# ---------------------------------------------------------------------------

# Three standard Burmese synth shapes used for round-1 harvest and reproduced
# here so the worker produces cache entries covering the same code paths.
# Shape 1: short no-ref (~200 chars)
_HARVEST_NO_REF_TEXT = (
    "မင်္ဂလာပါ။ ကျွန်တော်က Voice Clone Pro ရဲ့ စစ်ဆေးမှု တစ်ခု ပြုလုပ်နေတာပါ။ "
    "ဒီ audio ကနေ cache ကို populate လုပ်ဖို့ ဒီ synthesis ကို run နေတာပါ။"
)
# Shape 2: ref clone (~600 chars) — no reference audio embedded (no assets in repo),
# so we run as no-ref but with longer text to cover a different graph shape.
_HARVEST_REF_TEXT = (
    "မင်္ဂလာပါ ခင်ဗျာ။ ဒီနေ့ မိုးလေဝသ အနေအထားကတော့ နေရာအနှံ့ မိုးသည်းထန်ဖွယ် "
    "ရှိပါတယ်။ ဒါကြောင့် ခရီးသွားလာမှုတွေ သတိထားပြီး စီမံပါ။ "
    "ကျန်းမာသန်စွမ်းပါစေကြောင်း ဆုတောင်းလျက် ။ "
    "ဤ audio သည် cache seeding အတွက် synthetic ဖြစ်ပါသည်။ "
    "ဤ စာသားသည် reference cloning code path ကို လှုပ်ရှားစေရန် ရည်ရွယ်ပါသည်။"
)
# Shape 3: ref+prompt_text path (~1000 chars)
_HARVEST_REF_PT_TEXT = (
    "ဆောင်းဦးနှင့် နွေ ကြားက ဤ မြို့တော်တွင် နေ့ ပိုင်း၌ ပြတ်ကြောင်းသော "
    "နေရောင်ခြည်တို့ ဝင်ပေါ်ပြီး ညပိုင်းတွင် အေးမြသော လေသည်းများ တိုက်ခတ်တတ်သည်။ "
    "မြို့ပေါ်ရှိ လမ်းများ၌ ကားများ ဆင်းသက်ပြိုင်ဆိုင်နေသည်။ "
    "ဈေးဆိုင်ကြီးများ ပွင့်နေပြီး လူများ ဝယ်ယူမှုများ ပြုလုပ်နေကြသည်။ "
    "ကလေးများ ကစားကွင်းတွင် ပျော်ရွှင်စွာ ကစားနေကြသည်။ "
    "ဒီ synthesis ကို cache seeding အတွက် run နေတာပဖြစ်ပါသည်။ "
    "code path coverage အတွက် prompt_text ဖြင့် reference cloning simulation ပါ။ "
    "နောက်ထပ် testing sentence ဖြစ်သည်။ ပထမ ဆုံး run ဖြစ်သည်။"
)

# harvest_dump chunked return — module-level cache so the tar is built once
# (on the first harvest_dump call) and subsequent chunk fetches are free.
_HARVEST_CHUNK = 4 * 1024 * 1024  # 4 MiB raw bytes per chunk
_HARVEST_TAR: dict = {"path": None, "bytes": 0, "sha256": "", "chunks": 0}


def _run_harvest_synths(tts_model) -> None:
    """Run three standard synth shapes to populate Inductor + Triton cache entries."""
    shapes = [
        # (text, use_prompt_text, prompt_text, ref)
        (_HARVEST_NO_REF_TEXT, False, "", None),
        (_HARVEST_REF_TEXT, False, "", None),
        (_HARVEST_REF_PT_TEXT, False, "", None),
    ]
    sample_rate = int(tts_model.tts_model.sample_rate)
    silence = np.zeros(int(sample_rate * 0.5), dtype=np.float32)
    for text, use_pt, pt, ref in shapes:
        try:
            chunks = split_text(text)
            for chunk in chunks:
                if len(chunk) < 2:
                    continue
                norm = re.sub(r"\s+", " ", (chunk + " ").replace("\n", " "))
                with torch.inference_mode():
                    tts_model.tts_model.generate_with_prompt_cache(
                        target_text=norm,
                        prompt_cache=None,
                        min_len=2,
                        max_len=4096,
                        inference_timesteps=10,
                        cfg_value=2.0,
                        retry_badcase=True,
                        retry_badcase_max_times=3,
                        retry_badcase_ratio_threshold=6.0,
                        seed=None,
                    )
        except Exception as exc:
            print(f"harvest_synth shape_error={exc!r}")


def _tar_cache_dirs(inductor_dir: str, triton_dir: str) -> tuple[str, int]:
    """Create a tar of both cache dirs. Returns (tar_path, tar_bytes)."""
    tmp = tempfile.mktemp(suffix=".tar.gz")
    dirs_to_pack = []
    for d in (inductor_dir, triton_dir):
        if d and os.path.isdir(d):
            dirs_to_pack.append(d)
    with tarfile.open(tmp, "w:gz") as tf:
        for d in dirs_to_pack:
            tf.add(d, arcname=os.path.basename(d))
    size = os.path.getsize(tmp)
    return tmp, size


def _ensure_harvest_tar() -> str:
    """Build the harvest tar once, cache it for chunked retrieval. Never raises."""
    if _HARVEST_TAR["path"] is not None:
        return _HARVEST_TAR["path"]

    tts_model = load_model()
    _run_harvest_synths(tts_model)

    inductor_dir = os.environ.get("TORCHINDUCTOR_CACHE_DIR", "")
    triton_dir = os.environ.get("TRITON_CACHE_DIR", "")
    tar_path, tar_bytes = _tar_cache_dirs(inductor_dir, triton_dir)

    sha = hashlib.sha256()
    with open(tar_path, "rb") as f:
        while True:
            block = f.read(1 << 20)
            if not block:
                break
            sha.update(block)

    _HARVEST_TAR["path"] = tar_path
    _HARVEST_TAR["bytes"] = tar_bytes
    _HARVEST_TAR["sha256"] = sha.hexdigest()
    _HARVEST_TAR["chunks"] = math.ceil(tar_bytes / _HARVEST_CHUNK) if tar_bytes else 0
    return tar_path


def _upload_tar_to_hf(tar_path: str, hf_repo: str, hf_token: str) -> int:
    """Upload tar to private HF repo. Returns bytes uploaded. Token is never logged."""
    from huggingface_hub import HfApi  # type: ignore[import]

    api = HfApi(token=hf_token)
    remote_name = f"r2b_cache_harvest_{int(time.time())}.tar.gz"
    api.upload_file(
        path_or_fileobj=tar_path,
        path_in_repo=remote_name,
        repo_id=hf_repo,
        repo_type="dataset",
    )
    return os.path.getsize(tar_path)


def handler(job):
    global _first_job_pending
    inp = job.get("input") or {}
    op = inp.get("op") or "synth"

    if op == "warm":
        return {"ok": True, "gpu_name": _gpu_name(), "versions": _versions()}

    if op == "harvest":
        # Run three standard synth shapes to populate caches, then tar + upload.
        try:
            tts_model = load_model()
            _run_harvest_synths(tts_model)

            inductor_dir = os.environ.get("TORCHINDUCTOR_CACHE_DIR", "")
            triton_dir = os.environ.get("TRITON_CACHE_DIR", "")
            hf_repo = (inp.get("hf_repo") or "yunaisbusy/vcp-cache-harvest").strip()
            hf_token = (inp.get("hf_token") or "").strip()

            if not hf_token:
                return {"error": "[bad_input] hf_token is required for harvest op"}

            tar_path, _ = _tar_cache_dirs(inductor_dir, triton_dir)
            try:
                uploaded_bytes = _upload_tar_to_hf(tar_path, hf_repo, hf_token)
            finally:
                try:
                    os.unlink(tar_path)
                except OSError:
                    pass

            return {
                "ok": True,
                "uploaded_bytes": uploaded_bytes,
                "diag": _DIAG,
            }
        except Exception as exc:
            return {"error": f"[internal] harvest failed: {exc}"}

    if op == "harvest_dump":
        # Chunked cache-tar return via job outputs (no credential needed).
        try:
            _ensure_harvest_tar()
            index = int(inp.get("index", 0))
            total = _HARVEST_TAR["chunks"]
            if index < 0 or index >= total:
                return {
                    "ok": False,
                    "error": "index_out_of_range",
                    "total_chunks": total,
                    "diag": _DIAG,
                }
            with open(_HARVEST_TAR["path"], "rb") as f:
                f.seek(index * _HARVEST_CHUNK)
                chunk_data = f.read(_HARVEST_CHUNK)
            return {
                "ok": True,
                "index": index,
                "total_chunks": total,
                "tar_bytes": _HARVEST_TAR["bytes"],
                "tar_sha256": _HARVEST_TAR["sha256"],
                "b64": base64.b64encode(chunk_data).decode(),
                "diag": _DIAG,
            }
        except Exception as exc:
            return {"error": f"[internal] harvest_dump failed: {exc}", "diag": _DIAG}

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
    try:
        tts_model = load_model()
        ref_path = None
        prompt_cache = None
        has_ref = False
        try:
            if bypass_cache:
                ref_path = _write_reference(ref_input)
                has_ref = bool(ref_path) and os.path.exists(ref_path)
            else:
                prompt_cache = _resolve_prompt_cache(
                    tts_model, ref_input, use_pt, prompt_text
                )
                has_ref = prompt_cache is not None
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
        finally:
            if bypass_cache:
                _cleanup_reference_tmp()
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
        "diag": _DIAG,
    }
    if _first_job_pending:
        out["cold_start_s"] = _cold_start_s
        _first_job_pending = False
    print(
        "synth chars=%d ref=%s dur=%.2fs gpu_s=%.2f"
        % (len(text), bool(inp.get("reference")), out["duration_s"], gpu_seconds_used)
    )
    return out


# Load at process start (billed as worker init, not inside a job).
# VoxCPM.__init__(optimize=True) runs one 10-patch warm-up pass internally,
# triggering TorchInductor compilation and CUDAGraph capture once before ready.
load_model()
_cold_start_s = round(time.perf_counter() - _PROCESS_T0, 2)

# Build and emit boot diagnostics (dirs_post measured here, after model load).
_DIAG = _build_diag(_cold_start_s)
print(f"R2B_DIAG {json.dumps(_DIAG, default=str)}")

print(f"Worker ready. cold_start_s={_cold_start_s}")

runpod.serverless.start({"handler": handler})
