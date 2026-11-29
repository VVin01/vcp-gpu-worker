#!/usr/bin/env python3
"""VoxCPM2 RTF Round R3 — Blind A/B & Objective Metrics Harness (Consult Q2.3 / Brief §4).

Generates the Q2.3 Burmese evaluation corpus across a baseline vs candidate image
pair on a RunPod Serverless test endpoint, computes objective prosody/spectral/speaker
metrics reusing the main repo's `clone_prosody.py`, masters all blind-test audio pairs
identically via `master_voxcpm_audio`, writes `pair_N_A.wav` / `pair_N_B.wav`, and seals
the randomized key in `manifest_key.json` WITHOUT printing or logging the key.

Corpus (Consult Q2.3 / Brief §4.2):
  - 3 voices: flagship `komin`, curated female persona (`mahnin` default), and custom
    upload `upload_963117_nyihlaingbwar.mp3` (10 s steady slice).
  - Per voice: 2 full ~1,050-char session slices from `test_corpus_2946.txt` +
    2 short Burmese tonal/aspirated stress sentences, matched across arms at seeds
    42, 43, 44.
  - Plus 1 stitched 3-slice job per arm passed through identical boundary pauses and
    studio mastering (`master_voxcpm_audio`).

Gates (Brief §4.3 — evidence beside the owner's blind ear test, never a replacement):
  - Matched-seed duration ratio within [0.96, 1.04]
  - Per-sentence syllable-rate IQR not wider than baseline (N=15)
  - |ΔF0 median| <= 0.5 semitones
  - Voiced spectral tilt |Δ| <= 1.0 dB
  - Speaker-embedding cosine mean drop < 0.015 (also reports worst-sentence min)

Usage (single test endpoint with automatic template image switch):
  python scripts/rtf_ab_harness.py \\
    --endpoint <TEST_ENDPOINT_ID> \\
    --baseline-image ghcr.io/vvin01/vcp-gpu-worker:sha-<r2_sha> \\
    --candidate-image ghcr.io/vvin01/vcp-gpu-worker:sha-<r3_sha> \\
    --out-dir storage/rtf_ab_r3

Usage (manual image swap on a single test endpoint):
  python scripts/rtf_ab_harness.py --endpoint <ID> --baseline-image <IMG15> --only-arm baseline --out-dir storage/rtf_ab_r3
  # (Hammock updates test endpoint image to <IMG10>)
  python scripts/rtf_ab_harness.py --endpoint <ID> --candidate-image <IMG10> --only-arm candidate --out-dir storage/rtf_ab_r3
  python scripts/rtf_ab_harness.py --only-arm evaluate --out-dir storage/rtf_ab_r3
"""
from __future__ import annotations

import argparse
import hashlib
import json
import math
import os
import random
import re
import shutil
import statistics
import subprocess
import sys
import tempfile
import time
import wave
from dataclasses import asdict, dataclass
from pathlib import Path
from typing import Any, Callable, Sequence

import numpy as np

RUNPOD_REST_BASE = "https://rest.runpod.io/v1"

STRESS_SENTENCES: dict[str, str] = {
    "stress_tonal": (
        "ကားသမားက ကမ်းနားလမ်းမှာ ကတ်ပြားနဲ့ ခက်ခက်ခဲခဲ ကပ်ရပ်လိုက်ပါတယ်။ "
        "အောက်မြစ်သံ၊ ဝစ္စပေါက်သံနဲ့ သတ်ပုံအဆုံးသတ်တွေ ပီသရဲ့လား စမ်းသပ်ကြည့်ပါ။"
    ),
    "stress_aspirated": (
        "ဆရာမက စာသင်ခန်းထဲမှာ ထမင်းဗူးနဲ့ တူကို သေသေချာချာ ဖုံးအုပ်ထားပြီး "
        "ပန်းသီးတစ်လုံး ပေးလိုက်ပါတယ်။"
    ),
}


def _resolve_vcp_repo(explicit: str = "") -> Path:
    candidates = []
    if explicit:
        candidates.append(Path(explicit))
    env_p = os.environ.get("VCP_REPO_ROOT", "").strip()
    if env_p:
        candidates.append(Path(env_p))
    here = Path(__file__).resolve()
    candidates.append(here.parents[2] / "voice-clone-pro-official")
    for cand in candidates:
        if (cand / "app" / "services" / "clone_prosody.py").is_file():
            return cand.resolve()
    raise FileNotFoundError(
        "Could not locate voice-clone-pro-official repo; pass --vcp-repo <path>."
    )


def split_handler_sentences(text: str) -> list[str]:
    """Mirror handler.py split_text() so slice sentences match 0.5 s join boundaries."""
    clean = re.sub(r"\[.*?\]", "", text or "")
    clean = re.sub(r"\(.*?\)", "", clean)
    smart = (
        clean.replace("။", "။\n")
        .replace(".", ".\n")
        .replace("?", "?\n")
        .replace("!", "!\n")
    )
    return [t.strip() for t in smart.split("\n") if len(t.strip()) >= 2]


def read_wav_pcm16(path: Path) -> tuple[int, np.ndarray]:
    with wave.open(str(path), "rb") as wf:
        sr = wf.getframerate()
        ch = wf.getnchannels()
        sw = wf.getsampwidth()
        raw = wf.readframes(wf.getnframes())
    if sw != 2:
        raise ValueError(f"Expected 16-bit PCM WAV at {path}, got sampwidth={sw}")
    arr = np.frombuffer(raw, dtype="<i2")
    if ch > 1:
        arr = arr.reshape(-1, ch).mean(axis=1).astype("<i2")
    return sr, arr


def write_wav_pcm16(path: Path, samples_i16: np.ndarray, sr: int) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    with wave.open(str(path), "wb") as wf:
        wf.setnchannels(1)
        wf.setsampwidth(2)
        wf.setframerate(int(sr))
        wf.writeframes(np.asarray(samples_i16, dtype="<i2").tobytes())


def decode_any_audio_to_pcm16_wav(src: Path, dst: Path, sr: int = 48000) -> Path:
    """Decode WAV/MP3/FLAC reference to mono 16-bit WAV so speaker embedding always works."""
    dst.parent.mkdir(parents=True, exist_ok=True)
    ff = shutil.which("ffmpeg")
    if not ff:
        if src.suffix.lower() == ".wav":
            shutil.copy2(src, dst)
            return dst
        raise RuntimeError("ffmpeg is required to decode non-WAV reference audio")
    proc = subprocess.run(
        [
            ff,
            "-v",
            "error",
            "-y",
            "-i",
            str(src),
            "-ac",
            "1",
            "-ar",
            str(int(sr)),
            "-acodec",
            "pcm_s16le",
            str(dst),
        ],
        capture_output=True,
        check=False,
    )
    if proc.returncode != 0 or not dst.is_file():
        raise RuntimeError(f"ffmpeg failed decoding reference {src.name}")
    return dst


def split_wav_on_half_second_joins(
    samples_i16: np.ndarray,
    sr: int,
    *,
    join_sec: float = 0.5,
    zero_thresh_i16: int = 3,
) -> list[np.ndarray]:
    """Recover individual sentence waveforms from handler.py's exact 0.5 s zero joins."""
    min_run = int(sr * (join_sec * 0.90))
    if samples_i16.size <= min_run:
        return [samples_i16] if samples_i16.size > 0 else []

    silent = np.abs(samples_i16.astype(np.int32)) <= zero_thresh_i16
    padded = np.concatenate(([False], silent, [False]))
    diffs = np.diff(padded.astype(np.int8))
    starts = np.where(diffs == 1)[0]
    ends = np.where(diffs == -1)[0]

    join_spans: list[tuple[int, int]] = []
    for s_idx, e_idx in zip(starts, ends):
        if (e_idx - s_idx) >= min_run and s_idx > 0 and e_idx < samples_i16.size:
            join_spans.append((int(s_idx), int(e_idx)))

    if not join_spans:
        return [samples_i16]

    segments: list[np.ndarray] = []
    cursor = 0
    for s_idx, e_idx in join_spans:
        seg = samples_i16[cursor:s_idx]
        if seg.size >= int(sr * 0.08):
            segments.append(seg)
        cursor = e_idx
    tail = samples_i16[cursor:]
    if tail.size >= int(sr * 0.08):
        segments.append(tail)
    return segments or [samples_i16]


_RESEMBLYZER_ENC: Any = False


def compute_speaker_embedding(samples_i16: np.ndarray, sr: int) -> tuple[np.ndarray, str]:
    """Return (unit-norm speaker embedding, backend_name).

    Uses Resemblyzer GE2E speaker encoder if installed; otherwise computes a
    deterministic 48-D voiced log-mel + DCT-II MFCC mean/std speaker-timbre vector.
    """
    global _RESEMBLYZER_ENC
    x = samples_i16.astype(np.float32) / 32768.0
    if _RESEMBLYZER_ENC is False:
        try:
            from resemblyzer import VoiceEncoder, preprocess_wav  # type: ignore

            _RESEMBLYZER_ENC = (VoiceEncoder("cpu"), preprocess_wav)
        except Exception:
            _RESEMBLYZER_ENC = None

    if _RESEMBLYZER_ENC is not None:
        encoder, preproc = _RESEMBLYZER_ENC
        wav_16k = preproc(x, source_sr=sr)
        if wav_16k.size >= 1600:
            emb = np.asarray(encoder.embed_utterance(wav_16k), dtype=np.float32)
            norm = float(np.linalg.norm(emb))
            return (emb / norm if norm > 1e-8 else emb), "resemblyzer_ge2e"

    n_mels = 32
    n_mfcc = 24
    if x.size < 1024:
        return np.zeros(n_mfcc * 2, dtype=np.float32), "voiced_mfcc48"
    win = int(round(0.025 * sr))
    hop = int(round(0.010 * sr))
    n_fft = 1 << int(math.ceil(math.log2(max(512, win))))
    n_frames = max(1, (x.size - win) // hop + 1)
    window = np.hanning(win).astype(np.float32)
    frames = np.zeros((n_frames, win), dtype=np.float32)
    for i in range(n_frames):
        chunk = x[i * hop : i * hop + win]
        frames[i, : chunk.size] = chunk * window[: chunk.size]

    rms = np.sqrt(np.mean(frames**2, axis=1) + 1e-12)
    voiced = rms > max(1e-4, float(np.percentile(rms, 30)) * 0.5)
    if np.any(voiced):
        frames = frames[voiced]

    power = np.abs(np.fft.rfft(frames, n=n_fft, axis=1)) ** 2
    freqs = np.fft.rfftfreq(n_fft, d=1.0 / float(sr))
    edges = np.geomspace(80.0, min(8000.0, sr * 0.45), n_mels + 2)
    mel_energies = np.zeros((frames.shape[0], n_mels), dtype=np.float32)
    for m in range(n_mels):
        f_lo, f_mid, f_hi = edges[m], edges[m + 1], edges[m + 2]
        up = (freqs - f_lo) / max(1e-6, f_mid - f_lo)
        down = (f_hi - freqs) / max(1e-6, f_hi - f_mid)
        tri = np.maximum(0.0, np.minimum(up, down)).astype(np.float32)
        denom = float(np.sum(tri))
        if denom > 0:
            mel_energies[:, m] = (power @ tri) / denom

    log_mel = np.log(mel_energies + 1e-8)
    k_idx = np.arange(n_mfcc, dtype=np.float32)[:, None]
    n_idx = np.arange(n_mels, dtype=np.float32)[None, :]
    dct_basis = np.cos(math.pi / float(n_mels) * (n_idx + 0.5) * k_idx)
    mfcc = log_mel @ dct_basis.T
    feat = np.concatenate([np.mean(mfcc, axis=0), np.std(mfcc, axis=0)], axis=0).astype(
        np.float32
    )
    norm = float(np.linalg.norm(feat))
    return (feat / norm if norm > 1e-8 else feat), "voiced_mfcc48"


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    na = float(np.linalg.norm(a))
    nb = float(np.linalg.norm(b))
    if na <= 1e-8 or nb <= 1e-8:
        return 0.0
    return float(np.dot(a, b) / (na * nb))


def interquartile_range(values: Sequence[float]) -> float:
    vals = sorted(float(v) for v in values if v > 0)
    if len(vals) < 2:
        return 0.0
    if len(vals) < 4:
        return round(vals[-1] - vals[0], 4)
    q = statistics.quantiles(vals, n=4, method="inclusive")
    return round(float(q[2] - q[0]), 4)


@dataclass
class ClipAnalysis:
    voice: str
    item_id: str
    seed: int | None
    duration_s: float
    execution_s: float
    gpu_seconds_used: float
    rtf_gpu: float
    f0_median_hz: float
    syllable_rate: float
    sentence_syl_rate_iqr: float
    voiced_tilt_db: float
    speaker_cosine_mean: float
    speaker_cosine_min: float
    sentence_count: int
    embedding_backend: str
    pcm16_sha256: str


def analyze_raw_clip(
    raw_wav: Path,
    text: str,
    ref_embedding: np.ndarray,
    *,
    voice: str,
    item_id: str,
    seed: int | None,
    execution_s: float,
    gpu_seconds_used: float,
    cp_mod: Any,
) -> ClipAnalysis:
    sr, arr = read_wav_pcm16(raw_wav)
    duration_s = round(arr.size / float(sr), 4) if sr > 0 else 0.0
    full_an = cp_mod.analyze_chunk_prosody(raw_wav, text=text)

    sentences = split_handler_sentences(text)
    seg_arrays = split_wav_on_half_second_joins(arr, sr)
    sent_rates: list[float] = []
    sent_cosines: list[float] = []
    backend_name = "voiced_mfcc48"

    with tempfile.TemporaryDirectory(prefix="vcp_sent_an_") as tmp_s:
        tmp_dir = Path(tmp_s)
        paired_count = max(1, len(seg_arrays))
        for idx, seg in enumerate(seg_arrays):
            seg_emb, backend_name = compute_speaker_embedding(seg, sr)
            sent_cosines.append(cosine_sim(ref_embedding, seg_emb))
            if idx < len(sentences) and len(seg_arrays) == len(sentences):
                seg_p = tmp_dir / f"s_{idx:02d}.wav"
                write_wav_pcm16(seg_p, seg, sr)
                s_an = cp_mod.analyze_chunk_prosody(seg_p, text=sentences[idx])
                if s_an.stats.syllable_rate > 0:
                    sent_rates.append(float(s_an.stats.syllable_rate))

    if not sent_cosines:
        full_emb, backend_name = compute_speaker_embedding(arr, sr)
        sent_cosines = [cosine_sim(ref_embedding, full_emb)]

    iqr_val = interquartile_range(sent_rates)
    rtf_gpu = round(gpu_seconds_used / duration_s, 4) if duration_s > 0 else 0.0
    return ClipAnalysis(
        voice=voice,
        item_id=item_id,
        seed=seed,
        duration_s=duration_s,
        execution_s=round(execution_s, 3),
        gpu_seconds_used=round(gpu_seconds_used, 3),
        rtf_gpu=rtf_gpu,
        f0_median_hz=round(float(full_an.stats.f0_median_hz), 3),
        syllable_rate=round(float(full_an.stats.syllable_rate), 3),
        sentence_syl_rate_iqr=iqr_val,
        voiced_tilt_db=round(float(full_an.voiced_tilt_db), 3),
        speaker_cosine_mean=round(float(statistics.mean(sent_cosines)), 5),
        speaker_cosine_min=round(float(min(sent_cosines)), 5),
        sentence_count=paired_count,
        embedding_backend=backend_name,
        pcm16_sha256=hashlib.sha256(arr.tobytes()).hexdigest(),
    )


def evaluate_ab_metrics(
    baseline_clips: Sequence[ClipAnalysis],
    candidate_clips: Sequence[ClipAnalysis],
    *,
    semitone_fn: Callable[[float, float], float],
) -> dict[str, Any]:
    """Compare matched (voice, item_id, seed) baseline vs candidate clips against §4.3 gates."""
    base_map = {(c.voice, c.item_id, c.seed): c for c in baseline_clips}
    cand_map = {(c.voice, c.item_id, c.seed): c for c in candidate_clips}
    common_keys = sorted(
        set(base_map.keys()) & set(cand_map.keys()),
        key=lambda k: (k[0], k[1], -1 if k[2] is None else k[2]),
    )
    if not common_keys:
        raise ValueError("No matching (voice, item_id, seed) clips between baseline and candidate")

    pair_rows: list[dict[str, Any]] = []
    dur_ratios: list[float] = []
    f0_deltas_st: list[float] = []
    tilt_deltas_db: list[float] = []
    base_slice_iqrs: list[float] = []
    cand_slice_iqrs: list[float] = []
    base_cos_means: list[float] = []
    cand_cos_means: list[float] = []
    base_cos_mins: list[float] = []
    cand_cos_mins: list[float] = []

    for key in common_keys:
        b = base_map[key]
        c = cand_map[key]
        d_ratio = (c.duration_s / b.duration_s) if b.duration_s > 0 else 0.0
        df0_st = (
            abs(float(semitone_fn(c.f0_median_hz, b.f0_median_hz)))
            if (b.f0_median_hz > 0 and c.f0_median_hz > 0)
            else 0.0
        )
        dtilt_db = abs(c.voiced_tilt_db - b.voiced_tilt_db)
        cos_drop = b.speaker_cosine_mean - c.speaker_cosine_mean

        if key[2] is not None:
            dur_ratios.append(d_ratio)
        f0_deltas_st.append(df0_st)
        tilt_deltas_db.append(dtilt_db)
        base_cos_means.append(b.speaker_cosine_mean)
        cand_cos_means.append(c.speaker_cosine_mean)
        base_cos_mins.append(b.speaker_cosine_min)
        cand_cos_mins.append(c.speaker_cosine_min)
        if b.item_id.startswith("slice_"):
            base_slice_iqrs.append(b.sentence_syl_rate_iqr)
            cand_slice_iqrs.append(c.sentence_syl_rate_iqr)

        pair_rows.append(
            {
                "voice": b.voice,
                "item_id": b.item_id,
                "seed": b.seed,
                "duration_ratio": round(d_ratio, 4),
                "abs_delta_f0_st": round(df0_st, 4),
                "abs_delta_tilt_db": round(dtilt_db, 4),
                "base_syl_iqr": b.sentence_syl_rate_iqr,
                "cand_syl_iqr": c.sentence_syl_rate_iqr,
                "base_speaker_cosine_mean": b.speaker_cosine_mean,
                "cand_speaker_cosine_mean": c.speaker_cosine_mean,
                "speaker_cosine_drop": round(cos_drop, 5),
                "base_speaker_cosine_min": b.speaker_cosine_min,
                "cand_speaker_cosine_min": c.speaker_cosine_min,
                "base_rtf_gpu": b.rtf_gpu,
                "cand_rtf_gpu": c.rtf_gpu,
            }
        )

    mean_dur_ratio = statistics.mean(dur_ratios) if dur_ratios else 1.0
    dur_gate = bool(
        all(0.96 <= r <= 1.04 for r in dur_ratios) and (0.96 <= mean_dur_ratio <= 1.04)
    )
    base_iqr_mean = statistics.mean(base_slice_iqrs) if base_slice_iqrs else 0.0
    cand_iqr_mean = statistics.mean(cand_slice_iqrs) if cand_slice_iqrs else 0.0
    iqr_gate = bool(cand_iqr_mean <= base_iqr_mean + 1e-3)
    max_df0 = max(f0_deltas_st) if f0_deltas_st else 0.0
    mean_df0 = statistics.mean(f0_deltas_st) if f0_deltas_st else 0.0
    f0_gate = bool(mean_df0 <= 0.5 and max_df0 <= 0.5)
    max_dtilt = max(tilt_deltas_db) if tilt_deltas_db else 0.0
    mean_dtilt = statistics.mean(tilt_deltas_db) if tilt_deltas_db else 0.0
    tilt_gate = bool(mean_dtilt <= 1.0 and max_dtilt <= 1.0)

    overall_base_cos = statistics.mean(base_cos_means)
    overall_cand_cos = statistics.mean(cand_cos_means)
    overall_cos_drop = overall_base_cos - overall_cand_cos
    cosine_gate = bool(overall_cos_drop < 0.015)

    base_audio_sum = sum(base_map[k].duration_s for k in common_keys)
    cand_audio_sum = sum(cand_map[k].duration_s for k in common_keys)
    base_gpu_sum = sum(base_map[k].gpu_seconds_used for k in common_keys)
    cand_gpu_sum = sum(cand_map[k].gpu_seconds_used for k in common_keys)
    base_exec_sum = sum(base_map[k].execution_s for k in common_keys)
    cand_exec_sum = sum(cand_map[k].execution_s for k in common_keys)

    return {
        "all_objective_gates_green": bool(
            dur_gate and iqr_gate and f0_gate and tilt_gate and cosine_gate
        ),
        "ear_verdict_required": True,
        "gates": {
            "duration_ratio_in_0_96_to_1_04": dur_gate,
            "syllable_rate_iqr_not_wider": iqr_gate,
            "abs_delta_f0_median_le_0_5_st": f0_gate,
            "abs_delta_spectral_tilt_le_1_0_db": tilt_gate,
            "speaker_cosine_mean_drop_lt_0_015": cosine_gate,
        },
        "summary": {
            "matched_pairs": len(common_keys),
            "duration_ratio_mean": round(mean_dur_ratio, 4),
            "duration_ratio_min": round(min(dur_ratios), 4) if dur_ratios else 1.0,
            "duration_ratio_max": round(max(dur_ratios), 4) if dur_ratios else 1.0,
            "slice_syllable_rate_iqr_baseline_mean": round(base_iqr_mean, 4),
            "slice_syllable_rate_iqr_candidate_mean": round(cand_iqr_mean, 4),
            "abs_delta_f0_st_mean": round(mean_df0, 4),
            "abs_delta_f0_st_max": round(max_df0, 4),
            "abs_delta_tilt_db_mean": round(mean_dtilt, 4),
            "abs_delta_tilt_db_max": round(max_dtilt, 4),
            "speaker_cosine_baseline_mean": round(overall_base_cos, 5),
            "speaker_cosine_candidate_mean": round(overall_cand_cos, 5),
            "speaker_cosine_mean_drop": round(overall_cos_drop, 5),
            "speaker_cosine_baseline_worst_sentence_min": round(min(base_cos_mins), 5),
            "speaker_cosine_candidate_worst_sentence_min": round(min(cand_cos_mins), 5),
            "baseline_rtf_gpu_overall": (
                round(base_gpu_sum / base_audio_sum, 4) if base_audio_sum > 0 else 0.0
            ),
            "candidate_rtf_gpu_overall": (
                round(cand_gpu_sum / cand_audio_sum, 4) if cand_audio_sum > 0 else 0.0
            ),
            "baseline_rtf_execution_overall": (
                round(base_exec_sum / base_audio_sum, 4) if base_audio_sum > 0 else 0.0
            ),
            "candidate_rtf_execution_overall": (
                round(cand_exec_sum / cand_audio_sum, 4) if cand_audio_sum > 0 else 0.0
            ),
        },
        "pairs": pair_rows,
    }


def export_sealed_blind_pairs(
    blind_specs: Sequence[tuple[str, Path, Path]],
    out_dir: Path,
    *,
    rng_seed: int = 20261130,
) -> int:
    """Write pair_N_A.wav / pair_N_B.wav and seal key in manifest_key.json (NEVER printed)."""
    out_dir.mkdir(parents=True, exist_ok=True)
    rng = random.Random(rng_seed)
    manifest_key: dict[str, dict[str, Any]] = {}

    for idx, (label, base_mastered, cand_mastered) in enumerate(blind_specs, 1):
        cand_is_a = rng.choice([False, True])
        src_a, src_b = (
            (cand_mastered, base_mastered) if cand_is_a else (base_mastered, cand_mastered)
        )
        dst_a = out_dir / f"pair_{idx}_A.wav"
        dst_b = out_dir / f"pair_{idx}_B.wav"
        shutil.copy2(src_a, dst_a)
        shutil.copy2(src_b, dst_b)
        manifest_key[f"pair_{idx}"] = {
            "pair_index": idx,
            "item_label": label,
            "file_A": dst_a.name,
            "file_B": dst_b.name,
            "A": "candidate" if cand_is_a else "baseline",
            "B": "baseline" if cand_is_a else "candidate",
        }

    key_path = out_dir / "manifest_key.json"
    key_path.write_text(
        json.dumps(manifest_key, indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return len(blind_specs)


def switch_endpoint_template_image(
    api_key: str,
    endpoint_id: str,
    image_name: str,
    *,
    wait_drain_s: float = 120.0,
) -> None:
    """Update the endpoint's template imageName via RunPod REST without touching CUDA filters."""
    import httpx

    headers = {
        "Authorization": f"Bearer {api_key}",
        "Content-Type": "application/json",
    }
    with httpx.Client(timeout=30.0) as http:
        ep_resp = http.get(
            f"{RUNPOD_REST_BASE}/endpoints/{endpoint_id}",
            params={"includeTemplate": "true"},
            headers=headers,
        )
        if ep_resp.status_code >= 300:
            raise RuntimeError(
                f"GET endpoint {endpoint_id} returned HTTP {ep_resp.status_code}; "
                "use --only-arm baseline / candidate if your API key is endpoint-scoped."
            )
        ep_data = ep_resp.json()
        template_id = ep_data.get("templateId") or (ep_data.get("template") or {}).get("id")
        if not template_id:
            raise RuntimeError(f"Endpoint {endpoint_id} returned no templateId")

        patch_resp = http.patch(
            f"{RUNPOD_REST_BASE}/templates/{template_id}",
            json={"imageName": image_name},
            headers=headers,
        )
        if patch_resp.status_code >= 300:
            raise RuntimeError(
                f"PATCH template {template_id} returned HTTP {patch_resp.status_code}; "
                "swap the test endpoint image externally and run with --only-arm."
            )

        # Wait briefly for any idle worker from the prior image to cycle down.
        t_end = time.monotonic() + max(5.0, wait_drain_s)
        while time.monotonic() < t_end:
            hp_resp = http.get(
                f"https://api.runpod.ai/v2/{endpoint_id}/health",
                headers=headers,
            )
            if hp_resp.status_code == 200:
                w = (hp_resp.json() or {}).get("workers") or {}
                if int(w.get("running") or 0) == 0 and int(w.get("idle") or 0) == 0:
                    break
            time.sleep(4.0)


def _prepare_corpus_and_voices(
    vcp_repo: Path,
    work_dir: Path,
    *,
    female_persona: str,
    upload_ref_override: str,
    corpus_override: str,
) -> tuple[list[dict[str, Any]], list[str]]:
    from app.services import clone_prosody as cp_mod
    from app.services import gpu_runpod as gpu_mod
    from app.services.curated_voices import get_curated_voice, get_persona_reference
    from app.services.number_words import normalize_numbers_for_speech
    from app.services.voice_chunking import plan_session_slices
    from app.services.voxcpm_engine import DEFAULT_CLONE_FIDELITY_CONTROL

    corpus_path = (
        Path(corpus_override)
        if corpus_override
        else (vcp_repo / "ear_test_2026-11-27" / "inputs" / "test_corpus_2946.txt")
    )
    corpus_text = normalize_numbers_for_speech(corpus_path.read_text(encoding="utf-8"))
    slices = plan_session_slices(corpus_text, target_chars=1050, hard_cap_chars=1250)
    if len(slices) < 3:
        slices = plan_session_slices(corpus_text)
    if len(slices) < 3:
        raise RuntimeError(f"Expected >=3 session slices from {corpus_path}, got {len(slices)}")

    upload_src = (
        Path(upload_ref_override)
        if upload_ref_override
        else (vcp_repo / "ear_test_2026-11-27" / "inputs" / "upload_963117_nyihlaingbwar.mp3")
    )
    refs_dir = work_dir / "prepared_refs"
    refs_dir.mkdir(parents=True, exist_ok=True)

    voices: list[dict[str, Any]] = []
    for slug in ("komin", female_persona):
        info = get_curated_voice(slug) or {}
        ref_file, _transcript = get_persona_reference(slug)
        if not ref_file or not Path(ref_file).is_file():
            raise FileNotFoundError(f"Missing reference audio for persona {slug!r}")
        ref_p = Path(ref_file)
        ref_wav_48k = decode_any_audio_to_pcm16_wav(ref_p, refs_dir / f"{slug}_48k.wav", sr=48000)
        r_sr, r_arr = read_wav_pcm16(ref_wav_48k)
        r_emb, _ = compute_speaker_embedding(r_arr, r_sr)
        voices.append(
            {
                "voice": slug,
                "preset_voice": slug,
                "cfg_value": float(info.get("cfg_value") or 2.0),
                "control_instruction": DEFAULT_CLONE_FIDELITY_CONTROL,
                "reference_payload": gpu_mod.encode_reference_payload(ref_p, refs_dir),
                "ref_embedding": r_emb,
            }
        )

    sliced_upload, _secs, _stats = cp_mod.select_steady_reference_slice(
        upload_src,
        refs_dir,
        target_sec=cp_mod.REFERENCE_SLICE_SECONDS,
    )
    up_wav_48k = decode_any_audio_to_pcm16_wav(
        Path(sliced_upload), refs_dir / "nyihlaingbwar_48k.wav", sr=48000
    )
    u_sr, u_arr = read_wav_pcm16(up_wav_48k)
    u_emb, _ = compute_speaker_embedding(u_arr, u_sr)
    voices.append(
        {
            "voice": "nyihlaingbwar",
            "preset_voice": None,
            "cfg_value": 2.0,
            "control_instruction": DEFAULT_CLONE_FIDELITY_CONTROL,
            "reference_payload": gpu_mod.encode_reference_payload(Path(sliced_upload), refs_dir),
            "ref_embedding": u_emb,
        }
    )
    return voices, slices[:3]


def _run_arm_synthesis(
    arm_name: str,
    endpoint_id: str,
    api_key: str,
    voices: Sequence[dict[str, Any]],
    slices_3: Sequence[str],
    seeds: Sequence[int],
    arm_dir: Path,
    vcp_repo: Path,
) -> list[ClipAnalysis]:
    from app.services import clone_prosody as cp_mod
    from app.services import gpu_runpod as gpu_mod
    from app.services.audio import concat_wav_files
    from app.services.number_words import normalize_numbers_for_speech
    from app.services.voxcpm_engine import master_voxcpm_audio

    raw_dir = arm_dir / "raw"
    mastered_dir = arm_dir / "mastered"
    raw_dir.mkdir(parents=True, exist_ok=True)
    mastered_dir.mkdir(parents=True, exist_ok=True)

    acct = gpu_mod.RunPodAccount(name=arm_name, api_key=api_key, endpoint_id=endpoint_id)
    client = gpu_mod.RunPodClient(acct)
    analyses: list[ClipAnalysis] = []

    items: list[tuple[str, str]] = [
        ("slice_01", slices_3[0]),
        ("slice_02", slices_3[1]),
        ("stress_tonal", normalize_numbers_for_speech(STRESS_SENTENCES["stress_tonal"])),
        ("stress_aspirated", normalize_numbers_for_speech(STRESS_SENTENCES["stress_aspirated"])),
    ]

    try:
        # Warm worker once so cold-start compilation/load stays out of slice timing.
        client.run_slice(
            {"op": "warm"},
            queue_limit_s=gpu_mod.cold_allowance_s(),
            execution_timeout_s=gpu_mod.slice_timeout_s(),
        )

        for v in voices:
            v_name = v["voice"]
            preset = v["preset_voice"]
            for item_id, item_txt in items:
                for seed in seeds:
                    stem = f"{v_name}__{item_id}__s{seed}"
                    raw_wav = raw_dir / f"{stem}.wav"
                    mst_wav = mastered_dir / f"{stem}.wav"
                    payload = {
                        "op": "synth",
                        "text": item_txt,
                        "control_instruction": v["control_instruction"],
                        "cfg_value": v["cfg_value"],
                        "do_normalize": True,
                        "use_prompt_text": False,
                        "prompt_text": "",
                        "seed": int(seed),
                        "reference": v["reference_payload"],
                    }
                    res = client.run_slice(
                        payload,
                        queue_limit_s=gpu_mod.cold_allowance_s(),
                        execution_timeout_s=gpu_mod.slice_timeout_s(),
                    )
                    gpu_mod.decode_audio_to_wav(
                        str(res.output.get("audio_b64") or ""),
                        raw_wav,
                        sample_rate=int(res.output.get("sample_rate") or 48000),
                        expected_pcm16_sha256=str(res.output.get("pcm16_sha256") or ""),
                    )
                    master_voxcpm_audio(raw_wav, mst_wav, speed=1.0, preset_voice=preset)
                    clip_an = analyze_raw_clip(
                        raw_wav,
                        item_txt,
                        v["ref_embedding"],
                        voice=v_name,
                        item_id=item_id,
                        seed=int(seed),
                        execution_s=res.execution_s,
                        gpu_seconds_used=float(res.output.get("gpu_seconds_used") or 0.0),
                        cp_mod=cp_mod,
                    )
                    analyses.append(clip_an)
                    print(
                        json.dumps(
                            {
                                "stage": "clip_done",
                                "arm": arm_name,
                                "voice": v_name,
                                "item_id": item_id,
                                "seed": seed,
                                "duration_s": clip_an.duration_s,
                                "gpu_s": clip_an.gpu_seconds_used,
                                "rtf_gpu": clip_an.rtf_gpu,
                            }
                        )
                    )

        # 1 stitched 3-slice job per arm on flagship komin through identical mastering (§4.2).
        komin = voices[0]
        stitched_parts: list[Path] = []
        stitched_exec_s = 0.0
        stitched_gpu_s = 0.0
        for s_idx, s_txt in enumerate(slices_3, 1):
            part_raw = raw_dir / f"komin__stitched3_part{s_idx:02d}.wav"
            res_s = client.run_slice(
                {
                    "op": "synth",
                    "text": s_txt,
                    "control_instruction": komin["control_instruction"],
                    "cfg_value": komin["cfg_value"],
                    "do_normalize": True,
                    "use_prompt_text": False,
                    "prompt_text": "",
                    "seed": 100 + s_idx,
                    "reference": komin["reference_payload"],
                },
                queue_limit_s=gpu_mod.cold_allowance_s(),
                execution_timeout_s=gpu_mod.slice_timeout_s(),
            )
            gpu_mod.decode_audio_to_wav(
                str(res_s.output.get("audio_b64") or ""),
                part_raw,
                sample_rate=int(res_s.output.get("sample_rate") or 48000),
                expected_pcm16_sha256=str(res_s.output.get("pcm16_sha256") or ""),
            )
            stitched_parts.append(part_raw)
            stitched_exec_s += res_s.execution_s
            stitched_gpu_s += float(res_s.output.get("gpu_seconds_used") or 0.0)

        full_3slice_text = " ".join(slices_3)
        b_specs = cp_mod.classify_chunk_boundaries(
            full_3slice_text, list(slices_3), speed_tempo=1.0
        )
        stitched_raw = raw_dir / "komin__stitched_3slice__s100.wav"
        stitched_mst = mastered_dir / "komin__stitched_3slice__s100.wav"
        concat_wav_files(
            stitched_parts,
            stitched_raw,
            boundary_pause_sec=cp_mod.CLONE_BOUNDARY_PAUSE_SEC,
            boundary_pauses_sec=[b.pause_sec for b in b_specs],
        )
        master_voxcpm_audio(
            stitched_raw, stitched_mst, speed=1.0, preset_voice=komin["preset_voice"]
        )
        analyses.append(
            analyze_raw_clip(
                stitched_raw,
                full_3slice_text,
                komin["ref_embedding"],
                voice="komin",
                item_id="stitched_3slice",
                seed=100,
                execution_s=stitched_exec_s,
                gpu_seconds_used=stitched_gpu_s,
                cp_mod=cp_mod,
            )
        )
    finally:
        client.close()

    (arm_dir / "analyses.json").write_text(
        json.dumps([asdict(a) for a in analyses], indent=2, ensure_ascii=False),
        encoding="utf-8",
    )
    return analyses


def _collect_blind_specs(
    base_dir: Path,
    cand_dir: Path,
    primary_seed: int,
) -> list[tuple[str, Path, Path]]:
    """Build 13 blind pairs: 3 voices × 4 items (primary seed) + 1 stitched 3-slice pair."""
    specs: list[tuple[str, Path, Path]] = []
    b_mst = base_dir / "mastered"
    c_mst = cand_dir / "mastered"
    for b_file in sorted(b_mst.glob(f"*__s{primary_seed}.wav")):
        c_file = c_mst / b_file.name
        if c_file.is_file():
            specs.append((b_file.stem, b_file, c_file))
    b_st = b_mst / "komin__stitched_3slice__s100.wav"
    c_st = c_mst / "komin__stitched_3slice__s100.wav"
    if b_st.is_file() and c_st.is_file():
        specs.append(("komin__stitched_3slice", b_st, c_st))
    return specs


def _run_self_test(vcp_repo: Path) -> int:
    """Offline end-to-end verification of segmentation, metrics, mastering & sealed key."""
    from app.services import clone_prosody as cp_mod
    from app.services.voxcpm_engine import master_voxcpm_audio

    sr = 48000
    t_sent = np.arange(int(sr * 1.2), dtype=np.float64) / sr
    sent_pcm = np.clip(
        np.round(
            (0.55 * np.sin(2.0 * math.pi * 145.0 * t_sent) + 0.20 * np.sin(2.0 * math.pi * 290.0 * t_sent))
            * 28000.0
        ),
        -32768,
        32767,
    ).astype("<i2")
    silence = np.zeros(int(sr * 0.5), dtype="<i2")
    slice_pcm = np.concatenate([sent_pcm, silence, sent_pcm, silence, sent_pcm])

    segs = split_wav_on_half_second_joins(slice_pcm, sr)
    assert len(segs) == 3, f"Expected 3 split sentences, got {len(segs)}"

    sample_text = "ပထမ စာကြောင်းဖြစ်ပါတယ်။ ဒုတိယ စာကြောင်းဖြစ်ပါတယ်။ တတိယ စာကြောင်းဖြစ်ပါတယ်။"
    with tempfile.TemporaryDirectory(prefix="vcp_ab_selftest_") as tmp:
        root = Path(tmp)
        ref_wav = root / "ref.wav"
        write_wav_pcm16(ref_wav, sent_pcm, sr)
        ref_emb, _ = compute_speaker_embedding(sent_pcm, sr)

        b_raw = root / "baseline" / "raw" / "komin__slice_01__s42.wav"
        c_raw = root / "candidate" / "raw" / "komin__slice_01__s42.wav"
        b_mst = root / "baseline" / "mastered" / "komin__slice_01__s42.wav"
        c_mst = root / "candidate" / "mastered" / "komin__slice_01__s42.wav"
        write_wav_pcm16(b_raw, slice_pcm, sr)
        write_wav_pcm16(c_raw, slice_pcm, sr)
        master_voxcpm_audio(b_raw, b_mst, speed=1.0, preset_voice="komin")
        master_voxcpm_audio(c_raw, c_mst, speed=1.0, preset_voice="komin")

        b_an = analyze_raw_clip(
            b_raw, sample_text, ref_emb, voice="komin", item_id="slice_01",
            seed=42, execution_s=20.0, gpu_seconds_used=19.5, cp_mod=cp_mod,
        )
        c_an = analyze_raw_clip(
            c_raw, sample_text, ref_emb, voice="komin", item_id="slice_01",
            seed=42, execution_s=14.0, gpu_seconds_used=13.6, cp_mod=cp_mod,
        )
        report = evaluate_ab_metrics([b_an], [c_an], semitone_fn=cp_mod.semitone_diff)
        assert report["all_objective_gates_green"] is True, report

        blind_out = root / "out"
        specs = _collect_blind_specs(root / "baseline", root / "candidate", primary_seed=42)
        n_exported = export_sealed_blind_pairs(specs, blind_out)
        assert n_exported == 1
        assert (blind_out / "pair_1_A.wav").is_file()
        assert (blind_out / "pair_1_B.wav").is_file()
        assert (blind_out / "manifest_key.json").is_file()
        report_json = json.dumps(report)
        assert "file_A" not in report_json and '"A":' not in report_json

    print(json.dumps({"stage": "self_test", "ok": True}))
    return 0


def main(argv: list[str] | None = None) -> int:
    ap = argparse.ArgumentParser(description="Round R3 VoxCPM2 blind A/B & metrics harness.")
    ap.add_argument("--endpoint", default="", help="Shared test RunPod endpoint ID.")
    ap.add_argument("--baseline-endpoint", default="", help="Optional separate baseline endpoint ID.")
    ap.add_argument("--candidate-endpoint", default="", help="Optional separate candidate endpoint ID.")
    ap.add_argument("--baseline-image", default="", help="Baseline worker image tag (N=15 / R2).")
    ap.add_argument("--candidate-image", default="", help="Candidate worker image tag (N=10 / R3).")
    ap.add_argument(
        "--only-arm",
        choices=("", "baseline", "candidate", "evaluate"),
        default="",
        help="Run a single arm or evaluate previously saved arms.",
    )
    ap.add_argument("--out-dir", default="storage/rtf_ab_r3", help="Output directory for WAVs, metrics, and sealed key.")
    ap.add_argument("--vcp-repo", default="", help="Path to voice-clone-pro-official repo.")
    ap.add_argument("--female-persona", default="mahnin", help="Female curated persona slug.")
    ap.add_argument("--upload-ref", default="", help="Custom upload reference path.")
    ap.add_argument("--corpus-file", default="", help="Session slice corpus text file.")
    ap.add_argument("--seeds", default="42,43,44", help="Comma-separated matched RNG seeds.")
    ap.add_argument("--blind-seed", type=int, default=20261130, help="RNG seed for A/B label coin flips.")
    ap.add_argument("--self-test", action="store_true", help="Run offline synthetic verification and exit.")
    args = ap.parse_args(argv)

    vcp_repo = _resolve_vcp_repo(args.vcp_repo)
    if str(vcp_repo) not in sys.path:
        sys.path.insert(0, str(vcp_repo))

    if args.self_test:
        return _run_self_test(vcp_repo)

    from app.services import clone_prosody as cp_mod

    seeds = [int(s.strip()) for s in args.seeds.split(",") if s.strip()]
    if not seeds:
        raise ValueError("At least one seed is required in --seeds")

    out_dir = Path(args.out_dir).resolve()
    out_dir.mkdir(parents=True, exist_ok=True)
    base_dir = out_dir / "arms" / "baseline"
    cand_dir = out_dir / "arms" / "candidate"

    api_key = (os.environ.get("RUNPOD_API_KEY") or "").strip()
    run_base = args.only_arm in ("", "baseline")
    run_cand = args.only_arm in ("", "candidate")
    run_eval = args.only_arm in ("", "evaluate")

    if run_base or run_cand:
        if not api_key:
            print("ERROR: RUNPOD_API_KEY is not set in environment.", file=sys.stderr)
            return 2
        voices, slices_3 = _prepare_corpus_and_voices(
            vcp_repo,
            out_dir / "work",
            female_persona=args.female_persona,
            upload_ref_override=args.upload_ref,
            corpus_override=args.corpus_file,
        )
        if run_base:
            ep_b = args.baseline_endpoint or args.endpoint
            if not ep_b:
                raise ValueError("--endpoint or --baseline-endpoint is required")
            if args.baseline_image and not args.baseline_endpoint and args.only_arm == "":
                switch_endpoint_template_image(api_key, ep_b, args.baseline_image)
            _run_arm_synthesis(
                "baseline", ep_b, api_key, voices, slices_3, seeds, base_dir, vcp_repo
            )

        if run_cand:
            ep_c = args.candidate_endpoint or args.endpoint
            if not ep_c:
                raise ValueError("--endpoint or --candidate-endpoint is required")
            if args.candidate_image and not args.candidate_endpoint and args.only_arm == "":
                switch_endpoint_template_image(api_key, ep_c, args.candidate_image)
            _run_arm_synthesis(
                "candidate", ep_c, api_key, voices, slices_3, seeds, cand_dir, vcp_repo
            )

    if run_eval:
        base_json = json.loads((base_dir / "analyses.json").read_text(encoding="utf-8"))
        cand_json = json.loads((cand_dir / "analyses.json").read_text(encoding="utf-8"))
        base_clips = [ClipAnalysis(**row) for row in base_json]
        cand_clips = [ClipAnalysis(**row) for row in cand_json]

        metrics = evaluate_ab_metrics(
            base_clips, cand_clips, semitone_fn=cp_mod.semitone_diff
        )
        metrics["meta"] = {
            "baseline_image": args.baseline_image,
            "candidate_image": args.candidate_image,
            "seeds": seeds,
            "female_persona": args.female_persona,
        }
        metrics_path = out_dir / "metrics_report.json"
        metrics_path.write_text(
            json.dumps(metrics, indent=2, ensure_ascii=False), encoding="utf-8"
        )

        specs = _collect_blind_specs(base_dir, cand_dir, primary_seed=seeds[0])
        n_pairs = export_sealed_blind_pairs(specs, out_dir, rng_seed=args.blind_seed)
        # Never print or include manifest_key contents in stdout or metrics_report.json.
        print(
            json.dumps(
                {
                    "stage": "ab_evaluation_complete",
                    "all_objective_gates_green": metrics["all_objective_gates_green"],
                    "blind_pairs_written": n_pairs,
                    "metrics_report": str(metrics_path),
                    "sealed_key_file": str(out_dir / "manifest_key.json"),
                }
            )
        )
        return 0 if metrics["all_objective_gates_green"] else 1

    return 0


if __name__ == "__main__":
    raise SystemExit(main())
