# vcp-gpu-worker — RunPod Serverless worker for Voice Clone Pro (VoxCPM2)

Design: gpu_tier_design_report.md (2026-11-29). The proven HF Space
synthesis core ported to a RunPod handler. Pins match the live Space:
torch 2.11.0, voxcpm at git commit 4b8dd4440. Model baked into the image.
Output is base64 FLAC (lossless), one session slice or batched recap slice per job.

## Handler contract

IN  {op: "synth"|"warm", text, control_instruction, cfg_value,
     do_normalize, use_prompt_text, prompt_text, seed?,
     reference: {fmt: "wav"|"flac", b64, sha256} | null}
IN  {op: "synth_batch", items: [{id?, segment_index?, text, seed?, control_instruction?}],
     control_instruction?, cfg_value, do_normalize, use_prompt_text,
     prompt_text, seed?, reference: {fmt: "wav"|"flac", b64, sha256} | null}
OUT {ok, audio_b64 (FLAC), format, sample_rate, samples, duration_s,
     gpu_seconds_used, pcm16_sha256, worker_id, gpu_name,
     cold_start_s, versions}
OUT (synth_batch)
    {ok, op: "synth_batch", results: [{id, segment_index, ok, audio_b64, format,
     sample_rate, samples, duration_s, pcm16_sha256}], count, sample_rate,
     total_duration_s, gpu_seconds_used, worker_id, gpu_name, cold_start_s?, versions}
ERR {"error": "[bad_input|empty|oom|cuda|output_too_large|internal] ...",
     "refresh_worker"?: true}

## R2b baked compile caches (branch opt/r2b-baked-cache)

`r2b_cache/inductor` (415 files, 33.9 MB) and `r2b_cache/triton`
(3,233 files, 20.7 MB) were harvested 2026-11-30 from a live R3-image
worker (RTX 4090 pod): full boot compile (cold_start_s 107.9) plus three
synth shapes (no-ref / ref / ref+prompt_text, all ok at RTF ~0.25).
The Dockerfile COPYs them to /app/.inductor_cache and /app/.triton_cache,
the exact paths handler.py sets for TORCHINDUCTOR_CACHE_DIR /
TRITON_CACHE_DIR, so fresh workers and FlashBoot restores load compiled
kernels instead of re-compiling (~110 s boot compile). Arch-scoped to
sm_89 (RTX 4090); other GPUs miss the cache and compile as before.
Re-harvest after any torch/voxcpm pin change.
