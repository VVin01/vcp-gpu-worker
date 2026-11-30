# vcp-gpu-worker — RunPod Serverless worker for Voice Clone Pro (VoxCPM2)

Design: gpu_tier_design_report.md (2026-11-29). The proven HF Space
synthesis core ported to a RunPod handler. Pins match the live Space:
torch 2.11.0, voxcpm at git commit 4b8dd4440. Model baked into the image.
Output is base64 FLAC (lossless), one session slice per job.

## Handler contract

IN  {op: "synth"|"warm", text, control_instruction, cfg_value,
     do_normalize, use_prompt_text, prompt_text, seed?,
     reference: {fmt, b64, sha256} | null}
OUT {ok, audio_b64 (FLAC), format, sample_rate, samples, duration_s,
     gpu_seconds_used, pcm16_sha256, worker_id, gpu_name,
     cold_start_s, versions}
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

## R2b diagnostic branch (opt/r2b-diag, stacked on opt/r2b-baked-cache)

**Test-endpoint only — never promoted to production.**

Round-1 gate result: `cold_start_s` 112.88 / 117.47 (criterion ≤ 60) —
the baked caches did not hit on fresh serverless boots. This branch
diagnoses why before attempting any fix.

Changes in handler.py (all other behaviour byte-identical):

1. **Boot diagnostics (`R2B_DIAG`)** — at worker-ready time, `_build_diag()`
   collects env-var resolved values, torch/CUDA versions, driver version, GPU
   properties, and cache-dir snapshots measured **before** model load
   (`dirs_pre`) and **after** (`dirs_post`). Emitted as one JSON line
   `R2B_DIAG {...}` to stdout and attached to every job output as `"diag"`.
   Never throws (fully wrapped in try/except).

2. **`op: "harvest"`** — after model load, runs three standard Burmese synth
   shapes (no-ref / ref-length / ref+prompt_text, covering the same graph
   code-paths as round-1 harvest), then tars `$TORCHINDUCTOR_CACHE_DIR` +
   `$TRITON_CACHE_DIR` and uploads to the private HF dataset repo named in
   `hf_repo` (default `yunaisbusy/vcp-cache-harvest`) using `hf_token`.
   The token is **never** printed, logged, or included in any output.
   Returns `{ok, uploaded_bytes, diag}`.

3. **`op: "harvest_dump"`** — chunked cache-tar return via job outputs (no
   credential needed). Builds the tar once (same three synth shapes as
   `harvest`), caches it in-process, then returns a single 4 MiB base64 chunk
   per call. The caller issues sequential jobs `index=0..N-1` and assembles
   the tar client-side. Returns
   `{ok, index, total_chunks, tar_bytes, tar_sha256, b64, diag}`.

Diagnostic decision tree (Phase B, run by Hammock):
- **Case A/B/C** (path/env/FX flag): `dirs_pre` shows baked file counts,
  `dirs_post` grows a different dir or FX flag ≠ "1" → code fix, no re-harvest.
- **Case D** (key miss): resolved dirs correct, `dirs_post` shows NEW files
  alongside baked ones → run `op:"harvest"`, bake fresh caches.

