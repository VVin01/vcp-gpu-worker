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
