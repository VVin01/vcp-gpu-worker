FROM python:3.11-slim

RUN apt-get update && apt-get install -y --no-install-recommends ffmpeg git build-essential \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

COPY requirements.txt .
RUN pip install --no-cache-dir -r requirements.txt

# Bake the model into the image in its own layer, so scale-to-zero cold
# starts skip the multi-GB download. Public model, no token needed.
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download('openbmb/VoxCPM2')"

ENV HF_HUB_OFFLINE=1 TRANSFORMERS_OFFLINE=1

COPY handler.py .

# R2b: baked torch.compile caches, harvested from a live R3 worker on an
# RTX 4090 pod (Inductor FX-graph cache + Triton kernels). Lets worker boot
# skip most of the ~110 s compile and stops FlashBoot restores from
# re-compiling. Paths match the handler's TORCHINDUCTOR_CACHE_DIR /
# TRITON_CACHE_DIR defaults (/app/.inductor_cache, /app/.triton_cache).
# Cache keys are arch-scoped (sm_89): A40/A6000 workers simply miss and
# compile as before. Refresh by re-harvesting if torch/voxcpm pins change.
COPY r2b_cache/inductor /app/.inductor_cache
COPY r2b_cache/triton /app/.triton_cache

CMD ["python", "-u", "handler.py"]
