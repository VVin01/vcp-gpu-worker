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

CMD ["python", "-u", "handler.py"]
