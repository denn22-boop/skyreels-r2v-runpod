# SkyReels-V3 R2V-14B (reference-to-video) as a RunPod Serverless worker.
# Baked variant: the official inference repo and the ~51.8 GB of model weights
# are downloaded at image build time, so workers start with everything local
# (same approach as the Qwen-Image-Edit :baked image). Expect a ~55-60 GB
# image and set the endpoint's container disk to >= 80 GB.
FROM nvidia/cuda:12.8.1-devel-ubuntu24.04

ENV DEBIAN_FRONTEND=noninteractive \
    PYTHONUNBUFFERED=1 \
    SKYREELS_MODEL_PATH=/models/SkyReels-V3-R2V-14B \
    PYTORCH_CUDA_ALLOC_CONF=expandable_segments:True

# Ubuntu 24.04 ships Python 3.12, matching the official repo's
# "Recommended: Python 3.12+, CUDA 12.8+" (README). The devel image provides
# nvcc, which the flash_attn source build in requirements.txt may need.
RUN apt-get update && apt-get install -y --no-install-recommends \
    python3 python3-pip python3-venv git ffmpeg \
    && rm -rf /var/lib/apt/lists/*

WORKDIR /app

# Official inference code, pinned to the commit verified on 2026-12-09.
# NOTE: the clone must happen before anything else creates files in /app
# (git clone into "." fails on a non-empty directory — this exact ordering
# bug failed build #1 with exit code 128).
RUN git clone https://github.com/SkyworkAI/SkyReels-V3.git . \
    && git checkout 28c771e8456341be6a213e3d1133ed1fd19bf75d

RUN python3 -m venv .venv
ENV PATH="/app/.venv/bin:${PATH}"

# Official dependency pins (requirements.txt of the pinned commit:
# torch==2.8.0, diffusers==0.34.0, transformers==4.53.2, torchao==0.10.0,
# flash_attn==2.7.4.post1, ...). ninja/packaging speed up the flash_attn build.
# Extra packages installed explicitly:
#   runpod  - the Serverless SDK for handler.py
#   av      - PyAV: skyreels_v3/utils/util.py does `import av` but the
#             official requirements.txt never lists it (verified gap)
#   imageio - imported by the official generate_video.py; only
#             imageio-ffmpeg is pinned in requirements.txt
# Staged install (build #3 fix, 2026-12-09 — see
# ~/workspace/r2v-research/BUILD2_DIAGNOSIS.md): build #2 failed at the
# single combined pip install step. flash_attn==2.7.4.post1 ships no wheel
# for torch 2.8 (PyPI: sdist only; Dao-AILab prebuilt wheels stop at
# torch 2.7), so step 1 installs the torch stack first, step 3 installs
# the rest with the flash_attn line removed from requirements.txt.
# Staging also makes any future failure attributable to one step.
# Build #4 fix (2026-12-09): the source build of flash_attn 2.7.4.post1
# (--no-build-isolation) failed fast in build #3 (exit code 1, ~3 min),
# so step 2 now installs Dao-AILab's official prebuilt wheel for
# cu12 + torch 2.8 + cp312 (flash_attn 2.8.3, cxx11abiTRUE matching the
# official PyPI torch wheels) instead of compiling from source.
RUN pip install --no-cache-dir ninja packaging psutil \
    && pip install --no-cache-dir torch==2.8.0 torchvision==0.23.0
RUN pip install --no-cache-dir "https://github.com/Dao-AILab/flash-attention/releases/download/v2.8.3/flash_attn-2.8.3%2Bcu12torch2.8cxx11abiTRUE-cp312-cp312-linux_x86_64.whl"
RUN sed -i '/^flash_attn==/d' requirements.txt \
    && pip install --no-cache-dir -r requirements.txt \
    && pip install --no-cache-dir runpod av imageio

# Bake the R2V-14B weights into the image (~51.8 GB: transformer 28.6 GB +
# umT5-XXL text encoder 22.7 GB + VAE 0.5 GB). Repo id is the one in the
# official README's model table. NOTE: generate_video.py's MODEL_ID_CONFIG
# names a different id ("Skywork/SkyReels-V3-Reference2Video"); the handler
# never uses that default because it always passes the local path below.
RUN python -c "from huggingface_hub import snapshot_download; snapshot_download(repo_id='Skywork/SkyReels-V3-R2V-14B', local_dir='/models/SkyReels-V3-R2V-14B')"

COPY handler.py /app/handler.py

CMD [".venv/bin/python", "-u", "handler.py"]
