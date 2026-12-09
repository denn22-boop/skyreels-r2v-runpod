"""RunPod Serverless handler for SkyReels-V3 R2V-14B (reference-to-video).

Wraps the official SkyworkAI/SkyReels-V3 inference code. The model is loaded
once at worker startup (preloaded below, before runpod.serverless.start) and
every job calls the exact vendor entry point used by the official CLI:

    pipe = ReferenceToVideoPipeline(model_path=..., use_usp=False,
                                    offload=..., low_vram=...)
    frames = pipe.generate_video(ref_imgs, prompt, duration, seed,
                                 resolution="720P")
    imageio.mimwrite(path, frames, fps=24, quality=8,
                     output_params=["-loglevel", "error"])

(skyreels_v3/pipelines/reference_to_video_pipeline.py and generate_video.py
in SkyworkAI/SkyReels-V3 @ 28c771e8456341be6a213e3d1133ed1fd19bf75d.)

Job input (JSON):
  {
    "ref_images_base64": ["<base64>", ...],  # 1-4 reference images, required
    "image_base64": "<base64>",              # alternative: single reference image
    "prompt": "two people in a room ...",    # required
    "negative_prompt": "...",                # accepted but NOT used — the vendor
                                             # generate_video() hardcodes
                                             # negative_prompt="" (see README)
    "duration": 5,                           # optional, seconds (default 5);
                                             # frames = duration * 24 + 1
    "resolution": "720P",                    # optional: "480P" | "540P" | "720P"
                                             # height/width are derived by the
                                             # official code from this bucket and
                                             # the first reference image's aspect
                                             # ratio — they are not job inputs
    "seed": 1234,                            # optional; random when omitted
    "offload": true,                         # optional (default true): CPU
                                             # offload, for 48 GB GPUs
    "low_vram": true                         # optional (default true since
                                             # the build #5 fix): FP8
                                             # weight-only + block offload.
                                             # The BF16 pipeline OOM-crashed
                                             # on a 48 GB GPU in the first
                                             # real generation (PyTorch CUDA
                                             # caching allocator assert).
  }

Job output:
  {
    "video_base64": "<base64 mp4>",
    "seed": 1234,
    "inference_time_ms": 123456,
    "width": 1280, "height": 720, "fps": 24, "num_frames": 121
  }
  Errors: { "error": "..." }
"""

import base64
import io
import logging
import os
import random
import tempfile
import time

import imageio
import runpod
from PIL import Image

logging.basicConfig(level=logging.INFO)

# Baked weights path inside the worker image (see Dockerfile). The official
# download_model() helper is bypassed on purpose: the handler always passes
# this local directory to ReferenceToVideoPipeline, so nothing is downloaded
# at request time.
MODEL_PATH = os.environ.get("SKYREELS_MODEL_PATH", "/models/SkyReels-V3-R2V-14B")

BUILD_TAG = "b6-20261209"  # echoed in every job result/error for diagnosis

FPS = 24  # fixed by the official generate_video() (duration * 24 + 1 frames)
RESOLUTIONS = ("480P", "540P", "720P")  # generate_video.py --resolution choices
MAX_REF_IMAGES = 4  # MAX_ALLOWED_REF_IMG_LENGTH in the official pipeline

# The official pipeline bakes offload/low_vram into its constructor, so the
# mode is a load-time choice. One pipeline is cached per mode; the default
# mode (offload on) is preloaded at startup below.
_pipelines: dict = {}


def get_pipeline(offload: bool, low_vram: bool):
    key = (offload, low_vram)
    if key not in _pipelines:
        # Imported here so a broken install fails with a clear job error
        # instead of a silent module import crash loop.
        from skyreels_v3.pipelines import ReferenceToVideoPipeline

        logging.info(
            "loading ReferenceToVideoPipeline from %s (offload=%s, low_vram=%s)",
            MODEL_PATH,
            offload,
            low_vram,
        )
        _pipelines[key] = ReferenceToVideoPipeline(
            model_path=MODEL_PATH,
            use_usp=False,
            offload=offload,
            low_vram=low_vram,
        )
    return _pipelines[key]


def _decode_ref_image(b64: str) -> Image.Image:
    # Tolerate a data: URI prefix, like the other workers in this project.
    if "," in b64[:64] and b64.lstrip().startswith("data:"):
        b64 = b64.split(",", 1)[1]
    raw = base64.b64decode(b64)
    return Image.open(io.BytesIO(raw)).convert("RGB")


def generate(job_input: dict) -> dict:
    prompt = (job_input.get("prompt") or "").strip()
    if not prompt:
        return {"error": "prompt is required"}

    refs_b64 = job_input.get("ref_images_base64")
    if not refs_b64 and job_input.get("image_base64"):
        refs_b64 = [job_input["image_base64"]]
    if not refs_b64:
        return {"error": "ref_images_base64 is required (1-4 reference images)"}
    if not isinstance(refs_b64, list):
        return {"error": "ref_images_base64 must be a list of base64 images"}
    if not 1 <= len(refs_b64) <= MAX_REF_IMAGES:
        return {
            "error": f"ref_images_base64 must contain 1 to {MAX_REF_IMAGES} images, got {len(refs_b64)}"
        }

    if job_input.get("negative_prompt"):
        # The vendor ReferenceToVideoPipeline.generate_video() hardcodes
        # negative_prompt="" — there is no supported way to pass one through
        # the official entry point, so it is accepted here only for schema
        # compatibility and deliberately not forwarded.
        logging.warning("negative_prompt was provided but is not used (vendor wrapper hardcodes it to '')")

    try:
        duration = int(job_input.get("duration", 5))
    except (TypeError, ValueError):
        return {"error": "duration must be an integer number of seconds"}
    if duration < 1:
        return {"error": "duration must be at least 1"}

    resolution = str(job_input.get("resolution", "720P")).upper()
    if resolution not in RESOLUTIONS:
        return {"error": f"resolution must be one of {RESOLUTIONS}"}

    if job_input.get("seed") is not None:
        seed = int(job_input["seed"])
    else:
        # Same fallback the official CLI uses when no seed is given
        # (generate_video.py: random.randrange(4294967294)).
        random.seed(time.time())
        seed = int(random.randrange(4294967294))

    offload = bool(job_input.get("offload", True))
    low_vram = bool(job_input.get("low_vram", True))

    try:
        ref_imgs = [_decode_ref_image(b) for b in refs_b64]
    except Exception as e:  # undecodable reference aborts the job
        return {"error": f"failed to decode a reference image: {e}"}

    pipe = get_pipeline(offload, low_vram)

    # Free any fragmented cached blocks before the big allocation.
    try:
        import gc

        import torch

        gc.collect()
        if torch.cuda.is_available():
            torch.cuda.empty_cache()
    except Exception:
        pass

    start = time.time()
    resolution_used = resolution
    fallback_note = None
    try:
        frames = pipe.generate_video(ref_imgs, prompt, duration, seed, resolution=resolution)
    except Exception as e:
        msg = str(e)
        # GPU-memory / allocator failures (both real generations so far died
        # with the CUDACachingAllocator NVML assert at 720P): retry once at
        # the next lower resolution bucket inside the same job, so a single
        # paid test also answers whether the load is resolution-specific.
        lower = {"720P": "540P", "540P": "480P"}.get(resolution)
        if lower and ("CUDACachingAllocator" in msg or "out of memory" in msg.lower()):
            logging.warning(
                "generation failed at %s (%s); retrying at %s", resolution, msg, lower
            )
            try:
                import gc

                import torch

                gc.collect()
                if torch.cuda.is_available():
                    torch.cuda.empty_cache()
            except Exception:
                pass
            try:
                frames = pipe.generate_video(ref_imgs, prompt, duration, seed, resolution=lower)
                resolution_used = lower
                fallback_note = f"retried at {lower} after {resolution} failed: {msg}"
            except Exception as e2:
                return {
                    "error": f"generation failed: {e2}",
                    "worker_build": BUILD_TAG,
                    "offload": offload,
                    "low_vram": low_vram,
                    "resolution_requested": resolution,
                }
        else:
            return {
                "error": f"generation failed: {e}",
                "worker_build": BUILD_TAG,
                "offload": offload,
                "low_vram": low_vram,
                "resolution_requested": resolution,
            }
    inference_time_ms = int((time.time() - start) * 1000)

    if not frames:
        return {"error": "generation returned no frames"}
    num_frames = len(frames)
    height, width = int(frames[0].shape[0]), int(frames[0].shape[1])

    # Same encode call as the official generate_video.py (fps 24, quality 8).
    fd, out_path = tempfile.mkstemp(suffix=".mp4")
    os.close(fd)
    try:
        imageio.mimwrite(
            out_path,
            frames,
            fps=FPS,
            quality=8,
            output_params=["-loglevel", "error"],
        )
        with open(out_path, "rb") as f:
            video_bytes = f.read()
    except Exception as e:
        return {"error": f"failed to encode output video: {e}"}
    finally:
        try:
            os.remove(out_path)
        except OSError:
            pass

    result = {
        "video_base64": base64.b64encode(video_bytes).decode("ascii"),
        "seed": seed,
        "inference_time_ms": inference_time_ms,
        "width": width,
        "height": height,
        "fps": FPS,
        "num_frames": num_frames,
        "worker_build": BUILD_TAG,
        "offload": offload,
        "low_vram": low_vram,
        "resolution_used": resolution_used,
    }
    if fallback_note:
        result["resolution_fallback"] = fallback_note
    return result


def handler(job):
    return generate(job.get("input") or {})


# Preload the default-mode pipeline at worker startup (the model is ~52 GB;
# loading it on the first job would blow the request timeout).
get_pipeline(offload=True, low_vram=True)

runpod.serverless.start({"handler": handler})
