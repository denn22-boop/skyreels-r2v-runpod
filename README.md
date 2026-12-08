# skyreels-r2v-runpod

RunPod Serverless worker for **SkyReels-V3 R2V-14B** (reference-to-video),
wrapping the official [SkyworkAI/SkyReels-V3](https://github.com/SkyworkAI/SkyReels-V3)
inference code (pinned commit `28c771e8456341be6a213e3d1133ed1fd19bf75d`).
The 51.8 GB of weights (`Skywork/SkyReels-V3-R2V-14B`) are baked into the
image at build time, so no network volume is needed.

The handler calls the vendor entry point exactly as the official CLI does:
`ReferenceToVideoPipeline(model_path, use_usp=False, offload, low_vram)` →
`generate_video(ref_imgs, prompt, duration, seed, resolution=...)`, then
encodes the returned frames with imageio at 24 fps.

## Job input

```json
{
  "input": {
    "ref_images_base64": ["<base64>", "<base64>"],
    "prompt": "Describe the scene; refer to the reference subjects by appearance.",
    "duration": 5,
    "resolution": "720P",
    "seed": 1234,
    "offload": true,
    "low_vram": false
  }
}
```

| Field | Required | Default | Notes |
|---|---|---|---|
| `ref_images_base64` | Yes* | — | 1–4 reference images (character / object / background). *Or send a single `image_base64` instead. |
| `prompt` | Yes | — | No special reference-token syntax; describe subjects in words. |
| `duration` | No | `5` | Seconds. Frames = `duration × 24 + 1`. Recommended: 5. |
| `resolution` | No | `"720P"` | `"480P"` / `"540P"` / `"720P"`. Height/width are derived by the official code from this bucket + the **first** reference image's aspect ratio. |
| `seed` | No | random | Echoed back in the output. |
| `offload` | No | `true` | CPU offload between stages (text_encoder→transformer→vae). Use on 48 GB GPUs. Changing mode vs. the preloaded pipeline reloads the model. |
| `low_vram` | No | `false` | torchao FP8 weight-only quantization + block offload + VAE tiling, for <24 GB GPUs (pair with 540P/480P). |
| `negative_prompt` | No | — | **Accepted but not used.** The vendor `generate_video()` hardcodes `negative_prompt=""`; there is no supported way to pass one through the official entry point. |

Not exposed, because the vendor wrapper fixes them: `num_inference_steps=8`,
`guidance_scale=1.0`, `guidance_scale_img=1.0` (few-step sampler — this is
how the checkpoint is meant to be run, not a quality downgrade).

## Job output

```json
{
  "video_base64": "<base64 mp4>",
  "seed": 1234,
  "inference_time_ms": 123456,
  "width": 1280, "height": 720, "fps": 24, "num_frames": 121
}
```

Errors are returned as `{ "error": "..." }`.

## GPU

- **48 GB class (A40 / RTX A6000) with `offload: true`** — the default target.
  BF16 weights alone are ~51.8 GB, so full residency needs an 80 GB card;
  offload is the official single-GPU path.
- 80 GB (H100): send `offload: false` for the fastest runs.
- 24 GB: only with `low_vram: true` (FP8) and preferably 540P — slower and
  lower fidelity.

The pipeline is preloaded at worker startup; the first request still pays
worker cold start (large image pull + model load), so callers should submit
async (`/run`) and poll with a generous window.

## Build & deploy

1. Push this repo to GitHub as `denn22-boop/skyreels-r2v-runpod`.
   `.github/workflows/build.yml` builds and pushes
   `ghcr.io/denn22-boop/skyreels-r2v-runpod:latest` on push to `main`.
   ⚠️ The image is ~55–60 GB — a stock GitHub-hosted runner may run out of
   disk during the build; free disk space or use a larger runner if it fails.
2. In RunPod, create a Serverless endpoint (Queue) with that container image:
   workers Min 0 / Max 1, FlashBoot on, idle timeout 5 s, container disk
   ≥ 80 GB, no network volume, no environment variables required
   (`SKYREELS_MODEL_PATH` is already set in the image).
3. Call it like the other endpoints:
   `POST https://api.runpod.ai/v2/<endpoint_id>/run` with the RunPod API key,
   then poll `/status/<job_id>` and read `output.video_base64`.

## Known quirks (verified against the pinned official repo)

- `generate_video.py`'s `MODEL_ID_CONFIG` points at
  `Skywork/SkyReels-V3-Reference2Video`, while the README model table links
  `Skywork/SkyReels-V3-R2V-14B`. This worker bakes the README repo and always
  passes the local path explicitly, so the CLI default is never used.
- The official `requirements.txt` omits PyAV although
  `skyreels_v3/utils/util.py` does `import av`; the Dockerfile installs
  `av` (and `imageio`) explicitly.
