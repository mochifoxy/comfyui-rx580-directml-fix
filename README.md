# ComfyUI v0.28.0 DirectML fixes

Small patch set for running ComfyUI with `--directml` on Windows, tested on an AMD Radeon RX 580 (8 GB).

Only tested on:
- ComfyUI `v0.28.0` (note: ComfyUI removed `--directml` in `v0.46.0`)
- Python `3.10.11`
- PyTorch `2.4.1` (`2.4.1+cpu`)
- `torch-directml 0.2.5.dev240914`
- AMD Radeon RX 580 8 GB on Windows

DirectML-specific paths are gated behind `directml_enabled` / `is_directml_enabled()` / `lowvram_available`. The 2D tiled VAE `mem_shape` calculation in `comfy/sd.py` applies to all backends (replacing the upstream `#TODO`). The VRAM tier thresholds in code cover `<7.5 GB`, `≥7.5 GB`, and `≥9.5 GB` cards, but I only tested on an 8 GB RX 580.

## What changed

- `comfy/model_management.py`
  - Reads dedicated VRAM from Windows DXGI, matched by adapter name (with trailing `\x00` stripped) and falling back to device index, instead of returning a hardcoded `1 GB`.
  - Reads used memory from `torch_directml.gpu_memory(idx)` in decimal MB (`1_000_000` bytes) and returns `mem_free_torch = 0` so `free_memory()` does not run `gc.collect()` on every call when nothing was unloaded.
  - Matches DirectML's `"not enough gpu video memory"` / `"out of memory"` `RuntimeError` messages in `is_oom()`.
  - Calls `gc.collect()` in `soft_empty_cache()` when DirectML is enabled.
  - Reserves at least 12% of VRAM (capped at 1.5 GB, keeping the 600 MB Windows floor) in `EXTRA_RESERVED_VRAM` unless `--reserve-vram` is set.
  - Moves the text encoder to CPU when DirectML total VRAM is `<= 10.5 GB` (unless `--gpu-only` is set).
  - Sets `unet_inital_load_device` to CPU when DirectML is enabled.
  - Forces full unload instead of partial unload in `LoadedModel.model_unload` when `lowvram_available` is `False`.
- `comfy/ldm/modules/sub_quadratic_attention.py`
  - Uses `torch.bmm(query * scale, key_t)` instead of `torch.baddbmm(torch.empty(1, 1, 1), ...)` on DirectML (including the `upcast_attention` and KV-chunked `_summarize_chunk` paths).
  - When `attn_scores.shape[-1] == 1024` on DirectML, pads the last dimension by 1 with `torch.finfo(attn_scores.dtype).min`, runs `softmax(dim=-1)`, and slices the extra element back off.
- `comfy/ldm/modules/attention.py`
  - Caps `attention_sub_quad` memory budget and chunk sizes by total VRAM on DirectML: `>= 9.5 GB` -> 512 MB / `[1024, 512, 256]`, `>= 7.5 GB` -> 272 MB / `[512, 256]`, `< 7.5 GB` -> 160 MB / `[256]`.
  - Falls back to `chunk_sizes[-1]` on DirectML when the loop does not match.
- `comfy/sd.py`
  - Calculates 2D tiled VAE `memory_used` from tile dimensions (`64x64` latent decode / `512x512` pixel encode) instead of the full image size (skipping `handles_tiling` and `extra_1d_channel` VAEs).
  - On DirectML, goes straight to tiled VAE in `decode()` / `encode()` when current free VRAM (without unloading loaded models first) is below the full-image estimate + reserved VRAM.
  - Retries failed DirectML 2D tiled decode/encode with half-size tiles outside the `except` block so exception traceback references are released before `soft_empty_cache()`.

## Measurements on RX 580 8 GB

Microbenchmarks run directly on the RX 580 (PyTorch 2.4.1, `torch-directml 0.2.5.dev240914`, fp16, warmed up before timing):

- `torch.baddbmm(torch.empty(1, 1, 1), q, kt, alpha=scale, beta=0)` vs `torch.bmm(q * scale, kt)`:
  - `(16, 512, 64) x (16, 64, 1024)`: `6.40 ms` -> `1.72 ms`
  - `(40, 512, 64) x (40, 64, 1024)`: `8.29 ms` -> `4.98 ms`
  - `(20, 512, 64) x (20, 64, 4096)`: `14.33 ms` -> `7.59 ms`
- `softmax(dim=-1)` on `(16, 512, 1024)` fp16:
  - Raw: `90.04 ms`
  - Padded `+1` with `torch.finfo(dtype).min` then sliced: `10.32 ms` (max diff `~1.5e-5` in fp16; `efficient_dot_product_attention` in fp32 matched CPU reference within `< 1e-4`, and `0.000000` on the no-mask test shape)
- End-to-end A/B comparison on the same RX 580 8 GB (`waiIllustriousSDXL_v170`, `sdxl-vae-fp16-fix`, `--fp16-vae`, `1024x1024`, `euler`/`normal`, `cfg 5.5`, same prompts & seeds):
  - **Stock `v0.28.0` (unpatched):** reported `1024 MiB` VRAM, put text encoder on GPU, evicted `SDXL` on VAE decode.
    - Image 1 (12 steps, seed 42): `11.00 s` CLIP, `15.84 s/it` (`190 s` sampling, `201.14 s` total call), `8.99 s` non-tiled VAE decode.
    - Image 2 (4 steps, seed 43): `1.47 s` CLIP, `15.88 s/it` (`63 s` sampling, `65.89 s` total call), `8.83 s` non-tiled VAE decode.
  - **Patched `v0.28.0`:** reported `8135.84 MiB` VRAM, put text encoder on CPU, kept `SDXL` loaded across VAE decode (`3079.18 MiB` free VRAM after both runs).
    - Image 1 (12 steps, seed 42): `4.41 s` CLIP, `9.44 s/it` (`113 s` sampling, `9.35 s/it` steady, `118.35 s` total call), `22.33 s` auto-tiled VAE decode.
    - Image 2 (4 steps, seed 43): `4.57 s` CLIP, `9.27 s/it` (`37 s` sampling, `37.74 s` total call), `21.66 s` auto-tiled VAE decode.
  - **Output difference (Image 1):** `mean_abs = 1.363/255` (fp16 rounding + tiled VAE blending; visually identical).
  - **Total wall time (both images):** `297.32 s` (stock) -> `209.06 s` (patched). Tiled VAE decode is ~13 s slower per image than non-tiled, so the net win grows with step count (~`6.5 s/step` saved) and avoids unloading/reloading the UNet.

Numbers will vary with driver version, card, and workflow.

## Files

Copy these files over your `ComfyUI/` folder, or apply `comfyui_v0.28.0_directml.patch` with `git apply comfyui_v0.28.0_directml.patch`.

| Repo path | Destination |
| --- | --- |
| `comfy/model_management.py` | `ComfyUI/comfy/model_management.py` |
| `comfy/sd.py` | `ComfyUI/comfy/sd.py` |
| `comfy/ldm/modules/attention.py` | `ComfyUI/comfy/ldm/modules/attention.py` |
| `comfy/ldm/modules/sub_quadratic_attention.py` | `ComfyUI/comfy/ldm/modules/sub_quadratic_attention.py` |
| `comfyui_v0.28.0_directml.patch` | Unified diff of the 4 core files above |

Optional (Impact Pack `FaceDetailer` workaround):

| Repo path | Destination |
| --- | --- |
| `optional/custom_nodes/comfyui-impact-pack/modules/impact/core.py` | `ComfyUI/custom_nodes/comfyui-impact-pack/modules/impact/core.py` |

## Launch flags

```bat
python main.py --directml --auto-launch --preview-method none --fp16-vae --cache-classic
```

If you pass `--fp16-vae` with SDXL, use `sdxl-vae-fp16-fix.safetensors` instead of the checkpoint's built-in VAE to avoid black or corrupted images.

## FaceDetailer / OOM note

Impact Pack's `FaceDetailer` runs into OOM reliably on DirectML because `torch-directml` caches compiled operator buffers for each unique `(W, H)` crop size and does not free them until the Python process exits.

What helps:
1. Optional `core.py` file: based on **`ComfyUI-Impact-Pack v8.28.3`** — do not drop it blindly over a different Impact Pack version. It only modifies `enhance_detail` (not `enhance_detail_for_animatediff`). On DirectML it resizes/pads crops to `pad_size x pad_size` (where `pad_size` is `max_size` rounded down to a multiple of 64) using `replicate` padding, sets the padded region of `noise_mask` to `0` when `noise_mask` is provided, and slices back after decode. Because of replicate padding and down-rounding to 64, boundary pixels are not strictly lossless.
2. Keep all `FaceDetailer` nodes on the same model/LoRA chain so the UNet is not unloaded and reloaded in the middle of a run.
3. Use `--fp16-vae`, enable tiled VAE decode, and turn off browser hardware acceleration to free some VRAM.
