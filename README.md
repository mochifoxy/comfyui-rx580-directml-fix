# ComfyUI v0.28.0 DirectML Fix (AMD RX 580 / RX 400–500 Polaris)

Cuts SDXL `1024x1024` sampling on an AMD Radeon RX 580 8 GB (`--directml` / `torch-directml` on Windows) from **`~15.8 s/it` to `~9.3 s/it`** (~41% faster, ~1.7x speedup) with visually identical output.
Fixes hardcoded `1 GB` VRAM detection, `"not enough GPU video memory"` (`OOM`) handling, and includes an optional Impact Pack `FaceDetailer` OOM workaround.

## As-is / No support

I made this for my own Windows RX 580 setup with AI help while trying to fix `ComfyUI` `--directml` slowdowns and OOM crashes. While debugging the OOMs, the AI ran benchmarks and found the `k == 1024` softmax and `baddbmm` bottlenecks on DirectML — I didn't know about them beforehand.

Everything here is shared **as-is, with no warranty and no technical support**. I'm not a PyTorch or DirectML developer and can't troubleshoot other people's drivers, hardware, or custom nodes. Back up your original files before copying anything and use at your own risk.

## Tested environment

Only tested on:
- ComfyUI `v0.28.0` (note: ComfyUI removed `--directml` in `v0.46.0`)
- Python `3.10.11`
- PyTorch `2.4.1` (`2.4.1+cpu`)
- `torch-directml 0.2.5.dev240914`
- AMD Radeon RX 580 8 GB on Windows

Intended for AMD Polaris cards (`RX 470`, `RX 480`, `RX 570`, `RX 580`, `RX 590` / `gfx803`) and other Windows GPUs still running `ComfyUI v0.28.0` with `--directml`. DirectML-specific paths are gated behind `directml_enabled` / `is_directml_enabled()` / `lowvram_available`. The 2D tiled VAE `mem_shape` calculation in `comfy/sd.py` applies to all backends (replacing the upstream `#TODO`). The VRAM tier thresholds in code cover `<7.5 GB`, `>=7.5 GB`, and `>=9.5 GB` cards, but I only tested on an 8 GB RX 580.

## End-to-end A/B benchmark (RX 580 8 GB, SDXL 1024x1024)

Same checkpoint (`waiIllustriousSDXL_v170`), VAE (`sdxl-vae-fp16-fix`), flags (`--directml --preview-method none --fp16-vae --cache-classic`), `euler`/`normal`, `cfg 5.5`, prompts, and seeds (`42` and `43`):

| Metric | Stock `v0.28.0` | Patched `v0.28.0` | Difference |
| --- | --- | --- | --- |
| Reported VRAM | `1024 MiB` | `8135.84 MiB` | Real DXGI VRAM |
| Text encoder device | `privateuseone:0` (GPU) | `cpu` | Keeps VRAM free for UNet |
| Image 1 CLIP encode | `11.00 s` | `4.41 s` | `-6.59 s` (first load) |
| Image 1 sampling (12 steps, seed 42) | `15.84 s/it` (`190 s`, call `201.14 s`) | `9.44 s/it` (`9.35 s/it` steady, `113 s`, call `118.35 s`) | **~41% faster** (`-82.79 s`) |
| Image 1 VAE decode | `8.99 s` (non-tiled) | `22.33 s` (auto-tiled) | `+13.34 s` |
| Image 2 CLIP encode | `1.47 s` | `4.57 s` | `+3.10 s` |
| Image 2 sampling (4 steps, seed 43) | `15.88 s/it` (`63 s`, call `65.89 s`) | `9.27 s/it` (`37 s`, call `37.74 s`) | **~42% faster** (`-28.15 s`) |
| Image 2 VAE decode | `8.83 s` (non-tiled) | `21.66 s` (auto-tiled) | `+12.83 s` |
| Models loaded after decode | `['AutoencoderKL']` (SDXL evicted) | `['AutoencoderKL', 'SDXL', 'SDXLClipModel']` | SDXL stays loaded (`3079.18 MiB` free) |
| Total wall time (both images) | `297.32 s` | `209.06 s` | **`-88.26 s`** |

- **Output difference (Image 1):** `mean_abs = 1.363/255` (fp16 rounding + tiled VAE blending; visually identical).
- **Tradeoff:** Tiled VAE decode is ~13 s slower per image than non-tiled, so the net win grows with step count (~`6.5 s/step` saved) and avoids unloading/reloading the UNet.

### Microbenchmarks (RX 580 8 GB, fp16, warmed up)

- `torch.baddbmm(torch.empty(1, 1, 1), q, kt, alpha=scale, beta=0)` vs `torch.bmm(q * scale, kt)`:
  - `(16, 512, 64) x (16, 64, 1024)`: `6.40 ms` -> `1.72 ms`
  - `(40, 512, 64) x (40, 64, 1024)`: `8.29 ms` -> `4.98 ms`
  - `(20, 512, 64) x (20, 64, 4096)`: `14.33 ms` -> `7.59 ms`
- `softmax(dim=-1)` on `(16, 512, 1024)` fp16:
  - Raw: `90.04 ms`
  - Padded `+1` with `torch.finfo(dtype).min` then sliced: `10.32 ms` (max diff `~1.5e-5` in fp16; `efficient_dot_product_attention` in fp32 matched CPU reference within `< 1e-4`, and `0.000000` on the no-mask test shape)

Numbers will vary with driver version, card, and workflow.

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
  - Falls back to `chunk_sizes[-1]` on DirectML when the loop does not match, computes `kv_chunk_size` from `mem_free_total` (rounded down to multiples of `256`, clamped to `[256, 4096]` and `k_tokens`), and changes `kv_chunk_size == 1024` to `768`.
- `comfy/sd.py`
  - Calculates 2D tiled VAE `memory_used` from tile dimensions (`64x64` latent decode / `512x512` pixel encode) instead of the full image size (skipping `handles_tiling` and `extra_1d_channel` VAEs).
  - On DirectML, goes straight to tiled VAE in `decode()` / `encode()` when current free VRAM (without unloading loaded models first) is below the full-image estimate + reserved VRAM.
  - Retries failed DirectML 2D tiled decode/encode with half-size tiles outside the `except` block so exception traceback references are released before `soft_empty_cache()`.

## Files

Copy these files over your `ComfyUI/` folder, or apply `comfyui_v0.28.0_directml.patch` with `git apply comfyui_v0.28.0_directml.patch`.

| Repo path | Destination |
| --- | --- |
| `comfy/model_management.py` | `ComfyUI/comfy/model_management.py` |
| `comfy/sd.py` | `ComfyUI/comfy/sd.py` |
| `comfy/ldm/modules/attention.py` | `ComfyUI/comfy/ldm/modules/attention.py` |
| `comfy/ldm/modules/sub_quadratic_attention.py` | `ComfyUI/comfy/ldm/modules/sub_quadratic_attention.py` |
| `comfyui_v0.28.0_directml.patch` | Unified diff of the 4 core files above |

Optional (Impact Pack `FaceDetailer` and Impact Subpack hand-detection workarounds):

| Repo path | Destination |
| --- | --- |
| `optional/custom_nodes/comfyui-impact-pack/modules/impact/core.py` | `ComfyUI/custom_nodes/comfyui-impact-pack/modules/impact/core.py` |
| `optional/custom_nodes/comfyui-impact-subpack/modules/subcore.py` | `ComfyUI/custom_nodes/comfyui-impact-subpack/modules/subcore.py` |

## Fresh install (Windows, Python 3.10)

```bat
git clone --branch v0.28.0 https://github.com/comfyanonymous/ComfyUI.git
cd ComfyUI
py -3.10 -m venv venv
venv\Scripts\activate
pip install torch-directml torchaudio==2.4.1 -r requirements.txt
git apply path\to\comfyui_v0.28.0_directml.patch
```

Pinning `torchaudio==2.4.1` matters: `torch-directml 0.2.5.dev240914` pins `torch==2.4.1` and `torchvision==0.19.1`, but does not constrain `torchaudio`, so without the pin `pip` resolves an incompatible newer `torchaudio` (e.g. `2.11.0`).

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

## License & Attribution

This repository is licensed under the **GNU General Public License v3.0** — see [LICENSE](LICENSE).

It contains modified files derived from:
- **ComfyUI** (`v0.28.0`, GPL-3.0) — `comfy/model_management.py`, `comfy/sd.py`, `comfy/ldm/modules/attention.py`, and `comfy/ldm/modules/sub_quadratic_attention.py` (original sub-quadratic attention implementation by Amin Rezaei / Alex Birch under the MIT license; upstream headers preserved).
- **ComfyUI-Impact-Pack** (`v8.28.3`, GPL-3.0) — `optional/custom_nodes/comfyui-impact-pack/modules/impact/core.py`.
- **ComfyUI-Impact-Subpack** (`v1.3.5`, AGPL-3.0) — `optional/custom_nodes/comfyui-impact-subpack/modules/subcore.py` (in `inference_bbox`, passes `imgsz=1280` when `"hand"` is in `model.names.values()` and `max(image.size) >= 1280`; full AGPL-3.0 text in `optional/custom_nodes/comfyui-impact-subpack/LICENSE.txt`).

Modifications were made in December 2026 for Windows DirectML (`torch-directml`) compatibility and performance.
