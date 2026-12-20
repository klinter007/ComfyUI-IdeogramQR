# Ideogram 4.6 QR ControlNet for ComfyUI

Load the adapter with **Ideogram QR ControlNet Loader**. Connect it, the native Ideogram model, its VAE and an RGB image to **Ideogram QR Apply ControlNet**. Send the resulting model to the guider. Use the regular text encoder for your prompt.

[ControlNet weights and original examples](https://huggingface.co/gili123123/ideogram-4.6-qr-controlnet) · [Official Ideogram 4.6 dev weights](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev) · [Python CLI for agents](native/README.md)

I trained the branch for these examples on four GPUs. The pictures use the 2,000-step checkpoint. The training guides were mostly binary maps made from photographs, with neutral gray for empty space.

I trained this version on all 34 blocks. That makes the adapter 10.43 GB. I had enough GPU time to test a few block layouts, but I still don’t know how many blocks a good QR needs. With more time, I’d train smaller branches on selected blocks and compare how often the images scan and how well the code fits into the scene.

## Place the code

Start with an opaque RGB canvas at the output resolution. Fill it with neutral gray (128, 128, 128). Put the complete black-and-white QR where the scene has a surface to carry it. Keep the three corner marks and their clear margins intact. Leave the unused canvas gray.

![The same QR moves between five positions on a neutral gray canvas](docs/qr-placement.gif)

Give the subject, its hands and any props space outside the code. Tell the model what material makes the dark and light areas. The optional [prompt enhancer](docs/prompt-enhancer.txt) helps with that. Scan the original PNG and compare the decoded text with your intended payload.

## Install and run

1. Use a ComfyUI build with native Ideogram 4.6 support. The original inference build was `de699d5f3fe0152b516a6542982941bd95267da8`. Place this folder in `ComfyUI/custom_nodes/`.
2. Install the BF16 diffusion model, Qwen3-VL text encoder and Flux2 VAE from the [official base components](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy) in their respective model folders. Put `ideogram46_qr_cn_02000_fp8.safetensors` in `models/controlnet/`.
3. Copy `workflows/sphynx-guide.png` into `ComfyUI/input/`. Restart ComfyUI and open `workflows/rickroll.json`. The API equivalent is `workflows/rickroll.api.json`. The graph reads canvas dimensions from the loaded image.
4. For your own image, load a prepared guide with dimensions divisible by 16 and use the same dimensions for sampling. For a QR, use black and white modules on an opaque neutral-gray RGB canvas (128, 128, 128). Position the complete code before loading the image. Give the main subject the free space and describe the material that carries the pattern.
5. The QR starter uses 12 Euler steps, CFG 1 and strength 1.24 on steps 2–10 inclusive. Scan the original output and compare the decoded text with your intended payload.

The adapter file is 9.72 GiB. Set resident blocks to zero to stream it from CPU memory. The original release samples ran on an H100 80 GB. Thanks to Luma for training compute and to Ideogram for the base weights. The code and weights have separate licenses.
