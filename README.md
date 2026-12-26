# QR ControlNet for Ideogram 4.6

[Download the ControlNet-HF](https://huggingface.co/gilibenshahar/ideogram-4.6-qr-controlnet) · [Python without ComfyUI](native/README.md) · [Agent skill](native/SKILL.md) · [Example prompts and images](https://huggingface.co/gilibenshahar/ideogram-4.6-qr-controlnet#examples)

Remember those stylized QR code generators we had in the early days of AI image generation? And how people later used that same ControlNet to create optical illusions and even drive video transitions?

Pepperidge Farm remembers...

[![Trollface hidden in the rice and fillings of a sushi roll](docs/sushi-roll-material.png)](docs/sushi-roll-material.png?raw=true)

I've been trying to train a ControlNet like that since forever. And what do you know, Ideogram released their model and, thanks to agentic coding and some elbow grease, it actually worked!

I'm including two workflows using the same ControlNet. One for [QR codes](#place-the-code), which I hope catches on so we can stop scanning boring black-and-white boxes all day... and one for [optical illusions](#hide-an-image).

## Pick how you want to run it

I made [two ComfyUI workflows](workflows/) and a [skill for coding agents](native/SKILL.md). The skill runs the ControlNet directly in Python without ComfyUI. You can also [run the script yourself](native/README.md). Both paths use the same weights and take a guide and a prompt.

## Install in ComfyUI

1. Put this repository in `ComfyUI/custom_nodes/ComfyUI-IdeogramQR`. Use ComfyUI with native Ideogram 4.6 support. I used [this revision](https://github.com/Comfy-Org/ComfyUI/tree/de699d5f3fe0152b516a6542982941bd95267da8).
2. Get the [Ideogram components](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev-Comfy) and the [ControlNet weights](https://huggingface.co/gilibenshahar/ideogram-4.6-qr-controlnet/tree/main). The workflows look for these files under `ComfyUI/models/`.

| Folder | File |
| --- | --- |
| diffusion_models | `ideogram_4.6_bf16.safetensors` |
| text_encoders | `qwen3vl_8b_int8_convrot.safetensors` |
| vae | `flux2-vae.safetensors` |
| controlnet | `ideogram46_qr_cn_02000_fp8.safetensors` |

3. Copy both PNGs from [workflows](workflows/) into `ComfyUI/input/`. Restart ComfyUI and open either workflow. If a filename differs, select your file in the corresponding loader.

| Workflow | Guide | Strength | Active steps out of 12 | API |
| --- | --- | --- | --- | --- |
| [QR on a tiled wall](workflows/rickroll.json) | [QR](workflows/sphynx-guide.png) | 1.24 | 2–10 | [JSON](workflows/rickroll.api.json) |
| [Spiral town](workflows/spiral.json) | [Spiral](workflows/spiral-wide.png) | 0.70 | 1–7 | [JSON](workflows/spiral.api.json) |

The pack adds two nodes. **Ideogram QR ControlNet Loader** loads the adapter. **Ideogram QR Apply ControlNet** takes that adapter, the model, the VAE and your guide image. Connect its output to the guider. Both workflows use Euler, CFG 1 and the dimensions of the loaded guide.

## Place the code

[![A ginger cat above a scannable QR code made of indigo and ivory quilt patches](docs/indigo-quilt.png)](docs/indigo-quilt.png?raw=true)

[Open the original quilt PNG](docs/indigo-quilt.png?raw=true) and scan the fabric. Both ZXing and Apple Vision read the same Instagram Reel. I used strength 1.24 on steps 2–10 of 12.

![The same QR in five positions on a neutral gray canvas](docs/qr-placement.gif)

Make an opaque RGB image at the output resolution. Use dimensions divisible by 16. Fill the canvas with RGB (128, 128, 128) and place the complete black and white QR on it. Keep the clear margin around the code. Leave the rest gray.

I give the subject room outside the QR. If the cat is on the left and the code is on the right, I describe a wall on the right and what the tiles are made of. The [optional prompt enhancer](docs/prompt-enhancer.txt) can do that part for you. Paste it into an LLM with your idea and the placement.

Scan the original PNG and check the destination. Check again after resizing or uploading it. Some of my favorite images don’t scan.

## Hide an image

[![The Ideogram wordmark hidden in a lagoon of flamingos](docs/flamingo-lagoon-middle.png)](docs/flamingo-lagoon-middle.png?raw=true)

Squint at the flamingos. The Ideogram logo and lettering were in the guide. I left them out of the prompt.

[![A man with a curled moustache hidden in the autumn trees of the Dolomites](docs/alpine-larches-middle.png)](docs/alpine-larches-middle.png?raw=true)

Same settings, different guide. The moustache is in the trees. I used strength 0.9 on steps 1–7 of 12 for the landscape, the flamingos and the sushi roll.

For the spiral, I described a town. I left the spiral out of the prompt. Try setting strength to zero and running the same seed again.

For a face, give the features enough room to read at thumbnail size. I liked 0.8 on steps 1–11 for the poppies. Small lettering and simple logos were less predictable for me.

## Hardware and memory

The ControlNet weighs 10.43 GB (FP8). I ran inference on a single H100 80 GB. I haven't tested the minimum VRAM requirements yet.

By default the ControlNet sits in CPU RAM and streams to the GPU one block at a time. On cards with at least 32 GB and about 25 GB free, the Apply node's `gpu_placement` (advanced, default `auto`) keeps all 34 blocks on the GPU instead, which removes the per-step transfers. Smaller cards stream as before. Set it to `manual` to always use `resident_blocks`. With everything on the GPU, the loader's `release_cpu_copy` frees the ~9.7 GB RAM copy.

All the examples here were generated using the 2,000-step checkpoint. There's definitely room for improvement, especially around memory usage. I'd be happy, and proud, to see someone take this further.

## Credits

[QR Code Monster by Monster Labs](https://huggingface.co/monster-labs/control_v1p_sd15_qrcode_monster) was the inspiration for this project. Thanks to the authors of the [original ControlNet paper](https://arxiv.org/abs/2302.05543) for the architecture.

I built the training code on top of the Ideogram implementation in [Ostris’s AI Toolkit](https://github.com/ostris/ai-toolkit/tree/636907df1ccc026bc2ac7f64b020378bfdacc339). The nodes use [ComfyUI’s native Ideogram support](https://github.com/Comfy-Org/ComfyUI).

Thanks to [Luma](https://lumalabs.ai/) for letting me train this and providing the GPUs, and to [Ideogram](https://github.com/ideogram-oss/ideogram4.6) for releasing the weights.

And thanks to [Banodoco](https://x.com/banodoco) for being the best community for open-source GenAI nerds.

The [code license](LICENSE) and [model agreement](https://huggingface.co/gilibenshahar/ideogram-4.6-qr-controlnet/blob/main/LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL) are separate.

Gili Ben Shahar · [Portfolio](https://kbb.co.il/) · [Instagram](https://www.instagram.com/gilibenshahar/) · [X](https://x.com/GiliBenShahar) · [LinkedIn](https://www.linkedin.com/in/gilibenshahar/)
