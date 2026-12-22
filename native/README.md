# Python inference for agents

Run [render.py](render.py) directly on a CUDA GPU using the [pinned AI Toolkit Ideogram implementation](https://github.com/ostris/ai-toolkit/tree/636907df1ccc026bc2ac7f64b020378bfdacc339). There is no ComfyUI process, workflow server or HTTP endpoint to start. The prompt is passed directly to the native text encoder.

## Set up

Use Python 3.12 and a CUDA-enabled PyTorch environment. Follow the installation instructions in the pinned AI Toolkit checkout, including its dependencies and submodules. For a headless Linux container supply OpenCV with its system libraries or install the headless build. Use an account with access to the [official Ideogram 4.6 dev base weights](https://huggingface.co/ideogram-ai/Ideogram-4.6-dev). The runtime also needs AI Toolkit’s configured text encoder in the Hugging Face cache or permission to fetch it. Obtain the adapter from the [ControlNet model repository](https://huggingface.co/gilibenshahar/ideogram-4.6-qr-controlnet).

From the root of the connector repository, with the toolkit environment active:

```bash
git clone --recursive https://github.com/ostris/ai-toolkit.git ai-toolkit
git -C ai-toolkit checkout 636907df1ccc026bc2ac7f64b020378bfdacc339
git -C ai-toolkit submodule update --init --recursive
hf download ideogram-ai/Ideogram-4.6-dev --local-dir models/Ideogram-4.6-dev
hf download gilibenshahar/ideogram-4.6-qr-controlnet ideogram46_qr_cn_02000_fp8.safetensors SHA256SUMS Notice.txt LICENSE-IDEOGRAM-4-6-NON-COMMERCIAL --local-dir models
(cd models && shasum -a 256 -c SHA256SUMS)
PYTHONPATH="$PWD/ai-toolkit" python native/render.py \
  --base models/Ideogram-4.6-dev \
  --adapter models/ideogram46_qr_cn_02000_fp8.safetensors \
  --guide workflows/sphynx-guide.png \
  --prompt "A Sphynx leans in from the left beside a glossy wall of black and ivory tiles." \
  --seed 77105 --steps 12 --start 2 --end 10 --strength 1.24 \
  --out sample.png
```

Supply one opaque, full-canvas grayscale or RGB guide with both dimensions divisible by 16. An agent can invoke this command as a subprocess and read the final JSON line for the output path, exact prompt and settings. The output is a native PNG. Use a new filename for each run. The sample prompt is a short starting point; the [model card](https://huggingface.co/gilibenshahar/ideogram-4.6-qr-controlnet) includes exact prompts and the original scannable quilt.
