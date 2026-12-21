---
name: ideogram-qr
description: Run the Ideogram 4.6 QR ControlNet from Python on CUDA using a prepared guide and a scene prompt. Use for QR images and hidden-image illusions without ComfyUI.
---

# Ideogram QR

Use the bundled `render.py` and [setup instructions](README.md). Keep render.py, adapter_check.py, this file and the README together. Resolve script paths relative to this file. If installed separately, use absolute paths to the models, guide and AI Toolkit checkout.

1. Check that the CUDA environment has the pinned AI Toolkit dependencies and access to the base model, text encoder and adapter. Verify the adapter against the supplied SHA256SUMS. If a required file is missing, identify it before rendering.
2. Take an opaque RGB or grayscale guide with both dimensions divisible by 16. Render at the guide dimensions. Preserve its geometry. Ask for a prepared guide if missing. For a QR, use the complete code with clear margins on RGB (128, 128, 128). Leave the unused canvas gray.
3. Pass a supplied final prompt verbatim. When asked to write one, describe the materials and give the subject space outside the QR. For an illusion, describe the scene and let the guide supply the hidden image.
4. Respect supplied settings. Otherwise start with 12 steps, strength 1.24 on steps 2–10 for QR, or 0.70 on steps 1–7 for the spiral. Choose a fixed seed and a new output filename. The script uses CFG 1.

Run from the native directory with the paths and parameters set in the environment.

```bash
PYTHONPATH="$TOOLKIT" python render.py --base "$BASE" --adapter "$ADAPTER" \
  --guide "$GUIDE" --prompt "$PROMPT" --out "$OUT" --seed "$SEED" \
  --steps "$STEPS" --strength "$STRENGTH" --start "$FIRST" --end "$LAST"
```

Return the native PNG path and the settings from the last JSON line. For a QR, compare the decoded payload of that PNG to the expected payload. Report which readers were used and any missing verification. Keep the original output untouched.
