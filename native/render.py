"""Render an RGB guide with Ideogram 4.6 on CUDA. See native/README.md."""
import argparse
import copy
import json
import math
from contextlib import ExitStack
from pathlib import Path


def arguments():
    p = argparse.ArgumentParser(description=__doc__)
    p.add_argument('--base', required=True, help='Ideogram 4.6 dev model directory')
    p.add_argument('--adapter', type=Path, required=True)
    p.add_argument('--guide', type=Path, required=True)
    p.add_argument('--prompt', required=True)
    p.add_argument('--out', type=Path, required=True)
    p.add_argument('--seed', type=int, default=77105)
    p.add_argument('--steps', type=int, default=12)
    p.add_argument('--start', type=int, default=2, help='First guided step (1-based)')
    p.add_argument('--end', type=int, default=10, help='Last guided step (inclusive)')
    p.add_argument('--strength', type=float, default=1.24)
    a = p.parse_args()
    if not 1 <= a.start <= a.end <= a.steps or not math.isfinite(a.strength) or a.strength < 0:
        p.error('Expected 1 <= start <= end <= steps and a finite nonnegative strength.')
    if not a.prompt.strip() or a.out.exists():
        p.error('Supply a nonempty prompt and a new output filename.')
    return a


def render(a):
    if __package__:
        from .adapter_check import open_adapter
    else:
        from adapter_check import open_adapter
    with open_adapter(a.adapter) as weights:
        _render(a, weights)


def _render(a, weights):
    import torch
    import torch.nn.functional as F
    import numpy as np
    from PIL import Image
    from toolkit.config_modules import ModelConfig
    from extensions_built_in.diffusion_models.ideogram4.ideogram46 import Ideogram46Model

    with Image.open(a.guide) as image:
        width, height = image.size
        if width % 16 or height % 16:
            raise ValueError('Guide dimensions must be multiples of 16.')
        pixels = np.asarray(image.convert('L'), dtype=np.float32) / 255.0
    config = ModelConfig(arch='ideogram4.6', name_or_path=a.base, dtype='bf16',
                         quantize=False, quantize_te=False)
    model = Ideogram46Model('cuda:0', config, dtype='bf16')
    model.load_model()
    for module in (model.transformer, model.text_encoder, model.vae):
        module.eval().requires_grad_(False)
    device = model.device_torch
    backbone = model.transformer.to(device)
    if len(backbone.layers) != 34 or backbone.input_proj.in_features != 128:
        raise ValueError('Expected the native Ideogram 4.6 dev transformer.')
    if backbone.rotary_emb.inv_freq.dtype != torch.float32:
        model._rebuild_rope(backbone)
        backbone.rotary_emb.to(device)

    with torch.inference_mode(), ExitStack() as hooks:
        embeddings = model.get_prompt_embeds(a.prompt)
        vae_param = next(model.vae.parameters())
        guide = torch.from_numpy(pixels).to(vae_param.device)[None, None]
        rgb = (guide * 2 - 1).repeat(1, 3, 1, 1).to(vae_param)
        latent = model.encode_images(rgb).float()
        confidence = ((guide - .5).abs() / .28).clamp(0, 1)
        smooth = F.avg_pool2d(F.avg_pool2d(confidence, 15, 1, 7), 15, 1, 7)
        activity = F.interpolate(torch.maximum(.85 * confidence, smooth), latent.shape[-2:], mode='area')
        tokens = torch.cat((latent * activity, activity), dim=1).flatten(2).transpose(1, 2)
        n = tokens.size(1)
        dim = backbone.input_proj.out_features
        adapter = torch.nn.Module()
        adapter.input = torch.nn.Linear(129, dim, device=device, dtype=torch.bfloat16)
        adapter.blocks = torch.nn.ModuleList(copy.deepcopy(block) for block in backbone.layers)
        adapter.outputs = torch.nn.ModuleList(torch.nn.Linear(dim, dim, device=device, dtype=torch.bfloat16)
                                              for _ in backbone.layers)
        keys = set(weights.keys())
        state = adapter.state_dict()
        if {key for key in keys if not key.endswith('.fp8_scale')} != set(state):
            raise ValueError('Adapter keys do not match the 34-block release.')
        for name, target in state.items():
            value = weights.get_tensor(name)
            if name + '.fp8_scale' in keys:
                value = value.float() * weights.get_tensor(name + '.fp8_scale').float()
            target.copy_(value)
        adapter.eval()

        step = 0
        guided = reference = None
        def pre_block(index, args):
            nonlocal step, guided, reference
            hidden, *geometry = args
            if index == 0:
                step += 1
            if not a.start <= step <= a.end or a.strength == 0:
                return None
            with torch.autocast('cuda', dtype=torch.bfloat16):
                if index == 0:
                    def initial(t):
                        hint = adapter.input(t.to(device)).to(hidden)
                        return torch.cat((hidden[:, :-n], hidden[:, -n:] + hint), 1)
                    guided, reference = initial(tokens), initial(torch.zeros_like(tokens))
                layer, head = adapter.blocks[index], adapter.outputs[index]
                guided = layer(guided, *geometry)
                reference = layer(reference, *geometry)
                update = head(guided[:, -n:]).to(hidden) - head(reference[:, -n:]).to(hidden)
                hidden = torch.cat((hidden[:, :-n], hidden[:, -n:] + a.strength * update), 1)
            if index == len(backbone.layers) - 1:
                guided = reference = None
            return (hidden, *geometry)

        from functools import partial
        for index, block in enumerate(backbone.layers):
            def hook(module, args, *, index):
                return pre_block(index, args)
            hooks.callback(block.register_forward_pre_hook(partial(hook, index=index)).remove)
        output, = model.get_generation_pipeline()(embeddings, None, width=width, height=height,
                    num_inference_steps=a.steps, guidance_scale=1.,
                    generator=torch.Generator(device=device).manual_seed(a.seed))
        if step != a.steps:
            raise RuntimeError(f'Expected {a.steps} transformer calls, observed {step}.')
        a.out.parent.mkdir(parents=True, exist_ok=True)
        with a.out.open('xb') as f:
            output.save(f, format='PNG')
    print(json.dumps({'file': str(a.out), 'width': width, 'height': height, 'prompt': a.prompt,
                      'steps': a.steps, 'seed': a.seed, 'strength': a.strength, 'start': a.start, 'end': a.end}))


if __name__ == '__main__':
    render(arguments())
