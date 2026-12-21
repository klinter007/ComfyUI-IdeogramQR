"""Ideogram 4.6 spatial adapter for ComfyUI."""

from __future__ import annotations

import logging
import math

import torch
import torch.nn.functional as F
from .native.adapter_check import open_adapter

import comfy.model_management
import comfy.model_prefetch
import comfy.ops
from comfy.ldm.ideogram4.model import Ideogram4TransformerBlock

NUM_BLOCKS = 34
DIM = 4608
FFN = 12288
HEADS = 18
ADALN = 512
IN_CH = 129

# "auto" placement keeps the whole ControlNet on the GPU only on cards with at least this much VRAM,
# and only when that much is free on top of the bf16 copy (~19.5 GB).
AUTO_MIN_TOTAL_VRAM = 32 * 1024 ** 3
AUTO_HEADROOM = 6 * 1024 ** 3


class IdeogramQRControlNet:
    """CPU-resident scaled-fp8 weights + one reusable GPU work block."""

    def __init__(self, path: str, pin_memory: bool = True, release_cpu_copy: bool = False):
        self.path = path
        self.release_cpu_copy = release_cpu_copy
        self.cpu_released = False
        self.input_w = None  # (4608, 129) bf16
        self.input_b = None
        self.blocks = [dict() for _ in range(NUM_BLOCKS)]   # name -> (cpu tensor, fp8 scale or None)
        self.heads = [None] * NUM_BLOCKS                    # (weight, bias) bf16 cpu
        with open_adapter(path) as f:
            meta = f.metadata() or {}
            keys = set(f.keys())
            for k in sorted(keys):
                if k.endswith(".fp8_scale"):
                    continue
                t = f.get_tensor(k)
                scale = float(f.get_tensor(k + ".fp8_scale").item()) if (k + ".fp8_scale") in keys else None
                if pin_memory and torch.cuda.is_available():
                    try:
                        t = t.pin_memory()
                    except RuntimeError:
                        pin_memory = False
                if k == "input.weight":
                    self.input_w = t
                elif k == "input.bias":
                    self.input_b = t
                elif k.startswith("outputs."):
                    _, i, kind = k.split(".")
                    w, b = self.heads[int(i)] or (None, None)
                    self.heads[int(i)] = (t, b) if kind == "weight" else (w, t)
                elif k.startswith("blocks."):
                    _, i, name = k.split(".", 2)
                    self.blocks[int(i)][name] = (t, scale)
                else:
                    raise ValueError(f"Ideogram QR ControlNet: unexpected key {k}")
        if int(meta.get("blocks", NUM_BLOCKS)) != NUM_BLOCKS or self.input_w is None or any(h is None for h in self.heads):
            raise ValueError("Ideogram QR ControlNet: expected the 34-block moss34 checkpoint")
        if tuple(self.input_w.shape) != (DIM, IN_CH):
            raise ValueError(f"Ideogram QR ControlNet: input weight {tuple(self.input_w.shape)} != {(DIM, IN_CH)}")
        self.meta = meta
        self.pinned = pin_memory
        # bf16 size of everything the all-on-GPU mode keeps resident.
        n = sum(t.numel() for blk in self.blocks for t, _ in blk.values())
        n += sum(w.numel() + b.numel() for w, b in self.heads) + self.input_w.numel() + self.input_b.numel()
        self.full_gpu_bytes = n * 2
        self.gpu_heads = None     # [(weight, bias)] bf16 on the GPU once every block is resident
        self.gpu_input = None
        self.work = None          # GPU Ideogram4TransformerBlock, created on first use
        self.work_device = None
        self.resident = {}        # block index -> {name: bf16 gpu tensor} (optional speed-up)
        logging.info("Ideogram QR ControlNet loaded to CPU RAM (pinned=%s)", pin_memory)

    # ---- GPU side -----------------------------------------------------------------------------------------
    def _ensure_work(self, device):
        if self.work is None or self.work_device != device:
            if self.cpu_released:
                raise RuntimeError("Ideogram QR ControlNet: the CPU copy was released, so it cannot move to "
                                   f"{device}. Reload the ControlNet (turn off release_cpu_copy).")
            blk = Ideogram4TransformerBlock(DIM, FFN, HEADS, 1e-5, ADALN, dtype=torch.bfloat16, device=device,
                                            operations=comfy.ops.manual_cast)
            # Current ComfyUI leaves Linear weights unset until load_state_dict.
            # Materialize one reusable block through its normal loading interface.
            first = {name: self._dequant(t, scale, device)
                     for name, (t, scale) in self.blocks[0].items()}
            blk.load_state_dict(first, strict=True, assign=True)
            blk.eval().requires_grad_(False)
            self.work_params = dict(blk.named_parameters())
            missing = set(self.work_params) ^ set(self.blocks[0])
            if missing:
                raise ValueError(f"Ideogram QR ControlNet: block key mismatch {sorted(missing)[:6]}")
            self.work, self.work_device = blk, device
            self.resident = {}
            self.gpu_heads = self.gpu_input = None
        return self.work

    def _dequant(self, t, scale, device):
        g = t.to(device, non_blocking=self.pinned)
        if scale is None:
            return g.to(torch.bfloat16)
        return (g.float() * scale).to(torch.bfloat16)

    def _load_block(self, i, device):
        if i in self.resident:
            src = self.resident[i]
            for name, p in self.work_params.items():
                p.data.copy_(src[name])
            return
        for name, p in self.work_params.items():
            t, scale = self.blocks[i][name]
            p.data.copy_(self._dequant(t, scale, device))

    def make_resident(self, count, device):
        """Keep exactly the first `count` blocks dequantized on the GPU (bf16, ~0.53 GB each), freeing any
        beyond that so they stream from the CPU copy again. With all 34, the output heads and input
        projection stay on the GPU too. Once the CPU copy is released, everything stays resident."""
        self._ensure_work(device)
        if self.cpu_released:
            return
        count = max(0, min(int(count), NUM_BLOCKS))
        trimmed = False
        if count < NUM_BLOCKS and self.gpu_heads is not None:
            self.gpu_heads = self.gpu_input = None
            trimmed = True
        for i in [i for i in self.resident if i >= count]:
            del self.resident[i]
            trimmed = True
        if trimmed:
            comfy.model_management.soft_empty_cache()
        for i in range(count):
            if i not in self.resident:
                self.resident[i] = {n: self._dequant(t, s, device) for n, (t, s) in self.blocks[i].items()}
        if count == NUM_BLOCKS and self.gpu_heads is None:
            bf = torch.bfloat16
            self.gpu_heads = [(w.to(device, bf), b.to(device, bf)) for w, b in self.heads]
            self.gpu_input = (self.input_w.to(device, bf), self.input_b.to(device, bf))
        if count == NUM_BLOCKS and self.release_cpu_copy:
            self.blocks = self.heads = None
            self.input_w = self.input_b = None
            self.cpu_released = True
            logging.info("Ideogram QR ControlNet: all blocks on %s, CPU copy released", device)

    def _gpu_bytes(self, device):
        """bf16 bytes this ControlNet already holds on `device`."""
        if self.work_device != device:
            return 0
        n = sum(t.numel() for blk in self.resident.values() for t in blk.values())
        if self.gpu_heads is not None:
            n += sum(w.numel() + b.numel() for w, b in self.gpu_heads)
            n += sum(t.numel() for t in self.gpu_input)
        return n * 2

    def resident_plan(self, placement, resident_blocks, device):
        """How many blocks to keep on the GPU for this step.
        manual: exactly resident_blocks. auto: all 34 when the card has >= 32 GB and the rest of the copy
        fits in free VRAM with headroom to spare (re-checked every run, so a resident copy falls back to
        resident_blocks when VRAM gets tight). With the CPU copy released, all 34: nothing to stream from."""
        if self.cpu_released:
            plan = NUM_BLOCKS
        elif placement != "auto" or device.type != "cuda":
            plan = int(resident_blocks)
        else:
            total = comfy.model_management.get_total_memory(device)
            free = comfy.model_management.get_free_memory(device)
            need = self.full_gpu_bytes - self._gpu_bytes(device) + AUTO_HEADROOM
            plan = NUM_BLOCKS if total >= AUTO_MIN_TOTAL_VRAM and free >= need else int(resident_blocks)
            if plan != getattr(self, "_last_plan", None):
                logging.info("Ideogram QR ControlNet: auto placement keeps %d of %d blocks on the GPU "
                             "(%.1f GB free, %.1f GB needed for all)", plan, NUM_BLOCKS,
                             free / 1024 ** 3, need / 1024 ** 3)
        self._last_plan = plan
        return plan

    def release_gpu(self):
        if self.cpu_released:
            return  # the GPU copy is the only copy
        self.gpu_heads = self.gpu_input = None
        self.work = None
        self.work_device = None
        self.work_params = {}
        self.resident = {}

    @torch.no_grad()
    def branch_raw(self, tokens, hidden, attn_mask, freqs_cis, adaln, transformer_options, tare=True,
                   batched=True):
        """Unit-scale residuals {0..33: (B, N, D)} for the image tokens. """
        dev, dt = hidden.device, hidden.dtype
        work = self._ensure_work(dev)
        n = tokens.shape[1]
        B = hidden.shape[0]
        tok = tokens.to(dev, dt)
        if tok.shape[0] != B:
            tok = tok.expand(B, -1, -1)
        w_in, b_in = self.gpu_input or (self.input_w, self.input_b)
        w_in = w_in.to(dev, dt, non_blocking=self.pinned)
        b_in = b_in.to(dev, dt, non_blocking=self.pinned)
        hint_g = F.linear(tok, w_in, b_in)
        states = [torch.cat((hidden[:, :-n], hidden[:, -n:] + hint_g), dim=1)]
        if tare:
            hint_z = b_in.view(1, 1, -1).expand(B, n, -1)
            states.append(torch.cat((hidden[:, :-n], hidden[:, -n:] + hint_z), dim=1))
        del hint_g

        def rep(x, k):
            if x is None or k == 1 or not torch.is_tensor(x) or x.shape[0] != B:
                return x
            return x.repeat(k, *([1] * (x.ndim - 1)))

        k = len(states)
        if batched and k > 1:
            state = torch.cat(states, dim=0)
            mask_k, adaln_k = rep(attn_mask, k), rep(adaln, k)
        result = {}
        for i in range(NUM_BLOCKS):
            self._load_block(i, dev)
            hw, hb = (self.gpu_heads or self.heads)[i]
            hw = hw.to(dev, dt, non_blocking=self.pinned)
            hb = hb.to(dev, dt, non_blocking=self.pinned)
            if batched and k > 1:
                state = work(state, mask_k, freqs_cis, adaln_k, transformer_options=transformer_options)
                out = F.linear(state[:, -n:], hw, hb)
                result[i] = out[:B] - out[B:] if tare else out
            else:
                outs = []
                for j in range(k):
                    states[j] = work(states[j], attn_mask, freqs_cis, adaln, transformer_options=transformer_options)
                    outs.append(F.linear(states[j][:, -n:], hw, hb))
                result[i] = outs[0] - outs[1] if tare else outs[0]
            del hw, hb
        return result


def load_controlnet(path, pin_memory=True, release_cpu_copy=False):
    return IdeogramQRControlNet(path, pin_memory=pin_memory, release_cpu_copy=release_cpu_copy)


# ---- guide encoding --------------------------------------------------------------------------------------
@torch.no_grad()
def encode_guide_tokens(model_patcher, vae, cmap_01):
    """Encode a full-canvas guide in image-token order."""
    cmap = cmap_01.cpu().float().unsqueeze(1)                                  # (1,1,H,W)
    rgb = cmap.repeat(1, 3, 1, 1).movedim(1, -1)                         # comfy IMAGE (1,H,W,3)
    lat = vae.encode(rgb).float()                                        # (1,128,H/16,W/16)
    base = model_patcher.model
    lat = base.process_latent_in(lat.cpu()).float()
    h_lat, w_lat = lat.shape[-2:]
    conf = torch.clamp((cmap - 0.5).abs() / 0.28, 0.0, 1.0)
    conf_soft = F.avg_pool2d(conf, kernel_size=15, stride=1, padding=7)
    conf_soft = F.avg_pool2d(conf_soft, kernel_size=15, stride=1, padding=7)
    active = F.interpolate(torch.maximum(conf * 0.85, conf_soft), size=(h_lat, w_lat), mode="area")
    lat = lat * active
    dm = base.diffusion_model
    tok = dm._img_to_tokens(lat)                                         # (1, N, 128) in the model's order
    act = active.flatten(2).transpose(1, 2)                              # (1, N, 1) row-major, same grid order
    return torch.cat([tok, act], dim=-1)


# ---- schedule --------------------------------------------------------------------------------------------
def build_schedule(steps, peak, first_step, last_step, curve):
    """ideogram_studio_worker.build_schedule: 1-based steps, flat (manual_flat) or cosine manual_fade."""
    first = max(1, min(steps, int(first_step)))
    last = max(first, min(steps, int(last_step)))
    span = max(1, last - first)
    out = []
    for s in range(1, steps + 1):
        if s < first or s > last or peak <= 0:
            out.append(0.0)
        elif curve == "manual_fade" and last > first:
            t = (s - first) / span
            out.append(round(peak * (0.20 + 0.80 * 0.5 * (1.0 + math.cos(math.pi * t))), 5))
        else:
            out.append(round(peak, 5))
    return out


class PreBlockPatch:
    """Installed as forward of every transformer layer. Residual i is added before layer i runs."""

    def __init__(self, cn: IdeogramQRControlNet, tokens, strength, first_step, last_step, curve, tare,
                 resident_blocks=0, batched=True, placement="manual"):
        self.cn, self.tokens = cn, tokens
        self.strength, self.first, self.last, self.curve = float(strength), int(first_step), int(last_step), curve
        self.tare, self.resident_blocks, self.batched = bool(tare), int(resident_blocks), bool(batched)
        self.placement = placement
        self.residuals = {}
        

    def scale_for(self, to):
        sigmas, cur = to.get("sample_sigmas"), to.get("sigmas")
        if sigmas is None or cur is None:
            raise RuntimeError("Sampler did not supply the sigma schedule for QR control")
        sigmas = sigmas.to(cur.device).float()
        steps = len(sigmas) - 1
        idx = int(torch.argmin((sigmas - cur.float().max()).abs()).item())
        return build_schedule(steps, self.strength, self.first, self.last, self.curve)[min(idx, steps - 1)]

    def wrap(self, layer, index):
        orig = type(layer).forward

        def forward(x, attn_mask, freqs_cis, adaln_input, transformer_options={}):
            n = self.tokens.shape[1]
            if index == 0:
                self.residuals = {}
                scale = self.scale_for(transformer_options)
                if abs(scale) > 1e-6:
                    if x.shape[1] < n:
                        raise RuntimeError("Ideogram QR ControlNet: control map size does not match the latent size")
                    with comfy.model_prefetch.pause_malloc_graph():
                        count = self.cn.resident_plan(self.placement, self.resident_blocks, x.device)
                        self.cn.make_resident(count, x.device)
                        raw = self.cn.branch_raw(self.tokens, x, attn_mask, freqs_cis, adaln_input,
                                                 transformer_options, tare=self.tare, batched=self.batched)
                        self.residuals = {i: r.mul_(scale) for i, r in raw.items()}
                        del raw
            delta = self.residuals.pop(index, None)
            if delta is not None:
                x = torch.cat((x[:, :-n], x[:, -n:] + delta), dim=1)
            return orig(layer, x, attn_mask, freqs_cis, adaln_input, transformer_options=transformer_options)

        return forward


def apply_controlnet(model, cn, tokens, strength, first_step, last_step, curve, tare, resident_blocks=0,
                     placement="manual"):
    dm = model.get_model_object("diffusion_model")
    if getattr(dm, "ref_latent_proj", None) is None or len(getattr(dm, "layers", [])) != NUM_BLOCKS or getattr(dm.input_proj, "in_features", None) != 128:
        raise ValueError("Ideogram QR Apply ControlNet: needs a native Ideogram 4.6 model (34 layers, 128 channels)")
    m = model.clone()
    patch = PreBlockPatch(cn, tokens, strength, first_step, last_step, curve, tare, resident_blocks,
                          placement=placement)
    for i, layer in enumerate(dm.layers):
        m.add_object_patch(f"diffusion_model.layers.{i}.forward", patch.wrap(layer, i))
    return m
