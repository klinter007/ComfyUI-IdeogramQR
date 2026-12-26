"""Native ComfyUI nodes for the Ideogram 4.6 QR adapter."""
from __future__ import annotations

import torch
from typing_extensions import override

import folder_paths
from comfy_api.latest import ComfyExtension, io

from .controlnet import apply_controlnet, encode_guide_tokens, load_controlnet

CONTROLNET = io.Custom("IDEOGRAM_QR_CONTROLNET")
CAT = "Ideogram QR"


class IdeogramQRControlNetLoader(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="IdeogramQRControlNetLoader", display_name="Ideogram QR ControlNet Loader", category=CAT,
            description="Loads the 34-block Ideogram 4.6 QR ControlNet (scaled fp8) into CPU RAM (~9.7 GB). "
                        "Blocks stream to the GPU one at a time during sampling.",
            inputs=[
                io.Combo.Input("controlnet_name", options=folder_paths.get_filename_list("controlnet"),
                               default="ideogram46_qr_cn_02000_fp8.safetensors"),
                io.Boolean.Input("pin_memory", default=True, advanced=True,
                                 tooltip="Pinned CPU RAM: faster block streaming."),
                io.Boolean.Input("release_cpu_copy", default=False, optional=True, advanced=True,
                                 tooltip="Free the CPU RAM copy once all 34 blocks are on the GPU (~9.7 GB). "
                                         "Only takes effect when every block becomes resident."),
            ],
            outputs=[CONTROLNET.Output(display_name="controlnet")],
        )

    @classmethod
    def execute(cls, controlnet_name, pin_memory=True, release_cpu_copy=False) -> io.NodeOutput:
        return io.NodeOutput(load_controlnet(folder_paths.get_full_path_or_raise("controlnet", controlnet_name),
                                             pin_memory=pin_memory, release_cpu_copy=release_cpu_copy))


class IdeogramQRApplyControlNet(io.ComfyNode):
    @classmethod
    def define_schema(cls):
        return io.Schema(
            node_id="IdeogramQRApplyControlNet", display_name="Ideogram QR Apply ControlNet", category=CAT,
            description="Connect an RGB guide to a native Ideogram 4.6 model.",
            inputs=[
                io.Model.Input("model"), CONTROLNET.Input("controlnet"),
                io.Vae.Input("vae", tooltip="flux2-vae encodes the control map."),
                io.Image.Input("control_map", tooltip="Full-canvas RGB guide. Use equal RGB channels for grayscale values."),
                io.Float.Input("strength", default=1.24, min=0.0, max=2.4, step=0.01),
                io.Int.Input("first_step", default=2, min=1, max=200, tooltip="1-based first guided step."),
                io.Int.Input("last_step", default=10, min=1, max=200, tooltip="1-based last guided step."),
                io.Combo.Input("curve", options=["flat", "manual_fade"], default="flat"),
                io.Boolean.Input("qr_invert", default=False,
                                 tooltip="Swap dark and light modules; the neutral background stays neutral."),
                io.Int.Input("resident_blocks", default=0, min=0, max=34, advanced=True,
                             tooltip="Keep this many ControlNet blocks on the GPU (~0.53 GB each) for speed. "
                                     "0 = stream all blocks from CPU RAM."),
                io.Combo.Input("gpu_placement", options=["auto", "manual"], default="auto", optional=True,
                               advanced=True,
                               tooltip="auto: keep all 34 blocks on the GPU when it has at least 32 GB and ~25 GB "
                                       "free, otherwise use resident_blocks. manual: always use resident_blocks."),
            ],
            outputs=[io.Model.Output()],
        )

    @classmethod
    def execute(cls, model, controlnet, vae, control_map, strength, first_step, last_step, curve, qr_invert,
                resident_blocks=0, gpu_placement="auto") -> io.NodeOutput:
        cmap = control_map[:1, :, :, :3].mean(dim=-1)  # (1,H,W)
        if cmap.shape[1] % 16 or cmap.shape[2] % 16:
            raise ValueError("Ideogram QR Apply ControlNet: control map width and height must be multiples of 16")
        if qr_invert:
            cmap = torch.where((cmap - 0.5).abs() < 0.005, cmap, 1.0 - cmap)
        tokens = encode_guide_tokens(model, vae, cmap)
        return io.NodeOutput(apply_controlnet(model, controlnet, tokens, strength, first_step, last_step, curve,
                                              True, resident_blocks, placement=gpu_placement))


class IdeogramQRExtension(ComfyExtension):
    @override
    async def get_node_list(self) -> list[type[io.ComfyNode]]:
        return [IdeogramQRControlNetLoader, IdeogramQRApplyControlNet]
