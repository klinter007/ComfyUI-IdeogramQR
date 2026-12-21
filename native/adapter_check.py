"""Validate the 34-block FP8 release before allocating model buffers."""
from contextlib import contextmanager
from pathlib import Path
import math


def _layout():
    yield "input.weight", "BF16", (4608, 129)
    yield "input.bias", "BF16", (4608,)
    for i in range(34):
        yield f"outputs.{i}.weight", "BF16", (4608, 4608)
        yield f"outputs.{i}.bias", "BF16", (4608,)
        prefix = f"blocks.{i}."
        for name, size in (
            ("adaln_modulation.bias", 18432),
            ("attention.norm_k.weight", 256), ("attention.norm_q.weight", 256),
            ("attention_norm1.weight", 4608), ("attention_norm2.weight", 4608),
            ("ffn_norm1.weight", 4608), ("ffn_norm2.weight", 4608),
        ):
            yield prefix + name, "BF16", (size,)
        for name, shape in (
            ("adaln_modulation", (18432, 512)), ("attention.o", (4608, 4608)),
            ("attention.qkv", (13824, 4608)), ("feed_forward.w1", (12288, 4608)),
            ("feed_forward.w2", (4608, 12288)), ("feed_forward.w3", (12288, 4608)),
        ):
            key = prefix + name + ".weight"
            yield key, "F8_E4M3", shape
            yield key + ".fp8_scale", "F32", ()


def validate(weights):
    if (weights.metadata() or {}).get("blocks", "34") != "34":
        raise ValueError("Expected a 34-block ControlNet.")
    layout = list(_layout())
    if set(weights.keys()) != {key for key, _, _ in layout}:
        raise ValueError("Missing or unexpected ControlNet keys.")
    for key, dtype, shape in layout:
        view = weights.get_slice(key)
        if view.get_dtype() != dtype or tuple(view.get_shape()) != shape:
            raise ValueError(f"Invalid shape or dtype for {key}.")
    for key, dtype, _ in layout:
        if dtype == "F32":
            scale = weights.get_tensor(key).item()
            if not math.isfinite(scale) or scale <= 0:
                raise ValueError(f"Invalid FP8 scale for {key}.")


@contextmanager
def open_adapter(path):
    from safetensors import safe_open

    path = Path(path)
    if path.suffix.lower() != ".safetensors" or not path.is_file():
        raise ValueError("Expected a local .safetensors ControlNet file.")
    with path.open("rb") as stream:
        length = int.from_bytes(stream.read(8), "little")
        if not 0 < length <= 1024 * 1024:
            raise ValueError("Unexpected ControlNet header size.")
    with safe_open(str(path), framework="pt", device="cpu") as weights:
        validate(weights)
        yield weights
