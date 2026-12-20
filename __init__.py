"""Connect a spatial guide to native ComfyUI Ideogram 4.6 models."""


async def comfy_entrypoint():
    from .nodes import IdeogramQRExtension
    return IdeogramQRExtension()


__all__ = ["comfy_entrypoint"]
