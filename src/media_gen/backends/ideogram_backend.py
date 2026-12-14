"""Ideogram 4.6 Dev: the official BF16 pipeline on Apple Silicon."""

from __future__ import annotations

from collections.abc import Callable
from typing import Any

import torch
from ideogram4 import PRESETS_4_6, Ideogram4_6Pipeline, Ideogram4_6PipelineConfig
from ideogram4.scheduler import get_schedule_for_resolution
from PIL import Image

from media_gen.backends.image import encode


class IdeogramBackend:
    def __init__(self, spec: dict[str, Any]):
        if not torch.backends.mps.is_available():
            raise RuntimeError("Ideogram 4.6 Dev requires PyTorch MPS")
        self.pipeline = Ideogram4_6Pipeline.from_pretrained(
            config=Ideogram4_6PipelineConfig(weights_repo=spec["paths"][0]),
            device="mps",
            dtype=torch.bfloat16,
        )

    def run(self, params: dict[str, Any], progress: Callable[[float], None]) -> dict[str, Any]:
        references = []
        for path in params.get("image_paths", []):
            with Image.open(path) as image:
                references.append(image.convert("RGB"))

        width, height = params["width"], params["height"]
        preset = PRESETS_4_6["V4_6_TURBO_12"]
        schedule = get_schedule_for_resolution(
            (height, width), known_mean=preset.mu, std=preset.std, alpha=preset.alpha
        )

        # The pinned pipeline reads each schedule value with .item(). Evaluate just these
        # scalars on CPU: the schedule uses float64, unsupported on MPS (upstream issue #24).
        def cpu_schedule(t):
            return schedule(t.cpu())

        images = []
        for index in range(params["n"]):
            (generated,) = self.pipeline(
                params["prompt"],
                reference_images=[references],
                width=width,
                height=height,
                num_steps=params["steps"],
                seed=params["seed"] + index,
                schedule=cpu_schedule,
            )
            images.append(encode(generated, params["output_format"], params.get("output_compression")))
            torch.mps.empty_cache()
            progress(100 * (index + 1) / params["n"])
        return {"images": images, "seed": params["seed"]}
