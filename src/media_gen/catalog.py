"""The curated models and the pinned files each one is built from."""

from __future__ import annotations

import hashlib
import json
from dataclasses import dataclass, field
from functools import cache
from importlib import resources
from pathlib import Path
from typing import Any, Literal

COMPLETE_MARKER = ".media-gen-complete"


@dataclass(frozen=True)
class ManifestFile:
    path: str
    size: int
    sha256: str | None = None
    git_sha1: str | None = None


@dataclass(frozen=True)
class Manifest:
    name: str
    repo_id: str
    revision: str
    files: tuple[ManifestFile, ...]
    digest: str

    @property
    def total_bytes(self) -> int:
        return sum(f.size for f in self.files)

    def directory(self, models_dir: Path) -> Path:
        return models_dir / self.repo_id.replace("/", "--") / self.revision

    def is_installed(self, models_dir: Path) -> bool:
        marker = self.directory(models_dir) / COMPLETE_MARKER
        try:
            return json.loads(marker.read_text()).get("digest") == self.digest
        except (OSError, ValueError):
            return False


@cache
def manifest(name: str) -> Manifest:
    raw = resources.files("media_gen.manifests").joinpath(f"{name}.json").read_bytes()
    data = json.loads(raw)
    if data.get("schema") != 1:
        raise ValueError(f"manifest {name}: unsupported schema {data.get('schema')!r}")
    files = tuple(ManifestFile(**f) for f in data["files"])
    for f in files:
        if (f.sha256 is None) == (f.git_sha1 is None):
            raise ValueError(f"manifest {name}: {f.path} needs exactly one of sha256 or git_sha1")
        if f.path.startswith("/") or ".." in Path(f.path).parts:
            raise ValueError(f"manifest {name}: unsafe path {f.path!r}")
    return Manifest(
        name=name,
        repo_id=data["repo_id"],
        revision=data["revision"],
        files=files,
        digest=hashlib.sha256(raw).hexdigest(),
    )


@dataclass(frozen=True)
class AdapterFormat:
    """The LoRA adapters a model accepts (src/media_gen/custom.py): pairs that patch one of its files."""

    # The base pack's file the adapters patch, and the key prefix the engine strips as it loads it.
    weights: str
    prefix: str
    # The engine's LoRA key renaming, applied in order to every key containing the first string.
    renames: tuple[tuple[str, str], ...]
    # Unified memory beyond the base model's floor (and the adapter's own size) for fusing it in.
    fusion_gib: int
    # When the engine reads only the keys it names, instead of renaming any key: a regular expression
    # that matches each in full, with groups `target` (a layer's name in `weights`) and `half` (A or B).
    keys: str | None = None
    # Fused LoRA targets the engine splits evenly by output rows over these layers, as (suffix, layers).
    splits: tuple[tuple[str, tuple[str, ...]], ...] = ()


# ltx-2-mlx 0.18 (ltx_core_mlx.loader.sd_ops.LTXV_LORA_COMFY_RENAMING_MAP): ComfyUI/diffusers names
# to its own. Its fused path patches every matching weight; unmatched keys are silently skipped.
LTX_LORA = AdapterFormat(
    weights="transformer-distilled.safetensors",
    prefix="transformer.",
    renames=(
        ("diffusion_model.", ""),
        (".to_out.0.", ".to_out."),
        (".ff.net.0.proj.", ".ff.proj_in."),
        (".ff.net.2.", ".ff.proj_out."),
        (".linear_1.", ".linear1."),
        (".linear_2.", ".linear2."),
        ("audio_ff.net.0.proj.", "audio_ff.proj_in."),
        ("audio_ff.net.2.", "audio_ff.proj_out."),
    ),
    # Measured (M3 Ultra): a rank-8 adapter on all 1660 linear layers raised the MLX peak of a 1 s
    # clip from 20.9 to 21.8 GiB; fusion re-quantizes one layer at a time.
    fusion_gib=4,
)

# mflux 0.24 (mflux.models.qwen21.weights.qwen21_lora_mapping): diffusers or ComfyUI prefixed names on
# the transformer's attention and image MLP layers, its modulation and timestep embedder. It warns
# about any other key and skips it. The weights are the diffusers checkpoint's sharded transformer.
_QWEN_LAYERS = (
    r"transformer_blocks\.\d+\.(?:attn\.to_(?:q|k|v|out\.0)|img_mlp\.(?:proj|gate_layer|gate_up|out))"
    r"|modulation\.1|time_text_embed\.timestep_embedder\.linear_[12]"
)
QWEN_LORA = AdapterFormat(
    weights="transformer/diffusion_pytorch_model.safetensors.index.json",
    prefix="",
    renames=(),
    keys=rf"(?:transformer|diffusion_model)\.(?P<target>{_QWEN_LAYERS})\.lora_(?P<half>[AB])\.weight",
    splits=(("img_mlp.gate_up", ("img_mlp.gate_layer", "img_mlp.proj")),),
    # The unquantized model takes each layer's update as it loads, then bakes it into the weights.
    fusion_gib=2,
)


@dataclass(frozen=True)
class MediaModel:
    id: str
    kind: Literal["image", "video"]
    backend: Literal["mflux", "ideogram", "ltx", "wan"]
    display_name: str
    license: str
    # Pinned repositories, in the order the backend expects them.
    manifests: tuple[str, ...]
    # Unified memory to load the model and run its largest allowed request, with headroom over
    # the measured MLX peak (M3 Ultra): FLUX 3 Klein 20.9 GiB at 2048x2048, Qwen-Image 2.1
    # 66.1 GiB at 1664x1664, LTX-2.5 29.2 GiB for 15 s at 1280x704 (with its tiled decode).
    memory_gib: int
    # Backend-specific load options, passed through to the worker.
    engine: dict[str, Any] = field(default_factory=dict)
    default_size: tuple[int, int] = (1024, 1024)
    max_pixels: int = 2048 * 2048
    size_multiple: int = 16
    default_steps: int | None = None
    max_seconds: int = 0
    default_seconds: int = 0
    video_fps: int = 24
    temporal_multiple: int = 8
    requires_reference: bool = False
    # Reference images an image model can edit from or compose (`POST /v1/images/edits`); 0 for none.
    # An edit's output and references together stay within max_pixels.
    max_references: int = 0
    # Set when owners may add their own LoRA profiles on top of it.
    adapters: AdapterFormat | None = None

    def resolved_manifests(self) -> list[Manifest]:
        return [manifest(name) for name in self.manifests]

    def is_installed(self, models_dir: Path) -> bool:
        return all(m.is_installed(models_dir) for m in self.resolved_manifests())

    def download_bytes(self) -> int:
        return sum(m.total_bytes for m in self.resolved_manifests())


MODELS: dict[str, MediaModel] = {
    m.id: m
    for m in (
        MediaModel(
            id="flux3-image-klein",
            kind="image",
            backend="mflux",
            display_name="FLUX 3 Image Klein",
            license="flux-kommunity",
            manifests=("flux3-image-klein",),
            memory_gib=28,
            engine={"family": "flux3", "mflux_model": "flux3-image-klein"},
            default_steps=16,
            # Measured at 1344x768: one reference 80 s and 21.1 GiB peak, four 247 s and 27.2 GiB (too
            # close to the floor). Three, with the edit's pixel budget, stay under it.
            max_references=3,
        ),
        MediaModel(
            id="qwen-image-2.1",
            kind="image",
            backend="mflux",
            display_name="Qwen-Image 2.1",
            license="qwen-research",
            manifests=("qwen-image-2.1",),
            memory_gib=74,
            engine={"family": "qwen21", "mflux_model": "qwen-image-2.1"},
            default_size=(1328, 1328),
            # Its native 2K takes over 10 minutes here; 1664x1664 takes about 7.
            max_pixels=1664 * 1664,
            default_steps=40,
            adapters=QWEN_LORA,
        ),
        MediaModel(
            id="ideogram-4.6-dev",
            kind="image",
            backend="ideogram",
            display_name="Ideogram 4.6 Dev (BF16)",
            license="ideogram-4.6-non-commercial",
            manifests=("ideogram-4.6-dev",),
            # Provisional: BF16 weights, load-time copies and MPS attention at the shared 4 MP cap.
            memory_gib=96,
            default_steps=12,
            max_references=3,
        ),
        MediaModel(
            id="wan2.2-i2v-a14b",
            kind="video",
            backend="wan",
            display_name="Wan 2.2 I2V-A14B (MLX Q8, silent)",
            license="apache-2.0",
            manifests=("wan2.2-i2v-a14b-mlx-q8", "umt5-xxl-tokenizer"),
            # Conservative admission floor; both Q8 experts plus VAE activations.
            memory_gib=128,
            engine={"steps": 40},
            default_size=(832, 480),
            max_pixels=1280 * 704,
            size_multiple=16,
            max_seconds=5,
            default_seconds=5,
            video_fps=16,
            temporal_multiple=4,
            requires_reference=True,
        ),
        MediaModel(
            id="ltx-2.5",
            kind="video",
            backend="ltx",
            display_name="LTX-2.5 Distilled (MLX Q8, with audio)",
            license="ltx-2-community",
            manifests=("ltx-2.5-mlx-q8",),
            memory_gib=40,
            default_size=(1280, 704),
            max_pixels=1280 * 768,
            size_multiple=64,
            # 5 s takes about 3 minutes here, 15 s about 13.
            max_seconds=15,
            default_seconds=5,
            adapters=LTX_LORA,
        ),
    )
}
