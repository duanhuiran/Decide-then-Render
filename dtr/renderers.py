"""Distilled models as renderers (Supp. G.2 of the paper).

The base model decides the composition with DtR's low-resolution stage and switch, and a step-distilled model of the same
family renders the full-resolution steps from the same switch state. The image keeps the base model's 50-step picture of
the seed at the distilled model's speed. The pairs and their budgets are in :data:`RENDERERS`.
"""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any

import torch

from .presets import _F1_TAIL4, DtRConfig


@dataclass(frozen=True)
class RendererSpec:
    key: str
    name: str
    base: str                                # model key of the deciding model
    kind: str                                # 'transformer' (own weights) or 'lora'
    repo: str
    guidance: dict[str, Any]
    presets: dict[int, DtRConfig] = field(compare=False)
    weight_name: str | None = None           # LoRA file in the repo
    lora_scale: float | None = None
    max_sequence_length: int | None = None   # prompt encoding of the renderer, if it differs from the base model's


RENDERERS: dict[str, RendererSpec] = {
    "flux1-schnell": RendererSpec(
        "flux1-schnell", "FLUX.1-schnell", "flux1-dev", "transformer", "black-forest-labs/FLUX.1-schnell", dict(guidance_scale=0.0),
        {2: DtRConfig(0.5, 3, 0.9, (0.9,), nfe=1.95), 4: DtRConfig(0.5, 3, 0.9, (0.9, 0.75, 0.5), nfe=3.95)},
        max_sequence_length=256),
    "hyper-flux": RendererSpec(
        "hyper-flux", "Hyper-FLUX", "flux1-dev", "lora", "ByteDance/Hyper-SD", dict(guidance_scale=3.5),
        {4: DtRConfig(0.5, 3, 0.9, _F1_TAIL4, nfe=3.95)},
        weight_name="Hyper-FLUX.1-dev-8steps-lora.safetensors", lora_scale=0.125),
    "flux2-klein-4b": RendererSpec(
        "flux2-klein-4b", "FLUX.2-klein-4B", "flux2-klein-base", "transformer", "black-forest-labs/FLUX.2-klein-4B",
        dict(guidance_scale=1.0), {2: DtRConfig(0.75, 2, 0.95, (0.95,), nfe=2.14)}),
}


class Renderer:
    """A loaded renderer. Create it with :func:`load_renderer` and pass it to :class:`dtr.DtR`."""

    def __init__(self, spec: RendererSpec, pipe, lora_adapter: str | None = None):
        self.spec, self.pipe, self._adapter = spec, pipe, lora_adapter

    def encode(self, prompt: str, base_embeddings: dict[str, Any], device) -> dict[str, Any]:
        if self.spec.key == "flux1-schnell":
            pe, pooled, _ = self.pipe.encode_prompt(prompt=prompt, prompt_2=None, device=device,
                                                    max_sequence_length=self.spec.max_sequence_length)
            return dict(prompt_embeds=pe, pooled_prompt_embeds=pooled)
        if self.spec.key == "flux2-klein-4b":               # same text encoder as the base model, no negative branch
            return dict(prompt_embeds=base_embeddings["prompt_embeds"])
        return base_embeddings

    def activate(self) -> None:
        if self._adapter is not None:
            self.pipe.enable_lora()
            self.pipe.set_adapters([self._adapter], adapter_weights=[float(self.spec.lora_scale)])

    def deactivate(self) -> None:
        if self._adapter is not None:
            self.pipe.disable_lora()


def load_renderer(key: str, base_pipe, path: str | None = None, **kwargs) -> Renderer:
    """Load the renderer ``key`` next to an already loaded base pipeline, sharing its text encoders and VAE.

    Args:
        key: "flux1-schnell", "hyper-flux" or "flux2-klein-4b".
        base_pipe: the base model's pipeline (FLUX.1-dev, or FLUX.2-klein-base for flux2-klein-4b).
        path: local path or repo id of the renderer's weights (default: the official repo).
        **kwargs: passed to ``from_pretrained`` / ``load_lora_weights`` (e.g. ``cache_dir``, ``local_files_only``).
    """
    import diffusers

    if key not in RENDERERS:
        raise ValueError(f"unknown renderer {key!r}; choose one of {sorted(RENDERERS)}")
    spec = RENDERERS[key]
    src = path or spec.repo
    device = base_pipe._execution_device
    if spec.kind == "lora":
        base_pipe.load_lora_weights(src, weight_name=spec.weight_name, adapter_name="dtr_renderer", **kwargs)
        base_pipe.set_adapters(["dtr_renderer"], adapter_weights=[float(spec.lora_scale)])
        base_pipe.disable_lora()
        return Renderer(spec, base_pipe, lora_adapter="dtr_renderer")
    if key == "flux1-schnell":
        tr = diffusers.FluxTransformer2DModel.from_pretrained(src, subfolder="transformer", torch_dtype=torch.bfloat16, **kwargs)
        pipe = diffusers.FluxPipeline(scheduler=base_pipe.scheduler, vae=base_pipe.vae, text_encoder=base_pipe.text_encoder,
                                      tokenizer=base_pipe.tokenizer, text_encoder_2=base_pipe.text_encoder_2,
                                      tokenizer_2=base_pipe.tokenizer_2, transformer=tr.to(device))
    else:
        tr = diffusers.Flux2Transformer2DModel.from_pretrained(src, subfolder="transformer", torch_dtype=torch.bfloat16, **kwargs)
        pipe = diffusers.Flux2KleinPipeline(scheduler=base_pipe.scheduler, vae=base_pipe.vae, text_encoder=base_pipe.text_encoder,
                                            tokenizer=base_pipe.tokenizer, transformer=tr.to(device), is_distilled=True)
    pipe.set_progress_bar_config(disable=True)
    return Renderer(spec, pipe)
