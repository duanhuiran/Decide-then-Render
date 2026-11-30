"""What DtR needs to know about each supported model: how its pipeline lays out latents, how it draws the seed's noise,
how to encode a prompt once for both stages, and its default guidance."""
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

import torch
import torch.nn.functional as F

from .seed_rng import paper_randn, same_launch_as_paper


@dataclass(frozen=True)
class ModelSpec:
    key: str
    name: str
    pipeline: str                 # Diffusers pipeline class name
    layout: str                   # 'packed' (2x2 tokens), 'chan' (2x2 channel-packed, FLUX.2) or 'plain'
    latent_channels: int
    guidance: dict[str, Any]      # default guidance arguments of the pipeline call
    encode: Callable[..., dict[str, Any]] = field(repr=False, compare=False)
    repo: str = ""


# ------------------------------------------------------------------ prompt encoding (once per prompt, reused by both stages)
def _encode_flux1(pipe, prompt, device):
    pe, pooled, _ = pipe.encode_prompt(prompt=prompt, prompt_2=None, device=device, max_sequence_length=512)
    return dict(prompt_embeds=pe, pooled_prompt_embeds=pooled)


def _encode_flux2(pipe, prompt, device):
    pe, _ = pipe.encode_prompt(prompt=prompt, device=device, max_sequence_length=512)
    return dict(prompt_embeds=pe)


def _encode_klein(pipe, prompt, device):
    return dict(prompt_embeds=pipe.encode_prompt(prompt=prompt, device=device)[0],
                negative_prompt_embeds=pipe.encode_prompt(prompt="", device=device)[0])


def _encode_qwen(pipe, prompt, device):
    # The negative prompt goes in as text at call time: precomputed negative embeddings without a mask disable CFG.
    pe, mask = pipe.encode_prompt(prompt=prompt, device=device, num_images_per_prompt=1, max_sequence_length=1024)
    return dict(prompt_embeds=pe, prompt_embeds_mask=mask)


def _encode_sd3(pipe, prompt, device):
    pe, ne, pooled, npooled = pipe.encode_prompt(prompt=prompt, prompt_2=None, prompt_3=None, negative_prompt="",
                                                 do_classifier_free_guidance=True, device=device, max_sequence_length=256)
    return dict(prompt_embeds=pe, negative_prompt_embeds=ne, pooled_prompt_embeds=pooled, negative_pooled_prompt_embeds=npooled)


SPECS: dict[str, ModelSpec] = {
    "flux1-dev": ModelSpec("flux1-dev", "FLUX.1-dev", "FluxPipeline", "packed", 16, dict(guidance_scale=3.5), _encode_flux1,
                           "black-forest-labs/FLUX.1-dev"),
    "flux2-dev": ModelSpec("flux2-dev", "FLUX.2-dev", "Flux2Pipeline", "chan", 32, dict(guidance_scale=4.0), _encode_flux2,
                           "black-forest-labs/FLUX.2-dev"),
    "flux2-klein-base": ModelSpec("flux2-klein-base", "FLUX.2-klein-base", "Flux2KleinPipeline", "chan", 32, dict(guidance_scale=4.0),
                                  _encode_klein, "black-forest-labs/FLUX.2-klein-base-4B"),
    "qwen-image": ModelSpec("qwen-image", "Qwen-Image", "QwenImagePipeline", "packed", 16,
                            dict(negative_prompt=" ", true_cfg_scale=4.0), _encode_qwen, "Qwen/Qwen-Image"),
    "sd3.5-large": ModelSpec("sd3.5-large", "SD3.5-Large", "StableDiffusion3Pipeline", "plain", 16, dict(guidance_scale=3.5), _encode_sd3,
                             "stabilityai/stable-diffusion-3.5-large"),
}


def detect(pipe) -> str:
    """Pick the model key from the pipeline class (and, for FLUX.1, check that it is the guidance-distilled dev model)."""
    cls = type(pipe).__name__
    for key, spec in SPECS.items():
        if spec.pipeline == cls:
            if key == "flux1-dev" and not getattr(pipe.transformer.config, "guidance_embeds", True):
                raise ValueError("FLUX.1-schnell is step-distilled: use it as the renderer of FLUX.1-dev, "
                                 "DtR(dev_pipe, renderer=load_renderer('flux1-schnell', dev_pipe))")
            if key == "flux2-klein-base" and getattr(pipe.config, "is_distilled", False):
                raise ValueError("FLUX.2-klein-4B is step-distilled: use it as the renderer of FLUX.2-klein-base, "
                                 "DtR(base_pipe, renderer=load_renderer('flux2-klein-4b', base_pipe))")
            return key
    raise ValueError(f"no DtR preset for {cls}; supported pipelines: {sorted({s.pipeline for s in SPECS.values()})}")


# ------------------------------------------------------------------ latent layouts
def draw_noise(spec: ModelSpec, seed: int, device, h: int, w: int) -> torch.Tensor:
    """The seed's noise as the paper's GPU draws it, the same on every GPU (see :mod:`dtr.seed_rng`), returned unpacked
    as (1, C, h, w) float32 on the CPU."""
    c = spec.latent_channels
    shape = (1, 4 * c, h // 2, w // 2) if spec.layout == "chan" else (1, c, h, w)
    n = c * h * w
    if same_launch_as_paper(n, device):
        g = torch.Generator(device=device).manual_seed(int(seed))
        z = torch.randn(shape, generator=g, device=device, dtype=torch.bfloat16)
    else:
        z = paper_randn(n, int(seed), device).to(torch.bfloat16).reshape(shape)
    z = z.float()
    return (F.pixel_shuffle(z, 2) if spec.layout == "chan" else z).cpu()


def to_pipeline(spec: ModelSpec, z: torch.Tensor) -> torch.Tensor:
    """Unpacked (1, C, h, w) to the layout of the pipeline's ``latents`` argument."""
    if spec.layout == "chan":
        return F.pixel_unshuffle(z, 2)
    if spec.layout == "packed":
        b, c, h, w = z.shape
        return z.view(b, c, h // 2, 2, w // 2, 2).permute(0, 2, 4, 1, 3, 5).reshape(b, (h // 2) * (w // 2), c * 4)
    return z


def from_state(x: torch.Tensor, h: int, w: int) -> torch.Tensor:
    """The scheduler's state layout (2 x 2 tokens for FLUX and Qwen-Image, plain latents for SD3.5) back to (1, C, h, w)."""
    if x.ndim == 3:
        b, _, c4 = x.shape
        c = c4 // 4
        return x.view(b, h // 2, w // 2, c, 2, 2).permute(0, 3, 1, 4, 2, 5).reshape(b, c, h, w)
    return x
