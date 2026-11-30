"""Decide-then-Render (Algorithm 1 of the paper) around an official Diffusers pipeline."""
from __future__ import annotations

import time
from typing import Any

import torch

from .models import SPECS, ModelSpec, detect, draw_noise, from_state, to_pipeline
from .noise import coarse, coarse_adjoint, coarse_projector, upsample
from .presets import PRESETS, DtRConfig
from .scheduler import DtRScheduler


class DtR:
    """Few-step sampling that keeps the picture of the 50-step sampler from the same noise.

    DtR decides the composition in a few low-resolution steps from the coarse part of the seed's noise, rebuilds the
    full-resolution state from the upsampled clean estimate and the seed's own noise at the switch point, and renders
    the details with a few full-resolution steps. With a ``renderer`` (see :func:`dtr.load_renderer`), a step-distilled
    model of the same family takes the full-resolution steps.

    Example:
        >>> pipe = FluxPipeline.from_pretrained("black-forest-labs/FLUX.1-dev", torch_dtype=torch.bfloat16).to("cuda")
        >>> dtr = DtR(pipe)
        >>> image = dtr("a red fox in fresh snow", nfe=4, seed=0)
    """

    def __init__(self, pipe, renderer=None):
        self.pipe = pipe
        self.spec: ModelSpec = SPECS[detect(pipe)]
        self.renderer = renderer
        if renderer is not None and renderer.spec.base != self.spec.key:
            raise ValueError(f"{renderer.spec.name} renders for {SPECS[renderer.spec.base].name}, not {self.spec.name}")
        self.presets: dict[int, DtRConfig] = renderer.spec.presets if renderer is not None else PRESETS[self.spec.key]

    @property
    def model(self) -> str:
        return self.spec.key

    @property
    def device(self) -> torch.device:
        return self.pipe._execution_device

    @property
    def budgets(self) -> list[int]:
        """Budgets with a preset, for this model or for this model with its renderer."""
        return sorted(self.presets)

    @torch.inference_mode()
    def __call__(self, prompt: str, nfe: float = 4, seed: int = 0, height: int = 1024, width: int = 1024,
                 config: DtRConfig | None = None, embeddings: dict[str, Any] | None = None, output_type: str = "pil",
                 return_info: bool = False):
        """Generate one image with DtR.

        Args:
            prompt: the text prompt.
            nfe: budget in full-resolution evaluations (see :attr:`budgets`).
            seed: the seed of the noise; the same seed gives the same noise on every GPU.
            height, width: output size in pixels, 1024 x 1024 as in the paper.
            config: an explicit configuration instead of the preset for ``nfe``.
            embeddings: precomputed prompt embeddings (from :meth:`encode`).
            output_type: ``"pil"``, ``"np"``, ``"pt"`` or ``"latent"``, as in Diffusers.
            return_info: also return a dict with the cost in NFEs and the seconds.
        """
        cfg = config or self._preset(nfe)
        emb = embeddings if embeddings is not None else self.encode(prompt)
        r = self.renderer
        r_emb = r.encode(prompt, emb, self.device) if r is not None else None      # text encoding stays outside the timing
        H, W = self._latent_size(height, width)
        lo_height, lo_width = int(round(height * cfg.scale)), int(round(width * cfg.scale))
        h, w = self._latent_size(lo_height, lo_width)

        torch.cuda.synchronize()
        t0 = time.perf_counter()                                         # timed as in the paper: from the noise draw to the image
        eps = draw_noise(self.spec, seed, self.device, H, W)             # the seed's noise, (1, C, H, W) float32
        # ---- decide: k low-resolution steps from the coarse part of the seed's noise
        stage = DtRScheduler.from_pipeline(self.pipe, cfg.low_res_sigmas, cfg.shrink)
        self._run(self.pipe, stage, emb, self.spec.guidance, coarse(eps, h, w), lo_height, lo_width, "latent")
        x0_lo = from_state(stage.last_x0.cpu().float(), h, w)
        # ---- switch: rebuild the full-resolution state at sigma_h with the seed's noise
        eps_h = eps
        if cfg.switch_noise == "estimate":                               # coarse part from the stage's own noise estimate
            eps_hat = x0_lo + from_state(stage.last_velocity.cpu().float(), h, w)
            eps_h = coarse_adjoint(eps_hat, H, W) + (eps - coarse_projector(eps, h, w))
        x_h = cfg.sigma_h * eps_h + (1 - cfg.sigma_h) * upsample(x0_lo, H, W)
        # ---- render: full-resolution steps from sigma_h, by the base model or by its distilled renderer
        if r is None:
            render = DtRScheduler.from_pipeline(self.pipe, cfg.tail)
            image = self._run(self.pipe, render, emb, self.spec.guidance, x_h, height, width, output_type)
        else:
            render = DtRScheduler.from_pipeline(r.pipe, cfg.tail)
            r.activate()
            try:
                image = self._run(r.pipe, render, r_emb, r.spec.guidance, x_h, height, width, output_type)
            finally:
                r.deactivate()
        torch.cuda.synchronize()
        if not return_info:
            return image
        return image, dict(nfe=cfg.nfe, seconds=time.perf_counter() - t0)

    @torch.inference_mode()
    def reference(self, prompt: str, seed: int = 0, steps: int = 50, height: int = 1024, width: int = 1024,
                  embeddings: dict[str, Any] | None = None, output_type: str = "pil", **pipe_kwargs):
        """The model's default sampler with ``steps`` steps from the same noise (50 steps: the reference DtR keeps).

        Extra keyword arguments go to the pipeline call, e.g. ``callback_on_step_end`` to follow progress.
        """
        emb = embeddings if embeddings is not None else self.encode(prompt)
        H, W = self._latent_size(height, width)
        eps = draw_noise(self.spec, seed, self.device, H, W)
        return self._run(self.pipe, self.pipe.scheduler, emb, dict(self.spec.guidance, **pipe_kwargs), eps, height, width, output_type,
                         steps)

    @torch.inference_mode()
    def encode(self, prompt: str) -> dict[str, Any]:
        """Encode a prompt once; both stages reuse the embeddings."""
        return self.spec.encode(self.pipe, prompt, self.device)

    # ------------------------------------------------------------------ internals
    def _preset(self, nfe) -> DtRConfig:
        budget = int(round(float(nfe)))
        if budget not in self.presets:
            name = self.renderer.spec.name if self.renderer is not None else self.spec.name
            raise ValueError(f"{name}: budgets {self.budgets} are available, got {nfe}")
        return self.presets[budget]

    @staticmethod
    def _latent_size(height: int, width: int) -> tuple[int, int]:
        """Latent grid of an image: every supported model has an 8x VAE, and FLUX and Qwen-Image pack 2 x 2 latents."""
        if height % 16 or width % 16:
            raise ValueError(f"image sides must be multiples of 16 pixels at both resolutions, got {height} x {width}")
        return height // 8, width // 8

    def _run(self, pipe, scheduler, emb, kw, z, height, width, output_type, steps=None):
        """One call of the official pipeline from the state ``z`` (unpacked), with ``scheduler`` in place of its own."""
        saved, pipe.scheduler = pipe.scheduler, scheduler
        try:
            out = pipe(**emb, height=height, width=width, num_inference_steps=steps or len(scheduler.nodes),
                       latents=to_pipeline(self.spec, z).to(device=self.device, dtype=torch.bfloat16), output_type=output_type, **kw)
        finally:
            pipe.scheduler = saved
        return out.images if output_type == "latent" else out.images[0]
