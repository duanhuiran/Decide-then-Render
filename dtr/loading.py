"""Load the official Diffusers pipeline of a supported model, set up as in the paper's experiments."""
from __future__ import annotations

import torch

from .models import SPECS


def load_pipeline(model: str, path: str | None = None, device: str = "cuda", offload: bool = False, **kwargs):
    """Load ``model`` ("flux1-dev", "flux2-dev", "qwen-image", "sd3.5-large" or "flux2-klein-base") in bfloat16.

    Args:
        model: a key of :data:`dtr.SPECS`.
        path: local path or Hugging Face repo id of the weights (default: the official repo).
        device: where to run.
        offload: use Diffusers' model CPU offload instead of moving everything to ``device`` (needed for FLUX.2-dev on
            GPUs with less than about 120 GB).
        **kwargs: passed to ``from_pretrained`` (e.g. ``cache_dir``, ``local_files_only``, ``revision``).
    """
    import diffusers

    if model not in SPECS:
        raise ValueError(f"unknown model {model!r}; choose one of {sorted(SPECS)}")
    spec = SPECS[model]
    repo = path or spec.repo
    extra = {}
    if model in ("flux1-dev", "sd3.5-large"):         # T5 with eager attention, as in the paper's runs
        from transformers import T5EncoderModel
        sub = "text_encoder_2" if model == "flux1-dev" else "text_encoder_3"
        hub = {k: v for k, v in kwargs.items() if k in ("cache_dir", "local_files_only", "revision", "token")}
        extra[sub] = T5EncoderModel.from_pretrained(repo, subfolder=sub, torch_dtype=torch.bfloat16,
                                                    attn_implementation="eager", **hub)
    pipe = getattr(diffusers, spec.pipeline).from_pretrained(repo, torch_dtype=torch.bfloat16, **extra, **kwargs)
    if offload:
        pipe.enable_model_cpu_offload(device=device)
    else:
        pipe.to(device)
    pipe.set_progress_bar_config(disable=True)
    return pipe
