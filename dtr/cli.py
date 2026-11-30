"""Command line: ``dtr generate`` makes images with DtR, ``dtr compare`` puts them next to the 50-step image of the same seed."""
from __future__ import annotations

import argparse
import time
from pathlib import Path

import torch

from .loading import load_pipeline
from .models import SPECS
from .renderers import RENDERERS, load_renderer
from .sampler import DtR


def _size(text: str) -> tuple[int, int]:
    w, _, h = text.lower().partition("x")
    return int(h or w), int(w)


def _strip(images, labels, out: Path) -> None:
    from PIL import Image, ImageDraw, ImageFont

    tile, pad = 512, 40
    canvas = Image.new("RGB", (tile * len(images), tile + pad), "white")
    draw = ImageDraw.Draw(canvas)
    font = ImageFont.load_default(size=22)
    for i, (im, lab) in enumerate(zip(images, labels)):
        canvas.paste(im.convert("RGB").resize((tile, tile)), (i * tile, pad))
        draw.text((i * tile + 10, 8), lab, fill="black", font=font)
    canvas.save(out)


def main(argv=None) -> None:
    ap = argparse.ArgumentParser(prog="dtr", description="Decide-then-Render: seed-faithful few-step sampling.")
    sub = ap.add_subparsers(dest="cmd", required=True)
    for name in ("generate", "compare"):
        p = sub.add_parser(name)
        p.add_argument("--model", required=True, choices=sorted(SPECS))
        p.add_argument("--prompt", required=True)
        p.add_argument("--seed", type=int, default=0)
        p.add_argument("--size", default="1024x1024", help="WIDTHxHEIGHT, 1024x1024 as in the paper")
        p.add_argument("--path", default=None, help="local path or repo id of the weights (default: the official repo)")
        p.add_argument("--offload", action="store_true", help="model CPU offload, for GPUs with less memory")
        p.add_argument("--renderer", default=None, choices=sorted(RENDERERS),
                       help="a step-distilled model of the same family renders the full-resolution steps")
        p.add_argument("--renderer-path", default=None, help="local path or repo id of the renderer's weights")
        p.add_argument("--out", default=None)
        if name == "generate":
            p.add_argument("--nfe", type=int, default=4)
        else:
            p.add_argument("--nfe", default=None, help="comma list of budgets (default: all presets up to 4)")
    a = ap.parse_args(argv)
    height, width = _size(a.size)
    pipe = load_pipeline(a.model, path=a.path, offload=a.offload)
    renderer = load_renderer(a.renderer, pipe, path=a.renderer_path) if a.renderer else None
    dtr = DtR(pipe, renderer=renderer)
    emb = dtr.encode(a.prompt)
    budgets = ([int(round(float(x))) for x in str(a.nfe).split(",")] if a.nfe else
               sorted((b for b in dtr.budgets if b <= 4), reverse=True))
    dtr(a.prompt, nfe=budgets[0], seed=a.seed, height=height, width=width, embeddings=emb)        # warm-up, not timed

    if a.cmd == "generate":
        image, info = dtr(a.prompt, nfe=a.nfe, seed=a.seed, height=height, width=width, embeddings=emb, return_info=True)
        out = Path(a.out or f"dtr_{a.model}_nfe{a.nfe}_seed{a.seed}.png")
        image.save(out)
        print(f"{out}  ({info['nfe']:.2f} NFEs, {info['seconds']:.2f} s)")
        return

    torch.cuda.synchronize(); t0 = time.perf_counter()
    ref = dtr.reference(a.prompt, seed=a.seed, height=height, width=width, embeddings=emb)
    torch.cuda.synchronize(); t_ref = time.perf_counter() - t0
    images, labels = [ref], [f"50-step reference  {t_ref:.1f} s"]
    name = f"DtR + {renderer.spec.name}" if renderer else "DtR"
    for b in budgets:
        img, info = dtr(a.prompt, nfe=b, seed=a.seed, height=height, width=width, embeddings=emb, return_info=True)
        images.append(img)
        labels.append(f"{name} {info['nfe']:.2f} NFEs  {info['seconds']:.2f} s  ({t_ref / info['seconds']:.0f}x)")
    out = Path(a.out or f"dtr_{a.model}_compare_seed{a.seed}.png")
    _strip(images, labels, out)
    print(out)
    for lab in labels:
        print("  " + lab)


if __name__ == "__main__":
    main()
