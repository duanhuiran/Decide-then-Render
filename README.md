<div align="center">

# Decide-then-Render (DtR)

### Same Seed, Different Picture? Deciding Early at Low Resolution for Seed-Faithful Few-Step Flow Sampling

[![arXiv](https://img.shields.io/badge/arXiv-2611.30728-b31b1b.svg)](https://arxiv.org/abs/2611.30728)
[![Daily Papers](https://img.shields.io/badge/Hugging%20Face-Daily%20Papers-ffcc4d.svg?logo=huggingface)](https://huggingface.co/papers/2611.30728)
[![Project page](https://img.shields.io/badge/Project-page-1f6feb.svg)](https://duanhuiran.github.io/DtR)
[![Demo](https://img.shields.io/badge/Demo-Hugging%20Face-ffcc4d.svg)](https://huggingface.co/spaces/duanhuiran/Decide-then-Render)
[![License](https://img.shields.io/badge/License-Apache--2.0-green.svg)](LICENSE)

</div>

<p align="center"><img src="assets/race.webp" width="100%" alt="Six samplers start from the same noise on FLUX.1-dev. DtR finishes in 1.31 s with the portrait that the 50-step sampler finishes in 15.2 s; the default sampler with 4 steps, MrFlow, SPEED and CZP draw other faces."></p>

Few-step samplers make large text-to-image flow models fast, but from the same noise they no longer draw the picture of the standard 50-step sampler. **DtR keeps it.** It decides the composition in a few cheap low-resolution steps, rebuilds the full-resolution state with the seed's own noise, and renders the details.

- **11–25× faster** than the default 50-step sampler at 2 to 4 NFEs, on [FLUX.1-dev](https://github.com/black-forest-labs/flux), [FLUX.2-dev](https://github.com/black-forest-labs/flux2), [Qwen-Image](https://arxiv.org/pdf/2508.02324) and [SD3.5-Large](https://arxiv.org/pdf/2403.03206).
- **Closer to the 50-step image** than every compared sampler at each speed-up: the default sampler with fewer steps, a calibrated schedule, [SharpEuler](https://arxiv.org/pdf/2605.11547), [SPEED](https://arxiv.org/pdf/2605.18736), [MrFlow](https://arxiv.org/pdf/2607.01642) and [CZP](https://arxiv.org/pdf/2604.09227).
- **Training-free and drop-in.** DtR runs the official Diffusers pipelines with its own schedule. No new weights, no model code changed.

## Installation

```bash
git clone https://github.com/duanhuiran/Decide-then-Render.git
cd Decide-then-Render
pip install -e .
```

Requirements: Python 3.10+, PyTorch with CUDA, Diffusers 0.37 or newer, Transformers 5.3 or newer.

## Quick start

```python
from dtr import DtR, load_pipeline

pipe = load_pipeline("flux1-dev")             # the official Diffusers pipeline, bfloat16
dtr = DtR(pipe)

image = dtr("lemons on a lemon tree, watercolor, white background", nfe=4, seed=0)
image.save("dtr.png")

reference = dtr.reference("lemons on a lemon tree, watercolor, white background", seed=0)   # 50 steps, same noise
```

`DtR` wraps any supported pipeline you already have, for example `DtR(FluxPipeline.from_pretrained(...))`. `nfe` picks the paper's configuration for that budget. A seed gives the same noise on every GPU. The noise PyTorch's CUDA generator draws for a seed depends on the GPU model, so `dtr` computes it as the paper's GPU draws it.

See it on your own prompt, next to the 50-step image of the same seed:

```bash
dtr compare --model flux1-dev --prompt "a red fox in fresh snow at dawn" --seed 0
```

This writes one strip with the 50-step reference and DtR at 4, 3 and 2 NFEs, with seconds and speed-ups.

## Supported models

| model | key | DtR budgets (NFEs) | seconds | speed-up over 50 steps |
|---|---|---|---|---|
| [FLUX.1-dev](https://huggingface.co/black-forest-labs/FLUX.1-dev) | `flux1-dev` | 2 / 3 / 4 (also 5, 6) | 0.71 / 1.01 / 1.31 | 21.5 / 15.0 / 11.6× |
| [FLUX.2-dev](https://huggingface.co/black-forest-labs/FLUX.2-dev) | `flux2-dev` | 2 / 3 / 4 | 2.07 / 3.09 / 4.11 | 24.6 / 16.5 / 12.4× |
| [Qwen-Image](https://huggingface.co/Qwen/Qwen-Image) | `qwen-image` | 2 / 3 / 4 | 1.35 / 1.94 / 2.54 | 22.2 / 15.4 / 11.8× |
| [SD3.5-Large](https://huggingface.co/stabilityai/stable-diffusion-3.5-large) | `sd3.5-large` | 2 / 3 / 4 | 0.70 / 0.98 / 1.27 | 20.4 / 14.5 / 11.3× |
| [FLUX.2-klein-base](https://huggingface.co/black-forest-labs/FLUX.2-klein-base-4B) | `flux2-klein-base` | 2 / 3 / 4 | 0.70 / 0.98 / 1.30 | 19.9 / 14.3 / 10.8× |

Seconds per 1024² image in bfloat16 on one RTX PRO 6000 Blackwell GPU with the model on the GPU, text encoding excluded, as in the paper. On GPUs with less memory, `load_pipeline(..., offload=True)` uses Diffusers' model CPU offload, which moves the weights at every call and is slower.

## Gallery

<p align="center"><img src="assets/gallery.jpg" width="100%" alt="Four models, one seed each: the 50-step reference, DtR, a calibrated schedule and SharpEuler with shrink, all few-step samplers at about 4 NFEs."></p>

## Results

<p align="center"><img src="assets/frontier.png" width="100%" alt="LPIPS to the reference against seconds per image on FLUX.1-dev: DtR is the lowest curve up to about 2 seconds, below Default, Calibrated, SE + shrink, SPEED and MrFlow, and closer to the reference than RALU, CZP (512²), TaylorSeer and DPCache, which take more time."></p>

Fidelity to the default 50-step image from the same noise (LPIPS, DreamSim (DS), DINO) and ImageReward (IR), on the paper's test sets. Speed-ups are over the default 50-step sampler, and CZP is slower than its group. DtR has the best value of every metric in every group, and `*` marks DtR ahead of all others in its group with a paired 95% interval excluding zero.

One NFE is one full-resolution model evaluation, and a lower-resolution evaluation counts by its measured cost, about a third at half resolution. Calibrated is the default schedule with its time shift and first-step shrink set per budget, and SE + shrink is SharpEuler with a first-step shrink.

**[FLUX.1-dev](https://github.com/black-forest-labs/flux)**, 1000 prompts, default 50 steps at 15.2 s

| group | sampler | NFE | sec | × | LPIPS ↓ | DS ↓ | DINO ↑ | IR ↑ |
|---|---|---|---|---|---|---|---|---|
| ≈21× | Default | 2 | 0.71 | 21.4 | 0.769 | 0.635 | 0.203 | −1.90 |
| | Calibrated | 2 | 0.71 | 21.4 | 0.697 | 0.514 | 0.330 | −1.36 |
| | **DtR (ours)** | **1.95** | **0.71** | **21.5** | **0.598*** | **0.325*** | **0.572*** | **−0.24*** |
| ≈15× | Default | 3 | 1.02 | 15.0 | 0.701 | 0.539 | 0.357 | −1.08 |
| | Calibrated | 3 | 1.01 | 15.0 | 0.576 | 0.299 | 0.588 | 0.20 |
| | [SPEED](https://arxiv.org/pdf/2605.18736)-4 | 2.64 | 0.91 | 16.7 | 0.626 | 0.333 | 0.600 | 0.20 |
| | [MrFlow](https://arxiv.org/pdf/2607.01642) 4+1 | 2.27 | 0.95 | 16.0 | 0.622 | 0.375 | 0.525 | 0.10 |
| | [MrFlow](https://arxiv.org/pdf/2607.01642) 6+1 | 2.91 | 1.14 | 13.4 | 0.543 | 0.270 | 0.658 | 0.57 |
| | **DtR (ours)** | **2.95** | **1.01** | **15.0** | **0.491*** | **0.192*** | **0.726*** | **0.63*** |
| ≈12× | Default | 4 | 1.32 | 11.6 | 0.628 | 0.381 | 0.530 | −0.08 |
| | [SE](https://arxiv.org/pdf/2605.11547) + shrink | 4 | 1.32 | 11.6 | 0.540 | 0.262 | 0.651 | 0.53 |
| | Calibrated | 4 | 1.32 | 11.6 | 0.491 | 0.207 | 0.706 | 0.45 |
| | [SPEED](https://arxiv.org/pdf/2605.18736)-6 | 3.95 | 1.31 | 11.6 | 0.521 | 0.225 | 0.706 | 0.68 |
| | [CZP](https://arxiv.org/pdf/2604.09227) (512²) | 6.86 | 2.14 | 7.1 | 0.559 | 0.253 | 0.678 | 0.59 |
| | **DtR (ours)** | **3.95** | **1.31** | **11.6** | **0.457*** | **0.166*** | **0.764*** | **0.82*** |

<details>
<summary><b>FLUX.2-dev, Qwen-Image and SD3.5-Large</b></summary>

**[FLUX.2-dev](https://github.com/black-forest-labs/flux2)**, 500 prompts, default 50 steps at 51.0 s

| group | sampler | NFE | sec | × | LPIPS ↓ | DS ↓ | DINO ↑ | IR ↑ |
|---|---|---|---|---|---|---|---|---|
| ≈24× | Default | 2 | 2.15 | 23.8 | 0.631 | 0.406 | 0.507 | −0.60 |
| | Calibrated | 2 | 2.15 | 23.8 | 0.622 | 0.392 | 0.514 | −0.68 |
| | **DtR (ours)** | **1.91** | **2.07** | **24.6** | **0.532*** | **0.255*** | **0.676*** | **0.36*** |
| ≈16× | Default | 3 | 3.16 | 16.1 | 0.502 | 0.243 | 0.706 | 0.40 |
| | Calibrated | 3 | 3.16 | 16.1 | 0.481 | 0.234 | 0.718 | 0.43 |
| | **DtR (ours)** | **2.91** | **3.09** | **16.5** | **0.427*** | **0.172*** | **0.780*** | **0.91*** |
| ≈12× | Default | 4 | 4.18 | 12.2 | 0.414 | 0.172 | 0.789 | 0.77 |
| | [SE](https://arxiv.org/pdf/2605.11547) + shrink | 4 | 4.18 | 12.2 | 0.382 | 0.161 | 0.795 | 0.77 |
| | Calibrated | 4 | 4.18 | 12.2 | 0.399 | 0.161 | 0.799 | 0.79 |
| | **DtR (ours)** | **3.91** | **4.11** | **12.4** | **0.379** | **0.144*** | **0.821*** | **1.06*** |

**[Qwen-Image](https://arxiv.org/pdf/2508.02324)**, 500 prompts, default 50 steps at 29.9 s

| group | sampler | NFE | sec | × | LPIPS ↓ | DS ↓ | DINO ↑ | IR ↑ |
|---|---|---|---|---|---|---|---|---|
| ≈22× | Default | 2 | 1.31 | 22.8 | 0.716 | 0.597 | 0.227 | −1.64 |
| | Calibrated | 2 | 1.31 | 22.8 | 0.651 | 0.523 | 0.237 | −1.34 |
| | **DtR (ours)** | **2.01** | **1.35** | **22.2** | **0.587*** | **0.328*** | **0.536*** | **0.02*** |
| ≈15× | Default | 3 | 1.91 | 15.7 | 0.674 | 0.483 | 0.427 | −0.90 |
| | Calibrated | 3 | 1.91 | 15.7 | 0.543 | 0.285 | 0.603 | 0.17 |
| | [MrFlow](https://arxiv.org/pdf/2607.01642) 4+1 | 2.35 | 1.66 | 18.0 | 0.643 | 0.449 | 0.467 | −0.56 |
| | [MrFlow](https://arxiv.org/pdf/2607.01642) 6+1 | 3.02 | 2.06 | 14.5 | 0.581 | 0.319 | 0.640 | 0.35 |
| | **DtR (ours)** | **3.01** | **1.94** | **15.4** | **0.500*** | **0.195*** | **0.754*** | **0.81*** |
| ≈12× | Default | 4 | 2.50 | 12.0 | 0.627 | 0.399 | 0.552 | −0.28 |
| | [SE](https://arxiv.org/pdf/2605.11547) + shrink | 4 | 2.50 | 12.0 | 0.529 | 0.275 | 0.679 | 0.43 |
| | Calibrated | 4 | 2.50 | 12.0 | 0.456 | 0.188 | 0.743 | 0.73 |
| | **DtR (ours)** | **4.01** | **2.54** | **11.8** | **0.449** | **0.159*** | **0.803*** | **0.98*** |

**[SD3.5-Large](https://arxiv.org/pdf/2403.03206)**, 500 prompts, default 50 steps at 14.3 s

| group | sampler | NFE | sec | × | LPIPS ↓ | DS ↓ | DINO ↑ | IR ↑ |
|---|---|---|---|---|---|---|---|---|
| ≈20× | Default | 2 | 0.67 | 21.3 | 0.727 | 0.516 | 0.331 | −1.30 |
| | Calibrated | 2 | 0.67 | 21.3 | 0.693 | 0.477 | 0.384 | −1.15 |
| | **DtR (ours)** | **2.08** | **0.70** | **20.4** | **0.661*** | **0.371*** | **0.490*** | **−0.66*** |
| ≈15× | Default | 3 | 0.95 | 15.0 | 0.647 | 0.384 | 0.527 | −0.32 |
| | Calibrated | 3 | 0.95 | 15.0 | 0.607 | 0.329 | 0.586 | −0.16 |
| | **DtR (ours)** | **3.08** | **0.98** | **14.5** | **0.576*** | **0.270*** | **0.675*** | **0.20*** |
| ≈11× | Default | 4 | 1.24 | 11.5 | 0.604 | 0.327 | 0.612 | 0.11 |
| | [SE](https://arxiv.org/pdf/2605.11547) + shrink | 4 | 1.24 | 11.5 | 0.556 | 0.281 | 0.676 | 0.29 |
| | Calibrated | 4 | 1.24 | 11.5 | 0.553 | 0.261 | 0.677 | 0.35 |
| | [CZP](https://arxiv.org/pdf/2604.09227) (512²) | 6.57 | 1.89 | 7.6 | 0.663 | 0.273 | 0.666 | 0.49 |
| | **DtR (ours)** | **4.08** | **1.27** | **11.3** | **0.543*** | **0.238*** | **0.716*** | **0.51** |

</details>

## How it works

<p align="center"><img src="assets/how_it_works.jpg" width="100%" alt="DtR on one seed: the seed noise, the low-resolution decision, the switch back to full resolution with the seed's own noise, the rendered image, and the 50-step image of the same seed."></p>

1. **Decide.** From the coarse part of the seed's noise, DtR takes a few Euler steps at a lower resolution (scale 0.5, or 0.75 on [SD3.5-Large](https://arxiv.org/pdf/2403.03206) and [FLUX.2-klein-base](https://github.com/black-forest-labs/flux2)), down to the switch point σ = 0.9 or 0.95, where the coarse structure of the image is already decided.
2. **Switch.** It upsamples the last clean estimate and rebuilds the full-resolution state with the seed's own noise. The switch needs no evaluation of its own.
3. **Render.** A few full-resolution steps add the details.

The paper explains why the decision happens this early and why the seed's own noise must carry it across the switch.

## Distilled models as renderers

DtR's full-resolution steps can also be taken by a step-distilled model of the same family, which shares the text encoders and the VAE. The base model still decides, so the picture stays the base model's 50-step picture of the seed.

```python
from dtr import DtR, load_pipeline, load_renderer

pipe = load_pipeline("flux1-dev")
dtr = DtR(pipe, renderer=load_renderer("flux1-schnell", pipe))
image = dtr("lemons on a lemon tree, watercolor, white background", nfe=2, seed=0)
```

| [FLUX.1-dev](https://github.com/black-forest-labs/flux), 1000 prompts | NFE | sec | LPIPS ↓ | DS ↓ | DINO ↑ |
|---|---|---|---|---|---|
| [FLUX.1-schnell](https://github.com/black-forest-labs/flux) alone, 4 steps | 4 | 1.18 | 0.585 | 0.286 | 0.656 |
| DtR rendered by [FLUX.1-schnell](https://github.com/black-forest-labs/flux) | 1.95 | 0.68 | 0.465 | 0.194 | 0.721 |
| [Hyper-FLUX](https://arxiv.org/pdf/2404.13686) alone, 8 steps | 8 | 2.78 | 0.466 | 0.171 | 0.768 |
| DtR rendered by [Hyper-FLUX](https://arxiv.org/pdf/2404.13686) | 3.95 | 1.44 | 0.431 | 0.152 | 0.781 |

Fidelity to [FLUX.1-dev](https://github.com/black-forest-labs/flux)'s 50-step image of the same seed. Renderers: `flux1-schnell` (2 and 4 NFEs) and `hyper-flux` (4 NFEs, needs `peft`) for FLUX.1-dev, and `flux2-klein-4b` for [FLUX.2-klein-base](https://github.com/black-forest-labs/flux2).

## Demo

Try it on [Hugging Face](https://huggingface.co/spaces/duanhuiran/Decide-then-Render), or run it locally:

```bash
pip install "gradio>=6.32"
python app.py --model flux1-dev
```

The demo runs DtR and the 50-step sampler from the same seed side by side. Its second tab previews many seeds with DtR in seconds, and the 50-step image of the seed you pick keeps the preview's picture.

## Citation

```bibtex
@article{duan2026dtr,
  title={Same Seed, Different Picture? Deciding Early at Low Resolution for Seed-Faithful Few-Step Flow Sampling},
  author={Duan, Huiran and Feng, Weilun and Li, Yuqi and Tian, Yingli},
  journal={arXiv preprint arXiv:2611.30728},
  year={2026}
}
```

## License

The code is released under the [Apache-2.0 License](LICENSE). The models are not part of this repository and keep their own licenses.

## Acknowledgements

DtR is built on [Diffusers](https://github.com/huggingface/diffusers). We thank the teams behind [FLUX.1](https://github.com/black-forest-labs/flux) and [FLUX.2](https://github.com/black-forest-labs/flux2), [Qwen-Image](https://arxiv.org/pdf/2508.02324), [Stable Diffusion 3.5](https://arxiv.org/pdf/2403.03206) and [Hyper-SD](https://arxiv.org/pdf/2404.13686) for releasing their models. The demo's live previews use [TAEF1](https://github.com/madebyollin/taesd).
