"""Gradio demo of Decide-then-Render.

    python app.py --model flux1-dev
    python app.py --model flux1-dev --path /local/FLUX.1-dev --port 7860
    python app.py --model flux1-dev --renderer flux1-schnell     # adds a distilled renderer under "Advanced"
"""
from __future__ import annotations

import argparse
import json
import random
import statistics
import threading
import time
from pathlib import Path

import gradio as gr
import torch
import torch.nn.functional as F
from diffusers import AutoencoderTiny
from PIL import Image

from dtr import DtR, PRESETS, RENDERERS, SPECS, load_pipeline, load_renderer
from dtr.models import draw_noise, from_state

EXAMPLES = [                                # (label, prompt, seed); the first three are the project page's examples
    ("Portrait", "Portrait of a instagram model, face facing straight towards the camera, looking into the camera, man, smiling, "
                 "chic modernist style, unsplach, I cant believe how beautiful this is", 49000128),
    ("Polo shirt", "Ralph lauren polo shirt with rocket symbol instead of polo player", 49000653),
    ("Lemons", "lemons on a lemon tree, watercolor, white background", 49000699),
    ("Bicycle", "a vintage red bicycle leaning against a yellow wall with flowers", 2),
    ("Red fox", "a red fox in fresh snow at dawn, soft golden light", 1),
    ("Ramen", "a bowl of ramen with a soft-boiled egg, studio food photography", 1),
    ("Latte", "a cup of coffee with latte art on a wooden table, morning light", 2),
    ("Cabin", "a cozy wooden cabin by a lake at night under the northern lights", 0),
]
SEEDS_PROMPT, SEEDS_FIRST = EXAMPLES[4][1:]  # "Explore seeds" starts from the red fox
PAPER = "https://arxiv.org/abs/2611.30728"
CODE = "https://github.com/duanhuiran/Decide-then-Render"
PAGE = "https://duanhuiran.github.io/DtR"
TINY_VAE = {"flux1-dev": "madebyollin/taef1"}   # tiny decoder for live previews (TAESD family): the VAE's colours in a few ms
GPU_EVENT = dict(concurrency_limit=1, concurrency_id="gpu")   # one GPU job at a time, across both tabs

S: dict = {}                                # set at start-up: dtr, dtr_r, rname, tae, gpu, rec_gpu, t_ref, recorded, examples
GPU_LOCK = threading.Lock()                 # one pipeline run at a time: a closed page can leave its 50-step thread running


# ---------------------------------------------------------------------------------------------------- GPU helpers
def _locked(fn, *args, **kw):
    with GPU_LOCK:
        return fn(*args, **kw)


def _timed(fn, *args, **kw):
    torch.cuda.synchronize(); t0 = time.perf_counter()
    out = fn(*args, **kw)
    torch.cuda.synchronize()
    return out, time.perf_counter() - t0


def _latent_hw(height=1024, width=1024):
    return height // 8, width // 8


@torch.inference_mode()
def _decode(z: torch.Tensor, pool: bool = True) -> Image.Image | None:
    """A live preview of a latent (1, C, h, w) by the tiny decoder, on a 2x pooled latent (512 px) unless ``pool`` is off."""
    tae = S["tae"]
    if tae is None:
        return None
    z = z.to(tae.device, torch.bfloat16)
    x = tae.decode(F.avg_pool2d(z, 2) if pool else z, return_dict=False)[0]
    x = ((x.float().clamp(-1, 1) + 1) * 127.5).round().byte()[0].permute(1, 2, 0).cpu().numpy()
    return Image.fromarray(x)


class Live:
    """The 50-step sampler in a thread, with its step count and a live preview of its clean estimate."""

    def __init__(self, dtr: DtR, prompt: str, seed: int, emb, steps: int = 50):
        self.dtr, self.steps, self.H, self.W = dtr, steps, *_latent_hw()
        self.step, self.t0, self.seconds, self.image, self.error = 0, None, None, None, None
        self._prev, self._x0, self._sig = None, None, None
        self.thread = threading.Thread(target=self._run, args=(prompt, seed, emb), daemon=True)
        self.thread.start()

    def _cb(self, pipe, i, t, kw):
        # Everything stays on the GPU and is queued without waiting, so the sampler never stops for the preview.
        if self._sig is None:
            self._sig = pipe.scheduler.sigmas.tolist()
        x = kw["latents"].detach().float()
        if self._prev is not None:                    # x0 = x_i - sigma_i v_i, v_i from two consecutive states
            s0, s1 = self._sig[i], self._sig[i + 1]
            self._x0 = self._prev - s0 * (x - self._prev) / (s1 - s0)
        self._prev, self.step = x, i + 1
        return kw

    def _run(self, prompt, seed, emb):
        try:
            with GPU_LOCK:
                torch.cuda.synchronize(); self.t0 = time.perf_counter()
                img = self.dtr.reference(prompt, seed=seed, steps=self.steps, embeddings=emb, callback_on_step_end=self._cb)
                torch.cuda.synchronize(); self.seconds = time.perf_counter() - self.t0
            self.image = img
        except Exception as e:                        # raised again by follow()
            self.error = e

    @property
    def elapsed(self) -> float:
        return 0.0 if self.t0 is None else (self.seconds or time.perf_counter() - self.t0)

    def preview(self):
        x0 = self._x0
        return None if x0 is None else _decode(from_state(x0, self.H, self.W))

    def follow(self):
        """Wait for the run, yielding a fresh preview (or None) about every 0.7 s; raise the run's error, if any."""
        last = 0.0
        while self.thread.is_alive():
            self.thread.join(timeout=0.25)
            prev = None
            if time.perf_counter() - last > 0.7:
                prev, last = self.preview(), time.perf_counter()
            yield prev
        if self.error is not None:
            raise self.error


def _noise_image(dtr: DtR, seed: int) -> Image.Image | None:
    return _decode(draw_noise(dtr.spec, seed, dtr.device, *_latent_hw()), pool=False)


# ---------------------------------------------------------------------------------------------------- HTML pieces
def _status(text: str, live: bool = False) -> str:
    spin = "<span class='spin'></span>" if live else ""
    return f"<div class='dtr-status{' live' if live else ''}'>{spin}<span>{text}</span></div>"


def _cap(kind: str, title: str, sub: str = "", hint: str = "") -> str:
    hint = f"<span class='hint'>{hint}</span>" if hint else ""
    return f"<div class='dtr-cap'><span class='chip {kind}'>{title}</span><span class='sub'>{sub}</span>{hint}</div>"


def _race(r: dict, live: Live | None = None, note: str | None = None) -> str:
    """Bars for the 50-step sampler (running or done), DtR and Default, scaled to the 50-step time.
    ``r`` holds the seconds ``t_ref``, ``t_dtr`` and ``t_def`` that are known so far, and ``dtr_name``."""
    t_ref, el = r.get("t_ref"), (live.elapsed if live else 0.0)
    scale = max(S["t_ref"], t_ref or 0.0, el)
    if t_ref is not None:
        rows = [("50 steps", "ref", t_ref, "", f"{t_ref:.1f} s")]
    else:
        rows = [("50 steps", "ref", el, " running", f"step {live.step}/50 · {el:.1f} s" if live and live.step else "starting …")]
    if r.get("t_dtr") is not None:
        t = r["t_dtr"]
        rows.append((r["dtr_name"], "dtr", t, "", f"{t:.2f} s" + (f" · <b>{t_ref / t:.0f}× faster</b>" if t_ref else "")))
    if r.get("t_def") is not None:
        rows.append(("Default", "", r["t_def"], "", f"{r['t_def']:.2f} s"))
    bars = "".join(f"<div class='row {kind}'><span class='name'>{name}</span><div class='track'><div class='bar {kind}{run}' "
                   f"style='width:{max(0.8, min(100.0, 100.0 * t / scale)) if t else 0.0:.2f}%'></div></div>"
                   f"<span class='val'>{text}</span></div>" for name, kind, t, run, text in rows)
    note = f"Seconds measured live on {S['gpu']}." if note is None else note
    return f"<div class='dtr-race'>{bars}</div><div class='race-note'>{note}</div>"


def _ref(name: str, url: str) -> str:
    return f"<a href='{url}' target='_blank'>{name}</a>"


PAPER_CARD = (f"<div class='dtr-paper'><b>DtR is closer to the 50-step image than every compared sampler at each speed-up</b> "
              f"in the {_ref('paper', PAPER)}: the default sampler with fewer steps, a calibrated schedule, "
              f"{_ref('SharpEuler', 'https://arxiv.org/pdf/2605.11547')}, {_ref('SPEED', 'https://arxiv.org/pdf/2605.18736')}, "
              f"{_ref('MrFlow', 'https://arxiv.org/pdf/2607.01642')} and {_ref('CZP', 'https://arxiv.org/pdf/2604.09227')}. This demo runs "
              f"DtR, the default sampler and the 50-step sampler live. {_ref('See them all race on the project page', PAGE)}.</div>")


def header() -> str:
    return f"""
<div id="dtr-head">
  <h1>Demo: Decide-then-Render</h1>
  <p class="tag">Same Seed, Different Picture? Deciding Early at Low Resolution for Seed-Faithful Few-Step Flow Sampling</p>
  <div class="links"><a href="{PAPER}" target="_blank">Paper</a><a href="{CODE}" target="_blank">Code</a><a href="{PAGE}" target="_blank">Project page</a></div>
</div>"""


def footer() -> str:
    return (f"<div id='dtr-foot'>Decide-then-Render · <a href='{PAPER}' target='_blank'>Paper</a> · <a href='{CODE}' target='_blank'>Code</a> · "
            f"<a href='{PAGE}' target='_blank'>Project page</a> · Built with <a href='https://www.gradio.app' target='_blank'>Gradio</a></div>")


# ---------------------------------------------------------------------------------------------------- tab 1: compare
def compare(prompt, seed, nfe, with_default, use_renderer):
    prompt = (prompt or "").strip() or EXAMPLES[0][1]
    dtr = S["dtr_r"] if use_renderer else S["dtr"]
    seed, nfe, skip = int(seed), dtr.budgets[0] if use_renderer else int(nfe), gr.skip()
    r = dict(dtr_name=f"DtR + {S['rname'].removeprefix('FLUX.1-').removeprefix('FLUX.2-')}" if use_renderer else "DtR")
    noise = _noise_image(S["dtr"], seed)
    yield (_status("Deciding the composition at low resolution …", True), noise, noise, gr.update(value=noise, visible=with_default),
           _cap("dtr", r["dtr_name"], f"{nfe} NFEs", "Hold to compare"),
           gr.update(value=_cap("", "Default", f"{nfe} NFEs"), visible=with_default), gr.update(visible=with_default), _race(r))

    emb = _locked(S["dtr"].encode, prompt)
    img, info = _locked(dtr, prompt, nfe=nfe, seed=seed, embeddings=emb, return_info=True)
    r["t_dtr"] = info["seconds"]
    nxt = "Now the default sampler with the same budget …" if with_default else "Now the 50-step sampler …"
    yield _status(f"DtR finished in {r['t_dtr']:.2f} s. {nxt}", True), skip, img, skip, skip, skip, skip, _race(r)

    if with_default:
        dimg, r["t_def"] = _locked(_timed, S["dtr"].reference, prompt, seed=seed, steps=nfe, embeddings=emb)
        yield _status("Now the 50-step sampler from the same seed …", True), skip, skip, dimg, skip, skip, skip, _race(r)

    live = Live(S["dtr"], prompt, seed, emb)
    for prev in live.follow():
        yield (_status(f"DtR finished in {r['t_dtr']:.2f} s. The 50-step sampler is at step {live.step} of 50 …", True),
               skip if prev is None else prev, skip, skip, skip, skip, skip, _race(r, live))
    r["t_ref"] = S["t_ref"] = live.seconds
    yield (_status(f"Done. DtR {r['t_dtr']:.2f} s, 50 steps {r['t_ref']:.1f} s: <b>{r['t_ref'] / r['t_dtr']:.0f}× faster</b>. "
                   f"Press and hold the DtR image to compare."), live.image, skip, skip, skip, skip, skip, _race(r))


def pick_example(evt: gr.SelectData):
    _, prompt, seed = EXAMPLES[evt.index]
    return prompt, seed


# ---------------------------------------------------------------------------------------------------- tab 2: seeds
def previews(prompt, seed, count, nfe):
    prompt = (prompt or "").strip() or SEEDS_PROMPT
    dtr, seed, count, nfe, skip = S["dtr"], int(seed), int(count), int(nfe), gr.skip()
    emb = _locked(dtr.encode, prompt)
    items, state = [], dict(prompt=prompt, items={}, seeds=[], times={})
    off = gr.update(value="Pick a preview to render it with 50 steps", interactive=False, variant="secondary")
    yield [], _status(f"Previewing {count} seeds with DtR at {nfe} NFEs …", True), None, off, state, gr.update(visible=False), ""
    for s in range(seed, seed + count):
        img, info = _locked(dtr, prompt, nfe=nfe, seed=s, embeddings=emb, return_info=True)
        state["items"][s], state["times"][s] = img, info["seconds"]
        state["seeds"].append(s)
        items.append((img, f"seed {s} · {info['seconds']:.2f} s"))
        text = (f"{len(items)} of {count} previews …" if len(items) < count else
                "Click the preview you like, then render it with the 50-step sampler.")
        yield items, _status(text, len(items) < count), skip, skip, state, skip, skip


def _render_label(s):
    return f"Render seed {s} with 50 steps (about {S['t_ref']:.0f} s)"


def pick_seed(state, evt: gr.SelectData):
    s = state["seeds"][evt.index]
    btn = gr.update(value=_render_label(s), interactive=True, variant="primary")
    return s, btn, _status(f"Seed {s} picked."), gr.update(visible=False), ""


def render(state, picked):
    dtr, skip = S["dtr"], gr.skip()
    r = dict(t_dtr=state["times"][picked], dtr_name="DtR")
    yield (_status(f"Rendering seed {picked} with the 50-step sampler …", True), gr.update(visible=True), state["items"][picked],
           _noise_image(dtr, picked), _race(r))
    live = Live(dtr, state["prompt"], picked, _locked(dtr.encode, state["prompt"]))
    for prev in live.follow():
        yield (_status(f"Seed {picked}: the 50-step sampler is at step {live.step} of 50 …", True), skip, skip,
               skip if prev is None else prev, _race(r, live))
    r["t_ref"] = S["t_ref"] = live.seconds
    yield (_status(f"Seed {picked}: the 50-step image took {live.seconds:.1f} s. Press and hold the preview to compare."), skip, skip,
           live.image, _race(r))


# ---------------------------------------------------------------------------------------------------- layout
CSS = """
.gradio-container {max-width: 1280px !important; margin: 0 auto !important;}
#dtr-head {text-align: center; padding: 8px 8px 0;}
#dtr-head h1 {font-size: clamp(1.3rem, 5.6vw, 2.4rem); font-weight: 760; letter-spacing: -0.025em; margin: 0; line-height: 1.15; white-space: nowrap;}
#dtr-head .tag {font-size: clamp(1rem, 2.1vw, 1.15rem); font-weight: 600; margin: 8px auto 10px; max-width: 820px; color: var(--body-text-color);
  text-wrap: balance;}
#dtr-head .links a {display: inline-block; margin: 2px 4px; padding: 3px 14px; border-radius: 999px; font-size: .9rem; font-weight: 550;
  border: 1px solid var(--border-color-primary); color: var(--body-text-color); text-decoration: none;}
#dtr-head .links a:hover {border-color: var(--dtr-blue); color: var(--dtr-blue);}
:root {--dtr-blue: #0072b2; --dtr-muted: #4b5563; --dtr-track: #e9ecf1;}
.dark {--dtr-blue: #3aa6ea; --dtr-muted: #c3c9d3; --dtr-track: #2a2f38;}
.dtr-status {display: flex; align-items: center; gap: 10px; min-height: 30px; font-size: .98rem; padding: 2px 2px 6px;}
.dtr-status.live {color: var(--dtr-blue); font-weight: 600;}
.dtr-status .spin {width: 15px; height: 15px; flex: 0 0 15px; border-radius: 50%; border: 2.5px solid currentColor; border-right-color: transparent;
  animation: dtrspin .8s linear infinite;}
@keyframes dtrspin {to {transform: rotate(360deg);}}
.dtr-cap {display: flex; align-items: center; gap: 8px; min-height: 28px; margin: 0 0 6px; white-space: nowrap;}
.dtr-cap .chip {display: inline-flex; align-items: center; height: 26px; padding: 0 11px; border-radius: 999px; font-size: .86rem; font-weight: 700;
  background: var(--neutral-100); color: var(--body-text-color);}
.dark .dtr-cap .chip {background: var(--neutral-800);}
.dtr-cap .chip.ref {background: #1d1d1f; color: #fff;}
.dark .dtr-cap .chip.ref {background: #f2f2f4; color: #111;}
.dtr-cap .chip.dtr {background: var(--dtr-blue); color: #fff;}
.dtr-cap .sub {font-size: .9rem; color: var(--dtr-muted);}
.dtr-cap .hint {margin-left: auto; min-width: 0; overflow: hidden; text-overflow: ellipsis; font-size: .8rem; color: var(--dtr-muted);}
.dtr-tile img {-webkit-user-drag: none; user-select: none; -webkit-touch-callout: none;}
.dtr-tile.holdable {cursor: pointer; position: relative; touch-action: pan-y;}
.dtr-tile.holding::after {content: "50-step image"; position: absolute; left: 12px; bottom: 12px; z-index: 5; padding: 4px 10px; border-radius: 999px;
  background: rgba(17,17,17,.78); color: #fff; font-size: .8rem; font-weight: 650;}
.dtr-race {display: flex; flex-direction: column; gap: 9px; font-size: .92rem; padding: 4px 2px 0;}
.dtr-race .row {display: grid; grid-template-columns: 7.5rem minmax(0, 1fr) 11.5rem; grid-template-areas: "name track val"; gap: 4px 12px;
  align-items: center;}
.dtr-race .name {grid-area: name; font-weight: 650; min-width: 0; white-space: nowrap;}
.dtr-race .track {grid-area: track;}
.dtr-race .val {grid-area: val;}
.dtr-race .row.dtr .name, .dtr-race .row.dtr .val {color: var(--dtr-blue);}
.dtr-race .track {height: 10px; border-radius: 5px; background: var(--dtr-track); overflow: hidden; min-width: 0;}
.dtr-race .bar {height: 100%; border-radius: 5px; background: #9aa1ab; transition: width .25s linear;}
.dtr-race .bar.ref {background: #1d1d1f;}
.dark .dtr-race .bar.ref {background: #e8e8ec;}
.dtr-race .bar.dtr {background: var(--dtr-blue);}
.dtr-race .bar.running {background-image: linear-gradient(90deg, rgba(255,255,255,0) 0, rgba(255,255,255,.45) 50%, rgba(255,255,255,0) 100%);
  background-size: 200px 100%; background-repeat: no-repeat; animation: dtrshine 1.2s linear infinite;}
@keyframes dtrshine {from {background-position: -200px 0;} to {background-position: 600px 0;}}
.dtr-race .val {font-variant-numeric: tabular-nums; white-space: nowrap;}
.race-note {font-size: .82rem; color: var(--dtr-muted); margin-top: 8px;}
.dtr-paper {font-size: .88rem; line-height: 1.5; color: var(--dtr-muted); border: 1px solid var(--border-color-primary); border-radius: 12px;
  padding: 11px 14px; margin-top: 4px;}
.dtr-paper b {color: var(--body-text-color); font-weight: 650;}
.dtr-paper a, #dtr-foot a {color: var(--dtr-blue); padding: 0 !important; margin: 0 !important;}
html, body {overflow-x: hidden;}
.gradio-container {box-sizing: border-box !important;}
.dtr-sec {font-size: .92rem; font-weight: 650; margin: 6px 2px 2px; color: var(--body-text-color);}
#dtr-examples, #dtr-examples .grid-wrap {height: auto !important; min-height: 0 !important; max-height: none !important;}
.dtr-intro {font-size: .95rem; color: var(--dtr-muted); margin: 2px 0 4px;}
#dtr-foot {text-align: center; font-size: .86rem; color: var(--dtr-muted); padding: 18px 0 10px;}
#dtr-examples .caption-label {font-size: .82rem;}
#dtr-examples .grid-container {grid-template-columns: repeat(4, minmax(0, 1fr)) !important; grid-template-rows: none !important;
  grid-auto-rows: auto !important;}
@media (min-width: 721px) and (max-width: 1199px) {
  #dtr-examples .grid-container {grid-template-columns: repeat(3, minmax(0, 1fr)) !important;}
  #dtr-examples .caption-label {font-size: .76rem; max-width: 92% !important;}
}
.seed-row {align-items: end !important;}
.seed-row button {height: 42px; align-self: end;}
#dtr-seeds .thumbnail-item.selected {box-shadow: 0 0 0 3px var(--dtr-blue) !important;}
@media (max-width: 720px) {
  .dtr-race .row {grid-template-columns: minmax(0, 1fr) auto; grid-template-areas: "name val" "track track";}
  .dtr-cap .hint, .dtr-cap .sub {display: none;}
  #dtr-examples .grid-container {gap: 6px !important;}
  #dtr-examples .caption-label {font-size: .68rem; padding: 1px 5px !important; max-width: 92% !important;}
  #dtr-seeds .grid-container {grid-template-columns: repeat(2, minmax(0, 1fr)) !important;}
}
"""

HEAD = """
<meta name="description" content="Demo of Decide-then-Render: few-step sampling that keeps the 50-step picture of your seed.">
<script>
(function () {
  const pairs = {"dtr-img": "ref-img", "def-img": "ref-img", "pv-img": "ref2-img"};
  let held = null;
  function img(id) { const el = document.getElementById(id); return el ? el.querySelector("img") : null; }
  document.addEventListener("pointerdown", function (e) {
    const tile = e.target.closest && e.target.closest(".dtr-tile.holdable");
    if (!tile || !e.target.closest(".image-frame")) return;     // the picture itself, not the toolbar
    const mine = img(tile.id), ref = img(pairs[tile.id]);
    if (!mine || !ref || !ref.getAttribute("src")) return;
    held = {tile: tile, img: mine, src: mine.getAttribute("src")};
    mine.setAttribute("src", ref.getAttribute("src"));
    tile.classList.add("holding");
    e.preventDefault();
  }, true);
  function release() {
    if (!held) return;
    held.img.setAttribute("src", held.src); held.tile.classList.remove("holding"); held = null;
  }
  ["pointerup", "pointercancel", "blur"].forEach(function (ev) { window.addEventListener(ev, release, true); });
  document.addEventListener("contextmenu", function (e) { if (e.target.closest && e.target.closest(".dtr-tile.holdable")) e.preventDefault(); }, true);
})();
</script>
"""

TO_RESULTS = ("() => { if (window.innerWidth < 900) { const r = document.getElementById('{id}'); "
              "if (r) r.scrollIntoView({behavior: 'smooth', block: 'start'}); } return []; }")


def _busy(text):
    return lambda: (gr.update(interactive=False, value=text), _status("Waiting for the GPU …", True))


def _idle(text):
    return lambda: gr.update(interactive=True, value=text)


def build() -> gr.Blocks:
    budgets = sorted(b for b in PRESETS[S["dtr"].model] if b <= 4)
    labels = {budgets[-1]: f"{budgets[-1]} · closest", budgets[0]: f"{budgets[0]} · fastest"}
    choices = [(labels.get(b, str(b)), b) for b in reversed(budgets)]
    rec = S["recorded"]
    with gr.Blocks(title="Demo: Decide-then-Render", delete_cache=(3600, 3600)) as ui:
        gr.HTML(header())
        with gr.Tabs():
            with gr.Tab("Compare with 50 steps"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=4, min_width=300):
                        prompt = gr.Textbox(label="Prompt", value=rec["prompt"], lines=1, max_lines=4, placeholder="Describe an image …")
                        with gr.Row(elem_classes="seed-row"):
                            seed = gr.Number(label="Seed", value=rec["seed"], precision=0, minimum=0, scale=5, min_width=120)
                            dice = gr.Button("🎲", scale=0, min_width=48, size="md")
                        nfe = gr.Radio(choices, value=budgets[-1], label="DtR budget (NFEs)",
                                       info="One NFE is one full-resolution model call. More NFEs stay closer to the 50-step image.")
                        with_default = gr.Checkbox(True, label="Also run the default sampler with the same budget")
                        run = gr.Button("Generate", variant="primary", size="lg")
                        with gr.Accordion("Advanced", open=False, visible="dtr_r" in S):
                            use_r = gr.Checkbox(False, label=f"Render DtR's full-resolution steps with {S.get('rname')} (a distilled model)")
                        gr.HTML("<div class='dtr-sec'>Examples · click one to run it</div>")
                        ex = gr.Gallery([(im, lab) for im, (lab, _, _) in zip(S["examples"], EXAMPLES)], show_label=False, columns=4,
                                        height="auto", allow_preview=False, object_fit="cover", buttons=[], elem_id="dtr-examples")
                    with gr.Column(scale=7, min_width=320, elem_id="dtr-results"):
                        status = gr.HTML(_status("A recorded run of the first example. Press Generate to run it live."))
                        with gr.Row(equal_height=False):
                            with gr.Column(min_width=140):
                                gr.HTML(_cap("ref", "50 steps", "the standard sampler"))
                                ref_img = gr.Image(rec["ref"], type="pil", format="webp", show_label=False, interactive=False,
                                                   buttons=["download", "fullscreen"], elem_id="ref-img", elem_classes="dtr-tile")
                            with gr.Column(min_width=140):
                                dtr_cap = gr.HTML(_cap("dtr", "DtR", rec["nfe_label"], "Hold to compare"))
                                dtr_img = gr.Image(rec["dtr"], type="pil", format="webp", show_label=False, interactive=False,
                                                   buttons=["download", "fullscreen"], elem_id="dtr-img", elem_classes="dtr-tile holdable")
                        race = gr.HTML(_race(rec["race"], note=f"Recorded on {S['rec_gpu']}."))
                        with gr.Row(equal_height=False):
                            with gr.Column(scale=1, min_width=160):
                                def_cap = gr.HTML(_cap("", "Default", f"{rec['nfe']} NFEs"))
                                def_img = gr.Image(rec["default"], type="pil", format="webp", show_label=False, interactive=False,
                                                   buttons=["download", "fullscreen"], elem_id="def-img", elem_classes="dtr-tile holdable")
                            with gr.Column(scale=2, min_width=240):
                                def_text = gr.HTML("<div class='dtr-intro' style='margin-top:36px'>The default sampler with the same few "
                                                   "steps starts from the same noise but draws a different picture. Hold it to compare.</div>")
                                gr.HTML(PAPER_CARD)
                dice.click(lambda: random.randint(0, 2**31 - 1), None, seed, queue=False)
                outs = [status, ref_img, dtr_img, def_img, dtr_cap, def_cap, def_text, race]
                go_js = TO_RESULTS.replace("{id}", "dtr-results")
                for start in (gr.on([run.click, prompt.submit], _busy("Generating …"), None, [run, status], queue=False, js=go_js),
                              ex.select(pick_example, None, [prompt, seed], queue=False).then(
                                  _busy("Generating …"), None, [run, status], queue=False, js=go_js)):
                    start.then(compare, [prompt, seed, nfe, with_default, use_r], outs, show_progress_on=[race], **GPU_EVENT).then(
                        _idle("Generate"), None, run, queue=False)
            with gr.Tab("Explore seeds"):
                with gr.Row(equal_height=False):
                    with gr.Column(scale=4, min_width=300):
                        gr.HTML("<div class='dtr-intro'>Preview several seeds with DtR in a few seconds, click the one you like, and "
                                "render it with the 50-step sampler. The 50-step image keeps the preview's picture.</div>")
                        p2 = gr.Textbox(label="Prompt", value=SEEDS_PROMPT, lines=1, max_lines=4)
                        with gr.Row(elem_classes="seed-row"):
                            s2 = gr.Number(label="First seed", value=SEEDS_FIRST, precision=0, minimum=0, scale=5, min_width=120)
                            dice2 = gr.Button("🎲", scale=0, min_width=48, size="md")
                        count = gr.Slider(2, 12, value=8, step=1, label="Number of seeds")
                        nfe2 = gr.Radio(choices, value=budgets[-1], label="Preview budget (NFEs)")
                        go = gr.Button("Preview seeds", variant="primary", size="lg")
                    with gr.Column(scale=7, min_width=320, elem_id="dtr-seeds"):
                        status2 = gr.HTML(_status("Previews appear here one by one."))
                        gallery = gr.Gallery(label="Previews", show_label=False, columns=4, height="auto", allow_preview=False,
                                             object_fit="cover", buttons=[])
                        final_btn = gr.Button("Pick a preview to render it with 50 steps", interactive=False)
                        with gr.Group(visible=False) as pair:
                            with gr.Row(equal_height=False):
                                with gr.Column(min_width=140):
                                    gr.HTML(_cap("dtr", "DtR preview", "", "Hold to compare"))
                                    pv_img = gr.Image(type="pil", format="webp", show_label=False, interactive=False,
                                                      buttons=["download", "fullscreen"], elem_id="pv-img", elem_classes="dtr-tile holdable")
                                with gr.Column(min_width=140):
                                    gr.HTML(_cap("ref", "50 steps", "the standard sampler"))
                                    ref2_img = gr.Image(type="pil", format="webp", show_label=False, interactive=False,
                                                        buttons=["download", "fullscreen"], elem_id="ref2-img", elem_classes="dtr-tile")
                        race2 = gr.HTML()
                st2, picked = gr.State({}), gr.State(None)
                dice2.click(lambda: random.randint(0, 2**31 - 1), None, s2, queue=False)
                gr.on([go.click, p2.submit], _busy("Previewing …"), None, [go, status2], queue=False,
                      js=TO_RESULTS.replace("{id}", "dtr-seeds")).then(
                    previews, [p2, s2, count, nfe2], [gallery, status2, picked, final_btn, st2, pair, race2], show_progress_on=[status2],
                    **GPU_EVENT).then(_idle("Preview seeds"), None, go, queue=False)
                gallery.select(pick_seed, [st2], [picked, final_btn, status2, pair, race2], queue=False)
                final_btn.click(lambda s: gr.update(interactive=False, value=f"Rendering seed {s} …"), picked, final_btn, queue=False).then(
                    render, [st2, picked], [status2, pair, pv_img, ref2_img, race2], show_progress_on=[race2], **GPU_EVENT).then(
                    lambda s: gr.update(interactive=s is not None, value=_render_label(s) if s is not None else "Pick a preview"),
                    picked, final_btn, queue=False)
        gr.HTML(footer())
    return ui


# ---------------------------------------------------------------------------------------------------- start-up
CACHE = Path(__file__).resolve().parent / "assets" / "demo"


def _load_cache(model: str) -> bool:
    """The recorded first example and the example thumbnails, saved by an earlier start of the demo."""
    meta_f = CACHE / f"{model}.json"
    if not meta_f.exists():
        return False
    m = json.loads(meta_f.read_text())
    if m.get("examples") != [list(e) for e in EXAMPLES]:
        return False
    im = lambda name: Image.open(CACHE / name).convert("RGB")
    rec = m["recorded"]
    S["recorded"] = dict(rec, ref=im(f"{model}_ref.webp"), dtr=im(f"{model}_dtr.webp"), default=im(f"{model}_default.webp"))
    S["examples"] = [im(f"{model}_ex{i}.webp") for i in range(len(EXAMPLES))]
    S["t_ref"] = rec["race"]["t_ref"]
    S["rec_gpu"] = m["gpu"]
    return True


def _save_cache(model: str) -> None:
    CACHE.mkdir(parents=True, exist_ok=True)
    rec = {k: v for k, v in S["recorded"].items() if k not in ("ref", "dtr", "default")}
    for k in ("ref", "dtr", "default"):
        S["recorded"][k].save(CACHE / f"{model}_{k}.webp", quality=90)
    for i, t in enumerate(S["examples"]):
        t.save(CACHE / f"{model}_ex{i}.webp", quality=88)
    meta = dict(examples=[list(e) for e in EXAMPLES], recorded=rec, gpu=S["rec_gpu"])
    (CACHE / f"{model}.json").write_text(json.dumps(meta, indent=1))


def prepare(dtr: DtR, refresh: bool = False) -> None:
    """Warm up, then load or make the recorded first example and the example thumbnails."""
    S["gpu"] = torch.cuda.get_device_name()
    dtr("warm-up", nfe=2, seed=0)
    if not refresh and _load_cache(dtr.model):
        return
    S["rec_gpu"] = S["gpu"]
    _, prompt, seed = EXAMPLES[0]
    nfe = max(b for b in PRESETS[dtr.model] if b <= 4)
    emb = dtr.encode(prompt)
    t_dtr, t_def = [], []
    for _ in range(3):                                # medians of three runs each, interleaved
        img, info = dtr(prompt, nfe=nfe, seed=seed, embeddings=emb, return_info=True)
        dimg, t = _timed(dtr.reference, prompt, seed=seed, steps=nfe, embeddings=emb)
        t_dtr.append(info["seconds"]); t_def.append(t)
    live = Live(dtr, prompt, seed, emb)
    live.thread.join()
    if live.error is not None:
        raise live.error
    S["t_ref"] = live.seconds
    S["recorded"] = dict(prompt=prompt, seed=seed, nfe=nfe, nfe_label=f"{nfe} NFEs", ref=live.image, dtr=img, default=dimg,
                         race=dict(t_ref=live.seconds, t_dtr=statistics.median(t_dtr), t_def=statistics.median(t_def), dtr_name="DtR"))
    S["examples"] = [(img if (p, s) == (prompt, seed) else dtr(p, nfe=nfe, seed=s)).resize((384, 384), Image.LANCZOS)
                     for _, p, s in EXAMPLES]
    _save_cache(dtr.model)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--model", default="flux1-dev", choices=sorted(SPECS))
    ap.add_argument("--path", default=None, help="local path or repo id of the weights")
    ap.add_argument("--renderer", default=None, choices=sorted(RENDERERS), help="optional distilled renderer, under 'Advanced'")
    ap.add_argument("--renderer-path", default=None, help="local path or repo id of the renderer's weights")
    ap.add_argument("--offload", action="store_true")
    ap.add_argument("--host", default=None)
    ap.add_argument("--port", type=int, default=7860)
    ap.add_argument("--share", action="store_true")
    ap.add_argument("--refresh-cache", action="store_true", help="record the first example and the thumbnails again")
    a = ap.parse_args()
    pipe = load_pipeline(a.model, path=a.path, offload=a.offload)
    S["dtr"] = DtR(pipe)
    if a.renderer:
        S["dtr_r"] = DtR(pipe, renderer=load_renderer(a.renderer, pipe, path=a.renderer_path))
        S["rname"] = RENDERERS[a.renderer].name
        S["dtr_r"]("warm-up", nfe=S["dtr_r"].budgets[0], seed=0)
    S["tae"] = (AutoencoderTiny.from_pretrained(TINY_VAE[a.model], torch_dtype=torch.bfloat16).to(S["dtr"].device)
                if a.model in TINY_VAE else None)
    prepare(S["dtr"], refresh=a.refresh_cache)
    theme = gr.themes.Soft(primary_hue="blue", neutral_hue="slate",
                           font=[gr.themes.GoogleFont("Inter"), "ui-sans-serif", "system-ui", "sans-serif"]).set(
        button_primary_background_fill="#0072b2", button_primary_background_fill_hover="#005a8c",
        button_primary_background_fill_dark="#0a84c6", button_primary_background_fill_hover_dark="#3aa6ea",
        button_primary_text_color="#ffffff", button_primary_text_color_dark="#ffffff",
        block_label_background_fill="transparent", block_label_background_fill_dark="transparent",
        block_title_background_fill="transparent", block_title_background_fill_dark="transparent",
        block_label_text_color="*neutral_700", block_label_text_color_dark="*neutral_200",
        block_title_text_color="*neutral_700", block_title_text_color_dark="*neutral_200",
        block_info_text_color="*neutral_600", block_info_text_color_dark="*neutral_300",
        body_background_fill="*neutral_50", block_border_width="1px", block_shadow="*shadow_drop", block_radius="12px",
        body_text_color_subdued="*neutral_500")
    build().launch(server_name=a.host, server_port=a.port, share=a.share, theme=theme, css=CSS, head=HEAD, footer_links=[],
                   run_history=False)


if __name__ == "__main__":
    main()
