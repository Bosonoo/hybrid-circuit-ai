"""Can LFM3-Omni-2B reason about drawings with its own eyes? A probe before building a reasoning drawing system.

    .venv\\Scripts\\python.exe draw_probe.py            # about 5 minutes; logs\\draw_probe.json, images in draw_probe\\

No training. Ten subjects drawn as wobbly line sketches (like the hand will make) at random sizes and places, then
five abilities, each against its chance level:
  recognise   what is this a drawing of (choose from the 10 subjects)                         chance 10%
  locate      where is the circle / square / triangle (x, y as % of the page); right within 12%  chance ~5%
  missing     we are drawing a <subject>; which part is still missing (choose from its parts)   chance 1/parts
  next        where should the centre of that missing part go (x, y %); right within 15%      chance ~7%
  judge       we asked for a <subject>: does this show one? (half do, half are another subject) chance 50%
"""
from __future__ import annotations

import json
import math
import re
import sys
import time
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw

HERE = Path(__file__).resolve().parent
OUT = HERE / "draw_probe"
LOGS = HERE / "logs"
SIZE = 384


# ---------------------------------------------------------------- sketches (unit square, y down)

def circle(cx, cy, r, n=40):
    return [[(cx + r * math.cos(t), cy + r * math.sin(t)) for t in np.linspace(0, 2 * math.pi, n)]]


def ellipse(cx, cy, rx, ry, n=40):
    return [[(cx + rx * math.cos(t), cy + ry * math.sin(t)) for t in np.linspace(0, 2 * math.pi, n)]]


def poly(*pts, closed=True):
    p = list(pts)
    return [p + [p[0]] if closed else p]


def line(a, b):
    return [[a, b]]


def arc(cx, cy, r, a0, a1, n=20):
    return [[(cx + r * math.cos(math.radians(t)), cy + r * math.sin(math.radians(t))) for t in np.linspace(a0, a1, n)]]


SUBJECTS = {
    "house": {"walls": poly((0.25, 0.45), (0.75, 0.45), (0.75, 0.85), (0.25, 0.85)),
              "roof": poly((0.2, 0.45), (0.5, 0.18), (0.8, 0.45), closed=False),
              "door": poly((0.45, 0.85), (0.45, 0.66), (0.55, 0.66), (0.55, 0.85), closed=False),
              "window": poly((0.3, 0.52), (0.4, 0.52), (0.4, 0.6), (0.3, 0.6))},
    "tree": {"trunk": poly((0.45, 0.9), (0.45, 0.6), (0.55, 0.6), (0.55, 0.9), closed=False),
             "crown": circle(0.5, 0.4, 0.22)},
    "sun": {"disc": circle(0.5, 0.5, 0.17),
            "rays": [s for k in range(8) for s in line((0.5 + 0.24 * math.cos(k * math.pi / 4), 0.5 + 0.24 * math.sin(k * math.pi / 4)),
                                                         (0.5 + 0.38 * math.cos(k * math.pi / 4), 0.5 + 0.38 * math.sin(k * math.pi / 4)))]},
    "smiley": {"face": circle(0.5, 0.5, 0.36), "eyes": circle(0.38, 0.4, 0.04) + circle(0.62, 0.4, 0.04),
               "mouth": arc(0.5, 0.52, 0.2, 25, 155)},
    "fish": {"body": ellipse(0.43, 0.5, 0.26, 0.15), "tail": poly((0.69, 0.5), (0.88, 0.35), (0.88, 0.65)),
             "eye": circle(0.3, 0.46, 0.025)},
    "flower": {"centre": circle(0.5, 0.33, 0.06),
               "petals": [s for k in range(6) for s in circle(0.5 + 0.13 * math.cos(k * math.pi / 3),
                                                              0.33 + 0.13 * math.sin(k * math.pi / 3), 0.065)],
               "stem": line((0.5, 0.47), (0.5, 0.92))},
    "star": {"star": [[(0.5 + (0.36 if k % 2 == 0 else 0.15) * math.cos(math.pi / 2 * 3 + k * math.pi / 5),
                        0.52 + (0.36 if k % 2 == 0 else 0.15) * math.sin(math.pi / 2 * 3 + k * math.pi / 5)) for k in range(11)]]},
    "boat": {"hull": poly((0.18, 0.65), (0.82, 0.65), (0.7, 0.8), (0.3, 0.8)), "mast": line((0.5, 0.65), (0.5, 0.18)),
             "sail": poly((0.5, 0.2), (0.5, 0.6), (0.76, 0.6))},
    "car": {"body": poly((0.12, 0.5), (0.88, 0.5), (0.88, 0.7), (0.12, 0.7)),
            "cabin": poly((0.3, 0.5), (0.38, 0.33), (0.64, 0.33), (0.72, 0.5), closed=False),
            "wheels": circle(0.3, 0.72, 0.08) + circle(0.7, 0.72, 0.08)},
    "cat": {"head": circle(0.5, 0.56, 0.26), "ears": poly((0.3, 0.42), (0.32, 0.18), (0.46, 0.32), closed=False) +
            poly((0.54, 0.32), (0.68, 0.18), (0.7, 0.42), closed=False),
            "eyes": circle(0.41, 0.52, 0.03) + circle(0.59, 0.52, 0.03),
            "whiskers": line((0.2, 0.62), (0.4, 0.64)) + line((0.2, 0.7), (0.4, 0.67)) + line((0.6, 0.64), (0.8, 0.62)) +
            line((0.6, 0.67), (0.8, 0.7))},
}


def centre(strokes):
    pts = np.array([p for s in strokes for p in s])
    return (pts.min(0) + pts.max(0)) / 2


def render(parts, rng, path, scale=None, shift=None):
    """Wobbly pen lines on a white page; returns the transform (scale, shift) used."""
    scale = rng.uniform(0.65, 1.0) if scale is None else scale
    shift = rng.uniform(-(1 - scale) / 2, (1 - scale) / 2, 2) if shift is None else shift
    img = Image.new("RGB", (SIZE, SIZE), "white")
    d = ImageDraw.Draw(img)
    for strokes in parts:
        for s in strokes:
            pts = []
            for a, b in zip(s[:-1], s[1:]):
                for t in np.linspace(0, 1, 6, endpoint=False):
                    x, y = a[0] + (b[0] - a[0]) * t, a[1] + (b[1] - a[1]) * t
                    pts.append(x)
                    pts.append(y)
            pts += list(s[-1])
            xy = np.array(pts).reshape(-1, 2)
            xy = (xy - 0.5) * scale + 0.5 + shift
            xy += rng.normal(0, 0.003, xy.shape)                     # the hand's wobble
            d.line([tuple(p) for p in (xy * SIZE)], fill="black", width=3, joint="curve")
    img.save(path)
    return scale, shift


def to_page(p, scale, shift):
    return (np.asarray(p) - 0.5) * scale + 0.5 + shift


# ---------------------------------------------------------------- asking

def ask(lm, image, text, max_new=24):
    conv = [{"role": "user", "content": [{"type": "image", "image": str(image)}, {"type": "text", "text": text}]}]
    return lm.generate(conv, mode="text", max_new_tokens=max_new).text


def first_xy(reply):
    nums = [float(x) for x in re.findall(r"-?\d+(?:\.\d+)?", reply)]
    return (nums[0] / 100, nums[1] / 100) if len(nums) >= 2 else None


XY = " Answer with two numbers only: x as a percent of the width from the left, then y as a percent of the height from the top."


def main():
    from lfm3_core import Lfm3
    OUT.mkdir(exist_ok=True)
    LOGS.mkdir(exist_ok=True)
    rng = np.random.default_rng(0)
    lm = Lfm3().load()
    names = list(SUBJECTS)
    rows, res = [], {}
    t0 = time.perf_counter()

    def record(ability, ok, **kw):
        res.setdefault(ability, []).append(bool(ok))
        rows.append(dict(ability=ability, right=bool(ok), **kw))

    for i in range(40):                                          # recognise
        subj = names[i % 10]
        p = OUT / f"recognise_{i:02d}.png"
        render(SUBJECTS[subj].values(), rng, p)
        opts = list(rng.permutation(names))
        r = ask(lm, p, f"This is a simple line drawing. What is it a drawing of? Choose one: {', '.join(opts)}. "
                       "Answer with the one word.")
        record("recognise", subj in r.lower() and sum(n in r.lower() for n in names) == 1, subject=subj, reply=r)
    for i in range(40):                                          # locate
        shape = ["circle", "square", "triangle"][i % 3]
        c = rng.uniform(0.2, 0.8, 2)
        s = {"circle": circle(c[0], c[1], 0.09), "square": poly(*(c + np.array(o) for o in
             ((-.08, -.08), (.08, -.08), (.08, .08), (-.08, .08)))),
             "triangle": poly(c + (0, -.1), c + (.1, .08), c + (-.1, .08))}[shape]
        p = OUT / f"locate_{i:02d}.png"
        render([s], rng, p, scale=1.0, shift=np.zeros(2))
        r = ask(lm, p, f"Where is the {shape} in this picture?" + XY)
        xy = first_xy(r)
        err = None if xy is None else float(np.hypot(*(np.array(xy) - c)))
        record("locate", err is not None and err <= 0.12, shape=shape, truth=[round(float(v), 3) for v in c],
               reply=r, error=err)
    multi = [n for n in names if len(SUBJECTS[n]) > 1]
    for i in range(36):                                          # missing, then next
        subj = multi[i % len(multi)]
        parts = list(SUBJECTS[subj])
        gone = parts[int(rng.integers(len(parts)))]
        p = OUT / f"missing_{i:02d}.png"
        sc, sh = render([v for k, v in SUBJECTS[subj].items() if k != gone], rng, p)
        r = ask(lm, p, f"We are drawing a {subj}. Which part is still missing? Choose one: "
                       f"{', '.join(rng.permutation(parts))}. Answer with the one word.")
        record("missing", gone in r.lower() and sum(k in r.lower() for k in parts) == 1, subject=subj, missing=gone,
               reply=r)
        truth = to_page(centre(SUBJECTS[subj][gone]), sc, sh)
        r2 = ask(lm, p, f"We are drawing a {subj} and the {gone} is still missing. Where should the centre of the "
                        f"{gone} go?" + XY)
        xy = first_xy(r2)
        err = None if xy is None else float(np.hypot(*(np.array(xy) - truth)))
        record("next", err is not None and err <= 0.15, subject=subj, part=gone, truth=[round(float(v), 3) for v in truth],
               reply=r2, error=err)
    for i in range(40):                                          # judge
        asked = names[i % 10]
        shown = asked if i % 2 == 0 else names[(i % 10 + 1 + int(rng.integers(9))) % 10]
        p = OUT / f"judge_{i:02d}.png"
        render(SUBJECTS[shown].values(), rng, p)
        r = ask(lm, p, f"We asked for a drawing of a {asked}. Does this drawing show a {asked}? Answer yes or no.", 8)
        said_yes = r.strip().lower().startswith("yes")
        record("judge", said_yes == (asked == shown), asked=asked, shown=shown, reply=r)

    chance = dict(recognise=0.10, locate=0.05, missing=float(np.mean([1 / len(SUBJECTS[n]) for n in multi])),
                  next=0.07, judge=0.5)
    summary = {k: dict(right=round(float(np.mean(v)), 3), n=len(v), chance=round(chance[k], 3)) for k, v in res.items()}
    for k in ("locate", "next"):
        e = [r["error"] for r in rows if r["ability"] == k and r["error"] is not None]
        summary[k]["median_error_pct"] = round(float(np.median(e)) * 100, 1) if e else None
        summary[k]["answered_with_xy"] = len(e)
    (LOGS / "draw_probe.json").write_text(json.dumps(dict(date=time.strftime("%Y-%m-%d %H:%M:%S"), summary=summary,
                                                          seconds=round(time.perf_counter() - t0), rows=rows), indent=2))
    print(json.dumps(summary, indent=1))


if __name__ == "__main__":
    sys.exit(main())
