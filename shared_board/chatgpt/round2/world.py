"""J1 closed-loop assessment. No answer, target position or task id is passed to the agent."""
import argparse
import hashlib
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
import assess
from train import clock, setup
from lessons import WORK, load_json, save_json, Codec
from scenes import (COLOURS, TELL, CORRECT, SAY, SINGLE, NAMED, FAV, LOOK, ACK, scene, mask)
from speak import Stream, restore
from joint import SIDE, JointStream, loaded, clip_speed
from reserve import reword

N = 384
NEW = ("Move over to the {v} target.", "Can you touch {v} please?",
       "Please go to {v} now.", "Reach the spot that is {v}.",
       "Take the mouse to the {v} spot.", "I want you to move to {v}.")
assert not set(NEW).intersection(NAMED)


def colour_lines(template, choices):
    return [template.format(v=COLOURS[i]) for i in choices]


def phrases(rng, templates, choices):
    template = rng.integers(len(templates), size=len(choices))
    return [templates[t].format(v=COLOURS[i]) for i, t in zip(choices, template)], template


def run_motion(system, eye, state, pos, goal, ticks):
    """The interpreter maintains the world only. No look-ahead or stopping near the answer."""
    distances, moves = [], []
    if isinstance(system, JointStream):
        fixed = system.motor_fixed
    else:
        fixed = system.cells.physical()
    for _ in range(ticks):
        if isinstance(system, JointStream):
            gate, velocity, state = system.net.tick(state, pos, eye, fixed)
        else:
            gate, velocity, state = system.step(eye, pos[:, None], state, fixed)
            gate, velocity = gate[:, 0], velocity[:, 0]
        goes = gate > 0
        pos = (pos + clip_speed(velocity) * goes[:, None]).clamp(0, SIDE-1)
        moves.append(goes)
        distances.append(torch.linalg.vector_norm(goal-pos, dim=-1))
    distance, moved = torch.stack(distances, dim=1), torch.stack(moves, dim=1)
    return state, pos, distance, moved


def grade(distance, moved):
    n = len(distance)
    hit = (distance[:, :100] <= 1.5).any(1)
    held = (distance[:, -10:] <= 1.5).all(1)
    median = float(np.median(distance[hit, -20:].mean(1).cpu().numpy())) if hit.any() else None
    counts = dict(n=n, held=int(held.sum()), hit=int(hit.sum()), median=median,
                  quiet=int((~moved.any(1)).sum()), held20=int((distance[:, -20:] <= 1.5).all(1).sum()),
                  final_travel=int(moved[:, -10:].any(1).sum()), last_error=float(distance[:, -1].mean()))
    return counts, held.cpu().numpy()


def chat_lines(rng, prompts, n):
    return [prompts[j] for j in rng.integers(len(prompts), size=n)]


def input_hash(h, screen, colours, texts):
    for arr in (*screen, colours):
        h.update(arr.tobytes())
    for line in texts:
        h.update((line+"\n").encode("utf-8"))


def single(run, c, device, stats, samples, loader=loaded):
    seed, system = int(run[1]), {}
    for kind in ("hand", "joint"):
        net, meta = loader(kind, run, c, device)
        assert meta["updates"] == 2400
        stats[kind] = dict(meta=meta)
        system[kind] = net if kind == "hand" else JointStream(net, c)
    rng = np.random.default_rng(810151 + seed)
    view = scene(rng, N, True)
    want = rng.integers(3, size=N)
    prompt = [SINGLE[0]] * N
    h = hashlib.blake2b(digest_size=12)
    input_hash(h, view, want, prompt)
    stats["single_checksum"] = h.hexdigest()
    start, goal = (torch.tensor(x, device=device) for x in (view.start, view.goals(want)))
    for name, n in [("single", 1), ("blank", 0)]:
        frame = view.raster(mask(want, np.full(N, n)), device)
        for kind, model in system.items():
            if kind == "hand":
                eye, st = model.sense(frame, model.tonic[None].expand(N, -1)), None
            else:
                turn, eye = model.observe(prompt, frame=frame)
                out, aux = model.generate(turn)
                st = turn.state
                samples[name] = out[:6]
                stats[name+"_ack"] = sum(y==ACK for y in out)
            _, _, di, go = run_motion(model, eye, st, start, goal, 120)
            stats[kind][name] = grade(di, go)[0]
    return system["joint"]


def discrete(model, seed, ordinary, stats, samples, new=NEW):
    dev = model.device
    rng = np.random.default_rng(920909 + seed)
    h = hashlib.blake2b(digest_size=12)
    for test in ("named", "new", "colour", "chat", "memory"):
        view = scene(rng, N, True)
        want = rng.integers(3, size=N)
        visible = np.full(N, 3)
        if test == "colour":
            item = rng.permutation(N) % 4
            want, visible = item % 3, (item != 3).astype(int)
        start, goal = (torch.tensor(x, device=dev) for x in (view.start, view.goals(want)))
        frame = view.raster(mask(want, visible), dev)
        filler = chat_lines(rng, ordinary, N)
        if test == "chat":
            prompt, family = filler, None
        else:
            groups = dict(named=NAMED, new=new, colour=LOOK, memory=FAV)
            prompt, family = phrases(rng, groups[test], want)
        input_hash(h, view, want, prompt)
        variants = [test]
        if test in ("named", "new"):
            variants += [test+"_shuffle"]
            perm = rng.permutation(N)
            h.update(perm.tobytes())
        if test == "memory":
            variants += ["unchanged", "erase"]
            old = (want + rng.integers(1, 3, size=N)) % 3
            first = colour_lines(TELL, old)
            change = colour_lines(CORRECT, want)
            input_hash(h, view, want, first+change+filler)
        for label in variants:
            shuffle = torch.as_tensor(perm, device=dev) if label.endswith("_shuffle") else None
            st = None
            example = []
            if test == "memory":
                lines = [first, change, filler] if label!="unchanged" else [colour_lines(TELL, want), filler]
                for xs in lines:
                    out, st, _ = model.live(xs, st)
                    example.append([xs[0], out[0]])
                if label == "erase":
                    st = None
            turn, eye = model.observe(prompt, st, frame, shuffle)
            out, info = model.generate(turn)
            _, pos, di, go = run_motion(model, eye, turn.state, start, goal, 150)
            r, good = grade(di, go)
            r.update(finished=sum(info["finished"]), ack=sum(y == ACK for y in out))
            if test == "colour":
                eq = np.array([a==SAY[j] for a, j in zip(out, item)])
                r.update(exact=int(eq.sum()), exact_by_colour=[int(eq[item==j].sum()) for j in range(4)])
            if family is not None:
                r["by_form"] = [[int((family==j).sum()), int(good[family==j].sum())]
                                for j in range(len(groups[test]))]
            if test == "memory":
                stale = torch.tensor(view.goals(old), device=dev)
                r["ended_at_old"] = int((torch.linalg.vector_norm(pos-stale, dim=-1)<=1.5).sum())
            samples[label] = dict(history=example, last=[
                [prompt[j], out[j], COLOURS[want[j]] if visible[j] else "empty", bool(good[j])] for j in range(8)])
            stats[label] = r
    stats["discrete_checksum"] = h.hexdigest()


def continuous(model, seed, ordinary, stats, samples, new=NEW):
    """One full state and a physical hand per stream. It never teleports at a prompt."""
    n, dev = 96, model.device
    rng = np.random.default_rng(441001 + seed)
    h = hashlib.blake2b(digest_size=12)
    pos = torch.tensor(rng.uniform(0., SIDE-1, (n, 2)), dtype=torch.float32, device=dev)
    st = None
    total = {}
    transcript = []
    for _ in range(3):
        want = rng.integers(3, size=n)
        old = (want + rng.integers(1, 3, size=n)) % 3
        series = [("tell", old, colour_lines(TELL, old)),
                  ("correct", want, colour_lines(CORRECT, want)),
                  ("chat", want, chat_lines(rng, ordinary, n)),
                  ("memory", want, phrases(rng, FAV, want)[0])]
        for k, forms in (("named", NAMED), ("new", new), ("named", NAMED)):
            col = rng.integers(3, size=n)
            series.append((k, col, phrases(rng, forms, col)[0]))
        for k, col, words in series:
            # Never use the agent's trajectory to choose the next scene.
            view = scene(rng, n, True)
            frame = view.raster(np.ones((n, 3), bool), dev)
            input_hash(h, view, col, words)
            turn, eye = model.observe(words, st, frame)
            y, _ = model.generate(turn)
            goal = torch.tensor(view.goals(col), device=dev)
            active = k in ("named", "new", "memory")
            st, pos, di, go = run_motion(model, eye, turn.state, pos, goal, 150 if active else 120)
            right = (di[:, -10:] <= 1.5).all(1) if active else ~go.any(1)
            for key in (k, "move" if active else "wait"):
                rec = total.setdefault(key, [0, 0])
                rec[0] += int(right.sum())
                rec[1] += n
            transcript.append([words[0], y[0], COLOURS[col[0]] if active else "quiet", bool(right[0])])
    stats["stream"] = total
    stats["stream_checksum"] = h.hexdigest()
    samples["stream"] = transcript


def speech(model, p, d, seed, samples):
    assess.MADE = set(p["made"])
    row = dict(chat=assess.conversation(model, p, samples))
    people = p[str(seed)]["long"]
    row["familiar"] = assess.long_session(model, d, people, samples, "familiar")
    row["blind"] = assess.long_session(model, d, reword(people, seed, False, 1), samples, "blind")
    return row


@torch.inference_mode()
def test(run, d, p, stage, device, prefix="J1", loader=loaded, new=NEW):
    name = f"{prefix}_{run}_{stage}"
    row = dict(run=run, started=clock(), stage=stage)
    samples = {}
    seed = int(run[1])
    c = Codec(d)
    print(row["started"], name, flush=True)
    if stage=="world":
        model = single(run, c, device, row, samples, loader)
        ordinary = [r["q"] for r in p["test"] if r["set"]=="new pairing"]
        discrete(model, seed, ordinary, row, samples, new)
        continuous(model, seed, ordinary, row, samples, new)
    else:
        assert device == "cpu"
        old = Stream(restore(run, "mixed", c, device, prefix="L1R")[0], c)
        row["old"] = speech(old, p, d, seed, {})
        joint = JointStream(loader("joint", run, c, device)[0], c)
        row["joint"] = speech(joint, p, d, seed, samples)
    row["ended"] = clock()
    save_json(WORK / f"{name}_examples.json", samples)
    save_json(WORK / f"{name}_result.json", row)
    print(row["ended"], name, "finished", flush=True)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="+")
    ap.add_argument("--stage", choices=("world", "language"), default="world")
    ap.add_argument("--device", default="cuda")
    args = ap.parse_args()
    setup(args.device)
    d, p = (load_json(WORK / f"{n}.json") for n in ("practice", "panels"))
    for run in args.runs:
        test(run, d, p, args.stage, args.device)


if __name__ == "__main__":
    main()
