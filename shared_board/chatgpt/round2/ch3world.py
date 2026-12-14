"""CH3's published canvas and scoring with a once-only message instead of repeated wish lanes.

Pass the read-only lane_bench directory from claude-v1-hand in BENCH_ROOT.
Uses the existing files at fe05f73 without making changes to that checkout.
Run with -I -B. No screen, target or progress is provided after the message.
"""
import hashlib
import os
from pathlib import Path
import sys

import numpy as np
import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pen_lesson import KINDS, SPAN, RESERVED, sentence, reserved, plane, ACK

BLOBS = {
    "hand_wish_toy": "c60ead042cd2e529fbaae10986550d3711238dda",
    "vision_draw": "4596311641b10d8226f3401118cc36f95432bca9",
    "hand_trace_toy": "5379250fdeb731027ac00131a054d7fc3a086f7d",
    "hand_toy": "a24f98f636a98811e83f7274c900c3c03d526555",
    "layered": "82f1de68a984e03ad332131f9e6c6be78b12f0e0",
    "vision_eye": "64f8b834db18698588a3d8238f58bb942b871108",
}


def referee():
    root = Path(os.environ["BENCH_ROOT"]).resolve()
    for stem, expected in BLOBS.items():
        code = (root/(stem+".py")).read_bytes().replace(b"\r\n", b"\n")
        assert hashlib.sha1(f"blob {len(code)}\0".encode()+code).hexdigest()==expected, stem
    assert sys.dont_write_bytecode, "Use python -I -B"
    sys.path.insert(1, str(root))
    import hand_wish_toy as official
    assert tuple(official.vd.SHAPES)==KINDS
    assert np.array_equal([official.SIZES[k] for k in KINDS], SPAN)
    return official


def record(w, t):
    return dict(guide=w.guide, kind=w.kind, t0=t, segs=[], trace=[], first_press=None,
                lifted_end=False, ms=None, angle=w.wish[2])


def capture(item, w, before, t):
    if w.guide is None:
        return
    if w.pen:
        item["segs"].append((before, w.pos.copy()))
        item["trace"].append(w.pos.copy())
        if item["first_press"] is None:
            item["first_press"] = w.pos.copy()
    if w.event == "lifted_end":
        item["lifted_end"] = True
        item["ms"] = (t+1-item["t0"])*20


def scored(h, item):
    result = h.stroke_metrics(item)
    result["held_angle"] = bool(reserved(item["angle"]))
    return result


def measure(strokes, periods=None):
    """Unrounded marks, with no-stray/no-distance cases handled as in CH3."""
    med = lambda col: float(np.median(col)) if col else None
    def summary(sub):
        return dict(n=len(sub), started=sum(int(s["started"]) for s in sub),
                    made=sum(int(s["started"] and s["made"]) for s in sub),
                    finished=sum(int(s["started"] and s["finished"]) for s in sub),
                    **{k:med([r[k] for r in sub if r[k] is not None])
                       for k in ["coverage3", "coverage", "stray", "accuracy", "ms", "jerk"]})
    row = summary(strokes)
    row["shapes"] = {k: summary([r for r in strokes if r["kind"]==k]) for k in KINDS}
    row["angles"] = summary([r for r in strokes if r["held_angle"]])
    if periods is not None:
        row["quiet"] = dict(n=len(periods), up=sum(int(not r["pen"]) for r in periods),
                            still=sum(int(not r["move"]) for r in periods))
    return row


def subset(state, indices):
    return type(state)(*(x.index_select(0, indices) for x in state))


def replace_rows(state, indices, small):
    for x, z in zip(state, small):
        x.index_copy_(0, indices, z)
    return state


def requests(rng, k, templates):
    return [sentence(templates[rng.integers(len(templates))], i) for i in k]


def first_examples(rows, raw, item, words):
    if item["kind"] not in rows:
        rows[item["kind"]] = dict(prompt=words, kind=item["kind"], metrics=raw,
                                   intended=item["guide"].pts.round(3).tolist(),
                                   ink=np.array(item["trace"]).round(3).tolist())


def bench(h, agent, examples, templates=RESERVED, n=200, ticks=1500, seed=7):
    """Use CH3's exact simulation and collection convention. Only the prompt interface changes."""
    worlds = [h.PlainWorld(np.random.default_rng([seed, 98, i])) for i in range(n)]
    dev = agent.device
    # Reproduce the noise stream on every tick, including quiet periods.
    noise = np.random.default_rng([seed, 97])
    rng = np.random.default_rng([seed, 3329])
    state = agent.net.start(n)
    cur, request, done, periods = [None]*n, [None]*n, [], []
    quiet = [dict(pen=False, move=False) for _ in range(n)]
    answered, sent = 0, 0
    samples = {}
    def close(c, query):
        metric = scored(h, c)
        done.append(metric)
        first_examples(samples, metric, c, query)
    for t in range(ticks):
        z = noise.normal(0., 1., size=(n,2))
        on = [j for j,w in enumerate(worlds) if w.event=="guide"]
        if on:
            k, s, a, sign = (np.array(v) for v in zip(*(worlds[j].wish for j in on)))
            q = requests(rng, k, templates)
            loc = np.array([worlds[j].pos for j in on])
            off = np.array([worlds[j].guide.start for j in on])-loc + h.OFF_SD*z[on]
            origin = loc + np.clip(off, -h.S, h.S)
            ix = torch.tensor(on, device=dev)
            turn, _ = agent.observe(q, subset(state, ix), geometry=(origin, plane(s, a, sign)))
            answers, _ = agent.generate(turn)
            answered += sum(r==ACK for r in answers)
            sent += len(answers)
            for i, prompt, reply in zip(on, q, answers):
                request[i] = [prompt, reply]
            state = replace_rows(state, ix, turn.state)
        hand = torch.tensor(np.array([w.pos for w in worlds]), device=dev, dtype=torch.float32)
        # No signal about whether the task is done or where the path goes.
        move, velocity, pen, state = agent.advance(hand, state)
        out = torch.cat((move[:,None], pen[:,None], velocity), -1).double().cpu().numpy()
        for i, w in enumerate(worlds):
            m, p, speed = out[i,0]>0, out[i,1]>0, out[i,2:]
            if quiet[i] is not None:
                quiet[i]["move"] |= bool(m)
                quiet[i]["pen"] |= bool(p)
            before = w.pos.copy()
            w.step(bool(m), speed, bool(p), practice=False)
            if cur[i] is not None:
                capture(cur[i], w, before, t)
            if w.event=="guide":
                if quiet[i] is not None:
                    periods.append(quiet[i])
                quiet[i] = None
                cur[i] = record(w, t+1)
            elif w.event in ("gone", "missed"):
                if cur[i] is not None:
                    close(cur[i], request[i])
                cur[i] = None
                quiet[i] = dict(move=False, pen=False)
    for c, prompt, q in zip(cur, request, quiet):
        if c is not None and c["lifted_end"]:
            close(c, prompt)
        if q is not None:
            periods.append(q)
    examples["first_by_kind"] = samples
    stats = measure(done, periods)
    stats["ack"] = [answered, sent]
    if n==200:
        published = h.summarize(done, periods)
        for k, name in [("started", "started_pct"), ("made", "start_and_made_pct"),
                        ("finished", "start_and_finish_pct")]:
            assert round(100*stats[k]/stats["n"],2)==published[name]
        assert round(stats["coverage3"],4)==published["coverage3_median"]
        assert round(100*stats["quiet"]["up"]/len(periods),2)==published["quiet_pen_pct"]
    return stats


def fixed(h, agent, seed, wrong, templates=RESERVED, per=64):
    """An independent word-only request per trial. All geometry defaults are model defaults."""
    rng = np.random.default_rng([seed, 72155])
    true = np.repeat(np.arange(7), per)
    n = len(true)
    alternate = (true+rng.integers(1, 7, size=n)) % 7
    words = requests(rng, true, templates)
    if wrong:
        # Hold even the article constant when changing just the name.
        words = [q.replace(KINDS[k], KINDS[o]) for q,k,o in zip(words,true,alternate)]
    turn, _ = agent.observe(words)
    answers, _ = agent.generate(turn)
    state = turn.state
    worlds = [h.PlainWorld(np.random.default_rng([seed, 833, i])) for i in range(n)]
    items = []
    for w, k in zip(worlds, true):
        w.kind = KINDS[k]
        pts = h.plain_shape(w.kind, 16., 0., 1.)
        w.guide = h.vd.Path_(pts+64.-pts[:1])
        w.wish = (k,16.,0.,1.)
        w.phase, w.react = "approach", 0
        items.append(record(w, 0))
    end = np.zeros(n, bool)
    for t in range(401):
        hand = torch.tensor(np.array([w.pos for w in worlds]), device=agent.device, dtype=torch.float32)
        m, v, p, state = agent.advance(hand, state)
        out = torch.cat((m[:,None], p[:,None], v), -1).double().cpu().numpy()
        for i in np.flatnonzero(~end):
            w = worlds[i]
            before = w.pos.copy()
            w.step(bool(out[i,0]>0), out[i,2:], bool(out[i,1]>0), practice=False)
            capture(items[i], w, before, t)
            end[i] = w.event in ("gone", "missed")
        if end.all():
            break
    stats = measure([scored(h, item) for item in items])
    stats["ack"] = [sum(r==ACK for r in answers), len(answers)]
    return stats
