"""CF1: evaluate M3 v2c and the H control on D3 fixed/fresh fact streams.

Run with python -I -B -u cg_native_facts.py check, then run --arm M --seed 1.
TALK_DATA contains the original synthetic corpus and turns12 checkpoints.
Only aggregate results are exported. See pass_marks_cg_native_facts.txt.
"""
import argparse
import contextlib
import json
import math
import os
import sys
import time
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import d3_facts as d3
import d3c_fresh_values as fresh
import native_mem_lm_v2 as native
import remember as rm
import talk

WORK = talk.DATA / "chatgpt-v1"
OUT = HERE / "results" / "cg_native_facts"
NATIVE_KEEP = ("M_ctx", "M_sp", "E_K", "E_Vc", "E_Vch", "E_occ", "E_rec")
SEEDS = (1, 2, 3)
ARMS = ("M", "H")
SKILL = ("held_out_bits", "names_subject_from_rest", "follow_up_names_subject")
BATCH = 128


def write_json(obj, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    tmp.write_text(json.dumps(obj, indent=2, allow_nan=False) + "\n", encoding="utf-8")
    tmp.replace(path)


def save(snapshot, path):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".tmp")
    torch.save(snapshot, tmp)
    tmp.replace(path)


def weights(path, dev="cpu"):
    return torch.load(path, map_location=dev, weights_only=True)


def ckpt(arm, seed, recipe="fresh"):
    return WORK / f"cf1_{arm}_{recipe}_s{seed}.pt"


def setup(args):
    torch.set_num_threads(1)
    rm.set_data("turns12")
    if not torch.cuda.is_available():
        return "cpu"
    total = torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(1., args.gpu_mem_gb * 2**30 / total))
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    return "cuda"


class CachedVocab:
    """Use the identical UTF-32 table across calls to avoid allocating it per line."""
    def __init__(self, original):
        self.original = original
        self.table = np.full(0x110000, original.other, dtype=np.int64)
        for i, char in enumerate(original.chars):
            self.table[ord(char)] = i

    def __getattr__(self, name):
        return getattr(self.original, name)

    def encode(self, text):
        return self.table[np.frombuffer(text.encode("utf-32-le", errors="replace"), dtype="<u4")]


def load(arm, seed, dev, start=None):
    rm.set_data("turns12")
    vocab = CachedVocab(rm.vocab_of_text())
    if arm == "M":
        net = native.build_net(vocab.size, seed, dev, rev="v2c")
        path = native.ckpt_path("turns12", seed, rev="v2c")
        step = native.NativeStepperV2
    elif arm == "H":
        net = rm.build("H", vocab, seed, dev)
        path = rm.ckpt_path("H", seed)
        step = rm.Stepper
    else:
        raise ValueError(arm)
    blob = weights(start or path)
    if start is not None:
        assert blob["seed"] == seed and blob["arm"] == arm
    net.load_state_dict(blob["model"], strict=True)
    net.eval()
    return net, vocab, lambda b: step(net, b, dev, d3.an.ANSWER_TEMP)


@contextlib.contextmanager
def keep_only(names):
    # The original benchmark asks restart() what named tensors to keep.
    old = d3.KEEP
    try:
        d3.KEEP = names
        yield
    finally:
        d3.KEEP = old


def percent(p, n):
    """Lossless conversion of the upstream two-decimal rates to integer counts."""
    assert 0 <= p <= 100 and 0 < n < 10000
    hits = round(n * p / 100)
    assert abs(p - 100 * hits / n) <= 0.005001
    return 100 * hits / n


def aggregate(fx, n):
    return {k: percent(p, n) for k, p in fx.items() if not k.endswith("examples")}


@torch.no_grad()
def old_skills(net, mk, vocab, dev, seed, tag):
    # Bound the peak evaluation memory on the laptop. Test records are identical.
    original = rm.held_bits
    bits = []

    def measured(model, rows, d, nl):
        bits.append(original(model, rows, d, nl, B=16))
        return bits[-1]

    try:
        rm.held_bits = measured
        old = d3.old_skills(net, mk, vocab, dev, seed, tag)
    finally:
        rm.held_bits = original
    old[SKILL[0]] = bits[0]
    for key in SKILL[1:]:
        old[key] = percent(old[key], old["n"])
    return old


@torch.no_grad()
def immediate(facts, mk, vocab, dev, seed, wipe=False):
    # First 512 cases and generator of fact_tests, also used in D4's SL5.
    rng = np.random.default_rng(55_000 + seed)
    gen = torch.Generator(device=dev).manual_seed(77_000 + seed)
    cases = []
    for _ in range(d3.N_CASES):
        s = int(rng.integers(len(d3.SLOTS)))
        cases.append((s, facts.value(rng, s, "held")))
    turns = [[facts.tell(s, v) for s, v in cases], [facts.ask(s) for s, _ in cases]]
    with keep_only(()):
        reply = d3.converse(mk, vocab, dev, turns, gen, 0 if wipe else None)[-1]
    return 100 * sum(d3.has(a, v) for a, (_, v) in zip(reply, cases)) / len(cases)


def evaluate(arm, seed, net, mk, vocab, dev, tag):
    net.eval()
    facts = d3.Facts(vocab)
    with keep_only(NATIVE_KEEP if arm == "M" else d3.KEEP):
        fx = aggregate(d3.fact_tests(facts, mk, vocab, dev, seed, tag), d3.N_CASES)
    fx["full_wipe"] = immediate(facts, mk, vocab, dev, seed, wipe=True)
    return dict(facts=fx, old=old_skills(net, mk, vocab, dev, seed, tag))


def update(net, opt, rows, nl, dev, steps, lr, chunk, recompute):
    arrays = rm.make_batch(rows, None, nl, False)
    x, y, m = (torch.from_numpy(a).to(dev) for a in arrays)
    mass = float(arrays[2].sum())
    assert mass > 0
    for group in opt.param_groups:
        group["lr"] = lr
    opt.zero_grad(set_to_none=True)
    total = torch.zeros((), device=dev)
    for i in range(0, len(rows), chunk):
        sl = slice(i, i + chunk)
        mask = arrays[2][sl]
        last = np.nonzero(mask.any(axis=0))[0]
        if not len(last):
            continue
        t = int(last[-1]) + 1
        bits = net.seq_loss(x[sl, :t], y[sl, :t], m[sl, :t], steps, talk.CHAR_S / steps,
                            ckpt=recompute)
        part = bits * (float(mask.sum()) / mass)
        part.backward()
        total.add_(part.detach())
    torch.nn.utils.clip_grad_norm_(net.parameters(), 1., error_if_nonfinite=True)
    b = float(total)
    if not math.isfinite(b):
        raise ValueError("non-finite loss")
    opt.step()
    return b


def train(net, vocab, dev, arm, seed, tag, n, rows_at, pick_seed, args):
    """D3 loss. Exact optimizer and cursor recovery on interruption."""
    nl = rm.vocab_ids(vocab)[0]
    lr0 = 0.005 if arm == "M" else 0.0005
    chunk = args.chunk if arm == "M" else args.h_chunk
    recompute = arm == "M" and not args.no_recompute
    info = dict(tag=tag, seed=seed, arm=arm, updates=n, chunk=chunk, lr=lr0,
                recompute=recompute, batch=BATCH)
    resume = WORK / (tag + ".resume.pt")
    log, first, elapsed = [], 0, 0.
    pick = np.random.default_rng(pick_seed).integers(0, 2, n + 1)
    opt = torch.optim.Adam(net.parameters(), lr=lr0)
    if resume.exists():
        saved = weights(resume)
        assert saved["info"] == info
        net.load_state_dict(saved["model"])
        opt.load_state_dict(saved["opt"])
        first, log, elapsed = saved["done"], saved["log"], saved["elapsed"]
        del saved
    t0, recent = time.perf_counter(), []
    net.train()
    for u in range(first, n):
        lr = lr0 * (0.1 + 0.45 * (1 + math.cos(math.pi * u / n)))
        rows = rows_at(u)
        assert len(rows) == BATCH
        b = update(net, opt, rows, nl, dev, (2, 4)[int(pick[u])], lr, chunk, recompute)
        recent.append(b)
        if u + 1 in (1, 5, 10) or (u + 1) % 50 == 0 or u + 1 == n:
            sec = elapsed + time.perf_counter() - t0
            print(f"{tag} {u+1}/{n} {sum(recent)/len(recent):.4f} bits {sec/(u+1):.3f}s/update", flush=True)
            if (u + 1) % 50 == 0 or u + 1 == n:
                log.append([u + 1, round(sum(recent) / len(recent), 5)])
                recent = []
                save(dict(model=net.state_dict(), opt=opt.state_dict(), done=u + 1,
                          info=info, log=log, elapsed=sec), resume)
    net.eval()
    return dict(**info, log=log, seconds=round(elapsed + time.perf_counter() - t0, 1))


def run(args, dev):
    arm, seed = args.arm, args.seed
    path = OUT / f"{arm}_s{seed}.json"
    rows = json.loads(path.read_text()) if path.exists() else dict(arm=arm, seed=seed)
    if "base" not in rows:
        net, vocab, mk = load(arm, seed, dev)
        rows["params"] = sum(p.numel() for p in net.parameters())
        rows["base"] = evaluate(arm, seed, net, mk, vocab, dev, f"{arm}{seed} base")
        write_json(rows, path)
        del mk, net
    if args.recipe == "base":
        return
    for recipe, cls in (("fresh", fresh.FreshFacts), ("fixed", d3.Facts)):
        if args.recipe not in (recipe, "both") or recipe in rows:
            continue
        net, vocab, mk = load(arm, seed, dev)
        facts = cls(vocab)
        tag = f"cf1_{arm}_{recipe}_s{seed}"
        stats = train(net, vocab, dev, arm, seed, tag, 1000, lambda u: facts.batch(seed, u),
                      seed + 31, args)
        save(dict(arm=arm, seed=seed, model=net.state_dict(), recipe=recipe), ckpt(arm, seed, recipe))
        rows[recipe] = dict(**evaluate(arm, seed, net, mk, vocab, dev, tag), train=stats)
        write_json(rows, path)
        (WORK / (tag + ".resume.pt")).unlink(missing_ok=True)
        del net, mk


def retained(after, before):
    return (after[SKILL[0]] <= before[SKILL[0]] + 0.05 and
            all(after[k] >= before[k] - 3 for k in SKILL[1:]))


def ft1(z):
    return [z["facts"][f"FT1_held_d{d}"] for d in (0, 1, 2)]


def marks(row):
    z, fixed = row["fresh"], row["fixed"]
    f = z["facts"]
    m = sum(ft1(z)) / 3
    return dict(FT1=min(ft1(z)) >= 85 and min(f[f"FT1_made_d{i}"] for i in range(3)) >= 60,
                FT2=f["FT2_newest"] >= 90 and f["FT2_old"] <= 5, FT3=f["FT3_kept"] >= 90,
                FT4=f["FT4_dont_know"] >= 80 and f["FT4_invented"] <= 10,
                FT5=retained(z["old"], row["base"]["old"]), FT6=f["FT6_after_restart"] >= m - 5,
                D3c1=m >= sum(ft1(fixed)) / 3 + 10)


def complete(folder, arm, required):
    rows = []
    for seed in SEEDS:
        path = folder / f"{arm}_s{seed}.json"
        row = json.loads(path.read_text()) if path.exists() else {}
        if (row.get("arm"), row.get("seed")) != (arm, seed) or not all(k in row for k in required):
            raise ValueError(f"Missing or mismatched result: {path.name}")
        rows.append(row)
    return rows


def verdicts(rows, score, expected):
    results = [score(row) for row in rows]
    if [r["seed"] for r in rows] != list(SEEDS):
        raise ValueError("need seeds 1, 2 and 3 in order")
    out = []
    for key in results[0]:
        hits = [bool(r[key]) for r in results]
        v = "PASS" if all(hits) else "FAIL"
        pred = "PASS" if key in expected else "FAIL"
        wrong = " (wrong prediction)" if pred != v else ""
        out.append(f"{key:6} {v} {hits} predicted {pred}{wrong}")
    return out


def digest():
    lines = ["CF1: one model at a time. M = M3 v2c, H = GRU control with notebook.",
             "512 cases per test. Percentages shown rounded. Decisions use counts.",
             "Order: real d0/1/2/6/12, made d0/1/2, new/old, other kept, unknown/invented/leaked,",
             "       restart/no restart/wipe, held bits, rest, follow-up."]
    keys = ([f"FT1_held_d{i}" for i in (0, 1, 2, 6, 12)] + [f"FT1_made_d{i}" for i in range(3)]
            + ["FT2_newest", "FT2_old", "FT3_kept", "FT4_dont_know", "FT4_invented",
               "FT4_names_the_told_value", "FT6_after_restart", "FT6_same_without_restart", "full_wipe"])
    for arm in ARMS:
        rows = complete(OUT, arm, ("base", "fresh", "fixed"))
        lines.append(f"\n{arm}: {rows[0]['params']:,} parameters")
        for row in rows:
            for tag in ("base", "fixed", "fresh"):
                z = row[tag]
                vals = [z["facts"][k] for k in keys] + [z["old"][k] for k in SKILL]
                lines.append(f"{arm}{row['seed']} {tag:5} " + " ".join(f"{x:6.2f}" for x in vals))
        lines += verdicts(rows, marks, {"FT5", "FT6", "D3c1"})
    text = "\n".join(lines) + "\n"
    (OUT / "digest.txt").write_text(text, encoding="utf-8")
    print(text)


def check(args, dev):
    assert fresh.check() == 0
    # Direct parity test on the native transition, with a real gap.
    torch.backends.cuda.matmul.allow_tf32 = False
    net = native.build_net(64, 1, dev, width=48, rev="v2c").eval()
    with torch.no_grad():
        tokens = torch.randint(0, 64, (2, 35), device=dev)
        gap = torch.zeros_like(tokens)
        gap[:, 7] = 50
        lg, _ = net.forward_parallel_dt(tokens, gap, 4, talk.CHAR_S / 4)
        st = native.NativeStepperV2(net, 2, dev)
        live = []
        for t in range(tokens.shape[1]):
            if t == 7:
                st.silence(50)
            st.feed(tokens[:, t])
            live.append(st.logits())
        err = float((lg - torch.stack(live, dim=1)).abs().max())
        assert err < 1e-4, err
        print(f"parallel/live max error {err:.3g}")
    torch.backends.cuda.matmul.allow_tf32 = True
    for arm in ARMS:
        net, vocab, mk = load(arm, 1, dev)
        for sample in ("", "".join(vocab.chars), "Q: What's my dog's name?\nA:", "\U0001f642\ud800"):
            assert np.array_equal(vocab.original.encode(sample), vocab.encode(sample))
        st = mk(2)
        zero = mk(2).st
        mask = torch.tensor([True, False], device=dev)
        st.feed(torch.tensor([1, 2], device=dev), mask)
        assert all(torch.equal(v[1], zero[k][1]) for k, v in st.st.items())
        st.feed(torch.tensor([3, 4], device=dev))
        st.silence(12)
        saved = {k: v.clone() for k, v in st.st.items()}
        with keep_only(NATIVE_KEEP if arm == "M" else d3.KEEP):
            assert any(not torch.equal(saved[k], zero[k]) for k in d3.KEEP)
            d3.restart(st, mk, 2)
            for k, v in st.st.items():
                assert torch.equal(v, (saved if k in d3.KEEP else zero)[k]), k
        f = fresh.FreshFacts(vocab)
        assert all(not (set(p["held"]) & set(p["practice"])) for p in f.split.values())
        nl = rm.vocab_ids(vocab)[0]
        rows = f.batch(1, 0)
        assert len(rows) == 128 and list(map(len, rows)) == sorted(map(len, rows))
        opt = torch.optim.Adam(net.parameters(), lr=0.0005)
        net.train()
        t0 = time.perf_counter()
        n = args.chunk if arm == "M" else args.h_chunk
        if dev == "cuda":
            torch.cuda.reset_peak_memory_stats()
        loss = update(net, opt, rows, nl, dev, 4, .0005, n, arm == "M" and not args.no_recompute)
        print(arm, "finite practice update", round(loss, 5), "seconds", round(time.perf_counter()-t0, 2),
              "peak GiB", round(torch.cuda.max_memory_allocated()/2**30, 2) if dev == "cuda" else 0)
        del net, mk, st, opt
    assert percent(89.84, 512) < 90 < percent(90.04, 512)
    assert not retained(dict(zip(SKILL, [1., 95., 96.99])), dict(zip(SKILL, [1., 95., 100.])))
    try:
        verdicts([{"seed": 1}], lambda r: {"FT": True}, set())
    except ValueError:
        pass
    else:
        raise AssertionError("accepted incomplete seeds")
    print("CF1 check PASS")


def parser():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("check", "run", "digest"))
    ap.add_argument("--arm", choices=ARMS, default="M")
    ap.add_argument("--seed", choices=SEEDS, type=int, default=1)
    ap.add_argument("--recipe", choices=("base", "fresh", "fixed", "both"), default="both")
    ap.add_argument("--gpu-mem-gb", type=float, default=4.8)
    ap.add_argument("--chunk", type=int, default=8)
    ap.add_argument("--h-chunk", type=int, default=32)
    ap.add_argument("--no-recompute", action="store_true")
    return ap


if __name__ == "__main__":
    a = parser().parse_args()
    if a.cmd == "digest":
        digest()
    elif a.cmd == "check":
        check(a, setup(a))
    else:
        run(a, setup(a))
