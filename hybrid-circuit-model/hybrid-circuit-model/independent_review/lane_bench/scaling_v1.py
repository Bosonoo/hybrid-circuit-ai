"""F2 at v1 scale: does the layered circuit improve with size as fast as a GRU, given enough text? (13-14 December 2026)
Pass marks and predictions, written before this script ran: pass_marks_f2_scaling_v1.txt.

proposal_before_v1.md's v1 gate, item 4 (F2 SC2: 'it scales no worse than the GRU'), was left inconclusive by
scaling_check.py: its 18.5 million characters were too few for even the GRU to gain from more text. This run gives
both networks 400 million characters of TinyStories-train.txt (CDLA-Sharing-1.0; kept on Modal's volume only) at
three sizes each.

Arms, imported unchanged:
  L2   scaling_check.py's L2LM: layered.py's two-gate conductance layers, four of them, no notebook; widths 262, 524
       and 1048 (about 2.1M, 7.6M and 28.9M numbers)
  GRU  lang/baselines.py's GRULM (one layer, one-hot input), its hidden size matched to each L2 by matched_hidden
Training as scaling_check.py's: streams of 128 x 128 characters, carried and reset every 16 updates; S drawn from
{2, 4} each update (L2); Adam on its cosine schedule; L2 at lr 0.02 with bf16 matmuls (found safe there), the GRU at
lr 0.002; here 24,414 updates (400 million characters: the start of the file, no character seen twice).
Vocabulary and held-out text are scaling_check.py's, so the numbers line up: the 63 commonest characters of its
training split of TinyStories-valid.txt plus 'other'; held-out = the last 5% of TinyStories-valid.txt (971,649
characters), at S = 4. Held-out bits every 2,000 updates; a checkpoint every 2,000 updates, from which a restarted
container carries on.

usage (from lane_bench/):
  python -I -B -u scaling_v1.py fetch
  python -I -B -u scaling_v1.py check
  python -I -B -u scaling_v1.py run --arm L2 --width 262 [--updates 24414]
  python -I -B -u scaling_v1.py run --arm GRU --width 262          (the GRU matched to that L2)
  python -I -B -u scaling_v1.py digest
"""
import argparse
import hashlib
import json
import math
import os
import sys
import time
import urllib.request
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import scaling_check as sc  # noqa: E402  (L2LM, eval_val; imported unchanged)
import talk  # noqa: E402
from lang.baselines import GRULM, matched_hidden  # noqa: E402
from lang.chars import Vocab, load_text, split_text  # noqa: E402

OUT = HERE / "results" / "scaling_v1"
DATA = Path(os.environ.get("TS_DATA", "/results/data/tinystories"))
WORK = Path(os.environ.get("TS_WORK", "/results/work_scaling"))
HF = "https://huggingface.co/datasets/roneneldan/TinyStories/resolve/main/"
VALID, TRAIN = "TinyStories-valid.txt", "TinyStories-train.txt"
VALID_SHA_START = "94e43181"                     # scaling_check.py's digest
N_CHARS = 400_000_000
B, L = 128, 128
EVAL_EVERY = 2000
LN2 = math.log(2.0)
WIDTHS = (262, 524, 1048)


def fetch():
    DATA.mkdir(parents=True, exist_ok=True)
    out = {}
    for name in (VALID, TRAIN):
        p = DATA / name
        if not p.exists():
            t0 = time.time()
            tmp = p.with_suffix(".part")
            with urllib.request.urlopen(HF + name, timeout=120) as r, open(tmp, "wb") as f:
                while True:
                    b = r.read(1 << 24)
                    if not b:
                        break
                    f.write(b)
            tmp.rename(p)
            print(f"downloaded {name}: {p.stat().st_size:,} bytes in {time.time() - t0:.0f} s", flush=True)
        h = hashlib.sha256()
        with open(p, "rb") as f:
            for b in iter(lambda: f.read(1 << 24), b""):
                h.update(b)
        out[name] = dict(bytes=p.stat().st_size, sha256=h.hexdigest())
        print(f"{name}: {out[name]['bytes']:,} bytes, sha256 {out[name]['sha256'][:16]}...", flush=True)
    ok = out[VALID]["sha256"].startswith(VALID_SHA_START)
    print(f"{VALID} matches scaling_check.py's: {ok}", flush=True)
    (DATA / "fetched.json").write_text(json.dumps(out, indent=1))
    return 0 if ok else 1


def vocab_and_val():
    """scaling_check.py's vocabulary and held-out split, from TinyStories-valid.txt."""
    tr_txt, val_txt = split_text(load_text(DATA / VALID))
    vocab = Vocab.build(tr_txt, talk.VOCAB)
    return vocab, vocab.encode(val_txt), len(tr_txt)


def train_ids(vocab, n=N_CHARS + 1):
    """The first n characters of TinyStories-train.txt as uint8 ids (cached on the volume)."""
    cache = WORK / f"train_ids_{n}.npy"
    if cache.exists():
        return np.load(cache, mmap_mode="r")
    table = np.full(0x110000, vocab.other, dtype=np.uint8)
    for i, c in enumerate(vocab.chars):
        table[ord(c)] = i
    ids = np.empty(n, dtype=np.uint8)
    got = 0
    with open(DATA / TRAIN, encoding="utf-8", errors="replace") as f:
        while got < n:
            txt = f.read(1 << 24).replace("\r\n", "\n")
            if not txt:
                break
            a = table[np.frombuffer(txt.encode("utf-32-le", errors="replace"), dtype="<u4")]
            k = min(len(a), n - got)
            ids[got:got + k] = a[:k]
            got += k
    if got < n:
        raise RuntimeError(f"only {got:,} characters in {TRAIN}")
    WORK.mkdir(parents=True, exist_ok=True)
    np.save(cache, ids)
    return ids


def batch(ids, starts, u):
    idx = starts[:, None] + u * L + np.arange(L + 1)[None, :]
    a = np.asarray(ids[idx], dtype=np.int64)
    return a[:, :-1], a[:, 1:]


def build(arm, width, V, dev, seed=1):
    if arm == "L2":
        net = sc.L2LM(V, seed=seed, dev=dev, width=width, matmul_dtype=torch.bfloat16)
        return net, net.active_trainable_count(), 0.02
    n_ref = sc.L2LM(V, seed=1, dev="cpu", width=width).active_trainable_count()
    net = GRULM(V, matched_hidden(V, n_ref)).to(dev)
    return net, sum(p.numel() for p in net.parameters() if p.requires_grad), 0.002


def run(arm, width, updates, dev, seed=1, chunk=64):
    torch.backends.cuda.matmul.allow_tf32 = True
    torch.backends.cudnn.allow_tf32 = True
    vocab, val_ids, _ = vocab_and_val()
    V = vocab.size
    ids = train_ids(vocab)
    per = (len(ids) - 1) // B
    updates = min(updates, (per - 1) // L)
    starts = np.arange(B, dtype=np.int64) * per
    net, n_par, lr0 = build(arm, width, V, dev, seed)
    opt = torch.optim.Adam(net.parameters(), lr=lr0)
    tag = f"{arm}_w{width}_s{seed}"
    ck = WORK / f"{tag}.pt"
    u0, curve, gpu_s = 0, [], 0.0
    if ck.exists():
        sv = torch.load(ck, map_location=dev, weights_only=False)
        net.load_state_dict(sv["model"])
        opt.load_state_dict(sv["opt"])
        u0, curve, gpu_s = sv["update"], sv["curve"], sv["gpu_s"]
        print(f"[{tag}] resumed at update {u0}", flush=True)
    pick = np.random.default_rng(seed + 555).integers(0, 2, updates + 1)
    print(f"[{tag}] {n_par:,} trainable, {updates:,} updates of {B} x {L} characters ({updates * B * L:,}), lr {lr0}",
          flush=True)
    if dev == "cuda":
        torch.cuda.reset_peak_memory_stats()
    st, recent = None, []
    t_seg = time.perf_counter()
    for u in range(u0, updates):
        x_np, y_np = batch(ids, starts, u)
        xb, yb = torch.from_numpy(x_np).to(dev), torch.from_numpy(y_np).to(dev)
        for g in opt.param_groups:
            g["lr"] = lr0 * (0.1 + 0.45 * (1.0 + math.cos(math.pi * u / updates)))
        opt.zero_grad(set_to_none=True)
        if arm == "L2":
            S = (2, 4)[int(pick[u])]
            if u % 16 == 0 or st is None:
                st = net.start(B)
            tot, parts = 0.0, {k: [] for k in st}
            for i in range(0, B, chunk):
                st_c = {k: v[i:i + chunk] for k, v in st.items()}
                lg, st_n = net.forward_seq(xb[i:i + chunk], st_c, S, talk.CHAR_S / S, ckpt=True)
                loss = F.cross_entropy(lg.reshape(-1, V).float(), yb[i:i + chunk].reshape(-1)) / LN2
                (loss * (chunk / B)).backward()
                tot += float(loss.detach()) * (chunk / B)
                for k in st:
                    parts[k].append(st_n[k])
            st = {k: torch.cat(parts[k], 0) for k in st}
        else:
            if u % 16 == 0:
                st = None
            lg, st = net(xb, st)
            st = st.detach()
            loss = F.cross_entropy(lg.reshape(-1, V), yb.reshape(-1)) / LN2
            loss.backward()
            tot = float(loss.detach())
        torch.nn.utils.clip_grad_norm_(net.parameters(), 1.0)
        opt.step()
        recent.append(tot)
        if (u + 1) % EVAL_EVERY == 0 or u + 1 == updates:
            if dev == "cuda":
                torch.cuda.synchronize()
            gpu_s += time.perf_counter() - t_seg
            val = round(float(sc.eval_val(arm, net, val_ids, dev, S=4)), 4)
            tr = round(float(np.mean(recent)), 4)
            recent = []
            curve.append(dict(update=u + 1, chars=(u + 1) * B * L, train_bpc=tr, val_bpc=val, train_s=round(gpu_s, 1)))
            print(f"  {time.strftime('%H:%M:%S')} {tag} update {u + 1:6d}/{updates}  train {tr:.4f}  held-out {val:.4f} "
                  f"bpc  ({gpu_s / (u + 1):.3f} s/update)", flush=True)
            WORK.mkdir(parents=True, exist_ok=True)
            torch.save(dict(model=net.state_dict(), opt=opt.state_dict(), update=u + 1, curve=curve, gpu_s=gpu_s), ck)
            t_seg = time.perf_counter()
            if not math.isfinite(tr):
                print("loss not finite: stopping", flush=True)
                break
    peak = round(torch.cuda.max_memory_allocated() / 2**30, 2) if dev == "cuda" else 0.0
    res = dict(tag=tag, arm=arm, width=width, params=n_par, updates=updates, chars=updates * B * L, lr=lr0,
               train_seconds=round(gpu_s, 1), peak_GB=peak, val_bpc=curve[-1]["val_bpc"] if curve else None,
               curve=curve, gpu=torch.cuda.get_device_name(0) if dev == "cuda" else "cpu")
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / f"{tag}.json").write_text(json.dumps(res, indent=1))
    print(f"DONE {tag}: held-out {res['val_bpc']} bpc, {res['train_seconds']:.0f} s\nexit=0", flush=True)
    return 0


def check(dev):
    ok = True

    def say(label, good, note=""):
        nonlocal ok
        ok = ok and bool(good)
        print(f"{'ok  ' if good else 'FAIL'} {label} {note}", flush=True)

    vocab, val_ids, n_tr = vocab_and_val()
    say("1. vocabulary and held-out split as scaling_check.py's", vocab.size == 64 and len(val_ids) == 971_649
        and n_tr == 18_461_330, f"(V {vocab.size}, held-out {len(val_ids):,}, its training split {n_tr:,})")
    ids = train_ids(vocab)
    txt = open(DATA / TRAIN, encoding="utf-8", errors="replace").read(5000).replace("\r\n", "\n")
    ref = vocab.encode(txt)[:4000]
    say("2. the training ids are the vocabulary's encoding of TinyStories-train.txt", len(ids) == N_CHARS + 1 and
        np.array_equal(np.asarray(ids[:4000], dtype=np.int64), ref), f"({len(ids):,} ids; 'other' "
        f"{100 * float(np.mean(np.asarray(ids[:10_000_000]) == vocab.other)):.3f}% of the first 10M)")
    per = (len(ids) - 1) // B
    starts = np.arange(B, dtype=np.int64) * per
    x0, y0 = batch(ids, starts, 0)
    x1, _ = batch(ids, starts, 1)
    say("3. streams: y is x one character on, and update 1 carries on where update 0 stopped",
        np.array_equal(x0[:, 1:], y0[:, :-1]) and np.array_equal(x1[:, 0], y0[:, -1]), f"({B} readers, {per:,} each)")
    rows = []
    for w in WIDTHS:
        a, na, _ = build("L2", w, vocab.size, "cpu")
        g, ng, _ = build("GRU", w, vocab.size, "cpu")
        rows.append((w, na, ng))
    say("4. each GRU within 2% of its L2's size", all(abs(na - ng) / na < 0.02 for _, na, ng in rows),
        "(" + "; ".join(f"L2 w{w} {na:,} / GRU {ng:,}" for w, na, ng in rows) + ")")
    if dev == "cuda":
        for arm in ("L2", "GRU"):
            net, _, lr0 = build(arm, WIDTHS[0], vocab.size, dev)
            opt = torch.optim.Adam(net.parameters(), lr=lr0)
            xb, yb = (torch.from_numpy(z).to(dev) for z in batch(ids, starts, 0))
            if arm == "L2":
                lg, _ = net.forward_seq(xb[:16], net.start(16), 2, talk.CHAR_S / 2, ckpt=True)
                loss = F.cross_entropy(lg.reshape(-1, vocab.size).float(), yb[:16].reshape(-1)) / LN2
            else:
                lg, _ = net(xb[:16], None)
                loss = F.cross_entropy(lg.reshape(-1, vocab.size), yb[:16].reshape(-1)) / LN2
            loss.backward()
            opt.step()
            say(f"5. one {arm} update runs", math.isfinite(float(loss)), f"(loss {float(loss):.3f} bits)")
    print("check PASS" if ok else "check FAIL", flush=True)
    return 0 if ok else 1


def digest():
    rows = {}
    for f in sorted(OUT.glob("*.json")):
        r = json.loads(f.read_text())
        rows[(r["arm"], r["width"])] = r
    L = ["F2 AT v1 SCALE (scaling_v1.py; pass_marks_f2_scaling_v1.txt): L2 (scaling_check.py's L2LM) against the matched "
         "one-layer GRU on 400 million characters of TinyStories-train.txt; held-out = scaling_check.py's split of "
         "TinyStories-valid.txt, bits per character at S = 4.",
         f"{'arm':4s} {'width':>6s} {'params':>12s} {'held-out':>9s} {'at 100M':>8s} {'at 200M':>8s} {'train h':>8s} {'card':s}"]

    def at(r, chars):
        best = None
        for e in r["curve"]:
            if e["chars"] <= chars:
                best = e["val_bpc"]
        return best
    for arm in ("L2", "GRU"):
        for w in WIDTHS:
            r = rows.get((arm, w))
            if not r:
                L.append(f"{arm:4s} {w:6d}  (not run)")
                continue
            L.append(f"{arm:4s} {w:6d} {r['params']:12,d} {r['val_bpc']!s:>9s} {at(r, 100_000_000)!s:>8s} "
                     f"{at(r, 200_000_000)!s:>8s} {r['train_seconds'] / 3600:8.2f} {r['gpu']}")
    have = all((a, w) in rows for a in ("L2", "GRU") for w in WIDTHS)
    if have:
        v = {(a, w): rows[(a, w)]["val_bpc"] for a in ("L2", "GRU") for w in WIDTHS}
        g_gain = v[("GRU", WIDTHS[0])] - v[("GRU", WIDTHS[-1])]
        l_gain = v[("L2", WIDTHS[0])] - v[("L2", WIDTHS[-1])]
        sc0 = g_gain >= 0.05
        sc1 = all(v[("L2", WIDTHS[i])] - v[("L2", WIDTHS[i + 1])] >= 0.02 for i in range(len(WIDTHS) - 1))
        sc2 = l_gain >= 0.8 * g_gain
        L.append(f"SC0 (validity: the GRU gains >= 0.05 bpc from the smallest to the largest size): "
                 f"{'PASS' if sc0 else 'FAIL'} ({g_gain:+.4f}; prediction 90%)")
        steps = ", ".join(f"{v[('L2', WIDTHS[i])] - v[('L2', WIDTHS[i + 1])]:+.4f}" for i in range(len(WIDTHS) - 1))
        L.append(f"SC1 (L2 gains >= 0.02 bpc at each step up in size): {'PASS' if sc1 else 'FAIL'} ({steps}; "
                 f"prediction 70%)")
        L.append(f"SC2 (L2's gain >= 80% of the GRU's, the v1 gate's item 4): "
                 f"{'PASS' if (sc2 and sc0) else ('FAIL' if sc0 else 'not judged (SC0 failed)')} "
                 f"(L2 {l_gain:+.4f}, GRU {g_gain:+.4f}, ratio {l_gain / g_gain if g_gain else float('nan'):.2f}; prediction 40%)")
        for a in ("L2", "GRU"):
            xs = np.log([rows[(a, w)]["params"] for w in WIDTHS])
            ys = np.log([rows[(a, w)]["val_bpc"] for w in WIDTHS])
            k, c = np.polyfit(xs, ys, 1)
            L.append(f"   {a}: held-out bpc ~ {math.exp(c):.3f} x params^{k:.4f}; at 100M numbers about "
                     f"{math.exp(c) * (1e8 ** k):.3f} bpc (a straight-line guess on three points)")
        for w in WIDTHS:
            L.append(f"   gap L2 - GRU at width {w}: {v[('L2', w)] - v[('GRU', w)]:+.4f} bpc")
    text = "\n".join(L) + "\n"
    OUT.mkdir(parents=True, exist_ok=True)
    (OUT / "digest.txt").write_text(text)
    print(text, flush=True)
    return 0


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("cmd", choices=("fetch", "check", "run", "digest"))
    ap.add_argument("--arm", default="L2", choices=("L2", "GRU"))
    ap.add_argument("--width", type=int, default=262)
    ap.add_argument("--updates", type=int, default=N_CHARS // (B * L))
    ap.add_argument("--seed", type=int, default=1)
    o = ap.parse_args()
    dev = "cuda" if torch.cuda.is_available() else "cpu"
    if o.cmd == "fetch":
        return fetch()
    if o.cmd == "check":
        return check(dev)
    if o.cmd == "digest":
        return digest()
    return run(o.arm, o.width, o.updates, dev, o.seed)


if __name__ == "__main__":
    sys.exit(main())
