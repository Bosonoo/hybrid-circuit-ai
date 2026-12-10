"""Development runs for the frequency keyboard (10 December 2026). Log, rules and predictions: freq_dev_log.txt.

The probe (freq_keyboard.py) is imported and left as it was run. This script adds task variants and a keyboard with
any number of keys. The keyboard's rules are the probe's: below 0.25 V nothing; above it the voltage sets an
oscillator's rate (25 to 100 Hz, log scale) split into K equal bands; a key after 3 beats and 4 cycles in one band;
one press per stay.

  --task copy     the probe's task: the word arrives one symbol per beat, then the cue; type it from memory
  --task dictate  after 3 quiet beats the cue comes on, and the next symbol to type is lit on its lane until the
                  keyboard registers a key; then the lanes are dark for 3 beats; then the next symbol
  --task see      the whole word is lit on position lanes (P x K) for the whole trial; type it once the cue comes
  --echo none|shared|own   shared: each registered key pulses its symbol lane for one beat (the probe's echo, copy
                  only); own: the pulse goes to K lanes of its own
  --typed         a window of what the keyboard has registered so far, position by position (P x K lanes)

usage:
  python -I -B -u freq_dev.py <circuit|gru> --task dictate --keys 4 [--echo own] [--typed] [--lens 1,2,3]
                  [--seed 1] [--updates 1500] [--hid 128] [--batch 64] [--window 40] [--name x] [--out folder]
  python -I -B -u freq_dev.py selftest
  python -I -B    freq_dev.py digest [folder]
"""
import argparse
import json
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))

import lane_bench as lb  # noqa: E402
import recipe as rc  # noqa: E402
import freq_keyboard as fk  # noqa: E402  (the probe: its constants, its task for the equivalence check)

THETA, F_LO, F_HI, N_CYC, DWELL, GAP, QUIET_MAX = fk.THETA, fk.F_LO, fk.F_HI, fk.N_CYC, fk.DWELL, fk.GAP, fk.QUIET_MAX
Q_SCALE = (1.0 - THETA) / 4                                     # the quiet error's unit: a 4-key band, as in the probe
LEAD = 3                                                         # quiet beats before the cue in dictate and see
OUT = HERE / "results" / "freq_dev"


def band_w(K):
    return (1.0 - THETA) / K


def centre(k, K):
    return THETA + (k + 0.5) * band_w(K)


class Keyboard:
    """The probe's keyboard with K keys. hear(v): (a key registered on this beat?, the band or -1 for quiet)."""

    def __init__(self, B, K, dev):
        self.K = K
        self.band = torch.full((B,), -1, dtype=torch.long, device=dev)
        self.beats = torch.zeros(B, dtype=torch.long, device=dev)
        self.cycles = torch.zeros(B, dtype=torch.float64, device=dev)
        self.fired = torch.zeros(B, dtype=torch.bool, device=dev)

    def hear(self, v):
        v = v.double()
        u = (v - THETA) / (1.0 - THETA)
        band = (u * self.K).floor().clamp(0, self.K - 1).long()
        band = torch.where(v >= THETA, band, torch.full_like(band, -1))
        new = band != self.band
        self.band = band
        self.beats = torch.where(new, torch.zeros_like(self.beats), self.beats)
        self.cycles = torch.where(new, torch.zeros_like(self.cycles), self.cycles)
        self.fired = self.fired & ~new
        live = band >= 0
        rate = F_LO * (F_HI / F_LO) ** u.clamp(0.0, 1.0)
        self.beats = self.beats + live.long()
        self.cycles = self.cycles + live.double() * rate * lb.BEAT_S
        press = live & ~self.fired & (self.beats >= DWELL) & (self.cycles >= N_CYC)
        self.fired = self.fired | press
        return press, band


class DevTask:
    S = 1

    def __init__(self, dev, task="copy", K=4, lens=(1, 2, 3), echo="shared", typed=False, window=40):
        assert task in ("copy", "dictate", "see") and echo in ("none", "shared", "own")
        assert not (echo == "shared" and task != "copy"), "the shared echo is for the copy task only"
        self.dev, self.task, self.K, self.lens, self.echo, self.typed, self.W = dev, task, K, list(lens), echo, typed, window
        self.P = max(lens)
        self.mark_len = self.P
        self.sym_lanes = K if task in ("copy", "dictate") else 0
        self.word_lanes = self.P * K if task == "see" else 0
        self.echo_lanes = K if echo == "own" else 0
        self.typed_lanes = self.P * K if typed else 0
        self.n_in = self.sym_lanes + self.word_lanes + self.echo_lanes + self.typed_lanes + 1
        self.n_out = 1
        self.lit = (2.0 if task == "see" else 1.0) + (1.0 if typed else 0.0)   # lanes usually on at once

    def describe(self):
        return dict(task=self.task, keys=self.K, lens=self.lens, echo=self.echo, typed=self.typed, window=self.W,
                    lanes_in=self.n_in)

    def batch(self, B, gen, lens, held):
        dev, K = self.dev, self.K
        words, lengths = lb.sample_words(B, K, lens, gen, dev, held)
        n_max = words.shape[1]
        if self.task == "copy":                                  # exactly the probe's batch
            T = n_max + self.W
            t = torch.arange(T, device=dev)[None, :]
            n = lengths[:, None]
            sym = F.pad(words, (0, T - n_max))
            letters = F.one_hot(sym, K).float() * (t < n).float()[..., None]
            turn = (t >= n) & (t < n + self.W)
            start = lengths.clone()
        else:
            T = LEAD + self.W
            t = torch.arange(T, device=dev)[None, :].expand(B, T)
            letters = None
            turn = t >= LEAD
            start = torch.full((B,), LEAD, dtype=torch.long, device=dev)
        b = dict(words=words, lengths=lengths, letters=letters, turn=turn, start=start)
        if self.task == "see":
            used = (torch.arange(n_max, device=dev)[None, :] < lengths[:, None]).float()
            pos = F.one_hot(words, K).float() * used[..., None]                  # (B, n_max, K)
            b["word_lanes"] = F.pad(pos, (0, 0, 0, self.P - n_max)).reshape(B, self.P * K)
        return b

    def roll(self, net, b, n_sub, controller=None):
        dev, K, P = self.dev, self.K, self.P
        words, lengths, turn = b["words"], b["lengths"], b["turn"]
        B, T = turn.shape
        n_max = words.shape[1]
        kb = Keyboard(B, K, dev)
        idx = torch.zeros(B, dtype=torch.long, device=dev)
        gap = torch.zeros(B, dtype=torch.long, device=dev)
        echo = torch.zeros(B, K, device=dev)
        typed = torch.zeros(B, P, K, device=dev)
        n_typed = torch.zeros(B, dtype=torch.long, device=dev)
        none = torch.full((B,), -1, dtype=torch.long, device=dev)
        rows = torch.arange(B, device=dev)
        st = None
        if controller is None:
            net.prepare()
            st = net.start(B)
        vs, wants, keys, xs = [], [], [], []
        for t in range(T):
            on = turn[:, t]
            typing = on & (idx < lengths) & (gap == 0)
            want = torch.where(typing, words.gather(1, idx.clamp(max=n_max - 1)[:, None])[:, 0], none)
            parts = []
            if self.task == "copy":
                parts.append(b["letters"][:, t] + echo if self.echo == "shared" else b["letters"][:, t])
            elif self.task == "dictate":
                parts.append(F.one_hot(want.clamp(min=0), K).float() * typing[:, None].float())
            else:
                parts.append(b["word_lanes"])
            if self.echo == "own":
                parts.append(echo)
            if self.typed:
                parts.append(typed.reshape(B, P * K))
            parts.append(on[:, None].float())
            x = torch.cat(parts, 1)
            xs.append(x)
            if controller is None:
                st = net.beat(st, x, n_sub)
                v = net.to_dials(net.out(st))[:, 0].float()
            else:
                v = controller(want)
            press, band = kb.hear(v.detach())
            adv = press & on & (idx < lengths)
            gap = torch.where(adv, torch.full_like(gap, GAP), (gap - 1).clamp(min=0))
            idx = idx + adv.long()
            rec = press & (n_typed < P)                          # the typed window: every key the keyboard heard
            if bool(rec.any()):
                typed = typed.clone()
                typed[rows[rec], n_typed[rec]] = F.one_hot(band[rec], K).float()
            n_typed = n_typed + press.long()
            echo = F.one_hot(band.clamp(min=0), K).float() * press[:, None].float()
            vs.append(v)
            wants.append(want)
            keys.append(torch.where(press, band, none))
        return dict(v=torch.stack(vs, 1), want=torch.stack(wants, 1), keys=torch.stack(keys, 1), x=torch.stack(xs, 1))

    def loss(self, r):
        v, want = r["v"], r["want"]
        band_err = (v - centre(want.clamp(min=0).float(), self.K)) / band_w(self.K)
        quiet_err = F.relu(v - QUIET_MAX) / Q_SCALE
        return (torch.where(want >= 0, band_err, quiet_err) ** 2).mean()

    def train_loss(self, net, B, gen, n_sub):
        b = self.batch(B, gen, self.lens, held=False)
        return self.loss(self.roll(net, b, n_sub))

    @staticmethod
    def judge(b, r):
        keys = r["keys"].cpu().numpy()
        words, lengths, start = b["words"].cpu().numpy(), b["lengths"].cpu().numpy(), b["start"].cpu().numpy()
        B = keys.shape[0]
        ok, right, asked, early, few, many, speed = 0, 0, 0, 0, 0, 0, []
        for i in range(B):
            n, s0 = int(lengths[i]), int(start[i])
            when = np.nonzero(keys[i] >= 0)[0]
            typed, want = keys[i][when].tolist(), words[i, :n].tolist()
            good = typed == want
            ok += good
            right += sum(1 for p, q in zip(typed, want) if p == q)
            asked += n
            early += bool((when < s0).any())
            few += len(typed) < n
            many += len(typed) > n
            if good:
                speed.append(n / ((int(when[-1]) - s0 + 1) * lb.BEAT_S))
        pct = lambda c: round(100.0 * c / B, 2)                  # noqa: E731
        return dict(words_right_pct=pct(ok), symbols_right_pct=round(100.0 * right / max(1, asked), 2),
                    key_before_cue_pct=pct(early), too_few_keys_pct=pct(few), too_many_keys_pct=pct(many),
                    keys_per_second_on_right_words=round(float(np.mean(speed)), 2) if speed else None, n=B)

    def _test_batch(self, length, n, held):
        gen = torch.Generator(device=self.dev).manual_seed(424242 + 97 * length + (0 if held == "unseen" else 5))
        kind = None if length < 2 else (held == "unseen")
        return self.batch(n, gen, [length], kind)

    @torch.no_grad()
    def test(self, net, length, n, held="unseen", n_sub=None):
        b = self._test_batch(length, n, held)
        return self.judge(b, self.roll(net, b, lb.substeps(net, self) if n_sub is None else n_sub))

    @torch.no_grad()
    def hand_player(self, length, n, held="unseen"):
        b = self._test_batch(length, n, held)
        r = self.roll(None, b, 1, controller=lambda want: torch.where(
            want >= 0, centre(want.clamp(min=0).float(), self.K), torch.full(want.shape, 0.05, device=self.dev)))
        return self.judge(b, r)

    def quick_eval(self, net, n=256):
        r = self.test(net, self.mark_len, n)
        return dict(words_right_pct=r["words_right_pct"], symbols_right_pct=r["symbols_right_pct"],
                    key_before_cue_pct=r["key_before_cue_pct"])

    def final_eval(self, net, n=512):
        out = dict(unseen=self.test(net, self.mark_len, n), practised=self.test(net, self.mark_len, n, held="practised"))
        for L in self.lens:
            if L != self.mark_len:
                out[f"length_{L}"] = self.test(net, L, n)
        out["hand_written_player"] = self.hand_player(self.mark_len, n)
        if net.kind == "circuit":
            out["unseen_at_8_steps_per_beat"] = self.test(net, self.mark_len, n, n_sub=8)
        return out


# ------------------------------------------------------------------------------------ building and running
def build(kind, task_kw, seed, hid, dev):
    torch.manual_seed(seed)
    task = DevTask(dev, **task_kw)
    net = (lb.CircuitNet(task.n_in, hid, task.n_out, seed, dev, lit=task.lit) if kind == "circuit"
           else lb.GRUNet(task.n_in, hid, task.n_out, seed, dev))
    return task, net


def train(kind, task, net, seed, updates, hid, batch, eval_every, dev, say, lr_mult="1,1,1"):
    if kind == "gru":
        return lb.train(net, task, updates, batch, seed, say, eval_every=eval_every)
    a = rc.options().parse_args(["freq_dev", "--seed", str(seed), "--updates", str(updates), "--hid", str(hid),
                                 "--batch", str(batch), "--eval-every", str(eval_every), "--device", dev,
                                 "--rest-every", "0", "--lr-mult", lr_mult])
    curve, secs, _, _, _ = rc.train(net, task, a, say)
    return curve, secs


def selftest():
    ok = True

    def check(label, cond, note=""):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"selftest {'ok  ' if cond else 'FAIL'} {label} {note}", flush=True)

    dev = "cpu"
    # 1. the keyboard with 4 keys is the probe's keyboard
    rng = np.random.default_rng(11)                              # random levels, each held for 1 to 8 beats
    trace = torch.tensor(np.stack([np.repeat(rng.random(400), rng.integers(1, 9, 400))[:400] for _ in range(64)], 1),
                         dtype=torch.float32)
    a, b = fk.Keyboard(64, dev), Keyboard(64, 4, dev)
    same = True
    for t in range(400):
        pa, ba = a.hear(trace[t])
        pb, bb = b.hear(trace[t])
        same = same and torch.equal(pa, pb) and torch.equal(ba, bb)
    check("the 4-key keyboard is the probe's keyboard, beat for beat", same)
    for K in (8, 16, 26):
        kb = Keyboard(1, K, dev)
        lows = [int(bool(kb.hear(torch.tensor([centre(0, K)]))[0])) for _ in range(12)]
        check(f"{K} keys: the lowest band registers once, after {lows.index(1) + 1} beats", sum(lows) == 1)

    # 2. the copy task with the shared echo is the probe's task: same batches, same inputs, same keys, same loss
    for kind in ("circuit", "gru"):
        torch.manual_seed(3)
        probe = fk.KeyboardTask(dev, True)
        task, net = build(kind, dict(task="copy", K=4, echo="shared"), 3, 24, dev)
        net.refresh_rest()
        g1, g2 = (torch.Generator().manual_seed(8) for _ in range(2))
        b1, b2 = probe.batch(32, g1, probe.lens, False), task.batch(32, g2, task.lens, False)
        r1, r2 = probe.roll(net, b1, 2), task.roll(net, b2, 2)
        check(f"copy with the shared echo is the probe's task ({kind})",
              all(torch.equal(b1[k], b2[k]) for k in ("words", "lengths", "letters", "turn"))
              and torch.equal(r1["v"], r2["v"]) and torch.equal(r1["keys"], r2["keys"])
              and torch.equal(fk.KeyboardTask.loss(r1), task.loss(r2)) and task.lit == 1.0 and task.n_in == probe.n_in)

    # 3. the hand-written player types every word in every form, at 4 and at 26 keys
    for K in (4, 26):
        for tk, ech, ty in (("copy", "shared", False), ("copy", "own", True), ("dictate", "none", False),
                            ("dictate", "own", True), ("see", "none", True), ("see", "own", True), ("see", "none", False)):
            task = DevTask(dev, tk, K, (1, 2, 3), ech, ty)
            hp = task.hand_player(3, 128)
            check(f"hand-written player: {tk}, echo {ech}, typed {ty}, {K} keys", hp["words_right_pct"] == 100.0
                  and hp["key_before_cue_pct"] == 0.0, f"({hp['keys_per_second_on_right_words']} keys a second)")

    # 4. what the lanes carry
    task = DevTask(dev, "dictate", 4, (1, 2, 3), "own", True)
    b = task._test_batch(3, 64, "unseen")
    hand = lambda want: torch.where(want >= 0, centre(want.clamp(min=0).float(), 4), torch.full(want.shape, 0.05))  # noqa: E731
    r = task.roll(None, b, 1, controller=hand)
    x = r["x"]
    shown, echo_l, typed_l, cue = x[..., :4], x[..., 4:8], x[..., 8:20], x[..., 20]
    want_shown = F.one_hot(r["want"].clamp(min=0), 4).float() * (r["want"] >= 0)[..., None]
    pressed = r["keys"] >= 0
    want_echo = torch.zeros_like(echo_l)
    want_echo[:, 1:] = F.one_hot(r["keys"][:, :-1].clamp(min=0), 4).float() * pressed[:, :-1, None]
    final_typed = typed_l[:, -1].reshape(64, 3, 4).argmax(-1)
    check("dictation: the lit lane is the symbol asked for, dark between keys", torch.equal(shown, want_shown)
          and bool((shown.sum(-1) <= 1).all()) and bool((r["want"][:, :LEAD] < 0).all()))
    check("echo on its own lanes: each key one beat later", torch.equal(echo_l, want_echo))
    check("typed window: the keys in order, filled one beat after each", torch.equal(final_typed, b["words"])
          and bool((typed_l[:, :LEAD + 1].sum((-1)) == 0).all()))
    check("cue: off for 3 beats, then on", bool((cue[:, :LEAD] == 0).all()) and bool((cue[:, LEAD:] == 1).all()))
    task = DevTask(dev, "see", 4, (1, 2, 3), "none", True)
    b = task._test_batch(3, 16, "unseen")
    r = task.roll(None, b, 1, controller=hand)
    check("see: the word on its position lanes for the whole trial",
          torch.equal(r["x"][:, :, :12], b["word_lanes"][:, None, :].expand(-1, r["x"].shape[1], -1))
          and torch.equal(b["word_lanes"].reshape(16, 3, 4).argmax(-1), b["words"]))

    # 5. the loss: 0 on target, 1 a band away, the quiet unit as in the probe
    for K in (4, 26):
        task = DevTask(dev, "dictate", K, (1, 2, 3), "none", False)
        r0 = dict(v=torch.tensor([[0.05, QUIET_MAX, centre(2, K), centre(2, K) + band_w(K), QUIET_MAX + Q_SCALE]]),
                  want=torch.tensor([[-1, -1, 2, 2, -1]]))
        check(f"the loss, {K} keys", abs(float(task.loss(r0)) - 2.0 / 5.0) < 1e-6)

    # 6. a few updates of each, at small size
    for kind in ("circuit", "gru"):
        for kw in (dict(task="dictate", K=8, echo="own", typed=True), dict(task="see", K=4, echo="none", typed=True)):
            task, net = build(kind, kw, 1, 32, dev)
            curve, _ = train(kind, task, net, 1, 8, 32, 16, 4, dev, lambda m: None)
            fin = task.final_eval(net, n=32)
            check(f"{kind} {kw['task']}: trains and tests", np.isfinite(curve[-1]["loss"]) and "unseen" in fin,
                  f"(loss {curve[-1]['loss']})")
    print("selftest PASS" if ok else "selftest FAIL", flush=True)
    return 0 if ok else 1


def digest(folder):
    rows = [json.loads(p.read_text(encoding="utf-8")) for p in sorted(Path(folder).glob("*.json"))]
    rows.sort(key=lambda r: (r["task"]["task"], r["task"]["keys"], r["name"]))
    head = (f"{'name':<26}{'net':<8}{'task':<8}{'keys':>5}{'echo':>7}{'typed':>6}{'seed':>5}{'inner':>6}{'upd':>6}"
            f"{'words':>7}{'symb':>7}{'early':>6}{'few':>6}{'many':>6}{'keys/s':>7}{'prac':>7}{'8st':>6}{'min':>6}")
    print(head)
    print("-" * len(head))
    for r in rows:
        t, f = r["task"], r["final"]
        u = f["unseen"]
        sp = u["keys_per_second_on_right_words"]
        e8 = f.get("unseen_at_8_steps_per_beat", {}).get("words_right_pct", "-")
        print(f"{r['name']:<26}{r['network']:<8}{t['task']:<8}{t['keys']:>5}{t['echo']:>7}{str(t['typed'])[0]:>6}"
              f"{r['seed']:>5}{r['inner_points']:>6}{r['updates']:>6}{u['words_right_pct']:>7}{u['symbols_right_pct']:>7}"
              f"{u['key_before_cue_pct']:>6}{u['too_few_keys_pct']:>6}{u['too_many_keys_pct']:>6}"
              f"{sp if sp is not None else '-':>7}{f['practised']['words_right_pct']:>7}{e8:>6}{r['seconds'] / 60:>6.1f}")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        torch.set_num_threads(2)
        sys.exit(selftest())
    if len(sys.argv) > 1 and sys.argv[1] == "digest":
        sys.exit(digest(sys.argv[2] if len(sys.argv) > 2 else OUT))
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=("circuit", "gru"))
    ap.add_argument("--task", default="copy", choices=("copy", "dictate", "see"))
    ap.add_argument("--keys", type=int, default=4)
    ap.add_argument("--lens", default="1,2,3")
    ap.add_argument("--echo", default="none", choices=("none", "shared", "own"))
    ap.add_argument("--typed", action="store_true")
    ap.add_argument("--window", type=int, default=40)
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--updates", type=int, default=1500)
    ap.add_argument("--hid", type=int, default=128)
    ap.add_argument("--batch", type=int, default=64)
    ap.add_argument("--lr-mult", default="1,1,1")
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--name", default="")
    ap.add_argument("--out", default=str(OUT))
    o = ap.parse_args()
    torch.set_num_threads(o.threads)
    task_kw = dict(task=o.task, K=o.keys, lens=tuple(int(x) for x in o.lens.split(",")), echo=o.echo, typed=o.typed,
                   window=o.window)
    name = o.name or f"{o.kind}_{o.task}_k{o.keys}_{o.echo}{'_typed' if o.typed else ''}_s{o.seed}"
    out_dir = Path(o.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    def say(msg):
        print(msg, flush=True)

    task, net = build(o.kind, task_kw, o.seed, o.hid, o.device)
    say(f"[{name}] {task.describe()}, size {net.size():,}, {o.updates} updates, {o.batch} words, {o.threads} threads")
    curve, secs = train(o.kind, task, net, o.seed, o.updates, o.hid, o.batch, 100, o.device, say, o.lr_mult)
    t0 = time.perf_counter()
    final = task.final_eval(net)
    res = dict(name=name, network=o.kind, seed=o.seed, updates=o.updates, batch=o.batch, inner_points=o.hid,
               lr_mult=o.lr_mult, device=o.device, threads=o.threads, size=net.size(), seconds=round(secs, 1),
               final_test_seconds=round(time.perf_counter() - t0, 1), task=task.describe(), curve=curve, final=final)
    (out_dir / f"{name}.json").write_text(json.dumps(res), encoding="utf-8")
    say(f"  => [{name}] {secs:.0f}s unseen: {json.dumps(final['unseen'])}")
    say("exit=0")


if __name__ == "__main__":
    main()
