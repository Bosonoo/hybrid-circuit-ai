"""A quick probe: a one-line frequency keyboard, with and without an echo of what was typed (9 December 2026).
Marks and predictions: pass_marks_freq_keyboard.txt (written before this file existed).

usage:
  python -I -B -u freq_keyboard.py <circuit|gru> <echo|noecho> [--seed 1] [--updates 800] [--hid 256] [--batch 128]
  python -I -B -u freq_keyboard.py selftest
  python -I -B -u freq_keyboard.py timing [--hid 256] [--batch 128]    (seconds per practice update; prints no scores)
  python -I -B    freq_keyboard.py digest                              (scores every finished run against the marks)

lane_bench.py and recipe.py are imported, not changed. The circuit trains with recipe.train and the one fixed
start (--rest-every 0); the standard network trains with lane_bench.train.

The keyboard is a fixed function outside the network. It reads ONE output voltage at the end of every 20 ms beat.
Below 0.25 V nothing happens. Above it the voltage sets an oscillator's rate (25 to 100 Hz, log scale), and a key
registers when the line has stayed in one of the 4 bands for 3 beats and 4 cycles. One press per stay.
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

K = 4                      # keys
LENS = (1, 2, 3)           # word lengths practised
WINDOW = 40                # beats the 'your turn' lane stays high (0.8 s)
THETA = 0.25               # below this voltage the keyboard hears nothing
F_LO, F_HI = 25.0, 100.0   # the oscillator's range, Hz
N_CYC = 4.0                # cycles a stay in one band must complete
DWELL = 3                  # beats a stay in one band must last
GAP = 3                    # quiet beats practice asks for after a key lands
QUIET_MAX = 0.15           # practice asks for this voltage or lower when quiet
BAND_W = (1.0 - THETA) / K
OUT = HERE / "results" / "freq_keyboard"
SEEDS = (1, 2)


def centre(k):
    """The voltage in the middle of key k's band."""
    return THETA + (k + 0.5) * BAND_W


# ------------------------------------------------------------------------------------ the keyboard
class Keyboard:
    """The fixed function. hear(v) takes the line's voltage at the end of a beat, (B,), and returns
    (a key registered on this beat?, the band the line is in or -1 for quiet)."""

    def __init__(self, B, dev):
        self.band = torch.full((B,), -1, dtype=torch.long, device=dev)
        self.beats = torch.zeros(B, dtype=torch.long, device=dev)
        self.cycles = torch.zeros(B, dtype=torch.float64, device=dev)
        self.fired = torch.zeros(B, dtype=torch.bool, device=dev)

    def hear(self, v):
        v = v.double()
        u = (v - THETA) / (1.0 - THETA)
        band = (u * K).floor().clamp(0, K - 1).long()
        band = torch.where(v >= THETA, band, torch.full_like(band, -1))
        new = band != self.band                                  # the line has left the band it was in
        self.band = band
        self.beats = torch.where(new, torch.zeros_like(self.beats), self.beats)
        self.cycles = torch.where(new, torch.zeros_like(self.cycles), self.cycles)
        self.fired = self.fired & ~new
        live = band >= 0
        rate = F_LO * (F_HI / F_LO) ** u.clamp(0.0, 1.0)         # the oscillator, Hz
        self.beats = self.beats + live.long()
        self.cycles = self.cycles + live.double() * rate * lb.BEAT_S
        press = live & ~self.fired & (self.beats >= DWELL) & (self.cycles >= N_CYC)
        self.fired = self.fired | press
        return press, band


# ------------------------------------------------------------------------------------ the task
class KeyboardTask:
    """A word arrives one symbol per beat on its own lanes; then 'your turn' goes high for WINDOW beats and the
    word must be typed through the keyboard. echo=True: each registered key comes back on its own input lane."""

    S = 1

    def __init__(self, dev, echo):
        self.dev, self.echo = dev, bool(echo)
        self.K, self.lens, self.mark_len = K, list(LENS), 3
        self.n_in, self.n_out, self.lit = K + 1, 1, 1.0

    def batch(self, B, gen, lens, held):
        words, lengths = lb.sample_words(B, K, lens, gen, self.dev, held)
        n_max = words.shape[1]
        T = n_max + WINDOW
        t = torch.arange(T, device=self.dev)[None, :]
        n = lengths[:, None]
        sym = F.pad(words, (0, T - n_max))
        letters = F.one_hot(sym, K).float() * (t < n).float()[..., None]
        turn = (t >= n) & (t < n + WINDOW)
        return dict(words=words, lengths=lengths, letters=letters, turn=turn)

    def roll(self, net, b, n_sub, controller=None):
        """Closed loop, beat by beat. Returns the line's voltage, what practice asked for (-1 = quiet) and the key
        the keyboard registered (-1 = none), each (B, T). controller(want) replaces the network (a hand-written
        player that is told what practice asks for)."""
        dev = self.dev
        words, lengths, letters, turn = b["words"], b["lengths"], b["letters"], b["turn"]
        B, T = turn.shape
        n_max = words.shape[1]
        kb = Keyboard(B, dev)
        idx = torch.zeros(B, dtype=torch.long, device=dev)       # which symbol of the word comes next
        gap = torch.zeros(B, dtype=torch.long, device=dev)       # quiet beats still asked for after a key
        echo = torch.zeros(B, K, device=dev)
        none = torch.full((B,), -1, dtype=torch.long, device=dev)
        st = None
        if controller is None:
            net.prepare()
            st = net.start(B)
        vs, wants, keys, heard = [], [], [], []
        for t in range(T):
            on = turn[:, t]
            typing = on & (idx < lengths) & (gap == 0)
            want = torch.where(typing, words.gather(1, idx.clamp(max=n_max - 1)[:, None])[:, 0], none)
            if controller is None:
                lanes = letters[:, t] + echo if self.echo else letters[:, t]
                st = net.beat(st, torch.cat([lanes, on[:, None].float()], 1), n_sub)
                v = net.to_dials(net.out(st))[:, 0].float()
            else:
                v = controller(want)
            heard.append(echo)
            press, band = kb.hear(v.detach())
            adv = press & on & (idx < lengths)
            gap = torch.where(adv, torch.full_like(gap, GAP), (gap - 1).clamp(min=0))
            idx = idx + adv.long()
            echo = F.one_hot(band.clamp(min=0), K).float() * press[:, None].float()
            vs.append(v)
            wants.append(want)
            keys.append(torch.where(press, band, none))
        return dict(v=torch.stack(vs, 1), want=torch.stack(wants, 1), keys=torch.stack(keys, 1),
                    echo_in=torch.stack(heard, 1))

    @staticmethod
    def loss(r):
        v, want = r["v"], r["want"]
        band_err = (v - centre(want.clamp(min=0).float())) / BAND_W
        quiet_err = F.relu(v - QUIET_MAX) / BAND_W
        return (torch.where(want >= 0, band_err, quiet_err) ** 2).mean()

    def train_loss(self, net, B, gen, n_sub):
        b = self.batch(B, gen, self.lens, held=False)
        return self.loss(self.roll(net, b, n_sub))

    @staticmethod
    def judge(b, r):
        """Scored by the keyboard alone: the keys it registered over the whole trial against the word."""
        keys = r["keys"].cpu().numpy()
        words, lengths = b["words"].cpu().numpy(), b["lengths"].cpu().numpy()
        B = keys.shape[0]
        ok, right, asked, early, few, many, speed = 0, 0, 0, 0, 0, 0, []
        for i in range(B):
            n = int(lengths[i])
            when = np.nonzero(keys[i] >= 0)[0]
            typed, want = keys[i][when].tolist(), words[i, :n].tolist()
            good = typed == want
            ok += good
            right += sum(1 for p, q in zip(typed, want) if p == q)
            asked += n
            early += bool((when < n).any())
            few += len(typed) < n
            many += len(typed) > n
            if good:
                speed.append(n / ((int(when[-1]) - n + 1) * lb.BEAT_S))
        pct = lambda c: round(100.0 * c / B, 2)                  # noqa: E731
        return dict(words_right_pct=pct(ok), symbols_right_pct=round(100.0 * right / max(1, asked), 2),
                    key_before_cue_pct=pct(early), too_few_keys_pct=pct(few), too_many_keys_pct=pct(many),
                    keys_per_second_on_right_words=round(float(np.mean(speed)), 2) if speed else None, n=B)

    @torch.no_grad()
    def test(self, net, length, n, held="unseen", n_sub=None):
        gen = torch.Generator(device=self.dev).manual_seed(424242 + 97 * length + (0 if held == "unseen" else 5))
        kind = None if length < 2 else (held == "unseen")        # 1-symbol words are all practised
        b = self.batch(n, gen, [length], kind)
        r = self.roll(net, b, lb.substeps(net, self) if n_sub is None else n_sub)
        return self.judge(b, r)

    @torch.no_grad()
    def hand_player(self, length, n):
        """The same test for a hand-written player that is told what practice asks for. Checks the task and the
        keyboard, and shows the fastest typing the keyboard allows."""
        gen = torch.Generator(device=self.dev).manual_seed(424242 + 97 * length)
        b = self.batch(n, gen, [length], True)
        r = self.roll(None, b, 1, controller=lambda want: torch.where(
            want >= 0, centre(want.clamp(min=0).float()), torch.full((n,), 0.05, device=self.dev)))
        return self.judge(b, r)

    def quick_eval(self, net, n=256):
        r = self.test(net, self.mark_len, n)
        return dict(words_right_pct=r["words_right_pct"], symbols_right_pct=r["symbols_right_pct"],
                    key_before_cue_pct=r["key_before_cue_pct"])

    def final_eval(self, net, n=512):
        out = dict(unseen_3=self.test(net, 3, n), practised_3=self.test(net, 3, n, held="practised"),
                   unseen_2=self.test(net, 2, n), length_1=self.test(net, 1, n),
                   hand_written_player_3=self.hand_player(3, n))
        if net.kind == "circuit":
            out["unseen_3_at_8_steps_per_beat"] = self.test(net, 3, n, n_sub=8)
        return out


# ------------------------------------------------------------------------------------ building and running
def build(kind, echo, seed, hid, dev):
    torch.manual_seed(seed)                                     # the same order of events as lane_bench.main
    task = KeyboardTask(dev, echo)
    net = (lb.CircuitNet(task.n_in, hid, task.n_out, seed, dev, lit=task.lit) if kind == "circuit"
           else lb.GRUNet(task.n_in, hid, task.n_out, seed, dev))
    return task, net


def recipe_args(name, seed, updates, hid, batch, eval_every, dev):
    return rc.options().parse_args([name, "--seed", str(seed), "--updates", str(updates), "--hid", str(hid),
                                    "--batch", str(batch), "--eval-every", str(eval_every), "--device", dev,
                                    "--rest-every", "0"])


def train(kind, task, net, seed, updates, hid, batch, eval_every, dev, say):
    if kind == "gru":
        return lb.train(net, task, updates, batch, seed, say, eval_every=eval_every)
    a = recipe_args("freq_keyboard", seed, updates, hid, batch, eval_every, dev)
    curve, secs, _, _, _ = rc.train(net, task, a, say)
    return curve, secs


def selftest():
    ok = True

    def check(label, cond, note=""):
        nonlocal ok
        ok = ok and bool(cond)
        print(f"selftest {'ok  ' if cond else 'FAIL'} {label} {note}", flush=True)

    dev = "cpu"

    def presses(trace):
        kb = Keyboard(1, dev)
        out = []
        for t, v in enumerate(trace):
            p, band = kb.hear(torch.tensor([v]))
            if bool(p):
                out.append((t + 1, int(band)))                  # (beats since the start, key)
        return out

    # 1. the keyboard
    first = [presses([centre(k)] * 20) for k in range(K)]
    check("a steady hold registers once, after 7, 5, 4 and 3 beats",
          [f[0][0] for f in first] == [7, 5, 4, 3] and all(len(f) == 1 and f[0][1] == k for k, f in enumerate(first)),
          f"({[f[0][0] for f in first]})")
    check("a quiet line never registers", presses([0.24] * 60) == [] and presses([0.0] * 60) == [])
    check("a sweep up and down through every band, 2 beats in each, registers nothing",
          presses([0.05] * 2 + [centre(k) for k in (0, 0, 1, 1, 2, 2, 3, 3, 2, 2, 1, 1, 0, 0)] + [0.05] * 2) == [])
    again = presses([centre(2)] * 6 + [0.05] + [centre(2)] * 6)
    check("leaving the band for one beat allows the same key again", [k for _, k in again] == [2, 2], f"({again})")
    moved = presses([centre(1)] * 6 + [centre(3)] * 6)
    check("moving straight to another band presses that key", [k for _, k in moved] == [1, 3], f"({moved})")
    edge = presses([THETA - 1e-6] * 10 + [THETA] * 10)
    check("the threshold itself is in the lowest band", [k for _, k in edge] == [0])

    # 2. the task, with the hand-written player
    for echo in (True, False):
        task = KeyboardTask(dev, echo)
        hp = task.hand_player(3, 256)
        check(f"hand-written player types every unseen 3-symbol word (echo={echo})",
              hp["words_right_pct"] == 100.0 and hp["key_before_cue_pct"] == 0.0,
              f"({hp['keys_per_second_on_right_words']} keys a second)")
    task = KeyboardTask(dev, True)
    gen = torch.Generator(device=dev).manual_seed(3)
    b = task.batch(64, gen, task.lens, False)
    n = b["lengths"]
    check("43 beats; the word on its lanes, then the cue for 40 beats",
          b["turn"].shape == (64, 43) and all(int(b["turn"][i].sum()) == WINDOW and not bool(b["turn"][i, :int(n[i])].any())
                                              and float(b["letters"][i, int(n[i]):].sum()) == 0.0 for i in range(64)))
    gen = torch.Generator(device=dev).manual_seed(4)
    unseen = task.batch(256, gen, [3], True)
    gen = torch.Generator(device=dev).manual_seed(4)
    seen = task.batch(2048, gen, task.lens, False)
    s3 = {tuple(w.tolist()) for w, m in zip(seen["words"], seen["lengths"]) if int(m) == 3}
    u3 = {tuple(w.tolist()) for w in unseen["words"]}
    check("the unseen 3-symbol words never appear in practice", not (s3 & u3), f"({len(u3)} unseen, {len(s3)} practised)")

    # 3. the echo reaches the network one beat after the key, on that key's lane, and only in the echo condition
    for echo in (True, False):
        task, net = build("gru", echo, 1, 16, dev)
        gen = torch.Generator(device=dev).manual_seed(5)
        b = task.batch(32, gen, [3], True)
        seen_in = []

        class Scripted:                                          # plays the hand-written player's voltages back
            kind = "gru"

            def __init__(self, v):
                self.v, self.t = v, 0

            def prepare(self):
                pass

            def start(self, B):
                return None

            def beat(self, st, x, n_sub):
                seen_in.append(x.clone())
                self.t += 1
                return self.t - 1

            def out(self, st):
                return self.v[:, st:st + 1]

            def to_dials(self, raw):
                return raw

        ref = task.roll(None, b, 1, controller=lambda want: torch.where(
            want >= 0, centre(want.clamp(min=0).float()), torch.full((32,), 0.05)))
        r = task.roll(Scripted(ref["v"]), b, 1)
        x = torch.stack(seen_in, 1)                              # (B, T, K + 1)
        back = x[:, :, :K] - b["letters"]
        want_back = torch.zeros_like(back)
        if echo:
            want_back[:, 1:] = F.one_hot(r["keys"][:, :-1].clamp(min=0), K).float() * (r["keys"][:, :-1] >= 0)[..., None]
        check(f"echo={echo}: the lanes carry {'each key one beat later' if echo else 'nothing back'}",
              torch.equal(back, want_back) and torch.equal(r["keys"], ref["keys"]) and torch.equal(x[:, :, K], b["turn"].float()),
              f"({int((back > 0).sum())} echo pulses)")

    # 4. the loss
    r0 = dict(v=torch.tensor([[0.05, QUIET_MAX, centre(2), centre(2) + BAND_W]]), want=torch.tensor([[-1, -1, 2, 2]]))
    check("the loss is 0 on target and 1 a whole band away", abs(float(KeyboardTask.loss(r0)) - 0.25) < 1e-6)

    # 5. a few updates of every run, at small size
    for kind in ("circuit", "gru"):
        for echo in (True, False):
            task, net = build(kind, echo, 1, 48, dev)
            curve, _ = train(kind, task, net, 1, 12, 48, 16, 6, dev, lambda m: None)
            fin = task.final_eval(net, n=32)
            check(f"{kind} echo={echo}: trains and tests", np.isfinite(curve[-1]["loss"]) and "unseen_3" in fin,
                  f"(loss {curve[-1]['loss']})")
    print("selftest PASS" if ok else "selftest FAIL", flush=True)
    return 0 if ok else 1


def timing(hid, batch):
    """Seconds per practice update. Prints no scores."""
    for kind in ("circuit", "gru"):
        task, net = build(kind, True, 1, hid, "cpu")
        net.refresh_rest()
        gen = torch.Generator(device="cpu").manual_seed(1)
        opt = torch.optim.Adam(net.parameters(), lr=1e-9)
        for n_sub in ((2, 4) if kind == "circuit" else (1,)):
            secs = []
            for _ in range(4):
                t0 = time.perf_counter()
                opt.zero_grad(set_to_none=True)
                task.train_loss(net, batch, gen, n_sub).backward()
                opt.step()
                secs.append(time.perf_counter() - t0)
            print(f"timing {kind}: {hid} inner, {batch} words, {n_sub} steps per beat: {np.median(secs):.2f} s per update "
                  f"({torch.get_num_threads()} threads)", flush=True)
        t0 = time.perf_counter()
        task.test(net, 3, 256)
        print(f"timing {kind}: one check of 256 words: {time.perf_counter() - t0:.2f} s", flush=True)


def digest():
    runs = {}
    for p in sorted(OUT.glob("*.json")):
        r = json.loads(p.read_text(encoding="utf-8"))
        runs[(r["network"], r["condition"], r["seed"])] = r
    line = "=" * 118
    print(line)
    print("QUICK PROBE: a one-line frequency keyboard. Never-practised 3-symbol words, 512 trials, scored by the keyboard.")
    print("MARKS: M1 at least 90% of words right (echo). M2 a key before the cue on at most 2% of trials (echo).")
    print(line)
    print(f"{'network':<9}{'condition':<10}{'seed':<5}{'updates':<8}{'words':>7}{'symbols':>9}{'early':>7}{'too few':>9}"
          f"{'too many':>10}{'keys/s':>8}{'practised':>11}{'8 steps':>9}{'minutes':>9}")
    for kind in ("circuit", "gru"):
        for cond in ("echo", "noecho"):
            for seed in SEEDS:
                r = runs.get((kind, cond, seed))
                if r is None:
                    print(f"{kind:<9}{cond:<10}{seed:<5}not finished")
                    continue
                f = r["final"]
                u = f["unseen_3"]
                e8 = f.get("unseen_3_at_8_steps_per_beat", {}).get("words_right_pct", "-")
                sp = u["keys_per_second_on_right_words"]
                print(f"{kind:<9}{cond:<10}{seed:<5}{r['updates']:<8}{u['words_right_pct']:>7}{u['symbols_right_pct']:>9}"
                      f"{u['key_before_cue_pct']:>7}{u['too_few_keys_pct']:>9}{u['too_many_keys_pct']:>10}"
                      f"{sp if sp is not None else '-':>8}{f['practised_3']['words_right_pct']:>11}{e8:>9}{r['seconds'] / 60:>9.1f}")
    any_run = next(iter(runs.values()), None)
    if any_run:
        hp = any_run["final"]["hand_written_player_3"]
        print(f"hand-written player (told what to press): {hp['words_right_pct']}% of words, {hp['keys_per_second_on_right_words']} keys a second")
    print(line)
    print("WHAT THE MARKS SAY (rules fixed in pass_marks_freq_keyboard.txt)")
    need = [(k, c, s) for k in ("circuit", "gru") for c in ("echo", "noecho") for s in SEEDS]
    if any(n not in runs for n in need):
        print("   not every run has finished")
        return
    w = lambda k, c, s: runs[(k, c, s)]["final"]["unseen_3"]["words_right_pct"]           # noqa: E731
    e = lambda k, c, s: runs[(k, c, s)]["final"]["unseen_3"]["key_before_cue_pct"]        # noqa: E731
    word = {0: "FAILS", 1: "PARTLY", 2: "PASSES"}
    valid = any(all(w("gru", c, s) >= 90.0 for s in SEEDS) for c in ("echo", "noecho"))
    print(f"   validity: the standard network {'passes' if valid else 'does NOT pass'} M1 in at least one condition on both seeds"
          + ("" if valid else "  => NOT VALID AS DESIGNED at this budget; nothing is read into the circuit's scores"))
    for kind in ("circuit", "gru"):
        m1 = sum(w(kind, "echo", s) >= 90.0 for s in SEEDS)
        m2 = sum(e(kind, "echo", s) <= 2.0 for s in SEEDS)
        diff = [round(w(kind, "echo", s) - w(kind, "noecho", s), 2) for s in SEEDS]
        verdict = ("the echo helps" if all(d >= 5.0 for d in diff) else "the echo hurts" if all(d <= -5.0 for d in diff)
                   else "no clear difference at this size")
        print(f"   {kind:<8} M1 {word[m1]} ({[w(kind, 'echo', s) for s in SEEDS]})   M2 {word[m2]} ({[e(kind, 'echo', s) for s in SEEDS]})"
              f"   echo minus no echo, per seed: {diff} => {verdict}")


def main():
    if len(sys.argv) > 1 and sys.argv[1] == "selftest":
        torch.set_num_threads(2)
        sys.exit(selftest())
    if len(sys.argv) > 1 and sys.argv[1] == "digest":
        sys.exit(digest())
    ap = argparse.ArgumentParser()
    ap.add_argument("kind", choices=("circuit", "gru", "timing"))
    ap.add_argument("condition", nargs="?", choices=("echo", "noecho"))
    ap.add_argument("--seed", type=int, default=1)
    ap.add_argument("--updates", type=int, default=800)
    ap.add_argument("--hid", type=int, default=256)
    ap.add_argument("--batch", type=int, default=128)
    ap.add_argument("--device", default="cpu")
    ap.add_argument("--threads", type=int, default=2)
    ap.add_argument("--out", default=str(OUT))
    o = ap.parse_args()
    torch.set_num_threads(o.threads)
    if o.kind == "timing":
        sys.exit(timing(o.hid, o.batch))
    assert o.condition, "say echo or noecho"
    out_dir = Path(o.out)
    out_dir.mkdir(parents=True, exist_ok=True)

    def say(msg):
        print(msg, flush=True)

    task, net = build(o.kind, o.condition == "echo", o.seed, o.hid, o.device)
    say(f"[freq_keyboard {o.kind} {o.condition} s{o.seed}] lanes in {task.n_in}, out {task.n_out}, size {net.size():,}, "
        f"{o.updates} updates, {o.batch} words per update, {o.threads} threads")
    curve, secs = train(o.kind, task, net, o.seed, o.updates, o.hid, o.batch, 100, o.device, say)
    t0 = time.perf_counter()
    final = task.final_eval(net)
    res = dict(probe="freq_keyboard", network=o.kind, condition=o.condition, seed=o.seed, updates=o.updates, batch=o.batch,
               inner_points=o.hid, device=o.device, threads=o.threads, size=net.size(), seconds=round(secs, 1),
               final_test_seconds=round(time.perf_counter() - t0, 1),
               keyboard=dict(keys=K, quiet_below_v=THETA, hz=[F_LO, F_HI], cycles=N_CYC, dwell_beats=DWELL,
                             gap_beats=GAP, window_beats=WINDOW),
               curve=curve, final=final)
    (out_dir / f"{o.kind}_{o.condition}_s{o.seed}.json").write_text(json.dumps(res), encoding="utf-8")
    say(f"  => [freq_keyboard {o.kind} {o.condition} s{o.seed}] {secs:.0f}s unseen 3-symbol words: {json.dumps(final['unseen_3'])}")
    say("exit=0")


if __name__ == "__main__":
    main()
