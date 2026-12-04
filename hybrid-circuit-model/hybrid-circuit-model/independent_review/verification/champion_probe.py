"""Checks on the re-run champion (two gates per capacitor + memory organ), saved this time.
Read-only for the project: nothing in the repo is written.

1. Re-score the saved model with the project's own method; compare with the run's own figure.
2. Same context and fact tests as ctx_probe.py (so the numbers sit beside the other models).
3. Distance test: give the model 300 characters of the WRONG story, then the right text.
   How many characters later is it still worse than a copy that read the right story?
   Also: how different are the capacitor voltages of the two copies, organ by organ?
4. Transplant test: after 300 characters, swap ONE organ's voltages between two unrelated
   stories. If the organ carries information the model uses, predictions get worse.
5. Activity test: how fast do the memory organ's capacitors really change while reading?
6. Freeze test: hold an organ's voltages fixed while reading and re-score.
7. Hold test: read 300 characters of the right story or of a wrong one, then NOTHING for
   1 second up to 5 minutes, then the same next 100 characters. Is what was read still in the
   capacitors after the silence, and does the model still use it?
8. The distance and hold tests again on the two saved circuits that have no memory organ.

usage: python -I -B champion_probe.py <repo root> <out json> <saved model .pt> <its run .json>
           [--quick] [--only=context,distance,hold,organs,samples,compare]
With --only, the named parts are re-run and merged into an existing <out json>.
"""
import json
import math
import sys
import time
from pathlib import Path

import numpy as np
import torch
import torch.nn.functional as F

HERE = Path(__file__).resolve().parent
ROOT, OUT = Path(sys.argv[1]), Path(sys.argv[2])
CKPT, RUNJSON = Path(sys.argv[3]), Path(sys.argv[4])
QUICK = "--quick" in sys.argv
ONLY = next((a.split("=", 1)[1].split(",") for a in sys.argv if a.startswith("--only=")), [])


def want(part):
    return not ONLY or part in ONLY

sys.path.insert(0, str(HERE))
sys.path.insert(0, str(ROOT))

import ctx_probe as cp  # noqa: E402  (loaders, scorers and the earlier tests)
from exp.exp1_core_ablations import CleanLogCapLM  # noqa: E402
from exp.exp6_circuit_native_architectures import CircuitNativeLM  # noqa: E402
from lang.chars import Vocab, load_text, split_text  # noqa: E402
from lang.circuit_lm import CircuitLM  # noqa: E402
from model.circuit import K_MAX  # noqa: E402

dev = "cuda"
LN2 = math.log(2.0)


class NativeScorer(cp.CircuitScorer):
    """The exp6 model stepped with its own step_exact, one character at a time."""

    def __init__(self, model):
        self.m, self.V = model, model.V
        self.P = model.physical_fast(state_dtype=torch.float32)
        self.k = (K_MAX * torch.sigmoid(model.in_gain)).to(torch.float32)
        self.beta = model.beta.to(torch.float32)
        self.dt = cp.CHAR_S / cp.SPC
        self.clamp = None  # ((start, end), values): hold these capacitors at fixed voltages
        self.warm = None   # (rows, nodes): states to start the fact test from instead of the rest state

    def _feed(self, v, tok):
        I = torch.zeros_like(v)
        I.scatter_(1, tok[:, None], self.k.expand(tok.shape[0], 1))
        for _ in range(cp.SPC):
            v = self.m.step_exact(self.P, v, I, self.dt)
            if self.clamp is not None:
                (a, b), val = self.clamp
                v[:, a:b] = val
        return v

    @torch.no_grad()
    def last_logits(self, x):
        if self.warm is None:
            return super().last_logits(x)
        v = self.warm[torch.arange(x.shape[0], device=dev) % self.warm.shape[0]].clone()
        for t in range(x.shape[1]):
            v = self._feed(v, x[:, t])
        return self.beta * v[:, -self.V:]


@torch.no_grad()
def warm_states(sc, vocab, held_text, n_rows, n_chars):
    """States after reading n_chars of held-out text that ends exactly where a new story starts
    (the file separates stories with '<|endoftext|>' on its own line)."""
    sep = "<|endoftext|>\n"
    ends = [i + len(sep) for i in range(n_chars, len(held_text) - len(sep)) if held_text.startswith(sep, i)]
    ends = [e for e in ends if e >= n_chars]
    pick = ends[::max(1, len(ends) // n_rows)][:n_rows]
    x = torch.from_numpy(np.stack([vocab.encode(held_text[e - n_chars:e]) for e in pick])).to(dev)
    v = sc.m.rest_state(x.shape[0])
    for t in range(x.shape[1]):
        v = sc._feed(v, x[:, t])
    return v


def pick_windows(ids, W, n_win):
    w = cp.windows(ids, W)
    step = max(1, w.shape[0] // n_win)
    return w[::step][:n_win]


def bucket_stats(d, edges):
    """d: (windows, positions). Mean per bucket and its standard error across windows."""
    out = {}
    for lo, hi in edges:
        if lo > d.shape[1]:
            continue
        per_win = d[:, lo - 1:min(hi, d.shape[1])].mean(1)
        out[f"{lo}-{min(hi, d.shape[1])}"] = dict(
            mean=round(float(per_win.mean()), 4),
            se=round(float(per_win.std() / math.sqrt(per_win.numel())), 4))
    return out


DIST_EDGES = [(1, 10), (11, 25), (26, 50), (51, 100), (101, 200), (201, 500), (501, 1000), (1001, 2000), (2001, 3000)]
DIST_OFFS = [1, 5, 10, 25, 50, 100, 200, 500, 1000, 2000, 3000]


@torch.no_grad()
def distance_test(sc, ids, C, E, n_win, slices=None):
    """Two copies read the same E characters after C characters of different stories."""
    w = pick_windows(ids, C + E, n_win)
    n = w.shape[0]
    wrong = torch.roll(w, n // 2, 0)
    x_true, y = w[:, :-1], w[:, 1:]
    x_swap = x_true.clone()
    x_swap[:, :C] = wrong[:, :C]
    x = torch.cat([x_true, x_swap])
    v = sc.m.rest_state(2 * n)
    d = torch.zeros(n, E, device=dev)
    base = torch.zeros(n, E, device=dev)
    snaps = {}
    for t in range(C + E):
        v = sc._feed(v, x[:, t])
        if t < C:
            continue
        lg = sc.beta * v[:, -sc.V:]
        b = F.cross_entropy(lg, torch.cat([y[:, t], y[:, t]]), reduction="none") / LN2
        k = t - C  # k+1 shared characters read since the stories differed
        base[:, k] = b[:n]
        d[:, k] = b[n:] - b[:n]
        if (k + 1) in DIST_OFFS:
            lp = torch.log_softmax(lg, -1)
            kl = (lp[:n].exp() * (lp[:n] - lp[n:])).sum(-1).mean() / LN2
            s = dict(prediction_difference_bits=round(float(kl), 5))
            dv = (v[:n] - v[n:]).abs()
            if slices:
                for name, (a, e) in slices.items():
                    s[f"voltage_difference_{name}"] = round(float(dv[:, a:e].mean()), 5)
            else:
                s["voltage_difference_all_inner"] = round(float(dv[:, sc.V:-sc.V].mean()), 5)
            snaps[str(k + 1)] = s
    return dict(context_chars=C, windows=int(n),
                loss_with_right_story=bucket_stats(base, DIST_EDGES),
                extra_loss_from_wrong_story=bucket_stats(d, DIST_EDGES),
                by_distance=snaps)


HOLD_EDGES = [(1, 10), (11, 50), (51, 100), (1, 50)]
HOLD_SILENCES = [0, 1, 2, 5, 10, 20, 60, 120, 300]


def step_once(sc, v, I):
    """One 5 ms step of whichever circuit this scorer wraps."""
    if isinstance(sc, NativeScorer):
        return sc.m.step_exact(sc.P, v, I, sc.dt)
    return sc.m.gc.step(v, I, sc.dt, sc.P)


@torch.no_grad()
def hold_test(sc, ids, C, E, n_win, silences, slices=None):
    """Store, wait, read back. Read C characters of the right story or of a wrong one, then
    nothing at all for S seconds (no input current), then the same E characters.
    If what was read is still held AND used, the copy that read the right story does better."""
    w = pick_windows(ids, C + E, n_win)
    n = w.shape[0]
    wrong = torch.roll(w, n // 2, 0)
    x_true, y = w[:, :-1], w[:, 1:]
    x_swap = x_true.clone()
    x_swap[:, :C] = wrong[:, :C]
    x = torch.cat([x_true, x_swap])
    yy = torch.cat([y, y])

    def read_on(v):
        rows, bits = v.shape[0], []
        for t in range(C, C + E):
            v = sc._feed(v, x[:rows, t])
            bits.append(F.cross_entropy(sc.beta * v[:, -sc.V:], yy[:rows, t], reduction="none") / LN2)
        return torch.stack(bits, 1)

    v = sc.m.rest_state(2 * n)
    organs = dict(slices) if slices else dict(all_inner=(sc.V, v.shape[1] - sc.V))
    fresh = read_on(v[:n].clone())            # nothing read before: no memory at all
    for t in range(C):
        v = sc._feed(v, x[:, t])
    I0 = torch.zeros_like(v)
    d0 = (v[:n] - v[n:]).abs()
    v_end = v.clone()
    out = dict(context_chars=C, windows=int(n), chars_read_after_the_silence=E,
               loss_with_nothing_read_before=bucket_stats(fresh, HOLD_EDGES), by_silence_seconds={})
    done = 0
    for S in silences:
        steps = int(round(S / sc.dt))
        for _ in range(steps - done):
            v = step_once(sc, v, I0)
        done = steps
        b = read_on(v.clone())
        dv = (v[:n] - v[n:]).abs()
        r = dict(loss_after_right_story=bucket_stats(b[:n], HOLD_EDGES),
                 gain_over_wrong_story=bucket_stats(b[n:] - b[:n], HOLD_EDGES),
                 gain_over_nothing_read=bucket_stats(fresh - b[:n], HOLD_EDGES))
        for name, (a, e) in organs.items():
            r[f"story_difference_volts_{name}"] = round(float(dv[:, a:e].mean()), 5)
            r[f"story_difference_left_pct_{name}"] = round(
                100.0 * float(dv[:, a:e].mean() / d0[:, a:e].mean().clamp_min(1e-12)), 1)
            r[f"drift_since_reading_stopped_volts_{name}"] = round(float((v - v_end)[:, a:e].abs().mean()), 5)
        out["by_silence_seconds"][str(S)] = r
    return out


TP_EDGES = [(1, 5), (6, 20), (21, 50), (51, 100), (101, 200), (1, 50)]


@torch.no_grad()
def transplant_test(sc, ids, C, E, n_win, slices):
    w = pick_windows(ids, C + E, n_win)
    n = w.shape[0]
    x, y = w[:, :-1], w[:, 1:]
    v = sc.m.rest_state(n)
    for t in range(C):
        v = sc._feed(v, x[:, t])
    other = torch.roll(v, n // 2, 0)
    names = ["none"] + list(slices) + ["everything"]
    starts = [v]
    for name in slices:
        a, e = slices[name]
        vv = v.clone()
        vv[:, a:e] = other[:, a:e]
        starts.append(vv)
    starts.append(other.clone())
    vc = torch.cat(starts)
    rep = len(names)
    xx, yy = x[:, C:].repeat(rep, 1), y[:, C:].repeat(rep, 1)
    bits = []
    for t in range(E):
        vc = sc._feed(vc, xx[:, t])
        bits.append(F.cross_entropy(sc.beta * vc[:, -sc.V:], yy[:, t], reduction="none") / LN2)
    per = torch.stack(bits, 1).view(rep, n, E)
    out = dict(context_chars=C, windows=int(n), baseline_loss=bucket_stats(per[0], TP_EDGES))
    for i, name in enumerate(names[1:], 1):
        out[f"extra_loss_after_swapping_{name}"] = bucket_stats(per[i] - per[0], TP_EDGES)
    return out


@torch.no_grad()
def activity_test(sc, ids, slices, n_rows, T, skip):
    m, P, N = sc.m, sc.P, sc.m.N
    w = cp.windows(ids, T)[:n_rows]
    x = w[:, :-1]

    def taus(v):
        vg = v if m.gpn == 1 else v.repeat(1, m.gpn)
        s = torch.sigmoid(torch.addcmul(P.b, P.a, vg))
        G = (s.to(P.W.dtype) @ P.W.T).to(v.dtype) + P.g0
        return P.C / (G[:, :N] + G[:, N:]).clamp_min(1e-6)

    v = m.rest_state(x.shape[0])
    tau_rest = taus(v)[0]
    v_rest = v[0].clone()
    s1 = torch.zeros_like(v)
    s2 = torch.zeros_like(v)
    dv = torch.zeros(N, device=dev)
    tau_log, cnt = [], 0
    for t in range(T):
        v_prev = v
        v = sc._feed(v, x[:, t])
        if t >= skip:
            s1 += v
            s2 += v * v
            dv += (v - v_prev).abs().mean(0)
            cnt += 1
            if (t - skip) % 10 == 0:
                tau_log.append(taus(v))
    mean_rt = s1 / cnt                                    # (rows, nodes) average over time
    std_time = (s2 / cnt - mean_rt ** 2).clamp_min(0).sqrt().mean(0)   # moves over time, per node
    std_story = mean_rt.std(0)                            # differs between stories, per node
    tau_read = torch.stack(tau_log)                       # (samples, rows, nodes)
    out = {}
    q = lambda z, p: round(float(torch.quantile(z.flatten()[:4_000_000].float(), p)) * 1000.0, 1)  # noqa: E731
    for name, (a, e) in slices.items():
        out[name] = dict(
            nodes=int(e - a),
            time_constant_at_rest_ms=dict(p50=q(tau_rest[a:e], 0.5), p90=q(tau_rest[a:e], 0.9)),
            time_constant_while_reading_ms=dict(p10=q(tau_read[:, :, a:e], 0.1), p50=q(tau_read[:, :, a:e], 0.5),
                                                p90=q(tau_read[:, :, a:e], 0.9)),
            voltage_change_per_character=round(float((dv / cnt)[a:e].mean()), 5),
            voltage_spread_over_time=round(float(std_time[a:e].mean()), 5),
            voltage_spread_between_stories=round(float(std_story[a:e].mean()), 5),
            mean_voltage_rest=round(float(v_rest[a:e].mean()), 4),
            mean_voltage_reading=round(float(mean_rt[:, a:e].mean()), 4),
        )
    return out, mean_rt.mean(0), v_rest


@torch.no_grad()
def freeze_test(sc, ids, slices, v_read_mean, v_rest, n_rows, W, skip):
    w = cp.windows(ids, W)[:n_rows]

    def per_window():
        return sc.bits(w[:, :-1], w[:, 1:])[:, skip:].mean(1)

    def cost(pw):
        d = pw - normal
        return dict(score=round(float(pw.mean()), 4), cost=round(float(d.mean()), 4),
                    se=round(float(d.std() / math.sqrt(d.numel())), 4))

    normal = per_window()
    out = dict(windows=int(w.shape[0]), normal=round(float(normal.mean()), 4))
    for name, (a, e) in slices.items():
        sc.clamp = ((a, e), v_read_mean[a:e])
        out[f"{name}_held_at_its_average_reading_voltage"] = cost(per_window())
    if "highz" in slices:
        a, e = slices["highz"]
        sc.clamp = ((a, e), v_rest[a:e])
        out["highz_held_at_its_rest_voltage"] = cost(per_window())
    sc.clamp = None
    return out


def main():
    t0 = time.perf_counter()
    torch.backends.cuda.matmul.allow_tf32 = True
    text = load_text(cp.DATA / "tinystories" / "TinyStories-valid.txt")
    train_text, held_text = split_text(text)
    vocab = Vocab.build(train_text, 64)
    held_all = vocab.encode(held_text)
    held = held_all[:300_000]
    run = json.loads(RUNJSON.read_text(encoding="utf-8"))

    ck = cp.load_ckpt(CKPT)
    assert list(ck["vocab"]) == list(vocab.chars), "saved model was trained with a different character set"
    gd = torch.bfloat16 if "bfloat16" in run["gemm_dtype"] else torch.float32
    m = CircuitNativeLM(vocab.size, ck["mode"], seed=run["seed"], device=dev, gemm_dtype=gd)
    m.load_state_dict(ck["state"])
    m.eval()
    sc = NativeScorer(m)
    slices = dict(m.organ_slices)

    n_win = 16 if QUICK else 128
    E = 400 if QUICK else 3000
    contexts = (300, 600) if QUICK else (300, 3000)     # characters read before each memory test
    warm_chars = 600 if QUICK else 3000
    silences = [0, 1, 5] if QUICK else HOLD_SILENCES
    silences_cmp = [0, 1, 5] if QUICK else [0, 1, 5, 20, 60]
    rep = json.loads(OUT.read_text(encoding="utf-8")) if (ONLY and OUT.exists()) else {}
    rep.update(saved_model=str(CKPT), mode=ck["mode"], nodes=m.N, active_links=m.active_links,
               organs={k: [int(a), int(b)] for k, (a, b) in slices.items()},
               original_report_bits=1.2026, this_run_bits=round(run["held_out_bits"], 4),
               this_run_by_steps={k: round(v, 4) for k, v in run["held_out_by_steps_per_char"].items()},
               this_run_seconds=round(run["seconds"], 1))

    def save():
        OUT.write_text(json.dumps(rep, indent=2), encoding="utf-8")

    def lap(what):
        print(what, "done", round(time.perf_counter() - t0), "s", flush=True)
        save()

    if want("context"):
        rep["rescored_bits"] = round(float(m.eval_stream(held, dev, cp.SPC, cp.CHAR_S / cp.SPC)), 4)
        print("rescored", rep["rescored_bits"], "run said", rep["this_run_bits"], flush=True)
        save()
        rep["loss_by_position_after_fresh_start"] = cp.position_curve(sc, held, 600)
        rep["swap_test_bits_by_true_context_kept"] = cp.swap_test(
            sc, held, 500, 100, [0, 50, 500] if QUICK else [0, 10, 25, 50, 100, 200, 500])
        rep["fact_tests"] = cp.fact_tests(sc, vocab, n=60 if QUICK else 600)
        # the same fact test, but asked after the model has already been reading for a while
        sc.warm = warm_states(sc, vocab, held_text, 16 if QUICK else 64, warm_chars)
        rep[f"fact_tests_after_reading_{warm_chars}_chars_first"] = cp.fact_tests(sc, vocab, n=60 if QUICK else 600)
        sc.warm = None
        lap("context and fact tests")

    if want("distance"):
        for C in contexts:
            rep[f"distance_test_after_{C}_chars"] = distance_test(sc, held_all, C, E, n_win, slices)
            lap(f"distance test after {C} characters")

    if want("hold"):
        for C in contexts:
            rep[f"hold_test_after_{C}_chars"] = hold_test(sc, held_all, C, 100, n_win, silences, slices)
            lap(f"hold test after {C} characters")

    if want("organs"):
        for C in contexts:
            rep[f"transplant_test_after_{C}_chars"] = transplant_test(sc, held_all, C, 200, n_win, slices)
        act, v_read_mean, v_rest = activity_test(sc, held, slices, 16 if QUICK else 64, 300 if QUICK else 3600,
                                                 100 if QUICK else 3000)
        rep["activity_test"] = act
        rep["freeze_test"] = freeze_test(sc, held, slices, v_read_mean, v_rest, 16 if QUICK else 64,
                                         600 if QUICK else 3600, 300 if QUICK else 3000)
        lap("transplant, activity and freeze tests")

    if want("samples"):
        rep["samples"] = [sc.sample(vocab, "Once upon a time", seed=s) for s in (1, 2)]
        rep["samples"].append(sc.sample(vocab, "One day, Tom had a red car. Mia had a blue car. Tom's car was",
                                        n_chars=120, seed=3))
        save()
    del m, sc, ck
    torch.cuda.empty_cache()

    def memory_suite(scx):
        out = {}
        for C in contexts:
            out[f"distance_test_after_{C}_chars"] = distance_test(scx, held_all, C, E, n_win)
            out[f"hold_test_after_{C}_chars"] = hold_test(scx, held_all, C, 100, n_win, silences_cmp)
        return out

    if want("compare") and (not QUICK or "compare" in ONLY):
        # the two saved circuits without a memory organ: same distance and hold tests
        torch.backends.cuda.matmul.allow_tf32 = True
        ck = cp.load_ckpt(cp.DATA / "lang_runs" / "lang_main_circuit_s42.pt")
        m2 = CircuitLM(vocab.size, ck["config"]["nodes"], seed=ck["config"]["seed"], device=dev)
        m2.load_state_dict(ck["model"])
        m2.eval()
        rep["compare_locked_flat_4096"] = memory_suite(cp.CircuitScorer(m2, m2.gc.physical(state_dtype=torch.float32)))
        lap("comparison circuit 1 (locked, 4,096 nodes)")
        del m2, ck
        torch.cuda.empty_cache()

        ck = cp.load_ckpt(cp.DATA / "exp_ckpts" / "exp1_parallel_2organ_33m_s42.pt")
        N = 5120
        m3 = CleanLogCapLM(vocab.size, N, seed=42, cap_min=0.002, cap_max=2.0, device=dev, gemm_dtype=torch.bfloat16)
        m3.gc.mask_up = torch.zeros(N, N, device=dev, dtype=torch.float32)
        m3.gc.mask_dn = torch.zeros(N, N, device=dev, dtype=torch.float32)
        m3.load_state_dict(ck["model"])
        m3.eval()
        rep["compare_two_organ_5120"] = memory_suite(cp.CircuitScorer(m3, m3.physical_fast(state_dtype=torch.float32)))
        lap("comparison circuit 2 (two organs, 5,120 nodes)")

    rep["total_seconds"] = round(time.perf_counter() - t0, 1)
    save()
    print(json.dumps({k: v for k, v in rep.items() if k != "samples"}, indent=1), flush=True)
    for s in rep.get("samples", []):
        print("SAMPLE:", s.replace("\n", " / "), flush=True)
    print(f"\nDONE in {rep['total_seconds']} s -> {OUT}", flush=True)


if __name__ == "__main__":
    main()
