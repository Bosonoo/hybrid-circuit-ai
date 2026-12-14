"""Untrained arithmetic and data checks, including one-event vs parallel gradients."""
import sys
from pathlib import Path
import time

import torch
import numpy as np

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lessons import WORK, Codec, Practice, load_json, save_json, Q, A, W, L, words
from pulse import build, count, update, Charge, BANKS, KEYS, CONTENT, State


def run(device):
    d = load_json(WORK / "practice.json")
    p = load_json(WORK / "panels.json")
    c = Codec(d)
    data = Practice(d, c)
    ids = data.batch(2, 4521)
    assert ids.shape == (48, 6, Q+A)
    assert (ids >= 0).all() and np.array_equal(ids, Practice(d, c).batch(2, 4521))
    assert not set(p["made"]) & {w.lower() for w in c.pool}
    assert not {q["q"] for q in p["test"]} & {r[0] for r in d["ordinary"]}
    for seed in (1, 2, 3):
        for i in (0, 2399, 2400, 4799):
            x = data.batch(seed, i)
            assert (x >= 0).all() and (x[:, :, Q:] == 1).sum() == 48 * 6
        drawn = p[str(seed)]["long"]
        assert len(drawn) == 128 and all(len(q["prompts"]) == 30 for q in drawn)
    out = dict(practice=len(d["ordinary"]), input_vocabulary=len(c.inp), output_vocabulary=len(c.lex),
               made_test_types=len(p["made"]), made_practice_types=len(d["novel"]),
               overlap_old_text=len(p["legacy_value_overlap"]))
    for arm in ("C", "G"):
        torch.manual_seed(56)
        with torch.random.fork_rng(devices=[]):
            net = build(arm, c, 1, "cpu").double()
        b, t, n = 3, 6, 8
        x = torch.randint(0, 58, (b, t, Q+A, W+2), dtype=torch.int32)
        x[..., 0].clamp_min_(1)
        w = net.physical()
        start = net.start(b)
        start = State(start.voltage.uniform_(-.001, .001), start.matrix.normal_(0., .01))
        turn = net.hear(x[:, :, :Q], start, w, True)
        state, context, codes = start, [], []
        for i in range(t):
            step = net.hear(x[:, i:i+1, :Q], state, w, True)
            state = step.state
            context.append(step.context)
            codes.append(step.spelling)
        ctx = torch.stack(context, 1).flatten(0, 1)
        spell = torch.stack(codes, 1).flatten(0, 1)
        e = lambda a, y: (a-y).abs().max().item()
        parity = max(e(ctx, turn.context), e(spell, turn.spelling), e(state.voltage, turn.state.voltage),
                     e(state.matrix, turn.state.matrix))
        sequence = x[:, :, Q:Q+n, 0].flatten(0, 1).long()
        reply, _ = net.say(turn.context, sequence, w)
        step_state = (None, None)
        one = []
        for i in range(n):
            y, step_state = net.say(ctx, sequence[:, i:i+1], w, step_state)
            one.append(y)
        one = torch.cat(one, 1)
        parity = max(parity, e(reply, one))
        grad = lambda r, s: torch.autograd.grad(r.square().mean() + s.square().mean(),
                                                tuple(net.parameters()), retain_graph=True)
        ge = max(e(a, y) for a, y in zip(grad(reply, turn.spelling), grad(one, spell)))
        assert parity < 1e-9 and ge < 1e-9
        changed = x.clone()
        changed[:, -1, :, 0] = 100
        changed[..., 1] = 11
        before = turn.context.reshape(b, t, -1)[:, :-1]
        after = net.hear(changed[:, :, :Q], start, w).context.reshape(b, t, -1)[:, :-1]
        assert e(before, after) < 1e-12
        # Test every supply path on both extreme rails.
        for layer in net.modules():
            if isinstance(layer, Charge):
                weight, base, _, _ = layer.physical()
                assert (base - weight.abs().sum(1) > 0.).all()
        report = dict(parameters=count(net), widths=list(net.widths),
                      persistent_state=sum(y[0].numel() for y in state),
                      message_and_reply_error=parity, gradient_error=ge)
        out[arm] = report
        print(arm, report, flush=True)
        if device == "cuda":
            del net, one, reply, turn, step_state, step, ctx, codes, spell, context, state, before, after, w, y
            torch.cuda.empty_cache()
            torch.cuda.reset_peak_memory_stats()
            trial = build(arm, c, 1, device)
            # Dummy currents, no optimiser, no real prompts and no score.
            blank = torch.randint(1, 58, (48, 6, Q+A, W+2), dtype=torch.int32, device=device)
            for j in range(24):
                if j == 4:
                    torch.cuda.synchronize()
                    start_clock = time.perf_counter()
                trial.zero_grad(set_to_none=True)
                trial(blank).backward()
            torch.cuda.synchronize()
            print("dummy ms / peak MiB", round(50 * (time.perf_counter() - start_clock), 2),
                  round(torch.cuda.max_memory_allocated() / 2**20), flush=True)
            assert all(p.grad is not None and p.grad.isfinite().all() for p in trial.parameters())
            del trial, blank
    assert abs(out["C"]["parameters"] / out["G"]["parameters"] - 1) < .01
    save_json(WORK / "checks.json", out)


if __name__ == "__main__":
    torch.set_num_threads(2)
    cuda = torch.cuda.is_available() and "--cpu" not in sys.argv
    if cuda:
        torch.cuda.set_per_process_memory_fraction(min(1., 4.8 * 2**30 / torch.cuda.get_device_properties(0).total_memory))
        torch.backends.cuda.matmul.allow_tf32 = True
    run("cuda" if cuda else "cpu")
