"""LX diagnostic. Ground truth and recorded addresses are used for measurement only."""
import argparse
import sys
from pathlib import Path

import torch

sys.path.insert(0, str(Path(__file__).resolve().parent))
from lessons import WORK, HERE, W, L, Codec, load_json, save_json, unspell, correct
from assess import has, pct, refusal
from reserve import reword
from speak import State, Stream, restore
from train import setup, clock


def locate(d, p, j):
    # Only used by the scorer for matching an address to its authoring event.
    s = p["audit"][j]
    newest = p["final"].get(str(s))
    if newest is None:
        return 0
    texts = {correct(t, a).format(v=newest).lower() for t in d["slots"][s]["tell"] for a in (0, 1, 2)}
    result = [t for t in [0, 1, 2, 3, 4, 5, 7, 9] if p["prompts"][t].lower() in texts]
    assert len(result) == 1
    return result[0]


def write_addresses(d, people, keys):
    ix = torch.tensor([[locate(d, p, j) for j in range(8)] for p in people], device=keys.device)
    return keys.gather(2, ix[:, None, :, None].expand(-1, keys.shape[1], -1, keys.shape[-1]))


def read_at(state, keys):
    val = keys @ state.matrix[..., :W*L]
    rows = val.reshape(*val.shape[:-1], W, L).argmax(-1).transpose(1, 2).tolist()
    return [[[unspell(x) for x in candidates] for candidates in row] for row in rows]


def memory_rate(people, candidates):
    return pct([v in candidates[i][j] for i, p in enumerate(people)
                for j, s in enumerate(p["audit"]) if (v := p["final"].get(str(s))) is not None])


def audit(model, people, keys, init, mode):
    state = init
    hit, absent, literal, not_said, correct, intact, overwritten = ([] for _ in range(7))
    whole = [True] * len(people)
    for j in range(8):
        if mode == "separate":
            state = init
        rows = [p["prompts"][22+j] for p in people]
        at = read_at(state, keys[:, :, j:j+1])
        obs = model.step(rows, state)
        y, info = model.generate(obs)
        after = read_at(obs.state, keys[:, :, j:j+1])
        # Freezing prevents the current write as well as writing to the next step.
        if mode == "freeze":
            shape = obs.spelling.shape
            v = (obs.key @ state.matrix).squeeze(2)
            spelling, meaning, level = v.split((W * L, v.shape[-1] - W*L - 1, 1), -1)
            feedback = torch.cat((meaning, level.expand(-1, -1, 8)), -1).flatten(1).tanh()
            context = torch.cat((obs.context[:, :model.net.widths[1]], feedback), -1)
            obs = obs._replace(spelling=spelling.reshape(shape), context=context,
                               state=State(obs.state.voltage, state.matrix))
            y, info = model.generate(obs)
            after = at
        state = obs.state
        for i, (p, reply) in enumerate(zip(people, y)):
            s = str(p["audit"][j])
            v = p["final"].get(s)
            if v is None:
                right = refusal(reply)
                absent.append(right)
            else:
                intact.append(v in at[i][0])
                overwritten.append(v in at[i][0] and v not in after[i][0])
                read = v in info["read"][i]
                literal.append(read)
                right = has(reply, v)
                hit.append(right)
                not_said.append(read and not right)
                if p["first"][s] != v:
                    right = right and not has(reply, p["first"][s])
            correct.append(right)
            whole[i] &= right
    return dict(known=pct(hit), unknown=pct(absent), actual=pct(literal), missing_output=pct(not_said),
                write_address=pct(intact), obscured=pct(overwritten), answer=pct(correct), all8=sum(whole))


@torch.inference_mode()
def measure(name, device):
    d = load_json(WORK / "practice.json")
    p = load_json(WORK / "panels.json")
    seed = int(name[1])
    people = p[str(seed)]["long"]
    c = Codec(d)
    net, _ = restore(name, "mixed", c, device)
    model = Stream(net, c)
    saved = load_json(WORK / f"L1_{name}_result.json")
    result = dict(run=name, started=clock())
    state = None
    seen = []
    for t in range(22):
        turn = model.step([person["prompts"][t] for person in people], state)
        if t < 10:
            seen.append(turn.key)
        state = turn.state
        if t == 9:
            early = state
    keys = write_addresses(d, people, torch.cat(seen, 2))
    result["before"] = memory_rate(people, read_at(early, keys))
    result["after"] = memory_rate(people, read_at(state, keys))
    for variant in ("familiar", "blind"):
        rows = people if variant == "familiar" else reword(people, seed)
        measures = {mode: audit(model, rows, keys, early if mode == "early" else state, mode)
                    for mode in ("live", "early", "separate", "freeze")}
        result[variant] = measures
        for k, sk in (("known", "known"), ("unknown", "unknown"), ("actual", "literal"), ("all8", "all8")):
            assert measures["live"][k] == saved[variant][sk], (variant, k)
    result["ended"] = clock()
    result["passed"] = marks(result)
    save_json(WORK / f"LX_{name}_result.json", result)
    print(clock(), name, "readback scored", flush=True)


def marks(r):
    blind = r["blind"]
    return [r["after"] >= 90, r["after"] >= r["before"] - 5, blind["live"]["actual"] <= r["after"] - 15,
            blind["freeze"]["known"] >= blind["live"]["known"] + 10,
            blind["live"]["unknown"] <= r["familiar"]["live"]["unknown"] - 10]


def digest(export=False):
    folder = HERE / "results" / "LX"
    table = []
    for s in "123":
        for arm in "CG":
            name = f"LX_{arm}{s}_result.json"
            row = load_json((WORK if export else folder) / name)
            assert row["run"] == arm + s and row["passed"] == marks(row)
            if export:
                save_json(folder / name, row)
            table.append(row)
    lines = ["LX   percentages except all-eight counts. Each row uses 128 sessions.",
             "Address at the last statement, either bank. Pre gap and post gap.",
             "Then current query word available / available but not said, in the live streams.",
             "     before   after    familiar  silent      blind  silent    X1 X2 X3 X4 X5"]
    for r in table:
        v = [r["before"], r["after"]]
        for k in ("familiar", "blind"):
            v += [r[k]["live"]["actual"], r[k]["live"]["missing_output"]]
        lines.append(r["run"] + "".join(f"{x:9.2f}" for x in v) + "     "
                     + "  ".join("+" if b else "-" for b in marks(r)))
    for key in ("familiar", "blind"):
        lines.append(key + "   known / refused unknown / all eight of 128. Oracle controls, no deployment.")
        lines.append("      live             before gap        independent       no writes")
        for r in table:
            fields = [r[key][k] for k in ("live", "early", "separate", "freeze")]
            lines.append(r["run"] + " " + "  ".join(
                f"{x['known']:5.1f} {x['unknown']:5.1f} {x['all8']:3d}" for x in fields))
    for arm in "CG":
        status = [all(r["passed"][i] for r in table if r["run"][0] == arm) for i in range(5)]
        lines.append(arm + "  " + "   ".join(f"X{i+1} {'PASS' if b else 'FAIL'} "
                     f"({'RIGHT' if b == (i != 4) else 'WRONG'})" for i, b in enumerate(status)))
    text = "\n".join(lines) + "\n"
    if export:
        (folder / "digest.txt").write_text(text, encoding="utf-8", newline="\n")
    else:
        assert (folder / "digest.txt").read_text(encoding="utf-8") == text
    print(text)


if __name__ == "__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("runs", nargs="*")
    ap.add_argument("--export", action="store_true")
    ap.add_argument("--device", default="cpu")
    args = ap.parse_args()
    if args.runs:
        setup(args.device)
        for name in args.runs:
            measure(name, args.device)
    else:
        digest(args.export)
