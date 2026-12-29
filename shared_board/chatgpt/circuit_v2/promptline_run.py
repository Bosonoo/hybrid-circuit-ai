"""PROMPTLINE. Frozen intervention with a shared past, then visits from power on."""
from pathlib import Path
import sys
import time

sys.path.insert(0, str(Path(__file__).resolve().parent))
import callboard_run as history
import duologue_run as training
import promptline_cell as live
from callboard_run import earlier, lab, r, panel, v, load, identity, fingerprint, pin, sha, torch, setup, save
from promptline_cell import ARMS

COURSE = "returning"
PHASES = ("exam", "repeat", "visits", "again")


def folder(h, i):
    assert i in (1, 2, 3) and h.resolve() == h and h.is_dir()
    d = h / "v2promptline29" / str(i)
    assert d.resolve() == d and not any((b / ".git").exists() for b in (d, *d.parents))
    d.mkdir(exist_ok=True, parents=True)
    return d


def code():
    return dict(exam=sha(Path(__file__)), cell=sha(Path(live.__file__)),
                source=sha(Path(history.__file__)), reader=pin(training.code()),
                voltage=sha(Path(r.cell.__file__)), stage=sha(Path(r.__file__)))


def assemble(h, i):
    study = history.verified(h, i, COURSE)
    ref = study["proof"]
    doc = ref["cfg"]
    actor, pack = load(h, i, COURSE, "joint")
    assert doc["package"] == pack["sha"] and identity(actor) == doc["actor"]
    assert torch.__version__ == doc["engine"] and doc["lines"] == pin(panel(i))
    p = v.basis()
    assert p.shape == (640, 96) and fingerprint(p) == doc["basis"]
    baseline = training.read(training.place(h, i) / "material.json")["cfg"]
    assert baseline["basis"] == doc["basis"]
    cfg = dict(seed=i, shots=study["digest"], package=doc["package"], writer=doc["actor"],
               code=code(), basis=doc["basis"], count=7047, fixed=p.numel(), engine=doc["engine"])
    heads = {}
    for name in ARMS:
        head, trial = training.reader(h, i, name)
        assert not head.training and all(not x.requires_grad for x in head.parameters())
        assert sum(x.numel() for x in head.parameters()) == cfg["count"]
        params = trial["cfg"]
        assert trial["replay"] == 10 and params["steps"] == 4096
        if heads:
            assert common == {k: y for k, y in params.items() if k != "arm"}
            assert order == [(x["batch"], x["mirror"]) for x in trial["rows"]]
        else:
            common = {k: y for k, y in params.items() if k != "arm"}
            order = [(x["batch"], x["mirror"]) for x in trial["rows"]]
        heads[name] = head
        cfg[name] = dict(source=pin(trial), values=fingerprint(head.state_dict()))
    cfg["matched"] = pin((common, order))
    return actor, heads, p, cfg, ref


def pristine(actor, heads, p, cfg):
    assert identity(actor) == cfg["writer"] and fingerprint(p) == cfg["basis"]
    for a, m in heads.items():
        assert fingerprint(m.state_dict()) == cfg[a]["values"]


def prior(h, i, j, ref):
    old = history.branches(h, i, COURSE, j, ref)
    t = lab.verified(r.folder(h, i) / f"{COURSE}_state{j}.pt", old["mark"], 2**20)
    assert fingerprint(t) == old["start"] == old["intro"]["reply"]["state"]
    return old, t


def check(h, i, actor, models, p, ref):
    old, t = prior(h, i, 0, ref)
    author = actor.author
    direct = earlier.runline
    intro = r.cases.deck(i)[0]["turns"][0][1]
    original, initial, _ = direct(author, intro, None)
    assert original == old["intro"] and fingerprint(initial) == old["start"]
    q = panel(i)[2][0][0]
    neutral, tail, _, contact = live.say(author, author.command, p, q, t, neutral=True)
    before = old["branches"][8]
    assert neutral == before["reply"]
    assert all(contact[k] == before[k] for k in ("volts", "signals"))
    first, state, _, _ = live.say(author, author.command, p, intro, None, neutral=True)
    assert first == original and fingerprint(state) == old["start"]
    independent = {}
    for name, net in models.items():
        a, b, _, x = live.say(author, net, p, q, t)
        assert x == contact and a["before"] == old["start"]
        y, z, _, delta = live.say(author, net, p, q, earlier.frozen(t))
        assert y == a and x == delta and fingerprint(b) == fingerprint(z)
        independent[name] = pin((a, x))
    again, clean, _ = direct(author, q, earlier.frozen(t))
    assert neutral == again and fingerprint(tail) == fingerprint(clean)
    assert fingerprint(t) == old["start"]
    return dict(neutral=pin(neutral), initial=pin(first), contact=contact, checks=independent)


def branch(h, i, j, actor, reader, p, ref, rev):
    before, t = prior(h, i, j, ref)
    replies = {}
    for k in v.order(range(12), rev):
        f, n = divmod(k, 4)
        question = panel(i)[f][j][n]
        out, state, _, evidence = live.say(actor.author, reader, p, question, earlier.frozen(t))
        # Labels and the control's reply are only examined after the response ends.
        base = before["branches"][k]
        assert out["query"] == pin(question) == base["reply"]["query"]
        assert all(evidence[x] == base[x] for x in ("volts", "signals"))
        assert out["before"] == fingerprint(t) == before["start"]
        assert out["bank"] == base["reply"]["bank"]
        assert out["reply"]["state"] == fingerprint(state)
        replies[k] = dict(answer=out, evidence=evidence)
    return dict(account=j, common=before["start"], source=pin(before),
                replies=[replies[q] for q in range(12)])


def visit(d, i, n, actor, head, p, arm, receipt):
    task = r.cases.deck(i)[n]
    state = None
    sequence = []
    observations = []
    marks = []
    for j, (kind, text) in enumerate(task["turns"]):
        if j + 1 == len(task["turns"]):
            assert kind == "place" and state is not None
            digest, restored = lab.restore(d / f"{arm}_{n}.pt", state, receipt)
            if receipt is not None:
                state = restored
        y, state, scores, observation = live.say(actor.author, head, p, text, state)
        sequence.append(y)
        observations.append(observation)
        if kind == "route":
            marks.append(earlier.examiner(actor.author, scores, task["endpoint"]))
    assert len(marks) == 1 and sequence[0]["before"] is None
    assert all(b["before"] == a["reply"]["state"] for a, b in zip(sequence, sequence[1:]))
    return dict(n=n, facts=pin(task), history=sequence, checks=marks, observed=observations,
                snapshot=digest)


def path(d, a, j, phase):
    assert phase in PHASES and a in ARMS
    target = d / f"{phase}_{a}_{j}.json"
    assert target == target.resolve()
    return target


def run_group(h, i, d, phase, actor, heads, p, cfg, ref):
    full = phase in PHASES[2:]
    rev = phase in PHASES[1::2]
    ids = r.cases.optical() if full else list(range(24))
    label = "visits" if full else "exam"
    items = {}
    for arm in v.order(ARMS, rev):
        built = {}
        for group in v.order(range(len(ids) // 6), rev):
            since = time.monotonic()
            spent = 0
            for j in v.order(ids[6*group:6*group+6], rev):
                r.cost(d, since)
                dest = path(d, arm, j, phase)
                original = lab.sealed(path(d, arm, j, label))["proof"] if rev else None
                if not dest.exists():
                    start = time.monotonic()
                    if full:
                        stamp = original["data"]["snapshot"] if rev else None
                        x = visit(d, i, j, actor, heads[arm], p, arm, stamp)
                    else:
                        x = branch(h, i, j, actor, heads[arm], p, ref, rev)
                    proof = dict(arm=arm, index=j, cfg=pin(cfg), data=x)
                    if rev:
                        assert proof == original
                    save(dest, dict(proof=proof, digest=pin(proof), ms=round((time.monotonic()-start)*1000)))
                record = lab.sealed(dest)
                x = record["proof"]
                assert x["cfg"] == pin(cfg) and x["arm"] == arm and x["index"] == j
                if rev:
                    assert x == original
                if full:
                    assert sha(d / f"{arm}_{j}.pt") == x["data"]["snapshot"]
                built[j] = record["digest"]
                spent += record["ms"]
                r.cost(d, since)
                assert spent < 3600000
                print("PROMPTLINE", phase, i, arm, j, spent, flush=True)
        items[arm] = [built[j] for j in ids]
    return dict(cfg=cfg, items=items, ids=ids)


@torch.no_grad()
def run(h, i, phase):
    assert phase in ("check", *PHASES)
    d = folder(h, i)
    actor, heads, p, cfg, ref = assemble(h, i)
    with lab.sim.model.routed(actor.author.net, "slow"):
        if phase == "check":
            proof = dict(cfg=cfg, fixture=check(h, i, actor, heads, p, ref))
        else:
            assert lab.sealed(d / "check.json")["proof"]["cfg"] == cfg
            proof = run_group(h, i, d, phase, actor, heads, p, cfg, ref)
    pristine(actor, heads, p, cfg)
    assert code() == cfg["code"]
    output = d / f"{phase}.json"
    if not output.exists():
        save(output, dict(proof=proof, digest=pin(proof)))
    assert lab.sealed(output)["proof"] == proof
    if phase in PHASES[1::2]:
        assert lab.sealed(d / (PHASES[PHASES.index(phase)-1]+".json"))["proof"] == proof
    print("PROMPTLINE", phase, i, pin(proof), flush=True)


if __name__ == "__main__":
    setup()
    for seed in sys.argv[3:]:
        run(Path(sys.argv[1]), int(seed), sys.argv[2])
