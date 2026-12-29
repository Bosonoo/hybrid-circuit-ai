"""TUTORBENCH four matched, reversible final-layer continuations. Direct text only."""
from pathlib import Path
from hashlib import sha256
import sys
import time

sys.path.insert(0, str(Path(__file__).absolute().parent))
import tutorbench_run as trial
import tutorbench_teach as teach
from tutorbench_run import safe, score, c, STUDENT, RESTORE


def course(proof):
    # Neither transfer questions nor their answers cross into the learner.
    out = []
    for q, row in zip(c.deck("practice"), proof["rows"], strict=True):
        assert q.j == row["j"]
        out.append(dict(j=q.j, first={k:row["first"][k] for k in ("ids", "attempt", "ended")},
                        hints={a:row["branches"][a]["hint"] for a in c.ARMS},
                        retry_start={a:row["branches"][a]["retry"]["attempt"][0] for a in c.ARMS}))
    return out


def source():
    return {p.name:sha256(p.read_bytes()).hexdigest() for p in (Path(__file__), Path(teach.__file__),
            Path(trial.__file__), Path(c.__file__), Path(score.__file__))}


def data(h, d, study):
    fixed = safe.read(d, "frozen")
    assert safe.read(d, "replay")["frozen"] == c.digest(fixed)
    assert fixed["deck"] == c.inventory() and fixed["score"] == score.frozen(fixed["rows"])
    pupil, cfg = trial.actor(h, study)
    assert cfg == fixed["student"] and cfg["model"] == STUDENT
    original = pupil.author.net.writer.base.layers[-1]
    weights = {name:v.detach().clone() for name, v in original.state_dict().items()}
    return pupil, weights, fixed


def restore_parent(study, actor, base):
    layer = actor.author.net.writer.base.layers[-1]
    layer.load_state_dict(base, strict=True)
    assert study.identity(actor) == STUDENT


def check_fit(study, actor):
    assert sum(v.numel() for v in actor.author.net.parameters()) == study.WORDS
    assert not any(v.requires_grad for v in actor.author.net.parameters())
    current = study.identity(actor)
    assert current != STUDENT
    return current


def fitted(d, study, actor, arm, signature):
    result = safe.read(d, "fit_"+arm)
    assert result["source"] == signature and result["parent"] == STUDENT
    assert result["arm"] == arm and len(result["steps"]) == teach.STEPS
    assert study.identity(actor) == STUDENT
    offset = safe.load(d, "fit_"+arm)
    params = teach.attach(actor.author.net, study.torch)
    params.load_state_dict(offset, strict=True)
    assert study.fingerprint(params.state_dict()) == result["steps"][-1]["delta"]
    teach.fold(actor.author.net, study.torch)
    assert check_fit(study, actor) == result["model"]
    return result


def train(d, study, actor, base, fixed):
    practice = course(fixed)
    data_hash = c.digest(practice)
    signature = source()
    targets = None
    for arm in c.ARMS:
        if safe.data(d, "fit_"+arm+".json").exists():
            receipt = fitted(d, study, actor, arm, signature)
            assert receipt["practice"] == data_hash
        else:
            assert study.identity(actor) == STUDENT
            start = time.monotonic()
            offset, tape = teach.fit(study, actor.author, arm, practice, lambda:safe.guard(d))
            model_id = check_fit(study, actor)
            receipt = dict(parent=STUDENT, model=model_id, parameters=52775357, arm=arm, rank=teach.RANK,
                adjusted=teach.SIZE, source=signature, steps=tape, practice=data_hash, seconds=time.monotonic()-start)
            safe.weights(d, "fit_"+arm, offset)
            safe.receipt(d, "fit_"+arm, receipt)
        keys = tuple((s["target_hash"], s["targets"], s["anchors"], s["ticks"], s["ignored"])
                     for s in receipt["steps"])
        if targets is None:
            targets = keys
        assert targets == keys and len(keys) == 16 and keys[:8] == keys[8:]
        assert sum(s["ticks"] for s in receipt["steps"]) == teach.STEPS*teach.N*teach.WIDTH
        print("TUTORBENCH fitted", arm, receipt["model"][:12], round(receipt["seconds"], 3),
              round(receipt["steps"][0]["loss"], 4), round(receipt["steps"][-1]["loss"], 4),
              safe.guard(d), flush=True)
        restore_parent(study, actor, base)
    print("TUTORBENCH matched", sum(s[1] for s in targets), sum(s[2] for s in targets),
          sum(s[3] for s in targets), sum(s[4] for s in targets), flush=True)


def unaided(ask, q):
    first, state = ask(q.prompt())
    pause, state = ask(c.QUIET, state)
    delayed, state = ask(q.question(True), state)
    assert first["before"] is None and first["after"] == pause["before"] and pause["after"] == delayed["before"]
    return dict(j=q.j, fresh=first, pause=pause, delayed=delayed)


def summarize(proof, fixed):
    rows = proof["rows"]
    after, before = [r["fresh"] for r in rows], [r["fresh"] for r in fixed["rows"]]
    delayed = [r["delayed"] for r in rows]
    return dict(first=score.summary(after, "transfer"), changed=score.delta(before, after, "transfer"),
        delayed=score.summary(delayed, "transfer"), prior=score.old(proof["prior"]),
        unwanted=sum(1-score.silent(r["pause"]) for r in rows),
        silent_invalid=sum(r["pause"]["bad"] > 0 for r in rows))


def evaluate(d, study, actor, base, fixed, repeated):
    signature = source()
    for arm in (reversed(c.ARMS) if repeated else c.ARMS):
        check = "updated_"+arm
        destination = ("repeat_" if repeated else "updated_")+arm
        fit = fitted(d, study, actor, arm, signature)
        if safe.data(d, destination+".json").exists():
            prior = safe.read(d, destination)
            assert prior["model"] == fit["model"] and prior["arm"] == arm
            restore_parent(study, actor, base)
            continue
        record = dict(arm=arm, model=fit["model"], source=signature, rows=[], fit=c.digest(fit))
        if repeated:
            earlier = safe.read(d, check)
            assert earlier["score"] == summarize(earlier, fixed) and earlier["fit"] == c.digest(fit)
        begin = time.monotonic()
        with trial.direct(study, actor) as ask:
            for idx in (reversed(RESTORE) if repeated else range(32)):
                name = "visit_"+arm+"_"+str(idx)
                if not repeated and safe.data(d, name+".json").exists():
                    old = safe.read(d, name)
                    assert old["model"] == fit["model"] and old["fit"] == record["fit"]
                    row = old["row"]
                else:
                    q = c.case(idx, "transfer")
                    row = unaided(ask, q)
                    if repeated:
                        assert row == earlier["rows"][idx]
                    else:
                        safe.receipt(d, name, dict(model=fit["model"], fit=record["fit"], row=row))
                assert row["j"] == idx
                record["rows"].append(row)
                if not repeated and (idx+1)%8 == 0:
                    print("TUTORBENCH transfer", arm, idx+1, round(time.monotonic()-begin, 2),
                          safe.guard(d), flush=True)
            if not repeated:
                record["prior"] = trial.prior(ask)
                record["score"] = summarize(record, fixed)
        assert check_fit(study, actor) == fit["model"]
        record["seconds"] = time.monotonic()-begin
        safe.receipt(d, destination, record)
        print("TUTORBENCH", destination, len(record["rows"]), round(record["seconds"], 2),
              record.get("score", "replayed"), safe.guard(d), flush=True)
        restore_parent(study, actor, base)


if __name__ == "__main__":
    h = Path(sys.argv[1])
    d = safe.start(h)
    task = sys.argv[3]
    assert task in ("train", "test", "repeat")
    study = trial.library(h, Path(sys.argv[2]))
    actor, base, fixed = data(h, d, study)
    if task == "train":
        train(d, study, actor, base, fixed)
    else:
        evaluate(d, study, actor, base, fixed, task == "repeat")
