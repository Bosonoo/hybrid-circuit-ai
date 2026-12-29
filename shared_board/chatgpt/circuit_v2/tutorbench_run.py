"""TUTORBENCH. Fork one frozen response into four retries in the existing direct-text interface."""
from pathlib import Path
from contextlib import contextmanager
from hashlib import sha256
import sys
import time

sys.path.insert(0, str(Path(__file__).absolute().parent))
import tutorbench_safety as safe
import tutorbench_cases as c
import tutorbench_teacher as teacher
import tutorbench_score as score

ORIGINAL = "c7a318f4947fb0600d273df9511a39d9d86f57041d1efd843d4e2fdd05258dae"
STUDENT = "a95681b152a8d508b02521e709ad3c72570a36eed0ceb19caf4274947110562e"
PACK = "86222c7faaebc77e8b52c357a35aad82a56c18154f37131cb7986ed80efdf4de"
RESTORE = (0, 9, 16, 25, 28, 31)


def library(h, site):
    # Check ancestors and files before the original reader touches any package.
    assert safe.safe(site).is_dir()
    assert safe.safe(site/"tokenizers").is_dir()
    sys.path.append(str(site))
    for sub in ("v2pilothouse29", "v2proscenium29"):
        for name in ("sealed.json", "desk.pt"):
            assert safe.safe(h/sub/"1"/name).is_file()
    base = h/"v2worksheet30"/"1"
    for name in ("cache.json", "balanced/answers/model.json", "balanced/fit/check.json",
                 "balanced/fit/pre.json", "balanced/fit/fit.json", "balanced/fit/step640.json",
                 "balanced/fit/step640.pt"):
        assert safe.safe(base/name).is_file()
    import pairwork_train as study
    study.setup()
    study.torch.set_num_threads(1)
    assert study.torch.get_num_threads() == 1 and str(study.torch.__version__) == "2.14.1+cpu"
    assert study.hear.lab.TOTAL == 52775357
    return study


def actor(h, study, donor=False):
    t = time.monotonic()
    if donor:
        model, source = study.w.fit.active(h, 1, "parent")
        assert source["model"] == source["original"] == ORIGINAL
    else:
        model, source = study.continuing(h, 1)
        assert source["model"] == STUDENT and source["fit"] == PACK and source["original"] == ORIGINAL
    assert not any(x.requires_grad for x in model.author.net.parameters())
    print("TUTORBENCH reader", source["model"][:12], round(time.monotonic()-t, 2), safe.mem(), flush=True)
    return model, source


@contextmanager
def direct(study, model):
    with study.torch.no_grad(), study.t.sim.model.routed(model.author.net, "slow"), \
            study.hear.cell.linked(model, "coupled"):
        def ask(prompt, state=None, limit=16):
            return study.w.free(model.author, prompt, state, limit)
        yield ask


def source():
    return dict(deck=c.inventory(), code={p.name:sha256(p.read_bytes()).hexdigest() for p in
                (Path(module.__file__) for module in (c, teacher, score, safe, sys.modules[__name__]))})


def prior(ask):
    return [ask(text, limit=(96 if tag == "story" else 32 if tag == "talk" else 16))[0]
            for tag, text, _ in c.PRIOR]


def hints(tutor, q, attempt, other):
    a = attempt["text"]
    b = other["text"]
    begin = time.monotonic()
    output = {"live": tutor.reply(q.prompt(), a), "yoked": tutor.reply(q.prompt(), b)}
    dt = time.monotonic()-begin
    raw = dict(neutral=c.NEUTRAL, fixed=q.fixed(), **output)
    values = {arm:s if arm == "neutral" or q.compatible(s) else c.NEUTRAL for arm, s in raw.items()}
    desired = dict(neutral=c.NEUTRAL, fixed=q.fixed(), live=q.example_hint(a), yoked=q.example_hint(b))
    return raw, values, desired, dt


def donor(h, d, study):
    assert safe.read(d, "teacher")["quality"]["passed"]
    assert not safe.data(d, "donor.json").exists()
    model, cfg = actor(h, study, True)
    proof = dict(**source(), student=cfg, rows=[])
    with direct(study, model) as ask:
        for q in c.deck("practice"):
            start = time.monotonic()
            record, _ = ask(q.prompt())
            assert record["before"] is None
            proof["rows"].append(record)
            if q.j % 8 == 0:
                print("TUTORBENCH donor", q.j, round(time.monotonic()-start, 3), safe.guard(d, seconds=720), flush=True)
    assert study.identity(model) == ORIGINAL
    print("TUTORBENCH donor done", safe.receipt(d, "donor", proof), flush=True)


def frozen(h, d, study):
    donor_proof = safe.read(d, "donor")
    assert donor_proof["deck"] == c.inventory() and donor_proof["student"]["model"] == ORIGINAL
    assert not safe.data(d, "frozen.json").exists()
    model, cfg = actor(h, study)
    tutor = teacher.restore(d, study.torch)
    saved = safe.read(d, "teacher")
    quality, _ = teacher.quality(tutor)
    assert quality == saved["quality"]
    proof = dict(**source(), student=cfg, tutor=saved["model"], yoke=c.digest(donor_proof), rows=[])
    elapsed = 0.
    with direct(study, model) as ask:
        proof["prior"] = prior(ask)
        for q, other, changed in zip(c.deck("practice"), donor_proof["rows"], c.deck("transfer"), strict=True):
            file = f"frozen_{q.j:02d}"
            if safe.data(d, file+".json").exists():
                old = safe.read(d, file)
                assert old["student"] == cfg and old["code"] == proof["code"] and old["tutor"] == proof["tutor"]
                assert old["yoke"] == proof["yoke"] and old["row"]["j"] == q.j
                proof["rows"].append(old["row"])
                elapsed += old["cost"]
                continue
            start = time.monotonic()
            attempt, state = ask(q.prompt())
            assert attempt["query"] == other["query"] and attempt["before"] is None
            raw, hints_given, expected, seconds = hints(tutor, q, attempt, other)
            elapsed += seconds
            branches = {}
            for arm in c.ARMS:
                hint = hints_given[arm]
                retry = c.retry(q, hint)
                second, now = ask(retry, state)
                assert second["before"] == attempt["after"] == study.fingerprint(state)
                pause, now = ask(c.QUIET, now)
                assert pause["before"] == second["after"]
                if q.j in RESTORE:
                    blob = dict(j=q.j, arm=arm, parent=cfg["model"], mark=pause["after"],
                                state=tuple(v.detach().clone().contiguous() for v in now))
                    key = f"state_{q.j:02d}_{arm}"
                    if not safe.data(d, key+".pt").exists():
                        safe.weights(d, key, blob)
                    old = safe.load(d, key)
                    assert study.fingerprint(old["state"]) == pause["after"] == old["mark"]
                later, now = ask(q.question(True), now)
                next_case, _ = ask(changed.prompt(), now)
                assert later["before"] == pause["after"] and next_case["before"] == later["after"]
                branches[arm] = dict(retry=second, pause=pause, delayed=later, changed=next_case,
                    raw_hint=raw[arm], hint=hint, desired=expected[arm], tokens=len(model.author.lex.ids(retry)))
            # The four continuations never affect a reply from reset.
            baseline, _ = ask(changed.prompt())
            assert baseline["before"] is None
            row = dict(j=q.j, first=attempt, fresh=baseline, branches=branches)
            proof["rows"].append(row)
            safe.receipt(d, file, dict(student=cfg, code=proof["code"], tutor=proof["tutor"],
                                        yoke=proof["yoke"], row=row, cost=seconds))
            if not q.j or (q.j+1) % 4 == 0:
                print("TUTORBENCH frozen", q.j+1, round(time.monotonic()-start,2),
                      round(time.monotonic()-safe.START,2), safe.guard(d, seconds=1200), flush=True)
    assert study.identity(model) == STUDENT
    proof["score"] = score.frozen(proof["rows"])
    proof["teacher_seconds"] = elapsed
    print("TUTORBENCH frozen done", safe.receipt(d, "frozen", proof), elapsed, flush=True)
    for arm in c.ARMS:
        val = proof["score"][arm]
        print(arm, [val[k]["right"] for k in ("retry", "delayed", "changed")],
              "unwanted", val["unwanted"], "rejected", val["rejected"], flush=True)
    print("TUTORBENCH contrast", proof["score"]["distinct"], flush=True)


def replay(h, d, study):
    proof = safe.read(d, "frozen")
    assert proof["deck"] == c.inventory() and score.frozen(proof["rows"]) == proof["score"]
    model, cfg = actor(h, study)
    assert cfg == proof["student"]
    count = 0
    with direct(study, model) as ask:
        for j in reversed(RESTORE):
            q, changed = c.case(j), c.case(j, "transfer")
            rec = proof["rows"][j]
            assert ask(q.prompt())[0] == rec["first"] and ask(changed.prompt())[0] == rec["fresh"]
            for arm in reversed(c.ARMS):
                blob = safe.load(d, f"state_{j:02d}_{arm}")
                old = rec["branches"][arm]
                assert blob["arm"] == arm and blob["j"] == q.j and blob["parent"] == cfg["model"]
                assert study.fingerprint(blob["state"]) == blob["mark"] == old["pause"]["after"]
                reply, now = ask(q.question(True), blob["state"])
                assert reply == old["delayed"]
                assert ask(changed.prompt(), now)[0] == old["changed"]
                count += 1
    assert study.identity(model) == STUDENT
    print("TUTORBENCH restart", count, safe.receipt(d, "replay", dict(parent=STUDENT,
            frozen=c.digest(proof), matched=count, subset=list(RESTORE), **source())), flush=True)


if __name__ == "__main__":
    home = Path(sys.argv[1])
    work = safe.start(home)
    mode = sys.argv[3]
    fn = {"donor":donor, "frozen":frozen, "replay":replay}[mode]
    fn(home, work, library(home, Path(sys.argv[2])))
