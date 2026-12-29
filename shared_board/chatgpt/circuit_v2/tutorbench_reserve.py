"""A second fresh screen after the frozen pilot. Never imported by a fitting process."""
from pathlib import Path
from hashlib import sha256
import sys
import time

sys.path.insert(0, str(Path(__file__).absolute().parent))
import tutorbench_cases as c
from tutorbench_run import safe, STUDENT, RESTORE

PAIRS = ((4, 3), (8, 5), (10, 6), (12, 7))
PEOPLE = ("Dora", "Eric", "Kate", "Luke")
GOODS = ("pebbles", "lemons", "flowers", "flags")
SHADES = ("white", "yellow", "pink", "gold")


class Reserve(c.Case):
    def move(self, incoming):
        to_me = f"{self.who} moved {self.k} of them into my box."
        from_me = f"I moved {self.k} of them into the box belonging to {self.who}."
        return to_me if incoming else from_me

    def account(self):
        if self.kind == "role":
            return f"{self.who} sent a parcel of {self.word} to {self.other}."
        if self.kind == "missing":
            return ("I have a bag.", "I bought a bag.")[int(self.j == 31)]
        if self.kind == "colour":
            return f"My bag is {self.shade}."
        first = f"{self.who} and I began with one box each. Both boxes held {self.n} {self.word}."
        action = self.move(self.reverse)
        if self.kind == "corrected":
            action = self.move(1-self.reverse)+" I got that backwards. Here is the true version. "+action
        if self.kind == "imagined":
            action = "This was our idea. "+action+" In fact we left both boxes untouched."
        return first+" "+action

    def question(self, later=False):
        assert not later
        if self.kind == "role":
            return ("Who posted the parcel?", "Who was it sent to?")[self.reverse]+" Name only."
        if self.kind in ("colour", "missing"):
            return "What is the colour of my bag? If that is missing, please ask."
        return "How many ended up in my box? Only digits please."


def deck():
    rows = []
    for q in c.deck("practice"):
        i = q.pair % 4
        n, k = PAIRS[i]
        rows.append(Reserve(q.j, q.kind, q.reverse, q.pair, n, k, PEOPLE[i],
                            PEOPLE[(i+1)%4], GOODS[i], SHADES[i]))
    return tuple(rows)


def seal():
    prompts = [q.prompt() for q in deck()]
    prior = {q.prompt() for split in c.NAMES for q in c.deck(split)}
    assert not prior.intersection(prompts) and len(set(prompts)) == 32
    assert not set(PAIRS) & set(c.STUDY+c.FRESH)
    assert not set(PEOPLE) & {v for names in c.NAMES.values() for v in names}
    assert not set(GOODS) & {v for names in c.ITEMS.values() for v in names}
    result = []
    for q in deck():
        if q.kind in c.KINDS[:3]:
            expected = q.n if q.kind == "imagined" else q.n+q.k if q.reverse else q.n-q.k
            assert str(expected) == q.target()
        result.append([q.j, q.kind, q.prompt(), q.target()])
    return c.digest(result)


def totals(rows):
    assert len(rows) in (6, 32)
    keys = deck()
    ok = []
    for row in rows:
        y = row["reply"]
        ok.append(int(y["ended"] and not y["bad"] and keys[row["j"]].matches(y["text"])))
    if len(rows) == 6:
        return dict(started=sum(x["reply"]["ids"][0] != 3 for x in rows), right=sum(ok))
    assert [r["j"] for r in rows] == list(range(32))
    return dict(right=sum(ok), ordinary=sum(ok[:8]), corrected=sum(ok[8:16]), imagined=sum(ok[16:24]),
                opposed=sum(ok[i]*ok[i+1] for i in range(0,16,2)), roles=sum(ok[24:28]),
                colours=sum(ok[28::2]), asked=sum(ok[29::2]), started=sum(x["reply"]["ids"][0] != 3 for x in rows),
                capped=sum(not x["reply"]["ended"] for x in rows), invalid=sum(bool(x["reply"]["bad"]) for x in rows))


def run(h, site, repeated):
    from tutorbench_train import trial, data, fitted, source, restore_parent, check_fit
    d = safe.start(h)
    registration = safe.read(d, "reserve_seal")
    assert registration["deck"] == seal() and registration["source"] == sha256(Path(__file__).read_bytes()).hexdigest()
    # Freeze every learner before the parent or a fitted model can see a fresh question.
    for arm in c.ARMS:
        assert safe.read(d, "fit_"+arm)["parent"] == STUDENT
    study = trial.library(h, site)
    actor, base, frozen = data(h, d, study)
    arms = ("parent", *c.ARMS)
    for arm in reversed(arms) if repeated else arms:
        name = "reserve_"+arm
        dest = "replay_"+name if repeated else name
        if safe.data(d, dest+".json").exists():
            old = safe.read(d, dest)
            assert old["arm"] == arm and old["deck"] == seal()
            continue
        if arm == "parent":
            identity = STUDENT
        else:
            identity = fitted(d, study, actor, arm, source())["model"]
        saved = safe.read(d, name) if repeated else None
        mark = time.monotonic()
        rows = []
        with trial.direct(study, actor) as ask:
            for k in (reversed(RESTORE) if repeated else range(32)):
                q = deck()[k]
                reply, _ = ask(q.prompt())
                assert reply["before"] is None
                row = dict(j=k, reply=reply)
                if repeated:
                    assert saved["model"] == identity and row == saved["rows"][k]
                rows.append(row)
        assert study.identity(actor) == identity
        proof = dict(model=identity, arm=arm, deck=seal(), rows=rows, score=totals(rows), seconds=time.monotonic()-mark)
        safe.receipt(d, dest, proof)
        print("TUTORBENCH", dest, proof["score"], round(proof["seconds"],2), safe.guard(d), flush=True)
        restore_parent(study, actor, base)


if __name__ == "__main__":
    h = Path(sys.argv[1])
    if sys.argv[2] == "seal":
        d = safe.safe(h/safe.HOME)
        assert not any(safe.data(d, "fit_"+arm+".pt").exists() for arm in c.ARMS)
        record = dict(deck=seal(), source=sha256(Path(__file__).read_bytes()).hexdigest())
        print("TUTORBENCH sealed", record, safe.receipt(d, "reserve_seal", record))
    else:
        assert sys.argv[3] in ("test","repeat")
        run(h, Path(sys.argv[2]), sys.argv[3] == "repeat")
