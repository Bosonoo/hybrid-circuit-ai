"""PROMPTLINE. Verify each complete synthetic visit and score against the earlier Joint author."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
from promptline_mask import collect, r, setup, ARMS, BITS, pin, rows
from promptline_marks import RATINGS
from pilothouse_report import utterance, ask
import promptline_visit_counts as public
from report import output


def visit(i, a, n, data, meta, bits):
    x = r.cases.deck(i)[n]
    assert data["facts"] == pin(x) and len(data["checks"]) == 1
    tag = dict(seed=i, course="returning", arm=a, n=n, scene=x["scene"], j=x["j"])
    lines = []
    for j, ((kind, line), value, seen) in enumerate(zip(x["turns"], data["history"], data["observed"], strict=True)):
        detail = utterance(value)
        assert detail["request"] == pin(line) and seen["words"] >= 1
        target = x["endpoint"] if kind == "route" else x["location"] if kind == "place" else ""
        strict, loose = ask(target, value)
        gaps = data["checks"][0]["gap"] if kind == "route" else []
        lines.append(dict(**tag, k=j, role=kind, **detail, target=pin(target), exact=strict, short=loose,
                          panel=x["panel"], distance=x["depth"], before_story=x["first"], flip=x["invert"],
                          internal=int(bool(gaps) and min(gaps)>1.e-6), width=len(gaps), margins=pin(gaps),
                          gap=round(1.e6*min(gaps)) if gaps else 0, features=pin(seen)))
    rec = dict(**tag, study=pin(x), digest=pin(data), state=data["snapshot"], logs=pin(lines),
               **meta, **dict(zip(BITS, map(int, bits), strict=True)))
    return rec, lines


def export(h, i):
    author, arms, known, keys, rank = collect(h, i)
    answers = []
    if rank:
        digest, ratings = RATINGS[i]
        assert digest == author["cards"]
        answers = ratings.split()
        assert len(rank) == len(answers) and all(len(x) == 5 and set(x) <= {"0", "1"} for x in answers)
    records, turns = [], []
    for a in ARMS:
        for n in r.cases.optical():
            label = keys[a, n]
            index = rank.get(label, 0)
            bits = "00000" if label == "none" else answers[index-1] if index else known[label]
            rec, lines = visit(i, a, n, arms[a, n], dict(signature=label, rank=index), bits)
            records.append(rec)
            turns.extend(lines)
    author.update(ratings=pin(answers), visits=pin(records), turns=pin(turns))
    return dict(authors=[author], visits=records, turns=turns)


def report(h):
    data = {k: [] for k in public.RAW}
    for i in (1, 2, 3):
        if (h / "v2promptline29" / str(i) / "cards.jsonl").is_file():
            for k, recs in export(h, i).items():
                data[k].extend(recs)
    assert data["authors"]
    data.update(public.total(**data))
    for k, recs in data.items():
        output(f"promptline_{k}_001.csv", recs)
        assert recs == list(rows(k, "promptline")), k
    public.verify()


if __name__ == "__main__":
    setup()
    report(Path(sys.argv[1]))
