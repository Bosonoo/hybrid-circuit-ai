"""Extra measure (not a pass mark; M2 is fixed at temperature 0.5): how often G and H name the subject when every
character is the most likely one (temperature 0.02), against temperature 0.5. Also: what the answers open with."""
import collections
import json
import sys

HERE = sys.argv[1]
OUT = sys.argv[2]
arms = sys.argv[3].split(",")
sys.path.insert(0, HERE)
sys.argv = ["remember.py"]
import torch  # noqa: E402
import remember as r  # noqa: E402
import answer as an  # noqa: E402

r.set_data("converse")
tests = json.loads(r.TESTSET.read_text(encoding="utf-8"))
res = {}
for arm in arms:
    net, vocab, _ = r.load(arm, 1, "cpu")
    res[arm] = {}
    for temp in (0.02, 0.5):
        mk = lambda B: r.Stepper(net, B, "cpu", temp)  # noqa: E731
        gen = torch.Generator().manual_seed(9100)
        for sname in ("new pairing", "new subject"):
            T = [q for q in tests if q["set"] == sname]
            got = r.generate(mk, vocab, [q["q"] for q in T], "cpu", gen)
            first = collections.Counter(a.split(" ")[0] for a in got).most_common(6)
            teacher_first = collections.Counter(q["answer"].split(" ")[0] for q in T).most_common(6)
            res[arm][f"{sname} @ {temp}"] = dict(
                names_subject_pct=r.pct([an.mentions(a, q["words"]) for a, q in zip(got, T)]),
                real_words_pct=r.real_words_pct(got), first_words=first, teacher_first_words=teacher_first,
                examples=[dict(q=q["q"], said=a) for q, a in zip(T[:8], got[:8])])
            print(arm, sname, temp, {k: v for k, v in res[arm][f"{sname} @ {temp}"].items() if k != "examples"},
                  flush=True)
json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1)
