"""Does the test's left padding (short questions get many extra line breaks in front, to line up with the longest
question in the batch) change how G and H answer? Training always had exactly one line break in front.
Same questions, temperature 0.5: (a) batched as the test does it, (b) one at a time (one line break in front)."""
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
    mk = lambda B: r.Stepper(net, B, "cpu", 0.5)  # noqa: E731
    res[arm] = {}
    for sname in ("new pairing", "new subject"):
        T = [q for q in tests if q["set"] == sname]
        for how in ("batched", "one at a time"):
            gen = torch.Generator().manual_seed(9300)
            if how == "batched":
                got = r.generate(mk, vocab, [q["q"] for q in T], "cpu", gen)
            else:
                got = [r.generate(mk, vocab, [q["q"]], "cpu", gen)[0] for q in T]
            named = r.pct([an.mentions(a, q["words"]) for a, q in zip(got, T)])
            first = collections.Counter(a.split(" ")[0] for a in got).most_common(5)
            res[arm][f"{sname}, {how}"] = dict(names_subject_pct=named, real_words_pct=r.real_words_pct(got),
                                               first_words=first, examples=[dict(q=q["q"], said=a) for q, a in zip(T[:10], got[:10])])
            print(arm, sname, how, "named", named, "real words", r.real_words_pct(got), first, flush=True)
json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1)
