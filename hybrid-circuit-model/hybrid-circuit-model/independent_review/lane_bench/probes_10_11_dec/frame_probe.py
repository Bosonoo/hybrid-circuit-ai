"""Extra measure (not a pass mark): give the network the teacher's own answer up to the subject word ("A ",
"Yes, an "), then let it go on (temperature 0.5): does the next word name the subject? Separates "cannot fill the
subject in" from "opens the answer the wrong way"."""
import json
import re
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


def frame(q):
    """The teacher's answer up to its first mention of the subject, or None."""
    m = re.search(r"\b(" + "|".join(re.escape(w) for w in q["words"]) + r")\b", q["answer"].lower())
    return q["answer"][:m.start()] if m and q["words"] else None


for arm in arms:
    net, vocab, _ = r.load(arm, 1, "cpu")
    res[arm] = {}
    for sname in ("new pairing", "new subject"):
        T = [q for q in tests if q["set"] == sname and frame(q) is not None and len(frame(q)) <= 30]
        gen = torch.Generator().manual_seed(9200)
        got = []
        nl = int(vocab.encode("\n")[0])
        for q in T:                                   # one at a time: no padding inside the answer
            st = r.Stepper(net, 1, "cpu", 0.5)
            r.feed_question(st, vocab, [q["q"]], "cpu", 0)
            f = " " + frame(q)
            for c in vocab.encode(f):
                st.feed(torch.tensor([int(c)]))
            said = []
            for j in range(24):
                ch = torch.multinomial(st.probs(), 1, generator=gen)[:, 0]
                if int(ch) == nl:
                    break
                said.append(int(ch))
                st.feed(ch)
            got.append(f.strip() + " ~ " + vocab.decode(said))
        named = [an.mentions(g.split(" ~ ")[1].split(" ")[0] if g.split(" ~ ")[1] else "", q["words"]) for g, q in zip(got, T)]
        res[arm][sname] = dict(n=len(T), next_word_is_subject_pct=r.pct(named), examples=got[:12])
        print(arm, sname, len(T), "next word is the subject:", r.pct(named), "%", flush=True)
        for g in got[:6]:
            print("    ", g, flush=True)
json.dump(res, open(OUT, "w", encoding="utf-8"), indent=1)
