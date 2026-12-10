"""Why does PART 2 (one unbroken conversation) print only "?" for G? Compare a first turn with and without the
leading line break that every training record (and every test question) starts with."""
import sys

HERE = sys.argv[1]
sys.path.insert(0, HERE)
sys.argv = ["remember.py"]
import torch  # noqa: E402
import remember as r  # noqa: E402
import answer as an  # noqa: E402

r.set_data("converse")
net, vocab, _ = r.load("G", 1, "cpu")
gen = torch.Generator().manual_seed(5)
nl = int(vocab.encode("\n")[0])


def turn(st, q, lead):
    for c in vocab.encode(lead + "Q: " + q + "\nA:"):
        st.feed(torch.tensor([int(c)]))
    said = []
    for _ in range(80):
        ch = torch.multinomial(st.probs(), 1, generator=gen)[:, 0]
        st.feed(ch)
        if int(ch) == nl:
            break
        said.append(int(ch))
    return vocab.decode(said)


for lead in ("", "\n"):
    st = r.Stepper(net, 1, "cpu")
    print(repr(lead), "->", turn(st, "What does a cat eat?", lead))
    p = st.probs()[0]
    print("   after the answer, top next symbols:", [(vocab.decode([int(i)]), round(float(p[i]), 3)) for i in p.argsort(descending=True)[:4]])
print("answer_once:", r.answer_once(net, vocab, "cpu", "What does a cat eat?", 0.5, gen))
# the whole session as written
print("session:", r.session(net, vocab, "cpu", ["Hello!", "What does a cat eat?"], 0.5, gen))
