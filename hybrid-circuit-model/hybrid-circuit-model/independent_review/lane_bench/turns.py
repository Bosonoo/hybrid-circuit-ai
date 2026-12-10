"""Practice in turns (10 Dec, night): the conversation text (converse.py) read as runs of one to three turns, with a
pause between turns, so a network practises answering with earlier turns still in its state. Half of the later
turns are follow-ups: the same subject as the turn before, asked another of its kind's questions with "it" or
"they" in place of the subject ("Where does it live?"), answered with the teacher's answer to the full question
("A cat lives in a house."). To answer those, the subject must be carried from the turn before.

Only training records are used; no test question and no held-out subject enters (converse.questions() is the
practice list, and the records come from the training part of the text)."""
import numpy as np

import answer_analysis as aa

# the follow-up form of each kind's questions, in an.CATS order (nature has none: its questions are not all
# about one thing that "it" can stand for)
FOLLOW = {
    "animal": ["What does it eat?", "Where does it live?", "What sound does it make?", "Can it swim?",
               "What color is it?", "How big is it?", "Tell me more about them.", "Is it a good pet?",
               "How many legs does it have?"],
    "plant food": ["What color is it?", "Is it good for you?", "How does it taste?", "Where do they grow?",
                   "What can you make with them?", "Do you like them?", "Tell me more about them.",
                   "Is it a fruit or a vegetable?", "How big is it?"],
    "made food": ["How is it made?", "What is it made from?", "Is it good for you?", "What does it taste like?",
                  "Where does it come from?", "Do you like it?", "Tell me more about it."],
    "thing": ["What is it for?", "What is it made of?", "How do you use it?", "Where do you keep it?",
              "What color is it?", "Tell me more about them.", "Who uses it?", "Is it heavy?"],
    "place": ["What do people do there?", "Who works there?", "What can you see there?", "Why do people go there?",
              "What sounds can you hear there?", "Tell me more about it."],
    "job": ["What do they do?", "Where do they work?", "What do they wear?", "What tools do they use?",
            "How do you become one?", "Why do we need them?", "Tell me more about them."],
}
MAX_TURNS = 3
FOLLOW_SHARE = 0.5
MAX_HEARD = 256          # characters heard in one run: the stepping notebook's ring holds 256 notes
GROUP = 20               # batches made together and sorted by length (less padding)


def follow_q(meta):
    return FOLLOW[meta["cat"]][meta["pattern"]]


class Turns:
    def __init__(self, train_text, vocab, cut, sil_max, sil, max_turns=MAX_TURNS, max_heard=MAX_HEARD):
        """max_turns, max_heard: 3 and 256 for "turns" (10 Dec); longer runs for "turns12" (11 Dec, 2:30 am), where
        the copy path still reads only the last 256 heard characters (remember.GRUNet.seq_copy's window)."""
        import converse as cv
        self.max_turns, self.max_heard = max_turns, max_heard
        practice = cv.questions()[0]
        meta = {q["q"]: q for q in practice}
        self.recs = [(m.group(1), m.group(2), meta.get(m.group(1))) for m in aa.REC.finditer(train_text)]
        self.by_sp = {}                                   # (cat, subject) -> {pattern: [record index]}
        for i, (_, _, mt) in enumerate(self.recs):
            if mt and mt["cat"] in FOLLOW:
                self.by_sp.setdefault((mt["cat"], mt["subject"]), {}).setdefault(mt["pattern"], []).append(i)
        self.vocab, self.cut, self.sil_max, self.sil = vocab, cut, sil_max, sil
        self._g, self._seqs = None, None

    def encode(self, s):
        return [int(c) for c in self.vocab.encode(s)]

    def one(self, rng, n_turns=None):
        """One run: "\\n", then turns "Q: ...\\n" [silence] "A: ...\\n\\n", a silence of 1..sil_max between turns.
        Returns (symbols with self.sil for silence, list of (question, answer, follow-up?))."""
        n = int(rng.integers(1, self.max_turns + 1)) if n_turns is None else n_turns
        out, heard, said = self.encode("\n"), 1, []
        prev = None
        for t in range(n):
            last = t == n - 1
            q = a = None
            fol = False
            if prev is not None and prev[2] and prev[2]["cat"] in FOLLOW and rng.random() < FOLLOW_SHARE:
                pats = {p: ix for p, ix in self.by_sp[(prev[2]["cat"], prev[2]["subject"])].items()
                        if p != prev[2]["pattern"]}
                if pats:
                    p = sorted(pats)[int(rng.integers(len(pats)))]
                    qq, aa_, mt = self.recs[pats[p][int(rng.integers(len(pats[p])))]]
                    q, a, fol, cur = follow_q(mt), aa_, True, (qq, aa_, mt)
            if q is None:
                for _ in range(50):                       # a turn that fits (only the last may be cut)
                    cur = self.recs[int(rng.integers(len(self.recs)))]
                    q, a = cur[0], cur[1]
                    if last or len(f"Q: {q}\nA: {a}\n\n") <= self.cut:
                        break
            rec = f"Q: {q}\nA: {a}\n\n"
            if not last and len(rec) > self.cut:
                break
            rec = rec[:self.cut]
            if heard + len(rec) > self.max_heard:
                break
            qline = rec.index("\n") + 1
            if t > 0:
                out += [self.sil] * int(rng.integers(1, self.sil_max + 1))
            out += self.encode(rec[:qline])
            if rng.random() < 0.5:
                out += [self.sil] * int(rng.integers(1, self.sil_max + 1))
            out += self.encode(rec[qline:])
            heard += len(rec)
            said.append((q, a, fol))
            prev = cur
        return np.array(out, dtype=np.int64), said

    def batch(self, seed, u, batch):
        """The runs of update u: GROUP batches are made together from one random stream, sorted by length, and taken
        in a shuffled order."""
        g, i = divmod(u, GROUP)
        if self._g != g:
            rng = np.random.default_rng(seed * 7919 + g)
            seqs = [self.one(rng)[0] for _ in range(GROUP * batch)]
            seqs.sort(key=len)
            perm = rng.permutation(GROUP)
            self._seqs = [seqs[k * batch:(k + 1) * batch] for k in perm]
            self._g = g
        return self._seqs[i]
