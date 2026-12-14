"""L1 event interface. Build a practice distribution separate from scoring."""
import json
import os
import re
import string
from collections import defaultdict
from pathlib import Path

import numpy as np
import torch

HERE = Path(__file__).resolve().parent
WORK = Path(os.environ.get("CIRCUIT_WORK", Path.home() / "Documents/data/chatgpt-v1/round2"))
if HERE in WORK.resolve().parents or WORK.resolve() == HERE:
    raise ValueError("Keep training artifacts outside the source tree")
Q, A, W = 16, 16, 16
ALPHABET = "\0" + string.ascii_letters + string.digits + "'"
L = len(ALPHABET)
assert L == 64
CODES = {c: i for i, c in enumerate(ALPHABET)}
PAD, EOS, BOS, UNK = "<pad>", "<end>", "<start>", "<other>"
TOKENIZER = re.compile(r"[A-Za-z]+(?:'[A-Za-z]+)?|[0-9]+|[^\w\s]")


def words(s):
    return TOKENIZER.findall(s)


def print_words(seq):
    return re.sub(r" ([.!?,;:)])", r"\1", " ".join(seq)).replace("( ", "(")


def save_json(path, data, compact=False):
    path.parent.mkdir(parents=True, exist_ok=True)
    tmp = path.with_suffix(".part")
    tmp.write_text(json.dumps(data, ensure_ascii=True, indent=None if compact else 2,
                              allow_nan=False, sort_keys=True) + "\n", encoding="utf-8", newline="\n")
    tmp.replace(path)


def load_json(path):
    return json.loads(path.read_text(encoding="utf-8"))


def forms(d, s):
    row = d["slots"][s]
    names = ["dog", "cat", "sister", "best friend", "teacher"]
    tells = list(row["tell"])
    asks = row["ask"] + d["extra"][s]
    if s < 5:
        n = names[s]
        tells.extend([f"I call my {n} {{v}}.", f"{{v}} is my {n}.",
                      f"My {n} goes by {{v}}.", f"The name of my {n} is {{v}}."])
        asks.extend([f"What name does my {n} go by?", f"Can you tell me the name of my {n}?",
                     f"Remind me what my {n} is called.", f"Who do I call my {n}?"])
    elif s < 7:
        n = ["colour", "food"][s - 5]
        tells.extend([f"{{v}} is my favourite {n}.", f"Of all the {n} choices I like {{v}}.",
                      f"My top {n} is {{v}}.", f"For {n} I prefer {{v}}."])
        asks.extend([f"Can you tell me my favourite {n}?", f"What is my top {n}?",
                     f"Remind me which {n} I prefer.", f"Do you know what my favourite {n} is?"])
    else:
        tells.extend(["{v} is where I live.", "My town is {v}.", "I call {v} home.", "I am from {v}."])
        asks.extend(["Can you name my town?", "Where am I from?", "Remind me where I live.",
                     "Do you know what town I call home?"])
    return tells, asks


def correct(tell, j):
    if j == 0:
        return tell
    lead = ["No, ", "Actually, ", "Sorry, ", "I meant ", "Wait, "][j - 1]
    return lead + (tell if tell.startswith(("{v}", "I ")) else tell[0].lower() + tell[1:])


def ans(d, s, ack=False):
    v = d["slots"][s]["ans"]
    return "Okay, " + v if ack else v[0].upper() + v[1:]


def spell(w):
    return [CODES.get(c, 0) for c in w[:W].ljust(W, "\0")]


def unspell(indices):
    return "".join(ALPHABET[i] for i in indices).split("\0", 1)[0]


class Codec:
    """A fixed task-independent turn and word boundary convention. No past text lives here."""
    def __init__(self, d):
        read, say = set(), set()

        def add(row, text):
            row.update(words(text.replace("{v}", "")))

        for q, a, fol in d["ordinary"]:
            add(read, q)
            if fol:
                add(read, fol[2])
            add(say, a)
        for s in range(8):
            tells, asks = forms(d, s)
            for q in tells:
                for j in range(6):
                    add(read, correct(q, j))
            for q in asks:
                add(read, q)
            add(say, ans(d, s))
            add(say, ans(d, s, True))
        add(say, d["unknown"])
        self.lex = [EOS] + sorted(say)
        self.out = {w: i for i, w in enumerate(self.lex)}
        self.inp = {w: i for i, w in enumerate([PAD, UNK, BOS, EOS] + sorted({w.lower() for w in read | say}))}
        self.pool = [PAD, EOS, BOS, UNK]
        self.raw = {w: i for i, w in enumerate(self.pool)}
        for w in sorted(say | read):
            self.add_word(w)

    def add_word(self, w):
        k = self.raw.get(w)
        if k is None:
            k = len(self.pool)
            self.pool.append(w)
            self.raw[w] = k
        return k

    def ids(self, s, reply=False, template=False, length=None):
        seq = words(s.replace("{v}", "ZZVALUEZZ")) if template else words(s)
        t = [-1 if template and w == "ZZVALUEZZ" else self.add_word(w) for w in seq]
        if reply:
            t.append(1)
        n = length or (A if reply else Q)
        if len(t) > n:
            raise ValueError(f"Turn length {len(t)} exceeds {n}")
        return t + [0] * (n - len(t))

    def points(self, offset=0):
        # 0 = padding, 1 = fallback. Character lanes are raw, not normalized.
        return np.array([[self.inp.get(w.lower(), 1) if w not in (PAD, BOS, EOS) else self.inp[w],
                          self.out.get(w, -1), *spell(w)] for w in self.pool[offset:]], dtype=np.int32)

    def lex_feedback(self):
        return [self.inp.get(w.lower(), 1) if w != EOS else 3 for w in self.lex]


class Practice:
    """Sample six-turn sessions by row index. Only user text and gold reply go to the network."""
    def __init__(self, d, codec):
        c = codec
        rows, refs, follow = [], defaultdict(lambda: defaultdict(list)), []
        for i, (q, a, fol) in enumerate(d["ordinary"]):
            rows.append(c.ids(q) + c.ids(a, True))
            if fol:
                refs[fol[0]][fol[1]].append(i)
                follow.append(c.ids(fol[2]) + c.ids(a, True))
            else:
                follow.append(rows[-1])
        alt = np.full((len(rows), 48), -1, dtype=np.int32)
        rng = np.random.default_rng(5501)
        for byp in refs.values():
            for p, ix in byp.items():
                other = [i for x, js in byp.items() if x != p for i in js]
                if other:
                    alt[ix] = rng.choice(other, size=(len(ix), 48))
        self.normal, self.follow, self.alt = np.array(rows, np.int32), np.array(follow, np.int32), alt
        v, vnew, tq, aq, reply = [], [], [], [], []
        for s in range(8):
            t, a = forms(d, s)
            tq.append([[c.ids(correct(q, j), template=True) for q in t] for j in range(6)])
            aq.append([c.ids(q) for q in a])
            reply.append([c.ids(text, True, True) for text in (ans(d, s, True), ans(d, s), d["unknown"])])
            v.append([c.add_word(w) for w in d["values"][s]])
            vnew.append([c.add_word(w.capitalize() if s in (0, 1, 2, 3, 4, 7) else w) for w in d["novel"]])
        self.nv = np.array([len(x) for x in v])
        self.v = np.array([r + [0] * (max(self.nv) - len(r)) for r in v], np.int32)
        self.fresh = np.array(vnew, np.int32)
        self.tells = np.array(tq, np.int32)
        self.asks = np.array(aq, np.int32)
        self.reply = np.array(reply, np.int32)

    def ordinary(self, rng, n):
        r = rng.integers
        idx = r(len(self.normal), size=(n, 6))
        a = r(48, size=(n, 6))
        mask = rng.random((n, 6)) < .55
        mask[:, 0] = False
        for j in range(1, 6):
            other = self.alt[idx[:, j - 1], a[:, j]]
            mask[:, j] &= other >= 0
            idx[:, j] = np.where(mask[:, j], other, idx[:, j])
        return np.where(mask[..., None], self.follow[idx], self.normal[idx])

    def facts(self, rng, n):
        # Each nonnegative entry indexes a new utterance or a question.
        # Practice schedules are not inputs. -1 inserts one unrelated full exchange.
        plans = np.array([
            [0, 4, 1, 5, 4, 7], [0, 1, 2, 4, 5, 6], [0, 1, 3, 5, 4, 7],
            [0, -1, 3, -1, 4, 7], [0, -1, 1, -1, 5, 4], [7, 0, 4, 3, 7, 4],
            [0, 1, 5, 3, 4, 5], [0, -1, -1, 4, -1, 7], [-1, 0, 1, 3, 4, 5],
            [0, 1, -1, 7, 4, 5], [0, 3, 1, 5, 4, 7], [0, 1, 2, 7, 6, 4],
        ])
        r = rng.integers
        op = plans[r(len(plans), size=n)]
        slots = rng.random((n, 8)).argsort(axis=1)[:, :4]
        sources = slots[:, [0, 1, 2, 0]]
        values = np.where(rng.random((n, 4)) < .8, self.fresh[sources, r(self.fresh.shape[1], size=(n, 4))],
                          self.v[sources, (rng.random((n, 4)) * self.nv[sources]).astype(int)])
        eq = values[:, 0] == values[:, 3]
        values[eq, 3] = np.where(values[eq, 0] == self.fresh[sources[eq, 0], 0],
                                 self.fresh[sources[eq, 0], 1], self.fresh[sources[eq, 0], 0])
        k = np.where(op == 3, 0, op % 4)
        batch = np.arange(n)[:, None]
        s = slots[batch, k]
        after = (op == 3).cumsum(1) > 0
        val = values[batch, np.where(after & (k == 0), 3, k)]
        tell = self.tells[s, np.where(op == 3, r(1, 6, size=s.shape), 0), r(self.tells.shape[2], size=s.shape)]
        ask = self.asks[s, r(self.asks.shape[1], size=s.shape)]
        questions = np.where((op < 4)[..., None], tell, ask)
        answers = self.reply[s, np.where(op == 7, 2, (op >= 4).astype(int))]
        rows = np.concatenate((questions, answers), axis=2)
        rows = np.where(rows == -1, val[..., None], rows)
        return np.where((op == -1)[..., None], self.normal[r(len(self.normal), size=s.shape)], rows)

    def batch(self, seed, update):
        rng = np.random.default_rng(980712 + seed * 100000 + update)
        if update < 2400:
            return self.ordinary(rng, 48)
        return np.concatenate((self.ordinary(rng, 24), self.facts(rng, 24)), 0)
