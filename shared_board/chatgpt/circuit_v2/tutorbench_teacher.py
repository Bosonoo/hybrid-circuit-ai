"""Ordinary causal Transformer for a restricted synthetic hint language. CPU only."""
from pathlib import Path
from hashlib import sha256
import math
import random
import re
import sys
import time

sys.path.insert(0, str(Path(__file__).absolute().parent))
import tutorbench_safety as safe
import tutorbench_cases as cards

WIDTH = 48
HEADS = 4
LENGTH = 80
STEPS = 1200
BATCH = 24
MAX_REPLY = 8
PAD, GUIDE, PUPIL, COACH, EOS, UK = range(6)


def split(s):
    return re.findall(r"[a-z]+|[0-9]+|[^\sa-z0-9]", s.lower())


def alphabet():
    stream = cards.lesson_stream()
    words = {w for _ in range(2048) for text in next(stream) for w in split(text)}
    # Fit the dictionary on synthetic lessons alone. Rare person/item words share
    # the ordinary unknown embedding, including unseen names at inference.
    words.difference_update(n.lower() for n in cards.NAMES["teacher"] + cards.ITEMS["teacher"])
    return ["<pad>", "<question>", "<attempt>", "<hint>", "<end>", "<unknown>"] + sorted(words)


class Text:
    def __init__(self, vocab):
        self.vocab = vocab
        self.table = {w:i for i, w in enumerate(vocab)}

    def encode(self, text):
        return [self.table.get(w, UK) for w in split(text)]

    def prefix(self, message, answer):
        before = [GUIDE, *self.encode(message), PUPIL]
        observed = self.encode(answer)
        assert len(before) < LENGTH-MAX_REPLY-1
        return [*before, *observed[:LENGTH-MAX_REPLY-1-len(before)], COACH]

    def example(self, message, answer, hint):
        pre = self.prefix(message, answer)
        out = [*self.encode(hint), EOS]
        assert UK not in out and len(out) <= MAX_REPLY
        return pre+out[:-1], [-100]*(len(pre)-1)+out

    def decode(self, tokens):
        words = " ".join(self.vocab[x] for x in tokens)
        return re.sub(r" ([.!?])", r"\1", words).capitalize()


def network(n, torch):
    nn, F = torch.nn, torch.nn.functional

    class Layer(nn.Module):
        def __init__(self):
            super().__init__()
            self.norm = nn.LayerNorm(WIDTH)
            self.qkv = nn.Linear(WIDTH, WIDTH*3)
            self.out = nn.Linear(WIDTH, WIDTH)
            self.feed = nn.Sequential(nn.LayerNorm(WIDTH), nn.Linear(WIDTH, 96),
                                      nn.GELU(), nn.Linear(96, WIDTH))

        def forward(self, h):
            b, t, _ = h.shape
            q, k, v = self.qkv(self.norm(h)).reshape(b, t, 3, HEADS, WIDTH//HEADS).transpose(1, 3).unbind(2)
            attn = F.scaled_dot_product_attention(q, k, v, is_causal=True)
            h = h + self.out(attn.transpose(1, 2).reshape(b, t, WIDTH))
            return h + self.feed(h)

    class Decoder(nn.Module):
        def __init__(self):
            super().__init__()
            self.lex = nn.Embedding(n, WIDTH)
            self.pos = nn.Embedding(LENGTH, WIDTH)
            self.body = nn.Sequential(Layer(), Layer(), nn.LayerNorm(WIDTH), nn.Linear(WIDTH, n))

        def forward(self, x):
            t = x.shape[1]
            return self.body(self.lex(x) + self.pos(torch.arange(t))[None])

    return Decoder()


def batch(text, stream, torch):
    rows = [text.example(*next(stream)) for _ in range(BATCH)]
    n = max(len(x) for x, _ in rows)
    return (torch.tensor([x+[PAD]*(n-len(x)) for x, _ in rows]),
            torch.tensor([y+[-100]*(n-len(y)) for _, y in rows]))


def proof(model):
    h = sha256()
    for name, value in model.state_dict().items():
        h.update(name.encode())
        h.update(value.detach().contiguous().numpy().tobytes())
    return h.hexdigest()


class Tutor:
    def __init__(self, text, model, torch):
        self.text, self.model, self.torch = text, model.eval(), torch

    def reply(self, message, answer):
        # Only the visible task and unedited free answer cross this boundary.
        ids = self.text.prefix(message, answer)
        generated = []
        with self.torch.no_grad():
            for _ in range(MAX_REPLY):
                x = self.torch.tensor([ids+generated])
                word = int(self.model(x)[0, -1].argmax())
                if word == EOS:
                    return self.text.decode(generated)
                generated.append(word)
        return "<cap>"


def quality(tutor):
    rows = cards.audit()
    output = []
    start = time.monotonic()
    for q, observed, ideal in rows:
        hint = tutor.reply(q.prompt(), observed)
        output.append([q.j, observed, ideal, hint, int(hint == ideal), int(q.compatible(hint))])
    sec = time.monotonic()-start
    twins = [(a, b) for i, a in enumerate(output) for b in output[i+1:] if a[0] == b[0] and a[2] != b[2]]
    correct = sum(a[4] for a in output)
    compatible = sum(a[5] for a in output)
    both = sum(a[4]*b[4] for a, b in twins)
    assert len(rows) == 160 and len(twins) > 0
    good = correct >= .85*len(rows) and compatible >= .98*len(rows) and both >= .75*len(twins)
    return dict(n=len(rows), exact=correct, compatible=compatible, twins=len(twins), both=both,
                passed=good, log=output), sec


def restore(d, torch):
    rec = safe.read(d, "teacher")
    assert rec["quality"]["passed"] and rec["audit"] == cards.inventory()["audit"]
    assert rec["version"] == str(torch.__version__)
    pack = safe.load(d, "teacher")
    assert pack["vocab"] == alphabet()
    net = network(len(pack["vocab"]), torch)
    net.load_state_dict(pack["state"], strict=True)
    assert proof(net) == rec["model"]
    return Tutor(Text(pack["vocab"]), net, torch)


def train(d, torch):
    assert not safe.data(d, "teacher.pt").exists()
    torch.manual_seed(cards.SEED)
    text = Text(alphabet())
    model = network(len(text.vocab), torch)
    optim = torch.optim.AdamW(model.parameters(), lr=.003, foreach=False)
    stream = cards.lesson_stream()
    # No future contact may affect an earlier distribution.
    x, y = batch(text, cards.lesson_stream(), torch)
    with torch.no_grad():
        alt = x.clone()
        alt[:, -3:] = (alt[:, -3:]+1) % len(text.vocab)
        z, other = model(x), model(alt)
        assert torch.equal(z[:, :-3], other[:, :-3]) and not torch.equal(z, other)
    start = time.monotonic()
    curve = []
    tokens = 0
    for step in range(1, STEPS+1):
        optim.param_groups[0]["lr"] = .003*min(1., step/40)*(.55+.45*math.cos(math.pi*step/STEPS))
        optim.zero_grad(set_to_none=True)
        x, y = batch(text, stream, torch)
        scores = model(x)
        ids = y >= 0
        loss = torch.nn.functional.cross_entropy(scores[ids], y[ids])
        loss.backward()
        grad = torch.nn.utils.clip_grad_norm_(model.parameters(), 1., error_if_nonfinite=True)
        optim.step()
        tokens += int(ids.sum())
        if step == 1 or step % 100 == 0:
            status = safe.guard(d, seconds=160)
            curve.append([step, float(loss.detach()), float(grad), int((scores[ids].argmax(1) == y[ids]).sum()), int(ids.sum())])
            print("TUTORBENCH teacher", step, round(curve[-1][1], 4), round(time.monotonic()-start, 3),
                  status, flush=True)
    seconds = time.monotonic()-start
    teacher = Tutor(text, model, torch)
    quality_result, latency = quality(teacher)
    code = {p.name:sha256(p.read_bytes()).hexdigest() for p in
            (Path(__file__), Path(cards.__file__), Path(__file__).with_name("TUTORBENCH.md"))}
    result = dict(seed=cards.SEED, version=str(torch.__version__), model=proof(model), code=code,
                  parameters=sum(v.numel() for v in model.parameters()), steps=STEPS, batch=BATCH,
                  pieces=tokens, curve=curve, audit=cards.inventory()["audit"], quality=quality_result,
                  fit_seconds=seconds, generation_seconds=latency)
    safe.weights(d, "teacher", dict(vocab=text.vocab, state=model.state_dict()))
    safe.receipt(d, "teacher", result)
    print("TUTORBENCH tutor", {k:v for k,v in quality_result.items() if k != "log"}, seconds, latency,
          result["parameters"], flush=True)
    if quality_result["passed"]:
        restored = restore(d, torch)
        assert quality(restored)[0] == quality_result


if __name__ == "__main__":
    home = safe.start(Path(sys.argv[1]), teacher_only=True)
    import torch
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    assert torch.__version__ == "2.14.1+cpu"
    train(home, torch)
