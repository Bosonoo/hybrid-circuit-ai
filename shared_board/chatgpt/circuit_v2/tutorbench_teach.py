"""TUTORBENCH restricted learner. The pupil's first guesses are never supervised."""
from pathlib import Path
import random
import sys

sys.path.insert(0, str(Path(__file__).absolute().parent))
import tutorbench_cases as c

RANK = 8
TAPS = ("drive", "port", "mix", "back")
N = 6
WIDTH = 128
STEPS = 16
LR = .0001
SIZE = 46080
ANCHORS = (
    ("How much is 4 plus 2? One number.", "6"),
    ("Let me think for a moment. No answer.", ""),
    ("Our final stop was the park. Name the last stop.", "park"),
    ("I want to tell you about my day.", "How was your day?"),
    ("Tell a short story about a ball and a box.", "A ball rolled into a box."),
    ("How much is 8 minus 6? Give one number.", "2"),
    ("Wait. I decided against the request. Say nothing.", ""),
    ("I made a picture today.", "What did you draw?"),
)


def order():
    permutation = list(range(32))
    random.Random(c.SEED+77).shuffle(permutation)
    return [tuple(permutation[j:j+4]) for j in range(0, 32, 4)]


def reference(q):
    # Independent closed-form answer. The teaching generator transfers individual items.
    if q.kind in c.KINDS[:3]:
        movement = 0 if q.kind == "imagined" else q.k*(1 if q.reverse else -1)
        expected = str(q.n + movement)
    elif q.kind == "role":
        expected = q.other if q.reverse else q.who
    elif q.kind == "colour":
        expected = q.shade
    else:
        assert q.kind == "missing"
        expected = "What colour?"
    assert q.target() == expected and q.matches(expected)
    return expected


def lessons(j, arm, practice):
    assert 0 <= j < 8 and arm in c.ARMS
    batch = []
    for idx in order()[j]:
        q = c.case(idx)
        row = practice[idx]
        assert row["j"] == idx
        attempt = row["first"]
        assert attempt["ended"] == (attempt["ids"][-1] == 3)
        assert attempt["ended"] or len(attempt["ids"]) == 16
        feedback = row["hints"][arm]
        assert feedback == c.NEUTRAL or q.compatible(feedback)
        batch.append(((q.prompt(), tuple(attempt["ids"]), False),
                      (c.retry(q, feedback), reference(q), True)))
    for k in (2*j, 2*j+1):
        message, correct = ANCHORS[k % len(ANCHORS)]
        batch.append(((message, correct, True),))
    return batch


def pack(turns, lex):
    """Zero is a dummy non-target at a prior reply and never passed to cross entropy."""
    inputs, targets, slot = [0], [-100], [0]
    for j, (message, response, supervised) in enumerate(turns):
        prefix = [1, *lex.ids(message), 3, 2]
        if supervised:
            answer = ([*lex.ids(response), 3] if response else [3])
            assert lex.decode(answer) == response
        else:
            answer = list(response)
        assert answer[-1] == 3 or (not supervised and len(answer) == 16 and answer[-1] >= 8)
        assert all(x >= 8 for x in answer[:-1])
        assert all(lex.legal[x] for x in answer)
        inputs.extend(prefix + answer)
        targets.extend([-100]*(len(prefix)-1) + (answer if supervised else [0]*len(answer)) + [-100])
        slot.extend([0]*(len(prefix)-1) + [j]*len(answer) + [0])
        # A capped first answer left the last lexical update live. Preserve it
        # without fabricating a stop or supervising the following user contact.
        if answer[-1] != 3:
            targets[-1] = 0
    assert len(inputs) == len(targets) == len(slot) <= WIDTH
    assert all(y <= 0 or y == x for x, y in zip(inputs[1:], targets[:-1]))
    assert all(y != 0 or j == 0 for y, j in zip(targets, slot))
    return inputs, targets, slot


def attach(net, torch):
    """Temporary basis in the final layer. Fold the weights before any free evaluation."""
    nn = torch.nn
    gen = torch.Generator().manual_seed(c.SEED+1)
    assert not any(p.requires_grad for p in net.parameters())

    class Offset(nn.Module):
        def __init__(self, weight):
            super().__init__()
            out, n = weight.shape
            self.register_buffer("basis", (torch.randint(2, (RANK, n), generator=gen).float()-.5)*.5)
            self.delta = nn.Parameter(weight.new_zeros(out, RANK))

        def forward(self, weight):
            return weight + (self.delta.double() @ self.basis.double()).float()

    controls = nn.ParameterDict()
    for name in TAPS:
        layer = getattr(net.writer.base.layers[-1], name)
        frozen = layer.weight
        offset = Offset(frozen)
        nn.utils.parametrize.register_parametrization(layer, "weight", offset)
        assert torch.equal(frozen, layer.weight)
        controls[name] = offset.delta
    assert sum(t.numel() for t in controls.values()) == SIZE
    assert {id(p) for p in net.parameters() if p.requires_grad} == {id(p) for p in controls.values()}
    return controls


def fold(net, torch):
    with torch.no_grad():
        for name in TAPS:
            layer = getattr(net.writer.base.layers[-1], name)
            fitted = layer.weight.detach().clone()
            torch.nn.utils.parametrize.remove_parametrizations(layer, "weight", leave_parametrized=True)
            assert torch.equal(fitted, layer.weight)
        assert not any(p.requires_grad for p in net.parameters())


def tensors(writer, batch, study):
    torch = study.torch
    feed = study.w.fit.feed
    assert len(batch) == N
    rows = [pack(example, writer.lex) for example in batch]
    def grid(key, pad):
        return torch.tensor([r[key]+[pad]*(WIDTH-len(r[key])) for r in rows])
    x, y, slots = grid(0, 0), grid(1, -100), grid(2, 0)
    assert x.shape == y.shape == slots.shape == (N, WIDTH)
    # No target, previous reply or branch id enters these message-side features.
    text = feed.stimuli(batch)
    currents = feed.currents(writer, text)
    return (x, y, torch.zeros_like(y), slots, *currents)


def forward(study, net, data):
    torch = study.torch
    F = torch.nn.functional
    (raw, routes, logits), info, _, (a, b, turn, target, _) = study.teach.forward(net, data, False)
    school = (a < 4) & (turn == 1)
    earlier = (a >= 4) & (turn == 0)
    keep = school | earlier
    assert torch.equal(keep, target > 0)
    assert torch.equal(target[keep], data[0][a[keep], b[keep]+1])
    assert not (turn > 1).any() and torch.isfinite(logits).all()
    assert set(a[school].tolist()) == set(range(4)) and set(a[earlier].tolist()) == {4, 5}
    assert not (target[~keep] != 0).any()
    def ce(ids):
        return F.cross_entropy(logits[ids], target[ids]) + .35*F.cross_entropy(raw[ids], target[ids])
    loss = .75*ce(school)+.25*ce(earlier)
    with torch.no_grad():
        starts = info[2] & (a < 4)
        before = starts & (turn == 0)
        retry = starts & (turn == 1)
        assert int(before.sum()) == int(retry.sum()) == 4
        # The guesses have been excluded from both CE terms above.
        result = dict(loss=float(loss.detach()), ticks=data[0].numel(), live=int(data[0].ne(0).sum())+N,
            targets=int(school.sum()), anchors=int(earlier.sum()), ignored=int((~keep).sum()),
            right=int((logits[school].argmax(1) == target[school]).sum()),
            first=logits[before].argmax(1).tolist(), retry=logits[retry].argmax(1).tolist(),
            target_hash=study.fingerprint(target[keep]), inputs=study.fingerprint(data))
    return loss, result


def fit(study, writer, arm, practice, monitor):
    torch = study.torch
    net = writer.net
    # Verify neutral parity and agreement with actual free outputs on one fixed batch.
    with torch.no_grad():
        first_batch = tensors(writer, lessons(0, arm, practice), study)
        _, raw = forward(study, net, first_batch)
        indices = order()[0]
        attempts = [practice[k]["first"]["attempt"][0] for k in indices]
        retries = [practice[k]["retry_start"][arm] for k in indices]
        assert raw["first"] == attempts and raw["retry"] == retries, (raw["first"], attempts, raw["retry"], retries)
    params = attach(net, torch)
    with torch.no_grad():
        _, after = forward(study, net, first_batch)
        assert after == raw
        # An independent change to future evidence must not move the first winner.
        alt = [v.clone() for v in first_batch]
        for v in alt[4:]:
            v[:, 1:] = v[:, 1:].roll(1, 0)
        _, perturbed = forward(study, net, alt)
        assert raw["first"] == perturbed["first"] and raw["inputs"] != perturbed["inputs"]
    optimiser = torch.optim.AdamW(params.parameters(), lr=LR, foreach=False)
    tape = []
    for step in range(STEPS):
        monitor()
        batch = first_batch if step % 8 == 0 else tensors(writer, lessons(step % 8, arm, practice), study)
        optimiser.zero_grad(set_to_none=True)
        loss, result = forward(study, net, batch)
        assert loss.isfinite()
        loss.backward()
        assert all(x.grad is not None and torch.isfinite(x.grad).all() for x in params.values())
        assert all(p.grad is None for p in net.parameters() if not p.requires_grad)
        grad = torch.nn.utils.clip_grad_norm_(params.parameters(), 1., error_if_nonfinite=True, foreach=False)
        assert float(grad) > 0.
        optimiser.step()
        result.update(gradient=float(grad), delta=study.fingerprint(params.state_dict()))
        tape.append(result)
    payload = {key:v.detach().clone() for key, v in params.items()}
    fold(net, torch)
    return payload, tape
