"""CROSSFOOT. A practice-only contrast on the final count decisions in Fork.

The circuit must already have performed its forward pass. These functions never
change a score, inject a key, update a memory or select an emitted answer.
"""
from collections import Counter
import math
from pathlib import Path
import sys

sys.path.insert(0, str(Path(__file__).resolve().parent))
from barter_cases import lesson, STEPS, SIZE, targets, audit
from barter_first import divergence
from barter_square import regular
from brocade_verify import Lexicon

ARMS = ("focus", "local", "joint")
WEIGHT = .1


def plan(events, live_branches, target_ids):
    """Locate eight supervised rows. No assumptions about which answers are one piece."""
    if len(live_branches) != len(target_ids) or len(events) != SIZE or SIZE != 4:
        raise ValueError("need one complete Fork batch")
    buckets = {8*j + b: [] for j in range(SIZE) for b in (4, 5)}
    for row, (branch, token) in enumerate(zip(live_branches, target_ids)):
        if branch in buckets:
            buckets[branch].append((row, token))
    pairs = []
    for j, event in enumerate(events):
        other = event["twin"]
        if not 0 <= other < SIZE or other == j or events[other]["twin"] != j:
            raise ValueError("expected two different reciprocal histories")
        if j > other:
            continue
        keys = (j*8+4, j*8+5, other*8+4, other*8+5)
        seq = [[token for _, token in buckets[k]] for k in keys]
        if any(not s or s[-1] != 3 or any(v < 8 for v in s[:-1]) for s in seq):
            raise ValueError("bad count sequence or missing stop")
        if seq[0] != seq[3] or seq[1] != seq[2]:
            raise ValueError("not opposite accounts")
        onset = divergence(seq[0], seq[1])
        pairs.append(tuple((buckets[k][onset][0], seq[i][onset], seq[i ^ 1][onset])
                           for i, k in enumerate(keys)))
    if len(pairs) != 2 or len({r for group in pairs for r, _, _ in group}) != 8:
        raise ValueError("each live position must be distinct")
    return tuple(pairs)


def contrast(scores, live_branches, target_ids, events, arm):
    """Use the last record from barter_teach.course, after its ordinary forward pass.

    Pass record[0][2], record[3][0], record[3][3], events and the chosen loss arm.
    Add the returned scalar once to the unchanged core loss. CPU path supports
    tensor checks without a writer. All eight rows are shared across arms.
    """
    import torch
    from torch.nn import functional as F
    if arm not in ARMS or scores.ndim != 2 or scores.shape[0] != live_branches.numel():
        raise ValueError("unrecognised loss or score matrix")
    instructions = plan(events, live_branches.tolist(), target_ids.tolist())
    rows = [item for group in instructions for item in group]
    loc = torch.tensor(rows, dtype=torch.long, device=scores.device)
    z = scores.index_select(0, loc[:, 0]).float()
    pair = z.gather(1, loc[:, 1:])
    d = (pair[:, 0] - pair[:, 1]).view(2, 4)
    if arm == "focus":
        extra = F.cross_entropy(z, loc[:, 1])
    elif arm == "local":
        extra = F.softplus(-d).mean()
    else:
        extra = F.softplus(-d.mean(1)).mean()
    if not (torch.isfinite(d).all() and torch.isfinite(extra)):
        raise ValueError("invalid decision scores")
    return WEIGHT * extra


def softplus(x):
    return max(0., x) + math.log1p(math.exp(-abs(x)))


def check_value(scores, positions, arm):
    """Independent scalar reference, also valid when one choice ends the answer."""
    if arm not in ARMS:
        raise ValueError(arm)
    losses = []
    for four in positions:
        temp = []
        for row, good, other in four:
            z = scores[row]
            if arm == "focus":
                high = max(z)
                temp.append((high-z[good]) + math.log(math.fsum(math.exp(q-high) for q in z)))
            else:
                margin = z[good] - z[other]
                temp.append(softplus(-margin) if arm == "local" else -margin)
        mean = math.fsum(temp) / 4
        losses.append(softplus(mean) if arm == "joint" else mean)
    return WEIGHT * math.fsum(losses) / len(losses)


def address_counts(home, seed):
    """Verify course addresses from real label sequences without a model or optimizer."""
    regular(home / "v2books" / "edition1" / "alphabet.json")
    regular(home / f"v2seafoldcourse{seed}" / "queries.json")
    lex = Lexicon(home, seed)
    counts = Counter()
    for step in range(1, STEPS + 1):
        events = lesson(seed, step)
        histories = targets(events, "fork")
        branch, ids = [], []
        for u, rows in enumerate(histories):
            for v, request in enumerate(rows[1:]):
                tokens, _ = lex.pieces(request)
                branch.extend([8*u+v] * len(tokens))
                ids.extend(tokens)
        positions = plan(events, branch, ids)
        for group in positions:
            for index, good, other in group:
                b = branch[index]
                assert b % 8 in (4, 5)
                assert ids[index] == good != other
                a = histories[b // 8][1+b%8]
                z = histories[b // 8][1+(b%8 ^ 1)]
                first, second = lex.pieces(a)[0], lex.pieces(z)[0]
                offset = index - branch.index(b)
                assert offset == divergence(first, second) and second[offset] == other
                assert first[:offset] == second[:offset]
                counts[offset, 3 in (good, other)] += 1
    assert sum(counts.values()) == STEPS * 8
    return counts


if __name__ == "__main__":
    if not __debug__ or len(sys.argv) != 2:
        raise SystemExit("Supply the original course root to audit supervision positions")
    for i in (1, 2, 3):
        print(i, audit(i), sorted(address_counts(Path(sys.argv[1]).absolute(), i).items()), flush=True)
