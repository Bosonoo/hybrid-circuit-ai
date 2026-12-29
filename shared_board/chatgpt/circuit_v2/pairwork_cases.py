"""PAIRWORK. Same examples and replies, change only the position at which answers are requested."""
from pathlib import Path
import sys
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
import worksheet_cases as src
from worksheet_cases import STEPS, SLOTS, DOMAINS, pin

ARMS = ("again", "early")


def lesson(i, j, arm):
    assert arm in ARMS
    group = src.contacts(i, j)
    if arm == "again":
        return group
    result = []
    for n, row in enumerate(group):
        if n < 2:
            # Arithmetic with no previous evidence. The independent field example,
            # English question, comparison and pause are otherwise unchanged.
            order = (4,0,1,2,3)
        elif n < 4:
            # Keep the actual transfer, silence and final sentence. First ask
            # about an amount before the actor question supplies an answer.
            # Vary which owner's quantity is requested first within each twin.
            order = (0,2,1,3,4,5) if j % 2 else (0,4,1,3,2,5)
        else:
            result.append(row)
            continue
        assert sorted(order) == list(range(len(row)))
        result.append(tuple(row[k] for k in order))
    return result


def inspect(i):
    n = Counter()
    hashes = []
    for j in range(1, STEPS+1):
        a, b = [lesson(i,j,arm) for arm in ARMS]
        assert len(a) == len(b) == 8 and a[4:] == b[4:]
        assert a == src.contacts(i,j)
        for k,(u,v) in enumerate(zip(a,b,strict=True)):
            assert len(u) == len(v) <= SLOTS
            assert Counter(pin(line) for line in u) == Counter(pin(line) for line in v)
            if k < 2:
                assert u[-1] == v[0] and v[0][2] == src.NUM
                assert v[-1][1] == "" and v[1:] == u[:-1]
                n["symbol"] += 1
            if k in (2,3):
                assert u[0] == v[0] and u[0][1] == "" and u[-1] == v[-1]
                assert v[1][1].isdigit() and v[1][2] == src.USE
                assert v[1] == (u[2] if j%2 else u[4]) and v[2] == u[1]
                n["account"] += 1
            n["lessons"] += 1
            n["turns"] += len(u)
        hashes.append((pin(a),pin(b)))
    assert n["account"] == n["symbol"] == 1280 and n["lessons"] == 5120
    return pin(hashes),dict(n)


if __name__=="__main__":
    for i in (1,2,3): print(i,inspect(i))
