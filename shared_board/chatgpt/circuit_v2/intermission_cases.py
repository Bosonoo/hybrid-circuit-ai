"""INTERMISSION. Match the same subjects, duties and wording in both orders."""
from pathlib import Path
import sys
sys.path.insert(0, str(Path(__file__).resolve().parent))
import proscenium_cases as parent
from proscenium_cases import pin, optical, NO
from functools import lru_cache

ARMS = ("normal", "forward", "coupled", "complement")
ORIGINAL = tuple(range(96))
MIXED = tuple(n for n in ORIGINAL if n % 4 >= 2)
FRESH = tuple(n for n in MIXED if n not in optical())
SWAPPED = tuple(range(96, 144))
PRIOR = (*ORIGINAL, *SWAPPED)


def opposite(q):
    if q["scene"] not in ("near", "far"):
        raise ValueError("needs a route")
    turns = list(q["turns"])
    roles = [k for k, _ in turns]
    probe = turns.pop(roles.index("route"))
    assert [k for k, _ in turns[-4:]] == ["account", "withdraw", "story", "place"]
    assert q["first"] == int(roles.index("route") < roles.index("story"))
    turns.insert(len(turns) - (1 if q["first"] else 3), probe)
    return dict(q, turns=turns, first=1-q["first"])


@lru_cache(maxsize=3)
def deck(i):
    base = parent.deck(i)
    extra = [opposite(base[n]) for n in MIXED]
    result = base + extra
    assert len({pin(x["turns"]) for x in result}) == len(PRIOR)
    assert len(FRESH) == 36 and len(MIXED) == 48
    for n, m in zip(MIXED, SWAPPED, strict=True):
        assert opposite(result[m]) == result[n]
        assert result[n]["turns"][:-4] == result[m]["turns"][:-4]
        assert sorted(result[n]["turns"]) == sorted(result[m]["turns"])
    return result


def audit(i):
    return pin(dict(parent=parent.audit(i), scenes=deck(i), arms=ARMS))


if __name__ == "__main__":
    for seed in (1, 2, 3):
        print("INTERMISSION", seed, audit(seed), len(deck(seed)))
