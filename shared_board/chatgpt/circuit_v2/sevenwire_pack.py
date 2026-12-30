"""SEVENWIRE. Small finite injections, constructed using alternating paths.

The artifact is a list of assignments. Its separate checker verifies the
coding constraints without importing this search. No solver is required.
"""
import argparse
from array import array
from itertools import product
from pathlib import Path
import sys
from time import monotonic

sys.path.insert(0, str(Path(__file__).resolve().parent))
from pairwire import table


def masks(size):
    """Offset words, ordered lexicographically with coordinate zero first."""
    for z in product((0, 1), repeat=size):
        weight = sum(z)
        if (weight == 0 or (size >= 2 and weight == 1) or
                (size == 3 and weight == 3) or
                (weight == 2 and (size == 5 or (size == 4 and z[0] != z[2])))):
            yield z


def sources(size):
    offsets = list(masks(size))
    for y in product((0, 1), repeat=size):
        for z in offsets:
            yield tuple(3-b if a else b for a, b in zip(y, z))
    if size >= 3:
        yield (1,)*size


def options(word, tail, j, last):
    """j previously activated positions. last gives this row's high child."""
    m = len(word)
    for i, u in enumerate(word):
        y = u//2
        if i > j:
            # A preliminary digit, with either three low or three high choices.
            yield tuple(range(3*y, 3*y+3))
        elif i == j and i == m-1:
            # The last tag can depend on the preceding literal tail.
            if last == 4:
                yield (0,)
            elif last == 6:
                yield (5,)
            elif last == 5:
                yield (1+2*y,)
            else:
                assert last == 3
                yield (3,5) if y else (0,1)
        elif i == j:
            yield ((0,1,3,5)[u],)
        elif not (tail >> i & 1):
            yield (1,2,3) if y else (0,1,2)
        elif i == m-1:
            yield (3,5,6) if y else (3,4,5)
        else:
            yield (3, (4,5,5,6)[u])


def graph(size, j, words, last):
    for k, word in enumerate(words):
        for tail in range(1 << j):
            idx = (k << size) + tail + (1 << j)
            later = last[idx]//(7**j) if j == size-1 else None
            levels = tuple(options(word, tail, j, later))
            cells = [0]
            for opts in reversed(levels):
                cells = [7*v + a for v in cells for a in opts]
            yield array("H", cells)


def match(d, n):
    owner = [-1]*n
    assigned = [-1]*len(d)
    unmatched = []
    for x in sorted(range(len(d)), key=lambda k: len(d[k])):
        for y in d[x]:
            if owner[y] < 0:
                assigned[x] = y
                owner[y] = x
                break
        else:
            unmatched.append(x)
    while unmatched:
        depth = 0
        layers = [0]*len(d)
        active = unmatched[:]
        reached = bytearray(n)
        done = False
        while active:
            depth += 1
            onward = []
            for x in active:
                layers[x] = depth
            for x in active:
                for z in d[x]:
                    if reached[z]:
                        continue
                    y = owner[z]
                    if y < 0:
                        done = True
                        break
                    reached[z] = 1
                    if not layers[y]:
                        onward.append(y)
                if done:
                    break
            if done:
                break
            active = onward
        else:
            raise ValueError("Unmatched source")

        def extend(x, l):
            for z in d[x]:
                y = owner[z]
                if l == depth:
                    if y >= 0:
                        continue
                elif y >= 0 and layers[y] == l+1:
                    layers[y] = -1
                    if not extend(y, l+1):
                        continue
                else:
                    continue
                assigned[x] = z
                owner[z] = x
                return True
            return False

        nxt = [x for x in unmatched if not extend(x, 1)]
        assert len(nxt) < len(unmatched)
        unmatched = nxt
    assert min(assigned) >= 0 and len(set(assigned)) == len(d)
    return assigned


def construct(size):
    words = list(sources(size))
    layers = {}
    for j in reversed(range(size+1)):
        edges = list(graph(size, j, words, layers.get(size)))
        layers[j] = match(edges, 7**size)
        del edges
    return [dict(block=size, active=j, source=k >> j, tail=k % (1 << j), point=t)
            for j in range(size+1) for k, t in enumerate(layers[j])]


if __name__ == "__main__":
    if not __debug__:
        raise RuntimeError("Enable assertions")
    cli = argparse.ArgumentParser(description=__doc__)
    cli.add_argument("--write", action="store_true")
    cli.add_argument("--reverse", action="store_true")
    a = cli.parse_args()
    assert not (a.write and a.reverse)
    start = monotonic()
    sizes = (5, 4, 3, 2, 1) if a.reverse else (1, 2, 3, 4, 5)
    blocks = {m:construct(m) for m in sizes}
    table("seven_maps", [row for m in sorted(blocks) for row in blocks[m]], a.write)
    print("Seconds", round(monotonic()-start, 3))
