"""SPURTRACK paired instruction courses. No examiner labels enter an earlier input."""
from pathlib import Path
import sys, hashlib, random
sys.path.insert(0, str(Path(__file__).resolve().parent))
import milepost as old
import milepost_cases as v

ARMS = ("agree", "vary")
SEED = 716020


def layout(i):
    """Exactly one draw per update. Each specification determines four new histories."""
    rng = random.Random(SEED+i)
    for step, (block, rows) in enumerate(v.jobs(i)):
        p = 2*rng.randrange(2)
        place = 4*block+p
        assert len({q[-1] for q in rows}) == 1
        left, right = rows[p:p+2]
        assert left[1:] == right[1:]
        (a, b), (c, d) = left[0], right[0]
        x, y, u = v.PRACTICE[a]
        x1, y1, w = v.PRACTICE[c]
        z, s, j = v.PRACTICE[b]
        z1, s1, k = v.PRACTICE[d]
        assert x == x1 and y != y1 and u == z and w == z1 and u != w
        assert s == s1 and j != k
        yield step, place, left, right


def example(q):
    (a, b), fmt, style, quiet = q
    return v.history((a, b), fmt, "named", style, quiet)


def cut(g):
    """First symbol of second prompt. g labels predictions, one ahead of the input."""
    pos = [n for n, kind in enumerate(g) if kind == 1]
    assert len(pos) == 2 and pos[1] == pos[0]+1
    return pos[1]+2


def splice(data, step, j, left, right):
    import numpy as np
    assert left[-1] and right[-1]
    pair = data[:, step, j:j+2]
    # A lower-case service in the FIRST question can occupy different numbers
    # of pieces. Align at the actual second owner delimiter, never an absolute column.
    pivot = [cut(a) for a in pair[2]]
    end = [int(np.flatnonzero(a == 3)[-1])+1 for a in pair[2]]
    assert end[0]-pivot[0] == end[1]-pivot[1] > 0
    original = pair.copy()
    for u in (0, 1):
        p, e = pivot[u], end[u]
        assert pair[0, u, p] == 1 and pair[0, u, p-1] == 3
        suf = original[:, 1-u, pivot[1-u]:end[1-u]]
        pair[:, u, p:e] = suf
        assert np.array_equal(pair[:, u, p:e], suf)
        assert np.array_equal(pair[:, u, :p], original[:, u, :p])
        assert np.array_equal(pair[:, u, e:], original[:, u, e:])
    assert np.array_equal(original[2], pair[2])
    assert ((pair[0] != original[0]).sum(1) == 2).all()
    assert ((pair[1] != original[1]).sum(1) == 1).all()
    assert (pair[2][pair[1] != original[1]] == 2).all()
    assert (pair[2] == 3).sum() == 2
    return pivot


def build(src, i):
    from worldschool_balance import encoder
    import numpy as np
    ids = encoder(src)
    incoming, book = v.build(src, i)
    assert book["original"] == old.m.base.COURSES[i-1]
    assert book["manifests"] == {a: old.PINS[a][i-1] for a in old.ARMS}
    assert v.c.STEPS == 1024
    named, implied = [incoming[a] for a in ("named", "implied")]
    assert named.shape == implied.shape == (3, 1024, 12, 224)
    plan = list(layout(i))
    agree = implied.copy()
    for t, j, left, right in plan:
        agree[:, t, j:j+2] = named[:, t, j:j+2]
    for d in (named, implied):
        assert ((agree[0] != d[0]).sum((1, 2)) == 2).all()
        assert np.array_equal(agree[1:], d[1:])
    vary = agree.copy()
    cuts = []
    for t, j, left, right in plan:
        if not left[-1]:
            continue
        p = splice(vary, t, j, left, right)
        l, r = example(left), example(right)
        assert l[-1] == r[-1] and l[-1][1] == ""
        for u, (a, b) in enumerate(((l, r), (r, l))):
            # Verify the literal donor second request, right destination and recipient finale.
            for data, middle in ((agree, a[1]), (vary, b[1])):
                packet = v.c.packet((a[0], middle, a[2]), ids)
                assert np.array_equal(data[:, t, j+u], np.array(packet[:3]))
        cuts.append([t, j, p])
    assert len(cuts) == 341
    assert (agree[0] != vary[0]).sum() == 1364 and (agree[1] != vary[1]).sum() == 682
    assert np.array_equal(agree[2], vary[2])
    paths = dict(agree=agree, vary=vary)
    # Legacy 'tokens' is the 4,096 one-piece second-origin slots, NOT the treatment delta.
    summary = dict(book, prior=book["manifests"], explicit=2048, reference=2048,
                   selection=v.c.hashdata(plan), cuts=v.c.hashdata(cuts), redirected=682,
                   shared=hashlib.sha256(agree[2].tobytes()).hexdigest(),
                   manifests={k: hashlib.sha256(a.tobytes()).hexdigest() for k, a in paths.items()})
    return paths, summary


if __name__ == "__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for start in (1, 2, 3):
        result = build(Path(sys.argv[1]).resolve(strict=True), start)[1]
        print(start, result["manifests"], result["selection"], result["cuts"], result["shared"])
