"""MATCHWEIGHT. Exact support comparisons on six existing linked tables.

Run with python -I -B -S matchweight.py. Solely uses the public predictions.
One new file is never allowed to replace an existing record. Column names
and the distinction between assignment and occurrence are in MATCHWEIGHT.md.
"""
import argparse
from collections import Counter, defaultdict
from itertools import product
from functools import lru_cache
import math
from pathlib import Path
import shutil
import sys
import time

ROOT = Path(__file__).resolve().parent
sys.path.insert(0, str(ROOT))
import factortable_layout as io
import fourcornersr as study
from matchweight_count import DOWN, SIZE, compare, extensions

MAIN = (1, "physical")
# The fourth comparison deliberately places different demands on the two sides.
MODES = {"paired": (0, 0), "away": (1, 1), "dominated": (2, 2), "hard": (3, 1)}
RANKS = (1, 2, 3, 4)
SCALE = 1 << 149
a, b = io.GAP.as_integer_ratio()
assert SCALE % b == 0
LIMIT = a * (SCALE // b)


def integer(bits):
    """Exact conversion of a finite binary32 to units of 2**(-149)."""
    n = int(bits)
    assert 0 <= n < 1 << 32
    exponent = (n >> 23) & 255
    assert exponent != 255
    value = n & ((1 << 23) - 1)
    if exponent:
        value = ((1 << 23) + value) << (exponent - 1)
    return -value if n >> 31 else value


def data(c, prefix, folder):
    """Reassemble ordered letters. The complement uses the transposed table."""
    def job(row):
        return int(row["table"]), int(row["seed"]), row["arm"]

    chunks = defaultdict(list)
    for r in io.load(prefix + "letters"):
        seq = chunks[job(r), r["split"]]
        assert int(r["step"]) == 8000 and int(r["stripe"]) == len(seq)
        seq.append(r["choices"])
    matrices = {}
    intact = {}
    masks = c.principal_masks()
    for r in io.load(prefix + "runs"):
        key = t, s, arm = job(r)
        tag = r["split"]
        assert int(r["step"]) == 8000 and r["mask"] == masks[tag]
        seq = chunks.pop((key, tag))
        assert c.signature(seq) == r["digest"]
        codes = bytes(io.unpacked(seq, 115**2))
        assert max(codes) <= 23
        mon = bytes(io.decode(r["monitor"], 115))
        assert mon == codes[::116] == intact.setdefault(key, mon)
        assert 23 not in mon
        assert io.decode(r["practice"], 300) == [z for _, _, z in c.decks(t, arm)[0]]
        matrices[key, tag] = codes
        matrices[key, tag + "_reverse"] = b"".join(codes[j::115] for j in range(115))
    jobs = set(c.order())
    assert not chunks and set(intact) == jobs and len(jobs) == 36
    assert len(matrices) == 22 * len(jobs)
    logits = {}
    for r in io.load(folder + "logits"):
        q, i = job(r), int(r["index"])
        v = tuple(integer(r[f"p{k}"]) for k in range(23))
        assert q in jobs and 0 <= i < 115 and (q, i) not in logits
        y = intact[q][i]
        assert all(v[y] - z > LIMIT for k, z in enumerate(v) if k != y)
        logits[q, i] = v
    assert len(logits) == 115 * len(jobs)
    splits = [m + suffix for m in masks for suffix in ("", "_reverse")]
    return matrices, intact, logits, [MAIN] + sorted(set(product((0, 1), splits)) - {MAIN})


def reference(prefix, folder):
    """Independent totals. Denominators count assignments. Hits count rectangles."""
    def key(r):
        return int(r["table"]), int(r["seed"]), int(r["decay"]), r["split"]

    paired = Counter()
    for r in io.load(prefix + "patterns"):
        if r["mode"] == "paired":
            assert int(r["complete"]) == int(r["pattern"]).bit_count()
            paired[key(r)] += int(r["matches"]) * int(r["complete"])
    away = {key(r): (int(r["N"]), int(r["H"])) for r in io.load(prefix + "away_counts")}
    pool = {key(r): (int(r["N"]), int(r["H8"]), int(r["RH8"]))
            for r in io.load(folder + "counts")}
    assert len(paired) == 396 and paired.keys() == away.keys() == pool.keys()
    out = {}
    for k, (n, h) in away.items():
        assert n == pool[k][0]
        out[k] = n, (paired[k], h, *pool[k][1:])
    return out


def test_corner(targets, pos, flags, tables):
    """Compute four nested corner indicators for each initialisation and split."""
    i, j = pos
    matrices, intact, logits, variants = tables
    t, seed = flags
    tests = {}
    for decay in (0, 1):
        jobs = [(t, seed, arm if decay else arm + "0") for arm in ("left", "right")]
        cut = positive = clear = True
        for job, y in zip(jobs, targets, strict=True):
            cut &= y not in (intact[job][i], intact[job][j])
            x, z = logits[job, i], logits[job, j]
            best = max(min(x[d] - x[y], z[d] - z[y]) for d in range(23) if d != y)
            positive &= best >= 0
            clear &= best > LIMIT
        assert int(cut) >= int(positive) >= int(clear)
        tests[decay] = jobs, cut, positive, clear
    ans = []
    for decay, split in variants:
        jobs, cut, positive, clear = tests[decay]
        ok = all(matrices[job, split][i * 115 + j] == y
                 for job, y in zip(jobs, targets, strict=True))
        ans.append((ok, ok and cut, ok and positive, ok and clear))
    return ans


def corners(c, table, seed, edges, block, tables):
    labels = [{(x, y): z for x, y, z in c.decks(table, arm)[0]}
              for arm in ("left", "right")]
    targets = c.sites(block)
    out = {}
    for h, xy in enumerate(targets):
        ys = tuple(k[xy] for k in labels)
        assert set(ys) == set(block[4:])
        for i, (r, _) in enumerate(edges):
            for j, (_, q) in enumerate(edges):
                if (r, q) == xy:
                    tests = test_corner(ys, (i, j), (table, seed), tables)
                    assert (i, j) not in out
                    out[i, j] = tuple(tuple((1 << h) if bit else 0 for bit in arm)
                                      for arm in tests)
    return out


@lru_cache(maxsize=16384)
def levels(p, alt):
    """p and alt are downward-closed families. Return thresholds and masks."""
    out = []
    for k in RANKS:
        x, y, gained, lost = compare(p, alt, k)
        out.append((bool(x), bool(y), bool(gained), bool(lost),
                    bool(gained and lost), gained.bit_count(), lost.bit_count()))
    return tuple(out)


def add(dest, p, alt, w):
    for actual, row in zip(dest, levels(p, alt), strict=True):
        for i, score in enumerate(row):
            actual[i] += w * score



def panel(c, table, seed, label, edges, blocks, tables, expected, check_time):
    """Score each block on a compressed set of matchings with exact weights."""
    variants = tables[3]
    assert variants[0] == MAIN and len(set(variants)) == len(variants) == 44
    hist = defaultdict(Counter)
    examples = {}
    totals = Counter()
    n = expected[table, seed, *MAIN][0]
    for b, support in blocks.items():
        check_time()
        lookup = corners(c, table, seed, edges, c.BLOCKS[table][b], tables)
        assert sum(support.values()) == n
        for (r, s, x, y), w in support.items():
            cs = (lookup[r, x], lookup[r, y], lookup[s, x], lookup[s, y])
            # Four entries per variant. Each entry is a set of paired corners.
            result = []
            for i, (cr, dr, es, fs) in enumerate(zip(*cs, strict=True)):
                row = tuple(cr[u] | dr[u] | es[u] | fs[u] for u in range(4))
                for col, mask in enumerate(row):
                    if mask == 15:
                        totals[i, col] += w
                result.append(row)
            for rule, (pidx, cidx) in MODES.items():
                p = result[0][pidx]
                outer = 0
                first = {}
                for i in range(1, len(variants)):
                    alt = result[i][cidx]
                    hist[rule, i][DOWN[p], DOWN[alt]] += w
                    outer |= DOWN[alt]
                    first.setdefault(alt, i)
                hist[rule, 0][DOWN[p], outer] += w
                for side, bits in (("loss", outer & ~DOWN[p]), ("gain", DOWN[p] & ~outer)):
                    for k in RANKS:
                        candidates = bits & SIZE[k]
                        if not candidates:
                            continue
                        target = (candidates & -candidates).bit_length() - 1
                        # Variant zero on a gain denotes no covering alternative.
                        which = min((i for alt, i in first.items() if alt & target == target),
                                    default=0)
                        assert bool(which) == (side == "loss")
                        item = (b, r, s, x, y, w, target, p, which,
                                result[which][cidx] if which else -1)
                        z = rule, k, side
                        examples[z] = min(item, examples.get(z, item))
    for i, v in enumerate(variants):
        den, old = expected[table, seed, *v]
        assert den == n
        for col, truth in enumerate(old):
            assert totals[i, col] == truth, (label, v, col, truth, totals[i, col])
    summary, detail, sample = [], [], []
    lead = dict(panel=label, table=table, seed=seed)
    for (rule, i), counts in sorted(hist.items()):
        assert sum(counts.values()) == n * 6
        dest = [[0] * 7 for k in RANKS]
        for (primary, alt), w in counts.items():
            add(dest, primary, alt, w)
        for k, vector in enumerate(dest, 1):
            pos, rival, win, lose, both, sw, sl = vector
            assert both <= min(win, lose) and win <= pos and lose <= rival
            assert win + lose - both <= n * 6
            assert win <= sw <= win * math.comb(4, k)
            assert lose <= sl <= lose * math.comb(4, k)
            if k == 4:
                assert not both and pos - rival == win - lose
                assert pos == totals[0, MODES[rule][0]]
                if i:
                    assert rival == totals[i, MODES[rule][1]]
            row = dict(**lead, rule=rule, k=k, occurrences=6*n, main=pos, other=rival,
                       main_only=win, other_only=lose, both=both, gain_subsets=sw,
                       lost_subsets=sl)
            if i:
                decay, split = variants[i]
                detail.append(dict(**row, decay=decay, split=split))
            else:
                assert bool(win) == ((rule, k, "gain") in examples)
                assert bool(lose) == ((rule, k, "loss") in examples)
                summary.append(row)
    for (rule, k, side), (b, r, s, x, y, count, subset, primary, i, ctrl) in sorted(examples.items()):
        decay, split = variants[i] if i else (-1, "none")
        sample.append(dict(**lead, rule=rule, k=k, side=side, block=b,
                           first_row=r, second_row=s, first_col=x, second_col=y,
                           extensions=count, subset=subset, main_mask=primary,
                           decay=decay, split=split, other_mask=ctrl))
    assert len(summary) == 16 and len(detail) == 16 * 43
    return summary, detail, sample


def analyze(reverse, check_time):
    records = {}
    designs = (("GHI", study.old, "fourcorners_", "scorepool_first_"),
               ("JKL", study.design(), "fourcornersr_", "scorepool_fresh_"))
    for names, c, prefix, folder in designs[::(-1 if reverse else 1)]:
        tables = data(c, prefix, folder)
        expected = reference(prefix, folder)
        for i in sorted(range(3), reverse=reverse):
            t = c.TABLES[i]
            edges = [xy[:2] for xy in c.decks(t, "left")[1]]
            assert len(edges) == 115
            blocks = {}
            for b in sorted(range(6), reverse=reverse):
                check_time()
                blocks[b] = extensions(23, edges, c.BLOCKS[t][b][:4], reverse)
            for j in sorted(range(3), reverse=reverse):
                sig = names[i] + str(j + 1)
                records[sig] = panel(c, t, c.STARTS[j], sig, edges, blocks,
                                     tables, expected, check_time)
                print("Checked", sig, "local choices", sum(map(len, blocks.values())),
                      "seconds", round(check_time(), 2), flush=True)
    assert len(records) == 18
    for i, name in enumerate(("summary", "controls", "examples")):
        rows = [row for k in sorted(records) for row in records[k][i]]
        yield name, rows


def main():
    start = time.monotonic()
    ap = argparse.ArgumentParser(description=__doc__)
    ap.add_argument("--elapsed", type=float, default=0)
    group = ap.add_mutually_exclusive_group()
    group.add_argument("--reverse", action="store_true")
    group.add_argument("--write", action="store_true")
    args = ap.parse_args()
    if not 0 <= args.elapsed < 7200:
        ap.error("invalid elapsed time")

    def time_used():
        spent = time.monotonic() - start + args.elapsed
        if spent >= 7200:
            raise TimeoutError("MATCHWEIGHT time limit")
        return spent

    if args.write and shutil.disk_usage(ROOT).free < 17 * 2**30:
        raise OSError("local space")
    for suffix, rows in analyze(args.reverse, time_used):
        io.save("matchweight_" + suffix, rows, args.write, per=3000)
    print("Total seconds including supplied offset", round(time_used(), 3))


if __name__ == "__main__":
    if not __debug__ or not sys.flags.isolated:
        raise RuntimeError("Use python -I -B -S with assertions enabled")
    main()
