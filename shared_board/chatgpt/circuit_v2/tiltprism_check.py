"""TILTPRISM. Check categorical costs and boxes with integer enclosures."""
import csv
import io
import sys
import time
import argparse
from collections import defaultdict, Counter
from hashlib import sha256
from math import comb
from pathlib import Path

HERE = Path(__file__).resolve().parent
sys.path.insert(0, str(HERE))
import tiltprism as t
from tiltprism import order

METRICS = HERE/"metrics"
BINS = ("above", "identity", "below", "overlap", "tie")
EXTENDED = t.extended()


def text(v):
    return ".".join(map(str, v))


def digest(items):
    return sha256(repr(sorted(items)).encode("ascii")).hexdigest()


def store(label, rows, keys, write):
    """Deterministic, size-limited shards. Verification never edits the archive."""
    rows.sort(key=lambda q: tuple(q[k] for k in keys))
    assert rows and len({tuple(q[k] for k in keys) for q in rows}) == len(rows)
    result = {}
    def line(values):
        out = io.StringIO()
        csv.writer(out, lineterminator="\n").writerow(values)
        return out.getvalue().encode("ascii")

    header = line(rows[0].keys())
    packet = bytearray(header)
    def collect():
        assert len(packet) <= 920000
        name = "tiltcut_prism_"+label+"_%03d.csv" % (len(result)+1)
        result[name] = bytes(packet)

    for row in rows:
        assert row.keys() == rows[0].keys() and list(row) == list(rows[0])
        record = line(row.values())
        if len(packet)+len(record) > 920000:
            collect()
            packet = bytearray(header)
        packet.extend(record)
    collect()
    for name, raw in result.items():
        p = METRICS/name
        if write and not p.exists():
            with p.open("xb") as out:
                out.write(raw)
        assert p.read_bytes() == raw
        print(name, len(raw), sha256(raw).hexdigest(), flush=True)
    return sum(map(len, result.values())), set(result)


def shapes(top):
    return ";".join(text(h) for h in top.shapes)


def result(best):
    return t.volume(best.shapes[0]) if len(best.shapes) == 1 else 0


def row_for(q, n, m, boxes):
    r = t.log_floor(m, q)
    top = boxes.at(m)
    best = t.normalized(top.interval, q, r)
    return dict(q=q, n=n, m=m, d=n-r, size=result(top), shapes=shapes(top),
                low=best.low, high=best.high)


def boxes_at_size(q, n, boxes, reverse):
    rows = []
    for m in order(boxes.sizes, reverse):
        r = t.log_floor(m, q)
        top = boxes.allowed[m]
        exact = boxes.equal[m]
        same = t.normalized(exact.interval, q, r)
        z = t.compare(top.interval, exact.interval)
        if len(top.shapes) == 1 and top.shapes == exact.shapes:
            z = "identity"
        enhanced = boxes.compression[m]
        assert z != "below"
        rows.append(dict(**row_for(q, n, m, boxes), terms=boxes.ranks[m],
                         exact_shapes=shapes(exact), at_low=same.low, at_high=same.high,
                         smaller=z, power=int(m == q**r),
                         **{"comp_"+k: enhanced[k] for k in BINS if k != "identity"}))
    return rows


def cost_grid(q, d, n, boxes, reverse, tick):
    rows = []
    details = []
    types = t.site_types(q, d)
    records = defaultdict(list)
    total = 0
    for h in t.parts(n, len(types), reverse):
        total += 1
        if total % 1024 == 0:
            tick()
        sites = [v for v,mult in zip(types,h) for _ in range(mult)]
        m = t.strict2(sites) if reverse else t.strict(sites)
        assert m == (t.strict(sites) if reverse else t.strict2(sites))
        if m >= q**(n-2):
            continue
        r = t.log_floor(m, q)
        assert n-r >= 3
        band = t.score(types, h, reverse)
        best = boxes.at(m)
        kind = t.compare(band, best.interval)
        b = t.box_of(types, h)
        if b is not None:
            assert m == t.volume(b)
            assert t.compare(band, boxes.index[b]) in ("overlap", "tie")
            if best.shapes == (b,):
                kind = "identity"
        lo, hi = t.normalized(band, q, r)
        records[m].append((h, int(b is not None), kind, lo, hi))
        if kind in ("above", "overlap", "tie"):
            details.append(dict(q=q, n=n, m=m, grid=d, h=text(h), case=kind, low=lo, high=hi))
    assert total == comb(n+len(types)-1, len(types)-1)
    for m, values in records.items():
        assert len(values) == len({v[0] for v in values})
        c = Counter(x[2] for x in values)
        rows.append(dict(**row_for(q, n, m, boxes), grid=d, total=len(values),
                         boxes=sum(x[1] for x in values),
                         **{k:c[k] for k in BINS}, highest_low=max(v[3] for v in values),
                         highest_high=max(v[4] for v in values), sha256=digest(values)))
    return total, rows, details


def jobs():
    return sorted({(q,n) for q in (3,4,5) for n in range(3,35)} |
                  {(3,n) for n in EXTENDED})


def main(reverse=False, write=False):
    assert __debug__ and not (reverse and write)
    t0 = time.monotonic()
    def tick():
        if time.monotonic()-t0 > 3600:
            raise TimeoutError("Finite check limit")

    sizes, changes, extended, grid, details = [], [], [], [], []
    seen = 0
    for q, n in order(jobs(), reverse):
        tick()
        b = t.Boxes(q, n, reverse, tick)
        assert b.visited == comb(n+q-1, q-1)
        if n <= 34:
            sizes.extend(boxes_at_size(q, n, b, reverse))
            for m, left, right, outcome in b.indeterminate:
                changes.append(dict(q=q, n=n, m=m, left=text(left), right=text(right), result=outcome))
        if q == 3 and n in EXTENDED:
            for m in order(EXTENDED[n], reverse):
                z = row_for(q, n, m, b)
                r = n-z["d"]
                face = t.normalized(b.index[(n-r,0,r)], q, r)
                extended.append(dict(**z, face_low=face.low, face_high=face.high))
        if 4 <= n <= {3:10, 4:9, 5:6}[q]:
            total, rows, extra = cost_grid(q, 3 if q == 3 else 2, n, b, reverse, tick)
            grid.extend(rows)
            details.extend(extra)
            seen += total
        print(q, n, len(b.index), len(b.sizes), seen, round(time.monotonic()-t0,2), flush=True)
        del b
    tick()
    result = {
        "boxes": (sizes, ("q", "n","m")),
        "extended": (extended, ("q", "n","m")),
        "costs": (grid, ("q", "n","m"))}
    if changes:
        result["changes"] = changes, ("q", "n","m","left")
    if details:
        result["details"] = details, ("q", "n","m","h")
    print("Boxes", len(sizes), "terms", sum(x["terms"] for x in sizes),
          Counter(x["smaller"] for x in sizes), "at powers",
          Counter(x["smaller"] for x in sizes if x["power"]),
          "compression", sum(x["comp_above"] for x in sizes), len(changes),
          "extended", len(extended))
    print("Cost grid", seen, sum(x["total"] for x in grid),
          {k:sum(x[k] for x in grid) for k in BINS})
    names = set()
    total = 0
    for label, (rows, keys) in sorted(result.items()):
        length, used = store(label, rows, keys, write)
        total += length
        names.update(used)
        assert total < 32*1024*1024
    assert names == {f.name for f in METRICS.glob("tiltcut_prism_*.csv")}
    tick()
    print("Seconds", time.monotonic()-t0)


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--write", action="store_true", help="only for initial record")
    parser.add_argument("--reverse", action="store_true")
    args = parser.parse_args()
    main(args.reverse, args.write)
