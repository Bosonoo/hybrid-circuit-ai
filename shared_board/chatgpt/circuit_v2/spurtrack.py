"""SPURTRACK. Reuse the MILEPOST writer, ancestor, optimizer and evaluations.
One extra second question from a duplicate of the same post-reply state.
"""
import argparse
import os
from pathlib import Path
import shutil
import subprocess
import sys
import time
from types import SimpleNamespace

sys.path.insert(0, str(Path(__file__).resolve().parent))
import spurtrack_cases as lessons
from spurtrack_cases import ARMS, old as base
from milepost import FRESH, LIMIT, m, o

DIGESTS = {
    "agree": (
        "e68ba565c369044b6d9241ef2c193f3777e6355417f987f34a414d86b03a9e55",
        "d0edbf9f6053b892275c333027349ff43cbd6be21c6b61ad4cb3ede7194bb68f",
        "562e8f4811cb407ff2ab04c391e0b1912fc9a2762b4ec7726cfa54b1fa237cb6",
    ),
    "vary": (
        "02ec99651e66d81a8d6756f7798bdf04ced133076ea8e6bc19ee9448b0e11575",
        "e010ee6f8e202bec9e4bb3af1038df14891a80bb2801942633e42bd8cbf33a2c",
        "607fd0caed6dcf516a0ddb9a89867fd41e1ec1976f3b027fc1171f5cd26e9fa4",
    ),
    "selection": (
        "3c3b69ab5a788ccdb73174a81055a598476494d1b38ade7eaa48e658c7eaf785",
        "11cc026cd044c65c5af6085ada3e148217513d6c54db11363843d15454a6f7f7",
        "97112e1766f1513c82c817ff06014d8d789792182c6c9dd86199c9359a8981f5",
    ),
    "cuts": (
        "f9cb387e53132a9c6a8726336d13183c73df1545f285c2c9f4c803aae98d54b8",
        "5b826032e7966956b1bf14012b956f1f97c41d11056c211310d60018910d04b7",
        "6a90382fc5321297ce863fad9d4997d1e54d5a4ad252254b5d89c0a81cadd582",
    ),
    "shared": (
        "544b77fd7ad75da37b47f776ac1e56ee8227d380361cb8e87acf64562bb4ba07",
        "de2192e1c76f8598169f86991b5718bb6bf45e13cf4ba1aac843e7f89e4492f7",
        "53b6167045410c36b4bef201885a7c2851765afe1f0c71674bceb4965ddec2df",
    ),
}
PINS = {k: DIGESTS[k] for k in ARMS}
ORDER = [(i, a) for i in (1, 2, 3) for a in (ARMS if i % 2 else ARMS[::-1])]
PHASES = ("check", "pre", "fit", "exam", "repeat")
CAP = 8 * 3600


def root(out):
    p = out/"v2spurtrack31"
    assert p.resolve() == p and p.parent == out
    return p


def dest(out, i, lesson):
    assert (i, lesson) in ORDER
    p = root(out)/str(i)/lesson
    assert p.resolve() == p and p.is_relative_to(out)
    return p


class Input(m.Input):
    def __init__(self, lesson):
        super().__init__("combined")
        assert lesson in ARMS
        self.lesson = lesson

    @property
    def COURSES(self):
        return PINS[self.lesson]

    def location(self, out, i, kind):
        assert kind == "after" and self.a == "combined"
        return dest(out, i, self.lesson)

    def make(self, src, i):
        both, info = lessons.build(src, i)
        assert info["exam"] == self.PANEL and info["original"] == m.base.COURSES[i-1]
        assert info["manifests"] == {a: v[i-1] for a, v in PINS.items()}
        assert all(info[k] == DIGESTS[k][i-1] for k in ("selection", "cuts", "shared"))
        data = both[self.lesson]
        g = data[2]
        rows = data.transpose(1, 2, 0, 3).reshape(-1, 3, lessons.v.c.WIDTH)
        return data, dict(info, manifest=self.COURSES[i-1], lesson=self.lesson,
                          examples=len({row.tobytes() for row in rows}),
                          tasks=[int((g == j).sum()) for j in (1, 2, 3)])


def install(source):
    t, r = base.install(source)
    def augment(original):
        def record():
            codes = original()
            for f in ("spurtrack", "spurtrack_cases"):
                assert f not in codes
                codes[f] = r.w.digest(Path(__file__).with_name(f+".py"))
            return codes
        return record
    t.scripts, r.scripts = map(augment, (t.scripts, r.scripts))
    assert base.o is o
    base.o = SimpleNamespace(**{**vars(o), "batch": batch})
    return t, r


def stated(ids, block):
    """The spoken service stays the same. The displayed origin comes from the mate."""
    legs = o.t.seats()[2]
    prompts = []
    for j, (first, second) in enumerate(block):
        x, s, _ = legs[second]
        other, same, _ = legs[block[j ^ 1][1]]
        assert legs[first][2] == x != other and same == s
        prompts.append(o.prompt(ids, o.named(other, s)))
    return prompts


def batch(clock, mask, ids, alphabet, block, archive, reverse):
    from seafold_read import freeze, torch
    # No teacher response, branch index or target token is sent to the recurrent update.
    def prior():
        return o.batch(clock, mask, ids, alphabet, block, archive, reverse)

    if not reverse:
        previous = prior()
    legs = o.t.seats()[2]
    lines = o.t.pack(ids, 2, 0)
    first = [list(lines[i]) for i, _ in block]
    proposals = dict()
    initial, _, post = o.reply(clock, mask, first)
    saved = [freeze(row) for row in post]
    redirect = stated(ids, block)
    proposals["redirect"] = o.reply(clock, mask, redirect, post.clone())[0]
    # Raw first-choice and raw stop diagnostics, always using the actual history
    # through the first answer. These unrestricted forks cannot enter scored state.
    raw = torch.ones_like(mask)
    service = [legs[k][1] for _, k in block]
    free = [[o.prompt(ids, f.format(o.label(y).lower())) for y in service] for f in o.ASK]
    named = [o.prompt(ids, o.named(*legs[b][:2])) for _, b in block]
    jobs = (("first", first), ("there", free[0]), ("take", free[1]),
            ("live", named), ("redirect", redirect))
    for k, queries in (reversed(jobs) if reverse else jobs):
        state = None if k == "first" else post.clone()
        proposals["raw_"+k] = o.reply(clock, raw, queries, state)[0]
    assert saved == [freeze(row) for row in post]
    if reverse:
        previous = prior()
    for j, row in enumerate(previous):
        assert initial[j] == row["replies"]["first"] and row["saved"] == saved[j]
        for k, _ in jobs:
            expected = proposals[k][j] if k == "redirect" else row["replies"][k]
            actual = proposals["raw_"+k][j]
            assert expected[:2] == actual[:2] == actual[2:4]
        row["extra"] = {k: values[j] for k, values in proposals.items()}
    return previous


def reserve(out):
    p = root(out)
    assert shutil.disk_usage(out).free >= 17*(1 << 30)
    amount = sum(f.stat().st_size for f in p.rglob("*") if f.is_file())
    assert amount <= 2*(1 << 30)
    return amount


def invoke(src, out, i, lesson, start, elapsed):
    import json
    folder = dest(out, i, lesson)
    assert not folder.exists()
    p = root(out)
    job = ORDER.index((i, lesson))
    receipts = [json.loads((p/f"cost{n}.json").read_text()) for n in range(job)]
    assert [(r["seed"], r["arm"]) for r in receipts] == ORDER[:job]
    def total():
        return elapsed + sum(row["used"] for row in receipts) + time.monotonic()-start
    reserve(out)
    raw = m.inputs(out, i, "combined")
    stages = {}
    for phase in PHASES:
        limit = 7200 if phase in ("exam", "repeat") else 3600
        args = [sys.executable, "-I", "-B", str(Path(__file__).resolve()),
                str(src), str(out), str(i), lesson, "--child", phase]
        left = min(limit, CAP-total())
        assert left > 0
        mark = time.monotonic()
        subprocess.run(args, input=raw, check=True, timeout=left)
        stages[phase] = time.monotonic()-mark
        assert stages[phase] < left
        size = reserve(out)
    assert (folder/"trips_repeat.json").is_file() and total() < CAP
    cost = dict(seed=i, arm=lesson, times=stages, used=time.monotonic()-start,
                running=total(), other=elapsed, size=size)
    with (p/f"cost{job}.json").open("x", encoding="utf8") as f:
        json.dump(cost, f, sort_keys=True)
    print("SPURTRACK", cost, flush=True)


if __name__ == "__main__":
    origin = time.monotonic()
    assert sys.flags.isolated and not sys.flags.optimize
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("src", type=Path)
    parser.add_argument("out", type=Path)
    parser.add_argument("i", type=int, choices=(1, 2, 3))
    parser.add_argument("arm", choices=ARMS)
    parser.add_argument("--elapsed", type=int, default=0)
    parser.add_argument("--child", choices=PHASES)
    args = parser.parse_args()
    src, out, i, a = args.src, args.out, args.i, args.arm
    assert src.resolve() == src and out.resolve() == out == Path(os.environ["CIRCUIT_V2_HOME"])
    assert 0 <= args.elapsed < CAP
    m.split(src, out)
    if args.child:
        assert args.child in m.base.PHASES
        study = install(Input(a))
        if args.child in ("exam", "repeat"):
            base.examine(study, src, out, i, args.child)
        else:
            study[0].run(src, out, i, "after", args.child)
    else:
        invoke(src, out, i, a, origin, args.elapsed)
