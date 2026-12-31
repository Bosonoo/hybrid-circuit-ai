"""Full public audit exercises on a miniature endpoint with synthetic choices."""
from pathlib import Path
from collections import defaultdict
import sys
import unittest
sys.path.insert(0, str(Path(__file__).resolve().parent))
import replyseal as r
import replyseal_audit as v
import inkrelay_count as ink
import inkrelay_bounds as opt
import test_replyseal as mock


def dictionaries(rows):
    return [{k: str(x) for k, x in row.items()} for row in rows]


def fixture():
    methods = ("perfect", "zeros", "late", "early", "wrong", "rotate", "late")
    key = ("1", "named")
    original, _ = mock.fake("wrong")
    items, summaries, alignments = [], [], []
    out = defaultdict(list)
    for label, mode in zip(ink.LABELS, methods, strict=True):
        tag = dict(seed="1", arm="named", channel=label)
        a, b = mock.fake(mode)
        assert a == original
        for rec in b:
            rec.update(tag, permitted=rec["complete"], unmasked=rec["complete"])
        items.extend(b)
        service = [r.RESERVE[t["next_i"]][1] for t in a]
        words = [[ink.INVERSE[s, y] if y >= 0 else y for y in ink.decode(rec["complete"])]
                 for s, rec in zip(service, b, strict=True)]
        good = [x["middle"] for x in a]
        entries = [sum(y == (x if label == "conflict" else i) for i, y in enumerate(row))
                   for x, row in zip(good, words, strict=True)]
        target = [row[i] == i for i, row in zip(good, words, strict=True)]
        oracle = [i in row for i, row in zip(good, words, strict=True)]
        flat = sum(words, [])
        if label != "conflict":
            (fixed, shared, informed, envelope), _, certs = opt.assess(words, service)
            assert fixed == sum(entries)
        else:
            shared = informed = envelope = -1
            certs = {}
        for stage in v.STAGES:
            ref = dict(**tag, stage=stage, total=6210, direct=sum(entries), target=sum(target),
                       oracle=sum(oracle), target_pairs=ink.paired(target), oracle_pairs=ink.paired(oracle),
                       ties=flat.count(-3), stops=flat.count(-2), invalid=flat.count(-1),
                       valid=sum(x >= 0 for x in flat), all_right=entries.count(23),
                       none=entries.count(0), common=shared, service=informed, local=envelope)
            summaries.append(ref)
            for s, (n, base, valid, upper, mat, proof) in certs.items():
                val, p, l, h = proof
                alignments.append(dict(**tag, stage=stage, service=s, histories=n,
                     fixed=base, valid=valid, upper=upper, gain=val, matrix=ink.stamp(mat),
                     perm=ink.encode(p), **{f"u{i}":x for i,x in enumerate(l)},
                     **{f"v{i}": x for i,x in enumerate(h)}))
        if label != "conflict":
            r.analyze(tag, original, b, ref, out)
    return key, [{key: dictionaries(x)} for x in (original, items, summaries, alignments,
                   out["assignments"], out["subsets"], out["summary"], out["width"])]


class Auditing(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        cls.key, cls.sets = fixture()

    def test_labeled_control(self):
        a, b = v.check(self.sets, self.key)
        self.assertGreater(a, 996)
        self.assertGreater(b, 100)

    def test_injected_errors(self):
        for i, k in enumerate(("middle", "complete", "direct", "u9",
                               "after", "matrix", "choose", "left")):
            with self.subTest(i=i, field=k):
                target = self.sets[i][self.key][0]
                y = target[k]
                try:
                    if k == "complete":
                        target[k] = ink.encode([-1]*23)
                    elif k == "matrix":
                        target[k] = "a"*64
                    elif k == "left":
                        target[k] = "0"*23 if "1" in y else "1"*23
                    else:
                        target[k] = str(int(y)+1)
                    with self.assertRaises(AssertionError):
                        v.check(self.sets, self.key)
                finally:
                    target[k] = y


if __name__ == "__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    unittest.main()
