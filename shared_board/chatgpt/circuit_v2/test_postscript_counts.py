"""Exercise the public POSTSCRIPT verifier without a writer or private material."""
from pathlib import Path
import unittest
from unittest.mock import patch
import postscript_counts as pc


class PostscriptTest(unittest.TestCase):
    def test_report_tables(self):
        # Check the values as a reader sees them, including conditional losses.
        tables = pc.verify()
        totals, pairs = tables["summary"], tables["paired"]
        observed = [[cell.strip() for cell in line.strip("|").split("|")]
                    for line in Path(__file__).with_name("POSTSCRIPT.md").read_text("utf8").splitlines()
                    if line.startswith(("| 1 ·", "| 2 ·"))]
        full, selected, crosses = [], [], []
        for seed in (1, 2):
            for panel, remote in pc.PAIRS.items():
                name = f"{seed} · {panel.title()} → {remote.title()}"
                start = totals[seed, "register", panel, "recent"]
                end = totals[seed, "register", panel, "remote"]
                full.append([name] + [f"{start[k]} → {end[k]}" for k in ("note", "effect", "whole")])
                r = pairs[seed, "register", panel, "delay", 1]
                selected.append([name, str(r["n"]), f"{r['lost']} / {r['repaired']}",
                                 str(r["new_note_loss"]), str(r["prefix_loss"])])
            for k, title in (("note", "exact notes"), ("effect", "correct effect"),
                             ("whole", "complete histories")):
                crosses.append([f"{seed} · {title}"] + [str(totals[seed, "cross", "four", c][k])
                               for c in ("remote", "writer", "association", "recent")])
        self.assertEqual(observed, full + selected + crosses)

    def test_same_and_prefix(self):
        a = dict(words=10,pieces=6,reply="long",first_period=4,effect=1,note=0,internal=1,facts=1,later=1)
        shorter = dict(a,pieces=4,words=7,reply="short",effect=0,note=1)
        z = pc.changes(a,shorter,dict(prefix=4))
        self.assertEqual((z["new"],z["lost"],z["shorter_prefix"],z["shared_period"]),(1,1,1,1))
        self.assertEqual(pc.changes(a,shorter,dict(prefix=0))["shorter_prefix"],0)
        self.assertEqual(pc.changes(a,a,dict(prefix=6))["same"],1)
        for b,t in ((shorter,5),(a,2),(dict(a,reply="different"),6)):
            with self.assertRaises(AssertionError):
                pc.changes(a,b,dict(prefix=t))

    def test_exclusions_and_repairs(self):
        a = dict(words=11,pieces=6,reply="long",first_period=4,effect=1,note=0,internal=1,
                 facts=1,later=1,raw_end=1,via_end=0)
        b = dict(a,words=6,pieces=4,reply="other",effect=0,note=1,via_end=1)
        c = dict(b,later=0)
        pairs = [(a,b),(c,a)]
        data = [(x,y,pc.changes(x,y,dict(prefix=1))) for x,y in pairs]
        full, selected = pc.paired(data,0),pc.paired(data,1)
        self.assertEqual((full["n"],full["lost"],full["repaired"],full["new_note_loss"]),(2,1,1,1))
        self.assertEqual((selected["n"],selected["lost"],selected["repaired"]),(1,1,0))
        self.assertEqual((full["old_twice"],selected["old_twice"]),(17,22))
        self.assertEqual(pc.paired(data[1:],1)["lost_after_twice"],-1)

    def test_duplicate_and_missing(self):
        with self.assertRaises(ValueError):
            pc.index([{"j":2},{"j":2}],("j",))
        def skip(rows):
            def changed(k,name):
                it = rows(k,name)
                if (k,name) == ("changes","postscript"):
                    next(it)
                yield from it
            return changed
        with patch.object(pc,"rows",skip(pc.rows)),self.assertRaises(KeyError):
            pc.verify()

    def test_changed_observation(self):
        r = next(pc.rows("items","postscript"))
        data = pc.sources()
        for bad in (dict(reply="different"),dict(effect=1-r["effect"]),dict(form=9),
                    dict(empty=1-r["empty"]),dict(first_period=r["pieces"]+1)):
            with self.assertRaises(AssertionError):
                pc.check_item(dict(r,**bad),data)


if __name__ == "__main__":
    unittest.main()
