import itertools
import unittest
import barter_framing as f


class Framing(unittest.TestCase):
    def test_actual_sentences(self):
        tests = f.exam.all_cases()
        for i in range(0,192,8):
            f.check_world(tests[i:i+8])
        bad = tests[:8]
        wrong = list(bad[3]["questions"])
        wrong[0] = bad[2]["questions"][0]
        bad[3] = dict(bad[3], questions=tuple(wrong))
        with self.assertRaises(AssertionError):
            f.check_world(bad)

    def test_decoding(self):
        pair = f.exam.all_cases()[:2]
        for factor in ("counts","roles"):
            self.assertEqual(f.decode(factor,pair,15,15),[0,1,1,0])
            self.assertEqual(f.decode(factor,pair,5,15),[0,0,1,1])
            self.assertEqual(f.decode(factor,pair,0,0),[None]*4)
            with self.assertRaises(ValueError):
                f.decode(factor,pair,15,13)
        self.assertEqual(f.decode("operands",pair,15,15),[0,1,0,1])

    def test_patterns(self):
        for q in (0,1):
            for y in itertools.product((0,1,None),repeat=4):
                label = f.strategy(y,q)
                self.assertIn(label,f.KINDS)
                self.assertEqual(label=="outside",None in y)
                self.assertEqual(label=="role",y==(q,1-q,q,1-q))
                self.assertEqual(label=="first_in_transfer",y==(0,1,1,0))
                self.assertEqual(label=="second_in_transfer",y==(1,0,0,1))

    def test_transfer_order(self):
        # Always choose the first name in the transfer clause.
        g = tuple(((i>>1)^(i>>2))&1 for i in range(16))
        const = list(f.paired(g,"roles","fixed_order"))
        self.assertTrue(all(x!=y and ok and same and switch for x,y,ok,same,switch in const))
        rev = list(f.paired(g,"roles","reverse"))
        self.assertEqual(sum(a and b for a,b,*_ in rev),4)
        self.assertTrue(all(ok and not same and switch for _,_,ok,same,switch in rev))
        for change in f.CHANGES:
            v = list(f.paired([None]*16,"roles",change))
            self.assertEqual(len(v),8)
            self.assertTrue(all(not (a or b or ok) for a,b,ok,_,_ in v))

    def test_perfect_and_inverted(self):
        base = {(a,"familiar",0,k):tuple(f.expected(k,i) for i in range(16))
                for a in ("balanced","fork") for k in f.sq.FACTORS}
        for key, v in list(base.items()):
            if key[0]=="balanced" and key[-1]=="counts":
                base[key] = tuple(1-i for i in v)
        for r in f.crossed_results(base):
            if r["panel"] == "recast":
                continue
            self.assertEqual(r["prerequisites"],4)
            self.assertEqual(r["one_person_ready"],8 if r["arm"]=="fork" else 0)
            self.assertEqual(r["complete"],4 if r["arm"]=="fork" else 0)

    def test_public_recount(self):
        changes, strategies, groups = f.check()
        self.assertEqual(len(groups),12)
        by = {(r["arm"],r["panel"],r["change"],r["factor"]):r for r in changes}
        for r in groups:
            k = r["arm"], r["panel"], r["change"]
            self.assertLessEqual(r["prerequisites"],min(r["roles"],r["operands"]))
            self.assertLessEqual(r["one_person_ready"],2*r["prerequisites"])
            self.assertEqual(r["one_person"],by[(*k,"counts")]["both"])
            self.assertEqual(2*r["groups"],by[(*k,"roles")]["pairs"])
        self.assertEqual((len(changes),len(strategies)),(90,12))
        for row in changes:
            self.assertEqual(row["pairs"],sum(row[k] for k in ("same_valid","switch_valid","outside")))
            if row["needs_switch"]:
                self.assertEqual(row["switch_valid"],row["both"]+row["both_opposite"])
            else:
                self.assertEqual(row["same_valid"],row["both"]+row["both_opposite"])
        for row in strategies:
            self.assertEqual(sum(row[k]for k in f.KINDS),row["groups"])


if __name__ == "__main__":
    unittest.main()
