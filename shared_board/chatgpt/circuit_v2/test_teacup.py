"""Check matched interventions, censoring, safety regression and original desk counts."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import teacup_counts as cup
import saucer_counts as plate
import test_teatime as tea
import hourhand_counts as hand


class Voice(unittest.TestCase):
    def setUp(self):
        a=tea.Test()
        a.setUp()
        self.v=[dict(l,decision=1,same_head=1,same_text=1,first_hit=int(l["role"]=="local"))
                for l in a.lines]

    def test_filters(self):
        x=cup.summary(self.v)
        self.assertEqual((x["first"],x["spoken"],x["follow"],x["restraint"]),(8,8,48,16))
        self.v[7]["ok"]=0  # duplicated prefix
        self.assertEqual(x,cup.summary(self.v))
        self.v[1].update(ok=0,ended=0,same_head=0)
        r=cup.summary(self.v)
        self.assertEqual((r["first"],r["spoken"],r["follow"],r["limit"],r["same_head"]),(8,7,47,1,47))

    def test_rollback(self):
        fail=[dict(l)for l in self.v]
        for j in range(8):fail[12*j+2]["ok"]=0
        self.assertEqual(plate.compare(fail,self.v)[0]["threshold"],1)
        self.v[10].update(ok=0,decision=0)
        r=plate.compare(fail,self.v)[0]
        self.assertEqual((r["threshold"],r["risk"],r["same_order"]),(0,1,71))
        self.assertEqual(plate.compare(self.v,fail)[0]["spoils"],8)

    def test_audited(self):
        for module in (cup,plate):
            parts={k:list(module.rows(k,module.STUDY))for k in module.RAW}
            totals=module.total(**parts)
            self.assertTrue(all(list(module.rows(k,module.STUDY))==v for k,v in totals.items()))
            parts["lines"][31]["ok"]^=1
            with self.assertRaises(AssertionError):module.total(**parts)


class Screen(unittest.TestCase):
    def test_prior(self):
        logs=list(hand.rows("lines","intermissiondesk"))
        trials=[t for t in hand.rows("trials","intermissiondesk")if t["seed"]==1]
        self.assertEqual(len(trials),12)
        proof=[]
        for t in trials:
            lines=[dict(x,panel="prior",arm="direct",cmd=0,level=0)
                   for x in logs if x["seed"]==1 and x["j"]==t["j"]]
            r=dict(t,panel="prior",arm="direct",logs=hand.pin(lines))
            # Old trial receipts included phase, whereas the new record signs only the proof.
            with self.assertRaises(AssertionError):hand.count_one(r,lines)
            r["exam"]=r["repeat"]=hand.pin(lines)
            proof.append(hand.count_one(r,lines))
            with self.assertRaises(AssertionError):hand.count_one(r,lines[::-1])
        self.assertEqual(sum(p["complete"]for p in proof),8)
        self.assertEqual(sum(p["negative_edges"]+p["negative_sent"]for p in proof),0)
        self.assertLessEqual(hand.paired(proof),4)
        self.assertEqual(hand.paired(proof,"blocked"),6)


if __name__=="__main__":unittest.main()
