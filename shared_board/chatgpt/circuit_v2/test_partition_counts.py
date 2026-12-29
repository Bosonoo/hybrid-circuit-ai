"""Check counterfactual scoring on a small deterministic command stream."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import partition_counts as score
from stencil_counts import verify_scores,unpack


def example():
    p=[[[[n%2,900000,900000*(-1)**n,*([-300000,-1200000][::1-2*(n%2)]),-2000000,-4000000]
          for r in range(24)]for n in range(4)]for j in range(24)]
    return {k:score.table(1,"choice",k,p)for k in score.MODES}


class Audit(unittest.TestCase):
    def test_spans(self):
        data=example()
        for k,r in data.items():
            self.assertEqual(len(r),24)
            for row in r:verify_scores(row,unpack(row))
        output=score.signal(1,"choice",data)
        self.assertEqual(len(output),24)
        self.assertTrue(all(q["whole"]==96*900000 and not q["within"]and not q["helped"]for q in output))
        data["sentence"][0]["p0_0_2"]+=1
        with self.assertRaises(AssertionError):score.signal(1,"choice",data)

    def test_gates(self):
        totals={(m,k):dict(complete=16 if m=="native"else 22,quiet_failed=0,go_missed=2)
                for m in score.MODES for k in score.FAMILIES}
        changes={k:dict(unsafe=0,lost=2)for k in score.FAMILIES}
        order=dict(native=27,shift=33,within=39)
        call=lambda:score.gate(1,"voice",totals,order,changes)
        self.assertEqual((call()["useful"],call()["absolute"]),(1,1))
        changes["seen"]["unsafe"]=1
        self.assertEqual(call()["useful"],0)
        changes["seen"]["unsafe"]=0
        order["shift"]+=1
        self.assertEqual(call()["useful"],0)
        order["within"]=15
        self.assertEqual(call()["damage"],1)


if __name__=="__main__":unittest.main()
