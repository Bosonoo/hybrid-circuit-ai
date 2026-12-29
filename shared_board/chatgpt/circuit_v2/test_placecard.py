"""Check complete splits, paired labels, valid word positions and non-overlap."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from placecard_fit import torch,cases,targets,TRAIN,SETS,STEPS,HASH


class Contract(unittest.TestCase):
    def test_decks(self):
        for i in (1,2,3):
            self.assertEqual(cases.audit(i),HASH[i-1])
            self.assertEqual(len(cases.deck(i)),132)
            self.assertEqual(cases.deck(i)[:36],cases.reference.deck(i))
            for start in range(36,132,8):
                block=cases.deck(i)[start:start+8]
                self.assertEqual(len({x["turns"][0] for x in block}),1)
                self.assertEqual(len({x["location"] for x in block}),1)
                self.assertEqual(len({x["endpoint"] for x in block}),2)
                self.assertEqual(len({x["target"] for x in block}),1)

    def test_targets(self):
        for half in (0,1):
            new=cases.lessons(1)[half]
            data=cases.practice(1)[half][half::2]+new
            y=torch.tensor([t for _,t,_ in data])
            z=torch.tensor([u for _,_,u in data])
            results=[targets(a,y,z)for a in TRAIN]
            for labels,site in results:
                self.assertTrue(torch.equal(labels[:16],y[:16]) and torch.equal(site[:16],z[:16]))
                self.assertTrue(torch.equal(labels.eq(1),y.eq(1)))
            self.assertTrue(torch.equal(results[-1][0],y)and torch.equal(results[-1][1],z))
            self.assertTrue(torch.equal(results[1][0],y))
            self.assertEqual(int((results[0][0][16:]!=y[16:]).sum()),6)
            self.assertTrue(torch.equal(results[1][1],results[0][1]))
            self.assertEqual(int((results[1][1][16:]!=z[16:]).sum()),6)

    def test_sampling(self):
        s=cases.schedule(2)
        self.assertEqual(len(s),STEPS)
        for phase in range(4):
            part=s[phase*SETS:phase*SETS+SETS]
            self.assertEqual(sorted(part),[(k,phase%2)for k in range(SETS)])
        for b in cases.lessons(3):
            for q,y,idx in b:
                if idx>0:
                    self.assertIn(y,(3,4))
                    self.assertIn(cases.pattern.findall(q)[idx-1],cases.c.ITEMS)
                else:self.assertIn(y,(0,1))


if __name__=="__main__":
    unittest.main()
