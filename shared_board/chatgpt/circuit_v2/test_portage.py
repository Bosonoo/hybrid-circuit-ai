"""Teacher tests. Reconstruct the transfer in chronological order."""
from pathlib import Path
import sys
import unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import portage_data as data
import portage_cases as task
import violin_cases as exam


class Task(unittest.TestCase):
    def test_gold(self):
        for j in range(64):
            task.control(j)
            scene=("Finn","Bill","watch","shop","white","green","house","mill")
            cols,places=scene[4:6],scene[6:8]
            flip=bool(j&4)
            position=dict(zip(cols,places[::-1] if flip else places))
            position["none"]=scene[3]
            first=cols[int(bool(j&2))]
            last=cols[0] if j&2 else cols[1]
            case="none" if j&16 else last
            belief=case if j&32 else last
            y=(cols[j%2],first,last,case,position[case],position[belief],position[cols[0]],position[first])
            self.assertEqual(y,tuple(task.answer(j,scene,q) for q in range(8)))
    def test_single_toggle(self):
        for i in range(1,4):
            for u in range(100):
                for k in range(4):
                    q,worlds,scene,question,pair=task.examples(i,u,k)
                    self.assertEqual((worlds[0]^worlds[1]).bit_count(),1)
                    self.assertNotEqual(pair[0][0],pair[1][0])
                    self.assertNotEqual(pair[0][1],pair[1][1])
                    self.assertTrue(all(p[0].endswith(question) for p in pair))
    def test_teacher_positions(self):
        vocab={"Prompt":[75,12],"A":[38],"Ab":[38,39]}
        x,y=[data.pack([("Prompt",w)],vocab.__getitem__) for w in ("A","Ab")]
        self.assertEqual(data.mismatch(x,y),((6,3,39),(6,39,3)))
        with self.assertRaises(AssertionError):
            data.mismatch(x,x)
    def test_keep(self):
        self.assertEqual(set(task.ROWS)&{6,7},set())
        self.assertEqual(len(set(data.previous.ROWS)-set(task.ROWS)),4)

if __name__=="__main__":
    unittest.main()
