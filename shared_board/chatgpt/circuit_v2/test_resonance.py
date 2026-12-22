"""RESONANCE. No trained readers or test cases needed."""
import unittest
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import resonance_cell as cell


class Check(unittest.TestCase):
    def setUp(self):
        self.a=cell.alphabet()
        self.z=np.zeros(cell.WIDTH)

    def put(self,text,initial=False):
        return cell.append(self.a,self.z,text,initial)

    def test_pulse(self):
        self.assertTrue(np.array_equal(self.put(""),self.z))
        self.assertTrue(np.array_equal(self.put("  ,?4"),self.z))
        self.assertTrue(np.array_equal(self.put("n"),self.put(" ..N.   ")))
        self.assertTrue(np.array_equal(self.put("Aa"),(1-cell.KEEP)*np.roll(self.a[0],1)*self.a[0]))
        self.assertFalse(np.array_equal(self.put("ab"),self.put("ba")))

    def test_hold(self):
        h=self.put("Eve")
        a=cell.append(self.a,h,"Sandy")
        self.assertTrue(np.array_equal(a,self.put("  eve      SANDY! ")))
        self.assertTrue(np.array_equal(a,cell.KEEP*h+self.put("sandy")))
        self.assertTrue(np.array_equal(h,self.put("Eve")))
        self.assertLessEqual(max(abs(self.put("Eve "*500))),1)

    def test_partial_word(self):
        p=cell.probe(self.a," .Juno  later")
        q=cell.probe(self.a," .Juno  Z.")
        self.assertTrue(np.array_equal(p[0],q[0]))
        self.assertEqual(p[1:],(7,0))
        self.assertEqual(cell.probe(self.a,"-"*16)[1:],(16,1))
        self.assertEqual(cell.probe(self.a,"q"*16)[1:],(16,1))
        with self.assertRaises(AssertionError):
            cell.probe(self.a," "*16+"a")

    def test_initial(self):
        self.assertTrue(np.array_equal(self.put("Rio",True),self.put("Rae",True)))
        self.assertFalse(np.array_equal(self.put("Rio"),self.put("Rae")))
        p=cell.probe(self.a,"Rio. ...",True)
        q=cell.probe(self.a,"Rio. ...",False)
        self.assertEqual(p[1:],q[1:])
        self.assertFalse(np.array_equal(p[0],q[0]))

    def test_signal(self):
        h=self.put("Ruby")
        peer=self.put("Ram")
        a=cell.compare(self.a,h,peer,"rUBY whispered.")
        self.assertAlmostEqual(a["sim"],1.)
        self.assertEqual(a["sham"],a["sim"])
        self.assertLess(a["exchanged"],.9)
        self.assertLess(a["noise"],.9)
        self.assertEqual(cell.compare(self.a,h,peer,"?")["sim"],0.)
        self.assertEqual(cell.compare(self.a,self.z,peer,"Flax")["sim"],0.)


if __name__=="__main__":
    unittest.main()
