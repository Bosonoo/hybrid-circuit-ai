"""TURNBACK. A denied question never fetches the paper. An allowed one can."""
from pathlib import Path
import sys
import unittest
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
from turnback_page import fetch,charges
from turnback_short import Listener,overview,VERSIONS
from polarity_cell import Polarity
from inset_cell import Pins,ascii_light,sheets,Inset


class Alphabet:
    def encode(self,y):
        return [int(a)+8 for a in y[::2]][:9]


class Tests(unittest.TestCase):
    def test_neutral(self):
        def forbidden():
            raise ValueError("denied")
        assert fetch(torch.tensor([0.,-2.]),forbidden) is None
        with self.assertRaises(AssertionError):
            fetch(torch.tensor([1.,-1.]),forbidden)
        with self.assertRaises(ValueError):
            fetch(torch.tensor([2.,1.]),forbidden)

    def test_charge(self):
        events=[]
        def visit():
            events.append(1)
            return [9,0,3]
        self.assertEqual(fetch(torch.ones(12),visit),[9,0,3])
        self.assertEqual(len(events),1)

    def test_contact(self):
        from types import SimpleNamespace
        wires=Pins(torch.zeros(4096,32),Alphabet())
        obj=SimpleNamespace(wires=wires,selector=Polarity("ordered"))
        sample=ascii_light("Please do not wait.")
        x=Listener.sense(obj,sample)
        self.assertEqual(x.numel(),2)
        a=ascii_light("Please wait do not.")
        self.assertFalse(torch.equal(Listener.sense(obj,a),x))

    def test_optics(self):
        from types import SimpleNamespace
        wires=Pins(torch.zeros(4096,32),Alphabet())
        examples=dict(own=[ascii_light("A new term.")] * 12,
                      other=[ascii_light("Elsewhere.")] * 12,blank=[ascii_light("")] * 12)
        with torch.inference_mode():
            for mode in VERSIONS:
                actor=SimpleNamespace(field=Inset(),pins=wires,control=Polarity(mode))
                x=charges(actor,examples)
                self.assertEqual(len(x["regular"]),144)
                self.assertFalse(any(y["active"] for y in x["regular"] if y["view"]=="blank"))


if __name__=="__main__":
    unittest.main()
