"""Validate one core, the two sensory overrides and evidence chain."""
import unittest
import assembly
from blink import Blink,Coast
from folio import Folio,inherited
from glance import Glance
from round_trip import RoundTrip
from signet import Signet


class FolioChecks(unittest.TestCase):
    def test_single(self):
        self.assertIs(assembly.architecture("rehearse_folio"),Folio)
        self.assertIs(Folio.__init__,Signet.__init__)
        self.assertIs(Folio.tick,Coast.tick)
        self.assertIs(Folio.currents,Blink.currents)
        self.assertIs(Folio.launch_sense,Glance.launch_sense)
        self.assertIs(Folio.observe_field,RoundTrip.observe_field)
        self.assertEqual(Folio.mro().count(RoundTrip),1)

    def test_mixed(self):
        base=dict(sha256="before",verified=True,seed=1,thresholds=True)
        old=dict(checkpoint_parent="rt",source="before",verified=True,seed=1,sha256="frozen",
                 dock_sha="motor",dimensions={"size":5})
        m=dict(old,sha256="later",stage="rehearse_folio",checkpoint_parent="s",signet="frozen",
              thresholds=True,neutral=[0.,0.],trace_gap=0.,weight_gap=0.,initial_gap=0.)
        def get(k,name):
            return {("rt","roundtrip.json"):base,("s","signet.json"):old}[k,name]
        self.assertIs(inherited(m,get),old)
        for patch in (dict(neutral=[.01,0.]),dict(sha256="later",source="wrong"),dict(signet="moved"),
                      dict(weight_gap=.0001),dict(dock_sha="other"),dict(seed=2),dict(initial_gap=1.)):
            with self.assertRaises(AssertionError):
                inherited(dict(m,**patch),get)


if __name__=="__main__":
    unittest.main()
