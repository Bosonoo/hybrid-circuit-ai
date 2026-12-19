"""Only a timed, retained and safe comparison can support the clock mechanism."""
from copy import deepcopy
from unittest import TestCase

import ballad_scores as probe


def example():
    c={key:True for key in ("origin","length","parts","batch","peak","optimizer","precision","brief",
                              "interval","clip","warm","data","alphabet","shares","stop","answers")}
    c.update(kind="stanza",seed=1,first=True,size="medium",count=18143136,target=18000)
    b=dict(first={"x":4},config=c,step=18000,run="stanzawide1",repeat=True,
           mixed=540,scope=219,reworded=247,wait=30,old=set(),new=set(),risk={2},promise=set(),start=set())
    b["study"]=dict(development=False,restart=True,paired=6,grounded=5,long=8,short=11,
                    ask=11,listed=12,follow=1,both_late=2)
    a=deepcopy(b)
    a.update(run="cadenzawide1")
    a["study"]["paired"]=9
    a["config"]["kind"]="cadenza"
    return a,b


class TestBallad(TestCase):
    def test_effect_not_integrated_pass(self):
        x,y=example()
        v=probe.evaluate(x,y)
        self.assertTrue(v["clock_screen"])
        self.assertFalse(v["development"])
        x["study"]["paired"]=8
        self.assertFalse(probe.evaluate(x,y)["clock_screen"])

    def test_no_equal_dose_after_stop(self):
        for key,v in [("step",17000),("mixed",527),("reworded",240),("repeat",False)]:
            x,y=example()
            x[key]=v
            self.assertFalse(probe.evaluate(x,y)["clock_screen"],key)

    def test_no_offsetting_violations(self):
        for key in ("promise","risk","start","old","new"):
            x,y=example()
            y[key]={1}
            x[key]={2}
            self.assertFalse(probe.evaluate(x,y)["clock_screen"],key)

    def test_common_origin(self):
        x,y=example()
        x["first"]["x"]=3
        with self.assertRaises(AssertionError):
            probe.evaluate(x,y)

    def test_more_parameters_counted_separately(self):
        x,y=example()
        x["config"]["kind"]="stanza"
        y["config"]["kind"]="rivet"
        y["config"]["count"]=17942432
        self.assertEqual(probe.evaluate(x,y)["clock_screen"],"")
