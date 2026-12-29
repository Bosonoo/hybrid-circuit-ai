"""The first winning source alone is never an answer grade."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
import teller_counts as c


def one():
    return dict(role="route",n=3,k=5,mode="native",before="same_state",solo=112,goal=78,proposal=78,
        request=54,gaps=66,margin=7423,quality=90,trace=123,site=2,selected=1,confidence=882,
        quiet_drive=2,route_drive=999,exam=13,repeat=13,branch=7,initial=78,sequence=223,
        stop=1,invalid=0,spoken=1,raw=1,quiet=0,exact=1)


class TestTeller(unittest.TestCase):
    def test_same_answer_changed_source(self):
        q=one()
        x=c.pair("route",q,dict(q,mode="both",branch=0))
        self.assertEqual((x["correct"],x["winner"],x["changed"],x["spoil"]),(1,1,0,0))

    def test_same_start_wrong_ending(self):
        q=one()
        x=c.pair("route",q,dict(q,mode="advance",sequence=12,exact=0))
        self.assertEqual((x["spoil"],x["changed"],x["first_new"],x["difference"]),(1,1,0,-1))

    def test_no_activity_is_correct_when_held(self):
        q=dict(one(),quiet=1,spoken=0,raw=0,exact=0)
        x=c.pair("quiet",q,dict(q,mode="both",quiet=0,invalid=1,raw=1))
        self.assertEqual((x["spoil"],x["spoke"],x["attempted"]),(1,0,1))

    def test_control_failure(self):
        q=one()
        for field in ("before","request","solo","margin","trace","quality","selected"):
            with self.assertRaises(AssertionError):c.pair("route",q,dict(q,mode="relay",**{field:"wrong"}))
        with self.assertRaises(AssertionError):c.pair("route",q,dict(q,mode="same",proposal=3))


if __name__=="__main__":unittest.main()
