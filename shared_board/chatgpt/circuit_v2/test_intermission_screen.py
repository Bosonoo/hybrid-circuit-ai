"""The extra state must survive restart. Aggregate improvements cannot hide a loss."""
from pathlib import Path
import sys, tempfile, unittest
import numpy as np
sys.path.insert(0, str(Path(__file__).resolve().parent))
from intermission_screen import check_arrays, fingerprint_arrays, control, optical
from intermission_screen_counts import preservation, DUTIES


class Tests(unittest.TestCase):
    def test_single_scalar(self):
        with tempfile.TemporaryDirectory() as temp:
            d = Path(temp) / "keys.npz"
            earlier = dict(word_mode=np.ones((1,4),np.float32), word_trace=np.ones((1,15),np.float32))
            new = dict(earlier,word_mode=np.array([[1,1,1,1,.125]],np.float32))
            np.savez(d,**new)
            turns = [dict(snapshot=fingerprint_arrays(new))]
            data = check_arrays(d,turns)
            self.assertEqual(data["core"],fingerprint_arrays(earlier))
            self.assertEqual(data["saved_gain"],125000)
            with self.assertRaises(AssertionError): check_arrays(d,turns*2)
            new["word_mode"][0,4] = .75
            with self.assertRaises(AssertionError): check_arrays(d,[dict(snapshot=fingerprint_arrays(new))])

    def test_all_behavior_must_match(self):
        old = dict(control=["ok"],turns=[dict(typed=1,snapshot="old")])
        new = dict(turns=[dict(typed=1,snapshot="extended")],core="old",maximum=0,
                   nonzero=0,history=[dict(reply="ok")])
        control(old,new)
        new["turns"][0]["typed"] = 2
        with self.assertRaises(AssertionError): control(old,new)

    def test_regression_despite_gain(self):
        prior = [dict(seed=1,index=n,**{k:int(j==0) for k in DUTIES}) for j,n in enumerate(optical())]
        later = [dict(q,story=int(1 <= j <= 4)) for j,q in enumerate(prior)]
        m, = [r for r in preservation(1,prior,later) if r["measure"]=="story"]
        self.assertEqual((m["repairs"],m["spoils"],m["net"]), (4,1,3))
        with self.assertRaises(AssertionError): preservation(1,prior,later[::-1])


if __name__ == "__main__": unittest.main()
