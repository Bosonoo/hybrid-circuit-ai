"""Spelling is graded on both a submitted and an unsubmitted opening."""
from pathlib import Path
import sys
import unittest
from copy import deepcopy
sys.path.insert(0,str(Path(__file__).resolve().parent))
import sidetrack_review as r


class Examine(unittest.TestCase):
    def test_double(self):
        from unittest.mock import patch
        with patch.object(r,"line",return_value="His pen."):
            data={"changed":"New","second":0}
            first=dict(ended=1,text=r.sig("His pen."),exact=1,route=1)
            change=dict(first,text=r.sig("New"+r.ENDS[0]))
            for ok in (0,1):
                raw=dict(start=dict(accepted=ok,item=0),choices=[dict(direct=x) for x in
                     (first,first,first,change)])
                frozen=deepcopy(raw)
                seen,facts=r.archived(raw,data)
                self.assertEqual(raw,frozen)
                self.assertEqual([x["credited"] for x in facts],[ok,ok,1])
                self.assertEqual(seen["choices"][0]["direct"],dict(first,exact=ok))
                self.assertEqual(seen["choices"][3]["direct"],change)
                changed=deepcopy(raw)
                changed["choices"][0]["direct"]["text"]=r.sig("different")
                with self.assertRaises(AssertionError):
                    r.archived(changed,data)


if __name__=="__main__":
    unittest.main()
