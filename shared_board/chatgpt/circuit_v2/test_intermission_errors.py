"""Synthetic boundary cases for the secondary tracing code."""
from pathlib import Path
import sys,unittest
sys.path.insert(0,str(Path(__file__).resolve().parent))
from intermission_errors import classify,source


class ErrorTest(unittest.TestCase):
    def trial(self,q,y,idx,raw=None,values=None):
        bank=[88,3,9,-1,-1,12,34,3,-1,-1,65,3,-1,-1,-1]
        return classify(q,values or bank,y,raw or y,idx,y)

    def test_end(self):
        a=self.trial([12,34,3],[3],[1])
        self.assertEqual((a['first_error'],a['value_at_error'],a['raw_stop']),(0,1,1))
        b=self.trial([12,34,3],[12,34,56,3],[7,8,0,1])
        self.assertEqual((b['first_error'],b['required_stop'],b['base_same']),(2,1,1))

    def test_mix(self):
        a=self.trial([12,34,3],[88,3],[2,1])
        self.assertEqual((source(a['branch']),a['selected_matches'],a['values_exact']),('first',1,1))
        b=self.trial([12,34,3],[88,3],[7,1])
        self.assertEqual((source(b['branch']),b['selected_matches'],b['values_exact']),('middle',0,1))
        c=self.trial([12,34,3],[12,34,3],[7,8,1],[98,34,3])
        self.assertEqual((c['wrong_raw'],c['first_error']),(0,-1))

    def test_sixth_and_missing(self):
        v=[88]*5+[12,34,56,78,90]+[34]*5
        z=self.trial([12,34,56,78,90,3],[12,34,56,78,90,91,3],[7,8,9,10,11,12,1],values=v)
        self.assertEqual((z['value_at_error'],z['values_exact'],z['lexical_end']),(-1,1,0))
        self.assertEqual(self.trial(None,[3],[1])['values_exact'],-1)
        with self.assertRaises(AssertionError):
            self.trial([12,34,3],[3],[17])


if __name__=='__main__':
    unittest.main()
