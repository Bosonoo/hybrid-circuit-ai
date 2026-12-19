"""Offline, no training data needed."""
from pathlib import Path
import unittest
import numpy as np

import letterprint as lp
import letterprint_view as view
import ribbon_repeat as repeat


class MatchTests(unittest.TestCase):
    def test_cutoff_and_union(self):
        sentence=lp.words("A B C D E F g h i j k l m n O p")
        lengths,n,m=lp.spans({0:sentence},[sentence[:9],sentence[5:13],sentence[9:]])
        self.assertEqual((n,m),(3,24))
        self.assertEqual(lengths[0],[9,8,0,0,0,8]+[0]*10)
        self.assertEqual(lp.coverage(lengths[0]),[1]*13+[0]*3)
        self.assertEqual(sum(lp.coverage(lengths[0],9)),9)
        self.assertEqual(lp.last(sentence,"G"),7)
        self.assertEqual(lp.last(sentence,"xx"),0)

    def test_separate_turns(self):
        class Codec:
            @staticmethod
            def decode(ids):
                return " ".join(chr(65+j) for j in ids)
        a=np.array([0,1,22,3,2,32776,32777,32778,32779,32771,1,14,3,
                    2,32780,32781,32782,32783,32771],dtype="<u2")
        linked=list(lp.answers(a.tobytes(),Codec()))
        self.assertEqual(linked,[list("abcd"),list("efgh")])
        self.assertEqual(lp.spans({0:list("abcdefgh")},linked)[0][0],[0]*8)

    def test_nested_prefix(self):
        sentence=list("abcdwxyztuv")
        a,b,c=lp.spans({0:sentence,1:sentence[:8]},[sentence[:8],sentence])
        self.assertEqual(a[0][0],11)
        self.assertEqual(a[1][0],8)
        self.assertEqual((b,c),(2,19))
        self.assertEqual(lp.words("Cat's name.\nABC."),["cat's","name","abc"])

    def test_untrusted_text(self):
        t="</script>\nJessa & lantern"
        marked=view.proofread(t,dict(matches=[0,0,0]),0)
        self.assertIn("&lt;/script&gt;",marked)
        self.assertIn('class="person"',marked)
        self.assertIn('class="prop"',marked)
        rendered=view.render(dict(raw=t))
        self.assertEqual(rendered.count(b"</script>"),1)
        self.assertNotIn(b"</script>\\nJessa",rendered)

    def test_routing(self):
        d=Path("fictional")
        r=repeat.Repeat(d)
        self.assertEqual(Path(r),d)
        self.assertEqual(r/repeat.FIRST,d/repeat.SECOND)
        self.assertEqual(r/"v2books",d/"v2books")
        self.assertEqual(r/(repeat.FIRST+"1"),d/(repeat.FIRST+"1"))
