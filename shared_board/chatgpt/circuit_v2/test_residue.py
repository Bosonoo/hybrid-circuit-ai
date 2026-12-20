import unittest
from residue_scores import reduce_cases


class PendingDifferences(unittest.TestCase):
    def group(self,j,cold,hot):
        return [dict(target=i,page=j,cold=a,live=b,solo=i if a else (i+1)%3,
              later=i if b else (i+1)%3) for i,(a,b) in enumerate(zip(cold,hot,strict=True))]

    def test_crossover(self):
        a=self.group(22,(1,1,1),(0,1,1))
        b=self.group(31,(1,0,1),(1,1,1))
        s=reduce_cases(a+b)
        self.assertEqual([s[k] for k in ("losses","gains","retained","net","trios")],[1,1,4,0,0])

    def test_no_page(self):
        self.assertEqual(reduce_cases([])["groups"],0)

    def test_do_not_mix(self):
        a=self.group(22,(1,1,1),(0,1,1))
        a[1]["page"]=19
        with self.assertRaises(AssertionError):
            reduce_cases(a)
