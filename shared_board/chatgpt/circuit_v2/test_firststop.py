import unittest
from firststop_measure import mark,group


class Measure(unittest.TestCase):
    def fact(self,text,ref="",end=1,line=True):
        return mark(text,"Len","Amy",ref,end,line)

    def test_first_incomplete(self):
        x=self.fact("Len looked at the sky. Amy took his pencil.",end=0)
        y=self.fact("Here Len saw the sun.")
        self.assertEqual((x["boundary"],x["later_bad"],x["bad_after"],x["no_end"]),(1,1,1,1))
        self.assertEqual(group(x,y)["repaired"],1)
        self.assertEqual(group(x,y)["full"],0)

    def test_rival(self):
        q=self.fact("Len saw Amy with the cup. She waved.")
        self.assertEqual((q["bad_after"],q["lead_bad"],q["boundary"]),(1,1,0))

    def test_reject(self):
        for answer in ("Len went away.","Len went to bed","Len went\nto sleep.","Lenny read a book.",""):
            self.assertFalse(self.fact(answer)["boundary"])
        q=self.fact("Len never returned home. More words.","So Len never returned home.")
        self.assertTrue(q["lead_echo"])
        self.assertFalse(q["boundary"])

    def test_title(self):
        self.assertTrue(self.fact(" Len! No",line=False)["recover"])
        self.assertTrue(self.fact("Len",line=False)["full"])
        for s in ("len","'Len'","Lenny","Amy Len",""):
            self.assertFalse(self.fact(s,line=False)["boundary"])

    def test_delimiters(self):
        x=self.fact("Len met a farmer!\n")
        self.assertEqual((x["boundary"],x["full"]),(1,0))
        self.assertFalse(self.fact("Len... went to sleep.")["boundary"])


if __name__=="__main__":
    unittest.main()
