"""CROSSWIRE. Keep transfer, normalized speech, surface and correction separate."""
import unittest
from crosswire_scores import definition,outcome,verdict,labels,KEYS,DECKS,CONTEXT


class Symbols:
    def tokens(self,x):
        return [ord(a) for a in x]

    def decode(self,z):
        return "".join(chr(a) for a in z)


class Score(unittest.TestCase):
    def test_surface(self):
        s=Symbols()
        def answer(x):
            return outcome(dict(ids=s.tokens(x),text=x,reason="end",blocked=0),"Jane","Cara",s,[True]*128)
        self.assertEqual(answer("Jane")["spelling"],1)
        self.assertEqual(answer(" jane.")["correct"],1)
        self.assertEqual(answer(" jane.")["surface"],0)
        self.assertEqual(answer("Cara")["opposite"],1)

    def test_conditions(self):
        for n in range(3):
            for form,label in labels(n):
                context,task,left,right=definition(form,label)
                self.assertEqual(form==2,context in CONTEXT)
                self.assertEqual(form==2,task in ("apply","consider"))

    def test_correcting_cannot_be_skipped(self):
        roles={}
        for k in KEYS:
            for d in DECKS:
                data={"user":dict(correct=14,pairs=6,opposite=0,lost=0),
                     "freeze_p__keep":dict(correct=18,pairs=8,opposite=1,lost=2)}
                c={("clear","keep","keep"):dict(both=9),("delayed","freeze_p","keep"):dict(both=9)}
                roles[d,k]=(data,c)
        before=verdict(roles,"freeze_p","keep")
        self.assertEqual((before["benefit"],before["whole"]),(1,1))
        roles["fresh","object"][1]["delayed","freeze_p","keep"]["both"]=8
        self.assertEqual(verdict(roles,"freeze_p","keep")["whole"],0)
        roles["fresh","job"][0]["freeze_p__keep"]["lost"]=3
        self.assertEqual(verdict(roles,"freeze_p","keep")["benefit"],0)
