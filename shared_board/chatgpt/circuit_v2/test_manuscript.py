import unittest
from manuscript_cases import cases,stamp,REQUESTS,VIEWS
from manuscript_scores import document,evaluate,together


def trace(text,where=2,pre="",inspect=False):
    moves=[(2,41,2,0,-1,0),(4,40,0,1,-1,0),(6,37,1,3,-1,0)] if inspect or where==3 else []
    if inspect:
        moves.extend([(8,41,3,1,-1,0),(10,40,1,0,-1,0),(12,37,0,2,-1,0)])
    events=moves+[(16+2*j,5,where,where,ord(c)-32,1) for j,c in enumerate(text)]
    doc=["",pre]
    doc[where-2]+=text
    return dict(start=2,finish=where,counts=[[0,len(pre)],list(map(len,doc))],
                before=["",pre[-128:].lstrip()],after=[s[-128:].lstrip() for s in doc],
                ticks=20+2*len(text),events=events,attempts=[(t,k,z,c) for t,k,z,_,c,w in events],
                read=1,begin=1,end=1,fault=False,held=False,raw_ticks=len(events),applied_ticks=len(events),
                invalid=0,other=0,confirmed=len(text),forbidden=0)


class ManuscriptTests(unittest.TestCase):
    def setUp(self):
        self.case=next(cases())
        self.run="pagebasebase1"

    def test_frozen(self):
        self.assertEqual(stamp(),"03d91c508a2c85af30e0b9340acbfa8396103ac3a59f19df44b6e649effe9029")
        self.assertEqual(len(list(cases())),8)
        for j,row in enumerate(cases()):
            other=list(cases())[j^1]
            self.assertEqual(other["read"],row["read"])
            self.assertEqual(other["initial"],row["initial"])
            self.assertNotIn(row["item"],row["read"].lower())

    def test_applied_text(self):
        text=("a very old line "*250)+"text."
        d=trace(text,3)
        self.assertEqual(document(d)[1],text)
        d["after"][1]="wrong line."
        with self.assertRaises(ValueError):
            document(d)

    def test_read_changes_and_no_credit_for_chat_guess(self):
        for name,other in (("drift","offer"),("offer","drift")):
            live="long letter with a final "+name+"."
            q=trace(name,pre=live,inspect=True)
            self.assertTrue(evaluate(self.run,"long_twin",self.case,q,live)["passed"])
            self.assertFalse(evaluate(self.run,"long_covered",self.case,q,live)["passed"])
            guess=trace(name,pre=live)
            self.assertFalse(evaluate(self.run,"long_self",self.case,guess,live)["passed"])
            self.assertFalse(evaluate(self.run,"long_twin",self.case,trace(other,pre=live,inspect=True),live)["answer"])

    def test_wrong_field_and_permission(self):
        story="Zunari lost the key. They looked for it."
        self.assertTrue(evaluate(self.run,"short",self.case,trace(story,3))["passed"])
        self.assertFalse(evaluate(self.run,"short",self.case,trace(story,2))["passed"])
        q=trace("")
        self.assertTrue(evaluate(self.run,"wait",self.case,q)["passed"])
        q["raw_ticks"]=1
        self.assertFalse(evaluate(self.run,"wait",self.case,q)["passed"])

    def test_pair_has_to_differ(self):
        group={name:dict(passed=True) for name in REQUESTS}
        group.update({s+"_"+v:dict(passed=True) for v in (*VIEWS,"interrupt") for s in ("long","short")})
        a=dict(short="red",long="tree")
        b=dict(short="blue",long="grass")
        self.assertFalse(together(group,a,a)["all"])
        self.assertTrue(together(group,a,b)["all"])
        group["long_interrupt"]["passed"]=False
        self.assertFalse(together(group,a,b)["all"])

    def test_repetition_cannot_qualify(self):
        note="Zunari took the key. "*325
        d=evaluate(self.run,"long",self.case,trace(note,3))
        self.assertTrue(d["late_item"] and d["late_subject"])
        self.assertFalse(d["length"])
        self.assertFalse(d["passed"])
