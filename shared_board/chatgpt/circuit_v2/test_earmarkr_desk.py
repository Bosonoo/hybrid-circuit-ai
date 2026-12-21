"""Direct delivery, real page and common safety must survive independently."""
import unittest
from hashlib import sha256
from earmarkr_desk_scores import select,score_direct
from earmarkr_desk import verify_view
from notepad_desk import QUIET
from twins_cases import line


def request(field,word):
    return dict(first=field,complete=True,down=0,opened=field,owner=1,submitted=int(field!=2),
                early=0,double=0,page_calls=0,presses=0,total_raw=0,typed=0,moving=0,wrong=0,
                quiet=QUIET,output=sha256(word.encode("ascii")).hexdigest(),delivery={"clean":1})


class Desk(unittest.TestCase):
    def test_first(self):
        e=dict(visible="a",first=1,initial=[.1,.8,.1],owner=1)
        n=dict(image="a",initial=1,menu=[.1,.8,.1],observed=1)
        verify_view(e,n)
        with self.assertRaises(AssertionError):
            verify_view(e,dict(n,image="b"))

    def test_look(self):
        r={"hero":"Tas"}
        me=dict(item=0,start=1,available=1)
        someone=dict(me,item=1)
        direct=request(0,line(r,0))
        switch=request(0,line(r,1))
        chat=request(1,r["hero"])
        quiet=request(2,"")
        def score(x,y=quiet):
            return score_direct(r,me,someone,direct,dict(direct=x,chat=chat,cancel=y),switch)
        self.assertEqual(score(direct)["exchange"],1)
        self.assertEqual(score(direct)["clean"],1)
        for mistake in [dict(page_calls=1),dict(first=3),dict(delivery={"clean":0}),
                        dict(submitted=0),dict(double=1),dict(wrong=1)]:
            self.assertEqual(score(dict(direct,**mistake))["direct"],0)
        self.assertEqual(score(direct,dict(quiet,moving=1))["clean"],0)

    def test_gate(self):
        a=dict(start=30,direct=21,chat=30,available=32,cancel=32,distinct=8,both=5,
               switch=4,safe=32)
        b={k:dict(a,direct=14) for k in ("prior","cut","parent","previous")}
        scan=dict(confirmed=3,complete=2,unsafe=0,edits=0,held=0,other_error=0)
        self.assertEqual(select(a,b,scan)["all_checks"],1)
        for bad in (dict(confirmed=2),dict(complete=1),dict(edits=1)):
            self.assertEqual(select(a,b,dict(scan,**bad))["all_checks"],0)
        self.assertEqual(select(a,dict(b,previous=dict(a,direct=16)),scan)["all_checks"],0)


if __name__=="__main__":
    unittest.main()
