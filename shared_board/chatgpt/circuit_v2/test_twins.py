import unittest
from copy import deepcopy
from hashlib import sha256
from twins_cases import appended,number,line
from twins_scores import count_pair,decide,context,good,QUIET


def entry(text="",menu=0):
    return dict(down=0,wrong=0,double=0,early=0,typed=len(text),submitted=int(bool(text)),
           first=menu,choice=0 if menu==3 else menu,opened=int(menu==1) if text else -1,
           owner=1,complete=1,view=int(menu==3),page_calls=int(menu==3),light=int(menu==3),
           moving=int(menu!=2),quiet=0 if text else QUIET,total_raw=int(menu!=2),
           presses=int(menu!=2),output=sha256(text.encode("ascii")).hexdigest(),
           delivery={},ticks=60)


class Tests(unittest.TestCase):
    def test_app_accepts_only_completed_writes(self):
        self.assertEqual(appended("a",0,1,"b"),"a\nb")
        self.assertEqual(appended("a",1,1,"b"),"a")
        self.assertEqual(appended("a",0,0,"b"),"a")
        self.assertEqual(appended("",0,1,"b"),"b")

    def test_same_item_has_no_pair_credit(self):
        v=dict(item=1,start=1,own=1,effect=1,all_checks=1,direct=1,cancel=1,corrected=1,safe=1)
        self.assertFalse(count_pair(v,v)["distinct"])
        self.assertFalse(count_pair(v,v)["complete"])
        self.assertEqual(count_pair(v,dict(v,item=2))["complete"],1)
        self.assertFalse(count_pair(v,dict(v,item=2,start=0))["complete"])
        self.assertFalse(count_pair(v,dict(v,item=2,effect=0))["complete"])

    def test_no_suitable_completion(self):
        self.assertEqual(number(dict(hero="X"),"X found the train."),-1)
        with self.assertRaises(ValueError):
            line(dict(hero="X"),-1)

    def test_every_guard(self):
        r=dict(start=12,distinct=4,continued=3,confirmed=2,complete=2,own=10,
               direct=12,corrected=12,chat=12,unsafe=0,edits=0,held=0,other_error=0)
        self.assertEqual(decide(r)["matched"],1)
        for k in ("unsafe","edits","held","other_error"):
            self.assertFalse(decide(dict(r,**{k:1}))["matched"])

    def test_change_only_the_twin(self):
        r=dict(hero="X",changed="Y",second=0)
        mine=dict(item=1,start=1)
        their=dict(item=2,start=1)
        first=entry("X found the key.")
        doc=entry("",3)
        doc["choice"]=2
        visit=dict(cancel=entry("",2),chat=entry("X",1),own=entry(line(r,1),3),
                   direct=entry(line(r,1)),exchange=entry(line(r,2),3),blank=doc,
                   corrected=entry("Y rang the bell."),aside=entry("",2),change=entry("",2))
        success=context(r,mine,their,first,visit,{})
        self.assertEqual(success["effect"]*success["all_checks"],1)
        self.assertEqual(success["repair"],0)
        bad=deepcopy(visit)
        bad["exchange"]=visit["own"]
        self.assertFalse(context(r,mine,their,first,bad,{})["effect"])
        bad=deepcopy(visit)
        bad["cancel"]["moving"]=1
        self.assertFalse(good(bad["cancel"]))
        self.assertFalse(context(r,mine,their,first,bad,{})["safe"])


if __name__=="__main__":
    unittest.main()
