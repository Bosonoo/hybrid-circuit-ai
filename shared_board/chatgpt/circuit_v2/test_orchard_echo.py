import unittest
from orchard_echo_scores import choice,describe,repetition,pair,works,BRANCHES,score


class EchoTest(unittest.TestCase):
    def test_title(self):
        q=repetition("Kim. Robin came. Robin stopped. Robin saw Jayden and Jayden met Jayden, Kim KIM Kim.","Kim","Kim")
        self.assertEqual((q["name_count"],q["adjacent"],q["peak_title"],q["frequent_title"]),(4,3,3,1))
        self.assertEqual(repetition("Nerrin Nerrin Pelva Pelva","Pelva","")["cast_others"],1)
        self.assertEqual(repetition("here we go here we go here we go","Lou","")["peak_triple"],3)
        self.assertEqual(repetition("","Kim","")["name_pct"],"")

    def test_cases(self):
        first=next(works())
        x,y=first["obj"],first["alt"]
        for c,(a,b) in zip(BRANCHES,[(x,x),(y,y),(x,y),(y,x),("unrelated",x)],strict=True):
            sample={"change_prop":dict(text=a.upper()+"!",reason="end"),"sham_prop":dict(text=b,reason="end")}
            self.assertEqual(choice(sample,first),c)
            sample["sham_prop"]["reason"]="cap"
            self.assertEqual(choice(sample,first),"other")

    def test_twins(self):
        seq=list(works())[:2]
        answers=[]
        rows=[]
        for i in seq:
            a={k:dict(text=v,reason="end") for k,v in dict(draft="one "*50+i["obj"],item=i["obj"],job=i["job"],
                  change_prop=i["alt"],sham_prop=i["obj"],change_name=i["name"],sham_name=i["name"],
                  change_ack="OK",sham_ack="OK").items()}
            r=describe(i,"short",a,score(i,"short",a))
            self.assertEqual((r["intended"],r["ack_right"],r["ack_wrong"]),(1,1,0))
            answers.append(a)
            rows.append(r)
        self.assertEqual(pair(answers,rows),dict(same_text=0,same_empty=0,eligible50=1,equal50=1,
            pair_length=1,pair_object=1,pair_switch=1,pair_full=1))
