"""LEAFTURN. Record only digests and judgements, never generated passages."""
from collections import defaultdict
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tokenizers import Tokenizer
import report
import leafturn_blind as b
from test_leafturn_public import ORDER,RECORDS,GRADES,TITLES,totals


def collect():
    t=defaultdict(list)
    root=report.DATA
    home=Path("v2leafturn")
    path=home/"order.json"
    if not(root/home/"judged5.json").is_file():return t
    private=report.read(path)
    assert b.digest(root/path)==ORDER
    grades=[]
    for k in range(6):
        q=home/f"judged{k}.json"
        g=report.read(q)
        assert b.digest(root/q)==RECORDS[k]and g["case"]==k and g["order"]==ORDER
        grades.append(g["scores"])
    tok=Tokenizer.from_file(str(root/"v2books/edition1/alphabet.json"))
    for k,(j,d)in enumerate(b.GROUPS):
        for slot,key in enumerate(private["order"][k]):
            i,a=1+key//3,key%3
            ids,cut,token,panel=b.source(root,i,a,j,d,fn=lambda p:report.read(p.relative_to(root)))
            text=tok.decode([v-8 for v in ids])
            marks=dict(zip(GRADES[:-1],map(int,grades[k][slot]),strict=True))
            t["ratings"].append(dict(case=k,world=j,side=d,position=slot,seed=i,name=TITLES[a],
                token=token,text=b.sig(text),panel=panel,total=sum(list(marks.values())[:6]),cut=cut,**marks))
    totals(t)
    return t


def emit():
    t=collect()
    for k,v in t.items():report.output("leafturn_"+k+"_01.csv",v)
    print("LEAFTURN",len(t["ratings"]),len(t["panels"]),len(t["decision"]))


if __name__=="__main__":emit()
