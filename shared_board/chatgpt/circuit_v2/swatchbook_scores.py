"""SWATCHBOOK. Bind both execution orders and private examiner to public aggregates."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from education_scores import w,report,b,indexed,has
import swatchbook_run as run
from tokenizers import Tokenizer
import swatchbook_grade as grade
from test_swatchbook_public import table
import test_swatchbook_public as p


def emit():
    t=defaultdict(list)
    home=report.DATA
    tok=Tokenizer.from_file(str(home/"v2books/edition1/alphabet.json"))
    inp=p.b.digest(run.practice_free([q["lines"]for q in p.deck()],b.encoder(home)))
    work=[]
    for group,name in (("education","shortexam"),("turntaking","extra"),
                       ("bluelift","shortexam"),("bluechat","shortexam")):
        for r in table(group,name):
            i,a,n=r["seed"],r["arm"],r["step"]
            if a in p.ARMS:work.append((i,a,n,r))
    for i,a,n,r in sorted(work):
        d=run.place(Path(),i,a,n)
        if not has(d/"exam.json"):continue
        key=p.tag(i,a,n)
        first,h=indexed(d/"exam.json")
        v=first["proof"]
        assert v["input"]==inp and v["original"]==r["first"] and v["writer"]==r["writer"]
        assert v["code"]=={s:w.digest(Path(__file__).with_name(s+".py"))for s in run.CODE}
        tape,y=indexed(d/"answers.json")
        assert v["tape"]==y
        if not has(d/"repeat.json"):
            t["cuts"].append(dict(**key,first=h,again="pending"))
            continue
        second,g=indexed(d/"repeat.json")
        assert v==second["proof"]and all(v[z]==num for z,num in key.items())
        t["cuts"].append(dict(**key,first=h,again=g))
        mask=w.read(home/f"v2seafoldcourse{i}"/"queries.json")["legal"]
        groups,flags=grade.check(tape,tok,mask,key)
        assert (v["traces"],v["flags"])==(p.b.digest(groups),p.b.digest(flags))
        t["sources"].append(dict(**key,first=h,again=g,proof=p.b.digest(v),
                           **{k:v[k]for k in ("input","writer","ticks","deck","tape","original","flags")}))
        for phase,record in (("exam",first),("repeat",second)):
            t["runs"].append(dict(**key,stage=phase,elapsed=record["elapsed"],heat=max(record["heat"])))
        t["groups"]+=groups
        t["outcomes"]+=flags
        vals=p.analyse(flags,key)
        assert dict(vals)==v["results"]
        for k,z in vals.items():t[k]+=z
    p.verify(t)
    for k,rows in t.items():
        for j in range(0,len(rows),768):
            report.output("swatchbook_%s_%03d.csv"%(k,1+j//768),rows[j:j+768])
    print("SWATCHBOOK",len(t["sources"]),len(t["outcomes"]),t["decisions"])


if __name__=="__main__":emit()
