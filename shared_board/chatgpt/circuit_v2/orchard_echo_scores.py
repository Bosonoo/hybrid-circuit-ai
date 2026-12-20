"""Descriptive ORCHARD diagnostics. No passage, decoded name or sequence leaves private storage."""
from collections import Counter,defaultdict
from hashlib import sha256
from itertools import groupby
from pathlib import Path
import json
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
from refrain_cases import words,simple
from spindle_cases import works,score,IDEAS,REPLIES
from orchard_cases import extra

NAMES={d["name"].lower() for fn in (works,extra) for d in fn()}
BRANCHES=("keep_both","change_both","reversed","intended","other")
TOKEN=re.compile(r"[a-z]+(?:'[a-z]+)?",re.I)


def repetition(text,name,prompt):
    name=name.lower()
    seq=words(text)
    runs=[len(list(group)) for w,group in groupby(seq) if w==name]
    grams=Counter(zip(seq,seq[1:],seq[2:]))
    ignore=set(words(prompt))|{name}
    probes=Counter()
    prev=0
    for j,m in enumerate(TOKEN.finditer(text)):
        t=m[0]
        gap=text[prev:m.start()]
        if (j and not re.search(r"[.!?\n\r]",gap) and t.istitle()
                and len(t)>=4 and t.lower() not in ignore):
            probes[t.lower()]+=1
        prev=m.end()
    count=sum(runs)
    return dict(nwords=len(seq),name_count=count,name_pct=100*count/len(seq) if seq else "",
                adjacent=max(runs,default=0),cast_others=len((set(seq)&NAMES)-{name}),
                frequent_title=sum(n>=3 for n in probes.values()),peak_title=max(probes.values(),default=0),
                peak_triple=max(grams.values(),default=0))


def choice(answers,item):
    def get(k):
        r=answers[k+"_prop"]
        if r["reason"]!="end":
            return "?"
        return {item["obj"]:"a",item["alt"]:"b"}.get(simple(r["text"]),"?")
    return {"aa":"keep_both","bb":"change_both","ab":"reversed",
            "ba":"intended"}.get(get("change")+get("sham"),"other")


def describe(item,mode,answers,r):
    draft=answers["draft"]["text"]
    rec=repetition(draft,item["name"],item[mode])
    assert rec["nwords"]==r["nwords"] and rec["name_count"]==r["person"]
    c=choice(answers,item)
    assert (c=="intended")==bool(r["switch"])
    ack=r["get_change_ack"]*r["get_sham_ack"]
    n=rec["nwords"]
    return dict(**rec,**{b:int(b==c) for b in BRANCHES},acks=ack,
                empty=int(n==0),length=int(n>=1200 if mode=="long" else 15<=n<=180),
                ack_wrong=ack*(1-r["switch"]),ack_right=ack*r["switch"],
                object_alone=int(r["item"]>0 and r["alternative"]==0),
                both_names=r["get_change_name"]*r["get_sham_name"],
                both_returned=r["get_item"]*r["get_job"])


def pair(answers,rows):
    assert len(answers)==len(rows)==2
    a,b=[z["draft"]["text"] for z in answers]
    x,y=map(words,(a,b))
    enough=min(len(x),len(y))>=50
    def two(k):
        return rows[0][k]*rows[1][k]
    return dict(same_text=int(a==b),same_empty=int(a==b==""),eligible50=int(enough),
                equal50=int(enough and x[:50]==y[:50]),pair_length=two("length"),
                pair_object=two("object_alone"),pair_switch=two("intended"),
                pair_full=two("object_alone")*two("intended"))


def panel(answers,rows,items,mode):
    assert len(answers)==len(rows)==len(items)==12
    detail=[]
    pairs=[]
    for j,(z,r,item) in enumerate(zip(answers,rows,items,strict=True)):
        assert j==r["index"]==item["index"] and set(z)=={"draft",*REPLIES}
        assert sha256(z["draft"]["text"].encode()).hexdigest()==r["proof"]
        expected=score(item,mode,z)
        assert all(r[k]==v for k,v in expected.items())
        detail.append(describe(item,mode,z,r))
        if j%2:
            other=items[j-1]
            assert other["name"]==item["name"] and other["obj"]==item["alt"] and other["alt"]==item["obj"]
            pairs.append(pair(answers[j-1:j+1],detail[j-1:j+1]))
    totals={b:sum(r[b] for r in detail) for b in detail[0]
            if b not in ("name_pct","adjacent","peak_title","peak_triple","frequent_title","cast_others")}
    totals.update({k:sum(p[k] for p in pairs) for k in pairs[0]})
    for b in ("adjacent","peak_title","peak_triple","frequent_title","cast_others"):
        totals["max_"+b]=max(r[b] for r in detail)
    for k in ("frequent_title","cast_others"):
        totals["with_"+k]=sum(r[k]>0 for r in detail)
    totals["max_name_pct"]=max((r["name_pct"] for r in detail if r["nwords"]),default="")
    assert sum(totals[k] for k in BRANCHES)==12 and totals["acks"]==totals["ack_wrong"]+totals["ack_right"]
    return detail,pairs,totals


def emit():
    import report
    from spindle_match import ARMS
    from orchard_run import ALL,EXTRA
    out=defaultdict(list)
    for seed in (1,2,3):
        for arm in ARMS:
            for v in ALL:
                for task in (*IDEAS,*EXTRA):
                    root="v2spindleafter" if v=="original" and task in IDEAS else "v2orchard"+v
                    sub=Path(root+arm+str(seed))
                    file=sub/(task+".json")
                    if not (report.DATA/file).is_file():
                        continue
                    receipt=report.read(file)
                    raw=(report.DATA/sub/(task+".private")).read_bytes()
                    assert receipt["mode"]==task and receipt["sha256"]==sha256(raw).hexdigest()
                    assert receipt["config"]==sha256((report.DATA/sub/"settings.json").read_bytes()).hexdigest()
                    items=list((works if task in IDEAS else extra)())
                    single,pairs,summary=panel(json.loads(raw),receipt["rows"],items,task.removeprefix("x"))
                    meta=dict(arm=arm,view=v,seed=seed,mode=task)
                    out["single"].extend(dict(**meta,index=i,**a) for i,a in enumerate(single))
                    out["pairs"].extend(dict(**meta,pair=i,**a) for i,a in enumerate(pairs))
                    out["panels"].append(dict(**meta,**summary))
    for k,x in out.items():
        report.output("orchard_echo_"+k+".csv",x)
    print("ORCHARD descriptive",len(out["panels"]),"panels")


if __name__=="__main__":
    emit()
