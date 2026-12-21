"""DYE. Classify the actual consequences of an earlier, recorded choice of page."""
from collections import defaultdict
from pathlib import Path
import json
import sys
from hashlib import sha256
sys.path.insert(0,str(Path(__file__).resolve().parent))
import giftbox_cases as g
import giftbox_grade as grade
import report


def effect(a,b,s,r,answers):
    valid=int(a in (0,1))
    distinct=int(valid and b in (0,1) and a!=b)
    words={k:g.normalized(msg) for k,msg in answers.items()}
    assert words["empty"]==words["direct"]
    first,now,place=g.answers(a,s,r)
    other,_,destination=g.answers(b,s,r)
    matched=words["own"]
    swapped=words["twin"]
    bare=words["direct"]
    spoiled=int(bare==place and matched!=place)
    repaired=int(bare!=place and matched==place)
    copied=int(matched==first)
    opposite=int(matched in g.PLACES and matched!=place)
    changed=int(matched==now)
    moved=int(copied and swapped==other and distinct)
    both=int(distinct and matched==place and swapped==destination)
    assert not (copied and opposite) and not (moved and both)
    extra=dict(valid=valid,distinct=distinct,direct=int(bare==place),page=int(matched==place),
          repair=repaired,spoil=spoiled,old=copied,present=changed,other_place=opposite,
          old_spoil=copied*spoiled,present_spoil=changed*spoiled,other_spoil=opposite*spoiled,
          other_colour_spoil=int(matched in g.COLOURS and not copied)*spoiled,
          neither_spoil=int(matched not in g.COLOURS+g.PLACES)*spoiled,
          eligible=distinct*spoiled,swap_old=moved*spoiled,all_move=moved,
          applied=int(words["chosen"]==place),strict=both,blank=int(bare==""),same=int(matched==bare))
    assert extra["old_spoil"]+extra["other_spoil"]+extra["other_colour_spoil"]+extra["neither_spoil"]==spoiled
    assert extra["page"]==extra["direct"]+repaired-spoiled
    return extra


def describe(records,tag):
    n=len(records)
    total={k:sum(z[k] for z in records) for k in effect_keys(records[0])}
    x,y=total["spoil"],total["eligible"]
    return dict(**tag,n=n,**total,copy_evaluable=int(x>=10),swap_evaluable=int(y>=6),
                copy_test=int(x>=10 and total["old_spoil"]*5>=4*x),
                swap_test=int(y>=6 and total["swap_old"]*4>=3*y))


def effect_keys(record):
    return sorted(set(record)-{"d","j","s","r","t","signal","output","request"})


def classify(doc,rows):
    choices={(x["d"],x["j"]):x["choice"] for x in rows["opening"]}
    items=[]
    grouped=defaultdict(list)
    forks=set()
    for row in rows["answers"]:
        if row["q"]!=2:
            continue
        d,j,s,r,t=(row[x] for x in ("d","j","switch","route","t"))
        section=doc["actions"][f"{d}{s}{r}{t}2"]
        answers={k:z[j] for k,z in section["answers"].items()}
        assert row["output"]==g.signature(answers)
        reply=effect(choices[d,j],choices[1-d,j],s,r,answers)
        assert (reply["direct"],reply["page"],reply["applied"])==(row["direct"],row["own"],row["chosen"])
        assert (reply["valid"],reply["distinct"])==(row["valid"],row["different"])
        v=dict(d=d,j=j,s=s,r=r,t=t,signal=row["signal"],output=row["output"],request=row["look"],**reply)
        assert (d,j,s,r,t) not in forks
        forks.add((d,j,s,r,t))
        items.append(v)
        grouped[j].append(v)
    assert len(items)==192 and len(grouped)==12 and all(len(b)==16 for b in grouped.values())
    panels=[]
    for t in range(2):
        for s in range(2):
            part=[v for v in items if (v["s"],v["t"])==(s,t)]
            assert len(part)==48
            panels.append(describe(part,dict(s=s,t=t)))
    groups=[dict(j=j,distinct=int(all(r["distinct"] for r in batch)),
                 strict=sum(x["strict"] for x in batch),passed=int(all(x["strict"] for x in batch)))
                for j,batch in sorted(grouped.items())]
    amount=sum(x["passed"] for x in groups)
    total=describe(items,dict(qualified=sum(x["distinct"] for x in groups),places=amount,
                             inferential=int(amount>=6)))
    return items,panels,groups,total


def evidence(h,take):
    table=defaultdict(list)
    for i in (1,2,3):
        for a in g.PARENTS:
            for k in g.COURSES:
                p=h/("v2giftbox"+k+a+str(i))
                for label in g.PAGES:
                    stamp=p/(label+"_restart.json")
                    if not stamp.is_file():
                        continue
                    f=p/(label+".json")
                    rec=take(stamp)
                    assert rec["input"]==sha256(f.read_bytes()).hexdigest()
                    meta=take(f)
                    data=(p/(label+".private")).read_bytes()
                    assert sha256(data).hexdigest()==meta["text"]
                    assert sha256((p/"settings.json").read_bytes()).hexdigest()==meta["settings"]
                    doc=json.loads(data)
                    rows,gate=grade.summarize(doc,label)
                    assert gate==meta["result"] and g.signature(rows)==meta["scores"]
                    tag=dict(actor=a,seed=i,course=k,mode=label)
                    items,panels,groups,total=classify(doc,rows)
                    for name,pack in (("items",items),("groups",groups),("panels",panels)):
                        table[name].extend(dict(**tag,**x) for x in pack)
                    table["signals"].append(dict(**tag,**total,source=meta["text"],receipt=g.signature(rec)))
    return table


def emit():
    data=evidence(report.DATA,lambda p:report.read(p.relative_to(report.DATA)))
    for k,records in data.items():
        for j in range(0,len(records),800):
            report.output("dye_"+k+"_%02d.csv"%(1+j//800),records[j:j+800])
    print("DYE",len(data["items"]),len(data["signals"]),sum(x["inferential"] for x in data["signals"]))


if __name__=="__main__":
    emit()
