"""Score every unconstrained reply, both changes in each pair and every intervention.

Source answers and token identities stay local. The exposure of a particular
seed to a few wording variations does not create additional independent trials.
"""
from collections import defaultdict
from pathlib import Path
import sys
import json
import math
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from refrain_cases import simple
from crosswire_cases import inputs,KEYS,TRIALS,DECKS,labels,CAP,CONTEXT,cuts,lock,signature
from crosswire_run import NATIVE,PHASES,settings,LOCK,POOL,alternates,digest
from rollcall_scores import alphabet,verify_pool,SheetAlphabet


class Code:
    def __init__(self,codec):
        self.codec=codec

    def tokens(self,x):
        return [i+8 for i in self.codec.encode(x).ids]

    def decode(self,v):
        return self.codec.decode([i-8 for i in v])


def load():
    p=Path("v2rollcallpool/sources.json")
    doc=report.read(p)
    codec=alphabet(report.DATA)
    pool=verify_pool(report.DATA,doc,codec)
    assert doc["items"]==POOL and lock(Code(codec),pool)==LOCK
    return doc,Code(codec),SheetAlphabet(report.DATA/"v2books/edition1/alphabet.json").mask.tolist()


def body(path,sha):
    assert digest(report.DATA/path)==sha
    return json.loads((report.DATA/path).read_bytes())


def outcome(v,w,other,code,mask):
    assert v["reason"] in ("end","limit")
    stop=v["reason"]=="end"
    y=v["ids"]
    assert len(y)<=CAP and stop==(len(y)<CAP) and all(i>=8 and mask[i] for i in y)
    text=code.decode(y)
    assert text==v["text"]
    return dict(correct=int(stop and simple(text)==simple(w)),surface=int(stop and text==w),
                spelling=int(stop and code.tokens(w)==y),opposite=int(stop and simple(text)==simple(other)),
                ended=int(stop),length=len(y),masked=v["blocked"])


def definition(form,cond):
    if form<2:
        if "__" in cond:
            return ("probe","plain",*cond.split("__"))
        return ("probe","plain",cond,"keep")
    context,kind,before,question=cond.split("__")
    return context,kind,before,question


def classify(folder,cfg,data,ref,deck,k,code,mask,t,meta):
    n=cfg["n"]
    rows=inputs(data["pool"],deck,k)
    name=deck+"_"+k
    receipt=report.read(folder/(name+".json"))
    assert receipt["config"]==signature(cfg) and receipt["deck"]==deck and receipt["attribute"]==k
    doc=body(folder/(name+".private"),receipt["source"])
    lengths=[len(code.tokens(r["text"])) for r in rows]
    assert lengths==doc["lengths"]
    assert set(doc["results"])=={str(form)+"_"+c for form,c in labels(n)}
    assert len(doc["results"])==receipt["blocks"]
    stamp=dict(**meta,deck=deck,attribute=k)
    t["receipts"].append(dict(**stamp,groups=receipt["blocks"],source=receipt["source"],seconds=receipt["seconds"]))
    for policy,(r,p,x) in doc["interruption"].items():
        assert x>0 and all(math.isfinite(v) for v in (r,p,x))
        if policy in ("freeze_r","freeze_rp"):
            assert r==0
        if policy in ("freeze_p","freeze_rp"):
            assert p==0
        t["motion"].append(dict(**stamp,policy=policy,signed=r,rolling=p,remaining=x))
    grouping=defaultdict(list)
    for form,condition in labels(n):
        block=doc["results"][str(form)+"_"+condition]
        context,kind,stage,query=definition(form,condition)
        u,v,x=block["delta"]
        if query in ("freeze_r","freeze_rp"):
            assert u==0
        if query in ("freeze_p","freeze_rp"):
            assert v==0
        assert x>0 and all(math.isfinite(z) for z in (u,v,x))
        assert len(block["out"])==12
        if form<2 and condition in NATIVE:
            assert [a["greedy"] for a in ref[name+str(form)+"_"+condition]]==block["out"]
        for j,candidate in enumerate(block["out"]):
            expected=j^int(kind=="apply")
            good=outcome(candidate,rows[expected]["expected"],rows[expected^1]["expected"],code,mask)
            aligned=int(lengths[j]==lengths[j^1])
            row=dict(**stamp,condition=condition,form=form,index=j,aligned=aligned,**good)
            t["answers"].append(row)
            grouping[condition].append(row)
    panels={}
    for cond,block in grouping.items():
        context,kind,stage,query=definition(block[0]["form"],cond)
        if context!="probe":
            continue
        base=grouping["user"]
        restore=grouping["restore"]
        assert len(block)==len(base)==len(restore)==24
        pairs=sum(a["correct"]*b["correct"] for a,b in zip(block[::2],block[1::2]))
        summary={key:sum(r[key] for r in block) for key in ("correct","surface","spelling","opposite","ended","masked")}
        equal=[r for r in block if r["aligned"]]
        result=dict(**summary,n=24,pairs=pairs,gained=sum(a["correct"]>b["correct"] for a,b in zip(block,base)),
                    lost=sum(a["correct"]<b["correct"] for a,b in zip(block,base)),
                    aligned=len(equal),aligned_hits=sum(r["correct"] for r in equal),
                    aligned_other=sum(r["opposite"] for r in equal),
                    against_restore=summary["correct"]-sum(r["correct"] for r in restore),
                    donor_gain=summary["opposite"]-sum(r["opposite"] for r in restore))
        result["adequate"]=int(result["correct"]>=18 and result["pairs"]>=8)
        panels[cond]=result
        t["answers_by_role"].append(dict(**stamp,condition=cond,**result))
        if deck=="original" and k=="name":
            selected=[]
            for a,b in zip(block,base,strict=True):
                assert a["index"]==b["index"] and a["form"]==b["form"]
                old=ref[name+str(a["form"])+"_user"][a["index"]]
                assert len(old["many"])==32
                if not b["correct"] and old["many"][0]>max(old["many"][1:]):
                    selected.append(a)
            t["recoveries"].append(dict(**stamp,condition=cond,n=len(selected),
                         recovered=sum(x["correct"] for x in selected),surface=sum(x["surface"] for x in selected),
                         spelling=sum(x["spelling"] for x in selected)))
    correction={}
    for context in CONTEXT:
        for stage,query in cuts(n):
            if context=="clear" and stage!="keep":
                continue
            a,b=[grouping["__".join((context,y,stage,query))] for y in ("apply","consider")]
            assert len(a)==len(b)==12
            stats=dict(n=12,changed=sum(r["correct"] for r in a),kept=sum(r["correct"] for r in b),
                    refused_change=sum(r["opposite"] for r in a),took_idea=sum(r["opposite"] for r in b),
                    both=sum(r["correct"]*s["correct"] for r,s in zip(a,b)))
            stats["ok"]=int(stats["both"]>=9)
            t["edits"].append(dict(**stamp,context=context,interruption=stage,question=query,**stats))
            correction[context,stage,query]=stats
    return panels,correction


def verdict(roles,stage,question):
    intervention="user" if stage==question=="keep" else stage+"__"+question
    rows=[groups[intervention] for groups,x in roles.values()]
    base=[groups["user"] for groups,x in roles.values()]
    corrections=[c[context,stage if context=="delayed" else "keep",question]
                 for p,c in roles.values() for context in CONTEXT]
    names=roles["original","name"][0]
    delta=names[intervention]["correct"]-names["user"]["correct"]
    false=max(row["opposite"]-b["opposite"] for row,b in zip(rows,base))
    lost=max(row["lost"] for row in rows)
    change=min(q["both"] for q in corrections)
    useful=int(delta>=4 and lost<=2 and false<=1)
    hit=min(q["correct"] for q in rows)
    pairs=min(q["pairs"] for q in rows)
    return dict(interruption=stage,question=question,change=delta,most_lost=lost,extra_intrusions=false,
                min_correct=hit,min_pairs=pairs,min_twin=change,benefit=useful,
                whole=int(hit>=18 and pairs>=8 and change>=9))


def inspect(arm,phase,i,course,code,mask,t):
    label=phase+arm+str(i)
    folder=Path("v2crosswire"+label)
    if not (report.DATA/folder/"settings.json").is_file():
        return
    old=Path("v2rollcall"+label)
    ref=report.read(old/"result.json")
    truth=body(old/"rows.private",ref["private"])
    cfg=report.read(folder/"settings.json")
    assert cfg==settings(arm,i,phase,course,ref)
    meta=dict(arm=arm,phase=phase,seed=i)
    t["settings"].append(dict(**meta,config=signature(cfg),reference=ref["private"],n=cfg["n"],
                   pool=cfg["pool"],cap=cfg["cap"],lock=cfg["lock"],**cfg["source"]))
    panels={}
    receipts={}
    for deck in DECKS:
        for k in KEYS:
            name=deck+"_"+k
            path=folder/(name+".json")
            if (report.DATA/path).is_file():
                panels[deck,k]=classify(folder,cfg,course,truth,deck,k,code,mask,t,meta)
                receipts[name]=digest(report.DATA/path)
    if not (report.DATA/folder/"complete.json").is_file():
        return
    assert len(panels)==6 and report.read(folder/"complete.json")==receipts
    for a,b in cuts(cfg["n"]):
        d=verdict(panels,a,b)
        t["decisions"].append(dict(**meta,**d))
    for kind in alternates(cfg["n"]):
        if not kind.startswith("give_"):
            continue
        for (deck,k),(p,_) in panels.items():
            q=p[kind]
            t["exchange"].append(dict(**meta,deck=deck,attribute=k,condition=kind,
                      donor=q["opposite"],extra_donor=q["donor_gain"],change=q["against_restore"],
                      transfer=int(q["opposite"]>=6 and q["against_restore"]<=-4)))


def emit():
    course,code,mask=load()
    t=defaultdict(list)
    for arm in TRIALS:
        for phase in PHASES:
            for i in (1,2,3):
                inspect(arm,phase,i,course,code,mask,t)
    print("CROSSWIRE",len(t["settings"]),len(t["receipts"]),len(t["answers"]),len(t["decisions"]))
    for k,rows in t.items():
        if k=="answers":
            for j in range(0,len(rows),2500):
                report.output("crosswire_answers_"+str(1+j//2500).zfill(2)+".csv",rows[j:j+2500])
        elif rows:
            report.output("crosswire_"+k+".csv",rows)


if __name__=="__main__":
    emit()
