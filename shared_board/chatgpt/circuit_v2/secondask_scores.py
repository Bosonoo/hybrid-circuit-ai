"""Regenerate SECONDASK from stored model emissions, with no raw wording exported."""
from collections import defaultdict
from hashlib import sha256
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from secondask import (ORDER,IDEAS,PROMPTS,works,settings,filekey,public,archive)
from spindle_train import ALPHABET
from ribbon_port import SheetAlphabet

CONDITIONS=(("briefbase","bare"),("equalres","bare"),("balladlarge","bare"),("balladlarge","once"))


def group(rows):
    groups=defaultdict(dict)
    for r in rows:
        key=tuple(r[v] for v in ("mode","history","memory","text","first"))
        part=groups[key]
        assert (r["rank"],r["index"]) not in part
        part[r["rank"],r["index"]]=r
    for key,part in groups.items():
        mode,history,memory,text,first=key
        k=1 if history=="stub" else 3
        order=next(x for x in ORDER if x[0]==first)
        score=dict(mode=mode,history=history,memory=memory,text=text,first=first,n=12,levels=k)
        assert len(part)==12*k
        for j,v in enumerate(order[:k],1):
            panel=[part[j,i] for i in range(12)]
            assert all(r["field"]==v for r in panel)
            score[v]=sum(r["exact"] for r in panel)
            score["contacts"+str(j)]=panel[0]["contacts"]
            score["remain"+str(j)]=sum(r["kept"] for r in panel) if panel[0]["kept"]>=0 else -1
            score["cleared"+str(j)]=sum(r["kept"]==0 for r in panel) if panel[0]["kept"]>=0 else -1
            if v=="obj":
                score["twins"]=sum(a["exact"] and b["exact"] for a,b in zip(panel[::2],panel[1::2],strict=True))
        if k==3:
            score["all"]=sum(all(part[j,i]["exact"] for j in (1,2,3)) for i in range(12))
        yield score


def effects(rows):
    key={(r["mode"],r["history"],r["memory"],r["text"],r["first"]):r for r in rows}
    def count(field,order="obj",memory="plain",text="full",history="draft"):
        return sum(key[length,history,memory,text,order][field] for length in IDEAS)
    order=count("job","job")-count("job")
    out=dict(n=24,job_first=count("job","job"),job_second=count("job"),order_delta=order,
             order_gate=int(order>=3),obj_first=count("obj"),obj_second=count("obj","job"),
             immediate_job=count("job","job",history="stub"),immediate_obj=count("obj",history="stub"),
             brief_job=count("job",text="brief"),brief_obj=count("obj","job",text="brief"),
             all_obj_first=count("all"),all_job_first=count("all","job"),paired=count("twins"))
    if any(x["memory"]=="hold" for x in rows):
        job=count("job",memory="hold")-count("job")
        obj=count("obj",memory="hold")-count("obj")
        empty=count("obj")-count("obj",memory="empty")
        out.update(hold_gain=job,hold_obj=obj,empty_loss=empty,
                   hold_gate=int(job>=3 and obj>=-1),empty_gate=int(empty>=3))
    return out


def verify(reader,mask,cases,raw,parents,trial,length):
    slots=("plain","hold","empty") if trial=="once" else ("plain",)
    found={}
    for r in raw:
        tag=tuple(r[k] for k in ("history","memory","text","first","rank","index"))
        assert tag not in found
        out=r["reply"]
        ids=out["ids"]
        assert all(8<=j<4096 and bool(mask[j]) for j in ids)
        assert out["text"]==reader.decode([j-8 for j in ids])
        assert len(ids)<=24 and (out["reason"]=="end" or (out["reason"]=="limit" and len(ids)==24))
        found[tag]=r
    for index,item in enumerate(cases):
        n=min(32,len(reader.encode(item[length]).ids))
        for history in ("draft","stub"):
            for memory in slots:
                for words,p in PROMPTS.items():
                    for order in ORDER:
                        contacts=0
                        for rank,field in enumerate(order if history=="draft" else order[:1],1):
                            r=found.pop((history,memory,words,order[0],rank,index))
                            contacts+=len(reader.encode(p[field]).ids)
                            assert contacts==r["contacts"] and field==r["field"]
                            kept=-1 if trial=="bare" else (0 if memory=="empty" else n if memory=="hold"
                                                            else min(n,max(0,32-contacts)))
                            assert kept==r["kept"]
                            if (history,memory,words,order[0])==("draft","plain","full","obj") and rank<=2:
                                assert r["reply"]==parents[index][("item","job")[rank-1]]
    assert not found


def emit():
    from tokenizers import Tokenizer
    root=report.DATA
    alphabet=root/"v2books/edition1/alphabet.json"
    if not alphabet.exists():
        return
    assert sha256(alphabet.read_bytes()).hexdigest()==ALPHABET
    tok=Tokenizer.from_file(str(alphabet))
    mask=SheetAlphabet(alphabet).mask
    sets=defaultdict(list)
    cases=list(works())
    for phase in ("prior","after"):
        for i in (1,2,3):
            for family,m in CONDITIONS:
                key=filekey(family,i,m,phase)
                path=Path(key.replace("v2spindle","v2secondask",1))
                meta=dict(phase=phase,model=family,seed=i,trial=m)
                panel=[]
                for length in IDEAS:
                    if not (root/path/(length+".json")).is_file():
                        continue
                    src=report.read(path/(length+".json"))
                    originals,stamp,cfg=archive(root,family,i,m,phase,length)
                    report.read(Path(key)/(length+".json"))
                    report.read(Path(key)/"settings.json")
                    assert src["settings"]==dict(**settings(family,i,m,phase,cfg["origin"]),mode=length,input=stamp)
                    raw_file=(root/path/(length+".private")).read_bytes()
                    assert src["hash"]==sha256(raw_file).hexdigest()
                    raw=json.loads(raw_file)
                    assert public(length,raw)==src["rows"]
                    errs=src["errors"]
                    assert 1<=len(errs)<=2 and (len(errs)==1 or errs[0]>0)
                    sets["replays"].append(dict(**meta,mode=length,bulk_errors=errs[0],
                             retry_errors=errs[1] if len(errs)>1 else "",accepted=int(errs[-1]==0),
                             elapsed=src["seconds"],raw=src["hash"],source=stamp["responses"],
                             weights=cfg["origin"]["sha256"],settings=report.FILES[(path/(length+".json")).as_posix()]))
                    if errs[-1]:
                        assert not raw
                        continue
                    verify(tok,mask,cases,raw,originals,m,length)
                    for r,v in zip(src["rows"],raw,strict=True):
                        proof=sha256(v["reply"]["text"].encode()).hexdigest()
                        sets[phase+str(i)].append(dict(**meta,**r,hash=proof))
                    panel.extend(group(src["rows"]))
                if panel:
                    sets["panels"].extend(dict(**meta,**x) for x in panel)
                    if len({x["mode"] for x in panel})==2:
                        sets["gates"].append(dict(**meta,**effects(panel)))
    for k,rows in sets.items():
        if rows:
            report.output("secondask_"+k+".csv",rows)
    print("SECONDASK",len(sets["replays"]),"replays",len(sets["gates"]),"complete fits")


if __name__=="__main__":
    emit()
