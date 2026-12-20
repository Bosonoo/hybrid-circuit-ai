"""V2ONSET. Conditional contacts on authenticated frozen ROLLCALL traces."""
from pathlib import Path
from collections import defaultdict
from hashlib import sha256
from statistics import median
import json
import re
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from book_affix import wiring
from rollcall_scores import (SheetAlphabet,signature,inputs,alphabet,TRIALS,KEYS,COMMON,
                             DECKS,PHASES,verify_pool,details,source,TOL)
from book_train import digest

ROOT=report.DATA


def align(codec,row,related):
    word=row["expected"]
    text=row["text"]
    places=list(re.finditer(r"\b"+re.escape(word)+r"\b",text))
    assert len(places)==1
    a,b=places[0].span()
    enc=codec.encode(text)
    assert text.isascii() and codec.decode(enc.ids)==text
    trace=[(t+8,lo,hi) for t,(lo,hi) in zip(enc.ids,enc.offsets,strict=True) if lo<b and hi>a]
    taught=[t for t,_,_ in trace]
    assert taught and trace[0][1]<=a and trace[-1][2]>=b
    expected=[k+8 for k in codec.encode(word).ids]
    assert codec.decode([j-8 for j in expected])==word
    head=taught[0]
    match=[(s==t) or (related[s]==t) for s,t in zip(taught,expected)]
    kind="same" if head==expected[0] else "paired" if match[0] else "different"
    return dict(size=len(expected),source_size=len(taught),opening=kind,
                span=min(trace[0][2],b)-a,requested=codec.encode(word).offsets[0][1],
                starts_before=int(trace[0][1]<a),equal_sequence=int(taught==expected),
                linked_sequence=int(len(taught)==len(expected) and all(match)),
                repeated_head=int(expected[0] in taught[1:]))


def prefix_needed(ranks):
    """Minimum number of non-stop contacts to supply. -1 means the stop failed."""
    assert len(ranks)>=2 and min(ranks)>0
    return -1 if ranks[-1]!=1 else max([0]+[j+1 for j,r in enumerate(ranks[:-1]) if r!=1])


def record(row,d):
    t=row["trace"]
    key=prefix_needed(t["printable"])
    raw=prefix_needed(t["rank"])
    wrong=d["first_loss"]
    assert (key==0)==bool(d["contacts"])
    assert key<0 or raw<0 or key<=raw
    assert not (key==1 and not wrong)
    return dict(exact=d["contacts"],free=d["correct"],literal=d["surface"],
                first_miss=wrong,leading=d["space_first"],rank=t["rank"][0],
                shown_rank=t["printable"][0],prefix=key,unmasked=raw,
                needed_first=int(key==1),stop_miss=int(key<0),
                tail_miss=int(any(x!=1 for x in t["printable"][1:-1])),
                first_plus_stop=int(wrong and key<0),
                changed_first_only=int(key==1 and not d["correct"] and d["width"]>=2),
                first_two=int(key==2 and not d["correct"] and d["width"]>=3),
                free_wrong=int(not d["correct"]),start_p=d["first_prob"],
                stop_logp=float(t["bounded"][-1]))


def summary(cases):
    add=lambda k:sum(v[k] for v in cases)
    return dict(n=len(cases),multi=sum(v["size"]>1 for v in cases),
        equal=add("equal_sequence"),wired=add("linked_sequence"),
        direct=sum(v["opening"]=="same" for v in cases),
        paired=sum(v["opening"]=="paired" for v in cases),
        mismatch=sum(v["opening"]=="different" for v in cases),
        exact=add("exact"),free=add("free"),literal=add("literal"),starts_wrong=add("first_miss"),
        leading=add("leading"),rank=median(v["rank"] for v in cases),
        rank_shown=median(v["shown_rank"] for v in cases),
        first_only=add("needed_first"),multi_gain=add("changed_first_only"),two_only=add("first_two"),
        tail=add("tail_miss"),stop=add("stop_miss"),miss_stop=add("first_plus_stop"),
        probability=median(v["start_p"] for v in cases))


def scan(t,codec,mask,doc,pool,evidence,arm,phase,i):
    target=Path("v2rollcall"+phase+arm+str(i))
    meta=dict(arm=arm,phase=phase,seed=i)
    r=report.read(target/"result.json")
    cfg=r["settings"]
    assert all(cfg[k]==v for k,v in meta.items())
    assert cfg["settings"]==signature(doc) and cfg["code"]==source() and cfg["tolerance"]==TOL
    raw=(ROOT/target/"rows.private").read_bytes()
    assert sha256(raw).hexdigest()==r["private"]
    data=json.loads(raw)
    assert len(data)==r["blocks"]==72
    t["sources"].append(dict(**meta,trace=r["private"],input=cfg["settings"],
        pairs=digest(Path(__file__).with_name("book_affix.py")),study=digest(Path(__file__))))
    main={}
    for deck in DECKS:
        for attr in KEYS:
            frames=inputs(pool,deck,attr)
            for view in COMMON:
                meta1=dict(**meta,deck=deck,field=attr,condition=view)
                group=[]
                for j in (0,1):
                    block=data[deck+"_"+attr+str(j)+"_"+view]
                    assert len(block)==len(frames)==12
                    for k,row in enumerate(block):
                        detail=details(row,frames,k,codec,mask,deck=="original" and attr=="name")
                        ev=evidence[deck,attr,k]
                        assert ev["size"]==detail["width"]
                        y=record(row,detail)
                        group.append(dict(**ev,**y))
                        if view=="user":
                            t["history"].append(dict(**meta1,wording=j,frame=k//2,side=k%2,**y))
                stats=summary(group)
                t["panels"].append(dict(**meta1,**stats))
                for opening in ("same","paired","different"):
                    things=[x for x in group if x["opening"]==opening]
                    if things:
                        t["contacts"].append(dict(**meta1,opening=opening,**summary(things)))
                for n in range(max(v["size"] for v in group)+1):
                    eligible=[v for v in group if v["size"]>=n]
                    for maskname in ("prefix","unmasked"):
                        good=[v for v in eligible if 0<=v[maskname]<=n]
                        t["prefix"].append(dict(**meta1,reader=maskname,given=n,n=len(eligible),
                           usable=sum(v["size"]>n for v in eligible),correct=len(good),
                           partial=sum(v["size"]>n for v in good),
                           recover=sum(v["size"]>n and v["free_wrong"] for v in good)))
                if view=="user" and deck=="fresh":
                    main[attr]=stats
    if arm=="onceballadlarge" and phase=="after":
        for field,row in main.items():
            t["predictions"].append(dict(**meta,field=field,n=row["n"],mismatch=row["mismatch"],
               multi=row["multi"],rescued=row["multi_gain"],eligible=int(field!="name"),
               predict_mismatch=int(row["mismatch"]>=12),predict_tail=int(row["multi_gain"]<6)))


def emit():
    receipt=Path("v2rollcallpool/sources.json")
    if not (ROOT/receipt).is_file():
        return
    doc=report.read(receipt)
    codec=alphabet(ROOT)
    mask=SheetAlphabet(ROOT/"v2books/edition1/alphabet.json").mask
    pool=verify_pool(ROOT,doc,codec)
    t=defaultdict(list)
    evidence={}
    related=wiring(True).tolist()
    for deck in DECKS:
        for attr in KEYS:
            for k,frame in enumerate(inputs(pool,deck,attr)):
                ev=align(codec,frame,related)
                evidence[deck,attr,k]=ev
                t["inputs"].append(dict(deck=deck,field=attr,frame=k//2,side=k%2,**ev))
    for arm in TRIALS:
        for i in (1,2,3):
            for phase in PHASES:
                scan(t,codec,mask,doc,pool,evidence,arm,phase,i)
    print("V2ONSET",len(t["sources"]),len(t["panels"]),len(t["history"]))
    for key,values in t.items():
        if key=="prefix":
            for j in range(0,len(values),4500):
                report.output("firstsound_prefix_%02d.csv"%(1+j//4500),values[j:j+4500])
        else:
            report.output("firstsound_"+key+".csv",values)


if __name__=="__main__":
    emit()
