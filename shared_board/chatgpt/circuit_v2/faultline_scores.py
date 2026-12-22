"""FAULTLINE. Locate where help and harm arise in saved replies, including failed openings."""
import csv
from collections import defaultdict
import hashlib
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from autograph_cases import (PARENTS,FRESH,DRAWS,N,rows,kind,signature,origin,
                             STAGE,is_exact,grade,related,sentence,LEX)
from byheart_measure import EVENTS,PRIMARY,first

SOURCES=("direct","own","other","blank")


def digest(p):
    return hashlib.sha256(p.read_bytes()).hexdigest()


def take(p):
    return report.read(p.relative_to(report.DATA))


def details(case,initial,who,other,reply,event,ack):
    text=reply["text"].strip()
    stopped=reply["reason"]=="end"
    assert stopped or reply["reason"]=="limit"
    unit=first(initial)
    guess=first(reply)
    words=LEX.findall(text)
    raw=words[0] if words else ""
    starts=bool(who and re.match(re.escape(who)+r"(?=\s|[,.!?']|$)",text))
    found={w.lower().removesuffix("'s") for w in words}
    candidate=re.match(r"([A-Z][a-z]{1,13})(?=\s|[,.!?']|$)",text)
    gold=case["new"] if event=="change" else case["item"] if event=="object" else who
    if event in ("continue","natural"):
        accurate=grade(case,"line",reply,who,other)["exact"]
        rival=grade(case,"line",reply,other,who)["exact"]
    else:
        accurate=is_exact(gold,reply)
        rival=is_exact(other,reply)
    return dict(output=signature(reply),passage=accurate*ack,alternative=rival*ack,
           start=int(starts),punct=int(bool(who and raw.removesuffix("'s")==who)),
           alone=int(is_exact(who,reply)),mention=int(bool(who and who.lower() in found)),
           same_first=int(bool(who) and unit==guess),
           leading_change=int(bool(who and candidate and candidate.group(1)!=who)),
           rival=int(bool(other and other!=who and other.lower() in found)),
           prefix_wrong=int(bool(who and text.startswith(who) and not starts)),
           repeated=int(text==initial["text"].strip()),length=len(reply["ids"]),stop=int(stopped),
           sentence=int(sentence(text)),relevant=int(related(text,case)),empty=int(not text),
           usable=int(sentence(text) and related(text,case) and stopped))


def common(a,b):
    return sum(1 for _ in prefix(a,b))


def prefix(a,b):
    for x,y in zip(a,b):
        if x!=y:
            return
        yield 1


def paired(ref,u,v,opposite,blank,prior):
    assert u==blank
    repair=(1-u["passage"])*v["passage"]
    harm=(1-v["passage"])*u["passage"]
    primary=int(ref["event"] in PRIMARY)
    short=ref["event"] in ("immediate","later")
    # Partition according to the first criterion that failed. Keep overlapping
    # indicators in the detailed table. Do not call a capital word a real name.
    stage="none"
    if harm and primary:
        stage=("first" if not v["same_first"] else "finish_name" if not v["start"] else
               "stop" if not v["stop"] else "extra" if short else
               "sentence" if not v["sentence"] else "topic" if not v["relevant"] else
               "opposite" if v["rival"] else "other")
    evidence=ref["distinct"]*repair*opposite["alternative"]*(1-blank["passage"])*primary
    r=dict(primary=primary,correct_without=u["passage"],correct_with=v["passage"],
         available=repair,harm=harm,strict=evidence,
         same_initial=evidence*u["same_first"],different_initial=evidence*(1-u["same_first"]),
         keeps_name=v["start"]*harm,first_still_matches=v["same_first"]*harm,
         losing_prefix=harm*v["prefix_wrong"],keeps_first_word=v["punct"]*harm,
         kept_mention=v["mention"]*harm,new_capital=v["leading_change"]*harm,
         lost_stop=(1-v["stop"])*harm,wrong_other=harm*v["rival"],
         missing_more=v["start"]*(1-v["usable"])*harm*int(not short),
         opening_again=harm*v["repeated"],repair_had_name=repair*u["start"],
         failed_first_stage=stage,unchanged=int(v["output"]==u["output"]),
         checked=prior["admit"],previous_gain=prior["admit"]*repair,
         previous_loss=prior["admit"]*harm)
    assert (u["passage"],v["passage"],evidence)==(prior["direct"],prior["own"],prior["evidence"])
    return r


def verified(arm,i,panel,proofs):
    root=report.DATA
    source=root/("v2marginalia"+arm+str(i))
    parent=root/("v2autographreadindependent"+arm+str(i))
    entry=proofs[arm,i,panel]
    p=source/(panel+".json")
    doc=take(p)
    assert digest(p)==entry["source"] and doc["records"]==entry["original"]
    assert digest(p.with_suffix(".private"))==entry["outputs"]==doc["words"]
    assert digest(parent/(panel+".private"))==entry["opening"]==take(parent/(panel+".json"))["proof"]
    assert digest(source/"result.json")==take(source/"restart.json")["source"]
    assert digest(parent/"result.json")==take(parent/"restart.json")["result"]
    return take(parent/(panel+".private")),take(p.with_suffix(".private")),doc["trace"]


def measure(arm,i,panel,t,proofs,base):
    book,tape,log=verified(arm,i,panel,proofs)
    for j,case in enumerate(rows(panel)):
        beginnings=[book[str(d)]["opening"][j] for d in DRAWS]
        names=[origin(kind(panel),case,x) for x in beginnings]
        for d in DRAWS:
            hist=book[str(d)]
            who,other=names[d],names[1-d]
            for event in EVENTS:
                ack=1 if event not in STAGE else is_exact("OK",hist[STAGE[event]][j])
                if event=="change":
                    ack*=int(who!=case["new"])
                if event=="hypothesis":
                    ack*=int(who!=case["alt"])
                scores={}
                ref=dict(arm=arm,seed=i,panel=panel,event=event,j=j,draw=d,valid=int(bool(who)),
                         ack=ack,distinct=int(bool(who and other and who!=other)))
                data=tape[str(d)][event]
                for mode in SOURCES:
                    z=details(case,beginnings[d],who,other,data[mode][j],event,ack)
                    t["replies"].append(dict(**ref,view=mode,**z))
                    scores[mode]=z
                orig=base[arm,i,panel,event,d,j]
                assert all(orig[k]==scores[k]["passage"] for k in SOURCES)
                ordinary=data["direct"][j]
                if event!="natural":
                    assert ordinary==hist[event][j]
                assert ordinary==data["blank"][j]
                orig=dict(orig,admit=log[str(d)][event]["decide"][j])
                assert data["chosen"][j]==data["own" if orig["admit"] else "direct"][j]
                pair=paired(ref,*(scores[m] for m in SOURCES),orig)
                t["errors"].append(dict(**ref,**pair,common=common(ordinary["ids"],data["own"][j]["ids"])))


def read_table(task):
    for p in sorted((report.HERE/"metrics").glob("byheart_"+task+"_*.csv")):
        with p.open(encoding="utf8",newline="") as f:
            yield from csv.DictReader(f)


def emit():
    proofs={(r["arm"],int(r["seed"]),r["panel"]):r for r in read_table("verified") if r["phase"]=="test"}
    base={(r["arm"],int(r["seed"]),r["panel"],r["event"],int(r["draw"]),int(r["j"])):
           {x:int(r[x]) for x in (*SOURCES,"evidence")} for r in read_table("observations") if r["phase"]=="test"}
    assert len(proofs)==18 and len(base)==3024
    t=defaultdict(list)
    for a in PARENTS:
        for i in (1,2,3):
            for panel in FRESH:
                measure(a,i,panel,t,proofs,base)
            selected=[v for v in t["errors"] if v["arm"]==a and v["seed"]==i]
            assert len(selected)==336
            for group in ("primary","all",*EVENTS):
                s=[v for v in selected if group=="all" or (group=="primary" and v["primary"]) or v["event"]==group]
                assert len(s)==(192 if group=="primary" else 336 if group=="all" else 48)
                values={k:sum(q[k] for q in s) for k,v in s[0].items() if type(v)==int and
                        k not in ("seed","j","draw","common","primary")}
                n=values["available"]-values["harm"]
                assert n==values["correct_with"]-values["correct_without"]
                t["total"].append(dict(arm=a,seed=i,group=group,n=len(s),**values,net=n,helped=int(n>0)))
    assert len(t["errors"])==3024 and len(t["replies"])==12096
    out={}
    for key,block in t.items():
        for n in range(0,len(block),1350):
            f="faultline_"+key+"_%02d.csv"%(1+n//1350)
            report.output(f,block[n:n+1350])
            out[f]=digest(report.HERE/"metrics"/f)
    print("FAULTLINE",len(out),signature(out))


if __name__=="__main__":
    emit()
