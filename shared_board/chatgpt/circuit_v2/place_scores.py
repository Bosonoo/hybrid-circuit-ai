"""Recheck every numerical first reply and both members of each contrast."""
from collections import defaultdict
from hashlib import sha256
import json
from pathlib import Path
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from place_cases import ARMS,TASKS,PAIRS,ORDERED,LIMIT,BATCH,contacts,deck,judge,seal
from place_run import directory,code
from spindle_train import ALPHABET
from ribbon_port import SheetAlphabet
from book_train import digest


def totals(rows):
    keys=("correct","ended","decimal","literal","same_units","wrong_width","split_effect","blocked")
    return dict(n=len(rows),**{k:sum(x[k] for x in rows) for k in keys})


def compare(old,new):
    assert old.keys()==new.keys() and len(old)
    trials=[(old[k],new[k]) for k in old]
    n=len(trials)
    common=sum(a["correct"]*b["correct"] for a,b in trials)
    lost=sum(a["correct"]*(1-b["correct"]) for a,b in trials)
    gained=sum(b["correct"]*(1-a["correct"]) for a,b in trials)
    changed=sum(a["inputs"]!=b["inputs"] for a,b in trials)
    return dict(n=n,before=common+lost,after=common+gained,lost=lost,gained=gained,both=common,
                different_lengths=changed,passed=int(100*common>=85*n))


def contrast(by):
    task={r:totals(list(v.values())) for r,v in by.items()}
    groups=[]
    for a,b in PAIRS:
        groups.append(dict(condition="pair",first=a,second=b,**compare(by[a],by[b])))
    for name in ORDERED:
        a,b=[{index:d for (index,rev),d in by[name].items() if rev==q} for q in (0,1)]
        groups.append(dict(condition="swap",first=name,second=name,**compare(a,b)))
    ordinary=groups[0]
    ok={k:int(v["correct"]*100>=90*v["n"]) for k,v in task.items()}
    delta=ordinary["before"]-ordinary["after"]
    loss=int(delta*100>=30*ordinary["n"])
    answers=all(ok.values())
    match=all(v["passed"] for v in groups)
    return groups,dict(ordinary=ordinary["before"],outside=ordinary["after"],lost_net=delta,
        copy_outside=ok["copy_outside"],drop=loss,supported=loss*ok["copy_outside"],
        copy_low=ok["copy_low"],copy_high=ok["copy_high"],
        split_enough=ok["digits"]*ok["outside_digits"],answer_gate=int(answers),
        pairs_gate=int(match),passed=int(answers and match))


def exam(records,problems,codec,mask):
    assert len(records)==len(problems)
    output=[]
    encode=lambda t:[8+v for v in codec.encode(t).ids]
    for r,q in zip(records,problems,strict=True):
        text=q["text"]
        raw=contacts(encode,text,False)
        sent=contacts(encode,text,q["split"])
        assert codec.decode([x-8 for x in sent])==text
        assert 0<=len(r["ids"])<=LIMIT and r["stop"] in ("end","limit")
        assert (len(r["ids"])==LIMIT)==(r["stop"]=="limit")
        assert all(isinstance(v,int) and 8<=v<len(mask) and mask[v] for v in r["ids"])
        assert 0<=r["blocked"]<=len(r["ids"])+(r["stop"]=="end")
        response=codec.decode([x-8 for x in r["ids"]])
        meta={k:q[k] for k in ("index","reverse","a","b","carry","expected")}
        counts=judge(q["expected"],response,r["stop"])
        output.append(dict(**meta,**counts,inputs=len(sent),regular=len(raw),
                 split_effect=int(raw!=sent),answer_pieces=len(encode(str(q["expected"]))),
                 generated=len(r["ids"]),blocked=int(r["blocked"]>0),
                 receipt=sha256(response.encode()).hexdigest()))
    return output


def emit():
    from tokenizers import Tokenizer
    data=report.DATA
    file=data/"v2books/edition1/alphabet.json"
    assert digest(file)==ALPHABET
    codec=Tokenizer.from_file(str(file))
    mask=SheetAlphabet(file).mask.tolist()
    tests=deck()
    out=defaultdict(list)
    for seed in (1,2,3):
        for arm in ARMS:
            folder=directory(data,arm,seed)
            f=folder/"settings.json"
            if not f.exists():
                continue
            base=dict(seed=seed,arm=arm)
            plan=report.read(f.relative_to(data))
            old=data/("v2spindleafter"+arm+str(seed))/"settings.json"
            parent=report.read(old.relative_to(data))
            assert plan["origin"]==parent["origin"]
            assert plan==dict(**base,origin=plan["origin"],entries=len(tests),limit=LIMIT,batch=BATCH,
                    settings=seal(),temperature=0,device="cpu",updates=0,code=code())
            out["models"].append(dict(**base,weights=plan["origin"]["sha256"],code=digest(f),
                     deck=seal(),entries=len(tests),**plan["code"]))
            groups={}
            for task in TASKS:
                path=folder/(task+".json")
                if not path.exists():
                    continue
                evidence=report.read(path.relative_to(data))
                raw=path.with_suffix(".private").read_bytes()
                assert sha256(raw).hexdigest()==evidence["responses"]
                assert evidence["task"]==task and evidence["settings"]==digest(f) and evidence["seconds"]>0
                qs=[r for r in tests if r["task"]==task]
                rows=exam(json.loads(raw),qs,codec,mask)
                assert len(rows)==evidence["n"]
                groups[task]={(r["index"],r["reverse"]):r for r in rows}
                assert len(groups[task])==len(rows)
                out["panels"].append(dict(**base,task=task,**totals(rows),
                    seconds=evidence["seconds"],responses=evidence["responses"]))
                out["answers_"+arm+str(seed)].extend(dict(task=task,**base,**r) for r in rows)
            if len(groups)==len(TASKS):
                changes,tests_ok=contrast(groups)
                out["pairs"].extend(dict(**base,**r) for r in changes)
                out["decisions"].append(dict(**base,**tests_ok))
    for k,rows in out.items():
        if rows:
            report.output("place_"+k+".csv",rows)
    print("PLACE",len(out["panels"]),"panels",len(out["decisions"]),"decisions")


if __name__=="__main__":
    emit()
