"""Score delayed answers on the original state and each causal intervention."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from keel_cases import DURATIONS,stamp,samples
from keel_audit import FROZEN
from candid_cases import judge
import report
from book_pack import ALPHABET


def verify(reply):
    assert reply["reason"] in ("end","control","limit")
    assert len(reply["text"])==reply["n"]<=64 and (reply["n"]==64)==(reply["reason"]=="limit")
    assert all(8<=v<4096 and type(v)==int for v in reply["text"])


def category(reply,codec,case,turn):
    verify(reply)
    if reply["reason"]!="end":
        return reply["reason"]
    text=codec.decode([v-8 for v in reply["text"]])
    for key,value in (("own",case["target"][turn]),("opposite",case["target"][1-turn]),
                      ("stale",case["old"]),("foil",case["foil"])):
        if judge(("late",value),text):
            return key
    return "other"


def panel(doc,codec):
    assert doc["packet"]==FROZEN==stamp()
    assert doc["updates"]==0 and not doc["device"] and doc["seconds"]>0
    assert set(doc["panels"])==set(DURATIONS) and len(doc["replies"])==5
    for replies in doc["replies"]:
        assert len(replies)==64
        for r in replies:
            verify(r)
    held=[r["reason"]=="end" and judge(("hold",),codec.decode([v-8 for v in r["text"]]))
          for r in doc["replies"][2]]
    summary=[]
    detail=[]
    for level in DURATIONS:
        group=doc["panels"][level]
        p=group["proof"]
        assert p["bytes"]>0 and len(p["sha"])==64
        exact=p["initial"]==p["after"]==p["mismatch"]==0
        rows=group["answers"]
        assert set(rows)=={"live","dry","swap"}
        assert all(len(turns)==2 and all(len(batch)==64 for batch in turns) for turns in rows.values())
        visits=list(samples(level))
        decoded={k:[[category(a[i],codec,c,j) for j,a in enumerate(v)] for i,c in enumerate(visits)]
                 for k,v in rows.items()}
        for k in ("live","swap","dry"):
            labels=decoded[k]
            correct=[]
            counts=dict(own=0,opposite=0,stale=0,foil=0,limit=0,control=0,other=0)
            changed=unmoved=shift=0
            for i,(case,(a,b)) in enumerate(zip(visits,labels,strict=True)):
                first=int(case["changed_first"])
                correct.append(a==b=="own")
                counts[a]+=1
                counts[b]+=1
                changed+=(a,b)[1-first]=="own"
                unmoved+=(a,b)[first]=="own"
                shift+=a=="opposite" and decoded["live"][i][0]=="own"
                detail.append(dict(run=doc["run"],delay=level,mode=k,index=case["index"],side=case["side"],
                                   setting=case["setting"],changed_first=case["changed_first"],
                                   wait=held[i],first=a,second=b,both=correct[-1]))
            assert sum(counts.values())==128 and counts["own"]==changed+unmoved
            pairs=sum(a and b for a,b in zip(correct[::2],correct[1::2],strict=True))
            full=sum(a and b and held[i] and held[i+1] for i,(a,b) in
                     zip(range(0,64,2),zip(correct[::2],correct[1::2],strict=True),strict=True))
            summary.append(dict(run=doc["run"],delay=level,mode=k,slots=doc["slots"],n=64,
                                pairs=pairs,with_wait=full,histories=sum(correct),wait=sum(held),
                                first=sum(a=="own" for a,b in labels),second=sum(b=="own" for a,b in labels),
                                changed=changed,unchanged=unmoved,switched_first=shift,**counts,
                                restart=exact,mismatch=p["mismatch"],seconds=doc["seconds"],weights=doc["weights"]))
    return summary,detail


def unpack(path,codec):
    name=path.stem.removeprefix("keel_")
    doc=report.read(path.relative_to(report.DATA))
    fit=report.read(path.with_name(name+".json").relative_to(report.DATA))
    c=fit["plan"]["config"]
    assert c["alphabet"]==ALPHABET and c["seed"]==int(name[-1])
    assert c["moor"] and c["kind"] in ("skiff","hull","moor")
    assert doc["slots"]==(192 if c["kind"]=="hull" else 64)
    assert doc["run"]==name and doc["weights"]==fit["progress"][-1]["sha256"]
    return panel(doc,codec)


def emit():
    from tokenizers import Tokenizer
    codec=Tokenizer.from_file(str(report.DATA/"v2books/edition1/alphabet.json"))
    rows=[]
    by={}
    for path in sorted(report.DATA.glob("v2workspace*/keel_*.json")):
        summary,detail=unpack(path,codec)
        rows+=summary
        by.setdefault(path.stem[-1],[]).extend(detail)
    if rows:
        report.output("books_keel.csv",rows)
        for j,details in by.items():
            report.output("books_keel_trials"+j+".csv",details)
    print("verified",len(rows)//9,"KEEL batteries")


if __name__=="__main__":
    emit()
