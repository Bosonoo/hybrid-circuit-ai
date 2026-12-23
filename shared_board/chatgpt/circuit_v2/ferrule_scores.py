"""Frozen time and content swaps. No reply text is written to public files."""
from pathlib import Path
import sys
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tokenizers import Tokenizer
import ferrule_run as study
from ferrule_run import r,w,c
from ferrule_totals import count,MODES
import foreshadow_grade as g
import report

HOME=report.DATA.resolve()


def read(path):
    return report.read(path.relative_to(HOME))


def load(t,i,tok):
    region=HOME/f"v2rattan{i}"/"full_cuda_linked"
    src=HOME/f"v2ferrule{i}"
    if not (src/"replay.json").exists():return
    exam=read(src/"exam.json")
    repeat=read(src/"replay.json")
    audit=exam["proof"]
    assert audit==repeat["proof"]and audit["code"]==w.digest(Path(study.__file__))
    assert audit["arm"]=="linked"and audit["seed"]==i and audit["device"]=="cpu"
    assert audit["columns"]==28197+256+c.SIZE
    parent=HOME/f"v2seafoldcourse{i}"/"queries.json"
    assert audit["trials"]==w.digest(parent)and audit["reader"]==w.digest(Path(study.e.__file__))
    mask=read(parent)["legal"]
    metric=read(HOME/f"v2foreshadow{i}"/"deck.json")
    practice=g.views(i,metric["stories"])
    gpu=None
    if (region/"replay.json").is_file():
        gpu=read(region/"replay.json")["proof"]
        assert gpu==read(region/"exam.json")["proof"]and gpu["device"]=="cuda"
        assert all(gpu[v]==audit[v]for v in ("net","fit","constants","columns","seed","author","trials","region","projection"))
    assert tuple(study.MODES)==MODES and len(study.PARTS)==len(audit["records"])==12
    for idx in study.PARTS:
        _,k,p=idx
        name=r.name(idx)
        data=read(src/name)
        assert audit["records"][name]==w.digest(src/name)
        n=8 if p==2 else 12
        assert data["n"]==n and all(len(data["links"][q])==12 for q in MODES)
        t["blocks"].append(dict(seed=i,edit=k,block=p,prefix=data["lead"],prior=data["before"],
                     count=n,proof=audit["records"][name],forecast=data["voltage"]))
        common={z:data[z]for z in (*study.HISTORY,"n","lead","voltage","forecast")}
        if gpu:
            ref=read(region/name)
            assert gpu["items"][name]==w.digest(region/name)
            for label in (*study.HISTORY,"story"):
                def issued(rec,b):
                    return dict(w=[x for x in rec["ids"][b]if x!=-1],masked=rec["bad"][b])
                for b in range(n):
                    source=issued(ref[label],b)
                    target=issued(data[label],b)
                    t["paired"].append(dict(seed=i,k=k,line=label,index=p*12+b,
                           original=w.stamp(source),new=w.stamp(target),same=int(source==target),
                           outputs=int(source["w"]==target["w"])))
        for q in MODES:
            record=dict(common,story=data[q])
            work={"later":[]}
            g.later(work,dict(seed=i,mode=q),tok,mask,idx,record,practice)
            actual=g.reveal(record,tok,mask)
            assert len(work["later"])==n
            for b,v in enumerate(work["later"]):
                last=actual["story"][b]
                prefix={nm:a[b]for nm,a in actual.items()if nm!="story"}
                t["branches"].append(dict(**v,raw=w.stamp(last),prefix=w.stamp(prefix),
                    current=data["links"][q][b],intro=data["links"]["initial"][b],
                    ended=int(last["reason"]=="end"),tokens=len(last["ids"]),
                    starts=int(bool(last["ids"])),stops=sum(y["reason"]=="end"for y in prefix.values())))
    t["exam"].append(dict(seed=i,seconds=exam["seconds"],again=repeat["seconds"],
         setup=exam["ready"],setup2=repeat["ready"],fit=audit["fit"],net=audit["net"],
         source=audit["code"],exam=w.digest(src/"exam.json"),replay=w.digest(src/"replay.json"),
         gpu=int(gpu is not None),ticks=audit["primary"],controls=audit["auxiliary"]))
    count(t,i)


def emit():
    t=defaultdict(list)
    tok=Tokenizer.from_file(str(HOME/"v2books/edition1/alphabet.json"))
    for i in (1,2,3):load(t,i,tok)
    for name,rows in t.items():
        for j in range(0,len(rows),500):
            report.output("ferrule_%s_%02d.csv"%(name,j//500+1),rows[j:j+500])
    print("FERRULE",t["decision"])


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    emit()
