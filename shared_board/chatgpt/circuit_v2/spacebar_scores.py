"""Audit SPACEBAR including repeated free responses and paired likelihood."""
from hashlib import sha256
from pathlib import Path
import math
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
from spacebar_run import BASE,FITS,QUEST,N,LAGS,source,digest,fingerprint
from carry_cases import EPS


def compare(d,index):
    value={}
    assert d["index"]==index
    free=d["guess"]
    assert 0<=d["literal"]<=free["exact"]<=free["ended"]<=1
    assert d["leading"] in (0,1)
    value.update(guess=free["digest"],exact=free["exact"],end=free["ended"],
                 literal=d["literal"],leading=d["leading"])
    for mode in ("bare","space"):
        for side,option in enumerate(("own","other")):
            a,b=d[mode][side]
            assert math.isfinite(b) and b<=a<=0
            value[mode+"_"+option+"_first"]=a
            value[mode+"_"+option]=b
    return value


def score(rows):
    assert len(rows)==N
    out=dict(n=N,pairs=N//2)
    for k in ("exact","end","literal","leading"):
        out[k]=sum(r[k] for r in rows)
    out["both"]=sum(a["exact"]*b["exact"] for a,b in zip(rows[::2],rows[1::2],strict=True))
    for mode in ("bare","space"):
        for ending in ("","_first"):
            delta=[r[mode+"_own"+ending]-r[mode+"_other"+ending] for r in rows]
            margin=[(a+b)*.5 for a,b in zip(delta[::2],delta[1::2],strict=True)]
            out[mode+ending+"_correct"]=sum(int(v>EPS) for v in margin)
            out[mode+ending+"_ties"]=sum(int(abs(v)<=EPS) for v in margin)
            out[mode+ending+"_both"]=sum(int(min(a,b)>EPS) for a,b in zip(delta[::2],delta[1::2],strict=True))
            out[mode+ending+"_mean"]=sum(margin)/len(margin)
    return out


def emit():
    from tokenizers import Tokenizer
    book=report.DATA/"v2books/edition1/alphabet.json"
    if not book.exists():
        return
    codec=Tokenizer.from_file(str(book))
    stamp=fingerprint(codec)
    panels=[]
    decisions=[]
    words=[]
    for seed in (1,2,3):
        reg=Path("v2spacebardata"+str(seed))/"counts.json"
        if not (report.DATA/reg).exists():
            continue
        counts=report.read(reg)
        assert counts["case"]==stamp and counts["seed"]==seed
        assert counts["practice"]==report.read(Path("v2waymarkdata"+str(seed))/"settings.json")["sha256"]
        assert counts["questions"][0]==0 and counts["questions"][1]>0
        assert len(counts["rows"])==N*2 and sum(r["matched"] for r in counts["rows"])==N*2-2
        for r in counts["rows"]:
            assert r["q0"]==0 and r["n"]>=r["q1"] and (r["n"]>0)==(r["known"]==1)
            words.append(dict(seed=seed,**r,question_seen=counts["questions"][1],test=stamp))
        samples=[]
        for after in (False,True):
            for a in (FITS if after else BASE):
                run=a+str(seed)
                kind="trained" if after else "before"
                p=Path("v2spacebar"+kind+run)/"score.json"
                if not (report.DATA/p).exists():
                    continue
                doc=report.read(p)
                prior=(Path("v2waymarktrained"+run)/"carry.json" if after else
                       Path("v2carryparent"+run)/"score.json")
                recorded=report.read(prior)
                weight=(report.read(Path("v2waymarktune"+run)/"result.json")["sha256"] if after
                        else recorded["weights"])
                assert doc["weights"]==weight and doc["model"]==run and doc["seed"]==seed
                assert doc["after"]==after and doc["stimuli"]==report.FILES[reg.as_posix()]
                assert doc["previous"]==report.FILES[prior.as_posix()]
                assert doc["script"]==source("spacebar_run")
                assert all(source(k)==v for k,v in doc["program"].items())
                checks={(v["lag"],v["pair"]):v for v in recorded["rows"] if v["mode"]=="live"}
                index={(r["lag"],r["known"],r["q"],r["index"]):r for r in doc["rows"]}
                assert len(index)==len(doc["rows"])==len(LAGS)*4*N
                values={}
                base=dict(name=run,seed=seed,after=after)
                for lag in LAGS:
                    for k in (0,1):
                        for q in (0,1):
                            group=dict(**base,delay=lag,practiced_word=k,practiced_question=q)
                            rows=[]
                            for j in range(N):
                                d=index[lag,k,q,j]
                                if not (k or q):
                                    previous=checks[lag,j//2]
                                    assert d["guess"]==previous["answers"][j%2]
                                    assert all(abs(x[1]-y)<1.e-8 for x,y in
                                               zip(d["bare"],previous["logp"][j%2],strict=True))
                                rows.append(dict(**group,index=j,**compare(d,j)))
                            summary=score(rows)
                            panels.append(dict(**group,**summary,weights=weight))
                            samples.extend(rows)
                            values[lag,k,q]=summary
                current=values[max(LAGS),0,0]
                decisions.append(dict(**base,held=current["exact"],
                    word_gap=values[max(LAGS),1,0]["exact"]-current["exact"],
                    query_gain=values[max(LAGS),0,1]["exact"]-current["exact"],
                    spacing_gain=current["space_correct"]-current["bare_correct"],
                    seconds=doc["seconds"],repeated=3*N))
        if samples:
            assert len(samples)<=3168
            for after in (False,True):
                section=[r for r in samples if r["after"]==after]
                if section:
                    report.output("spacebar_"+("after" if after else "before")+str(seed)+".csv",section)
    for name,rows in (("widths",words),("panels",panels),("comparisons",decisions)):
        if rows:
            report.output("spacebar_"+name+".csv",rows)
    print("SPACEBAR",len(decisions),"fits",len(panels),"panels",flush=True)


if __name__=="__main__":
    emit()
