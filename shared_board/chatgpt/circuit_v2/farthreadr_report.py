"""Authenticate both exams and grade delivery, comparing the earlier unmodified conditions."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import farthreadr_counts as counts
import farthreadr_run as run
import farthreadr_fit as train
import patchwork_counts as g
from brocade_report import answer
from loom_scores import export
from farthreadr_fit import (fit,torch,sha,pin,read,path,ref,load,fingerprint,PROFILES,
                            TRIAL,EXTRA,previous,parts,size)


def audit(home,i,a,lex,data):
    d=path(home,i,a)
    x,y=[read(d/(q+".json"))for q in ("exam","repeat")]
    z=x["proof"]
    assert y["proof"]==z and x["hash"]==y["hash"]==pin(z)
    m=z["mark"]
    tests=counts.layouts(i)
    b=ref(i)
    assert m["deck"]==pin(tests)and m["parent"]==b and m["files"]==run.code()
    assert (m["seed"],m["arm"],m["limit"])==(i,a,g.SHORTER)
    assert z["coefficients"]==52605371+(a!="parent")*EXTRA
    extra=dict(steps=0,replay=0,exposure=0,init="",sample="",target="",words=0,padded=0,
               selection="",last="",updated="",fit_ms=0,pre_ms=0,loss_million=0)
    if a=="parent":
        assert z["model"]==b["writer"]and z["fit"]=="none"
    else:
        module,trained=load(home,i,a)
        assert pin(trained)==z["fit"]
        cfg=trained["cfg"]
        if a in fit.ARMS:
            pool,order,course=previous(i)
            root=fit.path(home,i,a)
        else:
            pool,order,course=train.practice(i)
            root=path(home,i,fit.ARMS[PROFILES.index(a)-3])
        assert course==cfg["course"]
        checkpoint=read(root/"pre.json")
        target=pin([parts(t)[k][0]for t,k in pool[:3584]])
        extra=dict(steps=TRIAL,replay=trained["replay"],exposure=cfg["token_budget"],
                   init=cfg["first"],sample=course["batch"],target=target,**size(pool,order),
                   selection=course["selection"],last=trained["mark"]["file"],
                   updated=fingerprint(module.state_dict()),fit_ms=round(trained["seconds"]*1000),
                   pre_ms=round(checkpoint["seconds"]*1000),
                   loss_million=round(trained["rows"][-1]["loss"]*1.e6))
    data["runs"].append(dict(seed=i,arm=a,writer=b["writer"],parameters=z["coefficients"],
        model=z["model"],deck=m["deck"],code=pin(m["files"]),exam=x["hash"],repeat=sha(d/"repeat.json"),
        ticks=z["ticks"],peak=max(q["peak"]for q in (x,y)),temp=max(q["temperature"]for q in (x,y)),
        exam_ms=round(x["seconds"]*1000),repeat_ms=round(y["seconds"]*1000),**extra))
    for p,rows in tests.items():
        for j,(k,line,w)in enumerate(rows):
            pack=z["exam"][p][str(j-j%12)]
            n=j%12
            if not n:assert pack["line"]==pin([s for t,s,w in rows[j:j+12]])
            utterance=answer(pack["answer"],n,lex,g.SHORTER)
            item=g.item(i,a,p,j,"cold",k,w,utterance)
            score,final=pack["score"][n],pack["address"][n]
            possible=site=winner=address=0
            if k in counts.PAIRED:
                pos=counts.old.offset(line,w)
                rival=counts.old.offset(line,rows[j^1][2])
                possible=1
                site=int(score[pos]==0 and score.count(0)==1)
                winner=int(score[pos]<score[rival])
                address=int(final[pos]==0 and final.count(0)==1)
            data["items"].append(dict(**item,prompt=pin(line),possible=possible,
                              site=site,winner=winner,address=address,combined=site*item["right"]))


def grade(home):
    data=defaultdict(list)
    for i in (1,2,3):
        if not all((path(home,i,a)/"repeat.json").exists()for a in PROFILES):continue
        lex=run.original.ctl.Lexicon(home,i)
        for a in PROFILES:audit(home,i,a,lex,data)
    assert data
    data.update(counts.recount(data))
    export(data,"farthreadr")
    counts.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    grade(Path(sys.argv[1]))
