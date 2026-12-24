"""STORYMARKR. Apply unchanged physical grades and compare paired prompts."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from storymark_scores import (w,report,H,Tokenizer,code,hashed,desktop,ARMS,SHAPES,intake)
from storymarkr_totals import branches,compare
import storymarkr_fit as gain
import storymarkr_run as run
import storymark_scores as earlier


def fit(t,i,a,proof,first,again):
    p=gain.site(Path("."),i)
    assert proof["files"]==gain.files() and proof["seed"]==i
    assert gain.KINDS==ARMS and list(SHAPES)==gain.data.SUBJECTS
    training,held=gain.data.lock(i)
    assert proof["study"]==code(training)and proof["held"]==code(held)
    sig=proof["models"][a]
    name=p/(a+"_read.json")
    z=report.read(name)
    assert hashed(name)==sig["result"]
    assert w.digest(H/p/(a+".f32"))==sig["after"]
    assert proof["steps"]==len(z["steps"])==512
    old=report.read(gain.parent.site(Path("."),i)/"repeat.json")["proof"]
    assert proof["sampling"]==old["sampling"]and sig["before"]==old["models"][a]["before"]
    assert proof["shuffled"]==old["shuffled"]
    t["fits"].append(dict(seed=i,arm=a,**sig,fit=hashed(p/"fit.json"),replay=hashed(p/"repeat.json"),
         method=code(proof["files"]),seconds=first["times"][a],again=again["times"][a],
         **{k:v for k,v in proof.items()if k not in ("seed","models","files")}))
    for j,(x,y,u,v)in enumerate(z["steps"]):
        assert x==j+1
        t["losses"].append(dict(seed=i,arm=a,step=x,action=y,word=u,gradient=v))
    assert len(held)==1152 and proof["posts"]==code(list(gain.data.posts()))
    for j,(case,prompt,_,_,m,obj,peer)in enumerate(held):
        forms=gain.data.LOOK if j>=576 else gain.data.EARLIER
        rec=dict(seed=i,arm=a,case=case,ask=m,form=forms[m].index(prompt),object=obj,other=peer)
        for field,source in (("prior_","base"),("","panels")):
            for route,panel in zip(gain.SCHEDULE,z[source],strict=True):
                for col,key in (("mode","intent"),("object","drive"),("response","response"),("p","p"),("q","q")):
                    rec[field+route+"_"+col]=panel[key][j]
        t["fresh"if j>=576 else"queries"].append(rec)
    intake(t,i,a)
    for j,(g,k,n,txt,want,kind)in enumerate(gain.data.posts()):
        d=dict(seed=i,arm=a,panel=g,j=k,turn=n,slot=kind,task=want,text=code(txt))
        for field,src in (("before","earlier"),("after","current")):
            d[field]=z[src]["word"][j]
            d[field+"_p"]=max(z[src]["scores"][j])
        t["legacy"].append(d)
    branches(t,i,a)


def results():
    t=defaultdict(list)
    tok=Tokenizer.from_file(str(H/"v2books/edition1/alphabet.json"))
    for i in range(1,4):
        p=gain.site(Path("."),i)
        if not (H/p/"repeat.json").exists():continue
        first,again=[report.read(p/(x+".json"))for x in ("fit","repeat")]
        assert first["proof"]==again["proof"]
        for a in ARMS:
            fit(t,i,a,first["proof"],first,again)
            desktop(t,i,a,tok,run)
    if t["visits"]:
        q=earlier.results()
        compare(t,q["visits"])
    return t


def emit():
    t=results()
    for k,v in t.items():
        for j in range(0,len(v),400):report.output("storymarkr_%s_%02d.csv"%(k,j//400+1),v[j:j+400])
    print("STORYMARKR",len(t["fits"]),len(t["stories"]),t["decision"])


if __name__=="__main__":emit()
