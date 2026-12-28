"""STANZA. Compare command and address preferences from the actual owner edges."""
from pathlib import Path
import sys,copy,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import stanza_fit as train
from stanza_fit import place,read,save,guard,sha,torch,fit,fingerprint,pin,DECK
from hallpassr_cases import held,seal,old as c
from stanza_cell import ALL

import cuepost_run as basic
from cuepost_run import observe


def code():
    return dict(parent=pin(train.code()),old=pin(basic.code()),evaluator=sha(Path(__file__)))


def play(h,i,a,phase,s,original,source,items):
    t=time.monotonic()
    guard(h,t)
    assert phase in ("exam","repeat")
    folder=place(h,i,a)
    folder.mkdir(exist_ok=True,parents=True)
    loc=folder/(phase+".json")
    net=original
    if a=="before":
        vote,sha0=train.initial(h,i,original)
        net=train.Receiver(original,vote)
    else:
        vote,f=train.load(h,i,a)
        guide,sha1=train.initial(h,i,original)
        assert sha1==f["cfg"]["basefile"]
        net=train.Merged(original,guide,vote)
        sha0=f["mark"]["hash"]
        assert source==f["cfg"]["source"]
    assert fingerprint(original.state_dict())==source['threader']
    cfg=dict(seed=i,arm=a,source=sha0,core=pin(source),code=code(),test=pin(items),
             frozen=fingerprint(original.state_dict()),model=fingerprint(net.state_dict()),deck=DECK,engine=str(torch.__version__))
    if loc.exists():
        doc=read(loc)
        assert doc["proof"]["cfg"]==cfg and pin(doc["proof"])==doc["stamp"]
        return
    obs=observe(net,s,items,phase=="repeat")
    assert fingerprint(net.state_dict())==cfg["model"]
    parent=train.base.place(h,i,"guide")
    past=read(parent/"exam.json")
    assert past["stamp"]==pin(past["proof"])
    old=past["proof"]["data"]
    assert len(old)==2976 and all(v["location"]==x["location"] for v,x in zip(old,obs))
    if a=="before":
        assert old==obs[:len(old)]
        assert past["proof"]==read(parent/"repeat.json")["proof"]
        assert past["proof"]["cfg"]["model"]==cfg["model"]
    assert fingerprint(original.state_dict())==source["threader"]
    if a=="cross":
        ref=read(h/"v2tagline28"/str(i)/a/(phase+".json"))
        assert ref["stamp"]==pin(ref["proof"])
        assert ref["proof"]["data"]==obs and ref["proof"]["cfg"]["model"]==cfg["model"]
    proof=dict(cfg=cfg,data=obs,parent=past["stamp"])
    if phase=="repeat":assert read(folder/"exam.json")["proof"]==proof
    mark=pin(proof)
    guard(h,t)
    save(loc,dict(stamp=mark,proof=proof,seconds=time.monotonic()-t))
    print("STANZA",i,a,phase,mark[:12],flush=True)


if __name__=="__main__":
    fit.setup()
    h,out=map(Path,sys.argv[1:3])
    assert seal()==DECK
    for v in sys.argv[4:]:
        i=int(v)
        guard(h,time.monotonic())
        _,net,s,src=fit.source(h,out,i)
        items=[*c.evaluate(c.old.Lexicon(h,i)),*held()]
        assert len(items)==2976+2880
        for a in ALL[::(-1 if sys.argv[3]=="repeat"else 1)]:play(h,i,a,sys.argv[3],s,net,src,items)
