"""BALLOTBOXR. Compare command and address preferences from the actual owner edges."""
from pathlib import Path
import sys,copy,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import ballotboxr_fit as train
from ballotboxr_fit import place,read,save,guard,sha,torch,fit,fingerprint,c,pin,DECK

import cuepost_run as basic
from cuepost_run import observe

ALL=("before",*train.ARMS)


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
    if a=="before":sha0=source["threader"]
    else:
        vote,f=train.load(h,i,a)
        net=train.Receiver(original,vote)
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
    if a=="before":flat=obs
    else:
        plain=train.Receiver(original,vote,True)
        flat=observe(plain,s,items,phase!="repeat")
        if a in ("end","mean"):assert obs==flat
    assert fingerprint(original.state_dict())==source["threader"]
    proof=dict(cfg=cfg,data=obs,flat=flat)
    if phase=="repeat":assert read(folder/"exam.json")["proof"]==proof
    mark=pin(proof)
    guard(h,t)
    save(loc,dict(stamp=mark,proof=proof,seconds=time.monotonic()-t))
    print("BALLOTBOXR",i,a,phase,mark[:12],flush=True)


if __name__=="__main__":
    fit.setup()
    h,out=map(Path,sys.argv[1:3])
    assert c.audit()==DECK
    for v in sys.argv[4:]:
        i=int(v)
        guard(h,time.monotonic())
        _,net,s,src=fit.source(h,out,i)
        items=c.evaluate(c.old.Lexicon(h,i))
        assert len(items)==2976
        for a in ALL[::(-1 if sys.argv[3]=="repeat"else 1)]:play(h,i,a,sys.argv[3],s,net,src,items)
