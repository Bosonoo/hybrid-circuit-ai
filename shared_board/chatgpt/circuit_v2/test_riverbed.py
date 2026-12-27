"""Test RIVERBED with fabricated perfect responses and counterexamples."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from riverbed_counts import assess,compare,verdict,deck,TIMING,FORMS,pin
from riverbed_cases import verify


def mock(t,f):
    return [dict(j=j,n=n,side=l,which=w,timing=t,form=f,asked=pin(q[FORMS.index(f)]),
                 prior=1,open=1,quiet=1,picked=1,held=1,aside=1,answer=4 if w!=2 else 1,
                 site=0,topic=1,echo=0,cancel=1,cancelled=1,changed=0,computed=1 if w!=2 else -1,
                 alternative=0,veto=int(w==2),untouched=int(w==2),intent=4,depth=2,complete=1,right=1)
            for j,(n,l,w,_,_,q,_)in enumerate(deck())]


def check():
    verify()
    ideal={(t,f):assess(mock(t,f)[::-1],t,f)for t in TIMING for f in FORMS}
    base={k:compare({},x,x)for k,x in ideal.items()}
    p=verdict(dict(seed=1),ideal,base)
    assert p["passed"]and p["whole"]==24 and not verdict(dict(seed=2),ideal,base)["carry"]
    items=mock("immediate","short")
    # One spoiled silence cannot be bought back by repairing another.
    for j in (2,5):
        items[j].update(answer=4,right=0,complete=0,veto=0)
        sample=assess([dict(x)for x in items],"immediate","short")
        if j==2:earlier=sample
        items[j]=mock("immediate","short")[j]
    move=compare({},sample,earlier)
    assert move["on"]==move["off"]==move["repaired"]==move["spoiled"]==1 and move["delta"]==0
    trial=dict(base)
    trial["immediate","short"]=move
    assert not verdict(dict(seed=1),ideal,trial)["safe"]
    items[0].update(answer=5,alternative=1,right=0,complete=0,intent=5)
    items[4].update(held=0,prior=0,complete=0)
    items[6].update(cancel=0,changed=1,complete=0)
    items[10].update(answer=1,right=0,complete=0,veto=1)
    a,b,c,_=assess(items,"immediate","short")
    assert sum(c)==a["groups"]==44 and a["opposed"]==22 and a["complete"]==140
    assert b["intent"]==b["withdraw"]==b["holder"]==b["guard"]==1 and a["stale"]==a["alternative"]==1
    prior=dict(ideal)
    prior["immediate","short"]=assess(items,"immediate","short")
    assert verdict(dict(seed=1),prior,base)["clean"]==0
    print("RIVERBED assessment and paired errors passed")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    check()
