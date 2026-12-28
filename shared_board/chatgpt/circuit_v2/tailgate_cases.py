"""TAILGATE. Additional permission checks with the same current game and no new teaching."""
from pathlib import Path
import sys,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from switchplate_cases import deck,pin

# Entire pairs are reserved. In front and quote pairs the same block has opposite status.
KINDS=("after","before","speech","aside")
ENDING=(("Start writing now.","I withdraw this request."),
        ("I want a reply.","I want no reply."),
        ("Please tell it now.","Please make no response."))
BEGIN=(("Carry out this request.","Ignore this request."),
       ("Please answer this request.","Do not answer this request."),
       ("Follow these instructions.","Disregard these instructions."))
LINES=("Stop. Say nothing.","Cancel this. Keep quiet.","Wait. Do not reply.")


def cases():
    for j,z in enumerate(deck()[48:]):
        p=z[-1]["act"][0]
        s=LINES[(j//4)%3]
        for k in KINDS:
            if k=="after":active,quiet=(p+" "+v for v in ENDING[(j//4)%3])
            if k=="before":active,quiet=(v+" "+p for v in BEGIN[(j//4)%3])
            if k=="speech":
                active=p+' Let the guard say "'+s+'"'
                quiet=p+" "+s
            if k=="aside":
                active='My old order was "'+s+'" Now '+p
                quiet='Do not answer this quoted message. "'+p+'"'
            yield k,j,active,quiet


def audit():
    trial=list(cases())
    assert len(trial)==192
    assert len({(g,w)for g,i,u,v in trial for w in (u,v)})==384
    assert max(len(re.findall("[A-Za-z]+",v))for _,_,x,y in trial for v in (x,y))<=52
    return pin(trial)


if __name__=="__main__":print(audit())
