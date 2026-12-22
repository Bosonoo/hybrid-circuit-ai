"""INQUIRY. Reuse the very same requested and written words, before choosing new wording."""
from pathlib import Path
import sys
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import inquiry_run as train
from inquiry_run import probe,read,digest,put,folder,r,MODES

STYLES=probe.task.old.FORMS
CODE=("inquiry_transfer",*train.CODE)


def config(h,a,i):
    loc=folder(h,a,i,"local")
    assert read(loc/"settings.json")==train.config(h,a,i,"local")
    assert read(loc/"restart.json")==dict(result=digest(loc/"result.json"),matched=1)
    s=probe.folder(h,a,i)
    assert read(s/"settings.json")==probe.config(h,a,i)
    earlier=read(s/"result.json")
    assert earlier["totals"]==probe.verify(earlier["sources"],earlier["inspections"])
    assert read(s/"restart.json")==dict(setup=digest(s/"settings.json"),result=digest(s/"result.json"),
                                       proof=probe.signature(earlier["totals"]))
    return dict(code=probe.desk.files(CODE),test=digest(s/"restart.json"),fit=digest(loc/"restart.json"))


def tally(rows):
    group={}
    assert len(rows)==len(MODES)*8*18
    for style in STYLES:
        part=[x for x in rows if x["style"]==style]
        for fresh in (0,1):
            sub=[x for x in part if int(x["q"]>=2)==fresh]
            expected=48 if fresh else 24
            base={(x["j"],x["draw"],x["q"],x["topic"]):x["hit"] for x in sub if x["mode"]=="fixed"}
            assert len(base)==expected
            for arm in MODES:
                s=[x for x in sub if x["mode"]==arm]
                assert len(s)==expected and len({(x["j"],x["draw"],x["q"],x["topic"]) for x in s})==expected
                def change(t):
                    return t["hit"]-base[t["j"],t["draw"],t["q"],t["topic"]]
                g=dict(n=expected,fixed=sum(change(x)>0 for x in s),spoiled=sum(change(x)<0 for x in s),
                    name_spoiled=sum(x["topic"]==0 and change(x)<0 for x in s),
                    available=sum(x["available"] for x in s),hit=sum(x["hit"] for x in s),
                    present=sum(x["present"] for x in s),names=sum(x["hit"] for x in s if x["topic"]==0),
                    jobs=sum(x["hit"] for x in s if x["topic"]==1),items=sum(x["hit"] for x in s if x["topic"]==2))
                group.setdefault(style,{}).setdefault(arm,{})["fresh" if fresh else "earlier"]=g
    for style in STYLES:
        for arm in MODES:
            x=group[style][arm]
            p=x["fresh"]
            x["gate"]=int(p["hit"]>=40 and p["fixed"]>=p["spoiled"]+3 and
                       p["name_spoiled"]+x["earlier"]["name_spoiled"]==0 and x["earlier"]["spoiled"]<=1)
    return group


def measure(site,agent,bank,name):
    j,d,style=site
    net=agent.word
    avail=int(bank is not None)
    b=bank if avail else net.initial(1)
    original=b.clone()
    inventory=probe.inventory(net,b)
    for q,group in enumerate(probe.PANELS):
        for t,sentence in enumerate(group):
            _,role,cue=probe.vote(agent,sentence)
            rec,y=probe.probe(net,b,cue)
            # Only the examiner knows whose name, job or item was used.
            word=(name,probe.c.STARTS[j][1],probe.c.STARTS[j][2])[t]
            target=agent.net.writer.reader.tokens(word)+[3] if word else []
            which=probe.matches(inventory,target)
            yield dict(j=j,draw=d,style=style,q=q,topic=t,role=role,valid=int(bool(word)),
                   available=avail,present=int(avail and bool(which)),winner=int(rec["location"] in which),
                   hit=int(avail and bool(word) and rec["clear"] and y==target),**rec)
    assert torch.equal(b,original)


def load_arm(net,loc,arm,original):
    if arm=="fixed":
        net.topic.load_state_dict(original)
        assert r.checksum(net)==read(loc/"settings.json")["original"]
    else:
        path=loc/(arm+".pt")
        m=read(loc/(arm+".json"))
        assert m["parameters"]==digest(path)
        net.topic.load_state_dict(torch.load(path,weights_only=True,map_location="cpu"))
        assert r.checksum(net)==m["weights"]


@torch.no_grad()
def run(h,a,i,again):
    assert sys.flags.isolated and not sys.flags.optimize
    loc=folder(h,a,i,"local")
    setup=config(h,a,i)
    proof=put(loc/"transfer_setup.json",setup,again)
    old=read(probe.folder(h,a,i)/"result.json")
    cfg,actors,_=probe.parent.construct(h,a,i)
    assert probe.signature(cfg)==probe.desk.spec(h,a,i)["setup"]
    current=actors["own"].desk
    net=current.word
    before={k:x.detach().clone() for k,x in net.topic.state_dict().items()}
    assert r.checksum(net)==read(loc/"settings.json")["original"]
    seen=[]
    def key(row):
        return tuple(row[t] for t in ("j","draw","style","q","topic"))
    matched={key(row):row for row in old["inspections"] if row["mode"]=="raw"}
    for order in (probe.task.SITES[::-1] if again else probe.task.SITES):
        b,name,reached,meta=probe.restore(h,a,i,order,current)
        assert meta in old["sources"]
        for arm in (MODES[::-1] if again else MODES):
            load_arm(net,loc,arm,before)
            for row in measure(order,current,b,name):
                if arm=="fixed":
                    assert all(matched[key(row)][k]==value for k,value in row.items())
                row.update(mode=arm,bank=meta["bank"])
                seen.append(row)
        load_arm(net,loc,"fixed",before)
    seen.sort(key=lambda x:(*key(x),x["mode"]))
    t=tally(seen)
    receipt=put(loc/"transfer.json",dict(setup=proof,rows=seen,totals=t),again)
    if again:
        put(loc/"transfer_restart.json",dict(result=receipt,matched=1))
    print(a,i,again,[[t[z][m]["fresh"]["hit"] for m in MODES] for z in STYLES])


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),"--restart" in sys.argv)
