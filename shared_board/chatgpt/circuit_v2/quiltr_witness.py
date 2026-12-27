"""QUILTR. Cross the frozen state and its reader before asking a location."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from loom_counts import rows,buckets

def verification(data):
    groups=buckets(data,"seed","origin","reader","prompt")
    reports=[]
    results={}
    fields=("said","requested","role","site","veto","one","two","walk","copy","selected",
            "opposite","holder","offered","exact","right","alternate","silent","fixed")
    for i in (1,2,3):
        for arm in ("quilt","quiltr"):
            ref,=[v for v in rows("summary",arm)if v["seed"]==i and v["arm"]=="rc"and v["method"]=="learn"]
            for other in ("quilt","quiltr"):
                for name in ("same","again","named","swapped"):
                    group=groups[i,arm,other,name]
                    assert len(group)==48 and [m["j"]for m in group]==list(range(48))
                    result={f:sum(x[f]for x in group)for f in fields}
                    if arm==other and name=="same":assert result["right"]==ref["where"]
                    assert all(r["right"]<=min(r["offered"],r["exact"])and r["offered"]<=r["said"]for r in group)
                    assert result["silent"]+result["said"]==48
                    results[i,arm,other,name]=result
                    reports.append(dict(seed=i,origin=arm,reader=other,prompt=name,**result))
    assert len(groups)==len(reports)
    return reports


def measure(actor,agent,state,lines,deck,opposite):
    snap=actor["mark"](state)
    other,replies=agent.receive(state,lines)
    assert actor["mark"](state)==snap
    records=[]
    for j,res in enumerate(replies):
        goal,rival=deck[j][2][::(-1 if opposite else 1)]
        y=res["action"]
        # The relay uses the last lexical position for both fixed-two and
        # walk-to-end. Count a different route to the same word separately.
        mode=0 if y==2 else 1 if y==3 else 2 if y in (4,5)else -1
        hit=lambda n,k:int(agent.exact(res,n,k))
        offered=int(mode>=0 and hit(mode,goal[2]))
        records.append(dict(j=j,request=actor["pin"](lines[j]),state=snap,
             choice=y,intent=res["intent"],start=res["site"],links=res["hops"],
             silent=res["silent"],said=1-res["silent"],fixed=res["stayed"],
             requested=int(res["intent"]==4),role=int(y==4),site=int(res["site"]==0),
             veto=int(res["intent"]==1),copy=int(y==2),one=int(y==3),two=int(y==4),walk=int(y==5),
             selected=hit(0,goal[0]),holder=hit(1,goal[1]),opposite=hit(2,rival[2]),
             exact=hit(2,goal[2]),offered=offered,right=agent.check(res,4,goal[2]),
             alternate=int(offered and y!=4),trace=actor["pin"](res)))
    return records


def visit(home,i,rev):
    import quilt_measure as first
    import quiltr_measure as last
    from quilt_measure import base,w,pin,sha,fingerprint,read,guard
    start=time.monotonic()
    here=home/"v2quiltr27"/str(i)/"witness"
    assert here.resolve()==here and not any((p/".git").exists()for p in (here,*here.parents))
    here.mkdir(parents=True,exist_ok=True)
    prior,s=base.load_base(home,i)
    floor=base.load(home,i,"keep",prior)[0]
    seal=fingerprint(floor.state_dict())
    deck=w.b.deck()
    subjects={}
    devices={}
    sources={}
    earlier={}
    records={}
    for name,lib in (("quilt",first),("quiltr",last)):
        d=lib.f.path(home,i,"rc")
        reader,end=lib.f.load(home,i,"rc")
        receipt,=[r for r in rows("fits",name)if r["seed"]==i and r["arm"]=="rc"]
        ref=read(d/"exam.json")["proof"]
        assert ref==read(d/"repeat.json")["proof"]
        assert ref["model"]==fingerprint(reader.state_dict())and ref["version"]==lib.files()
        assert receipt["repeat"]==sha(d/"repeat.json")and pin(ref)==receipt["result"]
        assert seal==end["cfg"]["floor"]
        sources[name]=pin(receipt)
        actor=lib.Desk(s,floor,reader,"learn")
        state=actor.blank(len(deck))
        for k in range(3):
            state,result=actor.receive(state,[e[0][k]for e in deck])
        subjects[name]=state
        devices[name]=actor
        earlier[name]=ref["data"]["learn"]["subjects"]
    settings=dict(mark=fingerprint,pin=pin)
    queries={"same":[e[0][3]for e in deck],"again":["Which place did it go to?"]*48,
             "named":["Where is the "+e[2][0][0]+"?"for e in deck]}
    assert set(queries["same"])=={"Where is it?"}
    order=lambda a:sorted(a,reverse=rev)
    assert all(deck[j^1][2][0]==r[2][1]for j,r in enumerate(deck))
    for name in order(subjects):
        bank,topic=subjects[name]
        swapped=topic[first.torch.arange(len(deck))^1]
        assert first.torch.equal(swapped[first.torch.arange(len(deck))^1],topic)
        for reader in order(devices):
            for prompt in order((*queries,"swapped")):
                counter=prompt=="swapped"
                state=(bank,swapped if counter else topic)
                sample=measure(settings,devices[reader],state,queries.get(prompt,queries["same"]),deck,counter)
                if prompt=="same"and name==reader:
                    assert [q["right"]for q in sample]==[e["where"]for e in earlier[name]]
                records[name,reader,prompt]=[dict(seed=i,origin=name,reader=reader,prompt=prompt,**r)for r in sample]
    data=[q for k in sorted(records)for q in records[k]]
    assert fingerprint(floor.state_dict())==seal and len(data)==48*16
    receipt=dict(seed=i,model=seal,code=sha(Path(__file__)),earlier=sources,data=data)
    if rev:assert receipt==read(here/"exam.json")
    target=here/("repeat.json"if rev else "exam.json")
    if target.exists():assert read(target)==receipt
    else:first.save(target,receipt)
    print("QUILTR witness",i,pin(receipt)[:12],round(time.monotonic()-start,2),flush=True)
    guard(home,start)
    return data


def verify():
    reports=verification(list(rows("witness","quiltr")))
    assert reports==list(rows("witnesses","quiltr"))
    for v in reports:
        if v["prompt"]=="same"and v["reader"]==v["origin"]:
            print(v["seed"],v["origin"],v["exact"],v["offered"],v["right"])


def main(home,stage):
    import torch
    from report import output
    assert stage in ("exam","repeat")
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    with torch.no_grad():data=[row for i in range(1,4)for row in visit(home,i,stage=="repeat")]
    if stage=="repeat":
        reports=verification(data)
        for j in range(0,len(data),480):output(f"quiltr_witness_{j//480+1:03d}.csv",data[j:j+480])
        output("quiltr_witnesses_001.csv",reports)
        verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if len(sys.argv)>1:main(Path(sys.argv[1]),sys.argv[2])
    else:verify()
