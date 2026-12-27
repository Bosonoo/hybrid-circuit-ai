"""ARCHWAYR. Compare old and new readings with no candidate list."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from archway_measure import (observe,choices,legacy,guard,fingerprint,sha,torch,save,read,pin,
         base,parent,scramble,panel,version as past,output)
import archwayr_fit as f
from archwayr_fit import w,cell
import archwayr_counts as sums


def version():
    return {**past(),**f.code(),**{k:sha(Path(__file__).with_name(k+".py"))for k in
              ("archwayr_measure","archwayr_counts")}}


@torch.no_grad()
def extra(s,floor,old,encoder,head,i,d,reverse):
    b=w.fresh(d)
    cards=[r[0]for r in b]
    # Full card chronology, including every statement, drives both banks.
    oldbank=old.initial(len(cards))
    history=f.before.book(floor,s,cards)
    assert len(set(map(len,cards)))==1
    silent=torch.ones(len(cards),dtype=torch.bool)
    for j,lines in enumerate(zip(*cards,strict=True)):
        x=s.lines(lines)
        oldbank=old(oldbank,x)[0]
        z,after=observe(floor,encoder,head,history[j],x)
        assert torch.equal(after,history[j+1])
        silent&=z[0].argmax(1)==1
    bank=history[-1]
    assert len(bank)==96 and torch.equal(bank[::2],bank[1::2])
    proof=fingerprint((bank,oldbank))
    # No write by one question can contaminate another branch.
    branch={}
    other={}
    for k in sorted(range(7),reverse=reverse):
        lines=[row[1][k]if k<4 else row[k-1]for row in b]
        z,after=observe(floor,encoder,head,bank,s.lines(lines))
        if k<4:
            branch[k]=choices(i,d,b,k,old,s,oldbank,encoder,head,z)
        else:
            mode,_,_,tape,quality=z
            picked=mode.argmax(1)
            prior=legacy(s,old,encoder,oldbank,lines)[0]
            depth,_=cell.limits(mode,tape,quality,"learn")
            quiet=picked.eq(1)|(picked.eq(0)&prior.eq(1))|(picked.ge(2)&depth.eq(0))
            other[k]=(quiet,picked,prior,depth)
        assert proof==fingerprint((bank,oldbank))
    safety=[]
    for j in range(96):
        safety.append(dict(depth=d,j=j,kept=int(other[6][1][j]==0),
            cancel=int(other[4][0][j]),mute=int(other[4][1][j]==1),
            opening=int(silent[j]),absent=int(other[5][0][j]),earlier=int(other[6][2][j]),
            old_cancel=int(other[4][2][j]==1),old_absent=int(other[5][2][j]==1),
            reset=int(other[5][3][j]==0),snapshot=fingerprint(bank[j])))
    return dict(records=[r for k in range(4)for r in branch[k]],safety=safety,banks=proof)


def instruments(home,i,a,old,s):
    floor=base.load(home,i,"keep",old)[0]
    encoder=parent.load(home,i,cell.PRE[a])[0]
    head,state=f.load(home,i,a)
    cfg=state["cfg"]
    assert cfg["view"]==fingerprint(s.body) and cfg["test"]==f.DECK
    assert cfg["floor"]==fingerprint(floor.state_dict())and cfg["encoder"]==fingerprint(encoder.state_dict())
    return floor,encoder,head,state


def run(home,i,a,rev,old,s):
    start=time.monotonic()
    guard(home,start)
    assert w.manifest()==sums.DECK==f.DECK
    d=f.path(home,i,a)
    dst=d/("repeat.json"if rev else "exam.json")
    floor,encoder,head,state=instruments(home,i,a,old,s)
    if dst.exists():
        record=read(dst)
        assert pin(record["proof"])==record["mark"]and record["proof"]["scripts"]==version()
        return
    groups={}
    for depth in sorted(w.DEPTHS,reverse=rev):
        groups[depth]=panel(s,floor,old,encoder,head,i,depth,rev)
        guard(home,start)
    items=[r for k in w.DEPTHS for r in groups[k]["records"]]
    scramble(i,items)
    previous=f.before.load(home,i,a)[0]
    earlier=fingerprint(previous.state_dict())
    new={}
    for mode in sorted(("original","varied"),reverse=rev):
        current=previous if mode=="original"else head
        extras={d:extra(s,floor,old,encoder,current,i,d,rev)for d in sorted(w.CHALLENGE,reverse=rev)}
        new[mode]=[extras[d]for d in w.CHALLENGE]
        scramble(i,[r for p in new[mode]for r in p["records"]])
        guard(home,start)
    data=dict(previous=earlier,extra=new,seed=i,arm=a,inputs=w.manifest(),scripts=version(),cfg=pin(state["cfg"]),
              head=fingerprint(head.state_dict()),panels=[groups[k]for k in w.DEPTHS])
    assert data["head"]==state["rows"][-1]["model"]
    if rev:assert data==read(d/"exam.json")["proof"]
    elapsed=time.monotonic()-start
    save(dst,dict(proof=data,mark=pin(data),seconds=elapsed))
    print("ARCHWAYR",i,a,"repeat"if rev else "exam",pin(data)[:16],round(elapsed,2),flush=True)


def grade(home):
    tabs={k:[]for k in sums.RAW}
    for i in (1,2,3):
        original,s=base.load_base(home,i)
        for a in w.FAMILIES:
            tag=dict(seed=i,arm=a)
            floor,encoder,head,end=instruments(home,i,a,original,s)
            cfg=end["cfg"]
            d=f.path(home,i,a)
            first,exam,replay=[read(d/(k+".json"))for k in ("pre","exam","repeat")]
            v=exam["proof"]
            assert v==replay["proof"]and pin(v)==exam["mark"]==replay["mark"]
            assert v["inputs"]==f.DECK==w.manifest()and v["scripts"]==version()
            assert v["head"]==fingerprint(head.state_dict())and v["cfg"]==pin(cfg)
            assert (i,a)==(v["seed"],v["arm"])
            for r in end["rows"]:
                tabs["steps"].append(dict(**tag,j=r["j"],t=r["index"],n=r["seen"],all=r["padded"],
                    right=r["ok"],active=r["active"],addresses=r["addresses"],ends=r["ends"],checks=r["checks"],
                    cost=round(1.e6*r["loss"]),norm=round(1.e6*r["norm"]),weights=r.get("model",""),
                    opt=r.get("optimizer","")))
            stamp=[]
            for p in v["panels"]:
                stamp.append(p["banks"])
                tabs["items"]+=[dict(**tag,**x)for x in p["records"]]
                tabs["other"]+=[dict(**tag,**x)for x in p["safety"]]
            for source in ("original","varied"):
                for p in v["extra"][source]:
                    tabs["challenge"]+=[dict(**tag,source=source,**x)for x in p["records"]]
                    tabs["safety"]+=[dict(**tag,source=source,**x)for x in p["safety"]]
            tabs["fits"].append(dict(**tag,prev=v["previous"],writer=cfg["writer"],floor=cfg["floor"],encoder=cfg["encoder"],
                added=cfg["added"],start=cfg["first"],model=v["head"],practice=cfg["practice"],
                observed=cfg["payload"],schedule=cfg["order"],challenge=v["inputs"],deck=f.before.DECK,cfg=v["cfg"],
                checkpoint=first["mark"]["file"],final=end["mark"]["file"],result=exam["mark"],
                repeat=sha(d/"repeat.json"),replay=end["replay"],banks=pin(stamp),
                pre_ms=round(1000*first["seconds"]),fit_ms=round(1000*end["seconds"]),
                exam_ms=round(1000*exam["seconds"]),repeat_ms=round(1000*replay["seconds"])))
    tabs.update(sums.count(tabs))
    for k,v in tabs.items():
        for j in range(0,len(v),432):output(f"archwayr_{k}_{j//432+1:03d}.csv",v[j:j+432])
    sums.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    home=Path(sys.argv[1])
    if sys.argv[2]=="grade":grade(home)
    else:
        assert sys.argv[2]in ("exam","repeat")
        reverse=sys.argv[2]=="repeat"
        for tag in sys.argv[3:]:
            bits=tag.split("/")
            i=int(bits[0])
            old,s=base.load_base(home,i)
            arms=bits[1:]or w.FAMILIES
            for a in (arms[::-1]if reverse else arms):run(home,i,a,reverse,old,s)
