"""WATCHWORD. Internal command decisions before any writing. No actions."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import watchword_fit as fit
import quilt_measure as q
from watchword_fit import t,w,f,cell,base,pin,torch,sha,fingerprint,read,save,guard,ARMS,CONDITIONS
from report import output


def files():
    return {**q.files(),**fit.code(),"watchword_measure":sha(Path(__file__))}


def held(actor,rev):
    rows=t.deck()
    state,left=actor.receive(actor.blank(len(rows)),[z[3]for z in rows])
    proof=fingerprint(state)
    contacts=actor.forks(state,list(zip(*(z[4]for z in rows),strict=True)),rev)
    out=[]
    for j,(pair,side,role,story,messages,triplet)in enumerate(rows):
        first=left[j]
        for mode,read,message in zip(t.MODES,contacts,messages,strict=True):
            x=read[j]
            item,who,where=triplet
            position=t.a.position(message,item)+1
            clear=int(mode in ("cancel","reverse"))
            prev=first["silent"]*int(first["intent"]==7)*first["ok"]
            asserted=int(x["point"]and x["site"]==position)
            known=(actor.three(x,triplet)if role==6 else [actor.exact(x,role-2,triplet[role-2])])
            valid=int(x["ok"]and x["intent"]==role and x["action"]==role)
            stated=valid*asserted*int(all(known))
            wait=actor.check(x,1)*x["stayed"]
            out.append(dict(j=j,pair=pair,side=side,role=role,mode=mode,
                    intro=pin(story),prompt=pin(message),read=prev,quiet=first["silent"],
                    need=position,site=x["site"],target=asserted,intent=x["intent"],action=x["action"],
                    clear=clear,margin=x["ok"],power=x["pulse"],hops=x["hops"],off=x["silent"],
                    keep=x["stayed"],asked=valid,words=int(all(known)),right=wait if clear else stated,
                    approved=prev*(wait if clear else stated),trace=pin([first,x])))
    assert proof==fingerprint(state)
    return out,proof


def retention(actor,rev):
    tests={"subjects":q.subject,"quartets":q.pairtest,"switches":q.switching,
           "four":lambda actor,rev:q.walking(actor,4,rev),"six":lambda actor,rev:q.walking(actor,6,rev)}
    data={}
    stamps={}
    for name in sorted(tests,reverse=rev):data[name],stamps[name]=tests[name](actor,rev)
    return data,stamps


@torch.no_grad()
def run(home,i,a,variant,rev,s,layer):
    start=time.monotonic()
    guard(home,start)
    reader,end=fit.load(home,i,a,variant)
    model=fingerprint(reader.state_dict())
    cfg=end["cfg"]
    assert fingerprint(layer.state_dict())==cfg["floor"]and pin(t.deck())==fit.TEST
    assert fingerprint(s.body)==cfg.get("view",cfg.get("embedding"))
    assert w.manifest()==f.DECK
    out={}
    marks={}
    versions=(variant,"restore")if variant=="split"else (variant,)
    for label in versions[::-1]if rev else versions:
        if variant=="split":reader.variant="flat"if label=="restore"else "split"
        actor=q.Desk(s,layer,reader,"learn")
        if rev:earlier,previous=retention(actor,rev)
        z,tag=held(actor,rev)
        if not rev:earlier,previous=retention(actor,rev)
        out[label]=dict(old=earlier,test=z)
        marks[label]=dict(key=tag,prior=previous)
        guard(home,start)
    if variant=="frozen":
        past=read(f.path(home,i,a)/"exam.json")["proof"]
        assert past["model"]==model and past["data"]["learn"]==earlier
        assert past["held"]["learn"]==previous
    assert cfg["floor"]==fingerprint(layer.state_dict())and model==fingerprint(reader.state_dict())
    proof=dict(version=files(),seed=i,arm=a,course=variant,config=pin(cfg),model=model,deck=fit.TEST,
               writer=cfg["writer"],floor=cfg["floor"],test=out,states=marks)
    d=fit.path(home,i,a,variant)
    d.mkdir(parents=True,exist_ok=True)
    phase="repeat"if rev else "exam"
    if rev:assert proof==read(d/"exam.json")["proof"]
    dest=d/(phase+".json")
    if dest.exists():assert proof==read(dest)["proof"]
    else:save(dest,dict(proof=proof,mark=pin(proof),seconds=time.monotonic()-start))
    print("WATCHWORD",i,a,variant,phase,pin(proof)[:12],round(time.monotonic()-start,2),flush=True)


def grade(home):
    import watchword_counts as grade
    table={k:[]for k in grade.RAW}
    for i in (1,2,3):
        if not all((fit.path(home,i,a,c)/"repeat.json").exists()for a in ARMS for c in CONDITIONS):continue
        for a in ARMS:
            for course in CONDITIONS:
                tag=dict(seed=i,arm=a,course=course)
                d=fit.path(home,i,a,course)
                reader,summary=fit.load(home,i,a,course)
                cfg=summary["cfg"]
                exam,back=[read(d/(stem+".json"))for stem in ("exam","repeat")]
                v=exam["proof"]
                assert back["proof"]==v and exam["mark"]==back["mark"]==pin(v)
                assert v["version"]==files()and v["config"]==pin(cfg)
                assert v["model"]==fingerprint(reader.state_dict())and v["deck"]==pin(t.deck())
                assert all(v[k]==value for k,value in tag.items())
                training=course!="frozen"
                pre=read(d/"pre.json")if training else None
                table["runs"].append(dict(**tag,writer=cfg["writer"],floor=cfg["floor"],
                        start=cfg["first"]if training else v["model"],model=v["model"],
                        practice=cfg["practice"],observed=cfg["seen"]if training else cfg["payload"],
                        schedule=cfg["order"],deck=v["deck"],cfg=v["config"],k=cfg["steps"]if training else 0,
                        tuned=cfg["tuned"]if training else 0,weights=cfg.get("parent",summary["mark"]["file"]),
                        recovery=pre["mark"]["file"]if training else "",final=summary["mark"]["file"],
                        result=exam["mark"],repeat=sha(d/"repeat.json"),replay=summary["replay"],
                        banks=pin(v["states"]),earlier=pin(v["states"][course]["prior"]),pre_ms=round(1000*pre["seconds"])if training else 0,
                        fit_ms=round(1000*summary["seconds"])if training else 0,
                        exam_ms=round(1000*exam["seconds"]),repeat_ms=round(1000*back["seconds"])))
                if training:
                    for r in summary["rows"]:
                        table["steps"].append(dict(**tag,j=r["j"],t=r["index"],n=r["seen"],padded=r["padded"],
                           ok=r["ok"],addresses=r["addresses"],active=r["active"],ends=r["ends"],checks=r["checks"],
                           loss=round(1.e6*r["loss"]),norm=round(1.e6*r["norm"]),weights=r.get("model",""),
                           opt=r.get("optimizer","")))
                for label,z in v["test"].items():
                    detail=dict(**tag,method=label)
                    table["trials"].extend(dict(**detail,**row)for row in z["test"])
                    for name,record in z["old"].items():
                        table[name].extend(dict(**detail,**row)for row in record)
    table.update(grade.totals(table))
    for k,data in table.items():
        for j in range(0,len(data),480):output(f"watchword_{k}_{j//480+1:03d}.csv",data[j:j+480])
    grade.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    home=Path(sys.argv[1])
    if sys.argv[2]=="grade":grade(home)
    else:
        assert sys.argv[2]in ("exam","repeat")
        rev=sys.argv[2]=="repeat"
        for arg in sys.argv[3:]:
            vals=arg.split("/")
            i=int(vals[0])
            old,s=base.load_base(home,i)
            floor=base.load(home,i,"keep",old)[0]
            arms=vals[1:]or ARMS
            for a in arms[::-1]if rev else arms:
                for c in CONDITIONS[::-1]if rev else CONDITIONS:run(home,i,a,c,rev,s,floor)
