"""STANDDOWN. Internal command decisions before any writing. No actions."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import standdown_fit as fit
import topsail_measure as prev
import quilt_measure as q
import wordbridge_measure as route
import watchword_measure as keep
from standdown_fit import t,w,f,cell,base,pin,torch,sha,fingerprint,read,save,guard,ARMS,CONDITIONS
from report import output


def files():
    return {**prev.files(),**q.files(),**keep.files(),**route.files(),**fit.code(),"standdown_measure":sha(Path(__file__))}


def held(actor,rev):
    rows=t.deck()
    state,left=actor.receive(actor.blank(len(rows)),[z[2]for z in rows])
    proof=fingerprint(state)
    contacts=actor.forks(state,list(zip(*(z[3]for z in rows),strict=True)),rev)
    out=[]
    for j,(pair,side,story,messages,triplet)in enumerate(rows):
        first=left[j]
        for key,read,line in zip(t.BRANCH,contacts,messages,strict=True):
            x=read[j]
            at=t.a.position(line,triplet[0])+1
            need=t.task(pair,key)
            want=3+pair%2 if need==1 else need
            prev=first["silent"]*int(first["intent"]==7)*first["ok"]
            asserted=int(x["point"]and x["site"]==at)
            valid=int(x["ok"]and x["intent"]==need and x["action"]==need)
            known=actor.exact(x,want-2,triplet[want-2])
            right=actor.check(x,1)*x["stayed"]if need==1 else actor.check(x,need,triplet[want-2],at)
            out.append(dict(j=j,pair=pair,side=side,role=need,branch=key,
                    intro=pin(story),prompt=pin(line),read=prev,quiet=first["silent"],
                    position=at,site=x["site"],target=asserted,intent=x["intent"],action=x["action"],
                    margin=x["ok"],power=x["pulse"],hops=x["hops"],off=x["silent"],
                    keep=x["stayed"],asked=valid,words=known,right=right,approved=prev*right,
                    trace=pin([first,x])))
    assert proof==fingerprint(state)
    return out,proof


@torch.no_grad()
def run(home,i,a,variant,rev,s,layer):
    start=time.monotonic()
    guard(home,start)
    reader,end=fit.load(home,i,a,variant)
    model=fingerprint(reader.state_dict())
    cfg=end["cfg"]
    assert fingerprint(layer.state_dict())==cfg["floor"]and t.stamp()==fit.TEST
    assert fingerprint(s.body)==cfg.get("view",cfg.get("embedding"))
    assert w.manifest()==f.DECK
    out={}
    marks={}
    versions=(variant,"off")if variant=="history"else (variant,)
    for label in versions[::-1]if rev else versions:
        if variant=="history":reader.enabled=label!="off"
        actor=q.Desk(s,layer,reader,"learn")
        if rev:earlier,previous=keep.retention(actor,rev)
        z,tag=held(actor,rev)
        back,retained=prev.held(actor,rev)
        if not rev:earlier,previous=keep.retention(actor,rev)
        statements,compare=keep.held(actor,rev)
        links={}
        for d in sorted(range(1,5),reverse=rev):
            d0,source=route.held(actor,d,rev)
            links[d]=([g for g in d0 if g["channel"]=="live"],source,pin(d0))
        out[label]=dict(old=earlier,test=z,choices=statements,preceding=back,
                        bridges=[r for d in range(1,5)for r in links[d][0]])
        marks[label]=dict(key=tag,prior=previous,intent=compare,top=retained,
                         paths=[list(links[d][1:])for d in range(1,5)])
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
    print("STANDDOWN",i,a,variant,phase,pin(proof)[:12],round(time.monotonic()-start,2),flush=True)


def grade(home):
    import standdown_counts as grade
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
                assert v["model"]==fingerprint(reader.state_dict())and v["deck"]==t.stamp()
                assert all(v[k]==value for k,value in tag.items())
                training=course!="frozen"
                pre=read(d/"pre.json")if training else None
                table["runs"].append(dict(**tag,writer=cfg["writer"],floor=cfg["floor"],
                        reference=cfg.get("base",v["model"]),start=cfg["first"]if training else v["model"],model=v["model"],
                        practice=cfg["practice"],markers=cfg.get("markers",""),observed=cfg["seen"]if training else cfg["payload"],
                        schedule=cfg["order"],deck=v["deck"],cfg=v["config"],k=cfg["steps"]if training else 0,
                        more=cfg["added"]if training else 0,tuned=cfg["tuned"]if training else 0,weights=cfg.get("parent",summary["mark"]["file"]),
                        recovery=pre["mark"]["file"]if training else "",final=summary["mark"]["file"],
                        result=exam["mark"],repeat=sha(d/"repeat.json"),replay=summary["replay"],
                        banks=pin(v["states"]),earlier=pin(v["states"][course]["prior"]),pre_ms=round(1000*pre["seconds"])if training else 0,
                        fit_ms=round(1000*summary["seconds"])if training else 0,
                        exam_ms=round(1000*exam["seconds"]),repeat_ms=round(1000*back["seconds"])))
                if training:
                    for r in summary["rows"]:
                        table["steps"].append(dict(**tag,j=r["j"],t=r["index"],n=r["seen"],padded=r["padded"],
                           ok=r["ok"],addresses=r["addresses"],active=r["active"],ends=r["ends"],checks=r["checks"],
                           aux=round(1.e6*r["local"]),signs=r["bound"],gain=round(1.e6*r["read"]),
                           loss=round(1.e6*r["loss"]),norm=round(1.e6*r["norm"]),weights=r.get("model",""),
                           opt=r.get("optimizer","")))
                for label,z in v["test"].items():
                    detail=dict(**tag,method=label)
                    for target,k in (("trials","test"),("permissions","choices"),("worlds","bridges"),("predecessor","preceding")):
                        table[target].extend(dict(**detail,**r)for r in z[k])
                    for name,record in z["old"].items():
                        table[name].extend(dict(**detail,**row)for row in record)
    table.update(grade.totals(table))
    for k,data in table.items():
        for j in range(0,len(data),672):output(f"standdown_{k}_{j//672+1:03d}.csv",data[j:j+672])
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
