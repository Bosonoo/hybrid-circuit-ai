"""WORDBRIDGE. Internal command decisions before any writing. No actions."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wordbridge_fit as fit
import quilt_measure as q
import twinlock_measure as historical
from wordbridge_fit import t,w,f,cell,base,pin,torch,sha,fingerprint,read,save,guard,ARMS,CONDITIONS
from report import output


def files():
    return {**historical.files(),**fit.code(),"wordbridge_measure":sha(Path(__file__))}


def without(reader,args):
    # Only the reader's last scalar per word. Its ordinary memory and
    # learned evidence checks are untouched. Never change any presentation.
    x,*rest=args
    altered=x.clone()
    altered[:,:,-1]=0.
    return altered,*rest


def held(actor,d,rev):
    cases=[x for x in t.deck()if x[2]==d]
    assert len(cases)==48
    items=[(ws[k][0],qs)for _,_,_,_,ws,qs in cases for k in range(3)]
    state=actor.blank(len(items))
    log=[]
    for lines in zip(*(p for p,msg in items),strict=True):
        state,decisions=actor.receive(state,lines)
        log.append(decisions)
    proof=fingerprint(state)
    questions=list(zip(*(q for _,q in items),strict=True))
    out=[]
    for channel in t.CHANNELS[::-1]if rev else t.CHANNELS:
        hook=actor.reader.register_forward_pre_hook(without)if channel=="without"else None
        try:reply=actor.forks(state,questions,rev)
        finally:
            if hook is not None:hook.remove()
        assert proof==fingerprint(state)
        for h,(panel,j,depth,noun,ws,qs)in enumerate(cases):
            for k,(cards,end)in enumerate(ws):
                at=3*h+k
                messages=[row[at]for row in log]
                x,y,z=[row[at]for row in reply]
                a,b=[w.a.position(text,noun)+1 for text in qs[:2]]
                named=int(y["ok"]and y["intent"]==5 and y["point"]and y["site"]==b)
                literal=actor.check(x,2,noun,a)
                cancel=actor.check(z,1)*z["stayed"]
                opening=int(all(m["silent"]for m in messages))
                right=actor.check(y,5,end,b)if k<2 else actor.check(y,1)*y["stayed"]*named
                # A well-formed refusal without the right request and site is
                # still a failure on the strict matched test.
                out.append(dict(channel=channel,panel=panel,j=j,d=d,k=k,history=pin(cards),ask=pin(qs),
                     write=int(all(m["intent"]==7 for m in messages)),opening=opening,copy=literal,
                     repeat_mode=x["intent"],repeat_site=int(x["site"]==a),repeat_word=actor.exact(x,0,noun),
                     meaning=y["intent"],site=int(y["site"]==b),both=named,choice=y["action"],
                     answer=int(not y["silent"]),hops=y["hops"],stay=y["stayed"],right=right,
                     exact=actor.exact(y,2,end)if k<2 else -1,withdrew=z["silent"],cancel=cancel,
                     success=opening*literal*right*cancel,trace=pin([messages,x,y,z])))
    return sorted(out,key=lambda g:(g["channel"],g["panel"],g["j"],g["k"])),proof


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
    actor=q.Desk(s,layer,reader,"learn")
    out={}
    extra={}
    marks={}
    for d in sorted(range(5),reverse=rev):
        if d:
            out[str(d)],marks[str(d)]=held(actor,d,rev)
            extra[str(d)],marks["old"+str(d)]=historical.held(actor,d,rev)
        else:old,oldmarks=retention(actor,rev)
        guard(home,start)
    if variant=="frozen":
        past=read(f.path(home,i,a)/"exam.json")["proof"]
        assert past["model"]==model and past["data"]["learn"]==old
        assert past["held"]["learn"]==oldmarks
    assert cfg["floor"]==fingerprint(layer.state_dict())and model==fingerprint(reader.state_dict())
    proof=dict(version=files(),seed=i,arm=a,course=variant,config=pin(cfg),model=model,deck=fit.TEST,
               writer=cfg["writer"],floor=cfg["floor"],test=out,states=marks,old=old,prior=oldmarks,cross=extra)
    d=fit.path(home,i,a,variant)
    d.mkdir(parents=True,exist_ok=True)
    phase="repeat"if rev else "exam"
    if rev:assert proof==read(d/"exam.json")["proof"]
    dest=d/(phase+".json")
    if dest.exists():assert proof==read(dest)["proof"]
    else:save(dest,dict(proof=proof,mark=pin(proof),seconds=time.monotonic()-start))
    print("WORDBRIDGE",i,a,variant,phase,pin(proof)[:12],round(time.monotonic()-start,2),flush=True)


def grade(home):
    import wordbridge_counts as grade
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
                        banks=pin(v["states"]),earlier=pin(v["prior"]),pre_ms=round(1000*pre["seconds"])if training else 0,
                        fit_ms=round(1000*summary["seconds"])if training else 0,
                        exam_ms=round(1000*exam["seconds"]),repeat_ms=round(1000*back["seconds"])))
                if training:
                    for r in summary["rows"]:
                        table["steps"].append(dict(**tag,j=r["j"],t=r["index"],n=r["seen"],padded=r["padded"],
                           ok=r["ok"],addresses=r["addresses"],active=r["active"],ends=r["ends"],checks=r["checks"],
                           loss=round(1.e6*r["loss"]),norm=round(1.e6*r["norm"]),weights=r.get("model",""),
                           opt=r.get("optimizer","")))
                for name,data in v["old"].items():
                    table[name].extend(dict(**tag,**z)for z in data)
                for depth in "1234":
                    table["worlds"].extend(dict(**tag,**z)for z in v["test"][depth])
                    table["anchor"].extend(dict(**tag,**z)for z in v["cross"][depth])
    table.update(grade.totals(table))
    for k,data in table.items():
        for j in range(0,len(data),480):output(f"wordbridge_{k}_{j//480+1:03d}.csv",data[j:j+480])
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
