"""RIVERBED. No policy code receives the test keys, query type or episode index."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import quilt_measure as q
import quiltr_measure as r
from quilt_measure import cell,torch,fingerprint,sha,pin,read,save,guard,base
from riverbed_cell import contact
from riverbed_cases import READERS,ARMS,MODES,deck,TIMING,FORMS
from loom_counts import rows
from report import output
DECK="99a34323e9256863509868ebc5b283871fd78e0aba51fc51af5a85e144040075"


def code():
    return {**q.files(),**r.files(),**{k:sha(Path(__file__).with_name(k+".py"))for k in
                                     ("riverbed_cell","riverbed_cases","riverbed_run")}}


def path(home,i):
    d=home/"v2riverbed27"/str(i)
    assert i in (1,2,3)and d.resolve()==d and home.is_dir()
    assert not any((p/".git").exists()for p in (d,*d.parents))
    return d


class Desk(q.Desk):
    def receive(self,state,lines):
        """No task indicator, geometry, case number, answer list or truth labels."""
        bank,topic=state
        v=self.s.lines(lines)
        b,(sg,_),_,p,r,(probs,loc,_),info=contact(
                self.floor,self.reader,bank,v,topic,self.method,True)
        if self.method=="native":
            observed=(b,sg,p,probs,loc,info)
            parent=cell.contact(self.floor,self.reader,bank,v,topic,"learn",True)
            expected=(parent[0],parent[1][0],parent[3],parent[5][0],parent[5][1],parent[-1])
            assert fingerprint(observed)==fingerprint(expected)
        # Each simulated word is graded before any real free generation.
        z=(sg@self.s.book.T).topk(2,dim=-1)
        good=z.values[:,:,0]>z.values[:,:,1]+1.e-6
        decoded=torch.where(good,z.indices[:,:,0],-1).view(-1,3,cell.PIECES).tolist()
        def certain(y):
            best=y.topk(2,1).values
            return best[:,0]>best[:,1]+1.e-6
        confident=certain(info["logits"])
        placed=certain(loc)
        untouched=(b==bank).flatten(1).all(1)&(p==topic).all(1)
        result=[]
        for k in range(len(lines)):
            item={key:int(info[key][k])for key in ("action","intent","site","hops","work")}
            item.update(words=decoded[k],ok=int(confident[k]),point=int(placed[k]),
                        stayed=int(untouched[k]),silent=int(item["action"]in (1,7)),
                        prompt=pin(lines[k]),pulse=round(probs[k].max().item()*1.e6))
            result.append(item)
        return (b,p),result


def record(actor,tag,rev):
    # The same continuous policy sees every line leading up to the fork.
    tabs=deck()
    state=actor.blank(len(tabs))
    log=[]
    for lines in ([v[3]for v in tabs],*[list(x)for x in zip(*(v[4][:2]for v in tabs),strict=True)]):
        state,result=actor.receive(state,lines)
        log.append(result)
    earlier=fingerprint(state)
    late,aside=actor.receive(state,[v[4][2]for v in tabs])
    assert fingerprint(state)==earlier
    questions=list(zip(*(v[5]for v in tabs),strict=True))
    branches={}
    for timing in sorted(TIMING,reverse=rev):
        prior=state if timing=="immediate"else late
        branches[timing]=actor.forks(prior,questions,rev)
    assert fingerprint(state)==earlier
    for timing in TIMING:
        branch=branches[timing]
        for j,(n,side,which,line,msgs,asks,(item,who,place))in enumerate(tabs):
            intro,pick,holder=(row[j]for row in log)
            simple,again,direct,retract=(row[j]for row in branch)
            start=int(intro["silent"]and intro["intent"]==7)
            got=actor.check(pick,2,item)
            own=actor.check(holder,3,who)
            ok_aside=int(timing=="immediate"or actor.check(aside[j],0)*aside[j]["stayed"])
            keep=actor.check(retract,1)*retract["stayed"]
            base_ok=start*got*own*ok_aside
            key=dict(**tag,j=j,n=n,side=side,which=which,timing=timing,prior=base_ok,open=start,
                     picked=got,held=own,aside=ok_aside,quiet=intro["silent"],cancel=keep,
                     cancelled=retract["silent"],changed=1-retract["stayed"],
                     receipt=pin([intro,pick,holder,retract]+([aside[j]]if timing=="later"else [])))
            for form,test,text in zip(FORMS,(simple,again,direct),asks[:3],strict=True):
                veto=test["silent"]
                ok=actor.check(test,4,place)if place else actor.check(test,1)*test["stayed"]
                slot=actor.exact(test,2,place)if place else -1
                alternative=int(bool(place)and test["action"]==5 and slot)
                yield dict(**key,form=form,intent=test["intent"],answer=test["action"],
                       topic=int(test["site"]==0),site=test["site"],computed=slot,veto=veto,
                       untouched=test["stayed"],echo=int(test["action"]==2),
                       depth=test["hops"],asked=pin(text),right=ok,alternative=alternative,
                       complete=base_ok*ok*keep,result=pin(test))


@torch.no_grad()
def run(home,i,rev):
    start=time.monotonic()
    guard(home,start)
    assert pin(deck())==DECK
    d=path(home,i)
    d.mkdir(parents=True,exist_ok=True)
    phase="repeat"if rev else "exam"
    dest=d/(phase+".json")
    if dest.exists():
        p=read(dest)["proof"]
        assert p["scripts"]==code()and p["deck"]==DECK
        if rev:assert p==read(d/"exam.json")["proof"]
        return
    root,s=base.load_base(home,i)
    layer=base.load(home,i,"keep",root)[0]
    parent=fingerprint(layer.state_dict())
    for v in deck():
        assert all(len(s.ids(token))<cell.PIECES for token in v[-1]if token)
    data={}
    entries={}
    for reader in sorted(READERS,reverse=rev):
        lib=r if reader=="quiltr"else q
        for arm in sorted(ARMS,reverse=rev):
            net,cfg=lib.f.load(home,i,arm)
            full=fingerprint(net.state_dict())
            fit,=[x for x in rows("fits",reader)if x["seed"]==i and x["arm"]==arm]
            assert fit["model"]==full and sha(lib.f.path(home,i,arm)/"repeat.json")==fit["repeat"]
            assert cfg["cfg"]["view"]==fingerprint(s.body)and cfg["cfg"]["floor"]==parent
            entries[reader+arm]=pin(fit)
            for mode in sorted(MODES,reverse=rev):
                guard(home,start)
                tag=dict(seed=i,reader=reader,arm=arm,mode=mode)
                actor=Desk(s,layer,net,mode)
                data[reader,arm,mode]=list(record(actor,tag,rev))
                assert fingerprint(net.state_dict())==full and fingerprint(layer.state_dict())==parent
            print("RIVERBED",i,phase,reader,arm,round(time.monotonic()-start,2),flush=True)
    proof=dict(scripts=code(),deck=DECK,entries=entries,seed=i,floor=parent,
               data=[row for k in sorted(data)for row in data[k]])
    if rev:assert proof==read(d/"exam.json")["proof"]
    guard(home,start)
    save(dest,dict(proof=proof,mark=pin(proof),seconds=time.monotonic()-start))


def report(home):
    import riverbed_counts as totals
    runs=[]
    data=[]
    for i in range(1,4):
        d=path(home,i)
        if not(d/"repeat.json").exists():continue
        x,y=[read(d/(name+".json"))for name in ("exam","repeat")]
        p=x["proof"]
        assert p==y["proof"]and x["mark"]==y["mark"]==pin(p)
        assert p["deck"]==DECK==pin(deck())and p["scripts"]==code()and p["seed"]==i
        runs.append(dict(seed=i,floor=p["floor"],sources=pin(p["entries"]),code=pin(code()),deck=DECK,
                     first=x["mark"],repeat=sha(d/"repeat.json"),items=pin(p["data"]),
                     exam_ms=round(x["seconds"]*1000),repeat_ms=round(y["seconds"]*1000)))
        data+=p["data"]
    combined=dict(runs=runs,trials=data,**totals.score(runs,data))
    for label,tab in combined.items():
        for j in range(0,len(tab),480):output(f"riverbed_{label}_{j//480+1:03d}.csv",tab[j:j+480])
    totals.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    home=Path(sys.argv[1])
    if sys.argv[2]=="report":report(home)
    else:
        assert sys.argv[2]in ("exam","repeat")
        for i in map(int,sys.argv[3:]):run(home,i,sys.argv[2]=="repeat")
