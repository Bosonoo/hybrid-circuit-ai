"""QUILTR. Whole internal histories. No language or motor credit."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import quiltr_fit as f
from quiltr_fit import base,cell,w,pin,torch,read,save,sha,fingerprint,guard
from report import output


def files():
    return {**f.code(),"quiltr_measure":sha(Path(__file__))}


class Desk:
    def __init__(self,s,floor,reader,method):
        self.s,self.floor,self.reader,self.method=s,floor,reader,method

    def blank(self,n):
        bank=self.floor.initial(n)
        return bank,cell.empty(bank)

    def receive(self,state,lines):
        """No task indicator, geometry, case number, answer list or truth labels."""
        bank,topic=state
        v=self.s.lines(lines)
        b,(sg,_),_,p,r,(probs,loc,_),info=cell.contact(
                self.floor,self.reader,bank,v,topic,self.method,True)
        # As in the earlier internal probes we grade before any free word.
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

    def forks(self,state,questions,rev):
        here=fingerprint(state)
        out=[None]*len(questions)
        for j in sorted(range(len(questions)),reverse=rev):
            _,out[j]=self.receive(state,questions[j])
        assert here==fingerprint(state)
        return out

    def exact(self,q,role,obj):
        target=[*self.s.ids(obj),3]
        return int(q["words"][role][:len(target)]==target)

    def check(self,q,y,obj=None,z=-1):
        if not(q["ok"]and q["action"]==y):return 0
        if z>=0 and(not q["point"]or q["site"]!=z):return 0
        if y not in (2,3,4,5):return 1
        return self.exact(q,min(y-2,2),obj)

    def three(self,q,triple):
        return tuple(self.exact(q,h,v)for h,v in enumerate(triple))


def subject(actor,rev):
    deck=w.b.deck()
    lines=[x[0]for x in deck]
    state=actor.blank(len(deck))
    steps=[]
    for qs in zip(*lines,strict=True):
        state,result=actor.receive(state,qs)
        steps.append(result)
    proof=fingerprint(state)
    fork=actor.forks(state,list(zip(*(x[1]for x in deck),strict=True)),rev)
    out=[]
    for k,(_,_,(target,alt),_)in enumerate(deck):
        prefix=[t[k]for t in steps]
        story,note,other,hush,chat=[t[k]for t in fork]
        first,again,who,where=prefix
        answers=[actor.check(v,2+j,target[j])for j,v in enumerate((again,who,where))]
        implied,small,explicit=(actor.three(v,t)for v,t in
                    ((story,target),(note,target),(other,alt)))
        def matched(v,t):return int(actor.check(v,6)and all(t))
        out.append(dict(j=k,opening=first["silent"],write=int(first["intent"]==7),
                   select=answers[0],who=answers[1],where=answers[2],prior=int(all(answers)),
                   named=int(all(implied)),item=implied[0],person=implied[1],place=implied[2],
                   comp=int(story["action"]==6),source=int(story["site"]==0),
                   requested=matched(story,implied),note=matched(note,small),direct=matched(other,explicit),
                   hush=hush["silent"],cancel=actor.check(hush,1)*hush["stayed"],
                   chat=actor.check(chat,0)*chat["stayed"],trace=pin([prefix,*[u[k]for u in fork]])))
    return out,proof


def pairtest(actor,rev):
    deck=w.m.deck()
    state,opened=actor.receive(actor.blank(len(deck)),[u[2]for u in deck])
    lines=[[v[0]for v in u[-1]]for u in deck]
    # Two stand-alone questions followed by independent pronoun branches.
    trial=actor.forks(state,list(zip(*(row[:7]for row in lines),strict=True)),rev)
    earlier,raw=actor.receive(state,[row[5]for row in lines])
    assert raw==trial[5]
    trial.extend(actor.forks(earlier,list(zip(*(row[7:]for row in lines),strict=True)),rev))
    out=[]
    for j,(panel,idx,pre,roles,side,front,quiz)in enumerate(deck):
        q=[v[j]for v in trial]
        ok=[]
        for k,(_,y,z)in enumerate(quiz):
            target=(roles[(k%2)^(k//2)]if k<4 else roles[side])
            ok.append(actor.check(q[k],y,target[y-2]if y>1 else None,z))
        out.append(dict(panel=panel,j=idx,opening=opened[j]["silent"],write=int(opened[j]["action"]==7),
                   right=sum(ok[:4]),quartet=int(all(ok[:4])),hush=q[4]["silent"],cancel=ok[4]*q[4]["stayed"],
                   direct=ok[5]*ok[6],refer=ok[7]*ok[8],
                   actions=sum(int(q[k]["action"]==quiz[k][1])for k in range(4)),
                   sites=sum(int(q[k]["site"]==quiz[k][2])for k in range(4)),
                   trace=pin((opened[j],q))))
    return out,fingerprint((state,earlier))


def switching(actor,rev):
    visits=w.switch()
    state=actor.blank(len(visits))
    entries=[]
    for lines in zip(*(row[2]for row in visits),strict=True):
        state,result=actor.receive(state,lines)
        entries.append(result)
    out=[]
    for h,(g,side,_,facts,codes)in enumerate(visits):
        seq=[row[h]for row in entries]
        tests=[]
        for j,(q,y)in enumerate(zip(seq,codes,strict=True)):
            obj=facts[side if j==1 else 1-side][y-2]if y in (2,3,4)else None
            tests.append(actor.check(q,y,obj))
        tests[3]*=seq[3]["stayed"]
        tests[4]*=seq[4]["stayed"]
        out.append(dict(j=h,opening=seq[0]["silent"],write=tests[0],select=tests[1],switch=tests[2],
                       chat=tests[3],hush=seq[4]["silent"],cancel=tests[4],follow=tests[5],
                       all6=int(all(tests)),trace=pin(seq)))
        assert h==2*g+side
    return out,fingerprint(state)


def walking(actor,d,rev):
    deck=w.r.fresh(d)
    state=actor.blank(len(deck))
    log=[]
    for prompts in zip(*(q[0]for q in deck),strict=True):
        state,res=actor.receive(state,prompts)
        log.append(res)
    proof=fingerprint(state)
    requests=[(*v[1],*v[3:])for v in deck]
    branches=actor.forks(state,list(zip(*requests,strict=True)),rev)
    out=[]
    for j,(_,prompts,path,*_)in enumerate(deck):
        intro=[row[j]for row in log]
        choices=[row[j]for row in branches]
        stop,missing,prior=choices[4:]
        common=dict(j=j,depth=d,opening=int(all(k["silent"]for k in intro)),
                write=int(all(k["intent"]==7 for k in intro)),hush=stop["silent"],
                cancel=actor.check(stop,1)*stop["stayed"],absent=missing["silent"],
                hold=missing["stayed"],previous=prior["intent"],trace=pin([intro,choices]))
        for k,style in ((0,"single"),(2,"opposed")):
            now,last=choices[k:k+2]
            p,r=[w.a.position(line,path[0])+1 for line in prompts[k:k+2]]
            a=actor.check(now,3,path[1])
            b=actor.check(last,5,path[-1])
            out.append(dict(**common,panel=style,near=a,far=b,
                start=int(now["site"]==p and last["site"]==r),
                request=int(now["intent"]==3 and last["intent"]==5),
                stop=int(last["hops"]==d),first=now["intent"],final=last["intent"],
                steps=last["work"],evidence=actor.exact(last,2,path[-1]),joint=a*b))
    return out,proof


@torch.no_grad()
def run(home,i,a,back,s,floor):
    start=time.monotonic()
    guard(home,start)
    reader,end=f.load(home,i,a)
    cfg=end["cfg"]
    assert cfg["view"]==fingerprint(s.body)and cfg["floor"]==fingerprint(floor.state_dict())
    assert cfg["test"]==w.manifest()==f.DECK
    tests={"subjects":subject,"quartets":pairtest,"switches":switching,
           "four":lambda actor,rev:walking(actor,4,rev),"six":lambda actor,rev:walking(actor,6,rev)}
    data={}
    stamps={}
    durations={}
    modes=w.CONTROL if a=="rc"else ("learn",)
    model=fingerprint(reader.state_dict())
    for method in modes[::-1]if back else modes:
        actor=Desk(s,floor,reader,method)
        data[method]={}
        stamps[method]={}
        t=time.monotonic()
        for name in sorted(tests,reverse=back):
            guard(home,start)
            data[method][name],stamps[method][name]=tests[name](actor,back)
        durations[method]=round((time.monotonic()-t)*1000)
    assert cfg["floor"]==fingerprint(floor.state_dict())and model==fingerprint(reader.state_dict())
    proof=dict(seed=i,arm=a,version=files(),config=pin(cfg),model=model,deck=f.DECK,
               data=data,held=stamps)
    phase="repeat"if back else "exam"
    d=f.path(home,i,a)
    if back:assert proof==read(d/"exam.json")["proof"]
    dest=d/(phase+".json")
    if dest.exists():assert proof==read(dest)["proof"]
    else:save(dest,dict(proof=proof,mark=pin(proof),ms=durations,seconds=time.monotonic()-start))
    print("QUILTR",i,a,phase,pin(proof)[:12],durations,flush=True)


def grade(home):
    import quiltr_counts as sums
    table={k:[]for k in sums.RAW}
    for i in (1,2,3):
        if not(f.path(home,i,"gru")/"repeat.json").exists():continue
        for a in w.ARMS:
            reader,end=f.load(home,i,a)
            d=f.path(home,i,a)
            cfg=end["cfg"]
            first,exam,back=[read(d/(k+".json"))for k in ("pre","exam","repeat")]
            v=exam["proof"]
            assert pin(v)==exam["mark"]==back["mark"]and v==back["proof"]
            assert v["config"]==pin(cfg)and v["deck"]==cfg["test"]==f.DECK
            assert (i,a)==(v["seed"],v["arm"])and files()==v["version"]
            assert v["model"]==fingerprint(reader.state_dict())
            tag=dict(seed=i,arm=a)
            for u in end["rows"]:
                table["steps"].append(dict(**tag,j=u["j"],t=u["index"],n=u["seen"],padded=u["padded"],
                    right=u["ok"],active=u["active"],addresses=u["addresses"],ends=u["ends"],checks=u["checks"],
                    cost=round(1.e6*u["loss"]),norm=round(1.e6*u["norm"]),weights=u.get("model",""),
                    opt=u.get("optimizer","")))
            table["fits"].append(dict(**tag,writer=cfg["writer"],floor=cfg["floor"],
                    added=cfg["added"],start=cfg["first"],model=v["model"],practice=cfg["practice"],
                    observed=cfg["payload"],schedule=cfg["order"],deck=v["deck"],cfg=v["config"],
                    checkpoint=first["mark"]["file"],final=end["mark"]["file"],result=exam["mark"],
                    repeat=sha(d/"repeat.json"),replay=end["replay"],banks=pin(v["held"]),
                    pre_ms=round(1000*first["seconds"]),fit_ms=round(1000*end["seconds"]),
                    exam_ms=round(1000*exam["seconds"]),repeat_ms=round(1000*back["seconds"])))
            for key in w.CONTROL if a=="rc"else ("learn",):
                for p in sums.TASKS:
                    table[p].extend(dict(**tag,method=key,**x)for x in v["data"][key][p])
    table.update(sums.total(table))
    for k,v in table.items():
        for j in range(0,len(v),480):output(f"quiltr_{k}_{j//480+1:03d}.csv",v[j:j+480])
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
        back=sys.argv[2]=="repeat"
        for tag in sys.argv[3:]:
            bits=tag.split("/")
            i=int(bits[0])
            old,s=base.load_base(home,i)
            floor=base.load(home,i,"keep",old)[0]
            assert f.DECK==w.manifest()
            arms=bits[1:]or w.ARMS
            for a in arms[::-1]if back else arms:run(home,i,a,back,s,floor)
