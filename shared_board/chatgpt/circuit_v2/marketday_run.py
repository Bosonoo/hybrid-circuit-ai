"""MARKETDAY. One frozen author on a newly crossed game and its own continuations."""
from pathlib import Path
import time,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import hangtag_live as live
import marketday_cases as course
import sparekey_live as earlier
from hangtag_live import (pulse,reader,torch,parent,fit,train,pin,read,save,sha,fingerprint,rows,
                           parity,LIMIT)
from marketday_cases import TURNS,WORLDS,deck
from switchplate_run import order

ROOT="v2marketday28"
DECK="9d264f6cfc6f08d33549b08c61c64f51492cbe9ec0f98ecaa12d623efd918a60"
ARMS=("original","relative","push","linked","both")


def code():
    return dict(earlier=pin(earlier.code()),live=pin(live.code()),run=sha(Path(__file__)),course=sha(Path(course.__file__)))


def place(h,i,a):
    assert h==h.resolve()and h.is_dir()and i in (1,2,3)and a in ARMS
    p=h/ROOT/(a+str(i))
    assert p.resolve()==p and not any((z/".git").exists()for z in (p,*p.parents))
    return p


class Voice(pulse.Talk):
    def signals(self,net,layer,bank,features,past):
        if not self.cross_turn:return super().signals(net,layer,bank,features,past)
        (memory,contact,details,state,bias,command,borrow,measure),_=earlier.reader.local.step(
            net.floor,layer,net.switchplate,bank,features,past,"conflict")
        assert bias.shape==(len(memory),17)and not bias[:,0].any()
        extra=pulse.delta(command[0],measure[5],self.shape)
        assert torch.isfinite(extra).all()and extra.max()<=pulse.POWER and extra.min()>=0
        bias=torch.cat((extra,bias[:,1:]),1)
        return memory,contact,details,state,bias,command,borrow,measure


def author(h,out,i):
    ref=live.reference(h,i,"relative")
    t,meta=parent.author(h,out,i,"need")
    assert meta["model"]==ref["model"]["original"]and meta["n"]==52730115
    vote,f=train.load(h,i,"guide","cuda")
    assert f["cfg"]["source"]["threader"]==fingerprint(t.net.threader.state_dict())
    t.net["threader"]=train.Receiver(t.net.threader,vote)
    assert ref["model"]["model"]==fingerprint(t.net.state_dict())
    v=Voice(t,"none");v.cross_turn=False
    parity(v,ref)
    return t,t.net.switchplate,pin(ref)


def prepare(t,initial,h,i,a):
    t.net["switchplate"]=initial
    if a!="original":live.install(h,i,t.net,"relative")
    linked=a in ("linked","both")
    if linked:
        gate,fit_record=earlier.reader.learn.load(h,i,earlier.RULE,"cuda")
        rec,=[r for r in rows("runs","sparekeyr")if r["seed"]==i and r["arm"]==earlier.RULE]
        assert fingerprint(gate.state_dict())==rec["model"]and fit_record["mark"]["file"]==rec["file"]
        assert sha(earlier.reader.place(h,i,earlier.RULE)/"repeat.json")==rec["repeat"]
        assert rec["start"]==fingerprint(initial.state_dict())and gate.kind=="last"
        current=t.net.switchplate
        gate.posts.load_state_dict(current.posts.state_dict(),strict=True)
        for k,w in gate.state_dict().items():
            if not k.startswith("open."):assert torch.equal(w,current.state_dict()[k])
        t.net["switchplate"]=gate
    assert sum(x.numel()for x in t.net.parameters())==52733417 and not any(x.requires_grad for x in t.net.parameters())
    shape="symmetric"if a in ("push","both")else "none"
    v=Voice(t,shape)
    v.cross_turn=linked
    return v


def block(t,group,rev,watch):
    # The policy sees only owner text and its own returned numerical state.
    intro,before=t.say([g[6]for g in group],limit=LIMIT)
    start=fingerprint(before)
    turns={}
    for k in order(("ask","direct"),rev):
        watch()
        msg=[g[-1][k]for g in group]
        reply,after=t.say(msg,before,limit=LIMIT)
        end=fingerprint(after)
        later=[g[8]for g in group]
        branches={}
        slots=("return","cancel","post")if k=="ask"else ("post",)
        for p in order(slots,rev):
            watch()
            if p=="post":
                out,final=t.say(later,after,limit=LIMIT)
                branches[p]=dict(response=out,end=fingerprint(final))
            else:
                lines=[g[-1][p]for g in group]
                side,rest=t.say(lines,after,limit=LIMIT)
                stamp=fingerprint(rest)
                out,final=t.say(later,rest,limit=LIMIT)
                assert stamp==fingerprint(rest)
                branches[p]=dict(message=pin(lines),response=side,state=stamp,post=out,end=fingerprint(final))
            assert fingerprint(after)==end
        assert start==fingerprint(before)
        turns[k]=dict(message=pin(msg),response=reply,state=end,branches=branches)
    return dict(opening=intro,start=start,turns=turns)


@torch.no_grad()
def run(h,i,t,initial,ref,a,phase):
    assert phase in ("exam","repeat")and course.validate()==DECK
    begin=time.monotonic()
    target=place(h,i,a)
    target.mkdir(exist_ok=True,parents=True)
    dest=target/(phase+".json")
    peak=[]
    def watch():
        peak.append(fit.guard(h,begin))
    watch()
    v=prepare(t,initial,h,i,a)
    cfg=dict(seed=i,arm=a,model=fingerprint(v.net.state_dict()),reader=fingerprint(v.net.switchplate.state_dict()),
        ref=ref,code=code(),deck=DECK,engine=str(torch.__version__),limit=LIMIT,extra=v.shape,link=int(v.cross_turn))
    if dest.exists():
        x=read(dest)
        assert x["stamp"]==pin(x["proof"])and x["proof"]["cfg"]==cfg
        return
    ticks=v.clock.ticks
    reverse=phase=="repeat"
    tasks=[(k,j)for k in WORLDS for j in range(0,48,12)]
    data={}
    for k,j in order(tasks,reverse):
        data[k+str(j)]=block(v,deck()[k][j:j+12],reverse,watch)
        assert sum(p.stat().st_size for p in target.parent.rglob("*")if p.is_file())<3*2**30
    assert cfg["model"]==fingerprint(v.net.state_dict())
    proof=dict(cfg=cfg,data=data,ticks=v.clock.ticks-ticks)
    if reverse:assert proof==read(target/"exam.json")["proof"]
    stamp=pin(proof)
    watch()
    save(dest,dict(proof=proof,stamp=stamp,temp=max(peak),peak=torch.cuda.max_memory_allocated(),seconds=time.monotonic()-begin))
    print("MARKETDAY",phase,i,a,proof["ticks"],stamp[:12],round(time.monotonic()-begin,1),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize and course.validate()==DECK
    h,out=map(Path,sys.argv[1:3])
    for s in sys.argv[4:]:
        i=int(s)
        t,gate,ref=author(h,out,i)
        for a in order(ARMS,sys.argv[3]=="repeat"):run(h,i,t,gate,ref,a,sys.argv[3])
        del t,gate
