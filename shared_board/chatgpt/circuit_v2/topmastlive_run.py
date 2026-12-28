"""TOPMASTLIVE. Read the same currents at every utterance, including spontaneous speech."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import topmast_run as test
import cargolive_run as original
from hawser_run import source
from cargolive_run import pr,torch,fit,read,sha,pin,save,fingerprint,rows,LIMIT,deck,seal,DECK,cell,simulate
ROOT="v2topmastlive28"
ARMS=("bank","register")


class Contact(cell.Contact):
    def signals(self,net,layer,bank,features,past):
        record=super().signals(net,layer,bank,features,past)
        reference=test.src.cell.inherited.contact(net.floor,layer,bank,features,past,"both")[1][0]
        s,g,_=test.treated(net.floor,(bank,past,self.current),features,reference,record,self.pick)
        old,command=record[1]
        assert torch.equal(old[:,:5],s[:,:5])and torch.equal(s[g==0],old[g==0])
        return record[0],(s,command),*record[2:]


class Writer(cell.Writer):
    @torch.no_grad()
    def say(self,lines,previous=None,limit=128,variant="both"):
        local=Contact(self,"both")
        local.mode=self.write
        local.after=None
        local.pick=self.pick
        local.current=self.clock.buf.new_zeros(len(lines),64,64)if previous is None else previous[3]
        assert local.current.shape==(len(lines),64,64)
        answer,state=local.say(lines,None if previous is None else previous[:3],limit,variant)
        return answer,(*state,local.after)


def code():
    return dict(parent=pin(original.code()),retrieval=pin(test.versions()),live=sha(Path(__file__)))


def calibrate(w,ref):
    w.pick="natural"
    saved=ref["data"]["4"]["crowded"]
    notes=[original.visit(t,"crowded")[0]for t in deck()[48:60]]
    state=None
    for phrases,previous in zip(list(zip(*notes,strict=True))[:-1],saved["prefix"],strict=True):
        out,state=w.say(list(phrases),state,limit=LIMIT)
        assert out==previous
    assert fingerprint(state)==saved["initial"]
    trial,last=w.say([q[-1]for q in notes],state,limit=LIMIT)
    assert trial==saved["output"]and fingerprint(last)==saved["saved"]
    after,end=w.say([q[7]for q in deck()[48:60]],last,limit=LIMIT)
    assert after==saved["follow"]and fingerprint(end)==saved["end"]


def place(h,i,a):
    p=h/ROOT/str(i)/a
    assert h.is_dir()and p==p.resolve()and i in (1,2,3)and a in ARMS
    assert not any((u/".git").exists()for u in (p,*p.parents))
    return p


@torch.no_grad()
def run(h,out,i,phase):
    assert phase in ("exam","repeat")and seal()==DECK
    rev=phase=="repeat"
    src,brief=original.approved(h,i)
    ref=source(h,i)
    assert pin(brief)==ref['cfg']['probe']
    begin=time.monotonic()
    temps=[]
    def watch():
        assert sum(f.stat().st_size for f in (h/ROOT).rglob("*")if f.is_file())<2**31
        assert time.monotonic()-begin<3600 and shutil.disk_usage(h).free>=17*2**30
        temps.append(fit.guard(h,begin))
    watch()
    t=original.origin(h,out,i,src,rev,watch)
    w=Writer(t,"register")
    calibrate(w,ref)
    for a in ARMS[::(-1 if rev else 1)]:
        begin=time.monotonic()
        temps.clear()
        watch()
        d=place(h,i,a)
        d.mkdir(parents=True,exist_ok=True)
        dest=d/(phase+".json")
        w.pick=a
        cfg=dict(seed=i,arm=a,model=src["cfg"]["model"],n=52733417,
            extra=4096,parent=pin(ref),probe=pin(brief),
            deck=DECK,scripts=code(),engine=str(torch.__version__))
        if dest.exists():
            b=read(dest)
            assert pin(b["proof"])==b["stamp"]and b["proof"]["cfg"]==cfg
            if rev:assert b["proof"]==read(d/"exam.json")["proof"]
            continue
        initial=w.clock.ticks
        orders=pr.challenge(w,rev,watch)
        earlier=pr.prompts.record(w,rev,watch)
        results=simulate(w,rev,watch)
        assert fingerprint(t.net.state_dict())==cfg["model"]
        proof=dict(cfg=cfg,scope=[src["scope"][1],orders],earlier=earlier,
            data=results,steps=w.clock.ticks-initial)
        if rev:assert proof==read(d/"exam.json")["proof"]
        watch()
        mark=pin(proof)
        save(dest,dict(proof=proof,stamp=mark,seconds=time.monotonic()-begin,
            peak=torch.cuda.max_memory_allocated(),temp=max(temps)))
        print("TOPMASTLIVE",i,phase,a,proof["steps"],mark[:12],round(time.monotonic()-begin,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for i in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(i),sys.argv[3])
