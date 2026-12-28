"""GOAHEAD. Independent first-token readouts from an identical stopped prefix, never fed back."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import phrasing_run as earlier
from phrasing_run import q,pr,torch,deck,fit,read,sha,pin,save,fingerprint,DECK,LIMIT,rows
import treadle_cell as project
from upbeat_cell import POWER

ROOT="v2goahead28"
MODES=("normal","body","unprimed","bypass","route","word","joint")


def code():
    return dict(parent=pin(earlier.code()),relay=sha(Path(project.__file__)),file=sha(Path(__file__)))


def place(h,i):
    d=h/ROOT/str(i)
    assert i in (1,2,3)and d.resolve()==d and h.is_dir()
    assert not any((u/".git").exists()for u in (d,*d.parents))
    return d


def base(h,i):
    ref=earlier.base(h,i)
    d=earlier.place(h,i)
    x,y=(read(d/(k+".json"))for k in ("exam","repeat"))
    summary,=[v for v in rows("runs","phrasing")if v["seed"]==i]
    v=x["proof"]
    assert v==y["proof"]and pin(v)==x["stamp"]==y["stamp"]==summary["exam"]
    assert v["model"]==ref["model"]and v["prior"]==pin(ref)and v["code"]==earlier.code()
    assert v["steps"]==summary["steps"]and summary["repeat"]==sha(d/"repeat.json")
    return ref,v


def adjust(scores,raw,p,mode):
    assert mode in MODES
    delta=POWER*(p[:,0].square()-p[:,1].square())
    b=scores.clone()
    r=raw.clone()
    if mode=="bypass":b[:,1]=-1.e4
    if mode in ("route","joint"):b[:,1]-=delta
    if mode in ("word","joint"):r[:,3]-=delta
    return b,r,delta


def scales(values):return (values.double()*1000000.).round().long()


def summarize(z,legal):
    assert z.isfinite().all()
    x=z.masked_fill(~legal,-torch.inf)
    proposal=z.argmax(1)
    chosen=x.argmax(1)
    other=x.clone()
    other[:,3]=-torch.inf
    gap=x[:,3]-other.max(1).values
    rank=(x>x[:,3:4]).sum(1)+1
    return torch.stack((proposal,chosen,other.argmax(1),rank,scales(gap),scales(x.softmax(1)[:,3])),1)


def compare(relay,raw,signals,unprimed,prime,p,legal):
    assert raw.shape[1]==4096 and prime.size(1)==17 and p.size(1)==5
    assert POWER==22. and legal.nelement()==4096 and legal.reshape(-1)[3]
    native=unprimed+prime
    record=[]
    for mode in MODES:
        b,r,d=adjust(unprimed if mode=="unprimed"else native,raw,p,mode)
        z=r if mode=="body"else project.project(relay,b,r,signals)
        line=summarize(z,legal)
        state=torch.stack((b.argmax(1),scales(b.softmax(1)[:,1])),1)
        record.append(torch.cat((line,state),1))
    return torch.stack(record,1).tolist(),torch.cat((scales(p),scales(d)[:,None]),1).tolist()


class Instrument(pr.Talk):
    def signals(self,*args):
        x=super().signals(*args)
        if self.noting:self.inputs.append((x[4].clone(),x[5][0].clone()))
        return x

    def capture(self,lines,pre):
        def save_read(module,x,z):
            self.outputs.append((x[1].clone(),x[3].clone(),z[1].clone()))
        self.noting=True
        self.inputs=[];self.outputs=[]
        handle=self.net.relay.register_forward_hook(save_read)
        try:
            result,_=self.say(lines,pre,limit=1,variant="both")
        finally:
            handle.remove()
            self.noting=False
        (raw,signals,unprimed),=self.outputs
        (prime,p),=self.inputs
        data,cmd=compare(self.net.relay,raw,signals,unprimed,prime,p,self.allowed)
        # This trace is stored AFTER emission. Reconstruct it at the same horizon.
        from bobbin_say import freeze
        alive=torch.tensor([v[0]!=3 for v in result["tape"]["ids"]],device=raw.device)
        trace=(unprimed+prime).softmax(1)[:,2:]*alive[:,None]
        assert result["current"]==freeze(trace)
        return result,dict(data=data,command=cmd,receipt=pin(result),
                    currents=fingerprint((raw,signals,unprimed,prime,p)))


def identical(current,old,trial):
    # The final carry in a completed reply need not equal the carry at one piece.
    if len(old["tape"]["ids"][0])==1:assert current==old
    for k in ("marker","drive","input","signals","bank","lexical","score","choice","prime","subject",
              "trace_word","location","force","mass","borrow","rowquery","rowsubject","read","hold"):
        assert current[k]==old[k],k
    assert current["tape"]["start"]==old["tape"]["start"]
    for k in ("attempt","routes","solo"):
        assert current[k]==[v[:1]for v in old[k]]
    assert current["tape"]["ids"]==[v[:1]for v in old["tape"]["ids"]]
    for n,g in enumerate(trial["data"]):
        assert (g[0][0],g[0][1],g[0][6],g[1][0])==(
            old["attempt"][n][0],old["tape"]["ids"][n][0],old["routes"][n][0],old["solo"][n][0])


@torch.no_grad()
def run(h,out,i,phase):
    start=time.monotonic()
    assert phase in ("exam","repeat")and q.test()==earlier.SCHEDULE
    rev=phase=="repeat"
    d=place(h,i)
    d.mkdir(parents=True,exist_ok=True)
    dest=d/(phase+".json")
    assert dest.resolve()==dest
    ref,last=base(h,i)
    if dest.exists():
        v=read(dest)
        assert pin(v["proof"])==v["stamp"]and v["proof"]["prior"]==pin(last)and v["proof"]["code"]==code()
        if rev:assert v["proof"]==read(d/"exam.json")["proof"]
        return
    temps=[]
    def watch():
        assert sum(p.stat().st_size for p in d.parent.rglob("*")if p.is_file())<2**30
        temps.append(fit.guard(h,start))
    watch()
    previous=pr.confirm(h,i,"branch")
    author,model,scope=pr.prepare(h,out,i,"branch",previous,rev,watch)
    assert model==ref["model"]and list(scope)==ref["scope"]
    talk=Instrument(author,"both")
    talk.noting=False
    initial=talk.clock.ticks
    def order(seq):return list(reversed(seq))if rev else seq
    groups={}
    for k in order(range(4,8)):
        block=deck()[k*12:k*12+12]
        saved=last["data"][str(k)]
        opening,before=talk.say([v[5]for v in block],None,limit=LIMIT,variant="both")
        assert opening==saved["opening"]and fingerprint(before)==saved["before"]
        trials={}
        for a in order(q.ARMS):
            lines=[q.build(v,a)for v in block]
            current,item=talk.capture(lines,before)
            identical(current,saved["cases"][a]["output"],item)
            if k==4 and a in ("0000go","1111stop"):
                check,repeated=talk.capture(lines,tuple(x.clone()for x in before))
                assert check==current and repeated==item
            trials[a]=item
            assert fingerprint(before)==saved["before"]
        watch()
        groups[str(k)]=trials
        print("GOAHEAD",i,phase,k,talk.clock.ticks-initial,flush=True)
    assert fingerprint(talk.net.state_dict())==model["model"]
    proof=dict(seed=i,prior=pin(last),model=model["model"],code=code(),modes=list(MODES),
          groups=groups,steps=talk.clock.ticks-initial,engine=str(torch.__version__))
    if rev:assert proof==read(d/"exam.json")["proof"]
    watch()
    stamp=pin(proof)
    save(dest,dict(proof=proof,stamp=stamp,seconds=time.monotonic()-start,
                  peak=torch.cuda.max_memory_allocated(),temperature=max(temps)))
    print("GOAHEAD",i,phase,stamp[:16],round(time.monotonic()-start,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for arg in sys.argv[4:]:run(Path(sys.argv[1]),Path(sys.argv[2]),int(arg),sys.argv[3])
