"""LOOM. Unified writer, actual replies, isolated owner histories. Synthetic prompts only."""
from pathlib import Path
import os,sys,time,shutil
os.environ.setdefault("CUBLAS_WORKSPACE_CONFIG",":4096:8")
sys.path.insert(0,str(Path(__file__).resolve().parent))
import loom_train as t
from loom_train import case, m, torch, read, save, sha, digest, wire
from seafold_read import Clock,freeze
from worldschool_clock import guard as thermal
from tokenizers import Tokenizer
import blueleaf_read as old

B=12
CAP=12
RECORD=("writer","normal","pool")
CONTROLS=("single","double","zero","exchange","sham")


def source():
    return {**t.scripts(),**{k:sha(Path(__file__).with_name(k+".py"))for k in
            ("loom_read","blueleaf_read","seafold_read","seafold_verify","incharacter_grade")}}


def place(out,i):
    d=t.folder(out,i,"joint").parent
    assert d.is_dir()
    return d


def status(out,t0):
    t.guard(out,t0)
    assert torch.cuda.max_memory_allocated()<=6.5*2**30
    return thermal(out)


def load(out,s,i,kind):
    d=t.folder(out,i,kind)
    floor,opt,cfg=t.new(s,i,kind)
    fit=read(d/"fit.json")
    pre=read(d/"pre.json")
    # The frozen writer clocks on GPU. Its associative parameters fit on CPU.
    assert cfg["engine"].split("+")[0]==fit["config"]["engine"].split("+")[0]
    assert fit["config"]["engine"].endswith("+cpu")
    cfg["engine"]=fit["config"]["engine"]
    assert fit["config"]==pre["config"]==cfg and fit["reload"]==10 and pre["allow"]==1
    assert fit["tape"][:110]==pre["tape"]and len(fit["tape"])==case.STEPS
    floor.eval()
    assert t.restore(d,floor,opt,cfg,case.STEPS)==fit["tape"]
    floor.requires_grad_(False)
    receipt=dict(config=cfg,net=digest(floor.state_dict()),fit=sha(d/"fit.json"),
                 initial=sha(d/"step100.pt"),last=sha(d/f"step{case.STEPS}.pt"))
    return floor,receipt


def signature(state):
    return digest((state[0].cpu(),state[1]))


class Companion:
    """One composite transition. Visible owner input is the only source of text."""
    def __init__(self,src,out,i,kinds=m.VARIANTS):
        core,s=t.setup(src,i,"cuda",False)
        self.seed=i
        self.surface=s
        self.core=core
        self.alphabet=Tokenizer.from_file(str(src/"v2books/edition1/alphabet.json"))
        self.legal=torch.tensor(read(src/f"v2seafoldcourse{i}"/"queries.json")["legal"],dtype=torch.bool)
        assert self.legal.shape==(4096,)and self.legal[3] and not self.legal[:3].any()
        self.modules={}
        self.refs={}
        for kind in kinds:
            self.modules[kind],self.refs[kind]=load(out,s,i,kind)
        self.clock=Clock(core,"cuda")
        assert self.clock.buf.shape==(B,28197)

    @torch.no_grad()
    def say(self,lines,previous=None,variant="normal"):
        """Step through the user input and every returned lexical piece, including stop."""
        assert len(lines)==B and variant in (*RECORD,*CONTROLS)
        floor=self.modules["pool" if variant=="pool" else "joint"]
        if previous is None:
            oldbody=None
            memory=floor.initial(B)
        else:oldbody,memory=previous
        clock=self.clock
        ids=self.surface.ids
        xs=[([0]if previous is None else [])+[1,*ids(sentence),3,2]for sentence in lines]
        raw,state=clock.advance(xs,oldbody)
        start=freeze(state)
        signals=self.surface.lines(lines)
        after,mode,trace,query=floor(memory,signals,variant)
        assert torch.isfinite(trace).all()and torch.isfinite(mode).all()and after.abs().max()<=1.
        vals=[]
        bad=torch.zeros(B,dtype=torch.long)
        live=torch.ones(B,dtype=torch.bool)
        ties=torch.zeros_like(live)
        attempted=[]
        allowed=self.legal
        for k in range(CAP):
            z=floor.propose(raw,mode,trace,k,variant)
            assert torch.isfinite(z).all()
            unm=z.argmax(1)
            bad+=live&~allowed[unm]
            scored=z.masked_fill(~allowed,-torch.inf)
            candidates=scored.topk(2,1).values
            ties|=live&(candidates[:,0]-candidates[:,1]<=1.e-6)
            tok=scored.argmax(1)
            assert allowed[tok].all()
            vals.append(torch.where(live,tok,-1))
            attempted.append(torch.where(live,unm,-1))
            clock.x[:,0].copy_(tok)
            output=clock.one()
            state=torch.where(live[:,None].to(output.device),output[:,4096:],state)
            clock.buf.copy_(state)
            raw=output[:,:4096].cpu().clone()
            clock.ticks+=1
            live&=tok!=3
            if not live.any():break
        response=dict(start=start,end=freeze(state),ids=torch.stack(vals,1).tolist(),bad=bad.tolist())
        report=dict(tape=response,raw=torch.stack(attempted,1).tolist(),ties=ties.tolist(),
                    mode=mode[:,:3].argmax(-1).tolist(),
                    second=(mode[:,3]>=0.).tolist(),level=mode[:,3].sigmoid().tolist(),
                    address=freeze(query),proposal=freeze(trace),bank=freeze(after))
        return report,(state,after)

    def assert_integrity(self):
        assert wire.flat(self.core)==wire.PARENTS[self.seed-1]
        assert all(digest(net.state_dict())==self.refs[k]["net"]for k,net in self.modules.items())


def old_visits(c,src,i,variant,reverse,guard):
    examples=case.old.dataset()
    assert case.old.digest(examples)==old.data.DECK
    base=src/f"v2blueleaf{i}"/"parent"
    known=read(base/"ordinary0_exam.json")["proof"]
    assert known==read(base/"ordinary0_repeat.json")["proof"]and known["whole"]==wire.PARENTS[i-1]
    assert known["file"]==sha(base/"ordinary0_answers.json")
    reference=read(base/"ordinary0_answers.json")
    assert wire.stamp(reference)==known["history"]and c.clock.proof==known["check"]
    book={}
    for j in order(range(16),reverse):
        if j%8==0:guard()
        block=examples[B*j:B*(j+1)]
        state=None
        result=[];decoded=[]
        for k in range(len(block[0]["turns"])):
            out,state=c.say([r["turns"][k][0]for r in block],state,variant)
            tr=out["tape"]
            if variant=="writer":
                assert tr==reference[str(j)]["trace"][k]
            decoded.append(list(old.decode(tr,c.alphabet,c.legal,CAP)))
            result.append(out)
        marks=[old.judge(row,q)for row,q in zip(block,zip(*decoded),strict=True)]
        if variant=="writer":assert marks==reference[str(j)]["rows"]
        book[str(j)]=dict(rows=marks,steps=result)
    totals=old.totals(book)
    if variant=="writer":assert totals==known["summary"]
    return dict(earlier=known["history"],summary=totals,book=book)


def order(seq,reverse):
    return tuple(reversed(seq))if reverse else seq


def save_or_check(path,state,reverse):
    stamp=signature(state)
    if not path.exists():
        assert not reverse
        save(path,dict(body=state[0].cpu(),matrix=state[1],valid=stamp))
    stored=torch.load(path,map_location="cpu",weights_only=True)
    newer=(stored["body"].cuda(),stored["matrix"])
    assert signature(newer)==stamp==stored["valid"]
    # The independent repeat continues from the disk copy. The original didn't.
    return (newer if reverse else state),stamp


def stories(c,out,i,variant,reverse,guard):
    home=place(out,i)
    saved={}
    proof={}
    for name in order(case.TAGGED,reverse):
        rows=case.heldout(i,name)
        assert len(rows)==96 and all(r[1]==rows[j^2][1]for j,r in enumerate(rows))
        panel={}
        guard()
        for chunk in order(range(8),reverse):
            subset=rows[chunk*B:(chunk+1)*B]
            state=None
            incoming=[]
            for k in range(len(subset[0][0])):
                report,state=c.say([x[0][k]for x in subset],state,variant)
                incoming.append(report)
            before=signature(state)
            if name=="known"and chunk==0:
                path=home/(variant+"_ongoing.pt")
                state,check=save_or_check(path,state,reverse)
                saved=dict(tag=check,bytes=path.stat().st_size,pin=sha(path))
            questions={}
            modes=[variant]
            if name=="known"and variant=="normal":
                modes+=list(CONTROLS)
            for u in order(modes,reverse):
                q={}
                for j in order(range(7),reverse):
                    query=[x[1][j]for x in subset]
                    branch,returned=c.say(query,state,u)
                    q[str(j)]=branch
                questions[u]=q
            if "sham"in questions:
                assert questions["sham"]==questions["normal"]
            assert before==signature(state)
            panel[str(chunk)]=dict(incoming=incoming,questions=questions,before=before)
        proof[name]=panel
        print("LOOM evaluated",i,variant,name,c.clock.ticks,flush=True)
    return dict(saved=saved,panels=proof)


def score(c,src,out,i,name,reverse):
    boot=time.monotonic()
    heat=[]
    place0=place(out,i)
    phase="repeat" if reverse else "exam"
    path=place0/f"{name}_{phase}.json"
    pin=dict(seed=i,variant=name,device_engine=str(torch.__version__),code=source(),tests=t.PINS[i-1],parent=wire.PARENTS[i-1],
             current=c.refs["pool" if name=="pool"else "joint"],clock=c.clock.proof,
             mask=freeze(c.legal),limit=CAP)
    assert case.old.digest({k:case.heldout(i,k)for k in case.TAGGED})==pin["tests"]
    if path.exists():
        assert read(path)["proof"]["pin"]==pin
        print("verified prior",i,name,phase,flush=True)
        return
    guard=lambda:heat.append(status(out,boot))
    guard()
    before=c.clock.ticks
    daily=old_visits(c,src,i,name,reverse,guard)
    observed=stories(c,out,i,name,reverse,guard)
    proof=dict(pin=pin,ordinary=daily,**observed,ticks=c.clock.ticks-before)
    if reverse:assert proof==read(place0/f"{name}_exam.json")["proof"]
    c.assert_integrity()
    guard()
    save(path,dict(proof=proof,temperature=max(heat),peak=torch.cuda.max_memory_allocated(),
                   seconds=time.monotonic()-boot))
    print("LOOM",i,name,phase,wire.stamp(proof)[:16],proof["ticks"],round(time.monotonic()-boot,2),flush=True)


def run(src,out,i,phase,arms):
    assert phase in ("exam","repeat")and all(k in RECORD for k in arms)
    assert src.is_dir()and place(out,i).is_dir()
    assert os.environ["CIRCUIT_V2_HOME"]==str(out)
    start=time.monotonic()
    status(out,start)
    c=Companion(src,out,i,tuple(sorted({"pool" if name=="pool" else "joint"for name in arms})))
    with torch.no_grad():
        for name in arms:
            status(out,start)
            score(c,src,out,i,name,phase=="repeat")
    status(out,start)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    run(Path(sys.argv[1]),Path(sys.argv[2]),int(sys.argv[3]),sys.argv[4],sys.argv[5:] or list(RECORD))
