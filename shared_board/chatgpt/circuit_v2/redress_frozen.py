"""REDRESS. A frozen intervention can affect either all owner contacts or just a question.

Run on one 52M test writer per process. Its CUDA graph selects only an
experimental condition. Candidate strings and expected colours never enter it.
"""
from pathlib import Path
import sys,math,time,types,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))

import calico_read as r
from calico_read import w,torch,sw,grade,Clock,answer,freeze,Tokenizer
from book_rivet import norm
from study_volumes import split


MODE=("native","attenuated","corrected","hold","no_rivet","no_rolling","neither","sham")
ALTS=MODE[3:]
HASHES=("redress_frozen","redress_cell","book_rivet","refrain_cell","book_glint",
        "scriptorium_cell","longview_cell","book_scan","book_cell","swatchbook_run",
        "swatchbook_grade","test_swatchbook_public","seafold_read","seafold_verify",
        "calico_read","blueleaf_read","incharacter_grade")


def methods():
    return {k:w.digest(Path(__file__).with_name(k+".py"))for k in HASHES}


def control(module):
    """One signed 32x192 bank, no new deployable parameters. Single-tick only.
    An examiner switch controls diagnostics. Silence an output without changing
    its deposit. Hold the bank without suppressing its output. Keep role live.
    """
    native=module.deposit
    rolling=module.read
    assert module.rows==32 and module.width==192 and module.retain and not module.silent
    mode=torch.zeros((),device=module.slow.device,dtype=torch.long)
    def deposit(self,drive,old,stim,tokens,bank):
        assert drive.shape[1]==1
        memory,trigger,(next_value,user)=native(drive,old,stim,tokens,bank)
        prev,owner=bank
        # Calculate the two alternative updates from the same incoming activity.
        k=torch.tanh(self.contacts(old[:,None]).float())
        rate=torch.sigmoid(self.rate(drive).float()+self.slow)
        aligned=self.embedding(self.related[tokens])[...,:self.width]*math.sqrt(self.d)
        value=torch.tanh(.66*norm(stim[...,:self.width]+aligned))
        reset=tokens==0
        allowed=(user>0)&(tokens>=8)
        key=k/k.abs().sum(-1,keepdim=True).clamp_min(1.)
        size=key.abs().sum(-1,keepdim=True)-key.abs()
        b=rate*k/(1.+size)
        matrix=prev.view(len(tokens),1,self.rows,self.width)
        pred=key.unsqueeze(-1)*matrix
        others=pred.sum(2,keepdim=True)-pred
        delta=value.unsqueeze(-2)-torch.where(mode==2,others,0.)
        changed=(1.-rate*k.abs()).unsqueeze(-1)*matrix+b.unsqueeze(-1)*delta
        changed=torch.where(allowed[:,:,None],changed.flatten(2),prev[:,None])
        changed=changed.masked_fill(reset[:,:,None],0.)
        # Zero-impact sham follows the hold path but returns the true new value.
        hold=torch.where(mode==7,next_value,prev.masked_fill(reset,0.))
        updated=torch.where((mode==3)|(mode==7),hold,next_value)
        updated=torch.where((mode==1)|(mode==2),changed[:,0],updated)
        read=torch.where((mode==4)|(mode==6),0.,updated[:,None])
        return read,trigger,(updated.contiguous(),user)
    def read(self,*args):
        normal=rolling(*args)
        return torch.where((mode==5)|(mode==6),0.,normal)
    module.deposit=types.MethodType(deposit,module)
    module.read=types.MethodType(read,module)
    return mode


def checked_source(src,out,i,which,fetch=False):
    assert which in ("parent","instruction_following")and (which=="parent"or i==1)
    home=split(src,out)
    if which=="parent":
        d=r.d.root(home,i)/"parent"
        a=w.read(d/"exam.json")["proof"]
        assert a==w.read(d/"repeat.json")["proof"]and a["code"]==r.code()
        tape=w.read(d/"outputs.json")
        assert w.stamp(tape)==a["responses"]and w.digest(d/"outputs.json")==a["file"]
        original=tape["swatches"]
        if fetch:
            _,net,plan,ref=r.restore(home,i,which)
            assert w.stamp(plan)==a["schedule"] and ref==a["source"]
    else:
        d=sw.place(src,1,which,1000)
        a=w.read(d/"exam.json")["proof"]
        assert a==w.read(d/"repeat.json")["proof"] and a["code"]=={
                k:w.digest(Path(sw.__file__).with_name(k+".py"))for k in sw.CODE}
        original=w.read(d/"answers.json")
        assert w.digest(d/"answers.json")==a["tape"]
        if fetch:
            net,ref=sw.obtain(src,i,which,1000)
            assert ref==a["original"]
    if fetch:
        assert sum(v.numel() for v in net.parameters())==w.AMOUNT and w.flat(net)==a["writer"]
    return (net.eval().requires_grad_(False) if fetch else None),original,a["writer"],w.digest(d/"exam.json")


def asks(src,i):
    rows=sw.p.deck()
    ids=r.b.encoder(src)
    inputs=sw.practice_free([v["lines"] for v in rows],ids)
    mask=w.read(src/f"v2seafoldcourse{i}"/"queries.json")["legal"]
    tok=Tokenizer.from_file(str(src/"v2books/edition1/alphabet.json"))
    return inputs,mask,tok


def paths(root,i,which):
    return root/f"v2redress{i}"/which


def fork(clock,mode,legal,group,reverse):
    mode.zero_()
    hello,first=answer(clock,legal,group[0],None)
    name,state=answer(clock,legal,group[1],first)
    pause,tail=answer(clock,legal,group[2],state.clone())
    code=freeze(state),freeze(tail)
    shared=dict(hello=hello,name=name,pause=pause,before=code[0],after=code[1])
    subset=["native",*ALTS]
    results={k:dict(**shared,replies={}) for k in subset}
    # The exam clock and the held states are not mutated by another choice.
    jobs=[(a,d,k)for a in subset for d in (0,1)for k in range(5)]
    for a,d,k in (reversed(jobs) if reverse else jobs):
        mode.fill_(MODE.index(a))
        incoming=(tail if d else state).clone()
        results[a]["replies"][f"{d}_{k}"],_=answer(clock,legal,group[3+k],incoming)
    assert code==(freeze(state),freeze(tail))==(name["end"],pause["end"])
    assert results["native"]==results["sham"]
    for a in ("attenuated","corrected"):
        mode.fill_(MODE.index(a))
        results[a]=sw.walk(clock,legal,group,reverse)
    mode.zero_()
    return results


def replay(tape,original,mask,tok,i):
    assert set(tape)==set(MODE) and original==tape["native"]==tape["sham"]
    score={}
    pieces={}
    for mode in MODE:
        if mode in ALTS:
            for before,now in zip(original,tape[mode],strict=True):
                assert all(before[k]==now[k] for k in before if k!="replies")
        tag=sw.p.tag(i,mode,0)
        groups,flags=grade.check(tape[mode],tok,mask,tag)
        summary=sw.p.analyse(flags,tag)["counts"]
        score[mode]=dict(counts=summary,groups=w.stamp(groups),flags=w.stamp(flags))
        pieces[mode]=flags
    return score,pieces


@torch.no_grad()
def run(src,out,i,which,phase):
    assert phase in ("exam","repeat")
    again=phase=="repeat"
    began=time.monotonic()
    assert src.resolve()==src and out.resolve()==out and src!=out
    path=paths(out,i,which)
    path.mkdir(parents=True,exist_ok=True)
    doc=path/(phase+".json")
    watch=r.train.Thermal()
    def monitor():
        assert time.monotonic()-began<=7200
        assert shutil.disk_usage(out).free>17*2**30
        watch.sample(out)
        assert watch.top<86
    monitor()
    net,original,writer,source=checked_source(src,out,i,which,True)
    labels=asks(src,i)
    tokens,mask,tok=labels
    legal=torch.tensor(mask,dtype=torch.bool)
    checkpoint=dict(source=source,writer=writer,i=i,origin=which,code=methods(),
                    input=w.stamp([tokens,mask]),modes=list(MODE),original=w.stamp(original))
    raw=path/"raw.json"
    if doc.exists():
        proof=w.read(doc)["proof"]
        assert checkpoint==proof["data"]and proof["file"]==w.digest(raw)
        assert proof["score"]==replay(w.read(raw),original,mask,tok,i)[0]
        if again:assert proof==w.read(path/"exam.json")["proof"]
        return
    if again:assert raw.exists()and (path/"exam.json").is_file()
    mode=control(net.base)
    clock=Clock(net,"cuda")
    tape={a:[None]*len(tokens)for a in MODE}
    for j in (reversed(range(len(tokens)))if again else range(len(tokens))):
        if j%4==0:monitor()
        rows=fork(clock,mode,legal,tokens[j],again)
        assert rows["native"]==original[j],("prior writer mismatch",j)
        for a in MODE:tape[a][j]=rows[a]
    assert w.flat(net)==writer
    score,_=replay(tape,original,mask,tok,i)
    if not raw.is_file():
        assert not again
        r.t.note(raw,tape)
    assert w.read(raw)==tape
    proof=dict(data=checkpoint,score=score,calibration=clock.proof,
               ticks=clock.ticks,file=w.digest(raw))
    if again:assert proof==w.read(path/"exam.json")["proof"]
    monitor()
    elapsed=time.monotonic()-began
    r.t.note(doc,dict(proof=proof,seconds=elapsed,heat=watch.top))
    print("REDRESS",i,which,phase,round(elapsed,1),clock.ticks,
          {m:sum(r["names_both"]for r in score[m]["counts"])for m in MODE},flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    src,out=map(Path,sys.argv[1:3])
    i,which=sys.argv[3].split("/")
    run(src,out,int(i),which,sys.argv[4])
