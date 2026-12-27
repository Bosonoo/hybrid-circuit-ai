"""Use the original examiner on a single shared language writer."""
from pathlib import Path
import sys,time,gc
sys.path.insert(0,str(Path(__file__).resolve().parent))
import crosstown_read as r
from crosstown_read import torch,w,guard,note
import wayfarer_pack as h
import study_volumes as volume
import wayfarer_words as forms
import routebook_read as stories
from test_routebook_public import total
from tramline_read import test,reply


def queries(ids):
    for j,text in enumerate(forms.HELD,1):
        lines=forms.turns(ids,text,2)
        width=max(map(len,lines))
        q=[(0,)*(width-len(line))+line for line in lines]
        if j<=3:assert q==forms.c.pack(ids,2,j)
        yield str(j),q


def score(forms_read,letters):
    gold=[letters[v]for v in forms.c.labels("decay")[2]]
    assert len(forms_read)==9
    correct=[]
    for j in map(str,range(9)):
        z=forms_read[j]
        assert test(z["reply"],gold)==z["score"]
        correct.append([test([r],[v])["complete"]for r,v in zip(z["reply"],gold,strict=True)])
    return [dict(form=j,correct=sum(v),repair=sum(a*(1-b)for a,b in zip(v,correct[0])),
                 spoil=sum(b*(1-a)for a,b in zip(v,correct[0])),
                 intersection=sum(all(col)for col in zip(*correct,strict=True)))for j,v in enumerate(correct)]


def matched(net,home,ref,d,again,z,check):
    tok,mask,letters,seen,labels=stories.prepare(home,ref["seed"])
    original=z["panels"]
    IDS=r.blue.b.encoder(home)
    frozen=dict(queries(IDS))
    clock=stories.Clock(net,"cuda")
    assert clock.proof==z["clock"]["layout"]
    for j in reversed(frozen)if again else frozen:
        check()
        q=frozen[j]
        generated=reply(clock,q,mask)
        entry=dict(question=forms.c.c.seal(q),reply=generated)
        gold=[letters[v]for v in forms.c.labels("decay")[2]]
        entry["score"]=test(generated,gold)
        if j in original:assert original[j]==entry
        else:original[j]=entry
    z["pairs"]=score(original,letters)
    draws=stories.rolls()
    actual=stories.free(clock,mask,seen,draws,again,check)
    raw=w.stamp(actual)
    diag=stories.diagnosis(clock,mask,seen,labels,draws,again,check)
    assert raw==w.stamp(actual) and torch.equal(draws,stories.rolls())
    lib=dict(free=actual,probe=diag)
    rows=stories.compare(lib,tok,mask,letters,z)
    for part in (0,2):
        for lead in stories.c.LEADS:total([v for v in rows if v["part"]==part and v["lead"]==lead])
    proof=stories.r.store(d/"routebook.json",lib,again)
    z["connected"]=dict(fixed=stories.PIN,free=raw,seen=w.stamp(seen),labels=w.stamp(labels),
                        rows=rows,library=proof,noise=stories.freeze(draws),ticks=clock.ticks)
    assert w.flat(net)==ref["whole"]
    check()



def location(trial,i,a):
    assert i in (1,2,3) and a in h.ALLOW
    root=trial/f"v2wayfarer{i}"
    paths=[f for f in (root/a,*root.glob(f"leased_{a}_*")) if (f/"return.json").is_file()]
    assert len(paths)==1
    return paths[0]


@torch.no_grad()
def read(home,trial,i,arm,phase):
    d=location(trial,i,arm)
    assert phase in ("exam","repeat")
    start=time.monotonic()
    temp=guard(trial)
    result=d/(phase+".json")
    data=bytearray()
    meta=h.verify(d,i,arm,data if not result.exists()else None)
    ref=dict(seed=i,split=arm,n=32000,parent=w.PARENTS[i-1],whole=meta["whole"],
             active=w.AMOUNT,fit=w.digest(d/"fit.json"),receipt=w.digest(d/"return.json"))
    extra={n:w.digest(Path(__file__).with_name(n+".py")) for n in
           ("wayfarer_pack","wayfarer_read","wayfarer_run","wayfarer_fit","wayfarer_shift","wayfarer_words")}
    extra.update(stories.code())
    if not result.exists():
        net=r.model.create(home/f"v2seafoldcourse{i}",i,"open").requires_grad_(False).eval()
        r.blue.fast.enable(False)
        assert sys.byteorder=="little"
        flat=torch.frombuffer(data,dtype=torch.float32)
        offset=0
        for p in net.parameters():
            p.copy_(flat[offset:offset+p.numel()].view(p.shape))
            offset+=p.numel()
        assert offset==w.AMOUNT and w.flat(net)==ref["whole"]
        del flat,data
        z=r.exam(home,net,ref,d,phase,w.read(d/"fit.json")["curve"])
        def check():
            guard(trial)
            assert time.monotonic()-start<7200
        matched(net,home,ref,d,phase=="repeat",z,check)
        z["scripts"].update(extra)
        if phase=="repeat":
            assert z==w.read(d/"exam.json")["proof"]
        note(result,dict(proof=z,seconds=time.monotonic()-start,temperatures=[temp,guard(trial)]))
    out=w.read(result)["proof"]
    assert out["ref"]==ref and all(out["scripts"][k]==v for k,v in extra.items())
    if phase=="repeat":
        assert out==w.read(d/"exam.json")["proof"]
    print("WAYFARER",i,arm,phase,out["result"],[out["panels"][str(j)]["score"]["complete"]
          for j in range(9)],out["ordinary"]["complete"],out["fire"]["summary"]["cause"],flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    trial=Path(sys.argv[2])
    home=volume.split(Path(sys.argv[1]),trial)
    for arg in sys.argv[4:]:
        i,a=arg.split("/")
        read(home,trial,int(i),a,sys.argv[3])
        gc.collect()
        torch.cuda.empty_cache()
