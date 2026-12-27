"""CALICO. Fresh greedy text from one post-account state, both question orders."""
from pathlib import Path
import sys,time,gc
sys.path.insert(0,str(Path(__file__).resolve().parent))
import blueleaf_read as daily
import swatchbook_run as sw
import swatchbook_grade as grade
import calico_train as train
from calico_train import t,w,d,torch
from calico_deck import c,b
import worldschool_read as r
from seafold_read import Clock,freeze,answer,WIDTH
from seafold_verify import decode
from tokenizers import Tokenizer


def code():
    return {k:w.digest(Path(__file__).with_name(k+".py"))for k in
           ("calico_read","calico_cases","calico_deck","calico_train","worldschool_read",
            "swatchbook_run","test_swatchbook_public","swatchbook_grade","blueleaf_read","blueleaf_cases",
            "worldschool_cases","incharacter_grade","foreshadow_grade","seafold_read","seafold_verify")}


def restore(home,i,arm):
    root=d.root(home,i)
    book=w.read(root/"plan.json")
    assert book["code"]==d.material()and book["deck"]==d.DECK==c.verify()
    net,part,fixed=t.base(home,i)
    dest=root/arm
    if arm=="parent":
        dest.mkdir(exist_ok=True)
        ref=w.digest(home/f"v2blueleaf{i}"/"calibration.json")
        assert w.flat(net)==w.read(home/f"v2blueleaf{i}"/"calibration.json")["writer"]
    else:
        assert arm in c.MODES
        path=dest/"fit.json"
        result=w.read(path)
        ref=w.digest(path)
        assert result["restored"]==10 and result["end"]==train.TOTAL
        assert result["spec"]==train.stamp(home,i,arm,book,fixed)
        receipt=w.read(dest/"step512.json")
        state=dest/"step512.pt"
        assert w.digest(state)==receipt["file"]
        u=torch.load(state,weights_only=True,map_location="cpu")
        assert u["group"]==result["spec"]and u["history"]==result["history"]
        part.load_state_dict(u["layer"])
        assert w.flat(part)==result["last"]==receipt["params"]and w.flat(net)==result["combined"]
    assert w.flat(net,part)==fixed
    t.fast.enable(False)
    return dest,net.eval().requires_grad_(False),book,ref


def write(clock,mask,lines,start):
    scores,state=clock.advance(lines,start)
    prior=freeze(state)
    ids=[]
    blocked=torch.zeros(12,dtype=torch.long)
    live=torch.ones(12,dtype=torch.bool)
    for _ in range(24):
        if not live.any():break
        assert torch.isfinite(scores).all()
        blocked+=live&~mask[scores.argmax(-1)]
        token=scores.masked_fill(~mask,-torch.inf).argmax(-1)
        assert mask[token].all()
        ids.append(torch.where(live,token,-1))
        clock.x[:,0].copy_(token)
        out=clock.one()
        state=torch.where(live[:,None].to(out.device),out[:,WIDTH:],state)
        clock.buf.copy_(state)
        scores=out[:,:WIDTH].cpu().clone()
        clock.ticks+=1
        live&=token!=3
    return dict(start=prior,end=freeze(state),ids=torch.stack(ids,dim=1).tolist(),bad=blocked.tolist())


def practice_batches(i):
    groups={3:[],4:[]}
    for j,batch in enumerate(c.practice(i)):
        if j==48:break
        common=batch[0][0][:-1]
        assert common==batch[1][0][:-1]
        groups[len(common)+1].append(dict(set=j,variant=batch[0][2],
            lines=[q for q,_ in common]+[z[0][-1][0]for z in batch[:2]],
            wanted=[z[0][-1][1]for z in batch[:2]]))
    for n,pool in groups.items():
        for j in range(0,len(pool),12):
            yield pool[j:j+12]


def panels(i):
    groups=list(practice_batches(i))
    assert sum(map(len,groups))==48
    deck=c.issue()
    return [("action",deck[k:k+12])for k in range(0,96,12)]+[("seen",g)for g in groups]


def cues(batch,ids):
    padded=batch+[batch[0]]*(12-len(batch))
    width=len(batch[0]["lines"])
    assert width in (4,5)and all(len(q["lines"])==width for q in padded)
    return [[[0,1,*ids(q["lines"][0]),3,2]if j==0 else [1,*ids(q["lines"][j]),3,2]
              for q in padded]for j in range(width)]


def branch(clock,legal,inp,again):
    carry=None
    common=[]
    for lines in inp[:-2]:
        tape,carry=answer(clock,legal,lines,carry)
        common.append(tape)
    before=freeze(carry)
    exits=[None,None]
    for k in ((1,0)if again else (0,1)):
        exits[k]=write(clock,legal,inp[-2+k],carry.clone())
    assert freeze(carry)==before==common[-1]["end"]
    return dict(common=common,exits=exits,prior=before)


def grade_writing(raw,i,tok,mask):
    out=[]
    batches=panels(i)
    assert len(raw)==len(batches)
    for j,((kind,batch),record)in enumerate(zip(batches,raw,strict=True)):
        assert record["prior"]==record["common"][-1]["end"]
        for k,v in enumerate(record["exits"]):
            decoded=list(decode(v,tok,mask,24))
            for h,r0 in enumerate(batch):
                q=decoded[h]
                a=c.b.normalized(q["text"])
                gold=c.b.normalized(r0["wanted"][k])
                needed=set(gold.split())&set(c.b.COLORS)
                assert len(needed)==1
                heard=set(a.split())&set(c.b.COLORS)
                rival=set(c.b.normalized(r0["wanted"][1-k]).split())&set(c.b.COLORS)
                assert len(rival)==1 and not needed&rival
                correct=int(a==gold and q["reason"]=="end")
                out.append(dict(section=kind,case=r0["set"],variant=r0["variant"],request=k,
                     flip=r0.get("flip",-1),order=r0.get("order",-1),exact=correct,
                     right=int(needed==heard),rival=int(rival==heard),stop=int(q["reason"]=="end"),
                     blocked=q["blocked"],size=len(q["ids"]),before=record["prior"],
                     trace=w.stamp([v["start"],v["end"],h,v["ids"][h]])))
    assert len(out)==288
    return out


def prepare(i,ids):
    a=sw.practice_free([q["lines"]for q in c.sw.deck()],ids)
    groups=panels(i)
    qs=[cues(q,ids)for _,q in groups]
    assert all(l==cues([dict(v,wanted=["X","Y"])for v in q],ids)
               for l,(_,q)in zip(qs,groups,strict=True))
    return a,qs


@torch.no_grad()
def examine(home,i,arm,phase):
    begin=time.monotonic()
    assert phase in ("exam","repeat")and arm in (*c.MODES,"parent")
    again=phase=="repeat"
    loc=d.root(home,i)/arm
    doc=loc/(phase+".json")
    if doc.exists():
        assert w.read(doc)["proof"]["code"]==code()
        if again:assert w.read(doc)["proof"]==w.read(loc/"exam.json")["proof"]
        return
    therm=train.Thermal()
    therm.sample(home)
    dest,model,plan,ref=restore(home,i,arm)
    assert dest==loc
    before=w.flat(model)
    step=0 if arm=="parent"else c.N
    daily.daily(home,i,step,phase,loc,model,dict(seed=i,split=arm,step=step,source=ref))
    ordinary=w.read(loc/f"ordinary{step}_{phase}.json")["proof"]
    assert ordinary["whole"]==before
    gc.collect()
    torch.cuda.empty_cache()
    book=w.read(home/f"v2seafoldcourse{i}"/"queries.json")
    ids=b.encoder(home)
    tok=Tokenizer.from_file(str(home/"v2books/edition1/alphabet.json"))
    legal=torch.tensor(book["legal"],dtype=torch.bool)
    assert all(legal[v]for r0 in c.issue()for z in r0["wanted"]for v in ids(z))
    base,writing=prepare(i,ids)
    clock=Clock(model,"cuda")
    if again:early=r.evaluate(clock,book,tok,legal,[],True)
    letters=[None]*len(writing)
    swatches=[None]*len(base)
    work=[("person",j)for j in range(len(base))]+[("write",j)for j in range(len(writing))]
    for key,j in (reversed(work)if again else work):
        if j%6==0:therm.sample(home)
        if key=="person":
            swatches[j]=sw.walk(clock,legal,base[j],again)
        else:
            letters[j]=branch(clock,legal,writing[j],again)
    if not again:early=r.evaluate(clock,book,tok,legal,[],False)
    tag=c.sw.tag(i,arm,step)
    groups,flags=grade.check(swatches,tok,book["legal"],tag)
    result=dict(c.sw.analyse(flags,tag))
    actions=grade_writing(letters,i,tok,book["legal"])
    assert w.flat(model)==before
    path=dest/"outputs.json"
    answers=dict(swatches=swatches,writing=letters,older=early)
    if not path.exists():
        assert not again
        t.note(path,answers)
    assert w.read(path)==answers
    proof=dict(**tag,schedule=w.stamp(plan),source=ref,writer=before,code=code(),mask=w.stamp(book),
        input=w.stamp([base,writing]),responses=w.stamp(answers),calibration=clock.proof,
        calls=clock.ticks,file=w.digest(path),groups=w.stamp(groups),flags=w.stamp(flags),counts=result,
        actions=w.stamp(actions),legacy=r.totals(early),daily=w.stamp(ordinary))
    if again:assert proof==w.read(loc/"exam.json")["proof"]
    therm.sample(home)
    t.note(doc,dict(proof=proof,seconds=time.monotonic()-begin,peak=therm.top))
    print("CALICO",i,arm,phase,[r0["names_both"]for r0 in result["counts"]],
          sum(z["exact"]for z in actions if z["section"]=="action"),
          sum(z["exact"]for z in actions if z["section"]=="seen"),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for value in sys.argv[3:]:
        seed,arm=value.split("/")
        examine(Path(sys.argv[1]),int(seed),arm,sys.argv[2])
        gc.collect()
        torch.cuda.empty_cache()
