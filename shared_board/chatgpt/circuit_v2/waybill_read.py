"""WAYBILL. Fresh greedy text from one post-account state, both question orders."""
from pathlib import Path
import sys,time,gc
sys.path.insert(0,str(Path(__file__).resolve().parent))
import waybill_train as train
from waybill_train import t,w,d,torch
from waybill_deck import c,b
import worldschool_read as r
from seafold_read import Clock,freeze,answer,WIDTH
from seafold_verify import decode
from tokenizers import Tokenizer


def code():
    return {k:w.digest(Path(__file__).with_name(k+".py"))for k in
           ("waybill_read","waybill_cases","waybill_deck","waybill_train","worldschool_read",
            "worldschool_cases","incharacter_grade","foreshadow_grade","seafold_read","seafold_verify")}


def restore(home,i,arm):
    root=d.root(home,i)
    book=w.read(root/"plan.json")
    assert book["code"]==d.material()and book["deck"]==d.DECK==c.seal(c.issue())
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
        receipt=w.read(dest/"step1000.json")
        state=dest/"step1000.pt"
        assert w.digest(state)==receipt["file"]
        u=torch.load(state,weights_only=True,map_location="cpu")
        assert u["group"]==result["spec"]and u["history"]==result["history"]
        part.load_state_dict(u["layer"])
        assert w.flat(part)==result["last"]==receipt["params"]and w.flat(net)==result["combined"]
    assert w.flat(net,part)==fixed
    t.fast.enable(False)
    return dest,net.eval().requires_grad_(False),book,ref


def prompts(batch,ids):
    result={}
    broken=batch[0]["kind"]=="interrupted"
    assert all((r["kind"]=="interrupted")==broken for r in batch)
    if broken:
        result["intro"]=[[0,1,*ids(c.visit(q,"intro")),3,2]for q in batch]
    else:
        result["prefix"]=[[0,1,*ids(c.storytext(q).rstrip())]for q in batch]
    for kind in ("name","direct"):
        lines=[]
        for q in batch:
            s=c.visit(q,kind)
            if broken:
                lines.append([1,*ids(s),3,2])
            else:
                prior=c.storytext(q).rstrip()
                assert s.startswith(prior)
                tail=ids(s[len(prior):])
                assert ids(prior)+tail==ids(s)
                lines.append([*tail,3,2])
        result[kind]=lines
    result["after"]=[[1,*ids(c.visit(q,"after")),3,2]for q in batch]
    return result


def write(clock,mask,lines,start):
    scores,state=clock.advance(lines,start)
    prior=freeze(state)
    ids=[]
    blocked=torch.zeros(12,dtype=torch.long)
    live=torch.ones(12,dtype=torch.bool)
    for _ in range(64):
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


def hold(clock,mask,lines,again):
    if "intro"in lines:
        math,base=answer(clock,mask,lines["intro"],None)
    else:
        math=None
        _,base=clock.advance(lines["prefix"])
    prior=freeze(base)
    if not again:direct=write(clock,mask,lines["direct"],base.clone())
    name,follow=answer(clock,mask,lines["name"],base.clone())
    after=write(clock,mask,lines["after"],follow)
    if again:direct=write(clock,mask,lines["direct"],base.clone())
    assert freeze(base)==prior
    return dict(intro=math,name=name,direct=direct,after=after,base=prior)


def library(plan):
    names=set(plan["copies"])
    result=set()
    for x in c.ROLES:
        for o in c.GOODS:
            for thing in c.RESULTS[o]:
                for k in range(9):
                    text=c.tidy(c.prose(x,o,thing,k))
                    if b.seal(text)in names:result.add(text)
    assert len(result)==len(names)==plan["paragraphs"]
    return result


def grade(tapes,plan,tok,mask):
    known=library(plan)
    rows=[]
    deck=c.issue()
    for idx in range(len(deck)//12):
        v=tapes[str(idx)]
        batch=deck[idx*12:idx*12+12]
        replies={k:list(decode(v[k],tok,mask,12 if k in ("name","intro")else 64))
                 for k in ("name","direct","after","intro")if v[k]is not None}
        for u,slot in enumerate(batch):
            q={k:slot[k]for k in ("kind","j","side","initial")}
            if "intro"in replies:
                piece=replies["intro"][u]
                q.update(sum=int(piece["reason"]=="end"and c.tidy(piece["text"])==c.PAUSE[slot["j"]%4][1]),
                         sumcap=int(piece["reason"]!="end"),sumbad=piece["blocked"])
            else:q.update(sum=-1,sumcap=-1,sumbad=-1)
            for k in ("name","direct","after"):
                z=c.grade(slot,replies[k][u],k!="name",known)
                q.update({k+"_"+h:l for h,l in z.items()})
            rows.append(q)
    assert len(rows)==1008
    return rows


@torch.no_grad()
def examine(home,i,arm,phase):
    begin=time.monotonic()
    assert phase in ("exam","repeat")and arm in (*c.MODES,"parent")
    again=phase=="repeat"
    location=d.root(home,i)/arm
    doc=location/(phase+".json")
    if doc.exists():
        assert w.read(doc)["proof"]["code"]==code()
        if again:assert w.read(doc)["proof"]==w.read(location/"exam.json")["proof"]
        return
    therm=train.Thermal()
    therm.sample(home)
    dest,model,plan,ref=restore(home,i,arm)
    assert dest==location
    before=w.flat(model)
    book=w.read(home/f"v2seafoldcourse{i}"/"queries.json")
    ids=b.encoder(home)
    tok=Tokenizer.from_file(str(home/"v2books/edition1/alphabet.json"))
    legal=torch.tensor(book["legal"],dtype=torch.bool)
    assert all(legal[ids(n)[0]]for n in c.ROLES)
    old=r.plans(home,book,True)
    clock=Clock(model,"cuda")
    if again:early=r.evaluate(clock,book,tok,legal,old,True)
    deck=c.issue()
    tapes={}
    prompts_seen={}
    for k in (range(83,-1,-1)if again else range(84)):
        if k%6==0:therm.sample(home)
        line=prompts(deck[12*k:12*k+12],ids)
        prompts_seen[str(k)]=w.stamp(line)
        tapes[str(k)]=hold(clock,legal,line,again)
        if k%12==0:print("WAYBILL test",i,arm,phase,k,clock.ticks,flush=True)
    if not again:early=r.evaluate(clock,book,tok,legal,old,False)
    rows=grade(tapes,plan,tok,legal)
    assert w.flat(model)==before
    path=dest/"outputs.json"
    answers=dict(tapes=tapes,older=early)
    if not path.exists():
        assert not again
        t.note(path,answers)
    assert w.read(path)==answers
    proof=dict(seed=i,arm=arm,source=ref,writer=before,code=code(),file=w.digest(path),
            responses=w.stamp(answers),schedule=w.stamp(plan),questions=w.stamp(prompts_seen),deck=d.DECK,
            mask=w.stamp(book),calls=clock.ticks,calibration=clock.proof,legacy=r.totals(early),items=rows)
    if again:assert w.read(dest/"exam.json")["proof"]==proof
    therm.sample(home)
    t.note(doc,dict(seconds=time.monotonic()-begin,peak=therm.top,paused=therm.pause,proof=proof))
    print("verified"if again else"saved",i,arm,phase,clock.ticks,round(time.monotonic()-begin,2),flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for value in sys.argv[3:]:
        seed,arm=value.split("/")
        examine(Path(sys.argv[1]),int(seed),arm,sys.argv[2])
        gc.collect()
        torch.cuda.empty_cache()
