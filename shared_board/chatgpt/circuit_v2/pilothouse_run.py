"""PILOTHOUSE. One free process per direction. No answer, role tag or position enters the author."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from pilothouse_pack import (folder,guard,identity,code as packcode,load,setup,proof,
                         ARMS,TOTAL,DECK,torch,sha,pin,save,read,fingerprint,sim,cases)
from brocade_chat import grade,c


def code():
    return dict(join=pin(packcode()),speech=sha(Path(__file__)))


def frozen(state):
    return tuple(t.detach().clone()for t in state)if state is not None else None


def runline(author,text,old):
    author.surface.parse(text)
    start=fingerprint(old)if old is not None else None
    z,nxt=author.say([text],old,limit=128)
    assert start is None or fingerprint(old)==start
    assert all(x.isfinite().all()for x in nxt)
    assert nxt[1].shape==(1,64,256 if author.variant=="parent"else 320)
    tape=z["tape"]
    ids=tape["ids"][0]
    y=author.lex.decode(ids)
    end=3 in ids
    assert len(ids)<=128 and (end or len(ids)==128)
    trace=dict(text=y,ended=end,attempts=tape["bad"][0],stamp=c.pin(z),
          state=fingerprint(nxt),pieces=len(ids),length=len(grade.check.pattern.findall(y)))
    order,rank,site,path,evidence,hops,cost,raw,a,b=author.sample
    # Verification copy. The selected signal already competed with the ordinary vocabulary.
    scores=author.net.floor.spell(raw[:,64:].reshape(6,32))
    best,index=scores.topk(2,1)
    assert not int(a[0]>0 and b[0]>0)
    item=dict(reply=trace,before=start,query=pin(text),ids=ids,raw=z["attempt"][0],
        routes=z["routes"][0],base=z["solo"][0],ties=z["ties"][0],
        order=order.argmax(1).item(),prob=order.exp()[0].tolist(),site=site.argmax().item(),
        rank=rank.argmax().item(),depth=hops.item(),logical=cost.item(),actual=path.size(1),
        quality=evidence[0].tolist(),internal=index[:,0].tolist(),margin=(best[:,0]-best[:,1]).tolist(),
        quiet=a.item(),route=b.item(),signals=z["lexical"][0],bank=fingerprint(nxt[1]))
    assert len(item["raw"])==len(ids)and sum(k!=u for k,u in zip(ids,item["raw"]))==trace["attempts"]
    return item,nxt,scores


def outgoing(author,lines,old,first=False):
    history=[]
    for line in lines:
        item,old,scores=runline(author,line,old)
        history.append(item)
    assert not first or len(lines)==1
    if first:return history,old,scores
    return history,old


def examiner(author,scores,answer):
    target=[*author.surface.ids(answer),3]
    assert len(target)<=6
    rival=scores[:len(target)].clone()
    inds=torch.arange(len(target))
    values=rival[inds,target]
    rival[inds,target]=-torch.inf
    gaps=values-rival.amax(1)
    return dict(size=len(target),gap=gaps.tolist(),code=pin(target))


def baseline(h,i,j,k):
    b,n=divmod(j,12)
    d=sim.folder(h,i)
    r=read(d/f"page{k}{b}_exam{n}.json")
    p=r["proof"]
    assert r["digest"]==pin(p)and p["task"]==pin(sim.cases(i,f"page{k}{b}")[n])
    return p["control"]


def question(h,i,author,kind,x,reverse):
    start,history=outgoing(author,x["context"],None)
    locked=fingerprint(history)
    probes=list(x["probes"])
    if reverse:probes.reverse()
    branches={}
    checks={}
    for k in probes:
        lines=x["probes"][k]
        if kind=="route"and k in cases.TASKS[:4]:
            result,_,scores=outgoing(author,lines,frozen(history),True)
            checks[k]=examiner(author,scores,x["correct"][cases.TASKS.index(k)])
        else:result,_=outgoing(author,lines,frozen(history))
        assert fingerprint(history)==locked
        if kind=="old"and author.variant=="parent":
            output=[a["reply"]for a in start+result]
            assert output==baseline(h,i,x["j"],k),(x["j"],k)
        branches[k]=result
    return dict(context=start,point=locked,forks=branches,checks=checks,task=pin(x))


def deck(i):
    return dict(route=cases.routes(),old=cases.oldvisits(i))


def name(d,arm,kind,n,phase):
    return d/f"{arm}_{kind}_{n}_{phase}.json"


def sealed(d,arm,kind,n,phase="exam"):
    s=read(name(d,arm,kind,n,phase))
    assert pin(s["proof"])==s["digest"]
    return s


def validated(h,i,arm):
    d=folder(h,i)
    check=read(d/"speech.json")
    assert check["code"]==code()and check["package"]==proof(h,i)["sha"]
    meta=pin(check)
    seconds=[]
    outputs={}
    for kind,rows in deck(i).items():
        outputs[kind]=[]
        for n,x in enumerate(rows):
            a,b=[sealed(d,arm,kind,n,j)for j in ("exam","repeat")]
            p=a["proof"]
            assert p==b["proof"]and p["meta"]==meta and p["arm"]==arm and p["n"]==n
            assert p["kind"]==kind and p["data"]["task"]==pin(x)
            seconds.append((a["seconds"],b["seconds"]))
            outputs[kind].append(p["data"])
    assert max(map(sum,zip(*seconds)))<3600
    return outputs,seconds


def controls(h,i,actor,pixels):
    visions=[]
    for k in (0,3,8,11):
        t=cases.pictures()[k]
        visions.append(sim.controls(actor,pixels,t))
    x=cases.routes()[0]
    a=question(h,i,actor.author,"route",x,False)
    b=question(h,i,actor.author,"route",x,True)
    assert a==b
    if actor.author.variant=="parent":question(h,i,actor.author,"old",cases.oldvisits(i)[0],False)
    return pin((visions,a))


@torch.no_grad()
def execute(h,i,phase):
    assert phase in ("check","exam","repeat")
    d=folder(h,i)
    doc=proof(h,i)
    scores=deck(i)
    check=phase=="check"
    reverse=phase=="repeat"
    meta=dict(code=code(),package=doc["sha"],seed=i,deck=DECK,count=TOTAL)
    path=d/"speech.json"
    if check:
        pixels,ref=sim.atlas(h)
        meta.update(ref=ref,models={},controls={})
    else:
        source=read(path)
        assert all(source[k]==v for k,v in meta.items())
        meta=source
    both=lambda s:list(reversed(list(s)))if reverse else s
    for arm in both(ARMS):
        begin=time.monotonic()
        guard(h,begin)
        actor,link=load(h,i,arm)
        assert doc==link
        before=identity(actor)
        with sim.model.routed(actor.author.net,"slow"):
            if check:
                meta["models"][arm]=before
                meta["controls"][arm]=controls(h,i,actor,pixels)
            else:
                assert before==meta["models"][arm]
                spent=0.
                for kind in both(scores):
                    for n in both(range(len(scores[kind]))):
                        task=scores[kind][n]
                        output=name(d,arm,kind,n,phase)
                        before_case=time.monotonic()
                        guard(h,begin)
                        assert output==output.resolve()
                        if not output.exists():
                            data=question(h,i,actor.author,kind,task,reverse)
                            point=dict(meta=pin(meta),arm=arm,n=n,kind=kind,data=data)
                            if reverse:assert point==sealed(d,arm,kind,n)["proof"]
                            save(output,dict(proof=point,digest=pin(point),seconds=time.monotonic()-before_case))
                        answer=sealed(d,arm,kind,n,phase)
                        p=answer["proof"]
                        assert p["data"]["task"]==pin(task)and p["meta"]==pin(meta)
                        if reverse:assert p==sealed(d,arm,kind,n)["proof"]
                        spent+=answer["seconds"]
                        assert spent<3600
                        if n%6==int(not reverse)*5:
                            print("PILOTHOUSE",i,phase,arm,kind,n,round(spent,1),flush=True)
        assert before==identity(actor)
        del actor
        guard(h,begin)
        print("PILOTHOUSE",i,phase,arm,round(time.monotonic()-begin,2),flush=True)
    if check:
        if not path.exists():save(path,meta)
        assert read(path)==meta
    elif reverse:
        for arm in ARMS:validated(h,i,arm)


if __name__=="__main__":
    setup()
    for v in sys.argv[4:]:execute(Path(sys.argv[1]),int(v),sys.argv[3])
