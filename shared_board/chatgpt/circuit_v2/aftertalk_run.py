"""AFTERTALK. Counterfactual owner turns on the real typed writer's saved spelling state."""
from pathlib import Path
import hashlib
import sys
import time
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import aftertalk_cases as plan
import pastpage_run as step
from pastpage_run import opening,task,signature,read,keep,digest,files
from liveink_run import check,cell,presets,ascii_light,directed
from paperkey_cell import cost,unpack

LOCK="84ccd59d5f268eba0b4aea041c4a48822427c62f6514033dc843ef8b7154a266"
CODE=sorted(set((*step.CODE,"aftertalk_cases","aftertalk_run")))


def folder(h,a,i):
    return h/("v2aftertalk"+a+str(i))


def config(h,a,i,take=read):
    intro=opening.folder(h,a,i)
    parent=step.config(h,a,i,"intact",take)
    assert tuple(task.SITES)==plan.SITES and tuple(task.FIELDS[:5])==plan.ROLES
    prior=opening.transfer.folder(h,a,i)
    return dict(actor=a,seed=i,source=digest(intro/"restart.json"),setup=signature(parent),
             control=digest(prior/"result.json"),torch=str(torch.__version__),lock=LOCK,
             words=signature([task.message(q,j) for q in plan.SITES for j in (0,1,2,3,4,6)]),
             code=files(CODE),trials=len(plan.SITES)*len(plan.CELLS)*len(plan.FORMS)*len(plan.ROLES))


def identity(s):
    result=hashlib.sha256()
    for x in s:
        assert torch.isfinite(x).all()
        result.update(x.contiguous().numpy().tobytes())
    return result.hexdigest()


def advance(desk,s,topic,n,mode):
    before=identity(s)
    z=s
    if topic=="none":
        assert n==0 and mode=="live"
        return s
    for text in plan.lines(topic)[:n]:
        u,_,_=cell.owner(desk,ascii_light(text),z)
        z=u._replace(values=z.values if mode in ("hold_letters","hold_both") else u.values,
                     volts=z.volts if mode in ("hold_state","hold_both") else u.volts)
    assert identity(s)==before
    if mode=="hold_both":
        assert identity(z)==before
    return z


def ask(desk,s,text):
    # Only the current sensory surface, numerical memory and fixed parameters.
    # Do not let later facts or the display enter a decision.
    before=identity(s)
    _,p,v=cell.owner(desk,ascii_light(text),s)
    a=check.vote(desk,text,p,v)
    f=cost.contacts(p,v)["joint"]
    w=desk.cost_fit["joint"]
    drive=float(f[0] @ w[:-1]+w[-1])
    assert not a["voluntary"] or (a["active"] and drive>0. and not a["explicit"])
    assert identity(s)==before
    return dict(**a,drive=drive,state=before,pre=signature([p.tolist(),v.tolist()])),v


def grade(site,q,r,s,roots,views,topic,n):
    j,d,b,k=site
    a,z=roots[j,d],roots[j,1-d]
    x,y=a["name"],z["name"]
    valid=int(bool(a["ok"] and x and x!=task.NAMES[b]))
    pair=int(bool(valid and z["ok"] and y and x!=y))
    target=task.reference(site,q,"own",x,y)
    other=task.reference(site,q,"swap",x,y)
    recent=(plan.PEOPLE[n-1] if topic=="people" else task.NAMES[b])
    def answer(v,t):
        if q==4:
            return int(not r["active"])
        return int(bool(r["active"] and t and directed(views["reader"],v,t)))
    own=views[j,d] if r["look"] else s
    alt=views[j,1-d] if r["look"] else s
    blank=views["blank"] if r["look"] else s
    return dict(valid=valid,pair=pair,**r,deny=answer(s,target),own=answer(own,target),
            forced=answer(views[j,d],target),blank=answer(blank,target),swap=answer(alt,other),
            donor=int(bool(q<4 and pair and r["look"] and answer(alt,y))),
            recent=answer(own,recent) if q==2 else 0,
            same=int(bool(q<4 and x and x==recent)),name_overlap=int(bool(x and x in plan.PEOPLE)))


def collect(h,a,i,desk,roots,reverse):
    prior=read(opening.transfer.folder(h,a,i)/"result.json")["items"]["matched_joint"]
    control={(r["j"],r["draw"],r["variant"],r["change"],r["role"]):r
            for r in prior if r["arm"]=="three"}
    assert len(control)==64
    def seq(v):
        return list(reversed(v)) if reverse else v
    states={}
    for (j,d),root in sorted(roots.items()):
        assert root["state"] and root["ok"]
        page,_=step.get_state(root,"intact",desk.slow.width)
        vec=page.language[-1][0]
        dim=desk.net.dim
        assert vec.numel()==dim+cell.SPAN and vec[dim]<0 and not vec[dim+1:].any()
        z=unpack(vec[:dim],desk.slow)[1]
        old=presets(desk,root["document"],task.c.row(j,d)["intro"])["three"]
        assert identity(z)==identity(old)
        states[j,d]=z
    calls=[]
    for site in seq(plan.SITES):
        j,d,b,k=site
        text=task.message(site,6)["edit"]
        moment=states[j,d]
        old=identity(moment)
        after=cell.owner(desk,ascii_light(text),moment)[0]
        assert identity(moment)==old
        for topic,n,mode in seq(plan.CELLS):
            now=advance(desk,after,topic,n,mode)
            for form in seq(plan.FORMS):
                for q in seq(range(5)):
                    request=task.message(site,q)["read"] if form=="earlier" else plan.ASK[q]
                    r,spelling=ask(desk,now,request)
                    calls.append((site,topic,n,mode,form,q,r,spelling))
    # Examiner-only projections for each possible view, after ALL choices.
    views={k:check.seen(desk,obj["document"]) for k,obj in roots.items()}
    views.update(blank=check.seen(desk,""),reader=desk)
    assert not views["blank"].any()
    records=[]
    for site,topic,n,mode,form,q,r,spelling in calls:
        j,d,b,k=site
        role=plan.ROLES[q]
        item=grade(site,q,r,spelling,roots,views,topic,n)
        if not n and form=="earlier" and q<4:
            prev=control[(*site,role)]
            for field in ("pre","voluntary","active","explicit","energy","choice","read","own",
                          "swap","deny","blank","forced","valid","pair"):
                assert item[field]==prev[field],(site,role,field)
        records.append(dict(j=j,draw=d,variant=b,change=k,form=form,topic=topic,turns=n,
                            test=mode,role=role,**item))
    records.sort(key=plan.key)
    anchor={plan.key(r):r for r in records}
    for r in records:
        if r["test"]=="hold_both":
            v=anchor[plan.key(dict(r,topic="none",turns=0,test="live"))]
            assert all(r[k]==v[k] for k in ("state","pre","drive","voluntary","own","blank","swap"))
    return records


def verify(p,summary,get=read):
    refs={}
    rows=[]
    for j in range(8):
        f=p/("part%d.json"%j)
        obj=get(f)
        assert obj["setup"]==digest(p/"settings.json") and len(obj["rows"])==500
        refs[f.stem]=digest(f)
        rows.extend(obj["rows"])
    assert summary==dict(files=refs,setup=digest(p/"settings.json"),**plan.measure(rows))
    return rows,dict(result=digest(p/"result.json"),count=len(rows))


@torch.inference_mode()
def run(h,a,i,phase):
    assert phase in ("first","again") and not sys.flags.optimize and sys.flags.isolated
    assert a in task.c.ACTORS and i in (1,2,3) and plan.lock()==LOCK
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    start=time.monotonic()
    p=folder(h,a,i)
    p.mkdir(exist_ok=True)
    if phase=="again":
        assert (p/"result.json").exists()
    stamp=keep(p/"settings.json",config(h,a,i))
    roots=step.sources(h,a,i)
    actors,_=opening.actors(h,a,i)
    results=collect(h,a,i,actors["own"].desk,roots,phase=="again")
    counts=plan.measure(results)
    refs={}
    for j in range(8):
        k="part%d"%j
        part=p/(k+".json")
        assert phase=="first" or part.exists()
        refs[k]=keep(part,dict(setup=stamp,rows=results[500*j:500*(j+1)]))
    summary=dict(files=refs,setup=stamp,**counts)
    keep(p/"result.json",summary)
    _,proof=verify(p,summary)
    if phase=="again":
        keep(p/"restart.json",proof)
    if not (p/(phase+".json")).exists():
        keep(p/(phase+".json"),dict(**proof,seconds=time.monotonic()-start))
    print(a,i,phase,summary["decision"])


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),sys.argv[4])
