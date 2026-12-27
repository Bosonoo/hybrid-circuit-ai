"""LATCHKEY. Frozen CPU address checks. Examiner queries never generate replies here."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import latchkey_cases as world
import latchkey_cell as cell
import latchkey_counts as grade
import threader2_fit as tr
from threader2_fit import torch,studio,read,save,sha,pin,fingerprint,guard
from report import output
from loom_counts import rows


def stamp():
    return {**tr.code(),**{k:sha(Path(__file__).with_name(k+".py"))for k in
             ("latchkey_cases","latchkey_cell","latchkey_counts","latchkey_probe")}}


def path(home,i):
    p=home/("v2latchkey27")/str(i)
    assert home==home.resolve()and p==p.resolve()and i in (1,2,3)
    assert not any((d/".git").exists()for d in (p,*p.parents))
    p.mkdir(parents=True,exist_ok=True)
    return p


def best(score):
    top=score.topk(2,dim=1)
    tied=top.values[:,0]-top.values[:,1]<=1.e-6
    return torch.where(tied,-1,top.indices[:,0])


def trial(gate,floor,bank,wrong,seen):
    x,core,valid=seen
    addr,_,q,_=floor.activity(seen)
    h=core.new_zeros(len(x),cell.ADDR)
    # Compare new and original live contact including all numerical outputs on a cold bank.
    cold=torch.zeros_like(bank)
    a=cell.frozen.contact(floor,gate,cold,seen,h)
    b=cell.contact(floor,gate,cold,seen,h)
    for j in (0,3,4):assert torch.equal(a[j],b[j])
    for j in (1,2,5):assert all(torch.equal(s,t)for s,t in zip(a[j],b[j],strict=True))
    previous=cell.frozen.contact(floor,gate,bank,seen,h)
    current=cell.contact(floor,gate,bank,seen,h)
    assert all(torch.equal(previous[j],current[j])for j in (0,4))
    assert torch.equal(previous[5][0],current[5][0])
    signed=cell.resonance(addr,bank)
    false=cell.resonance(addr,wrong)
    action,base=gate(x,valid)
    known,sites=cell.score(gate,seen,addr,bank)
    assert torch.equal(known,action)and torch.equal(current[5][1],sites.softmax(1))
    assert torch.isfinite(sites).all()and torch.isfinite(action).all()
    variants=[base,base.clone(),sites,cell.enhance(base,torch.full_like(signed,16.),valid),
              cell.enhance(base,cell.offset(false),valid)]
    ids=[best(v)for v in variants]
    act=action.argmax(1)
    return dict(decisions=torch.stack([act,best(action).eq(-1).long(),*ids],1).tolist(),
                power=signed.tolist(),count=valid.sum(1).tolist(),
                match=fingerprint((action,base,signed,false,sites,bank,previous[0],current[1][1])))


@torch.no_grad()
def measure(home,i,back):
    start=time.monotonic()
    guard(home,start)
    d=world.deck()
    cases=world.contacts()
    assert pin(d)==grade.DECK and pin(cases)==grade.QUESTIONS
    actor=studio.load_model(home,i,"mixed")
    surface=actor.surface
    surface.mem={}
    floor=actor.net.floor
    setup=surface.lines([r[2]for r in d])
    blank=floor.initial(len(d))
    banks=floor(blank,setup)[0]
    assert banks.isfinite().all()and banks.abs().max()<=1
    # Prove word addresses are distinct for all 36 nouns, regardless of the spelling length.
    names=list(world.c.ITEMS+world.OTHER+world.IMAGINED)
    assert len(names)==torch.unique(surface.lines(names)[1][:,0,:cell.ADDR],dim=0).size(0)
    models={}
    for a in world.ARMS:
        gate,r=tr.load(home,i,a)
        assert fingerprint(surface.body)==r["cfg"]["view"]
        g=cell.frozen.contact(floor,gate,blank,setup,blank.new_zeros(len(d),64))[0]
        assert torch.equal(banks,g)
        models[a]=gate
    identities={a:fingerprint(q.state_dict())for a,q in models.items()}
    writer=studio.evidence(i,"mixed")["model"]
    assert fingerprint(actor.net.state_dict())==writer
    work={}
    for j in sorted(range(0,len(cases),32),reverse=back):
        guard(home,start)
        part=cases[j:j+32]
        visible=surface.lines([v[6]for v in part])
        ix=[v[2]for v in part]
        wrong=[world.other(z)for z in ix]
        work[str(j)]={a:trial(models[a],floor,banks[ix],banks[wrong],visible)
                     for a in (world.ARMS[::-1]if back else world.ARMS)}
    assert all(fingerprint(m.state_dict())==identities[a] for a,m in models.items())
    assert fingerprint(actor.net.state_dict())==writer
    p=dict(models=identities,writer=writer,seed=i,deck=grade.DECK,questions=grade.QUESTIONS,
           env=str(torch.__version__),scripts=stamp(),memory=fingerprint(banks),payload=work)
    folder=path(home,i)
    dest=folder/("back.json"if back else "first.json")
    if back:assert p==read(folder/"first.json")["proof"]
    if dest.exists():assert p==read(dest)["proof"]
    else:save(dest,dict(proof=p,hash=pin(p),elapsed=time.monotonic()-start))
    print("LATCHKEY",i,dest.stem,pin(p)[:16],round(time.monotonic()-start,2),flush=True)


def report(home):
    runs=[]
    items=[]
    for i in (1,2,3):
        front,back=[path(home,i)/n for n in ("first.json","back.json")]
        x,y=read(front),read(back)
        p=x["proof"]
        assert p==y["proof"]and x["hash"]==pin(p)==y["hash"]
        assert p["scripts"]==stamp()and p["deck"]==grade.DECK and p["questions"]==grade.QUESTIONS and p["seed"]==i
        for a in world.ARMS:
            tag=dict(seed=i,arm=a)
            answers=[]
            for j,(g,u,z,k,t0,h,s,l,v)in enumerate(world.contacts()):
                b=p["payload"][str(j-j%32)][a]
                act,tie,*dec=b["decisions"][j%32]
                power=b["power"][j%32][:b["count"][j%32]]
                level=power[v-1]if v>0 else 0.
                # Diagnostics use target positions only after all scores are recorded.
                extra=sum(x>.5 for idx,x in enumerate(power,1)if idx!=v)
                answers.append(dict(**tag,j=j,group=g,row=u,kind=k,member=t0,role=h,prompt=pin(s),label=l,expected=v,
                                   act=act,tie=tie,correct=int(l==act and not tie),hot=int(level>.5),
                                   extra=extra,rms_ppm=round(1.e6*level),block=b["match"],
                                   **dict(zip(world.MODES,dec,strict=True))))
            runs.append(dict(**tag,writer=p["writer"],model=p["models"][a],bank=p["memory"],deck=p["deck"],
                source=pin(p["scripts"]),exam=x["hash"],repeat=sha(back),items=pin(answers),
                first_ms=round(x["elapsed"]*1000),again_ms=round(y["elapsed"]*1000)))
            items+=answers
    doc=dict(runs=runs,items=items,**grade.count(runs,items))
    for k,v in doc.items():
        for j in range(0,len(v),384):
            output(f"latchkey_{k}_{j//384+1:03d}.csv",v[j:j+384])
    grade.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    home=Path(sys.argv[1])
    if sys.argv[2]=="report":report(home)
    else:
        assert sys.argv[2]in ("first","back")
        for i in (1,2,3):measure(home,i,sys.argv[2]=="back")
