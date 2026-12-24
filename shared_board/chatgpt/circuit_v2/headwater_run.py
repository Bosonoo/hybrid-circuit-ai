"""HEADWATER gate exercise. CPU only. All answer trials are after fitting."""
import copy
from pathlib import Path
from time import monotonic
import sys
import torch
from torch.nn.functional import binary_cross_entropy
sys.path.insert(0,str(Path(__file__).resolve().parent))
import headwater_cell as cell
import headwater_cases as data
import secondpostr_run as source
from secondpostr_run import (read,save,digest,stamp,index,groups,room,init,word,orig,controls)

LOCK="3d8b904680ca731eeed2a7018c34c70a01968ab54373f8cf90b52842957f02b2"
VOCAB="0981670c6ee00ab3c113ecb00b9be0bc99c887da1b80bde63152b16518228d03"


def place(h,i):return h/f"v2headwater{i}"


def setup(h,i):
    reader,words,spec,courses,old,settings=source.setup(h,i)
    origin=source.place(h,i)
    assert read(origin/"settings.json")==settings
    train=courses["mixed"]
    lex=cell.alphabet(s for x in train for s in x["messages"]+x["questions"])
    deck=data.verify(train,old)
    assert data.SIGN(deck)==LOCK and data.SIGN(lex)==VOCAB
    methods=dict(settings["method"])
    for name in ("headwater_cell","headwater_run","headwater_cases"):
        methods[name]=digest(Path(__file__).with_name(name+".py"))
    info=dict(data=LOCK,lex=VOCAB,timing=data.SIGN(list(data.orders(i))),size=len(lex),
              steps=data.STEPS,batch=data.BATCH,rate=data.LR,clip=1.,train=data.SIGN(train),
              count=len(deck),bank=stamp(reader),seed=i,original=digest(origin/"settings.json"),
              method=methods,version=str(torch.__version__))
    return reader,words,spec,train,deck,lex,info


def train_batch(net,opt,x,y):
    opt.zero_grad(set_to_none=True)
    readings=cell.readings(net,x)
    loss=binary_cross_entropy(readings,y)
    loss.backward()
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,error_if_nonfinite=True)
    opt.step()
    return dict(loss=float(loss.detach()),norm=float(norm))


@torch.no_grad()
def sanity(i,reader,v,lex,train):
    cases=train[:data.BATCH]
    assert all(len(x["messages"])==len(x["questions"])==3 for x in cases)
    obs=[s for z in cases for s in z["messages"]+z["questions"]]
    assert torch.equal(cell.currents(obs,lex),v.slope[v.codes(obs)])
    code=cell.currents(["A b c d.","D c b a."],["a","b","c","d"])
    assert torch.equal(cell.choose(code,"flip"),code.flip(0)) and not torch.equal(code[0],code[1])
    for a in data.FITS:
        v.use(a)
        net=init(i,a)
        z=cell.readings(net,v.x[v.codes(obs)].view(len(cases),6,512))
        def step(cases):
            raw,q,st,g=controls(net,reader,v,cases,a)
            return (raw,q,g,*st)
        resp=step(cases)
        assert torch.equal(z,torch.cat((resp[2],resp[1]),1))
        fake=[dict(x,world=-1,p=None,initial=(),target=(),revised=None,role=-1,group=None)for x in cases]
        assert all(torch.equal(x,y)for x,y in zip(resp,step(fake),strict=True))
        u,_=orig.advance(net,reader,v,[dict(x,questions=())for x in cases],a)
        assert all(torch.equal(x,y)for x,y in zip(resp[3:],u,strict=True))
        assert torch.isfinite(resp[0]).all()


def train_gate(i,a,p,v,course,seal):
    dst=p/(a+".json")
    file=p/(a+".npz")
    if dst.exists():
        info=read(dst)
        assert info["cfg"]==seal and info["weights"]==digest(file)
        return
    start=monotonic()
    net=init(i,a)
    before=stamp(net)
    opt=orig.optimizer(net)
    v.use(a)
    selection=v.codes(s for x in course for s in x["messages"]+x["questions"]).view(len(course),6)
    # These targets enter the loss only, never the input or memory contacts.
    truth=torch.cat((orig.teacher(course),torch.zeros(len(course),3)),1)
    steps=[]
    check=None
    for step,order in enumerate(data.orders(i),1):
        x=v.x[selection[order]]
        row=train_batch(net,opt,x,truth[order])
        steps.append(dict(k=step,batch=data.SIGN(order)[:20],**row))
        if step==100:
            other=init(i,a)
            second=orig.optimizer(other)
            state=copy.deepcopy((net.state_dict(),opt.state_dict()))
            other.load_state_dict(state[0])
            second.load_state_dict(state[1])
        if 100<step<=110:
            assert train_batch(other,second,x,truth[order])==row and stamp(net)==stamp(other)
            if step==110:check=stamp(other)
        if step%360==0:
            room(p)
            print(i,a,step,round(row["loss"],5),round(monotonic()-start,2),flush=True)
    assert check and len(steps)==data.STEPS and before!=stamp(net)
    word.archive(file,net)
    assert stamp(word.restore(file,init(i,a)))==stamp(net)
    save(dst,dict(seed=i,kind=a,cfg=seal,first=before,final=stamp(net),count=word.cell.count(net),
              weights=digest(file),restart=check,steps=steps,input=index(v.x),seconds=monotonic()-start))


@torch.no_grad()
def examine(h,i,a,v,reader,spec,deck,seal,rev):
    p=place(h,i)
    parent=source.place(h,i)
    dest=p/(a+("_replay.json"if rev else "_exam.json"))
    if dest.is_file():
        last=read(p/(a+"_exam.json"))["proof"]
        assert last["cfg"]==seal and last["arm"]==a
        if rev:assert read(dest)["proof"]==data.SIGN(last)
        return
    start=monotonic()
    reference=a in ("mixed","hold","examiner")
    bank=parent if reference else p
    kind="mixed"if reference else "slope"if a=="flip"else a
    path=bank/(kind+".json")
    run=read(path)
    assert run["weights"]==digest(bank/(kind+".npz"))
    assert run.get("cfg",run.get("settings"))==digest(bank/"settings.json")
    net=word.restore(bank/(kind+".npz"),init(i,kind)).eval()
    assert stamp(net)==run["final"]
    v.use(a)
    chunks=list(groups(list(range(len(deck))),24))
    out=[None]*len(deck)
    track={}
    for group in reversed(chunks)if rev else chunks:
        batch=[deck[j]for j in group]
        score,q,state,g=controls(net,reader,v,batch,a)
        assert torch.isfinite(score).all()
        pieces,tied,_,_=spec.decode(score)
        track[str(group[0])]=[index(z)for z in state]
        for j,k in enumerate(group):
            sl=slice(j*3,j*3+3)
            out[k]=dict(words=pieces[sl].tolist(),ties=tied[sl].tolist(),g=g[j].tolist(),q=q[j].tolist())
    assert all(out) and stamp(net)==run["final"]
    old="none"
    if reference:
        earlier=parent/(a+"_exam.json")
        check=read(earlier)["proof"]
        rep=read(parent/(a+"_replay.json"))
        old=digest(earlier)
        assert rep["exam"]==old and rep["signature"]==data.SIGN(check)
        assert check["outputs"]==out[:2304] and all(track[j]==s for j,s in check["review"].items())
    proof=dict(seed=i,arm=a,model=digest(path),cfg=seal,previous=old,review=track,out=out)
    if rev:
        exam=p/(a+"_exam.json")
        assert read(exam)["proof"]==proof
        save(dest,dict(proof=data.SIGN(proof),exam=digest(exam),seconds=monotonic()-start))
    else:save(dest,dict(proof=proof,seconds=monotonic()-start))
    print(i,a,"replay"if rev else"exam",len(out),round(monotonic()-start,1),flush=True)


def run(h,i,phase):
    assert phase in ("check","fit","exam","replay")and i in (1,2,3)
    reader,words,spec,course,deck,lex,info=setup(h,i)
    p=place(h,i)
    training=phase in ("check","fit")
    v=cell.View(course if training else deck,words,lex)
    if training:
        sanity(i,reader,v,lex,course)
        if phase=="check":
            print("HEADWATER",i,"causality and input checks",data.SIGN(info),flush=True)
            return
        p.mkdir(exist_ok=True)
        seal=save(p/"settings.json",info)
        for a in data.FITS:
            room(h)
            train_gate(i,a,p,v,course,seal)
    else:
        assert read(p/"settings.json")==info
        seal=digest(p/"settings.json")
        rev=phase=="replay"
        for a in data.TESTS[::-1]if rev else data.TESTS:
            room(h)
            examine(h,i,a,v,reader,spec,deck,seal,rev)
    assert stamp(reader)==info["bank"]


if __name__=="__main__":run(Path(sys.argv[1]).resolve(),int(sys.argv[2]),sys.argv[3])
