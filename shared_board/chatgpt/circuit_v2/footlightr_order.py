"""FOOTLIGHTR. Preserve the original arithmetic order. Estimate three mixtures on practice only. Examiner chooses one.

Nothing in the question class labels goes to the writer or to KNOTWORK.
This is a privileged diagnostic for a future learned selection mechanism.
"""
from pathlib import Path
import sys
import os
from hashlib import sha256
import torch
from torch.nn import functional as F
sys.path.insert(0,str(Path(__file__).resolve().parent))
import footlight_run as r
from footlight_run import read,digest,stamp,save,old,cell,signature

ARMS=("recent","uniform","pool")
SEED=356912
BATCH,STEPS,RATE=36,180,.1


def lessons(practice,words):
    output=[]
    for before,current,other,gold in practice:
        t,phrase,lead=next((n,q,row[0])for row in r.REQUEST for n,q in enumerate(row[1:])
                          if before.endswith(q))
        text=before[:-len(phrase)]+lead
        assert text.endswith(lead)and gold in words
        output.append((text,t,words.index(gold)))
    reserved={q for k in r.PANELS for _,q,_ in r.situations(k)}
    assert not {q for q,*_ in output}&reserved
    return output


@torch.no_grad()
def drives(net,rows,words):
    items=[]
    for j in range(0,len(rows),48):
        seq=[s for s,*_ in rows[j:j+48]]
        x,_=r.contacts(seq,words)
        state=net.hear(x)
        seen=state[:,0]
        m=seen[:,:,None]*seen[:,None]if net.pooled else state[:,1:]
        m=m-torch.diag_embed(m.diagonal(dim1=1,dim2=2))
        first=torch.bmm(m,net.drive.tanh().expand(len(m),-1,-1)).tanh()
        next_=torch.bmm(m,first*net.relay.tanh()).tanh()
        z=torch.cat((first,next_),2)
        probe=torch.linspace(-1,1,16).softmax(0).expand(len(seq),-1)
        chosen=(z*probe[:,None]).sum(-1)
        observed=9.*(chosen+torch.mm(chosen,net.mix))
        torch.testing.assert_close(observed,r.retrieval(net,state,probe),rtol=2.e-5,atol=1.e-5)
        items.append(z)
    return torch.cat(items)


def array(t):
    return sha256(t.detach().contiguous().numpy().tobytes()).hexdigest()


def fit(features,labels,truth,i,false,net):
    g=torch.Generator().manual_seed(SEED+i)
    alt=torch.Generator().manual_seed(SEED*3+i)
    weight=torch.nn.Parameter(torch.zeros(3,16))
    opt=torch.optim.Adam([weight],lr=RATE)
    log=[]
    for epoch in range(3):
        order=torch.randperm(len(features),generator=g)
        keys=labels[torch.randperm(len(features),generator=alt)]if false else labels
        for index in order.split(BATCH):
            opt.zero_grad(set_to_none=True)
            scores=weight.softmax(1)[keys[index]]
            selected=(features[index]*scores[:,None]).sum(-1)
            vote=9.*(selected+torch.mm(selected,net.mix))
            loss=F.cross_entropy(vote,truth[index])
            loss.backward()
            norm=torch.nn.utils.clip_grad_norm_([weight],1.,error_if_nonfinite=True)
            opt.step()
            with torch.no_grad():
                log.append(dict(step=len(log)+1,loss=float(loss),norm=float(norm),
                   same=int(keys[index].eq(labels[index]).sum()),order=array(index),
                   active=array(keys[index]),hits=int(vote.argmax(1).eq(truth[index]).sum())))
    assert len(log)==STEPS and log[0]["norm"]>0.
    return weight.detach().softmax(1),log


def config():
    return dict(**r.signatures(),footlightr_order=digest(Path(__file__)),
                footlightr_run=digest(Path(__file__).with_name("footlightr_run.py")))


def work(h,i,mode):
    assert sys.flags.isolated and not sys.flags.optimize and i in (1,2,3)
    assert mode in ("fit","replay")
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    parent=h/("v2footlight"+str(i))
    small=h/("v2knotwork"+str(i))
    root=h/("v2footlightrorder"+str(i))
    proof=read(parent/"settings.json")
    assert proof["files"]==r.signatures() and proof["source"]==digest(small/"settings.json")
    assert read(parent/"restart.json")==dict(settings=digest(parent/"settings.json"),
               result=digest(parent/"result.json"))
    before=read(parent/"result.json")
    course,words,pieces=old.contacts(h,i)
    assert signature(course)==read(small/"settings.json")["training"]
    L=cell.Letters(torch.from_numpy(pieces))
    rows=lessons(course,words)
    labels=torch.tensor([t for _,t,_ in rows])
    truth=torch.tensor([t for _,_,t in rows])
    root.mkdir(exist_ok=True)
    cfg=dict(seed=i,rng=SEED+i,files=config(),before=digest(parent/"restart.json"),
       lesson=signature(rows),practice=len(rows),cases=proof["held"],torch=str(torch.__version__),
       lr=RATE,batch=BATCH,steps=STEPS,numeric=48,distinct=len(set(s for s,t,y in rows)))
    setup=save(root/"settings.json",cfg)
    records={}
    for name in ARMS if mode=="fit"else reversed(ARMS):
        net=cell.make(i,name,len(words))
        path=small/(name+".npz")
        assert read(small/(name+".json"))["model"]==digest(path)
        r.prior.restore(path,net)
        net.eval().requires_grad_(False)
        ref=before["arms"][name]
        assert stamp(net)==ref["learned"]
        x=drives(net,rows,words)
        for arm in ("aligned","scramble"):
            q,steps=fit(x,labels,truth,i,arm=="scramble",net)
            results={}
            for k in r.PANELS:
                pairs=[(s,text) for s,text,y in r.situations(k)]
                out=r.panel(net,words,L,q,pairs)
                for check in ("plain","append","replace"):
                    assert out[check]==ref["panels"][k][check]
                results[k]={key:out[key]for key in ("probe","one","cyclic","all","exchange")}
            key=name+"_"+arm
            assert stamp(net)==ref["learned"]
            records[key]=dict(model=stamp(net),drives=array(x),steps=steps,
              query=q.tolist(),panels=results)
            print(i,mode,key,array(q)[:16],flush=True)
    value=dict(settings=setup,arms=records)
    if mode=="replay":assert value==read(root/"result.json")
    result=save(root/"result.json",value)
    if mode=="replay":save(root/"restart.json",dict(result=result,settings=setup))


if __name__=="__main__":
    home=Path(sys.argv[1]).resolve()
    assert home==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    for i in map(int,sys.argv[3:]):work(home,i,sys.argv[2])
