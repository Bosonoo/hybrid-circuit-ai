"""Split the learned weighted covariance into within and between visible spans."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from seesaw_cell import torch,H,FEATURE,passage,combine

CONDITIONS=("native","within","between","mean","sentence","shift")
COV_TOL=2.e-5
GAP_TOL=2.e-4


def spans(x,valid,mode):
    """Return one segment index per live site. Punctuation follows its word."""
    assert mode in ("within","sentence","shift")
    stop=38 if mode=="sentence"else 39
    mark=(x[:,:,36:stop].amax(-1)>0)&valid
    idx=torch.arange(x.size(1),device=x.device)
    final=valid.long().sum(1,True)-1
    edges=mark&(idx<final)
    if mode=="shift":
        edges=torch.nn.functional.pad(edges,(2,0))[:,:x.size(1)]&(idx<final)
    return edges.long().cumsum(1)-edges.long()


def decompose(h,v,w,labels):
    """No between term via subtraction. Both contributions have independent formulae."""
    assert h.shape==v.shape and w.shape==(*labels.shape,1) and w.shape[:2]==h.shape[:2]
    equal=labels[:,:,None]==labels[:,None,:]
    weighted=equal*w.transpose(1,2)
    size=weighted.sum(-1,True)
    mass=weighted/torch.where(size>0,size,torch.ones_like(size))
    x,y=mass@h,mass@v
    within=(w*(h-x)*(v-y)).sum(1)
    between=(w*(x-(w*h).sum(1,True))*(y-(w*v).sum(1,True))).sum(1)
    return within,between


def classify(net,obs):
    assert net.centred and net.style=="close"
    x,_,valid=obs
    z=net.local(x).tanh()*valid.unsqueeze(2)
    a,b=z.chunk(2,2)
    pair=passage(x,valid,net.steps,net.style)
    h=torch.cat((pair@a,pair.transpose(1,2)@b),2)
    rank=net.select(z).squeeze(-1).masked_fill(~valid,-1.e4)
    w=rank.softmax(1).unsqueeze(-1)
    v=z.roll(H//2,2)
    whole=combine(h,v,w,True)
    index={p:spans(x,valid,p)for p in ("within","sentence","shift")}
    terms={p:decompose(h,v,w,j) for p,j in index.items()}
    residual=max(float((whole-(u+r)).abs().max())for u,r in terms.values())
    assert residual<=COV_TOL
    mean=(w*z).sum(1)
    inside,outside=terms["within"]
    signal=dict(native=whole,within=inside,between=outside,mean=torch.zeros_like(whole),
                sentence=terms["sentence"][0],shift=terms["shift"][0])
    assert tuple(signal)==CONDITIONS
    relation=(w*net.kind(x[:,:,:FEATURE])).sum(1).log_softmax(-1)
    prob={}
    for key,q in signal.items():
        policy=net.intent(torch.cat((mean,4.*q),1)).log_softmax(-1)
        prob[key]=torch.cat((policy[:,:2],policy[:,2:]+relation),1)
    full,ordinary,_=net(obs)
    assert torch.equal(full,prob["native"])and torch.equal(rank,ordinary)
    assert torch.equal(net(obs,cut=True)[0],prob["mean"])
    # Changes in the log-odds of ordinary versus quiet are linear here.
    def gap(key):
        p=prob[key]
        return p[:,0]-p[:,1]
    err=(gap("native")-gap("within")-gap("between")+gap("mean")).abs()
    assert all(torch.isfinite(q).all()for q in prob.values())and err.max()<=GAP_TOL
    whole_words=(index["within"]==index["sentence"]).all(1)
    assert torch.equal(prob["within"][whole_words],prob["sentence"][whole_words])
    return prob,index,residual,float(err.max())
