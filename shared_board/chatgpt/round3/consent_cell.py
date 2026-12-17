"""R3STAMPR. Learn local permission currents relative to an active lesson.

All intervention effects and the utterance generator stay outside inference.
The deployed rule receives the same lexical and visual voltages as R3STAMP.
"""
from pathlib import Path
import sys
import time
import torch
from torch.nn import functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from consent_world import CODE,exercise,STRENGTH,SENTINEL,WORDS,PAIRED
from focus_cell import Focus,trained,acquire,checksum,OUT,HOME,load
from mep_model import packed,SIGNALS
from mep_fit import store,signature
from stamp_cell import Companion as Initial,Learning,TAGS

OFFSETS=(-1,-2,-3,1,2,3)


def prepare(tag):
    q=tag[0]+"D"+tag[-1]
    net=trained(q,model=Scoped)
    code,level,_=acquire(q)
    net.connect(code,level,"full")
    parent=load(OUT/"R3FOCUS"/(q+"_test.json"))
    assert checksum(net)==parent["model"]
    del net.future
    return net,parent["model"]


class Scoped(Focus):
    def currents(self,q,memory,flat=False):
        x,g=self.lexical(q.literal)
        y,h=self.lexical(memory[:,:,:SIGNALS])
        # Where does this instruction touch a stored lesson? No teacher
        # marks the position. The same comparator sees rival spellings.
        matches=x[:,:,:,None,None]==y[:,None,None,:,:]
        response=torch.where(matches,h[:,None,None,:,:],0.).amax(-1)
        context=(q.icon @ memory[:,:,SIGNALS:SIGNALS+64].transpose(-1,-2)).clamp(0.,1.)
        current=(response*context[:,:,None].pow(8)).amax(-1)*g
        ix=self.order[None,None,:]-current.argmax(-1,keepdim=True)
        i=torch.searchsorted(self.terms,x)
        known=self.terms[i]==x
        missing=(~known&x.ne(0)&current.lt(.4)).any(-1)
        # Unknown words have no learned coefficients. A novel verb can
        # still establish a strong connection to a demonstrated row.
        basis=F.one_hot(i,len(self.terms)).float()[...,:-1]*known[...,None]
        zones=[torch.ones_like(ix)]
        if not flat:
            zones.extend([ix<0,ix>0,*(ix==t for t in OFFSETS)])
        currents=(torch.stack(zones,-2).float() @ basis).flatten(-2)
        return F.pad(currents,(1,0),value=1.),missing

    def decide(self,q,memory,method="full",variant=None):
        a=super().answer(q,memory)
        if method=="old":
            return a
        x,missing=self.currents(q,memory,method=="flat")
        weight=self.permission if variant is None else variant
        delta=x @ weight
        # Compete with inaction. Unless in the explicit ablation, an
        # unmatched novel word is an additional conservative veto.
        live=(delta>0)&(~missing if method!="free" else True)
        idle=F.pad(torch.zeros_like(delta)[...,None],(0,2),value=-1.e4)
        return a._replace(logits=torch.where(live[...,None],a.logits,idle))

    def answer(self,q,memory):
        return self.decide(q,memory)


def expose(net,w):
    # Admissions during practice depend only on the actual held change.
    # The response has no route back to these lesson contacts.
    mem=net.initial(len(w.text))
    for t in range(8):
        p=net.describe(w.text[:,t:t+1],w.frames[:,t:t+1])
        candidate=torch.cat((net.row(p),mem[:,:-1]),1)
        mem=torch.where(p.write[...,None],candidate,mem)
    return mem


def ridge(x,y):
    x=x.double()
    a=x.T @ x+STRENGTH*torch.eye(x.shape[1],dtype=x.dtype)
    return torch.linalg.solve(a,x.T @ y.double()).float()


def install(net,terms,permission):
    net.register_buffer("terms",terms)
    net.register_buffer("permission",permission)
    return net


@torch.inference_mode()
def fit(tag):
    started=time.time()
    seed=int(tag[-1])
    net,parent=prepare(tag)
    w,text,label,proof=exercise(seed)
    k=packed(text)
    terms=torch.cat((k[k!=0].unique(),torch.tensor([SENTINEL])))
    net.register_buffer("terms",terms)
    inputs,flat=[],[]
    for i in range(0,PAIRED,128):
        j=slice(i,i+128)
        mem=expose(net,w.take(torch.arange(i,i+128)))
        frame=w.frames[j,8:9].repeat_interleave(2,0)
        q=net.describe(text[2*i:2*(i+128),None],frame)
        memory=mem.repeat_interleave(2,0)
        x,missing=net.currents(q,memory)
        assert not missing.any()
        inputs.append(x[:,0])
        flat.append(net.currents(q,memory,True)[0][:,0])
    x,b=torch.cat(inputs),torch.cat(flat)
    order=torch.randperm(len(label),generator=torch.Generator().manual_seed(572581+seed))
    v=ridge(x,label)
    control=ridge(b,label)
    shuffle=ridge(x,label[order])
    baseline=signature(terms,x,b,label,order)
    net.register_buffer("permission",v)
    meta=dict(tag=tag,parent=parent,model=checksum(net),input=proof,design=baseline,
              pairs=PAIRED,parameters=v.numel(),vocabulary=len(terms)-1,
              agreement=int(((x@v>0)==(label>0)).sum()),null=signature(control,shuffle),
              seconds=time.time()-started)
    target=HOME/CODE
    target.mkdir(exist_ok=True,parents=True)
    torch.save(dict(terms=terms,permission=v,flat=control,shuffle=shuffle),target/(tag+".pt"))
    store(OUT/CODE/(tag+"_fit.json"),meta)
    print(tag,meta["parameters"],meta["agreement"],round(meta["seconds"],2),flush=True)


def contacts(tag):
    data=torch.load(HOME/CODE/(tag+".pt"),map_location="cpu",weights_only=True)
    doc=load(OUT/CODE/(tag+"_fit.json"))
    assert doc["tag"]==tag and signature(data["flat"],data["shuffle"])==doc["null"]
    return data,doc


class Guarded(Learning):
    def __init__(self,tag,*args):
        super().__init__(tag,*args)
        # Replace the previous editor block. Only the primary vector is
        # loaded in the running circuit. Controls are for off-line probes.
        data,doc=contacts(tag)
        net,parent=prepare(tag)
        assert parent==self.fingerprint==doc["parent"]
        install(net,data["terms"],data["permission"])
        self.fingerprint=checksum(net)
        assert self.fingerprint==doc["model"]
        self.plate.effects=net.to(self.dev)


class Companion(Initial):
    core=Guarded
    series=CODE


if __name__=="__main__":
    torch.set_num_threads(1)
    for tag in TAGS:
        fit(tag)
