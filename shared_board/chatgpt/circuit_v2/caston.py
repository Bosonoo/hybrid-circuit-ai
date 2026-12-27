"""CASTON. Ideal contact geometry only. No user data, learner or model rollout."""
from pathlib import Path
import hashlib
import sys
import time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from tokenizers import Tokenizer
import caston_counts as t
from loom_cell import torch,Surface,Floor,ADDR,VALUE,COUNT,BITS

ALPHA="c195c05fc4e8e3008ec03a84c667368a20be9ebbe4385627f11608446ee903d8"


def make(home):
    p=home/"v2books/edition1/alphabet.json"
    assert p==p.resolve() and hashlib.sha256(p.read_bytes()).hexdigest()==ALPHA
    tok=Tokenizer.from_file(str(p))
    assert tok.get_vocab_size()==4088
    def ids(w):
        seq=tok.encode(w).ids
        assert tok.decode(seq)==w
        return tuple(x+8 for x in seq)
    surface=Surface(torch.zeros((4096,640)),ids,True)
    cell=Floor("joint",surface.book).eval().requires_grad_(False)
    vocab=[word for field in t.w.VOCAB for word in field]
    assert len(set(vocab))==len(vocab)
    words=torch.stack([surface.word(w)[32:]for w in vocab])
    assert words.shape==(len(vocab),VALUE)
    assert torch.unique(words[:,:ADDR],dim=0).shape[0]==len(vocab)
    check=cell.spell(words[:,ADDR:].reshape(-1,COUNT,BITS)).argmax(-1)
    targets=surface.desired(vocab)
    assert ((check==targets)|(targets<0)).all()
    return cell,surface


def score(cell,surface,M,key,second,gold):
    assert key.shape==(t.N,ADDR) and key.square().sum(1).eq(1).all()
    assert M.shape==(t.N,ADDR,VALUE) and M.abs().max()<=1
    _,tracks=cell.return_signal(M,key,M.new_zeros(t.N,4))
    logits=cell.spell(tracks[:,int(second)])
    assert torch.isfinite(logits).all()
    scores,ids=logits.topk(2,dim=-1)
    good=(scores[:,:,0]-scores[:,:,1])>1.e-6
    def exact(label):
        intended=surface.desired(label)
        assert (intended==3).sum().item()==t.N
        return (((intended==ids[:,:,0])&good)|(intended<0)).all(-1).int()
    return tuple(exact(x)for x in gold)


def readout(cell,surface,M,queries,labels,old):
    x,y,a=queries
    holder,place,other=labels
    first,=score(cell,surface,M,x,False,[holder])
    now,stale=score(cell,surface,M,x,True,[place,old])
    keep,=score(cell,surface,M,y,True,[other])
    direct,=score(cell,surface,M,a,False,[place])
    return (first+2*now+4*keep+8*direct).tolist(),stale.tolist()


def at_load(size,i,cell,surface,deck):
    n=t.N
    def word(field,k):
        return [row[field][k]for row in deck]
    def values(field,k):
        return torch.stack([surface.word(w)[32:]for w in word(field,k)])
    def key(val):
        return val[...,:ADDR]/(ADDR**.5)
    people,items,places=[torch.stack([values(g,k)for k in range(size)],1)for g in range(3)]
    K=key(torch.cat((items,people),1))
    V=torch.cat((people,places),1)
    P=torch.eye(2*size).expand(n,-1,-1)
    # P contains exact source-to-value matches supplied only in this diagnostic.
    M=cell.deposit(K,P,V).clamp(-1.,1.)
    assert torch.equal(M,(K.transpose(1,2)@V).clamp(-1.,1.))
    opposite=V.clone()
    opposite[:,0]=V[:,1]
    opposite[:,1]=V[:,0]
    swapped=cell.deposit(K,P,opposite).clamp(-1.,1.)
    assert not (M==swapped).flatten(1).all(1).any()
    x,y=key(items[:,0]),key(items[:,1])
    a0,a1=key(people[:,0]),key(people[:,1])
    old,other=word(2,0),word(2,1)
    def original(matrix):
        return readout(cell,surface,matrix,(x,y,a0),(word(0,0),old,other),old)[0]
    before=original(M)
    wrong=original(swapped)
    blank=original(torch.zeros_like(M))
    allrows=[]
    for change in t.KINDS:
        transfer=change=="transfer"
        target=values(0,1) if transfer else values(2,size)
        holder=word(0,int(transfer))
        place=word(2,1 if transfer else size)
        assert all(u!=v for u,v in zip(place,old))
        touch=(x if transfer else a0)[:,None,:]
        next_value=target[:,None,:]
        current=touch@M
        variants=dict(hold=M,add=(M+touch.transpose(1,2)@next_value).clamp(-1.,1.),
                      residual=(M+touch.transpose(1,2)@(next_value-current)).clamp(-1.,1.))
        rows=[dict(draw=i,people=size,change=change,j=j,before=before[j],wrong=wrong[j],
                   blank=blank[j]) for j in range(n)]
        for k in t.METHODS:
            flags,old_hits=readout(cell,surface,variants[k],(x,y,a1 if transfer else a0),
                                  (holder,place,other),old)
            for r,b,d in zip(rows,flags,old_hits):
                r[k]=b
                r[k+"_stale"]=d
        allrows.extend(rows)
    return allrows


@torch.no_grad()
def main():
    assert sys.flags.isolated and not sys.flags.optimize and len(sys.argv)==2
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    torch.manual_seed(7163821)
    begin=time.monotonic()
    cell,surface=make(Path(sys.argv[1]))
    hashes={k:hashlib.sha256(Path(__file__).with_name(k+".py").read_bytes().replace(
        b"\r\n",b"\n")).hexdigest()for k in ("caston","caston_counts","loom_cell","loom_world")}
    data=[]
    runs=[]
    for i in t.DRAWS:
        start=time.monotonic()
        deck=t.worlds(i)
        trial=[]
        for n in t.LOADS:
            trial.extend(at_load(n,i,cell,surface,deck))
            assert time.monotonic()-begin<3600
        data.extend(trial)
        runs.append(dict(draw=i,deck=t.signature(i),evidence=hashlib.sha256(t.dump(trial)).hexdigest(),
                         alphabet=ALPHA,library=str(torch.__version__),**hashes))
        print("numerical draw",i,"seconds",round(time.monotonic()-start,2),flush=True)
    out=t.summarize(data)
    t.export(dict(items=data,**out,runs=runs))
    t.verify()


if __name__=="__main__":
    main()
