"""BALLOTBOX. No checkpoint or learned outcome required."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import ballotbox_cell as cell
from ballotbox_cell import Receiver,Vote,torch,ARMS,threader_cell
import ballotbox_teach as teacher
import cuepostr_fit as parent


def identical(x,y):
    if torch.is_tensor(x):return torch.equal(x,y)
    return all(identical(a,b)for a,b in zip(x,y,strict=True))


def test_reversals():
    import itertools
    c=teacher.c
    for cue in c.CUES:
        for a,b in itertools.permutations((0,1,2),2):
            words=(c.WRITE[0],c.NEG[2].strip(),c.POINT[1])
            for v in c.VARIANTS:
                for first in (False,True):
                    samples=c.pair("The gate opened.",(words[a],words[b]),(a,b),cue,first,v)
                    assert sorted(y for _,y in samples)==sorted((a,b))
                    for s,role in samples:
                        m,n=teacher.selected(s,role)
                        parts=teacher.WORDS.findall(s)
                        assert parts[m:n]==teacher.WORDS.findall(words[role])


def test_learning():
    torch.manual_seed(28102066)
    n,t=15,13
    base=threader_cell.Gate("rc").eval().requires_grad_(False)
    with torch.no_grad():
        for layer in (base.command,base.pointer):
            layer.weight.normal_(std=.35)
            layer.bias.normal_(std=.15)
    x=torch.randn(n,t,39)
    keep=torch.arange(t)[None,:]<torch.randint(4,t+1,(n,1))
    seen=(x,None,keep)
    a,p,q=(torch.randn(n,w,64)if w>1 else torch.randn(n,64)for w in (t,1,1))
    args=(seen,a,p,q)
    original=base.current(*args)
    v,sites=cell.views(base,x,keep)
    assert identical((v[-1],sites),base(x,keep))
    category=torch.arange(n)%4-1
    spans=torch.zeros_like(keep)
    spans[1:4,:2]=True
    block=(*v,category,spans)
    for arm in ARMS:
        add=Vote(arm)
        next_layer=Receiver(base,add)
        assert identical(original,next_layer.current(*args))
        opt=torch.optim.Adam(add.parameters(),lr=.02,foreach=False)
        for j in (1,2):teacher.update(add,opt,block,j)
        changed=next_layer.current(*args)
        assert not identical(original,changed)
        assert torch.equal(changed[-1][1],original[-1][1])
        # Marked and unmarked targets cannot change the model's answer.
        before=next_layer(x,keep)
        teacher.loss(add,(*v,category,spans.roll(1,1)))
        assert identical(next_layer(x,keep),before)
        flat=Receiver(base,add,True)
        assert identical(before,flat(x,keep))==(arm in ("end","mean"))
        states,final,valid,prior=v
        perturbed=states.masked_fill(~valid[:,:,None],33.)
        assert torch.equal(add(perturbed,final,valid,prior)[0],before[0])
        assert torch.isfinite(before[0]).all()


if __name__=="__main__":
    parent.fit.setup()
    test_reversals()
    test_learning()
    assert teacher.c.audit()==parent.DECK
    for i in (1,2,3):
        a,b=teacher.materials(i)
        assert len(b)==len(a)==14080 and sum(l>=0 for l,u in b)==5120
        assert sorted(teacher.schedule(i))==[k for k in range(64)for _ in range(10)]
        print("BALLOTBOX labels",i,teacher.pin(b),flush=True)
    print("neutral, two gradients, flat intervention and padding passed")
