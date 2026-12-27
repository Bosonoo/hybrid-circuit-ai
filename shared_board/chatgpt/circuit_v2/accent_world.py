"""ACCENT. Independent stimuli, teacher and horizontal mouse simulator."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import torch
from torch.nn import functional as F
import kinship_cases as kin

SENSE=26
TIME=SENSE+8
WIDTH=59
ARMS=("text","envelope","speech","shuffle")
VIEWS=("silent","heard","other","only","otheronly")
BATCH=64
N=2400
POSITIONS=torch.tensor([0,3,6,10,13,16,20,23])
FRAMES=(POSITIONS[:,None]+torch.arange(3)).flatten()
WORDS=torch.eye(24)
LABELS=torch.eye(9)


class Lessons:
    def __init__(self,seed):
        _,edges,tools=kin.plan(seed)
        self.seed=seed
        self.pairs=torch.tensor(edges[1]+edges[3])
        self.fresh=torch.tensor(edges[4])
        self.seen=torch.tensor(edges[3])
        self.items=torch.tensor(tools)
        assert not set(map(tuple,self.fresh.tolist()))&set(map(tuple,self.pairs.tolist()))

    @staticmethod
    def scenes(pair,item,order,swap,effect,layout,wait):
        # The independent examiner alone produces the action target.
        flip=lambda a,m:torch.where(m[:,None].bool(),a.flip(-1),a)
        people=flip(pair,order)
        offered=flip(item,swap)
        pads=flip(pair,layout)
        job=item.gather(1,effect[:,None])[:,0]//3
        ask=torch.where(wait,21,18+job)
        line=torch.stack((people[:,0],ask.new_full(ask.shape,22),9+offered[:,0],
                          people[:,1],ask.new_full(ask.shape,22),9+offered[:,1],
                          ask.new_full(ask.shape,23),ask),1)
        where=(offered[:,0]//3!=job).long()
        owner=people.gather(1,where[:,None])[:,0]
        goal=torch.where(wait,0,torch.where(owner==pads[:,0],-1,1))
        return line,pads,goal

    def batch(self,step):
        rnd=torch.Generator().manual_seed(355133+103103*self.seed+step)
        draw=lambda n:torch.randint(n,(BATCH,),generator=rnd)
        scene=self.scenes(self.pairs[draw(18)],self.items[draw(27)],draw(2),
                          draw(2),draw(2),draw(2),draw(6)==0)
        return (*scene,draw(2).float())

    def exam(self,name):
        assert name in ("old","new")
        teams=self.fresh if name=="new"else self.seen
        p,t,u,v,a,b=torch.cartesian_prod(torch.arange(9),torch.arange(27),
                         torch.arange(2),torch.arange(2),torch.arange(3),torch.arange(2)).T
        return self.scenes(teams[p],self.items[t],u,v,a%2,b,a==2)


def observe(line,pads,bank,arm,view,mask=None):
    """The only observation pathway. No desired hand movement or result here."""
    assert arm in ARMS and (view in VIEWS or view=="train")
    n=len(pads)
    x=torch.zeros(n,TIME,WIDTH)
    if view not in ("only","otheronly"):
        x[:,POSITIONS,:24]=WORDS[line]
    x[:,SENSE:,24:42]=LABELS[pads].reshape(n,1,18)
    x[:,SENSE:,58]=1.
    if view=="silent" or (view=="train" and arm=="text"):
        return x
    spoken=bank[int(view in ("other","otheronly")),line].reshape(n,-1,16)
    if view=="train":
        if arm=="shuffle":spoken=spoken.roll(1,0)
        if arm=="envelope":spoken=spoken.mean(2,keepdim=True).expand_as(spoken)
        spoken=spoken*mask[:,None,None]
    x[:,FRAMES,42:58]=spoken
    return x


def teach(z,side):
    active=side.ne(0)
    ticks=torch.arange(TIME)
    go=active[:,None]&((ticks>=SENSE)&(ticks<SENSE+4))
    down=active[:,None]&(ticks==SENSE+5)
    choice=side.gt(0).long()[:,None].expand_as(go)
    op=F.binary_cross_entropy_with_logits
    move=op(z[:,:,2],go.float(),pos_weight=z.new_tensor(4.))
    button=op(z[:,:,3],down.float(),pos_weight=z.new_tensor(28.))
    turn=F.cross_entropy(z[go][:,:2],choice[go]) if go.any() else z.new_zeros(())
    return move+button+turn


def execute(z):
    assert z.shape[1:]==(TIME,4) and torch.isfinite(z).all()
    diff=z[:,:,1]-z[:,:,0]
    move=(diff.sign().long()*(diff.abs()>1.e-6)*(z[:,:,2]>0))
    level=z[:,:,3].sigmoid()
    held=torch.zeros(len(z),dtype=torch.bool)
    states=[]
    for row in level.T:
        held=(row>=.65)|(held&(row>.35))
        states.append(held)
    contact=torch.stack(states,1)
    return move,contact


def judge(z,side):
    dx,down=execute(z)
    x=dx.cumsum(1)
    target=4*side[:,None]
    prior=F.pad(down[:,:-1],(1,0))
    press=down&~prior
    release=~down&prior
    early=(dx[:,:SENSE].ne(0)|down[:,:SENSE]).any(1)
    anymove=dx.ne(0).any(1)
    stuck=down[:,-1]
    anypress=down.any(1)
    arrival=(x==target).any(1)
    touched=(press&(x==target)).any(1)
    correct=press.sum(1).eq(1)&touched
    settled=(x[:,-2:]==target).all(1)
    no_drag=~((prior|down)&(dx.ne(0)|(x!=target))).any(1)
    complete=correct&no_drag&settled&~early&~stuck&release.sum(1).eq(1)
    positive=side.ne(0)
    quiet=~(anymove|anypress)
    ok=torch.where(positive,complete,quiet)
    steps=dx[:,SENSE:]
    first=steps.gather(1,steps.ne(0).long().argmax(1)[:,None])[:,0]
    facing=(first==side)&positive
    bad=(press&x.ne(target)).any(1)
    # Only numeric correctness bits leave this private evaluation.
    fields=(ok,positive,early,stuck,anymove,anypress,arrival&positive,touched&positive,
            settled&positive,facing,bad,release.any(1))
    return sum(v.long()<<j for j,v in enumerate(fields))


def fixtures(bank):
    for i in (1,2,3):
        data=Lessons(i)
        for name in ("new","old"):
            line,pads,side=data.exam(name)
            assert len(line)==5832 and torch.bincount(side+1).tolist()==[1944]*3
            assert torch.equal(pads[::2],pads[1::2].flip(1))
            assert torch.equal(side[::2],-side[1::2])
            assert torch.equal(line[::2],line[1::2])
            # Reconfirm the teacher from the words on each side only.
            for text,buttons,g in zip(line.tolist(),pads.tolist(),side.tolist()):
                right=[p for p,t in ((text[0],text[2]),(text[3],text[5])) if (t-9)//3==text[-1]-18]
                assert g==(0 if not right else 2*buttons.index(right[0])-1)
    a,b,g,m=data.batch(90)
    for arm in ARMS:
        silent=observe(a,b,bank,arm,"silent")
        x=observe(a,b,bank,arm,"train",m)
        assert torch.equal(x[:,:,:42],silent[:,:,:42])
        assert torch.equal(x[:,:,58],silent[:,:,58])
        assert x[:,SENSE:,42:58].abs().sum()==0
        if arm=="text":assert torch.equal(silent,x)
        assert not x[:,[9,19]].count_nonzero()
        y=observe(a,b.flip(1),bank,arm,"train",m)
        assert torch.equal(x[:,:SENSE],y[:,:SENSE])
    s=torch.tensor([1,-1,0])
    z=torch.full((3,TIME,4),-8.)
    z[0,SENSE:SENSE+4,1:3]=8
    z[1,SENSE:SENSE+4,0:3:2]=8
    z[:2,SENSE+5,3]=8
    assert (judge(z,s)&1).all()
    assert (judge(z,-s)&1).sum()==1
    for tick in (0,SENSE+1,TIME-1):
        wrong=z.clone()
        wrong[:,tick,3]=8
        assert not (judge(wrong,s)&1).any()
    print("ACCENT balanced goals, pad swaps, input isolation, premature contact, drag and release checked")
