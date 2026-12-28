"""BALLOTBOX. Training-only evidence spans, feature staging and losses."""
from pathlib import Path
import sys,re,time,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
import cuepostr_cases as c
from ballotbox_cell import views,torch,F
from cuepostr_fit import pin,fingerprint,PINS

BATCH=220
BLOCKS=64
TOTAL=BLOCKS*BATCH
WORDS=re.compile("[a-zA-Z]+")


def selected(sentence,role):
    """Practice only. Verify the intended phrase independently of the order of labels."""
    order,=[pair for pair in c.CUES if all(q+" "in sentence for q in pair)]
    operations=[]
    for r,forms in enumerate((c.WRITE,c.NEG,c.POINT)):
        for variant in forms:
            phrase=variant.strip()
            if phrase not in sentence:continue
            assert sentence.count(phrase)==1
            at=sentence.index(phrase)
            prefix=sentence[:at]
            allow,=[k==0 for k,u in enumerate(order)if prefix.endswith(u+" ")]
            first=len(WORDS.findall(prefix))
            last=first+len(WORDS.findall(phrase))
            operations.append((allow,r,first,last))
    assert len(operations)==2 and sum(t[0]for t in operations)==1
    _,wanted,b,e=next(v for v in operations if v[0])
    assert wanted==role and 0<=b<e<=52
    return b,e


def schedule(i):
    g=random.Random(283303+i*101)
    return [n for _ in range(10)for n in g.sample(range(BLOCKS),BLOCKS)]


def materials(i):
    lessons=c.lessons(i)["paired"]
    assert pin(lessons)==PINS[i-1][1]and len(lessons)==TOTAL
    spans=[selected(line,y)if j%22>=14 else(-1,-1)for j,(line,y)in enumerate(lessons)]
    return lessons,spans


@torch.no_grad()
def packets(s,net,i,watch):
    lessons,spans=materials(i)
    tags=dict(lessons=pin(lessons),spans=pin(spans),order=pin(schedule(i)))
    result=[]
    for k in range(0,TOTAL,BATCH):
        if not k%(8*BATCH):watch()
        examples=lessons[k:k+BATCH]
        x,_,valid=s.lines([u[0]for u in examples])
        pack,earlier=views(net,x,valid)
        if not k:
            logits,address=net(x,valid)
            assert torch.equal(logits,pack[-1])and torch.equal(address,earlier)
        y=torch.tensor([v[1]for v in examples])
        assert (y==-1).sum()==100 and (y+1).bincount().min()>0
        target=torch.zeros_like(valid)
        for t,(b,e)in enumerate(spans[k:k+BATCH]):
            if b>=0:target[t,b:e]=True
        assert int(target.any(1).sum())==80 and not (target&~valid).any()
        result.append((*pack,y,target))
    tags["features"]=pin([fingerprint(u)for u in result])
    return result,tags


def loss(net,data):
    *xs,y,labels=data
    logits,mass,delta=net(*xs)
    active=y.ge(0)
    w=F.pad(1./y[active].bincount().float(),(0,2))
    task=F.cross_entropy(logits[active],y[active],weight=w)
    retain=delta[~active].square().mean()
    target=labels.any(1)
    weight=mass[target]
    hit=weight.masked_fill(~labels[target],-1.e4)
    guide=(weight.logsumexp(1)-hit.logsumexp(1)).mean()
    amount=task+.1*retain+(.25 if net.arm=="guide"else 0.)*guide
    assert torch.isfinite(amount)
    return amount,(task,retain,guide)


def update(net,opt,data,j):
    opt.zero_grad(set_to_none=True)
    amount,parts=loss(net,data)
    amount.backward()
    norm=torch.nn.utils.clip_grad_norm_(net.parameters(),1.,foreach=False,error_if_nonfinite=True)
    if j<3:
        assert (bool(net.receive.weight.grad.abs().sum())==(j==2))
        assert bool(net.send.weight.grad[:5].abs().sum())
        assert bool(net.send.weight.grad[5].abs().sum())==(net.arm=="guide"or(net.arm=="focus"and j==2))
    opt.step()
    return dict(j=j,cost=float(amount.detach()),norm=float(norm),pieces=[float(u.detach())for u in parts])


@torch.no_grad()
def measure(net,batches):
    counts=torch.zeros(4,dtype=torch.long)
    for *x,y,_ in batches:
        prediction=net(*x)[0].argmax(1)
        counts+=torch.stack([((y==i)&(prediction!=i)).sum()for i in (2,0,1)]+[((y<0)&(prediction!=x[-1].argmax(1))).sum()])
    return counts.tolist()
