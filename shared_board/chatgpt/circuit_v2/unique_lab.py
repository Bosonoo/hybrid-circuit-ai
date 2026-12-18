"""Offline optical training and held stimuli, with a reduced-feature control."""
import torch

from unique_light import field,moments


ORIGINS=(16011703,16031711,16051713)
L2=.0001


def examples(seed,mode,n=4096):
    assert n%4==0
    origin=ORIGINS[mode]+seed
    g=torch.Generator().manual_seed(origin)
    def rand(*shape):
        return torch.rand(*shape,generator=g)
    count=torch.tensor([0,1,1,2]).repeat(n//4)[torch.randperm(n,generator=g)]
    radius=(2+2*(rand(n)>.5)).float() if mode==2 else torch.full((n,),3.)
    # Centres stay at least 12 pixels apart. No centroid or true
    # count reaches the measured optical transform at inference.
    x0=(15.+rand(n)*39.).round()
    d=(12.+rand(n)*(69.-x0-12.)).round()
    y0=(5.+5.*rand(n)).round()
    angle=(rand(n)-.5)*.27
    x1=x0+d
    y1=(y0+angle.tan()*d).clamp(4.,11.).round()
    who=rand(n)<.5
    px=torch.where(who,x0,x1)
    py=torch.where(who,y0,y1)
    hand=torch.stack((10.+64.*rand(n),16.*rand(n)),1)
    overlap=torch.stack((px,py),1)+5.*(rand(n,2)-.5)
    cursor=torch.where(rand(n,1)<.5,overlap,hand)
    colour=rand(n,3)
    decoy=(colour+.31+.38*rand(n,3))%1.
    other=(colour+.23+.54*rand(n,3))%1.
    goal=(colour+.03*(rand(n,3)-.5)).clamp(0.,1.)
    x=torch.arange(10,74)[None,None,:]
    y=torch.arange(16)[None,:,None]
    def square(a,b):
        return torch.maximum((x-a[:,None,None]).abs(),(y-b[:,None,None]).abs())<=radius[:,None,None]
    one=square(x0,y0)
    two=square(x1,y1)
    active=(one&(count>0)[:,None,None])|(two&(count==2)[:,None,None])
    wrong=torch.where(one[:,None],decoy[:,:,None,None],other[:,:,None,None])
    raw=torch.where(active[:,None],colour[:,:,None,None],wrong)
    z=moments(field(raw,goal),cursor)
    return origin,z.double(),count


def solve(x,k):
    y=(k==1).double()[:,None]
    w=torch.zeros(x.shape[1],1,dtype=torch.double)
    eye=torch.eye(len(w),dtype=w.dtype)
    for _ in range(24):
        p=(x @ w).sigmoid()
        grad=x.T @ (p-y)+L2*w
        h=x.T @ (p*(1.-p)*x)+L2*eye
        w-=torch.linalg.solve(h,grad)
    return w.float()


def check(dataset,w):
    origin,x,k=dataset
    power=(x[:,:len(w)].float() @ w).sigmoid().flatten()
    result=power>=.5
    correct=result==(k==1)
    return dict(origin=origin,n=len(k),right=int(correct.sum()),single=int(result[k==1].sum()),
            blank=int(result[k==0].sum()),double=int(result[k==2].sum()),
            minimum=float(power[k==1].min()),maximum=float(power[k!=1].max()),
            pass_light=bool(not result[k!=1].any() and correct.double().mean()>=.95))


def train(seed):
    d=examples(seed,0)
    w=solve(d[1],d[2])
    cc=solve(d[1][:,:2],d[2])
    outcomes=[]
    for mode,data in enumerate((d,examples(seed,1),examples(seed,2))):
        a,b=check(data,w),check(data,cc)
        outcomes.append(dict(split=mode,full=a,no_spread=b))
    ok=all(q["full"]["right"]==4096 if j<2 else q["full"]["pass_light"] for j,q in enumerate(outcomes))
    return w,cc,outcomes,ok
