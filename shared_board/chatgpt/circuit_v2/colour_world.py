"""Paired invented names and two simultaneously visible objects. Simulation only."""
import numpy as np
import torch

from interleave import transform
import surface as ui
import word_world as words


ORIGINS=(11010013,11030013)
ARMS=("base","absent","duplicate","erase","exchange","blank")


def names(origin,n):
    rng=np.random.default_rng(origin+6151)
    unique=set()
    order=[]
    while len(order)<2*n:
        w="".join(rng.choice(list("bcdfghklmnprstvwxz" if j%2==0 else "aeiou")) for j in range(6))
        if w not in unique:
            unique.add(w)
            order.append(w)
    return order[:n],order[n:]


def tile4(t):
    return torch.cat([t]*4)


def tile2(t):
    a,b=t.chunk(2)
    return torch.cat((a,a,b,b))


def pictures(pad,origin,n):
    a,b=names(origin,n)
    rng=np.random.default_rng(origin+331)
    selected=rng.integers(2,size=n)
    query=[(u,v)[k] for u,v,k in zip(a,b,selected)]
    prompt=["Point at "+q+"." for q in query]+["Click "+q+"." for q in query]
    word1=[q+"." for q in a]
    word2=[q+"." for q in b]
    cards=[transform(words.sheet(pad,line,origin+1009*j),tile4)
           for j,line in enumerate((word1,word2))]
    cards.append(transform(words.sheet(pad,prompt,origin+2018),tile2))
    all_text=[word1*4,word2*4,prompt[:n]*2+prompt[n:]*2]
    sign=torch.tensor(rng.choice((-1.,1.),size=n),device=pad.device,dtype=torch.float32)
    first=torch.cat((sign,-sign,sign,-sign))
    ask=torch.tensor(1.-2.*selected,device=pad.device,dtype=torch.float32)
    desired=first*tile4(ask)
    return cards,all_text,first,desired


def layout(origin,n,desired,arm):
    base=ui.make(origin+28277,[(ui.SINGLE,ui.NORMAL)]*n,"cpu","dev")
    rng=np.random.default_rng(origin+8551)
    first=torch.tensor(rng.choice((-1.,1.),size=n),dtype=torch.float32)
    axis=tile4(first)
    intended=desired.cpu()
    task=transform(base,tile4)
    count=len(task.role)
    screen=task.screen
    appearance=screen.light[:,0].clone()
    # Render square colours in the toy canvas. No object
    # mask, colour, role or centre tensor enters the observation type.
    contrasts=rng.integers(70,141,size=n)
    faint=rng.integers(14,26,size=n)
    for i in range(count):
        width=int(screen.width[i])
        tone=50 if screen.theme[i] else 205
        magnitude=int((faint if screen.low[i] else contrasts)[i%n])
        middle=50 if screen.theme[i] else 205
        for k in (0,1):
            sign=int(axis[i])*(1-2*k)
            if arm=="absent" and sign==int(intended[i]):
                continue
            if arm=="duplicate":
                sign=int(intended[i])
            x,y=(screen.target[i,k]-.5*(width-1)).round().long().tolist()
            red=tone+(magnitude if sign>0 else 0)
            blue=tone+(magnitude if sign<0 else 0)
            if not screen.theme[i]:
                red-=magnitude
                blue-=magnitude
            value=appearance.new_tensor([red,middle,blue])[:,None,None]
            appearance[i,:,y:y+width,x:x+width]=value
    screen.light[:,1]=appearance
    screen.light[:,2]=appearance
    targets=torch.where((axis==intended)[:,None,None],screen.target,screen.target.flip(1))
    screen=screen._replace(target=targets)
    role=torch.arange(2).repeat_interleave(count//2)
    cond=torch.full_like(role,ui.PREVIEW if arm in ("absent","duplicate") else ui.NORMAL)
    cue=.5+.31*(2.*words.stripes("cpu")-1.)
    signal=torch.stack((cue,torch.full_like(cue,.5)))[None].expand(count,-1,-1,-1).clone()
    task=task._replace(screen=screen,role=role,condition=cond,cue=signal)
    if arm not in ("absent","duplicate"):
        assert torch.equal(screen.light,screen.light.roll(n,0))
        assert torch.equal(targets,targets.roll(n,0).flip(1))
    return transform(task,lambda x:x.to(desired.device))


def teach(body,sign):
    import contract as io
    panel=body.cursor.new_full((len(sign),3,128,128),.5)
    panel[:,0,:8,:8]=.5+.25*sign[:,None,None]
    panel[:,2,:8,:8]=.5-.25*sign[:,None,None]
    panel[:,1,:8,:8]=.05+.90*(torch.arange(8,device=sign.device)[:,None]%2)
    x,y=body.cursor.round().long().unbind(1)
    i=torch.arange(9,device=x.device)
    index=x[:,None]+128*y[:,None]+(i%3-1)+128*(i//3-1)
    panel.flatten(2).scatter_(2,index[:,None].expand(-1,3,-1),.98)
    return io.Observation(panel,body.cursor,body.displacement,body.buttons,body.keys,
           torch.full_like(sign,.02),torch.zeros_like(sign),torch.ones_like(sign,dtype=torch.bool))
