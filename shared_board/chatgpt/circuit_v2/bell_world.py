"""Opaque trial labels live in the simulator. The actor sees ordinary RGB and body."""
from dataclasses import dataclass
import hashlib
import numpy as np
import torch
import bell
import world


ORIGIN=21590021
CLOCKS=("10ms","20ms","10jitter","20jitter")
CASES=("pair","only_a","only_b","neither","impostor")
BATCH=32
KIND=(world.COLD,world.LATER,world.RELOCATE,world.COLD,
      world.EMPTY,world.LATER,world.COLD,world.RELOCATE)*4
TAGS={world.COLD:"cold",world.LATER:"later",world.EMPTY:"empty",world.RELOCATE:"relocated"}
CUT=7


@dataclass
class Panel:
    scene: object
    interval: torch.Tensor
    ms: torch.Tensor
    onset: torch.Tensor
    brightness: torch.Tensor
    flashes: torch.Tensor


def deck(index,device="cpu",origin=ORIGIN):
    clock=CLOCKS[index]
    seed=origin+1009*index
    gen=np.random.default_rng(seed)
    gap=int(clock[:2])
    count=2400//gap
    elapsed=np.full((BATCH,1+count),gap,dtype=np.int64)
    elapsed[:,0]=20
    if clock.endswith("jitter"):
        span=3 if gap==10 else 13
        for i in range(BATCH):
            delta=gen.integers(-span,span+1,count//2)
            elapsed[i,1:]+=gen.permutation(np.r_[delta,-delta])
    ms=elapsed.cumsum(1)-20
    assert (ms[:,-1]==2400).all()
    first=gen.integers(1,6,BATCH)
    second=gen.integers(8,17,BATCH)
    starts=np.stack((first,second),1)
    flip=gen.permutation(BATCH)[:BATCH//2]
    starts[flip]=starts[flip,::-1]
    codes=np.asarray([z for z in range(3,239) if (210+6*z)%200])
    requests=gen.choice(codes,size=(BATCH,2))
    requests[::4,0]=gen.choice(codes[:20],size=BATCH//4)
    # Four pairs with nearly coincident deadlines expose a shared key limit.
    for j in range(1,BATCH,8):
        older=int(np.argmin(starts[j]))
        requests[j,older]=int(gen.choice(codes[65:180]))
        goal=ms[j,first[j]]+6*requests[j,older]-ms[j,second[j]]
        requests[j,1-older]=int(codes[np.argmin(np.abs(6*codes-goal))])
    flashes=(gen.random(elapsed.shape)<.055)
    make=lambda x:torch.as_tensor(x,device=device)
    scene=world.make(seed,KIND,device,"dev")
    return Panel(scene,make(elapsed),make(ms),make(starts),make(requests),make(flashes))


def proof(panel):
    digest=hashlib.sha256()
    for v in (*panel.scene,panel.interval,panel.ms,panel.onset,panel.brightness,panel.flashes):
        digest.update(v.detach().cpu().contiguous().numpy().tobytes())
    return digest.hexdigest()


def frame(panel,k,body,condition):
    index=torch.full_like(panel.scene.kind,k)
    obs=world.picture(panel.scene,index,body,stamp=False)
    screen=obs.pixels
    n=len(screen)
    if condition!="plain":
        assert condition in CASES
        showing=panel.onset==k
        if condition in ("only_b","neither"):
            showing[:,0]=False
        if condition in ("only_a","neither"):
            showing[:,1]=False
        lights=screen.new_zeros(n,3,4)
        if condition!="impostor":
            lights[:,1,0]=1.
        lights[:,0,1:3]=showing
        lights[:,2,1:3]=showing
        lights[:,1,1:3]=showing*panel.brightness.float()/255.
        lights[:,0,3]=panel.flashes[:,k]
        lights[:,2,3]=panel.flashes[:,k]
        strip=lights.repeat_interleave(bell.PATCH,2)
        screen[:,:,:bell.HEIGHT,bell.X:bell.X+strip.size(2)]=strip[:,:,None,:]
    # The actual opaque cursor is drawn last, including over any lamps.
    pos=body.cursor.round().long()
    offsets=torch.arange(9,device=screen.device)
    xy=pos[:,0:1]+128*pos[:,1:2]+offsets%3-1+128*(offsets//3-1)
    screen.flatten(2).scatter_(2,xy[:,None].expand(-1,3,-1),.98)
    return obs._replace(elapsed=panel.interval[:,k].float()*.001)


def labels(panel,i,condition):
    scene=panel.scene
    present=(condition in ("pair","only_a"),condition in ("pair","only_b"))
    when=[int(panel.ms[i,panel.onset[i,j]]) for j in (0,1)]
    duration=[210+6*int(x) for x in panel.brightness[i]]
    due=[a+b if v else None for a,b,v in zip(when,duration,present,strict=True)]
    kind=int(scene.kind[i])
    start=int(scene.switch[i] if kind==world.RELOCATE else scene.appear[i])
    return dict(i=i,kind=TAGS[kind],faint=bool(scene.low[i]),theme=int(scene.theme[i]),start=start,
        target=scene.target[i,int(kind==world.RELOCATE)].tolist(),initial=scene.start[i].tolist(),
        onset=when,duration=duration,due=due,flashes=int(panel.flashes[i].sum()),reverse=when[0]>when[1])
