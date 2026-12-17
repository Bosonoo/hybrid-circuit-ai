"""A four-well simulated palette and visual conversation stimuli. Examiner only."""
import numpy as np
import torch
import hue_world as lines
from interleave import transform
import surface as ui
from visits import COLOURS
from word_world import stripes

TRAIN=12250117
ORIGINS=(12210113,12230119)
SWATCH=np.array([(207,38,37),(30,68,209),(37,169,83),(241,216,27),(236,129,35),
                 (132,51,180),(238,128,172),(119,64,24),(14,14,14),(224,224,224)],np.uint8)
assert COLOURS=="red blue green yellow orange purple pink brown black white".split()
DELTA=(1,4,9)


def example(code):
    # A training-only optical label, measured on an unoccluded sample.
    tile=np.broadcast_to(SWATCH[code],(7,7,3))
    return tile.mean((0,1))/255.


def train(seed):
    rng=np.random.default_rng(TRAIN+seed)
    pairs=[(i,(i+k)%10) for i in range(10) for k in (2,3,5,6,7,8)]
    samples=[pairs[i] for i in rng.permutation(128)%len(pairs)]
    first,second=map(list,zip(*samples))
    return first,second


def deck(origin,n):
    assert n%10==0
    rng=np.random.default_rng(origin+101)
    first=rng.permutation(n)%10
    # Held ordered corrections. Permute changes across blocks of ten to
    # avoid any relation between position and the desired colour.
    order=rng.permutation(10)
    groups=np.stack([rng.permutation(10) for _ in range(n//10)])
    first=(groups+order[0]).flatten()%10
    index=(rng.permutation(n//10)+origin)%3
    delta=np.array(DELTA)[index[:,None]]
    other=np.array(DELTA)[((index+1)%3)[:,None]]
    absent=np.array(DELTA)[((index+2)%3)[:,None]]
    a,b,c=[(first+z.repeat(10).flatten())%10 for z in (delta,other,absent)]
    valid=np.stack((a,b,first,(first+6)%10),1)
    mix=np.stack([r[rng.permutation(4)] for r in valid])
    assert not (c[:,None]==mix).any()
    init=np.tile(first,4)
    final=np.concatenate((a,b,np.where(np.arange(n)%2,a,b),c))
    assert set((final-init)%10)==set(DELTA)
    assert set(np.bincount(final[:2*n]).tolist())=={n//5}
    ask=[lines.ASK[i%len(lines.ASK)] for i in rng.permutation(n)]
    no=[lines.DENY[i%len(lines.DENY)] for i in rng.permutation(n)]
    return init,final,ask+ask+no+ask,mix


def panel(origin,mix,device,arm):
    n=len(mix)
    u=ui.make(origin+3359,[(ui.SINGLE,ui.NORMAL)]*n,"cpu","dev")
    rng=np.random.default_rng(origin+97)
    positions=np.stack((np.array([24,50,76,102])[None]+rng.integers(-6,7,(n,4)),
                        rng.integers(66,70,(n,4))),2)
    size=rng.choice((5,7),n)
    scale=.07 if arm=="jitter" else .015
    changes=rng.uniform(-scale,scale,(n,4,3))
    bins=mix.copy()
    if arm=="duplicate":
        # Both positive choices have two equally plausible physical wells.
        # The labels remain hidden and the display remains matched.
        _,final,_,_=deck(origin,n)
        ids=np.stack((final[:n],final[n:2*n]),1)
        bins=np.stack([np.tile(q,2)[rng.permutation(4)] for q in ids])
        changes=np.zeros_like(changes)
    colour=np.clip(np.rint(SWATCH[bins]+255.*changes),0,255).astype(np.uint8)
    light=u.screen.light
    for i,points in enumerate(positions):
        light[i].fill_(int(rng.integers(92,162)))
        r=int(size[i]//2)
        for j,(x,y) in enumerate(points):
            light[i,1:,:,y-r:y+r+1,x-r:x+r+1]=torch.as_tensor(colour[i,j])[:,None,None]
    # The two positions in the old engine are never used for scoring.
    # Deliberately retain them as unrelated examiner-only data.
    screen=u.screen._replace(light=light,appear=torch.zeros_like(u.screen.appear))
    strip=.5+.31*(2.*stripes("cpu")-1.)
    cue=torch.stack((strip,torch.full_like(strip,.5)))
    task=u._replace(screen=screen,cue=cue[None].expand(n,-1,-1,-1).clone())
    task=transform(task,lambda t:torch.cat([t]*4).to(device))
    return task,positions,bins,colour,size
