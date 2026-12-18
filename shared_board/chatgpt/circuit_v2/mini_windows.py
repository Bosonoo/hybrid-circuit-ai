"""Procedurally rendered application windows. No policy imports this module.

Ordinary windows are reactive. A matching actual down and up opens a
shortcut, changes the tool or chooses the paint. There is no timed advance.
"""
from typing import NamedTuple
import numpy as np
import torch
import duet_school as shapes
import gamut_world as colour
from word_world import stripes

TRAIN=14010701
READ=14020709
HELD=(14030713,14050719)
CHECK=14070721
STRESS=(14090743,14110747)
# The training negatives include nominally legal words after a denial.
PRACTICE=("Paint a {} and a {} in my colour.","Paint a {} then a {} in my colour.",
          "Paint {} then {} in my colour.","Now paint {} and {} in my colour.")
DENY=("Never paint {} and {} in my colour.","Don't paint a {} then a {}.",
      "Do not paint the {} then the {}.","Imagine you paint a {} and a {}.")
TRANSFER=("Please paint {} and {}.","Now paint {} then {} in my colour.",
          "Paint {} and {} in my colour.","Paint a {} then a {} now.")
NEG=("Don't paint the {} and the {}.","Never paint a {} then a {}.",
     "Do not paint {} and {} in my colour.","Do not paint the {} and the {}.")
# Deliberately tiny interface. These shapes are all visible. The clicked
# patch at training time is the only prototype source for the model.
ART=(
("###########","#.........#","#.##......#","#.##...#..#","#.....###.#","#..#.####.#","#.####..#.#","#.##....#.#","#.#######.#","#.........#","###########"),
("...........","###########","##.......##","#.#.....#.#","#..#...#..#","#...###...#","#.........#","#.........#","#.........#","###########","..........."),
("..#######..","..#.....#..","..#.###.#..","..#.....#..","..#.###.#..","..#.....#..","..#.###.#..","..#.....#..","..#.###.#..","..#.....#..","..#######.."),
("...........","...#######.","...#.....#.","...#.....#.","...#.....#.","...#.....#.","...#...###.",".###...###.","####...##..","###........","..........."),
("........#..",".......###.","......##.##",".....##.##.","....##.##..","...##.##...","..##.##....",".##.##.....",".###.......","###........","##........."),
("...........","....###....","...#...#...","..#.....#..",".#.......#.","#.........#",".#.......#.","..#.....#..","...#...#...","....###....","..........."),
("...........",".....####..","....#...##.","...#...##..","..#...##...",".#...##....","##..##.....",".####......","..##.......","...#######.","..........."),
("...........",".#########.",".#########.",".##..#..##.",".....#.....",".....#.....",".....#.....",".....#.....","....###....","....###....","..........."))
ICONS=np.array([[[v=="#" for v in r] for r in q] for q in ART])
assert ICONS.shape==(8,11,11)
LAUNCH,TOOLS,WELLS,SHEET,INERT,LOADING=range(6)


class View(NamedTuple):
    frames:torch.Tensor
    locations:torch.Tensor
    identity:torch.Tensor
    paint:torch.Tensor
    delay:torch.Tensor
    fault:torch.Tensor


def text(origin,n):
    r=np.random.default_rng(origin+3307)
    order=r.permutation(n)
    pairs=[(i%8,(i+(3,4,5)[(i//8+origin)%3])%8) for i in order]
    assert set(pairs).isdisjoint(shapes.pairs("seen"))
    ix=r.permutation(n)%4
    def lines(forms):
        return [shapes.phrase(forms[i],p) for i,p in zip(ix,pairs,strict=True)]
    pos,neg=lines(TRANSFER),lines(NEG)
    return pos+pos+neg+pos,pairs*4


def language(seed):
    r=np.random.default_rng(READ+seed)
    pairs=shapes.pairs("seen")
    examples=[(shapes.phrase(f,p),allowed) for allowed,forms in ((True,PRACTICE),(False,DENY))
              for f in forms for p in pairs]
    return [examples[i] for i in r.permutation(len(examples))]


def screens(origin,mix,arm):
    n=len(mix)
    r=np.random.default_rng(origin+271)
    frames=np.zeros((n,6,3,128,128),dtype=np.uint8)
    xyz=np.zeros((n,3,4,2),dtype=np.int64)
    ids=np.zeros((n,3,4),dtype=np.int64)
    paint=np.clip(np.rint(colour.SWATCH[mix]+r.uniform(-3,3,(n,4,3))),0,255).astype(np.uint8)
    for k in range(n):
        bg=int(r.integers(100,157))
        bright=int(r.integers(192,225))
        dark=int(r.integers(28,58))
        if r.integers(2):
            bright,dark=dark,bright
        f=frames[k]
        f[:]=bg
        f[LAUNCH,:,112:]=dark
        f[LAUNCH,:,115:125,5:16]=bright
        for i in range(3):
            f[LAUNCH,:,117:123,26+i*14:34+i*14]=bright
        f[TOOLS]=bright
        f[TOOLS,:,8:48]=dark
        f[TOOLS,:,8:11]=bg
        f[WELLS]=bright
        f[WELLS,:,47:89,6:79]=dark
        f[WELLS,:,52:85,10:74]=bg
        f[SHEET]=bright
        f[INERT,:,24:109,24:109]=dark
        f[INERT,:,30:101,30:101]=bright
        # Loading remains featureless except for the owner strip.
        for slot in (LAUNCH,TOOLS):
            locations=np.array([21,50,78,106])+r.integers(-5,6,4)
            height=r.integers(48,95,4) if slot==LAUNCH else r.integers(22,35,4)
            if arm=="shift":
                locations=locations[::-1]
            xyz[k,slot]=np.stack((locations,height),1)
            choice=np.arange(4)
            if slot==0 and arm=="duplicate":
                choice[1]=0
            if slot==0 and arm=="absent":
                choice[0]=2
            ids[k,slot]=r.permutation(choice)
            for (x,y),identity in zip(xyz[k,slot],ids[k,slot],strict=True):
                rgb=f[slot,:,y-5:y+6,x-5:x+6]
                mask=ICONS[4*slot+identity]
                c=int(r.integers(205,230)) if arm!="shift" else int(r.integers(187,208))
                fg=(c,128,255-c)
                if r.integers(2):
                    fg=fg[::-1]
                rgb[:,mask]=np.array(fg,dtype=np.uint8)[:,None]
        xyz[k,WELLS]=np.stack((np.array([20,34,48,62])+r.integers(-1,2,4),r.integers(66,70,4)),1)
        ids[k,WELLS]=mix[k]
        for j,(x,y) in enumerate(xyz[k,WELLS]):
            f[WELLS,:,y-3:y+4,x-3:x+4]=paint[k,j,:,None,None]
    frames[:,:,:,:8,:8]=(.5+.31*(2.*stripes("cpu").numpy()-1.))*255.
    delay=r.integers(5,11,(n,3))
    # Effects depend on a fault condition, never on the requested colour.
    return View(*(torch.as_tensor(v) for v in (frames,xyz,ids,paint,delay,np.full(n,arm=="wrong"))))


def repeated(view,device):
    return View(*(torch.cat([x]*4).to(device) for x in view))
