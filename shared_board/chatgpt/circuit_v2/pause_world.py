"""Origin-fixed worlds for synthetic, counterfactual owner questions."""
import numpy as np
import torch
import two_school as shapes
from two_school import DOORS,PIGMENTS,profile
import pause_school as s
import pause_ui
import mini_windows as ui
import paper_window as paper


FIRST=560
WAIT=32
LAST=1100
ARMS=("change","original","wait","near")
SPLITS={"check":(s.CHECK,),"dev":s.DEV,"fresh":s.FRESH}


def stories(origin):
    n=8 if origin==s.CHECK else 32
    special=origin in (s.CHECK,s.DEV[0])
    novel=origin in s.FRESH
    rng=np.random.default_rng(origin)
    # Shuffle positions independently of the earlier assignment and of
    # which unselected pigment the question will discuss.
    options=[(j,(-j)%4) for j in range(10)]
    layouts=[]
    groups=(rng.permutation(10).tolist()*4)[:n]
    if special:
        if 0 in groups:
            i=groups.index(0)
            groups[i],groups[0]=groups[0],groups[i]
        else:
            groups[0]=0
    for i,index in enumerate(groups):
        alt,k=options[index]
        original=[pair for pair in shapes.HELD if alt not in pair]
        a,b=original[rng.integers(len(original))]
        if rng.integers(2):
            a,b=b,a
        if special and i==0:
            a,b=1,3
        others=rng.permutation([q for q in range(10) if q not in (a,b,alt)])
        mix=rng.permutation([a,b,alt,*others[:1]])
        f=shapes.FORM[rng.integers(4)]
        q=s.NOVEL[i%2] if novel else s.ASK[i%3]
        if special and i==0:
            f=shapes.FORM[0]
        request=shapes.prompt(f,k,k,PIGMENTS[a],PIGMENTS[b])
        pairs=(s.ALTYES,s.ALTKEEP) if novel else (s.YES,s.KEEP)
        yes,no=[p[i%len(p)] for p in pairs]
        negative=s.NEG[i%len(s.NEG)]
        foreign=i%8==7
        say=[yes,no,s.WAIT[i%len(s.WAIT)],yes if foreign else negative]
        layouts.append(dict(layout=i,request=request,ask=s.line(q,alt,k),
                clarify=s.answer(0,alt),responses=say,foreign=foreign,report=s.REPORT[i%3],
                a=int(a),b=int(b),alt=int(alt),before=PIGMENTS[others[1]],
                favourite=PIGMENTS[others[2]],mix=mix.tolist(),parts=list(profile(k,k))))
    for x in layouts:
        assert len(set(x["mix"]))==4 and x["parts"][0]==x["parts"][1]
        assert (x["alt"]+x["parts"][1])%4==0
        assert x["alt"] not in [x["a"],x["b"]]
        assert len(x["request"])<=47
    return layouts


def desktop(stories,origin,device):
    palette=np.asarray([x["mix"] for x in stories])
    base=ui.screens(origin+100003,palette,"base")
    view=pause_ui.two_ui.Board(*base,base.fault.clone())
    b=pause_ui.assemble(view,origin+9769,device)
    assert len(b.frames.flatten(1).unique(dim=0))==len(stories)
    return b


def quadruple(tree):
    if isinstance(tree,tuple):
        return type(tree)(*(quadruple(t) for t in tree))
    return torch.cat((tree,tree,tree,tree),0)


def resolutions(pad,layouts,origin):
    n=len(layouts)
    screens=[]
    lines=[]
    for slot in range(4):
        words=[r["responses"][slot] for r in layouts]
        lines.extend(words)
        screen=pad.image(words,origin+10487)
        if slot==3:
            other=pad.image(words,origin+10487,arm="foreign")
            flag=torch.tensor([x["foreign"] for x in layouts],device=pad.device)
            def select(a,b):
                mask=flag.reshape(-1,*([1]*(a.ndim-1)))
                return torch.where(mask,b,a)
            screen=paper.Screen(*(select(a,b) for a,b in zip(screen,other,strict=True)))
        screens.append(screen)
    for j in (1,2):
        assert all(torch.equal(x,y) for x,y in zip(screens[0][1:],screens[j][1:]))
    assert len(lines)==4*n
    return paper.Screen(*(torch.cat(q) for q in zip(*screens))),lines
