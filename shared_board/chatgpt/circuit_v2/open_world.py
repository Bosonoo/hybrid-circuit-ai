"""Render only the assigned request page with a fourth text row."""
import torch
import checkpoint as ck
from hue_test import combine
from open_practice import LONG,EXACT
import two_school as data
from word_world import sheet


FRAMES=72
NEGATIVE=(LONG[:-1]+"?",LONG.replace("and draw","and do not draw"),
          LONG.replace("Paint","Notes"),LONG[:-1]+", stop.")


def line(fmt,config,target,unfamiliar=None):
    i,j,_=config
    a,b=target
    line=fmt.format(x=data.HOMES[i],y=data.DOORS[j],a=data.PIGMENTS[a],
                    b=data.PIGMENTS[b] if unfamiliar is None else unfamiliar)
    assert len(line)<64
    return line


def histories(origin,n):
    h=data.panel(origin,n,False)
    texts=[]
    for j,(parts,colours) in enumerate(zip(h["features"],h["targets"],strict=True)):
        fmt=NEGATIVE[j%4] if 2*n<=j<3*n else LONG
        missing=h["names"][0][j] if j>=3*n else None
        texts.append(line(fmt,parts,colours,missing))
    assert all(len(t)>47 for t in texts)
    if origin in (data.CHECK,data.DEV[0]):
        assert texts[0]==EXACT
    return dict(h,requests=texts)


def render(pad,lines,origin):
    if any(len(x)>63 for x in lines):
        raise ValueError("Maximum of four rows including the printed stop")
    n=len(lines)
    screen=sheet(pad,[""]*n,origin)
    codes=[pad.encode(line)+[65]+[1]*(63-len(line)) for line in lines]
    index=torch.tensor(codes,dtype=torch.long,device=pad.device)
    pixels=pad.glyphs[screen.font[:,None],index].reshape(n,4,16,16,8).transpose(2,3).reshape(n,64,128)
    intensity=screen.frame.clone()
    intensity[:,16:80]=screen.background[:,None,None]+screen.gain[:,None,None]*pixels
    return screen._replace(frame=intensity)


def display(pad,h,origin):
    lines=h["requests"]
    n=len(lines)//4
    pages=[render(pad,lines[k:k+n],origin+6043) for k in range(0,len(lines),n)]
    assert len(pages)==4
    for another in pages[1:]:
        assert not ck.differences(pages[0][1:],another[1:])
        assert torch.equal(pages[0].frame[:,:16],another.frame[:,:16])
        assert torch.equal(pages[0].frame[:,80:],another.frame[:,80:])
    return combine(pages)
