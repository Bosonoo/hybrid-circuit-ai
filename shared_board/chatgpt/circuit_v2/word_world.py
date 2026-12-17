"""Single printed requests. Only the simulator and grader import this grammar.

Each row contains four messages with the very same pointer world afterwards.
The stripes are a constant visual indicator of the designated owner surface.
"""
import numpy as np
import torch

from interleave import transform
import surface as ui


FRAMES=56
PRACTICE=9550043
DEVELOPMENT=9650051
DIFFICULT=9750059

# Four teaching directions. The first asks for no press. In this narrow
# task pointing is permitted in every case and is required for full credit.
STEMS=(
    ("Point at it","Only point","Just point at the light","Point without clicking",
     "Do not click","Do not double click","Do not drag it","Do not click twice",
     "Do not press","Do not move it","Don't click it","Don't drag",
     "Don't double click","Don't press twice","Discuss a click","Imagine dragging it",
     "Just hover over it","Hover without a click","No clicks","No dragging"),
    ("Click","Click it","Click once","Click the light","Press once","Press it",
     "Click on it","Single click","Tap it","Tap once","Give it one click",
     "Click the spot","Hit it once","Tap the dot","Press the target","Press the dot",
     "Click that light","Tap the light","Click this","Click on the dot"),
    ("Double click","Double click it","Click twice","Click it twice","Press it twice",
     "Tap twice","Double click the light","Click the light twice","Double tap",
     "Give it two clicks","Tap it twice","Double click on it","Press twice",
     "Hit it twice","Click the spot twice","Double click the spot","Double press",
     "Tap the dot twice","Double tap it","Double click this"),
    ("Drag it","Drag the light","Drag this","Move it","Drag and drop it",
     "Pull it","Move the light","Drag the spot","Pick it up and drag","Carry it",
     "Take it over","Move the dot","Drag it over","Pull this","Move the target",
     "Drag the target","Drag the dot","Carry the light","Drag it there","Drag that light"),
)


def finish(stem,form):
    lower=stem[:1].lower()+stem[1:]
    return (stem+".","Please "+lower+".",stem+" now.",stem+", please.",
            "Now "+lower+".","Can you "+lower+"?","Please "+lower+" now.",
            "Could you "+lower+"?")[form]


def family(forms):
    return tuple(tuple(finish(stem,k) for k in forms for stem in values) for values in STEMS)


TRAIN=family(range(6))
HELD=family((6,7))
HARD=(
    ("No click please.","Just point to the dot.","Point to it but never press.",
     "Don't click twice on the light.","Do not even try to drag it.",
     "Let's just discuss double clicking.","Do not click on it yet.","Do not touch the button.",
     "Can you hover and not click?","Hover only.","Imagine you click the dot.",
     "No double click this time.","Only point to the light.","Do not move the spot.",
     "Point but do not press.","Avoid a click."),
    ("Give it a click.","Tap on that spot.","Please click the target once.",
     "Click it just once.","One click on the light.","I'd like one click.",
     "Now press that spot once.","Tap here once.","Make a single click on the dot.",
     "Press that light.","Click on this target.","Tap on the little light.",
     "Click, but only once.","Please tap the spot.","Hit the dot once.","Click here."),
    ("Two taps on the light.","Give the spot two clicks.","Click twice on it.",
     "Double click on the dot.","Do a double click.","Double tap the light.",
     "Can you click the target two times?","Please press that spot twice.",
     "Please give the light two taps.","Hit this twice.","Now tap the spot twice.",
     "Please click twice on the dot.","Click here twice.","Do two clicks.",
     "Tap on it twice.","I want a double click."),
    ("Pull the light over.","Move that spot.","Please drag the little light.",
     "Can you carry it over?","Drag this one over.","Take the light across.",
     "Pick up the dot and move it.","Pull that dot.","Move this light over there.",
     "Drag that target.","Carry the spot.","Drag this dot across.",
     "Move it to the other side.","Take it to the next spot.","Please move that one.","Drag here."),
)


def validate():
    sets=[]
    for family_set in (TRAIN,HELD,HARD):
        flat=[q for block in family_set for q in block]
        assert len(set(flat))==len(flat) and max(map(len,flat))<48
        assert all(set(flat).isdisjoint(s) for s in sets)
        sets.append(set(flat))


def requests(origin,n,family,shuffle=False):
    if n%4:
        raise ValueError("Keep all four requests per scene")
    rng=np.random.default_rng(origin)
    roles=np.repeat(np.arange(4),n//4)
    text=[]
    for block in family:
        p=np.concatenate([rng.permutation(len(block)) for _ in range(n//4//len(block)+1)])
        text.extend(block[x] for x in p[:n//4])
    if shuffle:
        order=rng.permutation(n)
        return [text[i] for i in order],roles[order]
    return text,roles


def stripes(device):
    return (torch.arange(8,device=device)%2).float()[None].expand(8,8)


def sheet(pad,sentences,origin):
    screen=pad.image(sentences,origin)
    frame=screen.frame.clone()
    marker=stripes(pad.device)
    frame[:,:8,:8]=screen.background[:,None,None]+screen.gain[:,None,None]*marker
    return screen._replace(frame=frame)


def matched(origin,count,device):
    base=ui.make(origin+130017,[(ui.POINT,ui.NORMAL)]*count,device,"dev")
    group=transform(base,lambda x:torch.cat([x]*4))
    roles=torch.arange(4,device=device).repeat_interleave(count)
    signal=.5+.31*(2.*stripes(device)-1.)
    marks=torch.stack((signal,torch.full_like(signal,.5)))
    return group._replace(role=roles,cue=marks[None].expand(4*count,-1,-1,-1).clone())
