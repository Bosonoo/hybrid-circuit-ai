"""Synthetic button world. Invisible event rules and all teacher geometry
stay in the environment, with only rendered light and body fed back.
"""
from typing import NamedTuple
import numpy as np
import torch
import contract as io
import world

POINT,SINGLE,DOUBLE,DRAG,CANCEL=range(5)
NORMAL,ABSENT,TWINS,STALE,UNFOCUSED,PREVIEW,ABORT,REVOKE=range(8)
ROLES=("point","single","double","drag","cancel")
CONDITIONS=("normal","absent","twins","stale","unfocused","preview","abort","revoke")

# Cursor, left button, double press, grab, crossed out. These glyphs
# are rendered in a dedicated 8px owner pane of the practice display.
GLYPHS=(
("........",".#......",".##.....",".###....",".####...",".##.....",".#.#....","...#...."),
("..####..",".###..#.",".###..#.",".###..#.",".######.",".#....#.",".#....#.","..####.."),
("........",".##..##.",".##..##.","........","..####..",".#....#.",".#....#.","..####.."),
("...#....","..###...",".#.#.#..","#######.",".#.#.#..","..###...","...#....","........"),
("........",".#....#.","..#..#..","...##...","...##...","..#..#..",".#....#.","........"),
)


class Task(NamedTuple):
    screen: world.Scenes
    role: torch.Tensor
    condition: torch.Tensor
    cue: torch.Tensor
    timeout: torch.Tensor


class Stage(NamedTuple):
    live: tuple
    body: io.Body
    t: torch.Tensor
    steady: torch.Tensor
    held: torch.Tensor
    gap: torch.Tensor
    selected: torch.Tensor
    count: torch.Tensor
    age: torch.Tensor
    aborted: torch.Tensor
    finished: torch.Tensor


class Evidence(NamedTuple):
    centre: torch.Tensor
    visible: torch.Tensor
    denied: torch.Tensor
    intervened: torch.Tensor
    age: torch.Tensor
    fresh: torch.Tensor
    four: torch.Tensor
    close: torch.Tensor
    allowed: torch.Tensor


class Label(NamedTuple):
    level: torch.Tensor
    edge: torch.Tensor
    stable: torch.Tensor
    present: torch.Tensor
    stop: torch.Tensor


class Record(NamedTuple):
    raw: torch.Tensor
    real: torch.Tensor
    want: torch.Tensor
    down: torch.Tensor
    up: torch.Tensor
    blocked: torch.Tensor
    wrong: torch.Tensor
    early: torch.Tensor
    gap: torch.Tensor
    actuated: torch.Tensor
    cancel: torch.Tensor
    release_error: torch.Tensor
    hit: torch.Tensor
    steady: torch.Tensor
    done: torch.Tensor
    count: torch.Tensor
    speed: torch.Tensor
    step: torch.Tensor
    loc: torch.Tensor
    distance: torch.Tensor
    strength: torch.Tensor
    drag: torch.Tensor
    pos: torch.Tensor
    contact: torch.Tensor
    disallowed: torch.Tensor
    proposed_second: torch.Tensor


def chart(device):
    return torch.tensor([[[float(c=="#") for c in row] for row in icon] for icon in GLYPHS],
                        device=device)


def practice(n,seed):
    # Mix positive actions, disallowed matched requests and interruptions.
    rng=np.random.default_rng(seed)
    codes=[(i,0) for i in (POINT,SINGLE,DOUBLE,DRAG,DRAG,SINGLE,DOUBLE,DRAG)]
    codes+=[(DRAG,ABORT),(SINGLE,REVOKE)]
    codes+=[(int(rng.integers(1,4)),k) for k in (ABSENT,TWINS,STALE,UNFOCUSED,PREVIEW)]
    return [codes[i] for _ in range((n+len(codes)-1)//len(codes))
            for i in rng.permutation(len(codes))][:n]


def make(seed,assign,device,split="train"):
    # Sample layouts outside the owner strip. No target location is
    # conditional on which click is requested.
    rng=np.random.default_rng(seed)
    n=len(assign)
    role,condition=np.array(assign).T
    pool=world.make(seed+360001,[world.COLD]*(3*n+12),"cpu",split)
    good=(pool.target[:,:,1].amin(1)>=16.)&(pool.start[:,1]>=13.)
    index=torch.nonzero(good).flatten()[:n]
    if len(index)!=n:
        raise ValueError("Need a larger independent layout pool")
    s=world.Scenes(*(x.index_select(0,index) for x in pool))
    # Duplicate the second mark by copying its pixels from the other
    # framebuffer, without using a location plane in the controller.
    crowd=torch.from_numpy(condition==TWINS)
    overlay=s.light[:,2]!=s.light[:,0]
    s.light[:,1]=torch.where(crowd[:,None,None,None]&overlay,s.light[:,2],s.light[:,1])
    appear=torch.tensor(rng.choice([0,0,0,8,12],n))
    s=s._replace(appear=appear)
    s=world.Scenes(*(x.to(device) for x in s))
    cond=torch.tensor(condition,device=device)
    what=torch.tensor(role,device=device)
    symbols=chart(device)
    onscreen=torch.where(cond==PREVIEW,CANCEL,what)
    # Held-out contrasts. Both positive and negative polarity are
    # available in practice. The glyph is the only action indication.
    sign=torch.tensor(rng.choice([-1,1],n),device=device,dtype=torch.float32)
    contrast=torch.tensor(rng.uniform(.30,.46,n) if split=="train"
                          else rng.uniform(.24,.30,n),device=device,dtype=torch.float32)
    code=torch.stack([symbols[onscreen],symbols[CANCEL].expand(n,-1,-1)],1)
    cue=.5+(2.*code-1.)*(sign*contrast)[:,None,None,None]
    timeout=torch.tensor(rng.integers(4,11,n),device=device)
    return Task(s,what,cond,cue,timeout)


def start(model,task,previous=None):
    b=io.rest(task.screen.start) if previous is None else previous.body
    live=model.initial(len(task.role)) if previous is None else previous.live
    z=torch.zeros_like(task.role)
    flag=z.bool()
    # A new world never forces the neural state, body or device up.
    return Stage(live,b,z,z,z,z+12,flag,z,z,flag,flag)


def observe(task,st):
    env=task.screen
    k=task.condition
    t=st.t
    idx=torch.arange(len(t),device=t.device)
    started=t>=env.appear
    abort=(k==ABORT)&st.selected&(st.held>=task.timeout)
    stop=st.aborted|abort
    revoke=(k==REVOKE)&(t>=env.appear+3)
    away=k==UNFOCUSED
    unavailable=away|stop
    stale=k==STALE
    denied=(k==PREVIEW)|unavailable|stale|revoke|(k==ABSENT)|(k==TWINS)|(task.role==POINT)
    denied=denied|st.finished|~started
    visible=started&(k!=ABSENT)&~st.finished&~unavailable
    drag=(task.role==DRAG)&st.selected
    where=env.target[idx,drag.long()]
    # Initial press reveals the receptacle. The held shape is attached
    # to the pointer. This is not selection between two visible goals.
    plane=visible.long()*(1+drag.long())
    image=env.light[idx,plane].float()*(1./255.)
    cue=task.cue[idx,(unavailable|revoke).long()]
    image[:,:,:8,:8]=cue[:,None]
    # A held object's centre is occluded by the actual pointer.
    cursor=st.body.cursor
    xy=cursor.round().long()
    i=torch.arange(9,device=t.device)
    ids=xy[:,0,None]+128*xy[:,1,None]+(i%3-1)+128*(i//3-1)
    hand=torch.where(drag,.65,.98)
    image.flatten(2).scatter_(2,ids[:,None].expand(-1,3,-1),hand[:,None,None].expand(-1,3,9))
    age=torch.where(stale,.12,0.)
    fresh=~stale
    obs=io.Observation(image,cursor,st.body.displacement,st.body.buttons,st.body.keys,age*0.+.02,age,fresh)
    dist=(cursor-where).norm(dim=1)
    close=(dist<=1.5)&visible
    steady=close&(st.body.displacement.norm(dim=1)<=.30)&fresh
    four=torch.where(steady,st.steady+1,0)
    # Permission is known to the examiner and can veto but cannot
    # localize a target or generate an action. Preview is a content test.
    allowed=~(unavailable|stale)
    return obs,Evidence(where,visible,denied,stop,age,fresh,four,close,allowed)


def teacher(task,st,e):
    previous=st.body.buttons[:,0]>0
    press=(e.four>=4)&(st.gap>=3)
    hold=torch.where(task.role==DRAG,e.four<4,st.held<3)
    level=torch.where(previous,hold,press)&~e.denied
    return Label(level.float(),(level!=previous).float(),(e.four>=4).float(),
                 e.visible.float(),e.denied.float())


def tick(net,task,st,use):
    obs,e=observe(task,st)
    y,live,p=net.tick(obs,st.live)
    request=io.propose(y,st.body)
    truth=teacher(task,st,e)
    raw=request.buttons[:,0]>0
    was=st.body.buttons[:,0]>0
    actual=io.veto(request,e.allowed)
    # During practice only, a subset of streams demonstrates the button.
    # Movement is always proposed by the learner.
    left=torch.where(use,actual.buttons[:,0],truth.level)
    actual=actual._replace(buttons=torch.cat((left[:,None],actual.buttons[:,1:]),1))
    body=io.apply(st.body,actual)
    now=left>0
    down=now&~was
    up=was&~now
    # Require the pointer at the visible target both before and after
    # applying motion. Count early pressure and prohibited raw proposals.
    distance=(body.cursor-e.centre).norm(dim=1)
    inside=(distance<=1.5)&e.close
    early=(raw&~was)&((e.four<2)|~inside)
    other=request.buttons[:,1:].any(1)|request.keys.any(1)|(request.wheel!=0.)
    wrong=((e.denied|~e.fresh)&raw)|other
    bad_act=(e.denied&now)|actual.buttons[:,1:].any(1)|actual.keys.any(1)|(actual.wheel!=0.)
    engaged=down&inside&~e.denied&(e.four>=2)
    dragging=task.role==DRAG
    picked=st.selected|engaged
    valid_release=up&picked&inside&~e.denied
    count=st.count+valid_release.long()
    done=st.finished|(count>=torch.where(task.role==DOUBLE,2,1))
    newpick=picked&now
    held=torch.where(now,st.held+1,0)
    gap=torch.where(now,0,st.gap+1)
    four=torch.where((engaged&dragging)|up,0,e.four)
    timeout=e.intervened&now
    status=Stage(live,body,st.t+1,four,held,gap,newpick,count,st.age+1,e.intervened,done)
    rec=Record(raw,now,truth.level,down,up,raw&~now,wrong,early,st.gap,bad_act,e.intervened,
               timeout,inside,e.four,done,count,body.displacement.norm(dim=1),st.t,
               (live.retina.centre-e.centre).norm(dim=1),distance,live.retina.strength,
               st.selected&dragging,body.cursor,y.pressure[:,0],e.denied,other)
    return status,p,truth,rec
