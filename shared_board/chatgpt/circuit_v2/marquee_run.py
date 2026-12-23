"""MARQUEE. Examiner, CPU measurements and restart comparisons.

Before fitting or running, see V2MARQUEE in the ledger. No OS input,
owner material or external service. Read and generate inside one process.
"""
import os
from pathlib import Path
from time import monotonic
from hashlib import sha256
import sys
import random
import numpy as np
import torch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import cuebookr_run as source
from cuebookr_run import b,w,room,d
from seafold_read import Clock,freeze,N
import foldoutr_run as views
from foldoutr_run import w as canvas,prior,cell
import marquee_cell as actor

WORLDS=(0,6,7,10,14,17)
CHALLENGE=("stale","torn","unsigned","absent","shifted")
ARM=("naked","paired","clean")
SALT=396711


def inputs(i):
    deck=[(k,row)for k,row in enumerate(canvas.stream())if
          (row[0]in ("common","novel") and row[1]in WORLDS)or(row[0]=="retained"and row[1]<6)]
    assert len(deck)==len(set(x[-1]for k,x in deck))==216
    random.Random(SALT+i).shuffle(deck)
    return deck


def lights(h,atlas,sensors,seed):
    face=(2,5,2)[seed-1]
    rng=random.Random(SALT+100*seed)
    glyphs=[chr(x)for x in range(32,127)]
    rng.shuffle(glyphs)
    def seen(f):return canvas.frame(canvas.desk(atlas,f,rng.randrange(90000)),"".join(glyphs))
    before=seen((0,1,0)[seed-1])
    after=seen(face)
    true=cell.imprint(sensors.old,before,after)
    assert true is not None and (true.count==1).all()
    learned=true.template.astype("<f4").tobytes()+true.count.astype("<i4").tobytes()
    assert len(learned)==49400
    return face,learned,(views.digest(before.tobytes()),views.digest(after.tobytes()))


def make(root,i,binary,reverse):
    p=root/"impression.bin"
    if not reverse and not p.exists():
        with p.open("xb")as f:f.write(binary)
    live=p.read_bytes()
    assert live==binary
    return cell.Pair(np.frombuffer(live,"<f4",129*95).reshape(129,95).copy(),
                     np.frombuffer(live,"<i4",95,129*95*4).copy())


def inputs_at(h,i):
    atlas,fixed,tok,record=prior.setup(h)
    _,book,letters=d.words.contacts(h,i)
    assert len(book)==len(set(book))==131
    record["words"]=w.stamp(book)
    sensors=actor.Sensors(fixed,book,tok)
    face,binary,preview=lights(h,atlas,sensors,i)
    record["face"]=face
    record["preview"]=list(preview)
    record["learned"]=views.digest(binary)
    return atlas,sensors,binary,record


def wrong(rgb):
    yield rgb,1
    yield rgb[:310],0
    trial=rgb.copy()
    trial[90:94,60:710]=255
    yield trial,0
    trial=rgb.copy()
    trial[241:244,78:667]=255
    yield trial,0
    yield np.roll(rgb,2,axis=1),0


def signal(turn):
    if turn is None:return ""
    return views.digest(np.asarray(turn.pieces,dtype="<i8").tobytes()+
                        turn.contacts.tobytes()+turn.lag.tobytes())


def senses(i,deck,atlas,sensors,face,pair):
    audit=[]
    bank={k:[]for k in ARM}
    for k,(f,j,q,direction,words) in deck:
        desk=canvas.desk(atlas,face,SALT+seeded(i,k))
        rgb=canvas.frame(desk,words)
        true=sensors.encode(words)
        got=sensors.see(rgb,0,pair)
        only=sensors.see(rgb,0,None)
        assert true is not None and actor.equal(got,true)
        bad=[sensors.see(pic,age,pair)for pic,age in wrong(rgb)]
        assert len(bad)==len(CHALLENGE) and all(x is None for x in bad)
        desk.selected=(desk.selected+1)%3 if isinstance(desk.selected,int)else 1
        desk.wish="irrelevant"
        changed=rgb.copy()
        changed[120:199,18:737]=179
        changed[300:400,15:730]=90
        again=sensors.see(changed,0,pair)
        assert actor.equal(again,got)
        audit.append(dict(index=k,form=f,j=j,task=q,change=direction,frame=views.digest(rgb.tobytes()),
             altered=views.digest(changed.tobytes()),paired=signal(got),clean=signal(true),
             hidden=signal(again),naked=signal(only),withheld=sum(x is None for x in bad)))
        for a,row in zip(ARM,(only,got,true),strict=True):bank[a].append(row)
    return bank,audit


def seeded(i,k):return 149*i+719*k


def check(h,i):
    atlas,sensors,binary,receipts=inputs_at(h,i)
    pair=cell.Pair(np.frombuffer(binary,"<f4",129*95).reshape(129,95).copy(),
                   np.frombuffer(binary,"<i4",95,129*95*4).copy())
    deck=inputs(i)
    _,audit=senses(i,deck,atlas,sensors,receipts["face"],pair)
    assert len({a["index"]for a in audit})==len(audit)
    print(i,"frames",len(audit),"withheld",sum(x["withheld"]for x in audit),"distinct",len({x["paired"]for x in audit}))


def fingerprint(s):
    return w.stamp([freeze(a)for a in s])


def keep(path,out,reverse):
    if reverse or path.exists():
        assert w.read(path)==out
        return w.digest(path)
    return w.write(path,out)


def episode(clock,gate,mask,signals):
    out,inv,start,end=actor.respond(clock,gate,signals,mask)
    return dict(start=fingerprint(start),end=fingerprint(end),ids=out,bad=inv)


@torch.no_grad()
def run(h,a,i,phase):
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()and i in (1,2,3)
    assert not sys.flags.optimize and sys.flags.isolated
    torch.set_num_threads(1)
    torch.use_deterministic_algorithms(True)
    if phase=="check":return check(h,i)
    assert a in source.FAMILIES and phase in ("sample","exam","replay")
    reverse=phase=="replay"
    root=h/("v2marquee"+a+str(i))
    prior_path=source.folders(h,a,i)[0]
    room.wait_disk(h)
    if not reverse and phase!="sample":root.mkdir(exist_ok=True)
    t=monotonic()
    history=w.read(prior_path/"exam.json")["proof"]
    assert w.read(prior_path/"replay.json")["proof"]==history
    net,gate=source.load(h,a,i)[:2]
    assert w.flat(net)==history["start"]
    deck=inputs(i)
    assert len(deck)%N==0
    atlas,sensors,binary,receipt=inputs_at(h,i)
    if phase=="sample":
        pair=cell.Pair(np.frombuffer(binary,"<f4",129*95).reshape(129,95).copy(),
                       np.frombuffer(binary,"<i4",95,129*95*4).copy())
    else:pair=make(root,i,binary,reverse)
    mask=torch.tensor(b.pack.prompts(h,i)["legal"],dtype=torch.bool)
    clock=Clock(net,"cpu")
    meta=dict(seed=i,author=a,origin=w.digest(prior_path/"replay.json"),writer=w.flat(net),gate=w.flat(gate),
           modules={s:w.digest(Path(__file__).parent/(s+".py"))for s in
                   ("marquee_run","marquee_cell","cuebookr_run","cuebook_memory","foldoutr_cell","foldout_world",
                   "seafold_read","knotwork_cases","towline_cases")},eye=receipt,clock=clock.proof,
           state=clock.buf.size(1),mask=freeze(mask),cases=w.stamp(deck),runs={})
    # Inspect absence of an intake separately from an ordinary decision to stop.
    empty=episode(clock,gate,mask,[None]*N)
    assert empty["ids"]==[[]]*N and not any(empty["bad"])
    parts=range(0,len(deck),N)
    for v in reversed(parts) if reverse else parts:
        room.wait_disk(h)
        batch=deck[v:v+N]
        bank,audit=senses(i,batch,atlas,sensors,receipt["face"],pair)
        outputs={}
        for arm in reversed(ARM) if reverse else ARM:
            outputs[arm]=episode(clock,gate,mask,bank[arm])
        assert outputs["clean"]==outputs["paired"]
        # A clean repetition is a second run of the writer from matching
        # electrical input with no scene labels. Check the initial proposal too.
        s=actor.begin(clock,gate,bank["paired"])
        decision=actor.propose(gate,s,mask)[0]
        assert decision.tolist()==[r[0]for r in outputs["paired"]["ids"]]
        item=dict(audit=audit,runs=outputs)
        if phase=="sample":
            print("sample",a,i,len(audit),round(monotonic()-t,2),flush=True)
            return
        name="group%02d.json"%(v//N)
        meta["runs"][name]=keep(root/name,item,reverse)
        if len(meta["runs"])in (1,6,12,18):print(a,i,phase,len(meta["runs"]),round(monotonic()-t,2),flush=True)
    assert w.flat(net)==meta["writer"] and w.flat(gate)==meta["gate"]
    if reverse:assert w.read(root/"exam.json")["proof"]==meta
    fp=root/(phase+".json")
    if fp.exists():assert w.read(fp)["proof"]==meta
    else:w.write(fp,dict(proof=meta,seconds=monotonic()-t))


if __name__=="__main__":
    run(Path(sys.argv[1]).resolve(),sys.argv[2],int(sys.argv[3]),sys.argv[4])
