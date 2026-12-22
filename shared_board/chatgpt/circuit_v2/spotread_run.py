"""SPOTREAD. Frozen analysis after the hand has returned. No UI actuator here."""
from pathlib import Path
import sys
import torch
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
import spotread_cases as task
import serialdesk_run as desk
from serialdesk_run import parent,c,read,keep,digest,signature,fingerprint
from inset_cell import KEY,ROWS,TOTAL,DIGITS,LINES,sheets,ascii_light
from glanceback_cell import accept,words,GAIN
from spotread_cases import PANELS,MODES
from hashlib import sha256

LOCK="968aa0e2bfd6dbd2f399e0b67fb7e64ec3d876ea6950e3ee97d1bbdd08c8163e"
CODE=("spotread_cases","spotread_run","glanceback_cell","duplex_cell","inset_cell","marginalia_cell",
      "wholeword_cell","serialdesk_run","serialdesk_cases","authorsdesk_run")


def folder(h,a,i):
    return h/("v2spotread"+a+str(i))


def config(h,a,i):
    s=desk.folder(h,a,i)
    assert task.lock(dict(parent.practice()))==LOCK
    assert desk.spec(h,a,i)==read(s/"settings.json")
    assert read(s/"restart.json")==desk.receipt(read(s/"result.json"),s)
    return dict(actor=a,seed=i,study=LOCK,author=digest(s/"restart.json"),earlier=digest(s/"settings.json"),
       scripts=desk.files(CODE),torch=str(torch.__version__),numpy=str(np.__version__))


def vote(agent,question):
    raw=ascii_light(question)
    ids=agent.port.encode(raw)
    assert ids==agent.net.writer.reader.tokens(question)
    role=(GAIN*(words(ids) @ agent.mission)).softmax(-1)
    cue=sheets([agent.net.writer.pins.encode(raw)]).x
    return role,accept(role),cue


def restriction(bank,source):
    assert bank.shape==(1,ROWS,TOTAL)
    assert source in (0,1,2)
    x=bank.clone()
    if source:
        start=ROWS//2 if source==1 else 0
        x[:,start:start+ROWS//2]=0.
    return x


def probe(net,bank,cue):
    readout=net.attend(bank,cue)
    # Unmasked vocabulary currents up to and including stop. No labels on this path.
    raw=net.currents(readout)[0][0]
    vals,ids=raw.topk(2,-1)
    win=ids[:,0].tolist()
    n=win.index(3)+1 if 3 in win else DIGITS
    margin=float((vals[:n,0]-vals[:n,1]).min())
    power,which=readout.evidence[0].max(0)
    return dict(location=int(which) if float(power)>0 else -1,best=float(power),
                request=float(readout.evidence[0,:16].sum()),page=float(readout.evidence[0,16:].sum()),
                level=float(readout.level[0]),stop=int(win[n-1]==3),margin=margin,
                clear=int(margin>1.e-6),length=n),win[:n]


def inventory(net,bank):
    x=bank[0,:,KEY:].reshape(ROWS,DIGITS,LINES)
    ids=((x[:,:,:12]>0).long()*(2**torch.arange(12))).sum(-1)
    z=net.alphabet[ids]*ids.ne(0).unsqueeze(-1)
    assert torch.equal(x,z)
    return [w[:w.index(3)+1] if 3 in w else [] for w in ids.tolist()]


def matches(items,word):
    return [k for k,y in enumerate(items) if word and word==y]


def witness(site,agent,snap,chosen,actual):
    j,d,style=site
    expected=[chosen,c.STARTS[j][1],c.STARTS[j][2]]
    writer=agent.net.writer
    net=agent.word
    available=int(snap is not None)
    bank=snap if available else net.initial(1)
    trail=bank.clone()
    items=inventory(net,bank)
    found=[]
    for q,queries in enumerate(PANELS):
        for t,ask in enumerate(queries):
            role,v,cue=vote(agent,ask)
            reading=int(t==0 and q==task.old.FORMS.index(style))
            if reading and actual["observed"]:
                assert int(actual["class_id"])==v and actual["mass"]==role.tolist()
            for mode in MODES:
                source=dict(raw=0,predicted=v,opposite=3-v if v else 0,known=2 if t==0 else 1,familiar=0)[mode]
                query=vote(agent,PANELS[0][t])[2] if mode=="familiar" else cue
                rec,y=probe(net,restriction(bank,source),query)
                # Examiner begins here.
                if rec["clear"] and rec["stop"] and all(p>=8 for p in y[:-1]):
                    guessed=writer.reader.decode(y[:-1])
                else:
                    guessed=""
                target=writer.reader.tokens(expected[t])+[3] if expected[t] else []
                offered=matches(items,target)
                match=matches(items,y) if guessed else []
                valid=int(bool(expected[t]))
                truth=int(available and valid and rec["clear"] and y==target)
                record=dict(j=j,draw=d,style=style,q=q,topic=t,mode=mode,available=available,valid=valid,
                   present=int(available and bool(offered)),role=v,route_ok=int(v==(2 if t==0 else 1)),source=source,
                   hit=truth,text_hit=int(available and valid and guessed==expected[t]),
                   winner=int(rec["location"] in offered),req_word=int(any(k<16 for k in match)),
                   page_word=int(any(k>=16 for k in match)),first=int(rec["location"]==16),
                   typed=int(reading and actual["observed"] and actual["typed"]),
                   final=int(reading and actual["hit"]),same=int(reading and actual["typed"] and
                   bool(guessed and guessed==actual["reply"])),**rec)
                found.append(record)
    assert torch.equal(trail,bank)
    return found


def restore(h,a,i,site,agent):
    j,d,style=site
    path=desk.folder(h,a,i)
    key=task.old.key(j,d,task.old.ORDERS[0],style,"own")
    visit=read(path/(key+".json"))
    assert signature(visit)==read(path/"result.json")["reports"][key]
    initial,name,_,_=desk.baseline(parent.folder(h,a,i),j,d)
    evt=visit["events"]
    live=dict(observed=int(bool(evt)),typed=0,reply="",hit=0,class_id=-1,mass=[])
    memo=dict(j=j,draw=d,style=style,case_id=signature(visit),began=int(bool(evt)),
              tag=visit["snapshot"],file=0,typed=0,class_id=-1,right=0,valid=int(bool(name)),
              available=0,bank="",source_match=0,ink=0)
    b=None
    if evt:
        msg=task.old.row(j,0,style,"read")
        top=path/(key+"_0.json")
        x,y,_=desk.collect(top,msg)
        assert digest(top)==evt[0]["receipt"] and x["source"]==desk.checksum(initial)
        rec=x["record"]
        first=evt[0]["score"]
        yes=int(first["visit"] and bool(y.strip()))
        live.update(reply=y.strip(),hit=first["correct"],typed=yes,class_id=first["class_id"],mass=rec["initial"][15:18])
        memo.update(file=first["file"],typed=yes,class_id=first["class_id"],right=first["correct"],ink=int(bool(y)))
    if visit["snapshot"] and memo["file"]:
        assert len(evt)>=2
        saved=path/(key+"_1.json")
        item,_,_=desk.collect(saved,task.old.row(j,1,style,"last"))
        assert digest(saved)==evt[1]["receipt"] and item["state"]==memo["tag"]
        state,_=desk.restore_state(saved.with_suffix(".pt"))
        assert fingerprint(state)==item["record"]["review"]
        b=state.language[-2][0].reshape(1,ROWS,TOTAL)
        check=agent.word.initial(1)
        check=agent.word.update(check,sheets([agent.net.writer.pins.encode(ascii_light(c.STARTS[j][0]))]),0,check.new_ones(1))
        assert torch.equal(b[:,:16],check[:,:16])
        memo.update(bank=sha256(b.numpy().tobytes()).hexdigest(),source_match=1)
        if not b[:,16:,KEY:].abs().sum() or not first["legible"] or not first["granted"] or evt[1]["score"]["file"]:
            b=None
        else:
            memo.update(available=1)
    return b,name,live,memo


def verify(items,trials):
    assert len(items)==8 and len(trials)==8*18*len(MODES)
    assert len({(z["j"],z["draw"],z["style"],z["q"],z["topic"],z["mode"]) for z in trials})==len(trials)
    for z in trials:
        assert z["hit"]<=z["valid"] and z["hit"]<=z["available"]
        assert 0<=z["length"]<=DIGITS and -1<=z["location"]<ROWS
        assert abs(z["level"]-z["request"]-z["page"])<=2.e-6
        assert not (z["source"]==1 and z["page"] or z["source"]==2 and z["request"])
    return task.totals(trials)


@torch.no_grad()
def main(h,a,i,restart=False):
    assert sys.flags.isolated and not sys.flags.optimize and restart in (True,False)
    x=folder(h,a,i)
    x.mkdir(exist_ok=True)
    cfg=config(h,a,i)
    seal=keep(x/"settings.json",cfg)
    setup,agents,_=parent.construct(h,a,i)
    assert signature(setup)==desk.spec(h,a,i)["setup"]
    focus=agents["own"].desk
    rows=[]
    info=[]
    for site in (task.SITES[::-1] if restart else task.SITES):
        b,name,live,meta=restore(h,a,i,site,focus)
        info.append(meta)
        rows.extend(witness(site,focus,b,name,live))
    order=lambda w:(w["j"],w["draw"],w["style"],w.get("q"),w.get("topic"),w.get("mode"))
    info.sort(key=order)
    rows.sort(key=order)
    a0=verify(info,rows)
    obj=dict(setup=seal,sources=info,inspections=rows,totals=a0)
    if restart:
        assert read(x/"result.json")==obj
    sha=keep(x/"result.json",obj)
    if restart:
        keep(x/"restart.json",dict(setup=seal,result=sha,proof=signature(a0)))
    print(a,i,[(s,[z["hold"][k]["hit"] for k in MODES]) for s,z in a0.items()],sum(t["available"] for t in info),flush=True)


if __name__=="__main__":
    main(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),"--restart" in sys.argv)
