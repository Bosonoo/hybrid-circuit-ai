"""TYPEFOCUS. Recreate what the hand saw and trace its pre-output spelling currents."""
from pathlib import Path
import sys
import itertools
import torch
import numpy as np
from hashlib import sha256
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pageflip_replay as pg
import protagonist_run as pr
import spotread_run as peek
from pageflip_replay import task,read,keep,digest,files,signature,checksum,phys,sim
from underline_cases import ASK
from inset_cell import ROWS,TOTAL
from spotread_run import inventory,matches

CODE=("typefocus_exam","typefocus_run","pageflip_replay",*pg.original.CODE,*pr.CODE,*peek.CODE)
ARMS=("raw","side","wrong","phrase","first")
FIELDS=("head","tail","name","old","request","draft")
SITES=tuple((j,d,st,q) for j,d in itertools.product(range(2),repeat=2)
             for st,qs in ((0,range(4)),(1,range(4)),(-1,(4,5,6,7))) for q in qs)
assert len(SITES)==len(set(SITES))==48


def folder(h,a,i):
    return h/("v2typefocusexam"+a+str(i))


def settings(h,a,i):
    pf=pg.folder(h,a,i)
    pt=pr.folder(h,a,i,"joint")
    assert pg.config(h,a,i)==read(pf/"settings.json")
    assert read(pf/"restart.json")==pg.receipt(pf,read(pf/"result.json"))
    assert pr.spec(h,a,i,"joint")==read(pt/"settings.json")
    assert read(pt/"restart.json")==pr.receipt(read(pt/"result.json"),pt)
    return dict(actor=a,seed=i,code=files(sorted(set(CODE))),
          page=digest(pf/"restart.json"),job=digest(pt/"restart.json"),
          conditions=signature([ARMS,SITES,ASK,FIELDS]))


def start(h,a,i,area):
    p=pg.folder(h,a,i) if area else pr.folder(h,a,i,"joint")
    if area:
        pool,tiles=pg.build(h,a,i,read(p/"settings.json"),p,True)
        roots=pg.opening(h,a,i)
    else:
        info,pool,tiles=pr.joint.construct(h,a,i)
        assert info==read(pr.joint.folder(h,a,i)/"settings.json")
        roots=pr.opening(h,a,i,"joint")
    return p,pool["own"],tiles,roots,read(p/"result.json")


def controls(mode,bank,cue,side,alternate):
    assert mode in ARMS
    if mode=="phrase":
        return bank,alternate
    if mode=="first":
        x=torch.zeros_like(bank)
        k=16*(side-1)
        x[:,k]=bank[:,k]
        return x,cue
    return peek.restriction(bank,{"raw":0,"side":side,"wrong":3-side}[mode]),cue


def outcome(agent,saved,signal,spelling,truth,reply,want,mode):
    writer=agent.net.writer.reader
    rows=inventory(agent.word,saved)
    vals,y=peek.probe(agent.word,signal,spelling)
    required=writer.tokens(truth)+[3] if truth else []
    addr=matches(rows,required)
    got=matches(rows,y)
    decode=writer.decode(y[:-1]) if vals["stop"] and vals["clear"] and all(k>=8 for k in y[:-1]) else ""
    side=0 if vals["location"]<0 else 1+int(vals["location"]>=16)
    return dict(mode=mode,**vals,
         present=int(bool(addr)),present_side=int(any(1+int(v>=16)==want for v in addr)),
         winners=int(vals["location"] in addr),correct_side=int(side==want),
         first_row=int(vals["location"]==16*(want-1)),copied=int(bool(got and decode)),
         from_page=int(any(k>=16 for k in got)),from_owner=int(any(k<16 for k in got)),
         exact=int(bool(required) and vals["clear"] and required==y),
         answer=int(bool(truth) and decode.lower()==truth.lower()),
         agrees=int(bool(decode) and decode.lower()==reply.strip().lower()))


def expose(bundle,site):
    j,d,st,q=site
    p,actor,tiles,roots,src=bundle
    ref=roots[j,d]
    if not ref["before"]:
        return None
    area=st>=0
    doc=ref["document"]
    prior=ref["history" if area else "prior"]
    old,cursor=phys.seed(prior)
    assert phys.fingerprint(old)==ref["before"]
    if area:
        key=task.name(j,d,st,q,"own")
        row=task.row(j,q)
        world=sim.Volume(tiles,phys.scene(row,"read"),row["read"],doc,cursor,st,False)
    else:
        key=pr.task.key(j,d,q-4,"own")
        row=pr.task.message(j,q-4)
        world=phys.Reading(tiles,phys.scene(row,"read"),row["read"],doc,cursor=cursor)
    # No document labels, saved answers or future moves are used by travel.
    score,motion,state,entry=phys.travel(world,actor,old)
    path=p/(key+".json")
    saved,text,tape=phys.collect(path,row)
    proof=digest(path)
    assert proof==src["sources" if area else "hashes"][key]
    assert saved["source"]==checksum(doc)
    rec=saved["record"]
    assert all(v==rec[k] for k,v in score.items())
    assert np.array_equal(motion,tape[:len(motion)])
    assert score["access"]==phys.fingerprint(state)
    if area:
        assert world.sights==rec["sights"]
        truth,_=task.truth(j,q,doc,ref["chosen"])
    elif q%2:
        truth=pr.task.declared(ref["story"],ref["name"])[0] if ref["valid"] else ""
    else:
        truth=task.c.STARTS[j][1]
    agent=actor.desk
    arm,winner,cue=peek.vote(agent,row["read"])
    assert arm.tolist()==rec["initial"][15:18] and winner==int(rec["initial"][18])
    # Fixed question variant for each examiner task, independent of the correct word.
    want=2 if q in (0,1,2,5,7) else 1
    alternate=peek.vote(agent,ASK[3 if q<=2 else 4 if want==2 else 1][0])[2]
    active=int(rec["initial"][21])
    ready=int(bool(entry is not None and score["opened"]==1))
    before=old.language[-2][0].reshape(1,ROWS,TOTAL)
    # At the end of menu travel the response logits are still pending.
    # They leave the state on the first output. Completed turns lack that extra tuple.
    if ready:
        assert len(state.language[-1])==1 and state.language[-1][0].numel()==agent.word.alphabet.shape[0]
        charge=state.language[-3]
        bank=charge[0].reshape(1,ROWS,TOTAL)
        if active:
            val=agent.word.attend(bank,cue).value.flatten(1)
            assert torch.equal(charge[1],val)
    else:
        bank=before
    assert torch.equal(before[:,:16],bank[:,:16])
    source=saved["counts" if area else "score"]
    tag=dict(receipt=proof,physical=source["hit"],clean=source["visit"],
          opened=score["page_calls"],eyes=int(score["light"] and score["view"]),ready=ready,
          target_valid=int(bool(truth)),active=active,role=winner,wanted=want,route=int(want==winner),
          walked=score["menu"],access=score["access"],reply=rec["output"],
          snapshot=sha256(bank.numpy().tobytes()).hexdigest())
    rows=[]
    baseline=bank.clone()
    if ready:
        for mode in ARMS:
            actual,question=controls(mode,bank,cue,want,alternate)
            rows.append(outcome(agent,bank,actual,question,truth,text,want,mode))
    assert torch.equal(bank,baseline)
    return tag,rows


def check(events,values):
    assert len(events)==len(SITES) and len(set(x["index"] for x in events))==len(SITES)
    assert [e["index"] for e in events]==list(range(len(SITES)))
    readings={(x["index"],x["mode"]):x for x in values}
    assert len(readings)==len(values)==len(ARMS)*sum(x["ready"] for x in events)
    out=[]
    for label in FIELDS:
        group=[x for x in events if x["field"]==label]
        assert len(group)==8
        ids=[x["index"] for x in group if x["ready"]]
        for arm in ARMS:
            rows=[readings[j,arm] for j in ids]
            base=[readings[j,"raw"] for j in ids]
            summary={k:sum(r[k] for r in rows) for k in ("present","present_side","winners","correct_side","first_row","copied","from_page","from_owner","exact","answer","agrees","clear","stop")}
            visited={k:sum(r[k] for r in group) for k in ("available","ready","target_valid","active","physical","clean","eyes","route")}
            out.append(dict(field=label,mode=arm,n=len(group),**summary,**visited,
              repairs=sum(r["answer"]>b["answer"] for r,b in zip(rows,base,strict=True)),
              harmed=sum(r["answer"]<b["answer"] for r,b in zip(rows,base,strict=True))))
    g={(r["field"],r["mode"]):r for r in out}
    net=sum(g[f,"side"]["answer"]-g[f,"raw"]["answer"] for f in FIELDS[:2])
    lost=sum(g[f,"side"]["harmed"] for f in ("name","old","request"))
    return dict(rows=out,surface=int(net>=8 and lost<=1))


@torch.no_grad()
def run(h,a,i,again,pilot=False):
    assert sys.flags.isolated and not sys.flags.optimize
    p=folder(h,a,i)
    p.mkdir(exist_ok=True)
    cfg=settings(h,a,i)
    seal=keep(p/"settings.json",cfg) if not pilot else ""
    events=[]
    reads=[]
    for area in ((False,True) if again else (True,False)):
        group=start(h,a,i,area)
        for n in (reversed(range(len(SITES))) if again else range(len(SITES))):
            j,d,st,q=site=SITES[n]
            if (st>=0)!=area:
                continue
            tag=dict(index=n,j=j,draw=d,side=st,q=q,field=FIELDS[q if q<4 else 4+q%2])
            seen=expose(group,site)
            if not seen:
                events.append(dict(**tag,available=0,ready=0,target_valid=0,active=0,physical=0,clean=0,eyes=0,
                          route=0,receipt="",opened=0,role=-1,wanted=-1,walked=0,access="",reply="",snapshot=""))
                continue
            item,rows=seen
            events.append(dict(**tag,available=1,**item))
            reads.extend(dict(**tag,**r) for r in rows)
        del group
    events.sort(key=lambda x:x["index"])
    reads.sort(key=lambda x:(x["index"],ARMS.index(x["mode"])))
    totals=check(events,reads)
    if pilot:
        print("TYPEFOCUS verified",len(events),len(reads))
        return
    result=dict(setup=seal,events=events,reads=reads,totals=totals)
    if again:
        assert read(p/"result.json")==result
    keep(p/"result.json",result)
    if again:
        keep(p/"restart.json",dict(replay=digest(p/"result.json")))
    print(a,i,again,[(r["field"],r["eyes"],r["present_side"],r["answer"],r["agrees"]) for r in totals["rows"] if r["mode"]=="raw"],totals["surface"])


if __name__=="__main__":
    run(Path(sys.argv[1]),sys.argv[2],int(sys.argv[3]),"--restart" in sys.argv,"--check" in sys.argv)
