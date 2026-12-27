"""UNDERSTORY. The first word, action and consequence at the same point of two drafts.

Run locally after PILOTLIGHT with the same arguments. Examiner-supplied openings
are separate from free generation. No input labels for the writer.
"""
from pathlib import Path
import sys, re, time, subprocess
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pilotlight_read as p
from pilotlight_read import c,cache,split
import incharacter_cases as words
import incharacter_grade as grade

KINDS=("free","self","given","third","first","twin")
CUT=416
CAP=512


def cuts(pieces,decode,limit=CUT):
    """Return the exact two in-stream token offsets. No retokenisation."""
    string=decode(pieces[:limit])
    ends=[m.end() for m in re.finditer("\n\n",string)]
    result=[]
    for end in ends[1:3]:
        prefix=string[:end]
        lo,hi=0,min(len(pieces),limit)
        while lo<hi:
            m=(lo+hi)//2
            if len(decode(pieces[:m]))<end:lo=m+1
            else:hi=m
        result.append(lo if decode(pieces[:lo])==prefix else 0)
    return (result+[0,0])[:2]


def openings(batch,z,free,decode):
    # This routine takes only the words actually shown and generated,
    # and the fixed anonymous prose. It never looks at the answer key.
    result={k:[]for k in KINDS[1:]}
    for j,given in enumerate(batch[z]["prompt"]["long"]):
        own=free[z][j]
        alt=free[1-z][j]
        split,stop=cuts(own,decode)
        _,end=cuts(alt,decode)
        second,total=cuts(given,decode,len(given))
        assert total==len(given) and 0<second<total
        first,third=given[:second],given[second:]
        result["self"].append(own[:stop])
        result["given"].append(given)
        result["third"].append(own[:split]+third if split else [])
        result["first"].append(first+own[split:stop] if split and stop else [])
        result["twin"].append(alt[:end])
    return result


def content(seq):
    cut=seq.index(3) if 3 in seq else len(seq)
    assert all(v==-1 for v in seq[cut+1:])
    assert cut<len(seq)or seq
    assert all(8<=v<4096 for v in seq[:cut])
    return seq[:cut],int(cut<len(seq))


def decode(tok,seq):
    return tok.decode([n-8 for n in seq])


def describe(card,beginning,reply,tok):
    import briar_grade as g
    pieces,ended=content(reply)
    bare=decode(tok,pieces)
    # Without a stop, drop a possible word fragment at the far boundary.
    text=bare if ended else re.sub(r"[a-zA-Z]+$","",bare)
    w=words.words(text)
    start=words.words(decode(tok,beginning))
    actor,rival=card["worker"].lower(),card["other"].lower()
    lines=grade.sentences(text)
    actions=g.action(card,lines)
    right=any(q[2]==1 for q in actions)
    wrong=any(q[2]==2 for q in actions)
    event=any(q[2]==1 and q[3] for q in actions)
    first=p.classify(dict(ids=[reply[:12]]),0,tok,dict(actor=actor,rival=rival),True)
    return dict(valid=1,source=len(beginning),early=int(actor in start),
                early_rival=int(rival in start),early_tool=int(card["tool"] in start),
                stop=ended,length=len(pieces),worker=int(actor in w),other=int(rival in w),
                name=int(first=="actor"),opposite=int(first=="rival"),tool=int(card["tool"]in w),
                effect=int(card["effect"]in w),right=int(right),wrong=int(wrong),mixed=int(right and wrong),
                action=int(right and not wrong),event=int(event and not wrong),
                wrote=cache.sha(bytes(str(pieces),"ascii")),seen=cache.sha(bytes(str(beginning),"ascii")))


def story(clock,mask,lines,state,count):
    from seafold_read import torch,freeze
    assert count in (CAP,96)
    logits,state=clock.advance(lines,state)
    initial=freeze(state)
    data=[]
    hidden=[]
    live=torch.ones(12,dtype=torch.bool)
    for _ in range(count):
        if not live.any():break
        assert torch.isfinite(logits).all()
        choice=logits.masked_fill(~mask,-torch.inf).argmax(-1)
        assert mask[choice].all()
        hidden.append(live&~mask[logits.argmax(-1)])
        data.append(torch.where(live,choice,-1))
        clock.x[:,0].copy_(choice)
        values=clock.one()
        state=torch.where(live[:,None].to(state.device),values[:,4096:],state)
        clock.buf.copy_(state)
        logits=values[:,:4096].cpu().clone()
        clock.ticks+=1
        live=live&choice.ne(3)
    return dict(initial=initial,end=freeze(state),ids=torch.stack(data,1).tolist(),
                bad=torch.stack(hidden,1).sum(1).tolist())


def examination(clock,batches,tok,mask,again,check):
    from seafold_read import freeze
    # No actor, role, instrument, examiner or target labels are accepted.
    result={}
    order=[1,0]if again else[0,1]
    for k in (reversed(c.KINDS)if again else c.KINDS):
        batch=batches[k]
        runs={z:{}for z in order}
        states={}
        free={}
        for z in order:
            check()
            request=batch[z]["write"]
            last=[[v[-1]]for v in request]
            _,init=clock.advance([v[:-1]for v in request])
            _,state=clock.advance(last,init)
            val=story(clock,mask,last,init,CAP)
            assert val["initial"]==freeze(state)
            free[z]=[content(q)[0]for q in val["ids"]]
            states[z]=state
            runs[z]["free"]=val
        for z in order:
            initial=freeze(states[z])
            samples=openings(batch,z,free,lambda a:decode(tok,a))
            for mode in (reversed(KINDS[1:])if again else KINDS[1:]):
                check()
                # Dummies run to preserve batch arithmetic. Exclude even their
                # attempted answer from the interpretation of a missing boundary.
                requests=[v or [2] for v in samples[mode]]
                value=story(clock,mask,requests,states[z],96)
                assert initial==freeze(states[z])
                runs[z][mode]=value
        result[k]={str(z):runs[z]for z in order}
    return result


def measure(raw,batches,tok,earlier):
    results=[]
    for key in c.KINDS:
        cards=[c.s.short(key,z)for z in range(2)]
        free=[[content(v)[0]for v in raw[key][str(z)]["free"]["ids"]]for z in (0,1)]
        for z in (0,1):
            samples=openings(batches[key],z,free,lambda a:decode(tok,a))
            samples["free"]=[[]for _ in range(12)]
            for j,item in enumerate(cards[z]):
                views=raw[key][str(z)]
                match=c.s.digest(item)
                base=None
                for mode in KINDS:
                    begin=samples[mode][j]
                    reply=views[mode]["ids"][j]
                    tag=dict(panel=key,z=z,j=j,mode=mode,card=match)
                    if not begin and mode!="free":
                        assert base is not None
                        row={h:0 for h in base}
                        row.update(seen="0"*64,wrote="0"*64)
                    else:
                        r=describe(item,begin,reply,tok)
                        if mode=="free":base=r
                        row=dict(**r,bad=views[mode]["bad"][j])
                        if mode=="given":
                            prior=earlier[key]["trials"]["long"]["bare"][str(z)]["rows"][j]
                            assert (r["name"],r["opposite"])==(int(prior["word"]=="actor"),int(prior["word"]=="rival"))
                        if mode=="self":
                            at=len(begin)
                            ids=views["free"]["ids"][j]
                            assert [v for v in ids[at:at+96]if v!=-1]==[v for v in reply if v!=-1]
                    row.setdefault("bad",0)
                    results.append(dict(**tag,**row))
    return results


def scripts():
    return {n:cache.sha(Path(__file__).with_name(n+".py").read_bytes())for n in (
        "understory","pilotlight_read","pilotlight_cases","scenecheck_cases","briar_grade",
        "briar_read","study_buffer","seafold_read","incharacter_grade","incharacter_cases")}


def consume(src,out,i,port,stage):
    import briar_read as r
    from briar_read import torch,w
    started=time.monotonic()
    assert stage in ("exam","repeat")
    f,mark=p.source_path(out,i,port)
    data=sys.stdin.buffer.read(cache.SIZE+1)
    cache.verify(data,mark)
    home=split(src,cache.mirror(out,f,data))
    dest=home/f"v2understory{i}"
    dest.mkdir(exist_ok=True)
    report=dest/(stage+".json")
    old=home/f"v2pilotlight{i}"
    a,b=(w.read(old/(part+".json"))["proof"] for part in ("exam","repeat"))
    assert a==b and a["scripts"]==p.code()and mark==a["ref"]["whole"]
    earlier=w.stamp(a)
    again=stage=="repeat"
    if report.exists():
        check=w.read(report)["proof"]
        assert check["ref"]==a["ref"]and check["scripts"]==scripts()and check["pilot"]==earlier
        assert not again or check==w.read(dest/"exam.json")["proof"]
        return
    cache.local_wire(w,f,data)
    if port:from storyport_read import source
    else:source=r.source
    heat=[]
    def guard():
        heat.append(r.guard(home))
        assert time.monotonic()-started<3600 and torch.cuda.max_memory_allocated()<=r.k.LIMIT
    with torch.no_grad():
        guard()
        net,ref=source(home,i,"whole")
        assert ref==a["ref"] and mark==w.flat(net)
        clock=r.Clock(net,"cuda")
        ids=r.blue.b.encoder(home)
        tok=r.Tokenizer.from_file(str(home/"v2books/edition1/alphabet.json"))
        mask=torch.tensor(w.read(home/f"v2seafoldcourse{i}"/"queries.json")["legal"],dtype=torch.bool)
        assert w.stamp(mask.tolist())==a["mask"]and clock.proof==a["clock"]
        q=c.examples()
        assert c.check(q)==p.HISTORIES
        packets={k:c.make(q[k],ids)for k in c.KINDS}
        assert c.s.digest(packets)==p.SIGNALS
        visible={k:[{n:x[n]for n in ("write","prompt")}for x in batches]for k,batches in packets.items()}
        runs=examination(clock,visible,tok,mask,again,guard)
        all_rows=measure(runs,visible,tok,a["decisions"])
        guard()
        assert w.flat(net)==mark
        path=dest/"tapes.json"
        if not again and not path.exists():r.note(path,runs)
        assert w.read(path)==runs
        proof=dict(ref=ref,pilot=earlier,tapes=w.digest(path),signals=p.SIGNALS,scripts=scripts(),
                   mask=a["mask"],steps=clock.ticks,clock=clock.proof,rows=all_rows)
        if again:assert proof==w.read(dest/"exam.json")["proof"]
        r.note(report,dict(proof=proof,seconds=time.monotonic()-started,peak=torch.cuda.max_memory_allocated(),
                           temperature=max(heat)))
        print("UNDERSTORY",i,stage,w.stamp(proof),clock.ticks,flush=True)


if __name__=="__main__":
    from study_yielding import Cooperative
    assert sys.flags.isolated and not sys.flags.optimize and len(sys.argv)in (4,5,6)
    src,out=map(Path,sys.argv[1:3])
    i=int(sys.argv[3])
    assert src==src.resolve() and out==out.resolve() and i in (1,2,3)
    assert len(sys.argv)==4 or sys.argv[4]in ("local","port")
    port=len(sys.argv)>4 and sys.argv[4]=="port"
    if len(sys.argv)==6:consume(src,out,i,port,sys.argv[5])
    else:
        f,mark=p.source_path(out,i,port)
        with Cooperative(f)as inp:data=inp.read()
        cache.verify(data,mark)
        for stage in ("exam","repeat"):
            cmd=[sys.executable,"-I","-B",str(Path(__file__).resolve()),str(src),str(out),str(i),
                 "port"if port else "local",stage]
            subprocess.run(cmd,input=data,check=True)
