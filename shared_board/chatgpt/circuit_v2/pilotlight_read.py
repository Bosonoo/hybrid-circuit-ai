"""PILOTLIGHT. Paired conditional continuation and direct reply from one state.

For an original local arm run python -I -B pilotlight_read.py INPUTS TRIALS 1
For a STORYPORT return add 'port' after the seed. Only unaltered BRIAR Whole.
Active, examiner-controlled changes are recorded separately. No training.
"""
from pathlib import Path
import sys,re,math,time,subprocess
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pilotlight_cases as c
import study_buffer as cache
from study_volumes import split
HISTORIES="bcd178c972c2aaa1a182bbcbd97dbd1306f1e3c3c010a263f9ee5dce18898197"
SIGNALS="496fbaa12d1e388abdc3a116140b643e50740f7c35909ec6908a994c5198413a"
GROUPS=("layers","rivet","rolling","request","own")


def spans(layout):
    assert len(layout)==16 and [g[0]for g in layout[-4:]]==[6144,6144,128,128]
    sizes=[sum(map(sum,layout[:-4])),*map(sum,layout[-4:])]
    assert sum(sizes)==28197 and layout[-2][-1]==1
    return {k:slice(sum(sizes[:j]),sum(sizes[:j+1]))for j,k in enumerate(GROUPS)}


def swap(tensors,direction,mode,cuts):
    own=tensors[direction]
    other=tensors[1-direction]
    if mode=="bare":return own
    if mode=="donor":return other.clone()
    value=own.clone()
    if mode in GROUPS or mode=="raised_swap":
        part=cuts["request"if mode=="raised_swap"else mode]
        value[:,part]=other[:,part]
    if mode in ("raise","raised_swap"):value[:,cuts["request"].stop-1]=1.
    return value


def distance(pair,clock,cuts,point):
    a,b=pair
    d=a.double()-b.double()
    assert torch.isfinite(d).all()
    terms={}
    for n,idx in cuts.items():
        x=d[:,idx]
        terms[n+"_rms"]=x.square().mean(1).sqrt().tolist()
        if n!="layers":
            y=x[:,:clock.layout[GROUPS.index(n)-5][0]]
            terms[n+"_memory"]=y.square().mean(1).sqrt().tolist()
    for v in pair:
        assert torch.equal(v[:,cuts["request"].stop-1],a[:,cuts["request"].stop-1])
    terms["level"]=a[:,cuts["request"].stop-1].tolist()
    return [dict(j=j,point=point,**{key:v[j]for key,v in terms.items()})for j in range(12)]


def emitted(reply,j):
    pieces=[v for v in reply["ids"][j]if v!=-1]
    ended=pieces[-1]==3
    if ended:pieces.pop()
    assert 3 not in pieces
    if any(v<8 for v in pieces):return None,ended
    return pieces,ended


def classify(reply,j,tok,item,word):
    pieces,ended=emitted(reply,j)
    if pieces is None:return "other"
    text=tok.decode([v-8 for v in pieces])
    if word:
        m=re.search("[A-Za-z]+",text)
        if m is None or (m.end()==len(text)and not ended):return "other"
        text=m[0].lower()
    elif not ended:return "other"
    for who in ("actor","rival"):
        if text==(item[who].lower() if word else item[who]):return who
    return "other"


def follow(clock,logits,state,names,other):
    # For each name measure its full causal log probability. These prefixes
    # are privileged and only run after both free forks have completed.
    N=len(names)
    logp=torch.zeros(N,dtype=torch.float64)
    branch=[next(j for j,(u,v)in enumerate(zip(a,b))if u!=v)for a,b in zip(names,other,strict=True)]
    diff=[None]*N
    clock.buf.copy_(state)
    for j in range(max(map(len,names))):
        wanted=torch.tensor([v[j]if len(v)>j else 0 for v in names])
        assert torch.isfinite(logits).all()
        step=logits.double().log_softmax(-1)[torch.arange(N),wanted]
        logp+=step*(wanted>0)
        for i,j0 in enumerate(branch):
            if j!=j0:continue
            row=logits[i].double()
            truth=row[names[i][j]]
            delta=float(truth-row[other[i][j]])
            diff[i]=dict(branch=j,margin=delta,rank=1+int((row>truth).sum()),
                         tie=int((row==truth).sum())-1,prob=math.exp(float(step[i])))
        clock.x[:,0].copy_(wanted)
        nxt=clock.one()
        clock.buf.copy_(nxt[:,4096:])
        logits=nxt[:,:4096].cpu().clone()
        clock.ticks+=1
    return logp.tolist(),diff


def answer_pair(clock,start,last,ask,mask,items,tok,ids,reverse):
    from seafold_read import answer,freeze
    keep=freeze(start)
    logits,final=clock.advance(last,start)
    after=freeze(final)
    if reverse:
        prompt,_=answer(clock,mask,ask,final)
        draft,track=answer(clock,mask,last,start)
    else:
        draft,track=answer(clock,mask,last,start)
        prompt,_=answer(clock,mask,ask,final)
    assert draft["start"]==after and keep==freeze(start)
    actor=[ids(v["actor"])for v in items]
    rival=[ids(v["rival"])for v in items]
    left,scores=follow(clock,logits,final,actor,rival)
    right,_=follow(clock,logits,final,rival,actor)
    assert after==freeze(final)and keep==freeze(start)
    rows=[]
    for j,row in enumerate(items):
        first=classify(draft,j,tok,row,True)
        check=classify(prompt,j,tok,row,False)
        rows.append(dict(j=j,word=first,ask=check,
            actor_pieces=len(actor[j]),rival_pieces=len(rival[j]),logp=left[j],alternative=right[j],
            first_raw_bad=draft["bad"][j],ask_raw_bad=prompt["bad"][j],**scores[j]))
    return dict(rows=rows,origin=keep,after=after,raw=w.stamp([draft,prompt]),steps=freeze(track))


def measurement(clock,pair,batches,mask,tok,ids,again,guard):
    from seafold_read import answer,freeze
    cuts=spans(clock.layout)
    states={}
    prompt={}
    order=[1,0]if again else[0,1]
    for z in order:
        guard()
        res,_=answer(clock,mask,batches[z]["probe"],None)
        prompt[z]=dict(proof=w.stamp(res),rows=[classify(res,j,tok,pair[j][z],False)for j in range(12)])
        _,states[z]=clock.advance(batches[z]["write"])
    init=(states[0],states[1])
    before=[freeze(g)for g in init]
    ranges=distance(init,clock,cuts,"request")
    trials={}
    for age in (reversed(c.CLOCKS)if again else c.CLOCKS):
        guard()
        sentences=batches[0]["prompt"][age]
        last=[[v[-1]]for v in sentences]
        # Patch before one common piece. Both twins receive the identical input.
        current=[]
        for pre in init:
            _,now=clock.advance([v[:-1]for v in sentences],pre)
            for m,length in (("rolling",6144),("rivet",6144),("request",128)):
                check=slice(cuts[m].start,cuts[m].start+length)
                assert torch.equal(now[:,check],pre[:,check])
            level=cuts["request"].stop-1
            desired=pre[:,level]*torch.tensor([math.exp(-(len(v)-1)/32.)for v in sentences],device=pre.device)
            torch.testing.assert_close(now[:,level],desired,rtol=2e-5,atol=1e-8)
            current.append(now)
        ranges.extend(distance(current,clock,cuts,age))
        before_age=[freeze(g)for g in current]
        answer_at={}
        modes=c.positions(age)
        for mode in (reversed(modes)if again else modes):
            answer_at[mode]={}
            for z in order:
                v=swap(current,z,mode,cuts)
                val=answer_pair(clock,v,last,batches[z]["ask"],mask,[q[z]for q in pair],tok,ids,again)
                answer_at[mode][str(z)]=val
        assert before_age==[freeze(g)for g in current]
        if age=="long":
            assert answer_at["bare"]==answer_at["sham"]
            for z in order:
                donor=answer_at["donor"][str(z)]
                actual=answer_at["bare"][str(1-z)]
                for key in ("origin","after","raw","steps"):assert donor[key]==actual[key]
                for m,n in zip(donor["rows"],actual["rows"],strict=True):
                    assert m["margin"]==-n["margin"]and m["logp"]==n["alternative"]
                    for k in ("word","ask"):
                        assert m[k]==dict(actor="rival",rival="actor",other="other")[n[k]]
        trials[age]=answer_at
    assert before==[freeze(g)for g in init]
    return dict(baseline={str(z):prompt[z]for z in order},trials=trials,
            distance=sorted(ranges,key=lambda v:(v["point"],v["j"])),start=before)


def source_path(out,i,port):
    if port:
        import storyport_read as p
        f,doc=p.placement(out,i,"whole")
        return f,doc["whole"]
    return cache.pin(out,"briar",i,"whole")


def consumer(origin,out,i,port,phase):
    global torch,w
    import briar_read as r
    from briar_read import torch,w
    start=time.monotonic()
    assert phase in ("exam","repeat")
    again=phase=="repeat"
    f,mark=source_path(out,i,port)
    data=sys.stdin.buffer.read(cache.SIZE+1)
    cache.verify(data,mark)
    home=split(origin,cache.mirror(out,f,data))
    dest=home/f"v2pilotlight{i}"
    dest.mkdir(exist_ok=True)
    path=dest/(phase+".json")
    if path.exists():
        assert w.read(path)["proof"]["ref"]["whole"]==mark
        if again:assert w.read(path)["proof"]==w.read(dest/"exam.json")["proof"]
        return
    cache.local_wire(w,f,data)
    if port:
        from storyport_read import source
    else:
        source=r.source
    peaks=[]
    def guard():
        peaks.append(r.guard(home))
        assert time.monotonic()-start<3600 and torch.cuda.max_memory_allocated()<=r.k.LIMIT
    with torch.no_grad():
        guard()
        net,ref=source(home,i,"whole")
        assert ref["whole"]==mark and ref["n"]==1024 and not net.training
        assert net.goal.decay==math.exp(-1./32.)
        ids=r.blue.b.encoder(home)
        tok=r.Tokenizer.from_file(str(home/"v2books/edition1/alphabet.json"))
        mask=torch.tensor(w.read(home/f"v2seafoldcourse{i}"/"queries.json")["legal"],dtype=torch.bool)
        deck=c.examples()
        assert c.check(deck)==HISTORIES
        signals={key:c.make(deck[key],ids)for key in c.KINDS}
        assert c.s.digest(signals)==SIGNALS
        clock=r.Clock(net,"cuda")
        results={}
        for key in (reversed(c.KINDS)if again else c.KINDS):
            results[key]=measurement(clock,deck[key],signals[key],mask,tok,ids,again,guard)
        assert mark==w.flat(net)
        guard()
        proof=dict(ref=ref,clock=clock.proof,mask=w.stamp(mask.tolist()),decisions=results,source=HISTORIES,
            inputs=SIGNALS,calls=clock.ticks,layout=w.stamp(clock.layout),scripts=code())
        if again:assert proof==w.read(dest/"exam.json")["proof"]
        r.note(path,dict(proof=proof,seconds=time.monotonic()-start,peak=torch.cuda.max_memory_allocated(),
                         temperature=max(peaks)))
        print("PILOTLIGHT",i,phase,w.stamp(proof),clock.ticks,flush=True)


def code():
    return {f:cache.sha(Path(__file__).with_name(f+".py").read_bytes())for f in (
        "pilotlight_read","pilotlight_cases","scenecheck_cases","briar_cases","briar_prose","briar_scenes",
        "briar_read","seafold_read","study_buffer","longview_cell","refrain_cell","scriptorium_cell")}


def run(origin,out,i,port):
    from study_yielding import Cooperative
    f,mark=source_path(out,i,port)
    with Cooperative(f)as fdata:data=fdata.read()
    cache.verify(data,mark)
    for phase in ("exam","repeat"):
        cmd=[sys.executable,"-I","-B",str(Path(__file__).resolve()),str(origin),str(out),str(i),
             "port"if port else "local",phase]
        subprocess.run(cmd,check=True,input=data)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize and len(sys.argv)in (4,5,6)
    origin,out=map(Path,sys.argv[1:3])
    i=int(sys.argv[3])
    assert origin==origin.resolve()and out==out.resolve()and origin!=out and i in (1,2,3)
    assert len(sys.argv)==4 or sys.argv[4]in ("port","local")
    use=len(sys.argv)>=5 and sys.argv[4]=="port"
    split(origin,out)
    if len(sys.argv)==6:consumer(origin,out,i,use,sys.argv[5])
    else:run(origin,out,i,use)
