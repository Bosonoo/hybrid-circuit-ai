"""ONWARD. Ask the traveller a second question about the place it just reached.

python -I -B onward.py check
python -I -B onward.py INPUTS TRIALS 1/combined 1/anchor
Each job verifies the returned weights. Missing original WAYFARER exams run first.
Optional MIDLINE_COPY may point at the verified local duplicate of seed 1.
"""
from pathlib import Path
from collections import defaultdict
import time,os,sys,subprocess
sys.path.insert(0,str(Path(__file__).resolve().parent))
import tramline_cases as t
import witness_read as witness
from witness_read import split,b,Cooperative

ARMS=("combined","anchor")
ASK=("From there on {}?","Take {} from that stop. Which stop?")
INTERRUPT="Only read this. Neither type nor draw."
FREE=("first","there","take","interrupted")
BRANCH=(*FREE,"echo","live","separate","empty0","empty1","true0","true1","other0","other1")


def cases():
    legs=t.seats()[2]
    options=defaultdict(list)
    for i,(x,y,m)in enumerate(legs):
        for j,(u,v,w)in enumerate(legs):
            if m!=u or len({x,m,w})<3 or y==v:continue
            options[x,v].append((i,j))
    assert sum(map(len,options.values()))==488
    done=[]
    for x,v in sorted(options):
        group=sorted(options[x,v])
        for j in range(0,len(group)-1,2):
            a,b1=group[j:j+2]
            first,other=legs[a[0]],legs[b1[0]]
            assert first[0]==other[0]==x and first[1]!=other[1]and first[2]!=other[2]
            assert legs[a[1]][1]==legs[b1[1]][1]==v and legs[a[1]][2]!=legs[b1[1]][2]
            done.extend((a,b1))
    assert len(done)==len(set(done))==270
    return done


def label(code):
    return t.LETTERS[code]


def named(m,y):
    return t.QUESTIONS[0].format(label(m),label(y).lower())


def prompt(ids,text,reset=False):
    return ([0]if reset else [])+[1,*ids(text),3,2]


def parse(row,alphabet):
    raw,rt,x,xt,y,yt=row
    if xt or yt:return -3
    if x==3:return -2
    if x not in alphabet or y!=3:return -1
    return alphabet.index(x)


def reply(clock,mask,prompts,state=None):
    from tramline_read import choice,torch
    p,st=clock.advance(prompts,state)
    raw,rt=choice(p)
    token,tt=choice(p.masked_fill(~mask,-torch.inf))
    after,down=clock.advance([[v]for v in token.tolist()],st.clone())
    last,lt=choice(after.masked_fill(~mask,-torch.inf))
    assert torch.isfinite(p).all()and torch.isfinite(after).all()
    _,tail=clock.advance([[x]for x in last.tolist()],down.clone())
    # An early stop is a full turn. Never consume a fictitious second piece.
    post=torch.where(token.eq(3).to(down.device)[:,None],down,tail)
    trace=torch.stack([raw,rt,token,tt,last,lt],1).tolist()
    return trace,st,post


def batch(clock,mask,ids,alphabet,block,archive,reverse):
    from seafold_read import freeze,answer
    legs=t.seats()[2]
    lines=t.pack(ids,2,0)
    first=[list(lines[j])for j,k in block]
    service=[legs[k][1]for j,k in block]
    there=[[prompt(ids,f.format(label(y).lower()))for y in service]for f in ASK]
    for group in there:
        assert all(q==group[j^1]for j,q in enumerate(group))
    responses,st,state=reply(clock,mask,first)
    assert all(row==archive[i]for row,(i,k)in zip(responses,block,strict=True))
    history={"first":responses}
    mark=freeze(state)
    def use(lane,p,x):
        rows,_,_=reply(clock,mask,p,x.clone()if x is not None else None)
        history[lane]=rows
    for k in ((1,0)if reverse else (0,1)):
        use(FREE[k+1],there[k],state)
    again,origin,post=reply(clock,mask,first)
    assert again==responses and freeze(post)==mark and freeze(st)==freeze(origin)
    sham,_,_=reply(clock,mask,there[0],post.clone())
    assert sham==history["there"]
    inter,nextstate=answer(clock,mask,[prompt(ids,INTERRUPT)for v in block],state.clone())
    use("interrupted",there[0],nextstate)
    # Diagnostic of re-presenting a single station just emitted. Any failure
    # to emit a station and a stop is always ineligible. No truth substitution.
    received=[parse(v,alphabet)for v in responses]
    ref=[prompt(ids,named(x,y)if x>=0 else ASK[0].format(label(y).lower()))
         for x,y in zip(received,service,strict=True)]
    use("echo",ref,state)
    for k in ((1,0)if reverse else (0,1)):
        use("empty"+str(k),[[0]+q for q in there[k]],None)
    assert freeze(state)==mark
    # Gold branches are scored separately and can never produce free credit.
    expected=[legs[k][0]for j,k in block]
    for j in range(len(block)):assert expected[j]!=expected[j^1]
    explicit=[prompt(ids,named(m,y))for m,y in zip(expected,service,strict=True)]
    use("live",explicit,state)
    use("separate",[[0]+p for p in explicit],None)
    for swap in ((1,0)if reverse else (0,1)):
        tape=[[alphabet[expected[j^swap]],3]for j in range(len(block))]
        _,fresh=clock.advance(tape,st.clone())
        for k in ((1,0)if reverse else (0,1)):
            use(("other"if swap else "true")+str(k),there[k],fresh)
    for j,v in enumerate(received):
        if v==expected[j]:
            assert history["live"][j]==history["echo"][j]
            assert all(history[FREE[k+1]][j]==history["true"+str(k)][j]for k in (0,1))
    assert freeze(state)==mark and set(history)==set(BRANCH)
    return [dict(replies={k:history[k][j]for k in BRANCH},
             interrupt=seq[:seq.index(-1)]if -1 in seq else seq,
             saved=freeze(state[j]))for j,seq in enumerate(inter["ids"])]


def run(src,trial,i,a,phase):
    import wayfarer_read as reader
    from wayfarer_read import torch,w,guard,r,h,stories,note
    start=time.monotonic()
    init=guard(trial)
    d=reader.location(trial,i,a)
    assert a in ARMS and phase in ("exam","repeat")
    home=split(src,trial)
    tag=trial/f"v2onward{i}"/a
    tag.mkdir(parents=True,exist_ok=True)
    file=tag/(phase+".json")
    dest=tag/"exam.json"
    data=bytearray()
    prior=h.verify(d,i,a,data)
    first=w.read(d/"exam.json")["proof"]
    assert first==w.read(d/"repeat.json")["proof"]and first["ref"]["whole"]==prior["whole"]
    cfg=dict(writer=prior["whole"],seed=i,arm=a,source=w.digest(d/"exam.json"),
             prior=w.digest(d/"repeat.json"),deck=t.c.seal(cases()),code=w.digest(Path(__file__)),
             script=w.stamp(first["scripts"]),model=w.stamp(w.code()))
    if file.exists():
        q=w.read(file)["proof"]
        assert q["config"]==cfg and q==w.read(dest)["proof"]
        return
    with torch.no_grad():
        net=r.model.create(home/f"v2seafoldcourse{i}",i,"open").requires_grad_(False).eval()
        r.blue.fast.enable(False)
        flat=torch.frombuffer(data,dtype=torch.float32)
        off=0
        for p in net.parameters():
            p.copy_(flat[off:off+p.numel()].view(p.shape))
            off+=p.numel()
        assert off==w.AMOUNT and w.flat(net)==prior["whole"]
        del flat,data
        clock=stories.Clock(net,"cuda")
        assert clock.proof==first["clock"]["layout"]
        _,mask,letters,_,_=stories.prepare(home,i)
        ids=r.blue.b.encoder(home)
        order=cases()
        tickets=first["panels"]["0"]["reply"]
        tests=[None]*len(order)
        repeat=phase=="repeat"
        checks=[init]
        slots=list(range(0,len(order),12))
        for j in reversed(slots)if repeat else slots:
            block=order[j:j+12]
            length=len(block)
            assert length%2==0
            full=block+block[:2]*((12-length)//2)
            out=batch(clock,mask,ids,letters,full,tickets,repeat)
            tests[j:j+length]=out[:length]
            if j%60==0:
                checks.append(guard(trial))
                assert time.monotonic()-start<7200
        assert all(tests)and w.flat(net)==prior["whole"]
        assert torch.cuda.max_memory_allocated()<=13*2**29
        proof=dict(config=cfg,alphabet=letters,ticks=clock.ticks,records=tests)
        if repeat:assert proof==w.read(dest)["proof"]
        checks.append(guard(trial))
        note(file,dict(proof=proof,seconds=time.monotonic()-start,maximum=max(checks)))
        print("ONWARD",i,a,phase,clock.ticks,w.stamp(proof),flush=True)


def supervise(src,out,job):
    n,a=job.split("/")
    i=int(n)
    assert a in ARMS and i in (1,2,3)
    f,h=witness.spot(out,"words",i,a)
    if "MIDLINE_COPY"in os.environ:
        import study_twin
        alt=Path(os.environ["MIDLINE_COPY"])
        study_twin.valid(out,alt)
        raw=study_twin.twin(out,alt,f)
    else:
        with Cooperative(f)as reader:raw=reader.read()
    b.verify(raw,h)
    code=Path(__file__).resolve()
    for program,verb in ((code.with_name("witness_read.py"),"child"),(code,"received")):
        for phase in ("exam","repeat"):
            cmd=[sys.executable,"-I","-B",str(program),str(src),str(out),verb,phase,n,a]
            subprocess.run(cmd,input=raw,check=True,timeout=7200)
            b.verify(raw,h)
            assert (f,h)==witness.spot(out,"words",i,a)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if sys.argv[1:]==["check"]:
        print("ONWARD",t.c.seal(cases()))
        sys.exit()
    src,out=map(Path,sys.argv[1:3])
    assert src.resolve()==src and out.resolve()==out and out==Path(os.environ["CIRCUIT_V2_HOME"])
    split(src,out)
    if sys.argv[3]=="received":
        phase,n,a=sys.argv[4:]
        f,h=witness.spot(out,"words",int(n),a)
        raw=sys.stdin.buffer.read(b.SIZE+1)
        b.verify(raw,h)
        run(src,b.mirror(out,f,raw),int(n),a,phase)
    else:
        for job in sys.argv[3:]:supervise(src,out,job)
