"""FAREBOX. Frozen text-only tests of wording, attention to 'I' and position."""
from pathlib import Path
from itertools import product
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import wayfarer_words as w

BASE=w.PRACTICE[0]
REF={"plain":BASE,"short":w.HELD[5],"everyday":w.HELD[6],"destination":w.HELD[7]}
FORMS={**REF,
    "plural":"We are at {0}. We board {1}. Where do we get off?",
    "plural2":"If we leave {0} on line {1}, what is our destination?",
    "known_long":"Start at {0}. Take {1}. Where next? Which stop?",
    "familiar_ask":"From {0} on {1}. Which stop?",
    "board":"At {0}. Board {1}.",
    "board_ask":"At {0}. Board {1}. Which stop?",
    "board_end":"At {0}. Board {1}. Where do I get off?",
    "last_first":"Where do I get off? From {0} on {1}?",
    "last_end":"From {0} on {1}. Where do I get off?",
    "destination_last":"From {0} on {1}. What is my destination?",
    "destination_first":"What is my destination? From {0} on {1}?",
    "ask_i":"I ask. From {0} on {1}?",
    "ask_we":"We ask. From {0} on {1}?",
    "ask_they":"They ask. From {0} on {1}?",
    "start_i":"I start at {0}. Take {1}.",
    "start_we":"We start at {0}. Take {1}.",
    "start_they":"They start at {0}. Take {1}.",
    "go_i":"I go from {0} on {1}.",
    "go_we":"We go from {0} on {1}.",
    "go_they":"They go from {0} on {1}.",
    "other":"Start at {0}. I take {1}. Which stop?",
    "our":"Start at {0}. We take {1}. Which stop?",
    "all":"Start at {0}. They take {1}. Which stop?"}
for x,y,z in product("iw",repeat=3):
    code="p"+x+y+z
    FORMS[code]=("I"if x=="i"else "We")+" start at {0}. "+("I"if y=="i"else "We")+" board {1}. Where do "+("I"if z=="i"else "we")+" get off?"
for count in (1,2,4,8):
    FORMS["front"+str(count)]=("Which stop? "*count)+"From {0} on {1}?"
    FORMS["back"+str(count)]="From {0} on {1}?"+(" Which stop?"*count)
for count in (1,2,4):
    FORMS["between"+str(count)]="Start at {0}. "+("Which stop? "*count)+"Take {1}."
for token in "KMRT":
    FORMS["swap"+token]=token+REF["everyday"][1:]
assert len(set(FORMS.values()))==len(FORMS)

def audit(ids):
    tests={}
    for name,form in FORMS.items():
        lines=w.turns(ids,form,2)
        width=max(map(len,lines))
        assert len(set(lines))==114 and min(min(p[1:])for p in lines)>0
        tests[name]=[(0,)*(width-len(q))+q for q in lines]
    for control in ("ask","start","go"):
        for p in ("we","they"):
            assert all(a!=b and sum(i!=j for i,j in zip(a,b,strict=True))==1
                    for a,b in zip(tests[control+"_i"],tests[control+"_"+p],strict=True))
    for token in "KMRT":
        assert all(a!=b and sum(i!=j for i,j in zip(a,b,strict=True))==1
               for a,b in zip(tests["everyday"],tests["swap"+token],strict=True))
    for count in (1,2,4,8):
        front,back=(tests[k+str(count)]for k in ("front","back"))
        assert [sum(v!=0 for v in line)for line in front]==[sum(v!=0 for v in line)for line in back]
    for j in range(3):
        for digits in product("iw",repeat=3):
            if digits[j]!="i":continue
            one="p"+"".join(digits)
            two=one[:j+1]+"w"+one[j+2:]
            assert all(sum(i!=j for i,j in zip(a,b,strict=True))==1
                 for a,b in zip(tests[one],tests[two],strict=True))
    return tests

from study_volumes import split
from witness_read import b,Cooperative,spot
import os,time,subprocess

DECK="3761eb3812fb85fd86b35f6fabd8e61f2c63f50f23c1247ea7069fa099cbdf60"
SOURCE="f426751cba8b34edbedf7d99a75d84a543003a769ce1c83ee1d977ced78c4b27"
assert w.c.c.seal(FORMS)==SOURCE and len(FORMS)==50


def measure(src,out,i,a,phase):
    from wayfarer_read import r,h,location,stories,note,guard,torch,reply
    model=r.w
    start=time.monotonic()
    checks=[guard(out)]
    assert 1<=i<=3 and a in ("combined","anchor")and phase in ("exam","repeat")
    src=split(src,out)
    origin=location(out,i,a)
    body=bytearray()
    v=h.verify(origin,i,a,body)
    prior=model.read(origin/"exam.json")["proof"]
    assert prior==model.read(origin/"repeat.json")["proof"] and prior["ref"]["whole"]==v["whole"]
    ids=r.blue.b.encoder(src)
    panels=audit(ids)
    assert w.c.c.seal(panels)==DECK
    run=dict(seed=i,arm=a,data=DECK,forms=SOURCE,writer=v["whole"],code=model.digest(Path(__file__)),
             parent=model.digest(origin/"exam.json"),replay=model.digest(origin/"repeat.json"))
    place=out/f"v2farebox{i}"/a
    place.mkdir(exist_ok=True,parents=True)
    file=place/(phase+".json")
    first=place/"exam.json"
    if file.is_file():
        existing=model.read(file)["proof"]
        assert existing["run"]==run and existing==model.read(first)["proof"]
        return
    answers={}
    with torch.no_grad():
        net=r.model.create(src/f"v2seafoldcourse{i}",i,"open").requires_grad_(False).eval()
        r.blue.fast.enable(False)
        flat=torch.frombuffer(body,dtype=torch.float32)
        index=0
        for p in net.parameters():
            new=index+p.numel()
            p.copy_(flat[index:new].view_as(p))
            index=new
        assert index==model.AMOUNT and model.flat(net)==v["whole"]
        del flat,body
        clock=stories.Clock(net,"cuda")
        assert clock.proof==prior["clock"]["layout"]
        _,mask,alphabet,_,_=stories.prepare(src,i)
        assert ids("I")== (alphabet[8],)
        checked=dict(zip(REF,("0","6","7","8"),strict=True))
        more=[a for a in FORMS if a not in REF]
        order=list(REF)+(more if phase=="exam"else more[::-1])
        for j,name in enumerate(order):
            values=reply(clock,panels[name],mask)
            answers[name]=values
            if name in checked:
                base=prior["panels"][checked[name]]
                assert base["question"]==w.c.c.seal(panels[name]) and base["reply"]==values
            if j%8==0:
                checks.append(guard(out))
                assert time.monotonic()-start<7200
        assert model.flat(net)==v["whole"]and torch.cuda.max_memory_allocated()<=13*2**29
    lengths={n:[sum(k>0 for k in row)-3 for row in x]for n,x in panels.items()}
    proof=dict(run=run,ticks=clock.ticks,letters=alphabet,answers=answers,lengths=lengths)
    if phase=="repeat":assert proof==model.read(first)["proof"]
    checks.append(guard(out))
    note(file,dict(proof=proof,maximum=max(checks),seconds=time.monotonic()-start))
    print("FAREBOX",i,a,phase,clock.ticks,model.stamp(proof),flush=True)


def job(src,out,key,include):
    n,a=key.split("/")
    i=int(n)
    assert i in (1,2,3) and a in ("combined","anchor")
    f,mark=spot(out,"words",i,a)
    if "MIDLINE_COPY"in os.environ:
        import study_twin
        other=Path(os.environ["MIDLINE_COPY"])
        study_twin.valid(out,other)
        raw=study_twin.twin(out,other,f)
    else:
        with Cooperative(f)as handle:raw=handle.read()
    b.verify(raw,mark)
    group=[("farebox","given")]
    if include:group=[("witness_read","child"),("onward","received")]+group
    for name,verb in group:
        path=Path(__file__).with_name(name+".py")
        for phase in ("exam","repeat"):
            cmd=[sys.executable,"-I","-B",str(path),str(src),str(out),verb,phase,n,a]
            subprocess.run(cmd,input=raw,check=True,timeout=7200)
            b.verify(raw,mark)
            assert (f,mark)==spot(out,"words",i,a)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    src=Path(sys.argv[1])
    if sys.argv[2:]==["check"]:
        import worldschool_balance as wb
        tests=audit(wb.encoder(src))
        assert w.c.c.seal(tests)==DECK
        print("FAREBOX deck",len(tests),DECK)
    else:
        out=Path(sys.argv[2])
        assert src==src.resolve()and out==out.resolve()and out==Path(os.environ["CIRCUIT_V2_HOME"])
        split(src,out)
        family=sys.argv[3]
        if family=="given":
            phase,n,a=sys.argv[4:]
            f,mark=spot(out,"words",int(n),a)
            raw=sys.stdin.buffer.read(b.SIZE+1)
            b.verify(raw,mark)
            measure(src,b.mirror(out,f,raw),int(n),a,phase)
        else:
            assert family in ("all","only") and len(sys.argv)>=5
            for key in sys.argv[4:]:job(src,out,key,family=="all")
