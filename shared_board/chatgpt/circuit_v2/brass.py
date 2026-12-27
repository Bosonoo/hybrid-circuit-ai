"""BRASS. Isolate parts of a 52M language circuit after the 32k Combined course.

No optimisation, hypothesis-to-prompt switch, live use, saving or export of weights.
Each test setting uses one model. Original learned parameters and tensors are
compared only by the examiner. No answers enter the recurrent transition.
"""
from pathlib import Path
from collections import Counter,defaultdict
import gc,math,os,sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
from test_brass_public import ARMS,GROUPS,MIX,RESTORE,OLD,ENC,flags,stamp,grade
import wayfarer_read as way
from wayfarer_read import r,w,torch
from study_yielding import Volume
from study_volumes import split
import study_twin

COHORT = "combined"


def code():
    return {k:w.digest(Path(__file__).with_name(k+".py")) for k in
            ("brass","test_brass_public","crosstown_read","crosstown_core","worldschool_read",
             "wayfarer_read","wayfarer_words","wayfarer_pack","blueleaf_read","tramline_read",
             "seafold_wire","seafold_read","seafold_verify","study_volumes","study_twin","study_yielding")}


def group(name):
    if name=="base.embedding.weight":
        return "alphabet"
    if name.startswith(("goal.","trace.")):
        return "traces"
    if name.startswith("base.layers."):
        if name.endswith((".lag",".leak")):return "clocks"
        assert name.endswith((".drive.weight",".port.weight",".mix.weight",".back.weight"))
        return "matrix"
    assert name.startswith("base.") and name[5:] in (
        "slow","address.weight","contacts.weight","rate.weight","couple.weight",
        "fan.weight","probe.weight","intensity.weight","spread.weight")
    return "banks"


def layout(net):
    counts=Counter()
    names={}
    for name,p in net.named_parameters():
        g=group(name)
        counts[g]+=p.numel()
        names[name]=g
    assert counts==GROUPS and sum(counts.values())==w.AMOUNT
    return names


def setup(net,raw):
    before,after=[],[]
    order=layout(net)
    second=torch.frombuffer(raw,dtype=torch.float32)
    offset=0
    for name,p in net.named_parameters():
        before.append(p.detach().clone())
        target=second[offset:offset+p.numel()].view(p.shape)
        after.append(target.to(p.device,copy=True))
        offset+=p.numel()
    assert second.numel()==w.AMOUNT==offset
    return list(order.values()),before,after


def scales(bank):
    bins=defaultdict(lambda:[0.,0.,0.,0.])
    for g,v,u in zip(*bank,strict=True):
        x,y=v.double(),u.double()
        terms=[x.square().sum(),y.square().sum(),(y-x).square().sum(),(x*y).sum()]
        for j,z in enumerate(terms):
            bins[g][j]+=float(z)
    return {g:dict(part=g,size=GROUPS[g],old=math.sqrt(x),new=math.sqrt(y),
                   delta=math.sqrt(d),cosine=c/math.sqrt(x*y)) for g,(x,y,d,c) in bins.items()}


def place(net,bank,a):
    assert a in ARMS
    for p,g,x,y in zip(net.parameters(),*bank,strict=True):
        assert not p.requires_grad
        if a in MIX and 0<MIX[a]<16:
            torch.lerp(x,y,MIX[a]/16,out=p)
        elif a=="open" or g in RESTORE.get(a,()):
            p.copy_(x)
        else:
            p.copy_(y)
    return w.flat(net)


def fixtures(home,i):
    book=w.read(home/f"v2seafoldcourse{i}"/"queries.json")
    mask=torch.tensor(book["legal"],dtype=torch.bool)
    tok=r.Tokenizer.from_file(str(home/"v2books/edition1/alphabet.json"))
    ids=r.blue.b.encoder(home)
    letters=way.forms.c.stations(ids)
    gold=[letters[k] for k in way.forms.c.labels("decay")[2]]
    panels={"0":way.forms.c.pack(ids,2,0),**dict(way.queries(ids))}
    assert mask[letters].all() and mask[3] and len(gold)==114 and set(panels)==set(map(str,range(9)))
    deck=r.blue.data.cases.dataset()
    assert r.blue.data.cases.digest(deck)==r.blue.data.DECK
    prompts=r.blue.prepare(ids,deck)
    changed=[dict(row,turns=[[q,"unrelated"] for q,_ in row["turns"]]) for row in deck]
    assert r.blue.prepare(ids,changed)==prompts
    proof=stamp([panels,deck,prompts,book["legal"],book["retained"]])
    return (panels,deck,prompts,book,mask,tok,gold,proof)


def pins(home,out,i):
    d=way.location(out,i,COHORT)
    original=home/f"v2blueleaf{i}"/"parent"
    separate=out/f"v2calico{i}"/"parent"
    def proofs(root,prefix=""):
        a,b=(w.read(root/f"{prefix}{k}.json")["proof"] for k in ("exam","repeat"))
        assert a==b
        return a
    q=proofs(d)
    known=proofs(original,"ordinary0_")
    assert q["ref"]["parent"]==known["whole"]==w.PARENTS[i-1]
    assert q["ref"]["whole"]==w.read(d/"return.json")["whole"]
    assert q["ref"]["fit"]==w.digest(d/"fit.json")
    assert q["old_file"]==w.digest(d/"old.json")
    for k,v in q["scripts"].items():
        assert v==w.digest(Path(__file__).with_name(k+".py"))
    daily=proofs(d,"ordinary32000_")
    assert daily["whole"]==q["ref"]["whole"] and stamp(daily)==q["ordinary_proof"]
    for folder,a,n in ((d,daily,32000),(original,known,0)):
        assert a["file"]==w.digest(folder/f"ordinary{n}_answers.json")
    prior=proofs(separate)
    early=w.read(separate/"outputs.json")
    assert prior["writer"]==w.PARENTS[i-1] and prior["responses"]==stamp(early)
    refs={"open":dict(writer=known["whole"],legacy=stamp(early["older"]),daily=known["history"]),
          "combined":dict(writer=daily["whole"],legacy=stamp(w.read(d/"old.json")),daily=daily["history"])}
    refs["combined"]["routes"]=stamp(q["panels"])
    assert len(q["panels"])==9
    return d,refs


def visit(clock,mask,tok,deck,prompts,again,check):
    logs={}
    for j in (range(15,-1,-1) if again else range(16)):
        if j%8==0:check()
        trace,answers=[],[]
        state=None
        for x in prompts[j]:
            reply,state=r.blue.answer(clock,mask,x,state)
            trace.append(reply)
            answers.append(list(r.blue.decode(reply,tok,mask,12)))
        rows=[r.blue.judge(z,t) for z,t in zip(deck[12*j:12*j+12],zip(*answers),strict=True)]
        logs[str(j)]=dict(rows=rows,trace=trace)
    return logs


def evaluate(net,i,a,mark,fixed,again,check):
    panels,deck,prompts,book,mask,tok,gold,pin=fixed
    clock=r.Clock(net,"cuda")
    def replies():
        z={}
        for k in (reversed(panels) if again else panels):
            x=panels[k]
            reply=way.reply(clock,x,mask)
            z[k]=dict(question=way.forms.c.c.seal(x),reply=reply,score=way.test(reply,gold))
        return z

    def old():
        return r.blue.old.evaluate(clock,book,tok,mask,[],again)

    def daily():
        return visit(clock,mask,tok,deck,prompts,again,check)

    if again:
        y,t,p=daily(),old(),replies()
    else:
        p,t,y=replies(),old(),daily()
    results=[]
    for n in range(9):
        z=p[str(n)]
        cols=[way.test([v],[k]) for v,k in zip(z["reply"],gold,strict=True)]
        assert all(sum(r0[k] for r0 in cols)==v for k,v in z["score"].items())
        fields=("chosen","raw","ended","complete","premature","ties")
        binary={v:flags([row[k] for row in cols]) for v,k in zip(ENC,fields,strict=True)}
        results.append(dict(seed=i,variation=a,form=n,**binary,proof=stamp(z)))
    visits=[v for j in range(16) for v in y[str(j)]["rows"]]
    allv=r.blue.totals(y)["all"]
    earlier={"old_"+k:flags([v["exact"] for v in t["old"] if v["task"]==k]) for k in OLD}
    info=dict(seed=i,variation=a,writer=mark,prompts=pin,layout=clock.proof,
              daily=stamp(y),legacy=stamp(t),routes=stamp(p),ticks=clock.ticks,
              complete=flags([v["complete"] for v in visits]),unsafe=flags([v["unwanted"]>0 for v in visits]),
              blocked=allv["blocked"],unwanted=allv["unwanted"],**earlier)
    assert w.flat(net)==mark and allv["complete"]==info["complete"].count("1")
    return dict(tasks=info,routes=results)


def assert_controls(trials,refs):
    for k,expected in refs.items():
        for name,value in expected.items():
            assert trials[k]["tasks"][name]==value,(k,name)


@torch.no_grad()
def run(home,out,i,phase,fast=None):
    reverse=phase=="repeat"
    assert phase in ("exam","repeat")
    root=out/f"v2brass{i}"
    assert root.resolve()==root and not (root/f"{phase}.json").exists()
    root.mkdir(exist_ok=True)
    start=time.monotonic()
    heat=[]
    def check():
        heat.append(way.guard(out))
        assert time.monotonic()-start<=7200 and torch.cuda.max_memory_allocated()<=13*2**29
    check()
    torch.cuda.reset_peak_memory_stats()
    if fast:
        study_twin.valid(out,fast)
    parent=study_twin.volume(out,fast) if fast else Volume(out)
    d,refs=pins(home,parent,i)
    raw=bytearray()
    header=way.h.verify(d,i,COHORT,raw)
    net=r.model.create(home/f"v2seafoldcourse{i}",i,"open").requires_grad_(False).eval()
    r.blue.fast.enable(False)
    saved=setup(net,raw)
    del raw
    amounts=scales(saved)
    fixed=fixtures(home,i)
    tests={}
    for k in (reversed(ARMS) if reverse else ARMS):
        check()
        h=place(net,saved,k)
        if k in refs:assert refs[k]["writer"]==h
        tests[k]=evaluate(net,i,k,h,fixed,reverse,check)
        gc.collect()
        torch.cuda.empty_cache()
        print("BRASS",i,phase,k,round(time.monotonic()-start,1),flush=True)
    assert_controls(tests,refs)
    proof=dict(seed=i,delivery=stamp(header),scripts=code(),anchors=refs,norms=amounts,tests=tests)
    if reverse:assert proof==w.read(root/"exam.json")["proof"]
    check()
    print(way.note(root/f"{phase}.json",dict(proof=proof,seconds=time.monotonic()-start,
          degrees=max(heat),peak=torch.cuda.max_memory_allocated())),flush=True)


def main(src,out,i,phase):
    assert src==src.resolve() and out==out.resolve()==Path(os.environ["CIRCUIT_V2_HOME"])
    assert i in (1,2,3)
    split(src,out)
    fast=Path(os.environ["MIDLINE_COPY"]) if "MIDLINE_COPY" in os.environ else None
    run(src,out,i,phase,fast)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    main(*map(Path,sys.argv[1:3]),int(sys.argv[3]),sys.argv[4])
