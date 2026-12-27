"""CALICOR. Reuse held CALICO and CAMPFIRE questions with the same writer throughout."""
import gc, time, sys
from pathlib import Path
sys.path.insert(0, str(Path(__file__).resolve().parent))
import calicor_train as m
import calico_read as r
import crosstown_read as travel
from calico_read import d,c,b,t,w,torch,sw,grade,Clock,Tokenizer
from study_volumes import split

ARMS = ("parent", "plain", *m.MODES)


def code():
    names = ("calicor_read", "calicor_train", "campfire_cases", "campfire_run",
             "crosstown_read", "study_volumes")
    return dict(**r.code(), **{k:w.digest(Path(__file__).with_name(k+".py")) for k in names})


def load(home,i,arm):
    assert arm in ARMS and i in (1,2,3)
    if arm not in m.MODES:
        original,net,plan,ref = r.restore(home,i,arm)
        assert w.read(original/"exam.json")["proof"] == w.read(original/"repeat.json")["proof"]
    else:
        dest = m.site(home,i,arm)
        plan = w.read(d.root(home,i)/"plan.json")
        net,part,fixed = t.base(home,i)
        fit = w.read(dest/"fit.json")
        assert fit["spec"] == m.config(home,i,arm,plan,fixed)
        assert fit["restored"] == 10 and fit["offset"] == 100 and fit["end"] == 512
        assert w.read(dest/"pre.json")["history"] == fit["history"][:110]
        w.load_flat(dest/"writer.f32",net,w.AMOUNT,fit["combined"])
        ref = w.digest(dest/"fit.json")
    t.fast.enable(False)
    assert plan["code"]==d.material() and plan["deck"]==d.DECK==c.verify()
    return net.eval().requires_grad_(False),plan,ref


@torch.no_grad()
def assess(home, i, arm, phase):
    assert phase in ("exam","repeat") and arm in ARMS
    start = time.monotonic()
    again = phase == "repeat"
    loc = home/f"v2calicor{i}"/arm
    loc.mkdir(exist_ok=True, parents=True)
    doc = loc/(phase+".json")
    if doc.exists():
        q = w.read(doc)["proof"]
        assert q["code"] == code()
        if again:
            assert q == w.read(loc/"exam.json")["proof"]
        return
    therm = r.train.Thermal()
    therm.sample(home)
    net,plan,ref = load(home,i,arm)
    writer = w.flat(net)
    step = 0 if arm=="parent" else c.N
    tag = c.sw.tag(i,arm,step)
    book = w.read(home/f"v2seafoldcourse{i}"/"queries.json")
    ids = b.encoder(home)
    tok = Tokenizer.from_file(str(home/"v2books/edition1/alphabet.json"))
    legal = torch.tensor(book["legal"],dtype=torch.bool)
    base,writing = r.prepare(i,ids)
    assert all(legal[v] for row in c.issue() for z in row["wanted"] for v in ids(z))
    if arm not in m.MODES:
        # The older colour and conversation runs are already double-scored.
        # Read authenticated responses, then run the same writer on long stories.
        source = d.root(home,i)/arm
        orig = w.read(source/(phase+".json"))["proof"]
        answers = w.read(source/"outputs.json")
        assert orig["code"] == r.code() and orig["source"] == ref and orig["writer"] == writer
        assert orig["input"] == w.stamp([base,writing]) and orig["schedule"] == w.stamp(plan)
        assert orig["responses"] == w.stamp(answers) and orig["mask"] == w.stamp(book)
        clock = Clock(net,"cuda")
    else:
        source = loc
        r.daily.daily(home,i,step,phase,loc,net,dict(seed=i,split=arm,step=step,source=ref))
        gc.collect()
        torch.cuda.empty_cache()
        clock = Clock(net,"cuda")
        if again:
            old = r.r.evaluate(clock,book,tok,legal,[],True)
        letters = [None]*len(writing)
        swatches = [None]*len(base)
        work = [("person",j) for j in range(len(base))]+[("write",j) for j in range(len(writing))]
        for key,j in (reversed(work) if again else work):
            if j%6==0:
                therm.sample(home)
            if key=="person":
                swatches[j] = sw.walk(clock,legal,base[j],again)
            else:
                letters[j] = r.branch(clock,legal,writing[j],again)
        if not again:
            old = r.r.evaluate(clock,book,tok,legal,[],False)
        answers = dict(swatches=swatches,writing=letters,older=old)
        path = loc/"outputs.json"
        if not path.exists():
            assert not again
            t.note(path,answers)
        assert w.read(path) == answers
    ordinary = w.read(source/f"ordinary{step}_{phase}.json")["proof"]
    assert ordinary["whole"] == writer
    groups,flags = grade.check(answers["swatches"],tok,book["legal"],tag)
    result = dict(c.sw.analyse(flags,tag))
    actions = r.grade_writing(answers["writing"],i,tok,book["legal"])
    fire = travel.causal(clock,home,ids,tok,legal,loc,again)
    assert w.flat(net)==writer
    proof = dict(**tag,schedule=w.stamp(plan),source=ref,writer=writer,code=code(),mask=w.stamp(book),
                 input=w.stamp([base,writing]),responses=w.stamp(answers),calibration=clock.proof,
                 calls=clock.ticks,file=w.digest(source/"outputs.json"),groups=w.stamp(groups),
                 flags=w.stamp(flags),counts=result,actions=w.stamp(actions),legacy=r.r.totals(answers["older"]),
                 daily=w.stamp(ordinary),fire=fire)
    if again:
        assert proof == w.read(loc/"exam.json")["proof"]
    therm.sample(home)
    t.note(doc,dict(proof=proof,seconds=time.monotonic()-start,peak=therm.top))
    print("CALICOR",i,arm,phase,[v["names_both"] for v in result["counts"]],
          ordinary["summary"]["all"]["complete"],fire["summary"],flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    home = split(*map(Path,sys.argv[1:3]))
    for value in sys.argv[4:]:
        seed,arm=value.split("/")
        assess(home,int(seed),arm,sys.argv[3])
        gc.collect()
        torch.cuda.empty_cache()
