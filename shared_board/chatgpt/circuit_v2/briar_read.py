"""BRIAR independent examiner. Local, frozen and unassisted.
python -I -B briar_read.py INPUTS OUTPUTS exam 1/parent 1/whole
Replace exam with repeat to independently verify in a fresh process.
"""
from pathlib import Path
import sys,gc,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import briar_grade as g
import briar_train as m
from briar_train import torch,w,k,d,c,t,split
import crosstown_read as prev
from crosstown_read import story as s, blue, Tokenizer, Clock, tr, guard, note

BOOKS=("briar_read","briar_grade","briar_cases","briar_prose","briar_scenes","briar_deck",
       "campfire_run","campfire_cases","crosstown_core","crosstown_read","tramline_cases",
       "tramline_read","grover_cases","blueleaf_read","seafold_verify","worldschool_read",
       "seafold_read","incharacter_grade","incharacter_cases","blueleaf_cases","study_volumes")


def stamp():
    return {k:w.digest(Path(__file__).with_name(k+".py"))for k in BOOKS}


def source(home,i,arm):
    assert i in (1,2,3) and arm in (*k.ARMS,"parent")
    ref=dict(seed=i,split=arm,begin=w.PARENTS[i-1],n=0,whole=w.PARENTS[i-1])
    net=prev.model.create(home/f"v2seafoldcourse{i}",i,"open")
    if arm!="parent":
        p=m.target(home,i,arm)
        f=w.read(p/"fit.json")
        assert f["spec"]==m.plan(i,arm,f["spec"]["deck"])
        assert f["end"]==k.N and f["start"]==m.CUT and f["restored"]==10
        assert f["history"][:110]==w.read(p/"pre.json")["history"]
        ref.update(n=k.N,whole=f["combined"],file=w.digest(p/"fit.json"))
        w.load_flat(p/"writer.f32",net,w.AMOUNT,ref["whole"])
    assert w.flat(net)==ref["whole"]
    net.requires_grad_(False).eval()
    blue.fast.enable(False)
    return net,ref


def render(rows,ids,lead):
    if lead:return s.inputs(rows,ids)
    # Deliver no unused prior text, no answer, no hint and no extra time.
    later={}
    for k in ("story","discuss"):
        turns=zip(*(r[k][1:]for r in rows),strict=True)
        later[k]=[[[0]*(j==0)+[1,*ids(q),3,2] for q in allq] for j,allq in enumerate(turns)]
        assert all(w[0]==0 and w[1]==1 for w in later[k][0])
    return None,later


def displayed(kind,ids):
    pair=[]
    for j in (0,1):
        rows=g.questions(kind,j)
        lead=kind!="alone"
        seen=render(rows,ids,lead)
        bare=[{a:r[a] for a in ("story","discuss")} for r in rows]
        if not lead:bare=[{a:["unused",*v[1:]] for a,v in r.items()} for r in bare]
        assert seen==render(bare,ids,lead)
        pair.append(seen)
    return pair


def tell(clock,mask,draws,card,again,home):
    if card[0] is not None:
        return s.produce(clock,mask,draws,card,again,home)
    tape={"first":None}
    for name in (("discuss","story") if again else ("story","discuss")):
        state=None
        tape[name]=[]
        guard(home)
        for j,words in enumerate(card[1][name]):
            roll=draws if name=="story"and j==0 else None
            reply,state=s.answer(clock,mask,words,state,roll)
            tape[name].append(reply)
    return tape


def store(p,x,again):
    if not p.exists():
        assert not again
        note(p,x)
    assert w.read(p)==x
    return w.digest(p)


def questions(clock,home,ids,tok,mask,folder,again,kind):
    cards=displayed(kind,ids)
    draws=torch.from_numpy(s.c.noise())
    results={}
    for j in ((1,0)if again else (0,1)):
        results[str(j)]=tell(clock,mask,draws,cards[j],again,home)
        guard(home)
    rows=g.mark(results,kind,cards,tok,mask)
    file=store(folder/(kind+"_voices.json"),results,again)
    return dict(passed=w.stamp(cards),rng=s.RANDOM,contents=w.stamp(results),file=file,
                items=rows,summary=g.totals(rows))


def read(home,net,ref,folder,phase):
    again=phase=="repeat"
    i=ref["seed"]
    s.fixture()
    assert c.audit()==d.EXAM
    book=w.read(home/f"v2seafoldcourse{i}"/"queries.json")
    tok=Tokenizer.from_file(str(home/"v2books/edition1/alphabet.json"))
    ids=blue.b.encoder(home)
    mask=torch.tensor(book["legal"],dtype=torch.bool)
    clock=Clock(net,"cuda")
    letters=prev.c.stations(ids)
    assert mask[letters].all() and mask[3]
    lines=prev.c.pack(ids,2,0)
    route=tr.reply(clock,lines,mask)
    gold=[letters[v] for v in prev.c.labels("decay")[2]]
    trial=dict(passed=w.stamp(lines),observed=route,score=tr.test(route,gold))
    old=blue.old.evaluate(clock,book,tok,mask,[],again)
    scores=blue.old.totals(old)
    assert sum(v["n"] for v in scores.values())==96
    old_file=store(folder/"old.json",old,again)
    docs={}
    for kind in (reversed(g.SETS) if again else g.SETS):
        docs[kind]=questions(clock,home,ids,tok,mask,folder,again,kind)
    calls=clock.ticks
    proof=clock.proof
    del clock
    gc.collect()
    torch.cuda.empty_cache()
    guard(home)
    blue.daily(home,i,ref["n"],phase,folder,net,ref)
    day=w.read(folder/f"ordinary{ref['n']}_{phase}.json")["proof"]
    assert day["ref"]==ref and day["whole"]==w.flat(net)==ref["whole"]
    return dict(ref=ref,clock=proof,ticks=calls,old_file=old_file,retained=scores,
                route=trial,stories=docs,ordinary=day["summary"]["all"],daily=w.stamp(day),
                tests=d.EXAM,scripts=stamp(),mask=w.stamp(book["legal"]))


@torch.no_grad()
def run(home,i,arm,phase):
    assert phase in ("exam","repeat") and arm in (*k.ARMS,"parent")
    assert i in (1,2,3)
    folder=home/f"v2briar_eval{i}"/arm
    folder.mkdir(parents=True,exist_ok=True)
    guard(home)
    path=folder/(phase+".json")
    tt=time.monotonic()
    net,ref=source(home,i,arm)
    if not path.exists():
        start=guard(home)
        z=read(home,net,ref,folder,phase)
        if phase=="repeat":assert z==w.read(folder/"exam.json")["proof"]
        note(path,dict(proof=z,seconds=time.monotonic()-tt,heat=[start,guard(home)]))
    p=w.read(path)["proof"]
    assert p["ref"]==ref and p["scripts"]==stamp()
    if phase=="repeat":assert p==w.read(folder/"exam.json")["proof"]
    print("BRIAR",i,arm,phase,"earlier",p["ordinary"]["complete"],"route",p["route"]["score"]["complete"],
          [[p["stories"][q]["summary"][item] for item in ("form","grounded","both","unsolicited")]
           for q in g.SETS],flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    home=split(*map(Path,sys.argv[1:3]))
    for q in sys.argv[4:]:
        seed,arm=q.split("/")
        run(home,int(seed),arm,sys.argv[3])
        gc.collect()
        torch.cuda.empty_cache()
