"""Frozen writer. Each continuation starts from the real state after its own reply."""
from pathlib import Path
import sys,time
sys.path.insert(0,str(Path(__file__).resolve().parent))
import blueleaf_read as r
from blueleaf_read import torch,w,guard,Clock,answer,Tokenizer,note
import bluelift_read as lift
import bluechat_read as chat
import test_swatchbook_public as p

CODE=("swatchbook_run","test_swatchbook_public","swatchbook_grade","incharacter_grade",
      "blueleaf_read","bluelift_read","bluechat_read","worldschool_read","seafold_read",
      "seafold_verify","blueleaf_cases")


def place(home,i,a,n):
    assert i in (1,2,3)and a in p.ARMS
    return home/f"v2swatchbook{i}"/a/str(n)


def obtain(home,i,a,n):
    if a=="varied":
        assert n==1000
        loc,net,ref=r.old.checkpoints(home,i,a,n)
        r.fast.enable(False)
    elif a in ("parent","instruction_following"):
        loc,net,ref=r.obtain(home,i,a,n)
        if a=="instruction_following"and n!=1000:
            assert (loc/"done.json").exists()
    else:
        loc,net,ref=(lift if a=="bluelift"else chat).obtain(home,i,n)
        if a=="bluelift":
            meta=w.read(loc/"start.json")["meta"]
            last,_,fails,_=lift.tr.chain(loc,meta)
            assert n==last["step"] and (fails==3 or (loc/"done.json").is_file())
    first=loc/f"ordinary{n}_exam.json"
    prior=w.read(first)["proof"]
    assert prior==w.read(loc/f"ordinary{n}_repeat.json")["proof"]
    assert prior["whole"]==w.flat(net) and prior["file"]==w.digest(loc/f"ordinary{n}_answers.json")
    return net,w.digest(first)


def practice_free(lines,ids):
    assert len(lines)==192
    return [[[([0]if j==0 else [])+[1,*ids(q[j]),3,2]for q in lines[start:start+12]]
             for j in range(8)] for start in range(0,len(lines),12)]


def walk(clock,legal,group,reverse):
    freeze=r.old.freeze
    hello,state=answer(clock,legal,group[0],None)
    name,state=answer(clock,legal,group[1],state)
    direct=freeze(state)
    extra,tail=answer(clock,legal,group[2],state.clone())
    late=freeze(tail)
    replies={}
    stops=[(d,k)for d in (0,1)for k in range(len(p.QUESTIONS))]
    for d,k in (reversed(stops)if reverse else stops):
        base=tail if d else state
        replies[f"{d}_{k}"],_=answer(clock,legal,group[3+k],base.clone())
    assert direct==freeze(state)==name["end"]and late==freeze(tail)==extra["end"]
    return dict(hello=hello,name=name,pause=extra,before=direct,after=late,replies=replies)


@torch.no_grad()
def run(home,i,a,n,phase):
    import swatchbook_grade as g
    assert phase in ("exam","repeat")
    dest=place(home,i,a,n)
    dest.mkdir(parents=True,exist_ok=True)
    began=time.monotonic()
    heat=[guard(home)]
    net,source=obtain(home,i,a,n)
    seed0=w.flat(net)
    rows=p.deck()
    ids=r.b.encoder(home)
    inp=practice_free([q["lines"]for q in rows],ids)
    assert len(inp)==16
    mask=w.read(home/f"v2seafoldcourse{i}"/"queries.json")["legal"]
    legal=torch.tensor(mask,dtype=torch.bool)
    tok=Tokenizer.from_file(str(home/"v2books/edition1/alphabet.json"))
    codes={s:w.digest(Path(__file__).with_name(s+".py"))for s in CODE}
    file=dest/f"{phase}.json"
    tape=dest/"answers.json"
    if file.exists():
        proof=w.read(file)["proof"]
        assert proof["original"]==source and proof["writer"]==seed0 and proof["tape"]==w.digest(tape)
        assert proof["input"]==p.b.digest(inp)and codes==proof["code"]
        if phase=="repeat":assert proof==w.read(dest/"exam.json")["proof"]
        return
    repeat=phase=="repeat"
    if repeat:assert (dest/"exam.json").exists()
    clock=Clock(net,"cuda")
    hist=[None]*len(inp)
    for j in (reversed(range(len(inp))) if repeat else range(len(inp))):
        hist[j]=walk(clock,legal,inp[j],repeat)
        if j%8==0:heat.append(guard(home))
    assert w.flat(net)==seed0
    tag=p.tag(i,a,n)
    groups,flags=g.check(hist,tok,mask,tag)
    results=p.analyse(flags,tag)
    if not tape.exists():
        assert not repeat
        note(tape,hist)
    assert w.read(tape)==hist
    proof=dict(**tag,original=source,writer=seed0,tape=w.digest(tape),deck=p.b.digest(rows),
               input=p.b.digest(inp),code=codes,ticks=clock.ticks,test=clock.proof,flags=p.b.digest(flags),
               traces=p.b.digest(groups),results=dict(results))
    if repeat:assert w.read(dest/"exam.json")["proof"]==proof
    heat.append(guard(home))
    note(file,dict(proof=proof,elapsed=time.monotonic()-began,heat=heat))
    print("SWATCHBOOK",i,a,n,phase,clock.ticks,
          [(v["later"],v["names_both"],v["people"],v["whole"])for v in results["counts"]],flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    for part in sys.argv[3:]:
        seed,arm,j=part.split("/")
        run(Path(sys.argv[1]),int(seed),arm,int(j),sys.argv[2])
