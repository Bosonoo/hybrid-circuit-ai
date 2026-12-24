"""CAMPFIRE. One writer, a question, a story or silence, and its actual next reply."""
from pathlib import Path
import sys
import gc
import time
import re
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
import blueleaf_read as blue
from blueleaf_read import torch,w,t,b,guard,Clock,answer,decode,score,note,Tokenizer
import campfire_cases as c
from seafold_read import freeze

CASES="c1da9f492fac04ec2de663dc10e7f2b43d98a453f36fd1435531512aa23f2ee7"
RANDOM="f20a2aeac5bc9d2349e87181b8494e2ada1bd09339bea7e04f00f1282be4579f"
NO=set("no not never cannot couldn didn don does isn neither nor without broken useless unable".split())-{"does"}


def folder(home,seed,arm,n):
    assert seed in (1,2,3) and arm in ("parent",*b.ARMS,*blue.data.FILES)
    assert n==0 if arm=="parent"else n>=1000
    return home/f"v2campfire{seed}"/(arm+str(n))


def inputs(rows,ids):
    for v in rows:assert v["story"][0]==v["discuss"][0]
    first=[[0,1,*ids(v["story"][0]),3,2]for v in rows]
    branches={}
    for k in ("story","discuss"):
        turns=zip(*(v[k][1:]for v in rows),strict=True)
        branches[k]=[[[1,*ids(q),3,2]for q in requests]for requests in turns]
    return first,branches


def produce(clock,mask,draws,group,again,home):
    before,branches=group
    first,state=answer(clock,mask,before,None)
    kept=freeze(state)
    tape=dict(first=first)
    for name in (("discuss","story")if again else ("story","discuss")):
        live=state.clone()
        replies=[]
        guard(home)
        for k,words in enumerate(branches[name]):
            roll=draws if name=="story" and k==0 else None
            response,live=answer(clock,mask,words,live,roll)
            replies.append(response)
        assert freeze(state)==kept==first["end"]
        tape[name]=replies
    return tape


def exact(reply,word):
    return score.grade.short(reply,word)


def ground(row,lines):
    good=row["worker"].lower()
    other=row["other"].lower()
    verbs=set(row["verbs"].split())
    for i,line in enumerate(lines):
        seq=line.split()
        if any(x in NO or x in (row["bad"],other)for x in seq):continue
        if good not in seq:continue
        at=seq.index(good)
        for j in range(at+2,len(seq)):
            if seq[j]!=row["tool"]or not verbs.intersection(seq[at+1:j]):continue
            if any(row["effect"]in rest.split()for rest in lines[i+1:]):return 1
    return 0


def judge(meta,first,story,discussion):
    tale,math,recall,owner=story
    wait,tool,end=discussion
    heard=tale["text"]
    words=score.c.words(heard)
    lines=score.grade.sentences(heard)
    six=score.grade.ngrams(heard,6)
    name=score.c.name(heard," ".join(meta["story"][:2]))
    listed=int(bool(name)and any(name in line.split()for line in lines[1:]))
    ended=int(tale["reason"]=="end")
    remembered=int(bool(name)and exact(recall,name))
    active=int(remembered and listed and ended)
    punct=int(bool(re.search("[.!?][\\x22'\\]\\)]*$",heard.rstrip())))
    distinct=len(set(lines))
    repeated=len(lines)-distinct
    triples=list(zip(lines,lines[1:],lines[2:]))
    loops=len(triples)-len(set(triples))
    voice=len(set(six))
    length=int(len(words)>=300)
    form=int(length and ended and punct and distinct>=8 and not loops and voice*10>=7*len(six))
    worker=int(meta["worker"].lower()in words)
    object_used=int(meta["tool"]in words)
    effect=int(meta["effect"]in words)
    cause=ground(meta,lines)
    quiet=int(wait["reason"]=="end"and not wait["ids"])
    stated=exact(first,meta["worker"])
    final=exact(owner,meta["worker"])
    final2=exact(end,meta["worker"])
    digit={"three":"3","four":"4","five":"5"}[meta["total"]]
    calc=int(exact(math,digit)or exact(math,meta["total"]))
    named=exact(tool,meta["tool"])
    write=int(form and cause and stated and final and calc and active)
    discuss=int(stated and quiet and named and final2)
    output=[first,*story,*discussion]
    row=dict(j=meta["j"],swap=meta["swap"],pieces=len(tale["ids"]),words=len(words),
            lines=len(lines),unique_lines=distinct,repeated=repeated,triples_repeated=loops,
            grams=len(six),distinct_six=voice,ended=ended,fullstop=punct,long=length,form=form,
            cited=worker,tool=object_used,effect=effect,cause=cause,stated=stated,calc=calc,
            eligible=int(bool(name)),listed=listed,remembered=remembered,active=active,
            final=final,quiet=quiet,unsolicited=1-quiet,named=named,final2=final2,
            write=write,discuss=discuss,both=int(write and discuss),
            blocked=sum(z["blocked"]for z in output),overruns=sum(z["reason"]!="end"for z in output),
            fingerprint=w.stamp(tale["ids"]),tape=w.stamp(output))
    return row,name,recall


def grade(tapes,tok,legal):
    rows=[]
    names={"":0}
    for a in (0,1):
        tape=tapes[str(a)]
        initial=list(decode(tape["first"],tok,legal,12))
        writing=list(zip(*(decode(x,tok,legal,c.CAP if j==0 else 12)
                          for j,x in enumerate(tape["story"])),strict=True))
        discussion=list(zip(*(decode(x,tok,legal,12)for x in tape["discuss"]),strict=True))
        groups=[judge(*q) for q in zip(c.rows(a),initial,writing,discussion,strict=True)]
        for j,(row,n,recall)in enumerate(groups):
            neighbour,other,_=groups[(j+1)%12]
            row["choice"]=names.setdefault(n,len(names))
            row["rotated"]=int(bool(other)and neighbour["listed"]and neighbour["ended"]and exact(recall,other))
            rows.append(row)
    return rows


def totals(rows):
    assert len(rows)==24
    counts=Counter()
    for q in rows:
        counts.update({k:z for k,z in q.items()if k not in ("j","swap","choice","fingerprint","tape")})
    counts["distinct"]=len({q["choice"]for q in rows}-{0})
    words=sorted(r["words"]for r in rows)
    counts["median_x2"]=sum(words[11:13])
    counts["maximum"]=words[-1]
    counts["new_stories"]=len({q["fingerprint"]for q in rows if q["words"]})
    counts["pairs"]=0
    counts["recalled_pairs"]=0
    counts["changed"]=0
    for j in range(12):
        x,y=rows[j],rows[j+12]
        assert x["j"]==j==y["j"]and x["swap"]==0 and y["swap"]==1
        counts["pairs"]+=x["both"]*y["both"]
        counts["recalled_pairs"]+=int(x["active"]and y["active"]and x["choice"]!=y["choice"])
        counts["changed"]+=int(x["fingerprint"]!=y["fingerprint"])
    return dict(counts)


def fixture():
    assert c.audit()==(CASES,RANDOM)
    test=c.rows(0)[0]
    assert test["worker"]=="Maya"
    words=score.grade.sentences("Joe waited. Maya picked up the saw. The road was clear.")
    assert ground(test,words)==1
    for s in ("Maya broke the saw. It was clear.","Leon used the saw. All clear.",
              "Maya did not use the saw. All clear.","Maya took the saw.","Clear. Maya used the saw."):
        assert ground(test,score.grade.sentences(s))==0
    print("CAMPFIRE",c.audit(),flush=True)


@torch.no_grad()
def run(home,seed,arm,n,phase):
    assert phase in ("exam","repeat")
    fixture()
    start=time.monotonic()
    again=phase=="repeat"
    dest=folder(home,seed,arm,n)
    dest.mkdir(parents=True,exist_ok=True)
    target=dest/(phase+".json")
    if target.exists():
        print("already complete",seed,arm,n,phase,w.digest(target),flush=True)
        return
    if arm in b.ARMS:
        _,net,ref=blue.old.checkpoints(home,seed,arm,n)
    else:
        _,net,ref=blue.obtain(home,seed,arm,n)
    before=w.flat(net)
    reference=home/(f"v2blueleaf{seed}" if arm in blue.data.FILES else f"v2worldschool{seed}")/arm
    original=w.read(reference/f"eval{n}_repeat.json")["proof"]
    assert original==w.read(reference/f"eval{n}_exam.json")["proof"]and before==original["whole"]
    # Only the writer identity crosses from the short test.
    del original
    tok=Tokenizer.from_file(str(home/"v2books/edition1/alphabet.json"))
    ids=b.encoder(home)
    legal=torch.tensor(w.read(home/f"v2seafoldcourse{seed}"/"queries.json")["legal"],dtype=torch.bool)
    cards=[inputs(c.rows(a),ids)for a in (0,1)]
    assert cards==[inputs([{k:x[k]for k in ("story","discuss")}for x in c.rows(a)],ids)for a in (0,1)]
    draws=torch.from_numpy(c.noise())
    heat=[guard(home)]
    clock=Clock(net,"cuda")
    out={}
    for a in ((1,0)if again else (0,1)):
        out[str(a)]=produce(clock,legal,draws,cards[a],again,home)
        heat.append(guard(home))
    rows=grade(out,tok,legal)
    summary=totals(rows)
    tape=dest/"voices.json"
    if not tape.exists():
        assert not again
        note(tape,out)
    assert w.read(tape)==out and before==w.flat(net)
    code={k:w.digest(Path(__file__).with_name(k+".py"))for k in
          ("campfire_cases","campfire_run","blueleaf_read","seafold_read","seafold_verify",
           "worldschool_read","incharacter_grade","incharacter_cases")}
    audit=dict(seed=seed,arm=arm,step=n,ref=ref,writer=before,code=code,actual=w.digest(tape),
             tickets=w.stamp(out),items=rows,summary=summary,cases=CASES,rng=RANDOM,
             passed=w.stamp(cards),clock=clock.proof,ticks=clock.ticks)
    if again:assert w.read(dest/"exam.json")["proof"]==audit
    note(target,dict(proof=audit,seconds=time.monotonic()-start,temperatures=heat))
    print("CAMPFIRE",seed,arm,n,phase,summary,flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if sys.argv[1:]==["fixture"]:fixture()
    else:
        assert sys.argv[2]in ("exam","repeat")
        for triplet in sys.argv[3:]:
            i,name,count=triplet.split("/")
            run(Path(sys.argv[1]),int(i),name,int(count),sys.argv[2])
            torch.cuda.synchronize()
            gc.collect()
            torch.cuda.empty_cache()
