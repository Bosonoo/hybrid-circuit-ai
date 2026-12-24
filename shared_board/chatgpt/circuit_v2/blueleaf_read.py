"""BLUELEAF. Independent, answer-free input and evaluation of full answers and story visits.

Use a fresh process for repeat. Use 'parent 0' for the unadapted OPEN writer.
The legacy parent scores are shared with WORLDSCHOOL only on whole-writer parity.
"""
import sys
import time
import gc
from collections import Counter,defaultdict
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import blueleaf_train as p
from blueleaf_train import torch,w,t,b,fast,guard,data,note
import worldschool_read as old
from worldschool_read import Clock,answer,decode,score
from tokenizers import Tokenizer


def obtain(home,seed,split,step):
    assert step>=0
    net,part,rest=p.base(home,seed)
    loc=p.here(home,seed,split)
    ref=dict(seed=seed,split=split,n=step,parent=w.PARENTS[seed-1],active=w.CHANGE)
    if split=="parent":
        assert step==0
        loc.mkdir(exist_ok=True)
        assert w.flat(net)==w.read(loc.parent/"calibration.json")["writer"]
    else:
        meta=w.read(loc/"start.json")["meta"]
        assert meta["file"]==split and meta["seed"]==seed and meta["fixed"]==rest
        assert meta["parent"]==ref["parent"] and meta["code"]==w.stamp(w.code())
        assert meta["programs"]["blueleaf_train"]==w.digest(Path(p.__file__))
        assert w.read(loc/"replayed.json")==w.read(loc/"pre.json")
        last=p.timeline(loc,meta)[0]
        assert 0<step<=last["step"]
        links=[f for f in loc.glob("record[0-9]*.json")if w.read(f)["step"]==step]
        link=max(links,key=lambda f:w.read(f)["window"])
        tic=w.read(link)
        assert tic["eval"] and tic["config"]==w.stamp(meta)
        opt=torch.optim.Adam(part.parameters(),lr=p.STEP,foreach=False)
        p.resume(loc,tic["window"],meta,net,part,opt)
        assert w.flat(net,part)==rest and w.flat(net)==tic["writer"]
        ref.update(file=tic["file"],key=w.digest(link),window=tic["window"],recipe=tic["config"])
    fast.enable(False)
    return loc,net,ref


def prepare(ids,deck):
    prepared=[]
    for j in range(0,len(deck),12):
        group=deck[j:j+12]
        assert len(group)==12 and len({len(r["turns"])for r in group})==1
        prompts=[]
        for i in range(len(group[0]["turns"])):
            rows=[([0]if i==0 else [])+[1,*ids(s["turns"][i][0]),3,2] for s in group]
            prompts.append(rows)
        prepared.append(prompts)
    return prepared


def judge(row,decoded):
    record={k:row[k] for k in ("kind","i","twin")}
    marks=[]
    for (_,goal),q in zip(row["turns"],decoded,strict=True):
        raw=int(q["reason"]=="end"and q["text"]==goal)
        exact=score.grade.short(q,goal)if goal else int(q["reason"]=="end"and not q["ids"])
        marks.append(dict(exact=exact,raw=raw,quiet=int(not goal),limit=int(q["reason"]!="end"),
                          unwanted=int(not goal and not exact),blocked=q["blocked"],length=len(q["ids"])))
    record.update(marks=marks,attempts=len(marks),complete=int(all(r["exact"]for r in marks)),
                  final=marks[-1]["exact"],raw=marks[-1]["raw"],first=marks[0]["exact"],
                  failure=next((j+1 for j,q in enumerate(marks)if not q["exact"]),0))
    for name in ("exact","quiet","unwanted","blocked","length","limit"):
        record[name]=sum(q[name]for q in marks)
    return record


def totals(log):
    groups=defaultdict(Counter)
    pairs=defaultdict(list)
    for chunk in log.values():
        for row in chunk["rows"]:
            kind=row["kind"]
            pairs[kind,row["i"]].append(row)
            for name in (kind,"all"):
                c=groups[name]
                c["visits"]+=1
                for key in ("attempts","complete","final","raw","first","exact","quiet","unwanted",
                            "blocked","length","limit"):
                    c[key]+=row[key]
    for (kind,i),twins in pairs.items():
        assert len(twins)==2 and {r["twin"]for r in twins}=={0,1}
        for name in (kind,"all"):
            c=groups[name]
            c["pairs"]+=1
            c["both"]+=int(all(r["complete"] for r in twins))
            c["final_pair"]+=int(all(r["final"] for r in twins))
    assert len(pairs)==96 and groups["all"]["visits"]==192
    return {k:dict(c)for k,c in groups.items()}


def daily(home,seed,step,phase,loc,net,ref):
    again=phase=="repeat"
    dest=loc/f"ordinary{step}_{phase}.json"
    if dest.exists():
        record=w.read(dest)["proof"]
        assert record["ref"]==ref and record["whole"]==w.flat(net)
        assert record["file"]==w.digest(loc/f"ordinary{step}_answers.json")
        if again:assert record==w.read(loc/f"ordinary{step}_exam.json")["proof"]
        return
    began=time.monotonic()
    deck=data.cases.dataset()
    assert data.cases.digest(deck)==data.DECK
    ids=b.encoder(home)
    tok=Tokenizer.from_file(str(home/"v2books/edition1/alphabet.json"))
    legal=torch.tensor(w.read(home/f"v2seafoldcourse{seed}"/"queries.json")["legal"],dtype=torch.bool)
    prompts=prepare(ids,deck)
    altered=[dict(r,turns=[[q,"other"]for q,v in r["turns"]])for r in deck]
    assert prepare(ids,altered)==prompts
    before=w.flat(net)
    heat=[guard(home)]
    clock=Clock(net,"cuda")
    log={}
    for j in (range(15,-1,-1)if again else range(16)):
        trace=[]
        decoded=[]
        carry=None
        for texts in prompts[j]:
            reply,carry=answer(clock,legal,texts,carry)
            trace.append(reply)
            decoded.append(list(decode(reply,tok,legal,12)))
        rows=[judge(z,q)for z,q in zip(deck[12*j:12*j+12],zip(*decoded),strict=True)]
        log[str(j)]=dict(rows=rows,trace=trace)
    heat.append(guard(home))
    assert before==w.flat(net)
    result=totals(log)
    digest=w.stamp(log)
    store=loc/f"ordinary{step}_answers.json"
    if not store.exists():
        assert not again
        note(store,log)
    assert w.read(store)==log
    code={k:w.digest(Path(__file__).with_name(k+".py"))for k in
          ("blueleaf_cases","blueleaf_read","seafold_read","seafold_verify","incharacter_grade")}
    proof=dict(ref=ref,whole=before,programs=code,deck=data.DECK,input=w.stamp(prompts),check=clock.proof,
               calls=clock.ticks,history=digest,file=w.digest(store),summary=result)
    if again:assert proof==w.read(loc/f"ordinary{step}_exam.json")["proof"]
    note(dest,dict(proof=proof,heat=heat,seconds=time.monotonic()-began))
    print("ordinary",seed,ref["split"],step,phase,result["all"],flush=True)


@torch.no_grad()
def run(home,seed,split,step,phase):
    assert phase in ("exam","repeat")
    guard(home)
    loc,net,ref=obtain(home,seed,split,step)
    daily(home,seed,step,phase,loc,net,ref)
    gc.collect()
    torch.cuda.empty_cache()
    begin=time.monotonic()
    if split=="parent":
        dest=home/f"v2worldschool{seed}"/"parent"
        dest.mkdir(exist_ok=True)
        parent=dict(seed=seed,arm="parent",n=0,parent=w.PARENTS[seed-1],active=w.CHANGE)
        old.examine(home,seed,"parent",0,phase,dest,net,parent,begin,False)
    else:
        dest=loc
        old.examine(home,seed,split,step,phase,dest,net,ref,begin,False)
    summary=w.read(dest/f"eval{step}_{phase}.json")["proof"]
    assert summary["whole"]==w.flat(net)and summary["ref"]==(parent if split=="parent"else ref)
    assert summary["file"]==w.digest(dest/f"eval{step}_responses.json")
    if phase=="repeat":assert summary==w.read(dest/f"eval{step}_exam.json")["proof"]


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize and len(sys.argv)==6
    run(Path(sys.argv[1]),int(sys.argv[2]),sys.argv[3],int(sys.argv[4]),sys.argv[5])
