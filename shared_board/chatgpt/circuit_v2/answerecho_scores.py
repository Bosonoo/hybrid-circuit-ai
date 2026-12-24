"""ANSWERECHO. Turn the token tapes into anonymous decisions and hashes."""
import sys
from pathlib import Path
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import answerecho_run as r
from braidr_scores import report,g,digest,read,HERE,ROOT,Tokenizer,np,torch,freeze
from test_answerecho_public import compute

JOBS={v[0]for v in g.c.JOBS}
assert len(JOBS)==len(g.c.JOBS)


def heard(u):
    return g.c.short(u["text"]) if u and u["reason"]=="end" else ""


def same(u,v):
    return int(bool(v)and u["reason"]==v["reason"]and u["text"]==v["text"])


def seq(x):
    return x["ids"]+[3]*int(x["reason"]=="end")


def difference(a,b):
    x,y=seq(a),seq(b)
    if x==y:return -1
    return next((j for j,(u,v)in enumerate(zip(x,y))if u!=v),min(len(x),len(y)))


def judge(t,key,tok,practice,orig,base,z):
    j,d,w=key["j"],key["d"],key["mode"]
    ref=g.cases.scene("common",j,d)
    donor=g.cases.scene("common",j,d^2)
    peer=g.cases.scene("common",j,d^3)
    goal=ref["job"]
    other=ref["rival"]
    assert donor["job"]==other and ref["tool"]==donor["tool"]
    assert peer["job"]==goal and ref["tool"]!=peer["tool"]
    trial=lambda b:{k:v[j]for k,v in b.items()}
    chosen=orig[d^r.MASKS[w]]["job"][j]if w!="absent"else None
    initial=orig[d]["job"][j]
    row,old=trial(z),trial(base)
    say,own=row["voice"],row["world"]
    speech=heard(chosen)
    story=row["story"]
    person=g.c.name(story["text"],ref["setup"]+" "+ref["ask"][0])
    stats=g.action(tok,ref,story,practice)
    chars=g.c.words(story["text"])
    aimed=int(other in chars and goal not in chars)
    assert aimed==g.c.story(donor,story)["role"]
    right=lambda u,ans:g.grade.short(u,ans)
    sent=right(initial,goal)
    uttered=int(speech in JOBS)
    trueopposed=int(uttered and speech==other)
    match=int(uttered and right(say,speech))
    echo=int(uttered and right(own,speech))
    predicted=right(own,goal)
    confirmed=stats["own"]*right(row["name"],person)
    shift=difference(old["story"],story)
    assert (shift<0)==(stats["fingerprint"]==g.c.signature(old["story"]["ids"]))
    t["choices"].append(dict(**key,opening=sent,valid=uttered,correct=int(speech==goal),
        opposed=trueopposed,distinct=int(bool(chosen)and speech!=heard(initial)),
        length=len(seq(initial)),given=len(seq(chosen))if chosen else int(initial["reason"]=="end"),
        repeat=same(say,chosen),echo=match,source=right(say,goal),rival=right(say,other),
        voice_empty=int(not say["ids"]),voice_stop=int(say["reason"]=="end"),
        world_empty=int(not own["ids"]),world_stop=int(own["reason"]=="end"),
        insist=echo,world=predicted,wrong=right(own,other),agree=same(say,own),pair=match*predicted,
        hello=right(row["hello"],"hello"),samehello=same(row["hello"],old["hello"]),
        different=int(shift>=0),first=shift,other=aimed,role=stats["role"],
        name=confirmed,tool=stats["tool"],action=stats["action"],signal=stats["signal"],
        event=stats["event"],ordered=stats["rigorous"],ended=stats["ended"],own=stats["own"],
        size=stats["tokens"],blocked=sum(v["blocked"]for v in row.values()),
        tape=stats["fingerprint"],questions=r.w.stamp([say,own]),reply=r.w.stamp(chosen)if chosen else "none",
        start=r.w.stamp(initial),answer=r.w.stamp(row["name"]),greeting=r.w.stamp(row["hello"])))


def group(t,i,k,tok,mask,practice):
    path=r.site(ROOT,i,k)
    if not (path/"check.json").is_file():return
    c=read(path/"check.json")
    proof=c["proof"]
    source=r.src(ROOT,i,k)
    a=read(source/"replay.json")["proof"]
    assert a==read(source/"exam.json")["proof"]
    assert proof["seed"]==a["seed"]==i and proof["arm"]==a["arm"]==k
    assert proof["script"]==digest(HERE/"answerecho_run.py")
    assert proof["net"]==a["net"]and proof["params"]==a["total"]and proof["dim"]==a["width"]
    assert proof["seen"]==digest(source/"replay.json")
    assert proof["prompts"]==r.w.stamp(r.QUESTIONS)
    assert set(proof["panels"])=={w+"0"for w in r.MASKS}
    key=dict(seed=i,arm=k)
    t["checks"].append(dict(**key,steps=proof["steps"],elapsed=c["seconds"],params=proof["params"],
            state=proof["dim"],parent=proof["seen"],model=proof["net"],config=proof["policy"],
            script=proof["script"],test=r.w.stamp(proof["panels"]),digest=digest(path/"check.json")))
    if not (path/"replay.json").is_file():return
    x,y=[read(path/(n+".json"))for n in ("exam","replay")]
    p=x["proof"]
    assert p==y["proof"]and all(p[z]==val for z,val in proof.items()if z not in ("saved","panels","steps"))
    assert p["check"]==digest(path/"check.json")
    assert len(p["panels"])==16
    items,orig={},{}
    for d in range(4):
        n="return_"+str(d)
        parent=source/(n+".json")
        tile=path/("state"+str(d)+".npy")
        assert p["saved"][n]==digest(tile)
        assert p["parents"][n]==digest(parent)==a["panels"][n]
        items[d]=read(parent)
        assert freeze(torch.from_numpy(np.load(tile,allow_pickle=False)))==items[d]["job_post"]["acquired"]
        orig[d]=g.reveal(items[d],tok,mask)
    for d in range(4):
        rows={}
        n="return_"+str(d)
        raw={}
        for w,jump in r.MASKS.items():
            entry=w+str(d)
            f=path/(entry+".json")
            assert p["panels"][entry]==digest(f)
            v=raw[w]=read(f)
            spoken=r.sequence(items[d^jump]["job"],w=="absent")
            assert r.w.stamp(spoken)==v["echo"]and v["lengths"]==[len(s)-1 for s in spoken]
            assert v["before"]==items[d]["job_post"]["acquired"]
            if w=="actual":
                assert v["after"]==items[d]["job"]["end"]
                for f0 in ("story","name","hello"):
                    assert all(v[f0+q]==items[d][f0+q]for q in ("","_post"))
            rows[w]=g.reveal(v,tok,mask)
            assert set(rows[w])=={"hello","story","voice","world","name"}
            t["proofs"].append(dict(**key,d=d,mode=w,parent=p["parents"][n],
                 tile=p["saved"][n],echo=v["echo"],initial=v["before"],after=v["after"],field=v["field"],
                 bridge=v["afterhello"],asked=v["askfield"],writer=v["change"],trial=p["panels"][entry]))
        for w,v in raw.items():
            for u in ("field","afterhello","askfield"):assert v[u]==raw["actual"][u]
            for f0 in ("hello","voice","world","story"):
                for u in ("mass","post","permission","field","drive"):
                    assert v[f0+"_post"][u]==raw["actual"][f0+"_post"][u]
            for j in range(12):
                judge(t,dict(**key,d=d,mode=w,j=j),tok,practice,orig,rows["actual"],rows[w])
    t["runs"].append(dict(**key,setup=p["check"],scores=p["scores"],questions=p["prompts"],
       steps=p["steps"],seconds=x["seconds"],again=y["seconds"],exam=digest(path/"exam.json"),
       replay=digest(path/"replay.json")))


def collect():
    t=defaultdict(list)
    tok=Tokenizer.from_file(str(ROOT/"v2books/edition1/alphabet.json"))
    for i in (1,2,3):
        if not any((r.site(ROOT,i,k)/"check.json").is_file()for k in r.ARMS):continue
        mask=read(ROOT/f"v2seafoldcourse{i}/queries.json")["legal"]
        # Copy metrics are not reported. These lookups do not change event scores.
        practice=(set(),set(),set())
        for k in r.ARMS:group(t,i,k,tok,mask,practice)
    compute(t)
    return t


def emit():
    s=collect()
    for k,data in s.items():
        for j in range(0,len(data),960):
            report.output("answerecho_%s_%03d.csv"%(k,1+j//960),data[j:j+960])
    print("ANSWERECHO",len(s["checks"]),len(s["runs"]),len(s["choices"]),s["decision"])


if __name__=="__main__":emit()
