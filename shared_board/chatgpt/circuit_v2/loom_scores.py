"""Authenticate both independent replays, then export anonymous LOOM evidence."""
from pathlib import Path
from collections import defaultdict
import sys,os,math,re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import loom_read as runner
import loom_counts as count
from loom_read import wire,t,case,read,sha,digest,torch,freeze
import report


def outcome(z,k,mask):
    ids=z["tape"]["ids"][k]
    top=z["raw"][k]
    assert len(ids)==len(top)<=12
    sent=[u for u in ids if u!=-1]
    before=top[:len(sent)]
    assert sent and sent==ids[:len(sent)] and top[len(sent):]==ids[len(sent):]
    assert 3 not in sent[:-1]and (len(sent)==12 or sent[-1]==3)
    assert all(0<=v<4096 and 0<=w<4096 and mask[w]and (w==v or not mask[v])
               for v,w in zip(before,sent,strict=True))
    bad=sum(u!=v for u,v in zip(before,sent))
    assert z["tape"]["bad"][k]==bad
    return sent,before,bad


def mark(z,k,mask,correct,other,arm):
    a,b,bad=outcome(z,k,mask)
    wrong=next((j+1 for j,(v,w)in enumerate(zip(a,correct))if v!=w),0)
    assert (not wrong)==(a==correct)
    switched=arm!="writer"
    level=z["level"][k]
    assert math.isfinite(level)and 0<=level<=1
    return dict(exact=int(a==correct),raw=int(b==correct),rival=int(other is not None and a==other),
                ties=int(z["ties"][k]),blocked=int(bool(bad)),second=int(switched and z["second"][k]),
                read=int(switched and z["mode"][k]==2),quiet=int(switched and z["mode"][k]==1),
                stopped=int(a==[3]),wrong=wrong)


def summarize_new(proof,i,variant,mask,ids):
    groups=proof["panels"]
    assert set(groups)==set(case.TAGGED)
    assert wire.stamp(proof["saved"])and proof["saved"]["tag"]==groups["known"]["0"]["before"]
    for p in case.TAGGED:
        data=case.heldout(i,p)
        found=groups[p]
        arms=[variant]+(list(count.CONTROLS)if variant=="normal"and p=="known"else [])
        for j,(_,questions,targets)in enumerate(data):
            chunk=found[str(j//12)]
            assert set(chunk["questions"])==set(arms) and len(questions)==7
            assert len(chunk["incoming"])==1+int(p in ("delay","together"))
            if "sham"in arms:assert chunk["questions"]["sham"]==chunk["questions"]["normal"]
            want=[[*(ids(v)if v else ()),3]for v in targets]
            for arm in arms:
                rows=[]
                for k,w in enumerate(want):
                    z=chunk["questions"][arm][str(k)]
                    rows.append(mark(z,j%12,mask,w,want[k^1]if k<6 else None,arm))
                rows.extend(mark(z,j%12,mask,[3],None,variant)for z in chunk["incoming"])
                flags={q:sum(z[q]<<k for k,z in enumerate(rows))for q in rows[0]if q!="wrong"}
                yield dict(seed=i,arm=arm,panel=p,j=j,**flags,
                           wrong="e"+"".join(str(z["wrong"])for z in rows))


def summarize_old(proof,i,variant,mask,base):
    daily=proof["ordinary"]
    assert daily["earlier"]==base["history"]
    assert runner.old.totals(daily["book"])==daily["summary"]
    if variant=="writer":assert daily["summary"]==base["summary"]
    for j in range(16):
        v=daily["book"][str(j)]
        for k,row in enumerate(v["rows"]):
            attempted=routed=0
            for z,a in zip(v["steps"],row["marks"],strict=True):
                sent,raw,bad=outcome(z,k,mask)
                if a["quiet"]:
                    attempted+=int(raw!=[3])
                    assert a["unwanted"]==int(sent!=[3])
                assert a["blocked"]==bad
                routed+=int(variant!="writer"and z["mode"][k]!=0)
            yield dict(seed=i,arm=variant,index=j*12+k,
                       **{key:row[key]for key in ("kind","i","twin","complete","attempts","final",
                                                 "exact","quiet","unwanted","blocked")},
                       unwanted_raw=attempted,routed=routed)


def verify_ordinary(src,i):
    home=src/f"v2blueleaf{i}"/"parent"
    base=read(home/"ordinary0_exam.json")["proof"]
    assert base==read(home/"ordinary0_repeat.json")["proof"]
    assert base["whole"]==wire.PARENTS[i-1] and base["file"]==sha(home/"ordinary0_answers.json")
    assert wire.stamp(read(home/"ordinary0_answers.json"))==base["history"]
    return base


def authenticate(out,i,arm,loader=runner,train=t):
    d=loader.place(out,i)
    exam,repeat=[read(d/(arm+"_"+k+".json"))for k in ("exam","repeat")]
    proof=exam["proof"]
    assert proof==repeat["proof"]
    assert all(z["seconds"]>0 and z["temperature"]<86 and z["peak"]<=6.5*2**30 for z in (exam,repeat))
    pin=proof["pin"]
    assert pin["code"]==loader.source()and pin["variant"]==arm and pin["seed"]==i
    assert pin["tests"]==t.PINS[i-1]==case.old.digest({p:case.heldout(i,p)for p in case.TAGGED})
    assert pin["parent"]==wire.PARENTS[i-1]
    saved=proof["saved"]
    f=d/(arm+"_ongoing.pt")
    assert saved["pin"]==sha(f)and saved["bytes"]==f.stat().st_size
    resume=torch.load(f,map_location="cpu",weights_only=True)
    assert saved["tag"]==resume["valid"]==digest((resume["body"],resume["matrix"]))
    assert resume["body"].shape==(12,28197)and torch.isfinite(resume["matrix"]).all()
    outrow=dict(seed=i,arm=arm,parent=pin["parent"],code=wire.stamp(pin["code"]),
                panel_hash=pin["tests"],device=pin["device_engine"],clock=pin["clock"],mask=pin["mask"],
                model=pin["current"]["net"],state=saved["tag"],bytes=saved["bytes"],proof=wire.stamp(proof),
                ticks=proof["ticks"],seconds=exam["seconds"],repeat_seconds=repeat["seconds"],
                max_temp=max(exam["temperature"],repeat["temperature"]),peak=max(exam["peak"],repeat["peak"]),
                records=sha(d/(arm+"_exam.json")),repeat=sha(d/(arm+"_repeat.json")),memory=saved["pin"])
    return outrow,proof


def lessons(out,s,i,kind,net,ref):
    d=t.folder(out,i,kind)
    fit,pre=read(d/"fit.json"),read(d/"pre.json")
    cfg=fit["config"]
    floor,opt,_=t.new(s,i,kind)
    assert t.restore(d,floor,opt,cfg,100)==pre["tape"][:100]
    assert fit["tape"][:110]==pre["tape"]and fit["tape"][-1]["model"]==ref["net"]
    pools=case.course(i)
    accounts=set()
    promised=set()
    words=set()
    examples=0
    ctr=defaultdict(int)
    curve=[]
    for j,q in enumerate(fit["tape"],1):
        rows=case.draw(i,j,pools)
        assert j==q["step"]and q["digest"]==case.old.digest(rows)
        assert all(math.isfinite(q[n])for n in ("loss","grad"))
        for front,ask,goal,mode in rows:
            accounts.add(front)
            promised.add((front,ask))
            examples+=1
            words.update(re.findall("[A-Za-z]+",front+" "+ask))
            ctr[mode]+=1
        curve.append(dict(seed=i,kind=kind,**{k:q[k]for k in
            ("step","digest","loss","grad","words","hush","decisions","active","targets","references")}))
    assert all(not any(r[0][0]in accounts for r in case.heldout(i,k))for k in case.TAGGED)
    row=dict(seed=i,kind=kind,engine=cfg["engine"],parent=cfg["base"],parameters=cfg["base_n"],
        active=cfg["active"],extra=cfg["state"],initial=cfg["initial"],model=ref["net"],steps=cfg["steps"],
        replay=fit["reload"],rate=cfg["rate"],clip=cfg["clip"],decay=cfg["decay"],rng=cfg["rng"],
        examples=examples,accounts=len(accounts),lessons=len(promised),spelling=cfg["spelling"],
        unique_words=len(words),use=ctr[2],silence=ctr[1]+examples,writes=ctr[0],targets=sum(z["targets"]for z in curve),
        digest=case.old.digest(fit["tape"]),initial_file=ref["initial"],last_file=ref["last"],fit=ref["fit"],
        seconds=fit["seconds"],elapsed=fit["elapsed"],pilot=pre["elapsed"],bound=pre["projected"])
    return curve,row


def export(table,prefix="loom"):
    for k,rows in table.items():
        for j in range(0,len(rows),480):
            report.output(f"{prefix}_{k}_{j//480+1:03d}.csv",rows[j:j+480])


def run(src,out):
    assert os.environ["CIRCUIT_V2_HOME"]==str(out)
    table=defaultdict(list)
    for i in (1,2,3):
        d=t.folder(out,i,"joint").parent
        active=[k for k in count.ARMS if (d/(k+"_repeat.json")).exists()]
        if not active:continue
        base=verify_ordinary(src,i)
        mask=read(src/f"v2seafoldcourse{i}"/"queries.json")["legal"]
        net,s=t.setup(src,i)
        trained={}
        for arm in active:
            row,proof=authenticate(out,i,arm)
            pin=proof["pin"]
            kind="pool" if arm=="pool"else "joint"
            if kind not in trained:
                mod,ref=runner.load(out,s,i,kind)
                trained[kind]=ref
                curve,spec=lessons(out,s,i,kind,mod,ref)
                table["curve"].extend(curve)
                table["lessons"].append(spec)
            assert pin["current"]==trained[kind]and pin["clock"]==base["check"]
            assert pin["mask"]==freeze(torch.tensor(mask,dtype=torch.bool))
            spec=trained[kind]
            row.update(steps=spec["config"]["steps"],replay=10,deck=spec["config"]["sites"])
            table["runs"].append(row)
            table["prior"].extend(summarize_old(proof,i,arm,mask,base))
            table["items"].extend(summarize_new(proof,i,arm,mask,s.ids))
            print(i,arm,row["proof"][:16],flush=True)
        del net,s
    assert table["runs"]
    table.update(count.grade(table))
    export(table)
    count.test()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    run(Path(sys.argv[1]),Path(sys.argv[2]))
