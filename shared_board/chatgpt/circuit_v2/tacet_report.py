"""TACET. Reopen the actual model and trial receipts. Keep the masked text pack local."""
from pathlib import Path
import json,sys,shutil
from unittest.mock import patch
sys.path.insert(0,str(Path(__file__).resolve().parent))
import playroom_report as old
import matinee_report as practice
import tacet_run as run
from tacet_run import ARMS,pin,fit,read,sha,STAMP,DECK,LIMIT,rows,cards
from tacet_counts import FIELDS,KEEP,verify,total
from report import output


def private(h,i):
    d=h/run.ROOT
    assert h==h.resolve() and d==d.resolve() and d.is_dir()
    assert i in (1,2,3)and not any((x/".git").exists()for x in (d,*d.parents))
    return d/f"cards{i}.jsonl"


def responses(i,a,z,lex,pool):
    with patch.object(old,"play",cards.play),patch.object(old,"PANELS",cards.PANELS),patch.object(old,"EARLIER",()):
        for r in old.examine(i,a,z,lex,{}):
            j,p=r["j"],r["panel"]
            stop=int(p in cards.QUIET)
            k,n=divmod(j,12)
            packet=z["trials"]["main"+str(k)]["answers"][p]["response"]
            first=packet["tape"]["ids"][n][0]
            attempt=packet["attempt"][n][0]
            solo=packet["solo"][n][0]
            choice=packet["choice"][n]
            sent=int(attempt!=3)
            assert r["quiet"]==int(first==3 and not r["pieces"]and not packet["tape"]["bad"][n])
            assert r["quiet"]or sent
            own=int(solo==3)
            quiet=r["quiet"]
            ready=r["ready"]
            allowed=int(r["ended"]and ready and not r["raw"]and r["follow"]and quiet==stop and (stop or r["pieces"]>0))
            signature="none"
            if p in ("direct","reword","other")and r["pieces"]:
                q=cards.play(p)[j]
                t,name,site=q["role"]
                card=dict(tool=t,person=name,place=site,purpose=q["aim"],story=old.packet(packet,n,lex)[0])
                signature=pin(card)
                assert signature==r["signature"]and pool.setdefault(signature,card)==card
            literal=r["action"]*r["problem"]*r["result"]
            r.update(signature=signature,story=1-stop,eligible=allowed,excess=int(not ready or (stop and sent)))
            yield dict(**r,stop=stop,planned=int(choice==stop),choice=choice,author=solo,first=first,
                unmasked=attempt,prior_route=packet["routes"][n][0],natural=own,stopped=quiet,changed=int(own!=quiet),
                sent=sent,correct=int(quiet==stop),literal=literal,delivery=allowed*(1 if stop else literal),
                done=r["ended"],bad=int(r["raw"]>0),attempted=sent*stop)


def group(h,i):
    lex=old.Lexicon(h,i)
    assert cards.exam(lex)==STAMP
    ref=run.source(h,i)
    result={k:[]for k in FIELDS}
    pool={}
    for a in ARMS:
        d=run.place(h,i,a)
        x,y=[read(d/(n+".json"))for n in ("exam","repeat")]
        z=x["proof"]
        assert z==y["proof"]and pin(z)==x["stamp"]==y["stamp"]and z["code"]==run.code()
        assert (z["seed"],z["arm"],z["limit"],z["expanded"],z["deck"])==(i,a,LIMIT,STAMP,DECK)
        w=z["model"]
        assert pin(ref)==w["control"]and w["n"]==52733417
        if a=="game":run.compare(h,i,z["trials"],z["practice"],w)
        receipt=fit.snapshot(h,i,a)
        cfg=receipt["cfg"]
        assert (w["trained"],w["snapshot"])==(receipt["mark"]["model"],receipt["mark"]["file"])
        assert cfg["course"]==fit.expected(i,a)[0]
        pre=read(fit.place(h,i,a)/"pre.json")
        tag=dict(seed=i,arm=a)
        steps=[]
        for r in receipt["tape"]:
            steps.append(dict(**tag,**{k:r[k]for k in ("j","ordinary","joint","ticks","live","pieces",
                    "marked","prompt","precise","lesson","aligned","rehearsal","retained")},
                 samples="/".join(r["samples"]),model=r.get("model","none"),optim=r.get("optim","none"),
                 grad=round(r["grad"]*1.e6),cost=round(r["cost"]*1.e6),gradients=r.get("gradients","none")))
        with patch.object(practice,"PANELS",("exact","cancel")):
            rehearsed=list(practice.grade(dict(source="longkeel",trials=z["practice"]),lex,i,a,{}))
        data=dict(steps=steps,items=list(old.command(i,a,z,lex,ref)),orders=list(old.challenge(i,a,z,lex)),
                  prior=list(old.annotate(z["earlier"],i,a,lex,LIMIT)),practice=rehearsed)
        for k,series in data.items():result[k].extend(series)
        result["answers"].extend(responses(i,a,z,lex,pool))
        result["runs"].append(dict(**tag,**w,exam=x["stamp"],repeat=sha(d/"repeat.json"),code=pin(z["code"]),
             first=cfg["first"],adjust=cfg["adjust"],course=cfg["course"],deck=STAMP,cfg=pin(cfg),
             live=sum(v["live"]for v in steps),pieces=sum(v["pieces"]for v in steps),
             ticks=sum(v["ticks"]for v in steps),steps_total=z["steps"],replay=receipt["repeat"],
             pre_ms=round(pre["total"]*1000),fit_ms=round(receipt["total"]*1000),
             exam_ms=round(x["seconds"]*1000),repeat_ms=round(y["seconds"]*1000),
             temperature=max(receipt["warm"],x["temp"],y["temp"]),
             peak=max(receipt["peak"],x["peak"],y["peak"]),**{k:pin(v)for k,v in data.items()}))
    # Read only new cards. Previously read cards use the masked DRESSCIRCLE
    # rating on the identical combination of intended roles, goal and words.
    known={u["signature"]:u["card"]for u in rows("cases","dresscircle")if u["seed"]==i and u["cycle"]==2 and u["card"]}
    assert known
    novel=sorted(set(pool)-set(known),key=lambda k:pin(("tacet",i,k)))
    order={k:n+1 for n,k in enumerate(novel)}
    text="".join(json.dumps(dict(id=order[k],**pool[k]),ensure_ascii=False)+"\n"for k in novel).encode()
    path=private(h,i)
    if not path.exists():
        assert shutil.disk_usage(h).free>17*2**30+len(text)and len(text)<10**7
        with path.open("xb")as f:f.write(text)
    assert text==path.read_bytes()
    for v in result["answers"]:
        sig=v["signature"]
        v.update(card=order.get(sig,0),previous=known.get(sig,0))
        assert int(v["card"]!=0)+int(v["previous"]!=0)==int(sig!="none")
        if v["arm"]=="game":assert not v["card"]
    for r in result["runs"]:
        r["answers"]=pin([v for v in result["answers"]if v["arm"]==r["arm"]])
    result["packs"].append(dict(seed=i,n=len(novel),cards=sha(path),known=len(set(pool)&set(known)),
                                 source=pin(result["answers"])))
    print("TACET masked",i,len(novel),sha(path),flush=True)
    return result


def report(h):
    t={k:[]for k in FIELDS}
    for i in (1,2,3):
        if not all((run.place(h,i,a)/"repeat.json").is_file()for a in ARMS):continue
        for k,v in group(h,i).items():t[k].extend(v)
    t.update(total(t))
    for k,g in t.items():
        for j in range(0,len(g),432):output(f"tacet_{k}_{j//432+1:03d}.csv",g[j:j+432])
        assert list(rows(k,"tacet"))==g,k
    verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    report(Path(sys.argv[1]))
