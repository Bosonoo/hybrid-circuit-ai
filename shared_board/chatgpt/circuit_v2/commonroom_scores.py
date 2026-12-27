"""COMMONROOM summaries. Hash the drafts, retain text in the private trial area."""
from pathlib import Path
import sys,os
from collections import defaultdict
sys.path.insert(0,str(Path(__file__).resolve().parent))
import commonroom_run as job
from commonroom_run import api,wire,read,torch,c,replay,freeze,teacher
from tokenizers import Tokenizer
import commonroom_counts as totals
from loom_scores import export


def take(report,b,limit,mask):
    sent=report["tape"]["ids"][b]
    proposed=report["raw"][b]
    assert len(sent)==len(proposed)<=limit
    used=[u for u in sent if u!=-1]
    before=proposed[:len(used)]
    assert 3 not in used[:-1]and used and (len(used)==limit or used[-1]==3)
    assert all(k==-1 for k in proposed[len(used):]+sent[len(used):])
    assert all(mask[a]and (a==p or not mask[p])for a,p in zip(used,before))
    assert sum(a!=p for a,p in zip(used,before))==report["tape"]["bad"][b]
    return used,before


def score(tok,rows,mask,value,b):
    goal,extra=value[1:]
    tape=[take(z,b,w,mask)for z,w in zip(rows,c.LIMIT,strict=True)]
    want=lambda s:[v+8 for v in tok.encode(s).ids]+[3]
    ok=lambda k:int(tape[k][0]==want(goal[k]))
    t=tape[3][0]
    words=tok.decode([v-8 for v in t if v>=8])
    result=c.story(words,t[-1]==3,goal[1],goal[2],*extra)
    result.update(owner=ok(1),destination=ok(2),intro=ok(0),stop=ok(5),return_ok=ok(4),
               complete=int(all(ok(q)for q in (0,1,2,4,5))and result["consistent"]),
               raw=sum(tape[j][1]!=[3]for j in (0,5)),
               unwanted=sum(tape[j][0]!=[3]for j in (0,5)),
               blocked=sum(z["tape"]["bad"][b]for z in rows),
               tied=sum(z["ties"][b]for z in rows),
               returned=int(tape[4][0]==want(goal[2])),
               story_hash=wire.stamp(t),location_hash=wire.stamp(tape[2][0]))
    return result


def load_pair(out,i):
    d=api.directory(out,i)
    a,b=[read(d/(n+".json"))for n in ("exam","repeat")]
    assert a["proof"]==b["proof"]
    z=a["proof"]
    assert z["pin"]["code"]==job.code()and z["pin"]["seed"]==i
    assert z["pin"]["parent"]==wire.PARENTS[i-1]
    assert all(0<r["seconds"]<14400 and r["temperature"]<86 and r["peak"]<=6.5*2**30 for r in (a,b))
    return d,z,a,b


def run(home,out):
    assert os.environ["CIRCUIT_V2_HOME"]==str(out)
    table=defaultdict(list)
    alphabet=home/"v2books/edition1/alphabet.json"
    assert wire.digest(alphabet)==wire.ALPHABET
    tok=Tokenizer.from_file(str(alphabet))
    for i in (1,2,3):
        d=api.directory(out,i)
        if not (d/"repeat.json").exists():continue
        d,z,a,b=load_pair(out,i)
        mask=read(home/f"v2seafoldcourse{i}"/"queries.json")["legal"]
        assert z["pin"]["mask"]==freeze(torch.tensor(mask,dtype=torch.bool))
        data=c.deck(i)
        assert z["pin"]["tests"]==job.PINS[i-1]==c.case.old.digest(data)
        root=teacher.root(out,"prior")
        parent=teacher.place(root,i)
        expected=read(parent/"normal_exam.json")["proof"]
        assert expected==read(parent/"normal_repeat.json")["proof"]
        pin=z["pin"]
        assert wire.stamp(expected)==pin["prior"] and pin["checkpoint"]==expected["pin"]["current"]
        assert pin["checkpoint"]["last"]==wire.digest(parent/"joint"/"step2048.pt")
        table["runs"].append(dict(seed=i,ticks=z["ticks"],seconds=a["seconds"],repeat_seconds=b["seconds"],
              peak=max(a["peak"],b["peak"]),thermal=max(a["temperature"],b["temperature"]),
              parent=pin["parent"],mixer=pin["checkpoint"]["net"],tests=pin["tests"],prior=pin["prior"],
              code=wire.stamp(pin["code"]),proof=wire.stamp(z),exam=wire.digest(d/"exam.json"),
              repeat=wire.digest(d/"repeat.json")))
        for j,record in enumerate(data):
            for key in c.ARMS:
                seq=z["scores"][str(j//12)]["arms"][key]["steps"]
                row=score(tok,seq,mask,record,j%12)
                route=seq[3]["mode"][j%12]
                table["histories"].append(dict(seed=i,j=j,arm=key,story_retrieval=int(key!="writer"and route==2),**row))
        if (d/"solo_repeat.json").exists():
            first,last=[read(d/("solo_"+p+".json"))for p in ("exam","repeat")]
            f=first["proof"]
            assert f==last["proof"] and f["tag"]==wire.digest(d/"solo_ongoing.pt")
            assert f["fit"]==read(d/"companion.json")["checksum"]
            assert read(d/"companion.json")["metadata"]["mixer"]==pin["checkpoint"]["net"]
            assert f["deck"]==wire.stamp(data[0][0])
            comparison=score(tok,f["items"],mask,data[0],0)
            group=z["scores"]["0"]["arms"]["joint"]["steps"]
            parity=[take(left,0,lim,mask)[0]==take(right,0,lim,mask)[0]
                    for left,right,lim in zip(f["items"],group,c.LIMIT,strict=True)]
            table["solo"].append(dict(seed=i,checkpoint=f["fit"],state=f["tag"],proof=wire.stamp(f),
                   ticks=f["clock"],same=sum(parity),same_story=int(parity[3]),
                   seconds=sum(first["seconds"]),repeat_seconds=sum(last["seconds"]),**comparison))
    assert table["runs"]
    table.update(totals.grade(table["histories"]))
    export(table,"commonroom")
    totals.test()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    run(Path(sys.argv[1]),Path(sys.argv[2]))
