"""Score LINOTYPER, with diagnostics after the visit on its exact parent."""
from collections import defaultdict
from pathlib import Path
import sys
from hashlib import sha256
sys.path.insert(0,str(Path(__file__).resolve().parent))
import report
import linotype_world as world
from marquee_scores import FAMILIES,H,ALPHABET,Tokenizer,c,lesson,occurrences


from linotype_scores import marks,body,rates
from linotyper_cell import MODES


def grade(ref,site,target,tok,key):
    values=[]
    rest,plain,story=ref["strength"]
    assert abs(rest+plain+story-1)<1.e-6 and min(rest,plain,story)>=0
    arms=ref["paths"]
    assert set(arms)==set(MODES) and arms["selected"]["draft"]==ref["draft"]
    for arm in MODES:
        path=arms[arm]
        seq=path["draft"]
        words=tok.decode([i-8 for i in seq if i>=8])
        right,facts,action=marks(site,words,seq[-1]==3,target)
        values.append(dict(**key,mode=arm,rest=rest,plain=plain,story=story,
            result=world.digest(words),pieces=world.digest(seq),end=path["last"],characters=len(words),
            ready=int(seq[-1]==3),blocked=path["invalid"],right=right,facts=facts,action=action))
    return values


def measure(data,a,i,tok):
    p=Path("v2linotyper"+a+str(i))
    if not (H/p/"replay.json").exists():return
    run=report.read(p/"exam.json")
    check=report.read(p/"replay.json")
    info=run["proof"]
    assert info==check["proof"] and info["seed"]==i and info["author"]==a
    old=Path("v2cuebookr"+a+str(i))
    permit=Path("v2penrest"+str(i))/"replay.json"
    cc=report.read(permit)["proof"]
    assert cc["seed"]==i and report.FILES[permit.as_posix()]==info["permission"] and info["units"]==3
    arm="gru" if a=="bareequalres"else "rc"
    receipt0=permit.parent/(arm+".json")
    prior=report.read(receipt0)
    assert report.FILES[receipt0.as_posix()]==cc["runs"][arm] and prior["practice"]["final"]==info["intent"]
    receipt=report.read(old/"replay.json")
    assert info["origin"]==report.FILES[(old/"replay.json").as_posix()]
    assert receipt["proof"]["teacher"]==info["writer"] and receipt["proof"]["learnt"]==info["training"]
    head=dict(author=a,seed=i,face=info["eye"]["face"])
    deck=list(world.visits(head["face"]))
    assert info["order"]==world.digest(deck)
    controls=lesson.controls()
    obs={}
    rows=[]
    paths=[]
    for t,v in enumerate(deck):
        k,site,arm,case=v
        f,j,q,d,words=site
        name="trial%02d"%t
        visit=report.read(p/(name+".json"))
        assert info["trials"][name]==report.FILES[(p/(name+".json")).as_posix()]
        assert visit["receipt"]==world.digest(v)and visit["visit"]==t
        if arm=="ordinary":
            ref=visit["control"]
            assert ref["index"]==k and ref["altered"]==ref["eye"]and len(ref["eye"])==64
            assert k not in obs
            obs[k]=ref
        else:assert visit["control"]=={}
        if f=="retained":target=controls[j][q][1]
        elif q:target=c.trial(f,j,*c.DIRECTIONS[d])[c.BRANCHES[q]]
        else:target=""
        z=body(visit,info["trials"][name],site,obs[k],tok,target)
        if arm=="ordinary":
            result=grade(obs[k],site,target,tok,dict(**head,index=k,form=f,q=q))
            choice=next(item for item in result if item["mode"]=="selected")
            assert (z["planned"],z["clean"])==(choice["pieces"],choice["right"])
            paths.extend(result)
        rows.append(dict(**head,trial=t,index=k,form=f,j=j,q=q,d=d,arm=arm,delay=case["delay"],
                         scene=case["scene"],**z))
    stats=rates(rows)
    data["controls"].extend(paths)
    late={r["index"]:r for r in paths if r["mode"]=="original"}
    assert len(late)==24
    for mode in MODES:
        current=[r for r in paths if r["mode"]==mode]
        assert len(current)==24
        old=[r for r in current if r["form"]=="retained"]
        story=[r for r in current if r["form"]!="retained"and not r["q"]]
        ask=[r for r in current if r["form"]!="retained"and r["q"]]
        assert len(old)==8 and len(story)==4 and len(ask)==12
        def worse(r):return int(r["right"]<late[r["index"]]["right"])
        def better(r):return int(r["right"]>late[r["index"]]["right"])
        data["contrast"].append(dict(**head,mode=mode,older=sum(r["right"]for r in old),
            wrong_voice=sum(r["q"]==3 and r["characters"]>0 for r in old),
            whole=sum(r["right"]for r in story),facts=sum(r["facts"]for r in story),
            answers=sum(r["right"]for r in ask),loss=sum(map(worse,current)),gain=sum(map(better,current)),
            old_loss=sum(map(worse,old)),old_gain=sum(map(better,old))))
    stats["lost"]=sum(r["right"]<late[r["index"]]["right"] for r in rows if
                         r["arm"]=="ordinary"and r["form"]=="retained")
    stats["passed"]*=int(stats["lost"]==0)
    assert stats["ticks"]==run["ticks"]==check["ticks"]
    data["visits"].extend(rows)
    data["actors"].append(dict(**head,writer=info["writer"],gate=info["gate"],
              matched=info["matched"],intent=info["intent"],current=info["current"],
              permission=info["permission"],training=info["training"],sensor=info["eye"]["learned"],
              motor=info["hand"]["motor"],state=info["state"],coefficients=info["hand"]["hand"],
              collective=world.digest(info["modules"]),origin=info["origin"],deck=info["order"],
              exam=report.FILES[(p/"exam.json").as_posix()],replay=report.FILES[(p/"replay.json").as_posix()],
              seconds=run["seconds"],again=check["seconds"]))
    data["panels"].append(dict(**head,**stats))


def emit():
    book=H/"v2books/edition1/alphabet.json"
    assert sha256(book.read_bytes()).hexdigest()==ALPHABET
    tok=Tokenizer.from_file(str(book))
    data=defaultdict(list)
    for i in range(1,4):
        for a in FAMILIES:measure(data,a,i,tok)
    for k,items in data.items():
        for j in range(0,len(items),120):
            report.output("linotyper_%s_%02d.csv"%(k,j//120+1),items[j:j+120])
    print("LINOTYPER",{k:len(v)for k,v in data.items()})


if __name__=="__main__":emit()
