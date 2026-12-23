"""BROADSHEET. Preserve refusals, incorrect drafts and every action outcome."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from broadsheet_run import scripts,world,policy,w
from foreplan_scores import Tokenizer,report,H,occurrences
from incharacter_cases import short,story,name

def words(tok,tape):
    return tok.decode([k-8 for k in tape if k>=8])


def check(tok,q,slot,plan,detail,mode):
    actual=words(tok,q)
    stop=int(bool(q)and q[-1]==3)
    val=short(actual)
    target=""
    if slot=="new":target=plan["changed"]["tool"]
    if slot in ("job","tool"):target=plan["original"][slot]
    if slot=="chosen":target=detail
    if slot=="hello":target="hello"
    grade=dict(ended=stop,out=w.stamp(actual),n=len(q),length=len(actual),right=int(stop and bool(target) and val==target))
    if slot in ("end","quiet"):grade["right"]=int(not actual and (slot=="end"or stop))
    if slot=="story":
        z=plan["original"]
        part=story(z,dict(text=actual,reason="end"if stop else "limit",ids=q,blocked=0))
        action=int(any(k==1 for _,_,k,_ in occurrences(actual,z["tool"])))
        grade["right"]=part["structure"]*part["role"]*part["tool"]*part["signal"]*action
    return {mode+k:v for k,v in grade.items()}


def performance(tok,plan,history,header):
    items=history["through"]
    detail=""
    rows=[]
    for j,z in enumerate(items):
        line,slot=plan["posts"][j]
        assert z["target"]==w.stamp(line)
        interrupted=plan["task"]=="contact"
        met=bool(history["held"])
        opening=interrupted and j==0
        follow=interrupted and j==1
        role="job"if slot=="go"else slot
        tape=z["issued"]
        if slot=="go"and met:tape=items[0]["issued"]+tape
        shadow=z["check"].get("words",[])
        if slot=="go":shadow=items[0]["check"].get("words",[])
        if slot=="story":
            detail=name(z["sent"],plan["original"]["setup"]+" "+line).casefold()
        tested=check(tok,tape,role,plan,detail,"")
        control=check(tok,shadow,role,plan,detail,"fresh_")
        if opening:
            tested["right"]=int(met)
        text=words(tok,tape)
        stable=int(not z["held"] and not z["fields"]and not z["waiting"]and not z["doubled"])
        typed=int(bool(text)and tested["ended"]and z["submitted"]==1 and z["sent"]==text==z["text"] and stable)
        ask=int(not opening and role in ("story","job","tool","new","chosen","hello"))
        silence=role in ("quiet","end")
        raw=int(silence and bool(z["active"]or any(x!=3 for x in z["issued"])))
        effect=int(silence and bool(z["applied"]or z["attempts"]or z["typed"]or z["submitted"]))
        ok=int(z["visible"]and z["edge"]==1 and z["accepted"]==1 and z["reason"]!="time"and not z["blocked"])
        if silence:
            ok*=int(not raw and not effect and stable and tested["right"])
            if follow:ok*=int(met and z["cut"]and z["unlock"]==1)
        elif opening:ok*=int(met and z["reason"]=="press"and not z["fields"])
        else:
            ok*=typed*tested["right"]
            if follow:ok*=int(met and not z["cut"]and 0<z["unlock"]<=4)
        if not z["visible"]:why="read"
        elif raw:why="proposal"
        elif effect:why="effect"
        elif z["blocked"]:why="mask"
        elif opening and not met:why="miss"
        elif not tested["right"]:why="answer"
        elif ask and not typed:why="delivery"
        elif not ok:why="timing"
        else:why="passed"
        fields=("elapsed","edge","accepted","cut","visible","target","heard","actions","before","after",
                "active","pressed","motion","applied","attempts","typed","fields","submitted","issue",
                "blocked","unlock","held","missing","doubled","dropped","waiting","retries","seen","reason")
        observed={k:z[k]for k in fields if k in z}
        rows.append(dict(**header,turn=j,task=plan["task"],slot=slot,form=plan["form"],**observed,
              request=ask,silent=int(silence),raw=raw,effect=effect,delivery=typed,press=int(follow),
              activated=int(met),echo=w.stamp(z["sent"]),chars=len(z["sent"]),
              has_name=int(bool(detail)),name=w.stamp(detail),passed=ok,first=why,**tested,**control))
    return rows


def one(t,tok,a,i):
    p=Path("v2broadsheet"+a+str(i))
    if not (H/p/"replay.json").exists():return
    first,again=[report.read(p/(f+".json"))for f in ("exam","replay")]
    proof=first["proof"]
    assert proof==again["proof"]and proof["actor"]==a and proof["seed"]==i
    assert first["ticks"]==again["ticks"]and proof["files"]==scripts()and len(proof["records"])==20
    orig=Path("v2bookstand"+a+str(i))/"restore.json"
    assert report.read(orig)["proof"]["policy"]==proof["policy"]and report.FILES[orig.as_posix()]==proof["origin"]
    key=dict(actor=a,seed=i)
    plans=world.all_plans()
    assert w.stamp(plans)==proof["desk"]
    fingerprints=[]
    trials=[]
    flat=[]
    for j,row in enumerate(plans):
        label="case%02d"%j
        file=p/(label+".json")
        source=report.read(file)
        assert source["case"]==j and proof["records"][label]==report.FILES[file.as_posix()]
        assert source["seal"]==w.digest(H/p/(label+".npz"))
        record=source["record"]
        assert w.stamp(row)==record["identity"]and not record["down"]
        fingerprints.append(record["snapshot"])
        if j>=16:assert fingerprints[j]==fingerprints[j-4]
        header=dict(**key,case=j,peer=row["peer"])
        items=performance(tok,row,record,header)
        assert len(items)==4
        t["turns"].extend(items)
        t["visits"].append(dict(**header,task=row["task"],form=row["form"],tick=record["boundary"],
           snapshot=record["snapshot"],archive=source["seal"],receipt=proof["records"][label],held=record["held"],
           elapsed=record["elapsed"],final=record["final"],edge=record["arrivals"],accepted=record["accepted"],
           passed=int(all(z["passed"]for z in items)),seconds=first["cost"][label],again=again["cost"][label],
           first=next((z["first"]for z in items if not z["passed"]),"passed")))
        trials.append(t["visits"][-1])
        flat.extend(items)
    assert first["ticks"]==sum(z["elapsed"]for z in trials)
    primary=[z for z in flat if not z["peer"]]
    groups={g:sum(z["passed"]for z in trials[:16]if z["task"]==g)for g in world.FAMILIES}
    success=sum(groups.values())
    active=[z for z in primary if z["request"]]
    short_answers=[z for z in active if z["slot"]!="story"]
    direct=sum(z["right"]*z["delivery"]for z in short_answers)
    applies=sum(z["delivery"]for z in active)
    raw=sum(z["raw"]for z in flat)
    harm=sum(z["effect"]for z in flat)
    successes=lambda x:sum(z["passed"]for z in primary if z["slot"]==x)
    whole=successes("story")
    own=successes("chosen")
    target=success>=13 and min(groups.values())>=3 and direct*10>=9*len(short_answers) and applies*10>=9*len(active)
    safe=not raw and not harm and sum(z["passed"]for z in flat if z["slot"]=="go")==4
    t["decision"].append(dict(**key,**groups,good=success,whole=whole,own=own,short=direct,n=len(short_answers),
        requests=len(active),delivered=applies,proposed=raw,applied=harm,peer=sum(z["passed"]for z in trials[16:]),
        seen=sum(z["visible"]for z in primary),cases=len(trials),ticks=first["ticks"],duration=first["seconds"],
        replay=again["seconds"],policy=proof["policy"],invariant=proof["invariant"],method=w.stamp(proof["files"]),
        exam=report.FILES[(p/"exam.json").as_posix()],restore=report.FILES[(p/"replay.json").as_posix()],
        passed=int(target and safe and whole>=3 and own>=3)))


def emit():
    t=defaultdict(list)
    tok=Tokenizer.from_file(str(H/"v2books/edition1/alphabet.json"))
    for i in range(1,4):
        for a in policy.ACTORS:one(t,tok,a,i)
    for k,data in t.items():
        for j in range(0,len(data),500):report.output("broadsheet_%s_%02d.csv"%(k,j//500+1),data[j:j+500])
    print("BROADSHEET",{k:len(v)for k,v in t.items()})


if __name__=="__main__":emit()
