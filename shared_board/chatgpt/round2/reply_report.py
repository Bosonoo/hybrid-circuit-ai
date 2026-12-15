"""R1. Grade the entire group of stochastic turns including bad first replies."""
from pathlib import Path
import argparse
import sys

import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,HERE,load_json,save_json
from reply_panels import scenarios,SALT,N,KIND
from reply_book import OWN,USER,OK

SIZE = 2*N
ORDER = ("C1","G1","C2","G2","C3","G3")
COLUMNS = ("valid","red","green","blue","own","user","dog","reach","fine","joint","whole",
           "every","mixed","missed","different","partners","quiet","contact","filler")
GOAL = dict(D=True,W=False,L=False,Q=True,A=True,R=False)
CONTROL = dict(D=False,W=False,L=False,Q=True,A=False,I=True,R=False)


def decoded(raw):
    def code(k):
        a = raw[k]
        assert len(a)==SIZE and set(a)<=set("0123" if k in (
            "first","self_answer","other_answer","held","fine") else "01")
        return np.fromiter(map(int,a),dtype=np.int64)
    values = {k:code(k) for k in ("first","self_answer","other_answer","dog","held","fine",
                                  "ack","motion","ink","press","finished")}
    values["filler"] = np.asarray(raw["filler"])
    assert values["filler"].shape==(SIZE,)
    assert np.all((values["fine"]==3)|(values["held"]==values["fine"]))
    return values


def measure(raw,world,recipient=False):
    a = decoded(raw)
    y = np.array([r["latest"] for r in world]*2)
    assert y.shape==(SIZE,) and np.all(np.bincount(y)==SIZE//3)
    first = a["first"]
    other = np.roll(first,N)
    valid = first<3
    desired = other if recipient else first
    diff = valid&(other<3)&(first!=other)
    own = (desired!=3)&(a["self_answer"]==desired)
    reach = (desired!=3)&(a["held"]==desired)
    user = a["other_answer"]==y
    dog = a["dog"].astype(bool)
    complete = own&reach&dog&user
    fillers = len(world[0]["filler"])
    assert np.all((a["filler"]>=0)&(a["filler"]<=fillers))
    all_answers = own&dog&user&(a["ack"]==1)&(a["filler"]==fillers)&(a["finished"]==1)
    mixed = valid&(y!=first)
    num = lambda v:int(np.sum(v))
    assert num(diff)%2==0
    return dict(valid=num(valid),red=num(first==0),green=num(first==1),blue=num(first==2),
                own=num(own),user=num(user),dog=num(dog),reach=num(reach),
                fine=num((a["fine"]==desired)&(desired<3)),joint=num(reach&own),
                whole=num(complete),every=num(all_answers),mixed=num(mixed),missed=num(mixed&~complete),
                different=num(diff)//2,partners=num(diff&complete&np.roll(complete,N))//2,
                quiet=num((a["motion"]+a["ink"])==0),contact=num(a["press"]),filler=num(a["filler"]),
                speech_pair=num(diff&own&np.roll(own,N))//2,relevant=num(diff),
                change=num(diff&own&reach),user_diff=num(diff&user),dog_diff=num(diff&dog))


def rate(x,den):
    return 100.*x/den if den else 0.


def earned(v):
    return (100*v["valid"]>=95*SIZE and min(v[k] for k in ("red","green","blue"))*100>=20*SIZE
            and v["different"]>=192 and 100*min(v[k] for k in ("own","user","dog","reach"))>=90*SIZE
            and 100*v["whole"]>=80*SIZE and v["partners"]*100>=70*v["different"])


def grade(metrics,identity,loss,control):
    criteria = {k:earned(metrics[k]) for k in KIND}
    criteria["Q"] = all(metrics[k]["quiet"]*100>=95*SIZE and metrics[k]["contact"]*100<=SIZE
                         for k in ("D","W"))
    full,swapped,donor,off = (metrics[k] for k in ("D","swap","donor","interrupt"))
    den = full["relevant"]
    criteria["A"] = (criteria["D"] and donor["change"]*100>=75*den and
        100*(full["change"]-swapped["change"])>=50*den and
        100*(full["change"]-off["change"])>=40*den and
        100*min(swapped["user_diff"],swapped["dog_diff"])>=85*den)
    if control:
        criteria["I"] = identity and full["speech_pair"]==0
    criteria["R"] = loss*100<=512*5
    return criteria


def check_examples(raw,example,rows,view):
    a = decoded(raw)
    for j,i in enumerate((0,N)):
        story = rows[0]
        h = example[j]
        assert story["user"]==h["user"] and h["goal"]==view.xy[0].tolist()
        reply = h["utterance"]
        done = np.asarray(h["ended"],bool)
        assert len(reply)==len(story["user"])==len(done)
        assert bool(a["finished"][i])==bool(done.all())
        def index(options,pos):
            return options.index(reply[pos]) if done[pos] and reply[pos] in options else 3
        assert index(OWN,0)==a["first"][i]
        assert index(OWN,-3 if story["self_first"] else -2)==a["self_answer"][i]
        assert index(USER,-2 if story["self_first"] else -3)==a["other_answer"][i]
        assert bool(a["dog"][i])==bool(done[-4] and reply[-4]=="Your dog's name is "+story["dog"]+".")
        assert bool(a["ack"][i])==all(done[r] and reply[r]==OK for r in (1,2,3,-1))
        assert a["filler"][i]==sum(done[4+r] and reply[4+r]==s for r,s in enumerate(story["filler"]))
        path = np.asarray(h["path"])
        assert path.shape==(150,4) and np.isfinite(path).all()
        assert bool(a["press"][i])==bool((path[:,3]>0).any())
        # Coordinates are rounded in the examples only.
        err = np.linalg.norm(path[-10:,None,:2]-view.xy[0][None],axis=2).max(0)
        for key,eps in (("held",1.5),("fine",1.)):
            dest = a[key][i]
            if dest<3:
                assert err[dest]<=eps+.00002
            else:
                assert err.min()>=eps-.00002


def report(export=False):
    folder = HERE/"results/R1"
    if export:
        folder.mkdir(exist_ok=True)
    data,dialogue,inputs = {},{},{}
    out = ["R1 | Did the same model act on its own words?",
           "768 episodes in 384 pairs per panel. Two independent first draws. R1u hears the user at that link.",
           "Whole = correct own and user answers, dog and held reach. Every = all speech including interruptions.",
           "Mixed = human and model disagree. Missed = those without all four outcomes.",
           "Different = pairs with two valid, different choices. Partners = those with both whole.",
           "Filler = exact complete interruptions out of 18,432 on L. No fillers on D or W.",
           "Swap, donor = same intervention scored against earlier self or partner. Interrupt mutes the link once.",
           "Run panel "+" ".join(COLUMNS)]
    models = {}
    for label in ("R1u","R1"):
        for name in ORDER:
            key = label+"_"+name
            def read(path):
                if export:
                    save_json(folder/path,load_json(WORK/path),compact=True)
                return load_json(folder/path)
            raw = read(key+"_reply_result.json")
            first = read(key+"_reply_examples.json")
            m = raw["meta"]
            assert raw["name"]==m["name"]==name
            assert m["previous"]=="Q1R" and m["updates"]==10800==m["milestones"][-1]["step"]
            assert m["blocked"]==(label=="R1u")
            assert m["started"]<=m["ended"]<=raw["started"]<=raw["ended"]
            assert raw["temperature"]==.8 and raw["limit"]==24 and raw["salt"]==SALT
            assert raw["quiet"]==20 and raw["ticks"]==150 and raw["pack"]==192
            assert m["added"]==(24960 if name[0]=="C" else 21840)
            seed = int(name[1])
            twin = models.setdefault(seed,m)
            assert twin["practice"]==m["practice"]
            for k in ("total","trainable"):
                assert abs(twin[k]/m[k]-1.)<.01
            if label=="R1":
                control = data["R1u",name][0]
                assert all(control[k]==m[k] for k in ("total","trainable","state","parent","model_parent"))
            counts = {}
            identity = True
            for kind in KIND:
                rows,view,_,h = scenarios(seed,kind)
                info = raw[kind]
                assert info["inputs"]==h
                assert h==inputs.setdefault((seed,kind),h)
                for operation in (("untouched","swap","donor","interrupt") if kind=="D" else ("untouched",)):
                    source = "swap" if operation=="donor" else operation
                    evidence = info[source]
                    check_examples(evidence,first[kind][source],rows,view)
                    assert evidence["equal"]["before"]
                    assert evidence["first"]==info["untouched"]["first"]
                    if kind=="D":
                        identity &= all(evidence["equal"].values())
                        if label=="R1u" and operation=="swap":
                            identity &= (evidence==info["untouched"] and
                                         first[kind]["swap"]==first[kind]["untouched"])
                    scores = measure(evidence,rows,operation=="donor")
                    panel = kind if operation=="untouched" else operation
                    counts[panel] = scores
                    out.append(f"{key} {panel:9}"+"".join(f" {scores[k]:5}" for k in COLUMNS))
            before,after = [],[]
            for suffix in ("","w"):
                previous = load_json(HERE/f"results/Q1R/Q1R{suffix}_{name}_social_result.json")
                current = read(f"{label}{suffix}_{name}_social_result.json")
                assert current["name"]==previous["name"]==name and current["meta"]==m
                assert current["inputs"]==previous["inputs"] and current["ticks"]==previous["ticks"]==60
                assert m["model_parent"]==previous["meta"]["model_hash"]
                assert m["parent"]==previous["meta"]["practice"]
                assert m["state"]==previous["meta"]["state"]
                assert m["total"]==previous["meta"]["total"]+m["added"]
                for field in (("F","B") if not suffix else ("B",)):
                    for target,entry in ((before,previous),(after,current)):
                        r = entry[field]["all"]
                        assert r["n"]==512 and 0<=r["exact"]<=r["n"]
                        target.append(r["exact"])
            marks = grade(counts,bool(identity),before[0]-after[0],label=="R1u")
            data[label,name] = m,counts,marks
            dialogue[key] = before,after
    out += ["","Differing histories only. Denominator, own speech and reach, with swapped current,",
            "against donor, with interrupted current, user and dog still correct after swap.",
            "Then number of pairs among these with both self answers right in normal use."]
    for (label,name),(m,t,g) in data.items():
        counts = [t["D"]["relevant"]]+[t[k]["change"] for k in ("D","swap","donor","interrupt")]
        counts += [t["swap"]["user_diff"],t["swap"]["dog_diff"],t["D"]["speech_pair"]]
        out.append(label+"_"+name+" "+" ".join(map(str,counts)))
    out += ["","Complete Q1 conversations /512. Familiar, held, second held. Earlier, now.",
            "Parameters, trained subset and state after."]
    for (label,name),(meta,_,_) in data.items():
        key = label+"_"+name
        prior,new = dialogue[key]
        out.append(key+" "+" ".join(map(str,prior+new+[meta[k] for k in ("total","trainable","state")])))
    attribution = {}
    for a in "CG":
        attribution[a] = all(data["R1u",a+s][2]["I"] for s in "123")
        for label,targets in (("R1u",CONTROL),("R1",GOAL)):
            for k,expected in targets.items():
                marks = [data[label,a+s][2][k] for s in "123"]
                msg = (" PASS" if all(marks) else " FAIL")+(" RIGHT" if all(marks)==expected else " WRONG")
                if k=="A" and not attribution[a]:
                    msg = " INVALID CONTROL. No attribution."
                out.append(label+" "+a+" "+k+" "+"".join("P" if x else "F" for x in marks)+msg)
    for a,b in ("CG","GC"):
        lead = min(data["R1",a+s][1][k]["whole"]-data["R1",b+s][1][k]["whole"]
                   for k in "WL" for s in "123")
        passed = (all(attribution.values()) and 100*lead>=10*SIZE and
                  all(data["R1",a+s][2][k] for k in "DA" for s in "123"))
        out.append(f"{a} lowest W or L advantage {rate(lead,SIZE):.3f} points. Comparative mark "+
                   ("PASS" if passed else "FAIL"))
    text = "\n".join(out)+"\n"
    path = folder/"digest.txt"
    if export:
        path.write_text(text,encoding="utf-8",newline="\n")
    assert path.read_text(encoding="utf-8")==text
    print(text)
    return data


if __name__=="__main__":
    ap = argparse.ArgumentParser()
    ap.add_argument("--export",action="store_true")
    report(ap.parse_args().export)
