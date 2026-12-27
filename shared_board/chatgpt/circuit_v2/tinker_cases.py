"""TINKER. Balanced synthetic teaching cases and paired visits."""
import random,re,sys
from collections import Counter
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import tinker_world as u
import briar_cases as base
from briar_cases import (s,text,STEPS,WIDTH,fact,prompt,math_turn,NAMES,HELP,KID,
                         TOOL,STAY,seal)
ARMS=("fixed","varied")
PANELS=("familiar","left","right")
SALT=40183799


def choice(seed,index,arm,stream):
    assert seed in (1,2,3) and arm in ARMS and 0<=index<STEPS and 0<=stream<=5
    block,j=divmod(index,16)
    perm=random.Random(SALT+2011*seed+19*block+stream)
    task=perm.sample(range(16),16)[j]
    family=task//4
    # Each 64 updates include every combination of rotation by zero or one
    # and broken item two or three for each task. A 16-visit block always
    # uses every physical tool once working and once as a distraction.
    schedule=random.Random(SALT+810173*seed+121*stream+family*17+block//4)
    sign=schedule.sample(range(4),4)[block%4]
    return task,(sign%2 if arm=="varied" else 0),2+sign//2


def lesson(seed,index,arm,stream):
    return u.scene(*choice(seed,index,arm,stream))


def pair(seed,index,arm):
    # Re-initializing a PRNG per item also keeps a chain of rejections from
    # changing the rest of the trial.
    r = random.Random(31709159 + seed * 5003 + index)
    scene=lesson(seed,index,arm,0)
    a, b = r.sample(s.PEOPLE, 2)
    kid = r.choice(s.KIDS)
    fr = r.randrange(len(text.FRAMES))
    ask_first = index % 4 != 0
    heading = r.choice(NAMES)
    q = prompt(r, scene)
    later = [math_turn(r), (r.choice(KID), kid)]
    last = r.choice(HELP)
    style = (r.randrange(2), r.randrange(4), r.randrange(2))
    narration = r.getrandbits(64)
    both = []
    for owner, other in ((a,b),(b,a)):
        info = fact(scene,owner,other,*style)
        tale, event = text.render(random.Random(narration), scene, kid, owner, fr)
        before = [(info+" "+heading,owner)] if ask_first else []
        turns = before + [(q if ask_first else info+" "+q, tale)] + later + [(last,owner)]
        both.append((turns, int(ask_first), event, kid, fr))
    return both


def briefs(seed,j,arm):
    r = random.Random(71039 + seed*5011 + j)
    for k in range(1,6):
        mode=(j+k-1)%8
        scene=lesson(seed,j,arm,k)
        a,b = r.sample(s.PEOPLE,2)
        obs = fact(scene,a,b,r.randrange(2),r.randrange(4),r.randrange(2))
        tool, bad = scene[1:3]
        one = (obs + " " + r.choice(NAMES),a)
        last = r.choice(HELP)
        detail = r.choice(TOOL),tool
        silence = (r.choice(STAY),"")
        if mode == 0:
            yield [one,silence,detail,(last,a)]
        elif mode == 1:
            yield [one,("A real change. "+a+" gives the "+tool+" to "+b+". Who has it now?",b),
                   ("Who used to have it?",a)]
        elif mode == 2:
            yield [one,("Imagine "+a+" gave the "+tool+" to "+b+". Would that change the owner?","Yes."),
                   ("Nothing changed in real life. Who holds it now?",a)]
        elif mode == 3:
            yield [one,("Can we solve it? Say yes or no.","Yes."),
                   ("What is the broken item called?",bad),detail]
        elif mode == 4:
            yield [one,("Describe the solution in two sentences.",
                         a+" used the "+tool+" "+scene[3]+". "+scene[4]+"."),
                   (last,a)]
        elif mode == 5:
            yield [(obs+" "+silence[0],""),(last,a),detail]
        elif mode == 6:
            yield [one,math_turn(r),detail,("Who could not help?",b)]
        else:
            yield [one,("Tell a story later, but for now say nothing.",""),math_turn(r),(last,a)]


def panel(kind,swap):
    # The earlier question is recorded for a separate short-answer test.
    # In the story and quiet visits the first displayed turn already carries
    # the facts and request. The earlier question never enters the writer.
    assert kind in PANELS and swap in (0,1)
    out=[]
    for j,row in enumerate(base.panel(swap,True)):
        task=(j//3)*4+j%3
        good,bad={"familiar":(0,2),"left":(2,3),"right":(3,2)}[kind]
        problem,tool,broken,action,_,effect=u.scene(task,good,bad)
        actor=row["worker"]
        other=row["other"]
        claims=(actor+" brought a working "+tool+".",other+" brought a broken "+broken+".")
        if j//2%2:claims=claims[::-1]
        info=" ".join((*claims,problem+".")) if j%3 else " ".join((problem+".",*claims))
        name=info+" Only the name of the person who can solve this, please."
        ask=info+" Name the working item, nothing else."
        story=row["story"][1].replace("include "+row["effect"]+".","include "+effect+".")
        assert "include "+effect+"." in story
        item=u.TOOLS[task//4][(task+good)%4]
        assert item[0]==tool and item[2] in action.split()
        out.append(dict(row,subject=problem,tool=tool,bad=broken,effect=effect,
                   skill=item[2],task=task,extra=ask,
                   story=[name,info+" "+story,*row["story"][2:]],
                   discuss=[name,info+" "+row["discuss"][1],*row["discuss"][2:]]))
    return out


def exercise(seed,arm):
    out={}
    for lane in range(6):
        assignments=[choice(seed,j,arm,lane)for j in range(STEPS)]
        count=Counter(assignments)
        assert len(count)==(32 if arm=="fixed"else 64)
        assert set(count.values())=={STEPS//len(count)}
        worlds=[u.scene(*q)for q in assignments]
        for block in range(0,len(worlds),16):
            for field in (0,1,2):
                assert len({x[field]for x in worlds[block:block+16]})==16
        out[str(lane)]=seal(assignments)
    return out


def audit():
    schedules=[exercise(seed,arm)for arm in ARMS for seed in (1,2,3)]
    panels={k:[panel(k,z)for z in (0,1)] for k in PANELS}
    for j in range(12):
        for z in range(2):
            a,b=panels["left"][z][j],panels["right"][z][j]
            assert a["tool"]==b["bad"] and b["tool"]==a["bad"]
            assert a["effect"]==b["effect"] and a["worker"]==b["worker"] and a["skill"]!=b["skill"]
            for k in PANELS:
                p,q=panels[k][z][j],panels[k][1-z][j]
                assert p["worker"]==q["other"] and p["other"]==q["worker"]
                assert p["tool"]==q["tool"] and p["effect"]==q["effect"]
                for mode in ("story","discuss"):
                    assert sorted(p[mode][1].split())==sorted(q[mode][1].split())
                    assert sorted(a[mode][1].split())==sorted(b[mode][1].split())
                    assert p[mode][2:]==q[mode][2:]
                    assert a[mode][2:]==b[mode][2:]
    return seal(dict(schedules=schedules,panels=panels))
