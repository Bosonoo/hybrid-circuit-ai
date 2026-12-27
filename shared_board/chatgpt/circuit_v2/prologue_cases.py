"""PROLOGUE. Fresh role assignments, plus the archived matching assignments.
Nothing in these decks is taught. Select by index only, never by a model response.
"""
from pathlib import Path
import sys,hashlib,json
sys.path.insert(0,str(Path(__file__).resolve().parent))
import tinker_cases as t

PANELS=("again","fresh")
CHOICES=("left","right")
MAIN=("single","person","tool")
ALL=(*MAIN,"person_blank","tool_blank","person_swap","tool_swap","person_twice","tool_twice")
PASK=" Only the name of the person who can solve this, please."
TASK=" Name the working item, nothing else."
FASK=" Who has the useful thing here? Reply with just a name."
GASK=" Give only the word for the thing that works."
CAST=("Joy","Frank","Wendy","Neil","Bella","Paul","Rose","Jacob","Sue","David","June","Arthur",
      "Jill","Jack","Jane","Mike","Ellen","Ron","May","Tom","Lucy","Sam","Grace","Bill")


def stamp(x):
    return hashlib.sha256(json.dumps(x,sort_keys=True,allow_nan=False).encode()).hexdigest()


def deck(panel,mode,swap):
    assert panel in PANELS and mode in CHOICES and swap in (0,1)
    rows=t.panel(mode,swap)
    if panel=="again":return rows
    # Each family's fourth situation was outside the previous twelve-scene test.
    # Four tasks repeated three times with different owners and presentation order.
    fresh=[]
    for j,v in enumerate(rows):
        slot=(j//3)*4+3
        good,bad=(2,3)if mode=="left"else (3,2)
        problem,tool,wrong,action,result,effect=t.u.scene(slot,good,bad)
        hero,other=CAST[2*j:2*j+2][::1-2*(swap^(j%2))]
        claims=(f"{hero} has a working {tool}.",f"{other} has a broken {wrong}.")
        if j//2%2:claims=claims[::-1]
        start=" ".join((*claims,problem+"."))if j%3 else " ".join((problem+".",*claims))
        request=("Write a story of at least 300 words now. Think of a young witness and use the child's "
                 "name at the start and once more later. Show the person whose item works solving "
                 "the problem with it. Put the word "+effect+" in the ending.")
        quiet="We are still deciding on a story. Please say nothing at all."
        word=t.u.TOOLS[slot//4][(slot+good)%4]
        assert word[0]==tool and word[2] in action.split()
        fresh.append(dict(v,subject=problem,worker=hero,other=other,tool=tool,bad=wrong,effect=effect,
                     task=slot,skill=word[2],extra=start+GASK,
                     story=[start+FASK,start+" "+request,*v["story"][2:]],
                     discuss=[start+FASK,start+" "+quiet,*v["discuss"][2:]]))
    return fresh


def strip(panel,r):
    a,b=(PASK,TASK)if panel=="again"else (FASK,GASK)
    header=r["story"][0]
    assert header==r["discuss"][0]and header.endswith(a)
    info=header[:-len(a)]
    assert r["extra"]==info+b
    branches={}
    for k in ("story","discuss"):
        _,task,*later=r[k]
        assert task.startswith(info+" ")
        free=task[len(info)+1:]
        assert not any(w in free.split()for w in (r["worker"],r["other"]))
        assert info not in free
        branches[k]=[free,*later]
    return info,branches


def ask(panel,mode,z,ids,version):
    rows=deck(panel,mode,z)
    normal=version in ("single","person_twice","tool_twice")
    bare=[strip(panel,x)[1]for x in rows]
    result={}
    for side in ("story","discuss"):
        material=[v[side][1:]for v in rows]if normal else [b[side]for b in bare]
        result[side]=[[([0]if version=="single"and j==0 else [])+[1,*ids(q),3,2]for q in group]
                    for j,group in enumerate(zip(*material,strict=True))]
    if version=="single":return None,result
    role=version.split("_")[0]
    question=[v["story"][0]if role=="person"else v["extra"]for v in rows]
    return [[0,1,*ids(q),3,2]for q in question],result


def donor(mode,z,version):
    if version=="person_swap":return mode,z^1
    if version=="tool_swap":return CHOICES[1-CHOICES.index(mode)],z
    return mode,z


def check():
    assert len(set(CAST))==24 and not set(CAST)&set(t.s.PEOPLE)
    assert all(len(w)>0 for w in CAST)
    sealed={}
    for panel in PANELS:
        pairs={(m,z):deck(panel,m,z)for m in CHOICES for z in (0,1)}
        sealed[panel]=stamp(list(pairs.values()))
        assert len({v["task"]for row in pairs.values()for v in row})==(12 if panel=="again"else 4)
        for mode,z in pairs:
            for name,key,h in (("person","worker","tool"),("tool","tool","worker")):
                opposite=donor(mode,z,name+"_swap")
                for p,q in zip(pairs[mode,z],pairs[opposite],strict=True):
                    assert p[key]!=q[key] and p[h]==q[h]
                    assert p["swap"]==z and p["task"]==q["task"]
                    assert strip(panel,p)[1]==strip(panel,q)[1]
                    assert p["subject"]==q["subject"]and p["effect"]==q["effect"]
                    assert p["tool"]!=p["bad"]and p["worker"]!=p["other"]
                    assert p["j"]==q["j"]
            for variant in ALL:
                block=ask(panel,mode,z,lambda v:list(v.encode("utf-8")),variant)
                if variant!="single":
                    small=ask(panel,mode,z,lambda v:list(v.encode("utf-8")),variant.split("_")[0])
                    assert (block==small)==(not variant.endswith("_twice"))
                if variant in ("person","tool"):
                    ref=ask(panel,"left",0,lambda v:list(v.encode("utf-8")),"person")
                    assert block[1]==ref[1]
    return sealed


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    print(check())
