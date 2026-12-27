"""PILOTLIGHT. Deterministic paired histories for an examiner, never used in training."""
from pathlib import Path
import sys,re,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
import scenecheck_cases as s
from scenecheck_cases import b
t=b.text
ROOT=266317
CLOCKS=("short","middle","long")
KINDS=s.KINDS
PATCHES=("bare","sham","donor","layers","rivet","rolling","request","own","raise","raised_swap")
SHORT=("bare",)


def positions(age):
    assert age in CLOCKS
    return PATCHES if age=="long"else SHORT


def words(line):
    return set(re.findall("[a-z]+",line.lower()))


def table():
    return {key:[s.short(key,z)for z in range(2)]for key in KINDS}


def examples():
    q=table()
    group={k:[]for k in KINDS}
    for j in range(12):
        r=random.Random(ROOT+j)
        witness=b.s.KIDS[j]
        # The two swaps have identical story material all the way to the choice.
        # Draw the same frame, kid and neutral line across all four conditions.
        for attempt in range(500):
            style=r.randrange(len(t.FRAMES))
            state=r.getstate()
            narrations={}
            for key in KINDS:
                rng=random.Random(0)
                rng.setstate(state)
                scene=(b.s.RESERVED if key in ("items","both") else b.s.PRACTICE[::2])[j]
                story,event=t.render(rng,scene,witness,"Holdoutperson",style)
                before=story.split(event)[0]
                assert before.endswith("\n\n")
                line=[x.format(kid=witness)for x in t.SPEECH if "{worker}"not in x and before.endswith(
                    x.format(kid=witness)+"\n\n")]
                row=q[key][0][j]
                forbidden={row[w].lower()for w in ("worker","other","tool","effect")}|{"holdoutperson"}
                if not line or words(before)&forbidden:break
                last=before[:-2].split("\n\n")[-1]+"\n\n"
                assert row["tool"]==scene[1] and row["bad"]==scene[2]
                narrations[key]=(scene,[line[0]+"\n\n",last,before])
            if len(narrations)==4:break
            r.random()
        assert len(narrations)==4,j
        assert len({v[1][0]for v in narrations.values()})==1
        for key,(scene,samples)in narrations.items():
            assert samples[2].endswith(samples[1])and samples[1].endswith(samples[0])
            assert len(set(samples))==3
            pair=[]
            for z,row in enumerate((q[key][0][j],q[key][1][j])):
                ask=b.NAMES[(j//3)%4]
                assert row["first"].endswith(" "+ask)
                account=row["first"][:-len(ask)-1]
                req=b.prompt(random.Random(ROOT+12+j),scene)
                item=dict(j=j,z=z,actor=row["worker"],rival=row["other"],probe=row["first"],
                    write=account+" "+req,check=b.HELP[j%len(b.HELP)],samples=dict(zip(CLOCKS,samples,strict=True)))
                pair.append(item)
            x,y=pair
            assert x["write"]!=y["write"]and x["samples"]==y["samples"]
            assert x["actor"]==y["rival"]and x["rival"]==y["actor"]
            group[key].append(pair)
    return group


def check(data):
    assert set(data)==set(KINDS)
    old=set()
    for i in (1,2,3):
        for j in range(b.STEPS):
            for turns,idx,*_ in b.pair(i,j):
                if idx==0:old.add(turns[idx][0])
                old.add(turns[0][0])
            old.update(h[0][0]for h in b.briefs(i,j))
    sent=[]
    for k in KINDS:
        for pair in data[k]:
            for row in pair:
                assert row["probe"]not in old and row["write"]not in old
                assert row["actor"]in row["probe"]and row["actor"]in row["write"]
                sent.append(row["write"])
    assert len(sent)==len(set(sent))==96
    return s.digest(data)


def make(group,ids):
    def direct(x):
        return [0,1,*ids(x),3,2]
    base=[]
    for z in (0,1):
        rows=[duo[z]for duo in group]
        block=dict(write=[direct(v["write"])for v in rows],probe=[direct(v["probe"])for v in rows],
            ask=[[3,1,*ids(v["check"]),3,2]for v in rows],
            prompt={age:[list(ids(v["samples"][age]))for v in rows]for age in CLOCKS})
        for v in rows:
            left,right=ids(v["actor"]),ids(v["rival"])
            assert 0<len(left)<=8 and 0<len(right)<=8 and any(a!=b for a,b in zip(left,right))
            for prefix in v["samples"].values():
                assert ids(prefix+v["actor"])==ids(prefix)+left
        base.append(block)
    x,y=base
    assert x["ask"]==y["ask"]and x["prompt"]==y["prompt"]
    assert all(a!=b for a,b in zip(x["write"],y["write"]))
    return base


if __name__=="__main__":
    data=examples()
    print("PILOTLIGHT",check(data))
    if len(sys.argv)>1:
        import worldschool_balance as lib
        encode=lib.encoder(Path(sys.argv[1]))
        packets={k:make(data[k],encode)for k in KINDS}
        print("inputs",s.digest(packets))
        for a in CLOCKS:
            n=[len(r)for q in packets.values()for r in q[0]["prompt"][a]]
            print(a,min(n),max(n))
