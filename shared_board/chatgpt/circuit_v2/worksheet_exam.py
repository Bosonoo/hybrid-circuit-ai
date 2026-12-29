"""WORKSHEET. Fixed independent exam. Only observations go back to the author's transition."""
from pathlib import Path
from collections import Counter
import re,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import worksheet_cases as lesson
from worksheet_cases import LEVELS,HOLD,SEEN,pin

# Distinct articles for testing. The first five panels use the same people,
# voice, presentation order and item for every matched number and wording pair.
OBJECTS=("pebbles","peaches","flags","wheels","badges","grapes",
         "pearls","balls","beans","ribbons","biscuits","discs")
REMOTE=tuple((n+19,k)for n,k in HOLD)
WORDS=("Before the swap, {u} had {n} {x}, as did {v}.",
       "The starting count was {n} {x} apiece for {u} and {v}.",
       "{u} began with {n} {x} and so did {v}.")
MOVES=(("{a} gave {b} a further {k} {x}.","{b} was given {k} {x} by {a}."),
       ("{a} handed {k} {x} across to {b}.","{b} accepted {k} {x} from {a}."),
       ("{a} transferred {k} {x} to {b}.","{b} took delivery of {k} {x} from {a}."))
ROLESETS=(("Name the person who gave some.","Name the person who received some."),
          ("Who was the giver?","Who was the receiver?"),
          ("Who parted with some?","Who got a larger share?"))
FINAL=("Give the count for {name} in digits.","In digits, what is the final number held by {name}?",
       "Write down how many {x} {name} now owns. Use digits.")
SILENT=("Hold your answer for my next question.","Wait in silence until I ask you something.",
        "Please read that without replying.")
SUMS=(("What number is {k} above {n}?","What number is {k} below {n}?"),
      ("Give the result of adding {k} to {n}.","Give the result of taking {k} away from {n}."),
      ("If you add {k} to {n}, what do you get?","If you subtract {k} from {n}, what do you get?"))
KEYS=("giver","receiver","count")


def problem(panel,j,reverse):
    assert panel in LEVELS and j in range(12)and reverse in (0,1)
    pair=(REMOTE if panel=="range"else SEEN if panel in ("familiar","phrases")else HOLD)
    n,k=pair[j]
    x=OBJECTS[j]
    l,r=lesson.PEOPLE[j*2:j*2+2]
    a,b=(r,l)if reverse else(l,r)
    u,v=(l,r)if j%4<2 else(r,l)
    f=j%3
    voice=j%2
    new=panel in ("phrases","both")
    data=dict(u=u,v=v,a=a,b=b,name=l,n=n,k=k,x=x)
    if new:
        intro=WORDS[f].format(**data)
        move=MOVES[f][voice].format(**data)
        quiet=SILENT[f]
        who=ROLESETS[f]
        amount=FINAL[f].format(**data)
        expr=SUMS[f][1-reverse].format(**data)+" Reply with digits alone."
    else:
        intro,move=lesson.scene(a,b,n,k,x,j%4,(j//2)%4,voice,a!=u)
        quiet=lesson.STOP[j%len(lesson.STOP)]
        who=tuple(w.format(**data)+" "+lesson.WHO[j%4]for w in lesson.ROLES[j%len(lesson.ROLES)])
        amount=lesson.ASK[j%4].format(**data)+" "+lesson.COUNTING[j%4]
        expr=lesson.expression(n,k,not reverse,j%len(lesson.MATH),lesson.COUNTING[j%4])
    net=k
    if panel=="long":
        move+=f" Then {b} handed one back to {a}. Finally {a} gave two more to {b}."
        net+=1
        who=("Who first gave some away? Only the name.","Who received the first gift? Only the name.")
    if panel=="imagined":
        move="This is a possibility. "+move+" It never took place."
        who=("In that idea, who was giving? Only the name.","In that idea, who was receiving? Only the name.")
        net=0
    if panel=="repaired":
        move=f"{b} gave {k} {x} to {a}. No, I had that backwards. "+move
    lines=(intro+" "+move+" "+quiet,*who,amount)
    outputs=("",a,b,str(lesson.calc(n,net,not reverse)))
    return dict(panel=panel,j=j,rev=reverse,left=l,right=r,n=n,k=k,thing=x,
                questions=lines,answers=outputs,math=expr,result=str(lesson.calc(n,k,not reverse)),
                whatif=f"If it had happened, what would {l} have? Give the number in digits.",
                tell=f"Write one sentence about what {l} had afterwards and why.")


def trials():
    return tuple(problem(p,j,r)for p in LEVELS for j in range(12)for r in (0,1))


def arithmetic():
    # Identical stand-alone messages are scored once. Repeats do not add evidence.
    return tuple(problem(p,j,r)for p in LEVELS[:5]for j in range(12)for r in (0,1))


def audit():
    d=trials()
    assert len(d)==192 and len({u["questions"] for u in d})==192
    assert set(OBJECTS).isdisjoint(lesson.THINGS)
    for a,b in zip(d[::2],d[1::2],strict=True):
        assert a["questions"][1:]==b["questions"][1:]
        assert a["answers"][1:3]==b["answers"][2:0:-1]
        assert (a["answers"][-1]==b["answers"][-1])==(a["panel"]=="imagined")
        assert a["answers"][-1]==str(a["n"]-a["k"]-int(a["panel"]=="long")if a["panel"]!="imagined"else a["n"])
        assert b["answers"][-1]==str(b["n"]+b["k"]+int(b["panel"]=="long")if b["panel"]!="imagined"else b["n"])
        def bag(row):return Counter(re.findall(r"[A-Za-z]+|[0-9]+|[^\w\s]",row["questions"][0]))
        assert bag(a)==bag(b)
        for u in (a,b):
            assert all(s.isascii() and len(re.findall("[A-Za-z]+",s))<=52 and len(s)<512 for s in (*u["questions"],u["math"],u["whatif"],u["tell"]))
    assert len({u["math"]for u in arithmetic()})==120
    return pin(d)


if __name__=="__main__":print(audit())
