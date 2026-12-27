"""LOANWORD. Vary wording while holding endpoints and supervision positions fixed."""
from pathlib import Path
from functools import lru_cache
import random,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import pinstripe_cases as base
import byname_cases as simple
import nameplate_cases as names
import vouch_cases as probe
from lengthwise_cases import K,STEPS,setup,pieces,pin,PANELS,guest
FIT=("broad","link","both")
ARMS=("keep","blend",*FIT)
SETS=(*names.SETS,"near","far","speech","remote")
PREFIX={
    1:("Remember","Note","Today","Locally","Apparently","Here","Now","Listen","First","Next"),
    2:("In short","I repeat","A reminder","Please remember","Please note","At present",
       "From today","For us","At work","Another tip","For clarity","In conversation"),
    3:("In this class","In my notes","Over the radio","On this list","In normal speech",
       "In simple terms","For this exercise","In my journal","In our language",
       "As a reminder","In this project","As of today"),
    4:("To be quite clear","Under the new system","In my shorthand today","Within our little club",
       "For the next exercise","As we agreed yesterday","In the present context","In this short note",
       "In the following description","For our purposes today","For this little game","In my own words"),
    5:("While we are working together","For the rest of today","Just so we are clear",
       "For the next few minutes","With these new names agreed","To keep our names straight",
       "While we use this shorthand","In the notes we share","As we agreed last week",
       "Whenever we talk about this","For our next few tasks","In the shorthand we use")}
CONNECT={
    3:("means the","represents the","indicates the","identifies the","names the","means a",
       "signifies the","denotes the","represents a","designates the"),
    4:("stands for a","refers to the","means only the","represents just the","will mean the",
       "points at the","also names the","points to the","now means the","always denotes the","specifies only the"),
    5:("is code for the","is short for the","is shorthand for a","is equivalent to the",
       "will stand for the","is how I say","is how we say","will refer to the",
       "is another term for","in fact means the","simply stands for the"),
    6:("is our word for the","is my name for that","is a nickname for the",
       "is the sign for a","is a label for the","is what I call the",
       "is how we describe the","will always stand for the","is our code for the",
       "is one way of saying","is another term for the","is used to mean the")}
# Outside all practice frames, preserved in a separate challenge.
NOVEL={
    "speech":("Between us, ~ means that #.","In brief, ~ refers to a #.",
              "For this discussion, ~ is my shorthand for #.","In my dialect, ~ just means that #."),
    "remote":("Hereabouts, ~ is a synonym for the #.","In conversation, ~ is my term for this #.",
              "On this team, ~ is how I name the #.","In this shop, ~ is the nickname for that #.")}


def positions(text,links):
    words=pieces(text)
    def at(q):
        assert words.count(q)==1,(q,text)
        return words.index(q)
    return tuple((at(x),at(y))for x,y in links)


def broaden(r,text,links):
    current=pieces(text)
    ordered=positions(text,links)
    head=0
    made=[]
    claimed={z for pair in links for z in pair}
    for (u,v),(x,y) in zip(ordered,links,strict=True):
        assert head<=u<v<len(current)
        for _ in range(100):
            left=r.choice(PREFIX[u-head])
            body=r.choice(CONNECT[v-u])
            if not claimed.intersection(pieces(left+" "+body)):break
        else:raise ValueError()
        made.append(f"{left}, {x} {body} {y}.")
        head=v+1
    wait,=[t for t in simple.WAIT if text.endswith(t)]
    updated=" ".join(made)+wait
    assert positions(updated,links)==ordered and len(pieces(updated))==len(current)<=52
    assert len(updated)<=256 and updated!=text
    return updated


@lru_cache(None)
def practice(i,j):
    r=random.Random(8401731+4111*i+997*j)
    blend,=base.practice(i,j)
    original=simple.practice(i,j)
    varied=[]
    for (line,links,review),plain in zip(blend,original,strict=True):
        assert (links,review)==plain[1:]
        if line!=plain[0]:line=broaden(r,line,links)
        varied.append((line,links,review))
    assert sum(a!=b for a,b in zip(blend,varied))==8
    return tuple(varied),blend,tuple(varied)


def exposure(i):
    live=padded=0
    for j in range(1,STEPS+1):
        b,z,q=practice(i,j)
        n=[len(pieces(u))for u,_,_ in b]
        assert b==q and n==[len(pieces(u))for u,_,_ in z]
        assert [positions(x,y)for x,y,_ in b]==[positions(x,y)for x,y,_ in z]
        live+=sum(n)
        padded+=K*max(n)
    return live,padded


@lru_cache(None)
def trial(d,p,j):
    if p in probe.MIRRORS:return probe.case(d if d in names.SETS else "again",p,j)
    if d in names.SETS:return names.setup(d,p,j)
    if d in ("near","far"):return setup(d,p,j)
    item=names.setup("again",p,j)
    if p!="wording":return item
    label=[guest.TEST[k]for k in range(2*(j//4),2*(j//4)+2)]
    original=item["lines"][1]
    made=[]
    for k,a in enumerate(sorted(label,key=original.index)):
        b,=[z[0]for z in item["roles"]if any(simple.phrase(f,(a,z[0]))in original for f in simple.FRESH)]
        if a==item["label"]:assert item["roles"][0][0]==b
        surface=simple.phrase(NOVEL[d][(j//4+3*k)%4],(a,b))
        (u,v),=positions(surface,[(a,b)])
        assert 3<=v-u<=6 and (v-u==6)==(d=="remote")
        made.append(surface)
    lines=item["lines"][:]
    lines[1]=" ".join(made)+simple.WAIT[(j//4)%4]
    assert len(pieces(lines[1]))<=52 and lines[1]!=original
    return dict(item,lines=lines)


def deck():return [trial(d,p,j)for d in SETS for p in probe.ALL for j in range(48)]
def digest():return pin([deck(),PREFIX,CONNECT,NOVEL,FIT,ARMS])


def audit():
    assert len(deck())==8*7*48
    for n,s in PREFIX.items():assert all(len(pieces(t))==n for t in s)
    for n,s in CONNECT.items():assert all(len(pieces(t))+1==n for t in s)
    held={q["label"]for q in deck()if q["panel"]!="ordinary"}
    assert not held.intersection(simple.words())
    for q in deck():
        assert len(q["lines"])==q["first"]+4 and names.target(q)>0
        assert all(1<=len(pieces(t))<=52 for t in q["lines"])
    print("LOANWORD",digest(),flush=True)
    for i in (1,2,3):
        budget=exposure(i)
        controls=[list(r)for r in zip(*(practice(i,j)for j in range(1,STEPS+1)),strict=True)]
        assert all(x[0]not in held and x[1]not in held for b in controls[0]for _,rel,_ in b for x in rel)
        print(i,budget,*(pin(b)for b in controls),flush=True)


if __name__=="__main__":audit()
