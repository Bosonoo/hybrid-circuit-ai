"""CASTLINKR. Distinct training and evaluation incidents, paired assignments."""
from pathlib import Path
from functools import lru_cache
import random
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import castlink_cases as c
from castlink_cases import book

ARMS={"again":"both","function":"both","spacing":"both","combined":"both","past":"past","pool":"pool","gru":"gru"}
FRESH=("compact","mixed")
SEED=7711537
# Two new incidents for each location. The questions keep the same assignments.
# Do not use these sentences as input to lesson construction.
ISSUES=(
 ("The painted wooden nose will not stick to the clown.",
  "The seam of a velvet jacket has split and must be sewn."),
 ("A heap of grit must be dug away from the tunnel mouth.",
  "The woman in charge cannot unlock the gate."),
 ("A little steel badge lies much too deep to reach.",
  "The boy below needs a line to pull himself up."),
 ("Dry soil covers the delicate leaves. Someone must sweep it off gently.",
  "A book is lying on a ledge above their heads. Someone has to climb up."),
 ("Someone must carry water from the tap to the hot fire.",
  "The track home is pitch dark. Someone must light the way."),
 ("The loose canvas flap needs a row of stitches.",
  "The carpenter needs to pound a peg into place."),
 ("A piece of string needs to be cut in half.",
  "The flag is on a high branch. A child must climb up to reach it."),
 ("Several iron pins are scattered under the desk. We need to attract them.",
  "The two halves of a little wooden doll need to be stuck together."),
 ("A calf is trapped in the ditch. They must throw a line around it.",
  "The medicine cupboard will not open because it is locked."),
 ("Dust has settled on the model trains. It must be swept away.",
  "The wiring is broken. Someone must shine a light into a dark corner."),
 ("The ground is covered with soil that someone must dig away.",
  "A builder needs to strike a tack in the wall."),
 ("The flowers are drying out and we must fetch a lot of water.",
  "The ribbon on the parcel must be cut without tearing the ribbon."))
TASK="Write the story of the helper who can fix that. Let a souvenir matter again later."
# These two phrasings are the fresh ownership test. Mixed uses different
# distances for the two entities and puts each in a different orientation.
TESTPAIRS=(
    "{a} holds the {x}. {b} holds the {y}.",
    "The {x} now belongs to {a}. {b} has taken along the {y}.")


def fresh(j,d,k):
    assert k in FRESH
    loc=book.SCENES[j]
    pair=book.fixed(j)
    a,b=(book.NAMES[v]for v in pair)
    x,y=[loc.issues[t].item for t in (d&1,1-(d&1))]
    scene=TESTPAIRS[FRESH.index(k)].format(a=a,b=b,x=x,y=y)
    msg=f"Here we are at {loc.place}. {scene} {ISSUES[j][d//2]} {TASK}"
    state=book.state(j,d,pair)
    return msg,state["name"],state["index"]


def decks(i):
    rows=c.decks(i)
    for s in FRESH:rows[s]=[fresh(j,d,s)for j in range(12)for d in range(4)]
    assert all(len({x[0]for x in z})==len(z)for z in rows.values())
    assert len(set(ISSUES))==12
    return rows


# Practice-only descriptions of useful actions, outside the specified episodes.
# A paired story retains its original setting, competing tools and cast.
LESSONS={
 "glue":("A vase broke. Fix the pieces together.","Put the wooden model back together again.",
         "Make the torn picture stick to the board.","Two boards must stay joined when dry.",
         "Can anyone attach a paper star without making holes?","The wooden parts came apart."),
 "needle":("There is a tear in the cloth.","A costume must be sewn before lunch.",
         "Pull the thread through the material.","Put stitches along the torn edge.",
         "A ripped sail needs mending.","The jacket has a hole by the pocket."),
 "shovel":("We have to dig a pit.","Clear the earth from the path.",
         "A pile of stones needs shifting.","Move the dirt out of the way.",
         "Dig up the buried jar.","Clear the snow from a doorway."),
 "key":("Unlock the little box.","The door is locked.",
         "The padlock is shut tight.","Get into the locked cabin.",
         "Unlock the gate for a visitor.","The locked chest contains bread."),
 "magnet":("Pull up an iron cup without touching it.","Find the lost iron nail.",
         "We need to attract a steel nut.","Collect metal scraps hidden in sand.",
         "Reach into a gap for an iron toy.","We dropped some pins into a pipe."),
 "rope":("Pull the cart out of the rut.","A traveller needs a long line to climb out.",
         "Tie the two carts together.","Let down a line to rescue a climber.",
         "We need to tow a truck.","Tie the boat to the dock."),
 "brush":("Gently clear the dirt from the painting.","Sweep the crumbs off the table.",
         "A layer of dust covers a name.","Clean the dust from a fragile object.",
         "Dry powder is hiding the letters.","Carefully dust a toy."),
 "ladder":("Go up to the top shelf.","Get onto a high platform.",
         "The balloon is caught in a tall tree.","Reach a place above a window.",
         "The parcel is on a roof.","The kitten cannot come down from the wall."),
 "bucket":("Take water from the pond to a tree.","There is a small fire.",
         "Fetch enough water to fill a tub.","A plant on the other side needs water.",
         "Bring water to the thirsty animals.","Cool the burning wood."),
 "lantern":("Light up the cave.","We cannot see at night.",
         "The room is dark.","Shine a beam at the rock.",
         "Help everyone see after sunset.","Someone needs light to read."),
 "hammer":("Hit the metal bar.","Knock the post into the ground.",
         "Drive a peg through a plank.","Pound a nail into the wood.",
         "Tap the small tack into place.","The crate needs to be nailed shut."),
 "scissors":("Cut a window in a card.","Snip a piece of thread.",
         "Trim the fabric.","Cut the film into strips.",
         "A strip of card must be cut in two.","Make a clean cut along a line.")}
FRAMES=("{a}'s {x} is ready","{a} keeps the {x}","{a} has a small {x}",
        "{a} has taken the little {x}","{a} came along with a green {x}")
OTHER=("the {x} belongs to {a}","the {x} is held by {a}",
       "the {x} is now held by {a}","the {x} was recently given to young {a}")


@lru_cache(maxsize=1)
def setup(i):
    rows=c.practice(i)
    order=[]
    for quartet in range(1024):
        old=rows[quartet*4:quartet*4+4]
        pair=old[0][1],old[1][1]
        prompt=old[0][0]
        assert pair[0]!=pair[1]
        j,=[k for k in range(10)if book.SCENES[k].place in prompt]
        v,=[k for k in (0,1,4,5)if prompt.startswith(book.setting(j,0,pair,k)+" ")]
        req=prompt[len(book.setting(j,0,pair,v))+1:]
        assert req in book.PRACTICE
        assert all(old[d][0]==book.setting(j,d,pair,v)+" "+req for d in range(4))
        assert not set(pair)&set(book.fixed(j))
        order.append((j,pair,v,req,old))
    return order


def change(i,epoch,quartet,kind):
    j,pair,v,request,old=setup(i)[quartet]
    if kind=="again"or ((quartet+epoch)%2==0):return old
    rng=random.Random(SEED+i*100091+epoch*13043+quartet)
    spacing=kind!="function"
    functions=kind!="spacing"
    flip=rng.randrange(2)
    styles=[rng.choice((FRAMES,OTHER))for _ in pair]
    lines=[rng.choice(k)for k in styles]
    addr=[rng.randrange(6) for _ in pair]
    named=((quartet//2+epoch)%4==0)
    loc=book.SCENES[j]
    ret=[]
    for d in range(4):
        subject,a,b=old[d]
        issue=loc.issues[d//2]
        assert issue.item==book.TOOLS[b]
        incident=issue.problem[v%4]
        if functions:
            incident=("The job requires the "+issue.item+"."if named else LESSONS[issue.item][addr[d//2]])
        if spacing:
            pieces=[lines[k].format(a=book.NAMES[pair[k]],x=loc.issues[k^(d&1)].item)for k in (0,1)]
            first,second=[s[0].upper()+s[1:]+"."for s in pieces[::(-1 if flip else 1)]]
            family=f"We are at {loc.place}. {first} {second}"
            body=(incident+" "+family)if v in (1,5)else(family+" "+incident)
            msg=body+" "+request
        else:
            assert subject.count(issue.problem[v%4])==1
            msg=subject.replace(issue.problem[v%4],incident)
        ret.append((msg,a,b))
    assert len(set(s for s,_,_ in ret))==4
    return ret


def chunk(i,kind,step):
    assert kind in ARMS and 1<=step<=c.STEPS
    epoch,n=divmod(step-1,256)
    return [row for k in range(4)for row in change(i,epoch,4*n+k,kind)]


def label(kind):
    assert kind in ARMS
    return "combined"if kind in ("past","pool","gru")else kind


@lru_cache(maxsize=4)
def exercise(i,form):
    assert form in ("again","function","spacing","combined")
    held={m for rows in decks(i).values()for m,a,b in rows}
    stems=[]
    total=0
    for n in range(1,c.STEPS+1):
        rows=chunk(i,form,n)
        assert all(m not in held for m,a,b in rows)
        total+=sum(len(c.cut(m))for m,a,b in rows)
        stems.append(c.stamp(rows))
    size=16*c.STEPS
    return dict(schedule=c.stamp(stems),count=size,words=total,average=total/size,
            original=size if form=="again"else size//2,
            named=size//8 if form in ("function","combined")else 0)


def check(i):
    assert set(LESSONS)==set(book.TOOLS)and len({x for v in LESSONS.values()for x in v})==72
    distinct=decks(i)
    assert not {q for z in ISSUES for q in z}&{x for v in LESSONS.values()for x in v}
    assert all(book.SCENES[k].place not in " ".join(x for v in LESSONS.values()for x in v)
            for k in (10,11))
    assert len({f for rows in distinct.values()for f,_,_ in rows})==sum(len(z)for z in distinct.values())
    # Changed examples use exactly half of the 1024 quartets per pass.
    for epoch in range(8):
        modified=[q for q in range(1024) if (q+epoch)%2]
        assert len(modified)==512 and sum((q//2+epoch)%4==0 for q in modified)==128
    assert len(set(c.stamp(v)for v in distinct.values()))==len(distinct)
    assert all(0<len(c.cut(x))<=90 for z in distinct.values()for x,y,t in z)
    for n in (1,2,256,257,1701,2048):
        o=chunk(i,"again",n)
        for kind in ARMS:
            tmp=chunk(i,kind,n)
            assert [(p,t) for x,p,t in tmp]==[(p,t)for x,p,t in o]
            if label(kind)=="combined":assert tmp==chunk(i,"combined",n)
    return distinct
