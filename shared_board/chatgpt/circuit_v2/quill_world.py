"""Held names, turns and teacher-forced lessons for native CFB learning.
No device event, operating system, owner history or routing label.
"""
import random
import torch
import release
import recall_test as r


PRACTICE="Lucy Milo Ruby Coco Jack Lily Toby Emma".split()
LONG="Noah Anna Hugo Evie Nora Lola Fred Dora".split()
FIVE="Bella Daisy Rosie Oscar Teddy Molly Alice Ellie Penny Pearl".split()
SUBJECT=("cat","sister","brother")
SEED=19610879
BATCH=4
PREFIX=("Hello.","Hello!")


def tell(names,subject,form=0,correct=False):
    q="My "+subject+("'s name is " if not form else " is called ")
    if correct:
        q="No, m"+q[1:]
    return [(q+x+".","Okay, your "+subject+"'s name is "+x+".") for x in names]


def question(names,subject,form=0):
    q="What is my "+subject+("'s name?" if not form else " called?")
    return [(q,"Your "+subject+"'s name is "+x+".") for x in names]


def picture(code):
    dw=release.legacy().dw
    desc=dw.words(code)
    return ("My picture is "+desc+".","Okay, your picture is "+desc+"."),("Draw my picture.",dw.from_memory(code))


def ball(side):
    stmt="The ball is under the "+side+" cup."
    return (stmt,"Okay, t"+stmt[1:]),("Where is the ball?",stmt)


def catalog():
    dw=release.legacy().dw
    import talk_world
    assert set(PRACTICE+LONG+r.FAMILIAR)<=set(talk_world.NAMES)
    assert not set(r.UNFAMILIAR)&set(talk_world.NAMES)
    assert len(set(FIVE))==10 and set(FIVE)<=set(talk_world.NAMES)
    assert all(len(s)==5 for s in FIVE) and not set(FIVE)&set(PRACTICE+LONG+r.NAMES)
    assert len(set(PRACTICE+LONG+r.NAMES))==16+len(r.NAMES)
    practice=[p for p in dw.PRACTISED if picture(p)[0][0]!=r.PICTURE]
    held=[p for p in sorted(dw.HELD) if picture(p)[0][0]!=r.PICTURE and len(picture(p)[1][1])<r.CAP]
    assert not set(practice)&set(held) and len(held)>=4
    return practice,held


def practice(step,pool):
    # Independent histories per batch. Within a batch only names vary
    # so all sequences are the same length, without padding or fake ticks.
    rng=random.Random(SEED+1009*step)
    names=rng.sample(PRACTICE,BATCH)
    subject=SUBJECT[(step-1)%3]
    form=(step//2)%2
    fix=step%2==0
    start=tell(names,subject,form)
    if fix:
        names=names[1:]+names[:1]
    changed=tell(names,subject,1-form,True)
    query=question(names,subject,(step//3)%2)
    ink,draw=picture(rng.choice(pool))
    side="right" if step%2 else "middle"
    cup,where=ball(side)
    distract=(ink,cup) if step%4 in (0,1) else (cup,ink)
    extra=draw if step%5 in (0,1,3) else where
    result=[]
    for i in range(BATCH):
        turns=[PREFIX,start[i]]
        if fix:
            turns.append(changed[i])
        turns.extend((*distract,query[i],extra))
        result.append(turns)
    return result


def packet(turns):
    dw=release.legacy().dw
    text=""
    weights=[]
    for j,(q,a) in enumerate(turns):
        prompt="Q: "+q+"\nA: "
        text+=prompt+a+"\n"
        importance=3 if j==len(turns)-2 else 1
        weights.extend([0.]*len(prompt)+[importance/(len(a)+1)]*(len(a)+1))
    labels=torch.as_tensor(dw.encode(text),dtype=torch.long)
    assert len(labels)==len(weights) and labels[-1]==0
    w=torch.tensor(weights)[1:]
    return labels[:-1],labels[1:],w/w.sum()


def batch(step,pool):
    return tuple(map(torch.stack,zip(*(packet(h) for h in practice(step,pool)),strict=True)))
