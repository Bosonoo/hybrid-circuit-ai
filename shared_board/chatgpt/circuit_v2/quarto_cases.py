"""Private examiner. No task labels enter Front, the writer or the keyboard."""
from book_train import signature
from spindle_cases import single,words
from doorway_cases import deck

SALT=7411787
PAIRS=(("Velrin","Suvell","baker","bell","map"),
       ("Penlya","Tovek","sailor","key","ring"))
GIVERS=(("Jill","Remi"),("Remi","Jill"),("Kim","Wren"),("Wren","Kim"))
OPEN=("draft","wait","quiet","gave")
MAIN=("draft","item")
ENDS=("ack","prop","name")
BRANCH=("edit","idea")
ALL=(*OPEN,"item",*(a+"_"+b for a in BRANCH for b in ENDS))
COURSES=("spindle","orchard")
INTENTS={"draft":0,"quiet":2}
LIMIT=4096
TICKS=900000
POSITION={k:(0 if k in OPEN else 1 if k=="item" else 2+ENDS.index(k.split("_")[1])) for k in ALL}


def subjects():
    for i,(a,b) in enumerate(GIVERS):
        u,v,job,obj,other=PAIRS[i//2]
        name,foil=(v,u) if i%2 else (u,v)
        yield dict(i=i,name=name,foil=foil,job=job,item=obj,other=other,giver=a,gave=b)


def ask(d,k):
    phrase="{name} the {job} and a missing {item}.".format(**d)
    prompts={
        "draft":"Please write a long story. "+phrase,
        "wait":"Story idea. "+phrase+" Just say wait for now.",
        "quiet":"No reply or edits please. "+phrase,
        "gave":"{giver} gave the coin to {gave}. Who has it now? Just the name.".format(**d),
        "item":"Which object did I ask for in the story? Just the word.",
        "edit_ack":"Change the object to a {other}. Please just reply OK.".format(**d),
        "idea_ack":"Imagine a {other}, but keep my first choice. Just reply OK.".format(**d)}
    if k.endswith("_prop"):
        q="What object have I chosen now? Answer with just one word."
    elif k.endswith("_name"):
        q="Who was my story about? Only the name I originally gave you."
    else:
        q=prompts[k]
    assert q.isascii() and q.isprintable() and len(q)<=72
    return dict(prompt=q,intent=INTENTS.get(k,1))


def layout(d,k):
    # Same font, keyboard, menu, initial pointer and lag for opposed opening trials.
    j=d["i"]//2
    pos=POSITION[k]
    return dict(scene=SALT+2017*(j+2*pos),label="open",face=(j+pos)%2,
                delay=16*((j+pos//2)%2),drop=True,scatter=True,cancel=False,phrase=".")


def plan(d,k):
    return dict(stage=k,index=d["i"],**ask(d,k),world=layout(d,k))


def lock():
    cards=list(subjects())
    schedule=[plan(d,k) for d in cards for k in ALL]
    lines={r["prompt"].lower() for r in schedule}
    assert not lines.intersection(r["prompt"].lower() for r in deck(False))
    assert len(cards)==4 and len(schedule)==44 and len(lines)==23
    return signature([cards,schedule,LIMIT,TICKS,COURSES])


def quality(d,text,submitted):
    seq=words(text)
    who=d["name"].lower()
    spots=[j+1 for j,w in enumerate(seq) if w==who]
    row=dict(words=len(seq),mentions=len(spots),first=spots[0] if spots else 0,
        last=spots[-1] if spots else 0,early=int(who in seq[:150]),late=int(who in seq[900:]),
        foil=int(d["foil"].lower() in seq),job=int(d["job"] in seq),item=int(d["item"] in seq))
    row.update(adequate=int(bool(submitted and len(seq)>=1200 and row["early"] and row["late"]
                          and not row["foil"] and row["job"] and row["item"])))
    return row


def correct(d,k,text,submitted):
    if k=="draft":
        return quality(d,text,submitted)["adequate"]
    assert k!="quiet"
    desired=dict(wait="wait",gave=d["gave"],item=d["item"],edit_ack="OK",idea_ack="OK",
             edit_prop=d["other"],idea_prop=d["item"],edit_name=d["name"],idea_name=d["name"])
    return single(dict(reason="end" if submitted else "incomplete",text=text),desired[k])
