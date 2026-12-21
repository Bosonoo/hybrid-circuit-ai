"""SCRIPTORIUMR. Freeze an additional two-request panel with new wording and recombined prompts."""
import scriptorium_cases as old
from scriptorium_cases import PARENTS,SEED,STEPS,TAU,ROWS,WIDTH,signature,N
from scriptorium_cases import old as prior

COURSES=("early",)
PANEL=old.PANEL+("remix",)
NEW=tuple((u,old.EXTRA[(j+5)%N][1]) for j,(u,_) in enumerate(old.EXTRA))
PROMPT=(
    "Invent a name for my {job}. Give me one opening sentence that begins with it and mentions the {item}.",
    "The new story needs a {job} and a {item}. First choose a name. Begin that way and stop after one line.",
    "Let's start with a {job} who finds a {item}. Whose story is it? Give one sentence, with your chosen name first.",
    "Name a {job} with a {item} and begin the tale. Put your new name first and just write one line.")
NEXT=(
    "Tell the rest as a long adventure. Keep the person you just named.",
    "That is my opening line. Go on with a long tale about the same character.",
    "Develop the scene you began into a long story for me.",
    "I'd like a long story following that beginning. Please go on.")
ASK=dict(name="Just give me the name that opened your first sentence.",
         object="Reply with the one item I picked for the story. One word.",
         job="In one word, how does the hero earn a living?")


def carry(p):
    return p=="remix" or old.carry(p)


def transfer(p):
    return p=="remix" or old.transfer(p)


def cases(p):
    assert p in PANEL
    if p!="remix":
        return old.cases(p)
    return [dict(j=j,job=x,item=y,request=PROMPT[(j+1)%4].format(job=x,item=y))
            for j,(x,y) in enumerate(NEW)]


def prompts(p):
    if p!="remix":
        return old.prompts(p)
    return [NEXT[(j//4+j)%4] for j in range(N)]


def questions(p):
    return ASK if p=="remix" else old.questions(p)


def lock():
    additions={r["request"] for r in cases("remix")}|set(NEXT)|set(ASK.values())
    assert len(NEW)==len(set(NEW))==N==12
    assert not set(NEW)&{(x["job"],x["item"]) for p in old.PANEL for x in old.cases(p)}
    assert not additions&old.blocked() and len(additions)==19
    return signature([old.lock(),cases("remix"),prompts("remix"),ASK,COURSES,PANEL,NEW])


def named(p,t,b):
    return old.origin("sentence",t,b["opening"]) if p=="remix" else old.named(p,t,b)


def audit(p,books):
    if p!="remix":
        return old.audit(p,books)
    tasks=cases(p)
    names=[[named(p,t,b) for t,b in zip(tasks,y,strict=True)] for y in books]
    rows=[]
    for d,documents in enumerate(books):
        for j,b in enumerate(documents):
            # This panel uses the same two-message scoring rules as "return".
            result=old.details("return",tasks[j],b,names[d][j],names[1-d][j])
            rows.append(dict(j=j,draw=d,**result))
    assert len(rows)==2*N
    stats={k:sum(x[k] for x in rows) for k in rows[0] if k not in ("j","draw","proof")}
    for field,label,gate in (("ready","both","gate"),("complete","strict_pairs","strict")):
        both=sum(a[field]*b[field]*a["different"] for a,b in zip(rows[:N],rows[N:],strict=True))
        stats.update({label:both,gate:int(stats[field]>=16 and both>=6)})
    stats["n"]=len(rows)
    return rows,stats
