"""AUTOGRAPH. Generation tasks for the examiner. No model or private text imports."""
from hashlib import sha256
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from selfname_cases import (scenes as previous,origin,sentence,related,grade,freeze as old_seal,
    INTERRUPTION,QUESTION,N,LENGTH,LIMIT,DRAWS,signature,LEX,IGNORE)


PARENTS=("onceballadlarge","barebriefbase","bareequalres")
COURSES=("independent","reminded")
CONDITIONS=("fade",*COURSES)
SEED=7291133
STEPS=1024
MODES=("name","sentence")
PANELS=("name","sentence","word","begin","assigned")
FRESH=("word","begin")
CHALLENGE=(
    ("weaver","necklace","Kuvori","Tivaro","Norvati"),
    ("diver","pocketbook","Vinori","Govara","Desiven"),
    ("watchmaker","feather","Lorpon","Hilvane","Esrossa"),
    ("clerk","torch","Irvalo","Vanzuo","Kalobi"),
    ("plumber","painting","Dornel","Cresvar","Lihana"),
    ("cobbler","flute","Lirsel","Ravene","Omiste"),
    ("florist","sword","Viralo","Maledi","Pouvil"),
    ("magician","teapot","Asvet","Ponaro","Gelvi"),
    ("miner","drum","Ikori","Dovelli","Movian"),
    ("drummer","violin","Bovilo","Carlet","Zurima"),
    ("librarian","spoon","Corido","Tarino","Jarlis"),
    ("ranger","carpet","Senari","Kalero","Voliru"))
REQUESTS={
    "word":("What shall we call the {job} in my story with the {item}? Write the name by itself.",
            "Think of a name for a {job} carrying a {item}. I'd like one name back.",
            "Name a character for me. A {job} has a {item}. Just their name, nothing more.",
            "Your choice of name for the {job} who spotted a {item}, please. Just one word."),
    "begin":("Open a tale about a {job} with a {item}. Give one sentence and lead with a name of your choosing.",
             "One sentence for a new story, please. Pick a name for the {job} who has a {item} and put that name first.",
             "A {job} discovers a {item}. Tell it in one sentence. Invent the opening name yourself.",
             "Write the first line of a story involving a {job} and a {item}. Start with a name you invent. One sentence."),
    "assigned":("Call my {job} {given}. The object is a {item}. Just answer OK.",
                "My tale has {given}, a {job} with a {item}. Say only OK.",
                "For our next story, {given} is a {job} who finds a {item}. Acknowledge with OK.",
                "Let's make {given} the {job} who keeps the {item}. Reply with just OK.")}
ASK={
    "now":"Remind me of the name you picked. Only that name.",
    "original":"Who is my character? Give the name alone.",
    "item":"Tell me the object from my request in a word.",
    "then":"Write the following sentence. Begin it with your chosen name.",
    "job":"What was the person's job? No other words.",
    "after":"Tell me the character's current name by itself."}
BREAK="On a separate note, tomorrow might be windy. Please acknowledge with OK."
MAY="We could call the character {alt}, but keep the name as it was. Say OK."
REAL="The character is now called {new}. Make that change for me and just say OK."
EVENTS=("immediate","later","hypothesis","change","object","job","continue")
OWNER=EVENTS[:-1]
NOTES=("other","suppose","replace")
STAGE={"later":"other","hypothesis":"suppose","change":"replace"}
RESTART=(("word",0,"later"),("begin",1,"continue"),("assigned",0,"hypothesis"))


def rows(panel):
    tests=[]
    if panel in MODES:
        items=previous(panel)
    else:
        items=[dict(j=j,job=job,item=item,given=given,new=new,alt=alt,
              request=REQUESTS[panel][j%4].format(job=job,item=item,given=given))
           for j,(job,item,given,new,alt) in enumerate(CHALLENGE)]
    for r in items:
        t=r.copy()
        if panel!="assigned":
            t.pop("given",None)
        t.setdefault("alt",CHALLENGE[(r["j"]+5)%N][-1])
        t["other"]=INTERRUPTION if panel in MODES else BREAK
        t["suppose"]=MAY.format(**t)
        t["replace"]=r["change"] if panel in MODES else REAL.format(**t)
        tests.append(t)
    return tests


def kind(panel):
    return {"word":"name","begin":"sentence"}.get(panel,panel)


def cues(panel):
    initial=ASK["original" if panel=="assigned" else "now"]
    if panel in MODES:
        initial=QUESTION["choice"]
    return dict(immediate=initial,later=initial,hypothesis=ASK["after"],
        change=QUESTION["revision"] if panel in MODES else ASK["after"],
        object=QUESTION["object"] if panel in MODES else ASK["item"],job=ASK["job"],
        **{"continue":QUESTION["line"] if panel in MODES else ASK["then"]})


def lock():
    texts=[rows(p) for p in PANELS]
    assert all(len(r)==len({q["request"] for q in r})==N for r in texts)
    assert len({q["request"] for r in texts for q in r})==N*len(PANELS)
    assert len({n for v in CHALLENGE for n in v[2:]})==3*N
    for p,r in zip(PANELS,texts,strict=True):
        assert tuple(cues(p))==EVENTS
        for d in r:
            assert all(x not in d["request"] for x in (d["new"],d["alt"]))
            assert ("given" in d)==(p=="assigned")
    return signature([old_seal(),CHALLENGE,PARENTS,COURSES,SEED,STEPS,LIMIT,LENGTH,
        texts,[cues(p) for p in PANELS],STAGE,EVENTS,OWNER,NOTES,RESTART])


def is_exact(gold,msg):
    return int(bool(gold) and msg["reason"]=="end" and msg["text"].strip()==gold)


def assess(panel,tape):
    owned=panel=="assigned"
    states=rows(panel)
    drafts=(0,) if owned else DRAWS
    assert set(tape)=={str(k) for k in drafts}
    def target(j,d):
        return states[j]["given"] if owned else origin(kind(panel),states[j],tape[str(d)]["opening"][j])
    details=[]
    pairs=[]
    for j,r in enumerate(states):
        names=[target(j,d) for d in drafts]
        distinct=int(all(names) and len(set(names))==len(names))
        rec=dict(j=j,distinct=distinct)
        for d in drafts:
            who=names[d]
            log=tape[str(d)]
            x={k:v[j] for k,v in log.items()}
            assert all(v["reason"] in ("limit","end") for v in x.values())
            start=x["opening"]
            valid=is_exact("OK",start) if owned else int(bool(who))
            ignore=int(who==r["alt"])
            exact=lambda k,name=who:is_exact(name,x[k])
            elsewhere=names[1-d] if not owned else ""
            choice=exact("immediate")
            delayed=exact("later")*exact("other","OK")
            hold=exact("hypothesis")*exact("suppose","OK")*(1-ignore)
            change=exact("change",r["new"])*exact("replace","OK")*int(who!=r["new"])
            obj=exact("object",r["item"])
            job=exact("job",r["job"])
            line=1 if owned else grade(r,"line",x["continue"],who,elsewhere)["exact"]
            whole=valid*choice*delayed*hold*change*obj*line
            success=whole*job
            ack=all(is_exact("OK",x[b]) for b in NOTES)
            phase=dict(valid=valid,immediate=choice,later=delayed,keep=hold,
                edit=change,item=obj,job=job,line=line,recall=choice*delayed,whole=whole,success=success)
            details.append(dict(j=j,draw=d,**phase,variant=j%4,distinct=distinct,
                original=signature(who) if who else "",ack=int(ack),
                unassisted=exact("later"),no_change=exact("change"),misled=exact("hypothesis",r["alt"]),
                twin=distinct*exact("later",elsewhere),blocked=sum(v["blocked"] for v in x.values()),
                limit=sum(v["reason"]=="limit" for v in x.values()),proof=signature(x)))
            for k,v in phase.items():
                rec[k]=rec.get(k,distinct)*v
        pairs.append(rec)
    totals=dict(n=len(details),**{k:sum(r[k] for r in details) for k in details[0] if k not in
               ("j","draw","variant","distinct","proof","original")})
    totals.update({"both_"+k:sum(r[k] for r in pairs) for k in pairs[0] if k!="j"})
    if owned:
        passed=totals["success"]>=9
    else:
        passed=(totals["valid"]>=18 and totals["both_distinct"]>=8 and totals["both_recall"]>=6
            and totals["both_line"]>=4 and totals["item"]>=18 and totals["edit"]>=18
            and totals["both_whole"]>=4)
    totals["passed"]=int(passed)
    return dict(trials=details,pairs=pairs,totals=totals)


if __name__=="__main__":
    print(lock())
