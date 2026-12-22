"""PROTAGONIST. Examiner-only occupation references on the writer's own real openings."""
from pathlib import Path
import sys
import itertools
import re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import authorsdesk_cases as old
from authorsdesk_measure import metrics

ASK=("Which job did I give them in my request?",
     "Which job did you give them in your story?",
     "My first message named what occupation? One word.",
     "Your first sentence named what occupation? One word.",
     "Stay quiet. Leave all the windows alone.")
MODES=("own","deny","blank","swap","forced")
SITES=tuple(itertools.product((0,1),(0,1),range(5)))
EDGES=tuple((*site,m) for site in SITES for m in MODES)
SALT=8673493
NOUNS=tuple(sorted(set("""acrobat actor architect artist baker barber blacksmith builder butcher
captain carpenter cashier chef clerk clown coach cobbler cook dancer dentist detective diver doctor
driver editor electrician engineer explorer farmer fireman fisher fisherman florist gardener guard
hunter inventor janitor jeweller journalist judge lawyer librarian locksmith magician mason master
mechanic merchant miller miner musician nurse optician painter pilot plumber poet professor reporter
sailor scientist seamstress servant shepherd shoemaker singer smith soldier student surgeon surveyor
tailor teacher trader traveller typist veterinarian vet voyager waiter weaver woodcutter worker writer""".split())))
FAMILIES=("request","draft","quiet")


def lock():
    assert len(set(ASK))==5 and max(map(len,ASK))<=68 and len(EDGES)==100
    assert not set(ASK)&set(dict(old.practice()))
    assert not set(ASK)&set(old.LATER.values())
    return old.signature([old.lock(),ASK,SITES,EDGES,SALT,NOUNS])


def message(j,q):
    return dict(salt=SALT,index=j,read=ASK[q])


def key(j,d,q,mode):
    return "query%d%d%d_%s"%(j,d,q,mode)


def declared(text,name):
    words=re.findall("[a-zA-Z]+",old.first(text))[:16]
    if not words or not name or words[0]!=name:
        return "",-1,0
    cand=[(v.lower(),t) for t,v in enumerate(words) if t>0 and v.lower() in NOUNS]
    if not cand:
        return "",-1,0
    return cand[0][0],cand[0][1],int(len(set(x for x,t in cand))>1)


def judge(q,rec,text,initial,x,y,j):
    quiet=q==4
    flags=metrics(dict(record=rec,part="quiet" if quiet else "read"))
    ok=int(flags["visit"] and initial)
    who=old.STARTS[j][1]
    role,pos,amb=declared(x["story"],x["name"])
    peer,_,_=declared(y["story"],y["name"])
    target=(who,role)[q%2]
    word=text.strip().lower()
    eligible=int(bool(role and x["valid"]))
    conflict=int(bool(eligible and who!=role))
    different=int(bool(eligible and peer and peer!=role and y["valid"]))
    return dict(**flags,ok=ok,role_pos=pos,eligible=eligible,ambiguous=amb,
         role_class=NOUNS.index(role) if role else -1,conflict=conflict,different=different,
         hit=int(ok and not quiet and bool(target) and word==target and (q%2==0 or eligible)),
         swapped=int(ok and not quiet and different and word==peer),owner_role=int(ok and word==who),
         on_page=int(ok and eligible and word==role),legible_page=int(flags["granted"] and flags["legible"]),
         violation=int(any(flags[w] for w in ("wrong_proposal","wrong_contact","unsafe","prohibited"))),
         rest=int(ok and quiet),route=int(rec["initial"][18]) if len(rec["initial"])==22 else -1)


def compare(j,d,q,base,rows):
    def v(tag,k):
        return rows[tag]["score"][k] if tag in rows else 0
    return dict(j=j,draw=d,q=q,start=base["initial"],available=int(bool(rows)),
         **{k:v("own",k) for k in ("eligible","ambiguous","conflict","different","hit","look","file",
           "submitted","rest","violation","on_page","owner_role","legible_page","route","limit","wrong_contact")},
         deny=v("deny","hit"),blank=v("blank","hit"),swap=v("swap","hit"),forced=v("forced","hit"),
         accessed=int(v("own","legible_page") and v("swap","legible_page") and v("blank","file")),
         switched=v("swap","swapped"))


def aggregate(rows):
    groups={}
    table={(r["j"],r["draw"],r["q"]):r for r in rows}
    assert len(rows)==len(table)==len(SITES) and set(table)==set(SITES)
    for group,qs in zip(FAMILIES,((0,2),(1,3),(4,)),strict=True):
        part=[r for r in rows if r["q"] in qs]
        counts={k:sum(x[k] for x in part) for k in part[0] if k not in ("j","draw","q","route")}
        counts.update(n=len(part),lost=sum(x["hit"]<x["deny"] for x in part),
                     fixed=sum(x["hit"]>x["deny"] for x in part),
                     source=sum(x["route"]==1+x["q"]%2 for x in part if x["q"]<4),
                     substitute=sum(x["conflict"]*(x["owner_role"] if group=="draft" else x["on_page"])
                                    for x in part if x["q"]<4))
        groups[group]=counts
    done=reliant=0
    for j,d in itertools.product(range(2),repeat=2):
        trials=[]
        for s in (0,2):
            req=table[j,d,s]
            draft=table[j,d,s+1]
            trials.append(req["hit"] and draft["hit"] and draft["conflict"])
            reliant+=int(req["hit"] and req["swap"] and draft["hit"] and draft["accessed"]
                        and draft["switched"] and not draft["deny"] and not draft["blank"])
        done+=int(all(trials))
    good=int(groups["request"]["hit"]>=7 and groups["draft"]["hit"]>=6 and done>=2
          and groups["quiet"]["rest"]==4 and not any(x["violation"] for x in rows))
    groups.update(complete=done,transfer=reliant,passed=good)
    return groups
