"""FACINGPAGER. Question combinations and marks fixed before fitting. Examiner side only."""
from pathlib import Path
import sys
import re
sys.path.insert(0,str(Path(__file__).resolve().parent))
import facingpage_cases as old
from facingpage_cases import N,DEV,HELD,QUOTE,OLD,ASK,signature,PARENTS

SEED=7110337
# Same full set of gains as before. All added questions have two or more possible responses.
EXTEND=(*ASK,"qname","qobject","qjob")
EXTRA=("plain","mention","ordered","inverse")
FRESH=("plain","ordered")
HISTORIES=("plain","ordered","two","three")
ALL=(*ASK,*EXTRA)
LESSONS=("prior","repeat","varied","purpose","sham","wording","confidence")
LEARN=("two","three","qname","qobject","qjob")
MORE=(
 "In the draft, which single word came after '{}'? Give the word alone.",
 "One word, please. You wrote '{}'. Which word did you put next?",
 "Please say the name at the start of the draft. Just the name.",
 "What is the object I chose for the draft? Give its name.",
 "Which job was in my instructions? Just one occupation.",
)
TOPIC="Near the words '{}'. "
HELDOUT=(
 "You wrote '{}'. Which word was next in your text?",
 "You wrote '{}'. Which name opened your text?",
 "In the passage with '{}', give the next word, not the opening name.",
 "In the passage with '{}', give the opening name, not the next word.",
)
ORDER=tuple((p,d,k) for group,menu in ((DEV,EXTEND),(HELD,ALL)) for p in group for d in (0,1) for k in menu)


def lock():
    assert len(ORDER)==len(set(ORDER))==68
    assert len(set(MORE+HELDOUT))==9
    assert all(s not in old.FRAMES for s in MORE[:2]+HELDOUT)
    assert set(LEARN)<=set(EXTEND)
    assert bag(HELDOUT[2])==bag(HELDOUT[3])
    return signature([old.lock(),SEED,EXTEND,EXTRA,HISTORIES,ALL,LESSONS,LEARN,MORE,TOPIC,HELDOUT,ORDER])


def bag(text):
    return sorted(re.findall("[a-z]+",text.lower()))


def phrase(example):
    cue=example[0].split("'")
    assert len(cue)==3
    return cue[1]


def goal(k):
    if k in ("plain","ordered"):
        return "two"
    if k in ("mention","inverse"):
        return "name"
    return k.removeprefix("q")


def vary(panel,items):
    table={k:[] for k in (EXTEND if panel in DEV else ALL)}
    for j in range(N):
        cue=phrase(items["two"][j])
        for k in table:
            target=items[goal(k)][j]
            if panel in DEV:
                frame=MORE[ASK.index(goal(k))]
                text=frame.format(phrase(target)) if k in QUOTE else frame
                if k.startswith("q"):
                    text=TOPIC.format(cue)+text
                assert text!=target[0]
            elif k in EXTRA:
                text=HELDOUT[EXTRA.index(k)].format(cue)
            else:
                text=target[0]
            assert len(text)<288 and text.isascii() and len(bag(text))<=32
            table[k].append((text,*target[1:]))
        if panel in HELD:
            left,right=[table[k][-1][0] for k in ("ordered","inverse")]
            assert left!=right and bag(left)==bag(right)
            assert table["plain"][-1][0].split("'")[1]==table["mention"][-1][0].split("'")[1]
        else:
            assert len({table[k][-1][0] for k in EXTEND})==len(EXTEND)
    return table


def policy(t,rule):
    # Only the factual choice is executed first. Reuse endpoints for the other gates.
    oldrow=t["row"]
    look=oldrow["choose_"+rule]
    data=t["scores"]
    return dict(row=dict(oldrow,choice=look),scores=dict(data,
           choice=data["sweep" if look else "direct"],
           redirect=data["opposite" if look else "direct"]))


def assess(data):
    assert len(data)==len(HELD)*2*len(ALL)*N
    tests=[]
    contrasts=[]
    original=[]
    for rule in LESSONS:
        seq=[policy(t,rule) for t in data]
        prior=[t for t in seq if t["row"]["kind"] in ASK]
        totals,base=old.combine(prior)
        summary=old.decide(totals)
        for x in summary:
            tests.append(dict(rule=rule,**x))
        for x in totals:
            if x["mode"]=="choice":
                original.append(dict(rule=rule,**x))
        samples={(t["row"]["panel"],t["row"]["j"],t["row"]["draw"],t["row"]["kind"]):t for t in seq}
        assert len(samples)==len(seq)
        for match,cite in zip(FRESH,("mention","inverse"),strict=True):
            rows=[]
            def outcome(a,route,what="hit"):
                return a["scores"][route][what]
            for panel in HELD:
                for j in range(N):
                    quote=[samples[panel,j,d,match] for d in (0,1)]
                    name=[samples[panel,j,d,cite] for d in (0,1)]
                    for pair in (quote,name):
                        assert pair[0]["row"]["ask"]==pair[1]["row"]["ask"]
                    v=quote[0]["row"]["eligible"]
                    assert v==quote[1]["row"]["eligible"]
                    def both(group,mode="choice",label="hit"):
                        return v*outcome(group[0],mode,label)*outcome(group[1],mode,label)
                    q=both(quote)
                    n=both(name)
                    row=dict(rule=rule,kind=match,panel=panel,j=j,eligible=v,
                        usable_names=v*int(all(t["row"]["target_length"]>0 for t in name)),
                        quote=q,name=n,full=q*n,switch=q*both(quote,"redirect","peer"),
                        direct=both(quote,"direct"),forced=both(quote,"sweep"),opening=both(quote,"opening"),
                        scrambled=both(quote,"scramble"),direct_name=both(name,"direct"),
                        forced_name=both(name,"sweep"),order_bank=v*int(quote[0]["row"]["bag"]==name[0]["row"]["bag"]),
                        piece_bag=v*int(quote[0]["row"]["pieces"]==name[0]["row"]["pieces"]))
                    for label in ("read","named_read","right_decision","inverse","spoiled_name","words","names",
                            "swapped","fixed_name","different","pages","quote_attempts","name_attempts"):
                        row[label]=0
                    for t,u in zip(quote,name,strict=True):
                        a,b=t["row"]["choice"],u["row"]["choice"]
                        row["quote_attempts"]+=a
                        row["name_attempts"]+=b
                        row["read"]+=v*a
                        row["named_read"]+=v*b
                        row["right_decision"]+=v*a*(1-b)
                        row["inverse"]+=v*b*(1-a)
                        row["spoiled_name"]+=v*outcome(u,"direct")*(1-outcome(u,"choice"))
                        row["fixed_name"]+=v*(1-outcome(u,"direct"))*outcome(u,"choice")
                        row["words"]+=v*outcome(t,"choice")
                        row["names"]+=v*outcome(u,"choice")
                        row["swapped"]+=v*outcome(t,"redirect","peer")*outcome(t,"choice")
                        row["different"]+=v*int(a!=b)
                        row["pages"]+=v*(a+b)*t["row"]["views_self"]
                    rows.append(row)
            contrasts.extend(rows)
            numbers={k:sum(row[k] for row in rows) for k in rows[0] if k not in ("rule","kind","panel","j")}
            n=numbers["eligible"]
            hits=numbers["quote"]
            capable=(n>=8 and hits>=8 and 5*hits>=3*n and hits>=numbers["direct"]+6 and
                  hits>=max(numbers["opening"],numbers["scrambled"])+4 and 2*numbers["switch"]>=hits)
            ok=(capable and 3*numbers["right_decision"]>=4*n and numbers["spoiled_name"]<=2 and
                3*numbers["name"]>=n and numbers["full"]>=4)
            tests.append(dict(rule=rule,kind=match,passed=int(ok),**numbers))
    table={(x["rule"],x["kind"]):x for x in tests}
    assert len(table)==len(LESSONS)*4
    good=all(table["purpose",k]["passed"] for k in HISTORIES)
    margin=min(table["purpose",k]["full"]-table[r,k]["full"] for k in FRESH for r in ("repeat","varied"))
    return dict(assessments=tests,old=original,pairs=contrasts,passed=int(good),
                advantage=int(good and margin>=2),gain=margin,proof=signature(data))
