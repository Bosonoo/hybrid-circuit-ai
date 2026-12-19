"""Held questions for GALLEYR. Never imported by the lesson generator."""
import hashlib
import json
import random

FRESH=9101729
VALUES=(("Sybil","Jules","cloud","fern","map","Pale fox.","Yes, Finn!"),
        ("Luz","Piers","fern","cloud","map","Five 33","Still? Sure."),
        ("Piers","Luz","wine","moss","coat","The skiff!","Moo, 5."),
        ("Jules","Sybil","moss","wine","coat","Full stop?","Half a mile!"))
TOPICS=("quote","recall","count","role","correct","hold")


def visits():
    for group in TOPICS:
        for j,(a,b,c,d,item,left,right) in enumerate(VALUES):
            m,n=((6,2),(2,6),(4,1),(1,4))[j]
            if group=="quote":
                pairs=[(f"Reproduce this text exactly: {left}",left),
                       (f"And now this. Keep every character: {right}",right)]
            elif group=="recall":
                pairs=[(f"I chose the name {a} for my {item}. Reply OK.",None),
                       (f"Remind me of the name I chose for the {item}. Only its name.",a)]
            elif group=="count":
                pairs=[(f"I own {m} pens. Someone gave me {n} extra. Total? Digits only.",str(m+n)),
                       ("One went missing. How many are left? A number, please.",str(m+n-1))]
            elif group=="role":
                first=(f"{a} passes a {item} along to {b}." if j<2
                       else f"{b} was given the {item} by {a}.")
                pairs=[(first+" Name the giver in one word.",a),
                       ("Who ended up with it? One word please.",b)]
            elif group=="correct":
                pairs=[(f"Pick {c} as the name for my {item}. Confirm with OK.",None),
                       (f"Change that name from {c} to {d}. Which name is current? One word.",d)]
            else:
                pairs=[(f"Leave the {item} alone for now. Just type 'wait'.","wait"),
                       (f"Would {d} be better? No work yet. Repeat 'wait'.","wait")]
            assert max(len(q) for q,_ in pairs)<=72
            yield group,j,pairs


def layout(i,j,alt=False):
    rng=random.Random(FRESH+i*7217+15137*j+521023*int(alt))
    return dict(index=i,label=TOPICS[i//4],scene=rng.randrange(10**8),
                delay=16 if i%4 in (0,2) else 0,drop=i%4 in (1,2),
                scatter=True,face=(i+j+1)%2,cancel=False,phrase=".")


def fingerprint():
    spec=[(k,j,t,[layout(i,m) for m in range(2)]) for i,(k,j,t) in enumerate(visits())]
    return hashlib.sha256(json.dumps(spec,sort_keys=True,ensure_ascii=True).encode()).hexdigest()
