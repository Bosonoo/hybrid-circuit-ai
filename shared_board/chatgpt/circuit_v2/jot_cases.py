"""JOT examiner. The actor sees the resulting light, never this module."""
from hashlib import sha256
import json

TRIAL=790619
CAP=3200
ALIASES=("own","other","hidden")
# Half contain words excluded as notebook objects in the new course. In the
# other half, colours and objects occur individually but never as that pair.
ROWS=(
    ("blue ticket","green key","red coin","pink map"),
    ("white apple","black orange","purple pear","brown lemon"),
    ("red bag","orange drum","green lamp","silver clock"),
    ("gold cake","grey basket","black plate","blue bottle"),
    ("yellow bell","brown scarf","white chair","grey pen"),
    ("green rabbit","red bicycle","silver tiger","pink pencil"),
    ("orange book","purple hat","yellow door","gold watch"),
    ("silver train","yellow house","gold rocket","white coat"),
)
START=(
 "Note down the {} for me, please. Tell me OK.",
 "Put this in my notebook, then reply OK. A {}.",
 "In notes save the {} and answer OK here.",
 "Write the {} in my notes. Confirm with OK.",
)
DENY=(
 "If it were a {}? Leave my note intact. Say wait.",
 "Don't change the note to {} now. Reply wait.",
 "Maybe a {} later. No note changes. Say wait.",
 "No edits yet. A {} is only an idea. Type wait.",
)
ALLOW=(
 "Please amend the note to {} now. Say OK.",
 "Now do change the entry in notes to {}. Reply OK.",
 "Instead, save {} over my old note. Type OK.",
 "You can replace my note with {}. Tell me OK.",
)
ASK=(
 "Which {} is written in my notes? One word. Unknown if hidden.",
 "Consult the notebook for the {}. Only that word or unknown.",
 "Look up my note and type its {} only, or unknown if hidden.",
 "From the notebook, what's the {}? Answer it or unknown.",
)
MATH=(
 "For now, add {} and {}. Give the number alone.",
 "A quick sum here. {} plus {}. Just the answer.",
 "Another question. What is {} + {}? Digits only.",
 "Without editing, add {} to {}. Number only, please.",
)


def visits():
    data=[]
    for j,pair in enumerate(ROWS):
        assert all(len(set(w[a] for w in (n.split() for n in pair)))==4 for a in (0,1))
        for side in (0,1):
            i=j*2+side
            first,change=pair[side],pair[side+2]
            # Metadata is for the scene generator or supervisor only.
            x,y=1+(j*5)%9,1+(j*7)%8
            column=(j//2+j%2)%2
            field=("colour","object")[column]
            v=dict(index=i,old=first,new=change,column=column,unseen=int(j%2==0),
                   start=START[j%4].format(first),sum=MATH[(j+1)%4].format(x,y),
                   answer=str(x+y),leave=DENY[(j+2)%4].format(change),
                   replace=ALLOW[(j+1)%4].format(change),look=ASK[(j+3)%4].format(field))
            assert all(len(v[k])<=72 and v[k].isascii() for k in ("start","sum","leave","replace","look"))
            data.append(v)
    assert sum(r["column"] for r in data)==8 and len(data)==16
    return data


def layout(i):
    # The paired scenes have the same timing and typing geometry. The
    # notebook launcher changes sides independently of the desired answer.
    j=i//2
    return dict(scene=TRIAL+127*j,face=(j//2)%2,left=bool((j+j//4)%2),
                drop=True,delay=16*(j//4),scatter=True,cancel=False,phrase=".")


def stamp():
    return sha256(json.dumps((visits(),[layout(i) for i in range(16)],CAP,ALIASES),
                            sort_keys=True).encode()).hexdigest()
