"""Frozen language diagnostic for a proposed visual transfer task."""
from hashlib import sha256
import json

FIXED=("Nia","Sam","Eli","Tom","Joy","May","Kit","Max")
INVENTED=("Rovek","Nulvi","Wesoq","Luzek","Tazua","Befin","Pivon","Yurep")
ROLES=("giver","receiver","other")
QUESTIONS=("Who gave the star away?","Who has the star now?","Who kept the moon?")
LIMIT=12
SPLIT=("fixed","invented")
STEMS=("rivetbase","rivetwide","balladlarge","stockwide","parallelwide","crossbarwide")


def case(group,j,style,rev):
    names=FIXED if group==SPLIT[0] else INVENTED
    a,b,c=(names[(j+i)%8] for i in (0,1,4))
    choices=(a,b,c)
    if rev:
        a,b=b,a
    p=f"{c} keeps the moon."
    event=(f"{a} gives the star to {b}. {p}",f"{b} receives the star from {a}. {p}",
           f"The star was passed by {a} to {b}. {p}",f"{p} The star went to {b}, a gift from {a}.")[style]
    return dict(group=group,topic=j,form=style,reverse=rev,choices=choices,lesson=event,
                gold=(a,b,c))


def pairs():
    for group in SPLIT:
        for style in range(4):
            for j in range(8):
                yield case(group,j,style,False),case(group,j,style,True)


def query(event,i):
    return event+" "+QUESTIONS[i]+" Give just the name in lowercase."


def copy():
    for group,roster in zip(SPLIT,(FIXED,INVENTED),strict=True):
        for j,name in enumerate(roster):
            for form,q in enumerate((f"Copy just this name in lowercase: {name.lower()}",
                                     f"Repeat {name}. Give just the name in lowercase.")):
                yield group,j,name,form,q


def stamp():
    record=(list(pairs()),list(copy()),[query("",i) for i in range(3)],LIMIT)
    return sha256(json.dumps(record,ensure_ascii=True,separators=(",",":"),sort_keys=True).encode()).hexdigest()


if __name__=="__main__":
    print(stamp())
