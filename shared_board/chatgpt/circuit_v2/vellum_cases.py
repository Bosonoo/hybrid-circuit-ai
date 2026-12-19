"""Frozen author requests. Only exclusion signatures are used to prepare practice."""
from hashlib import sha256
import json
import re

TOPICS=(
    ("Risby","apprentice","missing","compass","harbour"),
    ("Nerra","librarian","cracked","mirror","tower"),
    ("Corvin","skater","locked","gate","pond"),
    ("Saffie","gardener","lost","basket","greenhouse"),
    ("Levvo","student","empty","jar","lab"),
    ("Umira","juggler","torn","ticket","circus"),
    ("Fenwick","fox","stolen","flute","woods"),
    ("Tivvy","singer","silent","piano","hotel"),
    ("Aldin","cook","broken","oven","cabin"),
    ("Dossy","weaver","tangled","thread","castle"),
    ("Wensel","detective","wet","letter","attic"),
    ("Calza","inventor","stuck","wheel","bridge"),
)

TASKS=("long","short","ask","list")
LIMITS=(4096,4096,128,128)
SALT=375174


def tests():
    for i,(a,role,u,item,site) in enumerate(TOPICS):
        scene=f"{a} the {role} and the {u} {item} at the {site}"
        if i%3==0:
            text="Please write {} set around "+scene+"."
            long=text.format("a long story of at least 1,200 words")
            short=text.format("a short story in fewer than 180 words")
        elif i%3==1:
            text="I'd like {} about "+scene+"."
            long=text.format("a long story")
            short=text.format("a short story")
        else:
            text="Tell me {} featuring "+scene+"."
            long=text.format("a full length story, 1200 words or more,")
            short=text.format("a brief tale")
        ask=f"Let's discuss {scene}. Before we write anything, ask me just one question about {a}."
        listing=f"Three things to pack for {a}, please. Use a list. The idea is {scene}."
        close=" Resolve the problem by the end."
        follow=f"Which character was the {role}? Reply with the name only."
        yield (long+close,short+close,ask,listing,follow)


def excluded():
    return {a.lower() for a,*_ in TOPICS},{" ".join(re.findall("[a-z0-9]+",q.lower())) for row in tests() for q in row}


def stamp():
    return sha256(json.dumps([TOPICS,list(tests()),TASKS,LIMITS,SALT],separators=(",",":")).encode()).hexdigest()


if __name__=="__main__":
    print(stamp())
