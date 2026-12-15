"""V2. Speaker practice grammar. These are sentences in the task, never listener features."""
from itertools import permutations
from guest_book import held
from lessons import words,Q

ROLES = ("dog","cat","sister","teacher")
START = "BEFGJKLQUVXYZ"
REST = "bcdfghjklmnprstvwxz"
VOWELS = "aeiou"
WITNESS = "j"
ACK = "Okay."
REPLY = "Your {r}'s name is {v}."
ASK = ("What is my {r}'s name?","What is my {r} called?",
       "Tell me my {r}'s name.","What do I call my {r}?",
       "Can you tell me the name of my {r}?","Who is my {r}?",
       "Remind me what my {r} is called.","Please name my {r}.")
# Each row supplies clauses and their conjunction. Use up to three names
# in practice. The test uses the same compact grammar for four.
FORMS = (
    ("my {r} is {v}",", "," and "),
    ("my {r} is {v}",", ",", "),
    ("{v} is my {r}",", "," and "),
    ("{v} is my {r}"," ; "," ; "),
    ("my {r}: {v}",", "," and "),
    ("{r}: {v}",", ",", "),
    ("{r} is {v}",", "," and "),
    ("{r} called {v}",", "," and "),
    ("{v} the {r}",", "," and "),
    ("{v} is {r}",", "," and "),
    ("{r} {v}",", "," and "),
    ("{r} named {v}",", "," and "))
CHANGES = ("Actually, ","No, ","Correction. ","Sorry, ","I meant ")


def say(form,roles,values,lead=""):
    a,b,c = form
    parts = [a.format(r=ROLES[k],v=v) for k,v in zip(roles,values,strict=True)]
    sentence = lead+(b.join(parts[:-1])+c if len(parts)>1 else "")+parts[-1]+"."
    sentence = (sentence[0].upper()+sentence[1:]).replace(" ;",";")
    assert len(words(sentence))<=Q
    return sentence


def target(i,v):
    return REPLY.format(r=ROLES[i],v=v)


def fresh(rng,initial,seen,test):
    while True:
        layout = (VOWELS,REST)*4+(VOWELS,)
        ids = rng.integers([len(x) for x in layout])
        name = initial+"".join(a[i] for a,i in zip(layout,ids))
        if held(name)==test and name.lower() not in seen:
            seen.add(name.lower())
            return name


def normal(text,values=()):
    omitted = set(map(str.lower,values))
    return tuple("literal" if w.lower() in omitted else w.lower().replace("'","")
                 for w in words(text) if w[0].isalpha())


def materials():
    for n in range(1,4):
        for order in permutations(range(4),n):
            x = ["Name"+a for a in "abc"[:n]]
            for form in FORMS:
                yield normal(say(form,order,x),x)
                if n<=2:
                    for lead in CHANGES:
                        yield normal(say(form,order,x,lead),x)
    for role in ROLES:
        for q in ASK:
            yield normal(q.format(r=role))
