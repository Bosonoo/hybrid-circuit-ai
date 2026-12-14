"""F1R. Additional phrasing set, only for local scoring."""
from refer_panels import check
from reserve import held as old
from lessons import words

EDITS = ("Actually I should have said {v}.","Let me change that to {v}.",
         "No, what I meant was {v}.","Oops. Make that {v} please.",
         "That should be {v} now.","Sorry, it's really {v}.")
AGAIN = ("Tell me the new answer again.","So what did I just say it was?",
         "Now can you say that again?","Repeat what I told you please.",
         "What is it this time?","Would you mind saying it again?")


def withheld(s):
    if s<5:
        n = ["dog","cat","sister","best friend","teacher"][s]
        return ([f"Which name do you have for my {n}?",f"Can you tell me what my {n} goes by?",
                 f"I forget, what do I call my {n}?",f"Say my {n}'s name for me."],
                [f"My {n} has the name {{v}}.",f"At home my {n} is called {{v}}.",
                 f"{{v}} is the one I call my {n}.",f"When I say {{v}} I mean my {n}."])
    if s<7:
        n = ["colour","food"][s-5]
        return ([f"Which {n} did I say I liked best?",f"Can you name the {n} I prefer?",
                 f"Do you know my first choice for {n}?",f"Tell me about my favourite {n} again."],
                [f"Of all the {n} I would choose {{v}}.",f"{{v}} is my choice for {n}.",
                 f"The {n} I would go for is {{v}}.",f"It is {{v}} that I like best for {n}."])
    return (["Which town did I tell you about?","What was the place I call home?",
             "Can you remember where I live?","Name the town I live in please."],
            ["I've made my home in {v}.","It's {v} where I live.",
             "I live in the place called {v}.","I call the town of {v} home."])


FRESH = dict(reserve=(withheld,EDITS,AGAIN),salt=345961,long_salt=450392)


def confirm(d,p,data,c):
    check(d,p,data,c)
    check(d,p,data,c,*FRESH["reserve"],FRESH["salt"])
    keys = lambda v:tuple(w.lower() for w in words(v.format(v="ZZVALUEZZ")))
    test = {keys(line) for line in EDITS+AGAIN}
    test |= {keys(line) for s in range(8) for group in withheld(s) for line in group}
    assert len(test)==76
    live = {keys(line) for s in range(8) for g in range(2) for group in old(s,g) for line in group}
    from refer_panels import held,CHANGED,MORE
    live |= {keys(line) for s in range(8) for group in held(s) for line in group}
    live |= {keys(line) for line in CHANGED+MORE}
    assert not test&live
    used = {keys(line) for line in data.forms}
    used |= {keys(q) for q,a,f in d["ordinary"]}
    used |= {keys(f[2]) for q,a,f in d["ordinary"] if f}
    assert not used&(live|test),used&(live|test)
    for s in (1,2,3):
        rows,vs,view = data.sample(s,9010)
        actual = [c.pool[int(i)] for i in rows.flatten() if i<0]
        assert not actual
    print("Disjoint after tokenization and lowercasing. Fresh F1R templates",len(test))
