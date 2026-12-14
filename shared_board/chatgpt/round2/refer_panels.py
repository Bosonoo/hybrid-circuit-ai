"""F1 test material kept off the training machine."""
import itertools
import numpy as np
from lessons import ans,correct,forms,words
from refer import IMPLICIT,REPEAT

N = 224
CHANGED = ("No, I should have said {v}.","Actually, change it to {v}.",
           "Sorry, it is {v} instead.","That should really be {v}.",
           "I meant {v}, sorry.","Wait, it's {v} now.")
MORE = ("What is that again?","Will you repeat that please?",
        "Tell me again what it is.","So what's the answer now?",
        "Can you say it once more?","What was it I just said?")


def held(s):
    if s<5:
        n = ["dog","cat","sister","best friend","teacher"][s]
        return ([f"What was the name I gave my {n}?",f"Can you recall what I call my {n}?",
                 f"Tell me my {n}'s name again.",f"Which name goes with my {n}?"],
                [f"I'd like you to know my {n} is called {{v}}.",f"{{v}} is what my {n} is called.",
                 f"We call my {n} {{v}} at home.",f"The name I gave my {n} is {{v}}."])
    if s<7:
        n = ["colour","food"][s-5]
        return ([f"What is my choice of {n}?",f"Which {n} would I pick?",
                 f"Can you recall my favourite {n}?",f"Tell me which {n} I prefer."],
                [f"My choice for {n} would be {{v}}.",f"{{v}} is what I prefer for {n}.",
                 f"My favourite {n} happens to be {{v}}.",f"The {n} I like best is {{v}}."])
    return (["Can you tell me where I live now?","Which town do I call home?",
             "Where did I say my home is?","What is my home town called?"],
            ["The town I live in is {v}.","{v} is where I live now.",
             "My home is in the town of {v}.","I live in a place called {v}."])


def long_version(d,people,seed,fresh=held,salt=19682):
    rng = np.random.default_rng([salt,seed])
    out = []
    for case in people:
        q = case["prompts"][:22]+[str(rng.choice(fresh(s)[0])) for s in case["audit"]]
        for j in (0,1,2,3,4,5,7,9):
            values = case["first"] if j<6 else case["final"]
            match = [(int(s),v) for s,v in values.items() if any(
                correct(t,k).format(v=v).casefold()==q[j].casefold()
                for t in d["slots"][int(s)]["tell"] for k in range(6))]
            assert len(match)==1
            s,v = match[0]
            q[j] = correct(str(rng.choice(fresh(s)[1])),2 if j>=7 else 0).format(v=v)
        assert all(len(words(v))<=16 for v in q)
        out.append(dict(case,prompts=q))
    return out


def coin(rng):
    pool = "bcdfghklmnprstvwz"
    return "".join(str(rng.choice(list(pool)))+str(rng.choice(list("aeiou"))) for _ in range(4))


def pairs(d,p,panel,seed,salt=81204,reserve=(held,CHANGED,MORE)):
    rng = np.random.default_rng([salt,seed,ord(panel)])
    familiar = panel!="B"
    fresh,edits,follow = reserve
    def say(s):
        return forms(d,s) if familiar else fresh(s)[::-1]
    ordinary = [row["q"] for row in p["test"] if row["set"]=="new pairing"]
    gap = 24 if panel=="D" else 3
    choose = lambda v:str(rng.choice(v))
    stories = [None]*(N*2)
    values = set()
    ordered = rng.permutation(list(itertools.permutations(range(8),2))*4)
    for row,(s,t) in enumerate(ordered):
        def word():
            while True:
                v = coin(rng)
                if v not in values:
                    values.add(v)
                    return v.capitalize() if rng.integers(2) else v
        a,b,c = word(),word(),word()
        def query(i):
            return choose(say(i)[1])
        def answer(i,v,ack=False):
            return ans(d,i,ack).format(v=v)
        def tell(i,v):
            return choose(say(i)[0]).format(v=v)
        history = [tell(s,a),tell(t,b)]
        trigger = choose(IMPLICIT if familiar else edits).format(v=c)
        again = choose(REPEAT if familiar else follow)
        filler = [ordinary[i] for i in rng.integers(len(ordinary),size=gap)]
        # Audit order never depends on which item the user corrects.
        audit = [query(s),query(t)]
        for side,(i,v) in enumerate(((s,a),(t,b))):
            prompts = history+[query(i),trigger,again]+filler+audit
            expected = [answer(s,a,True),answer(t,b,True),answer(i,v),answer(i,c,True),
                        answer(i,c),answer(s,c if i==s else a),answer(t,c if i==t else b)]
            stories[row+side*N] = dict(lines=prompts,expected=expected,order=side,topics=[int(s),int(t)])
    return stories,values


def check(d,p,practice,codec,fresh=held,edits=CHANGED,follow=MORE,salt=81204):
    used = set(v.lower() for v in practice.forms)
    test = set(q.lower() for s in range(8) for group in fresh(s) for q in group)
    test.update(q.lower() for q in edits+follow)
    assert not test&used,test&used
    assert not test&{q.lower() for q,a,_ in d["ordinary"]}
    seen = {w.lower() for w in codec.pool}
    assert not seen&set(p["made"])
    for seed in (1,2,3):
        long_version(d,p[str(seed)]["long"],seed,fresh)
        for panel in "PBD":
            cases,values = pairs(d,p,panel,seed,salt,(fresh,edits,follow))
            assert len(cases)==N*2 and len(values)==N*3 and not seen&values
            assert len({tuple(item["topics"]) for item in cases})==56
            assert all(len(words(line))<=16 for case in cases for line in case["lines"])
            for v,w in zip(cases[:N],cases[N:]):
                different = [j for j,(a,b) in enumerate(zip(v["lines"],w["lines"])) if a!=b]
                assert different==[2]
                assert all(v["expected"][j]!=w["expected"][j] for j in range(2,7))
                assert v["expected"][:2]==w["expected"][:2]
    print("All F1 paired values absent, changes isolated, topics balanced, held wording and turn length checked.")
