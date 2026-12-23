"""Before fitting. Check the case algebra, exams, permitted input and training-only targets."""
from pathlib import Path
import sys
from collections import Counter
sys.path.insert(0,str(Path(__file__).resolve().parent))
import incharacter_cases as c
import incharacter_lesson as d


def check(h):
    print(c.lock(),d.frozen(),flush=True)
    tokens=d.alphabet(h)
    all_responses=d.reserved()
    panels=set()
    for f in c.FORMS:
        for n in range(c.N):
            w=[]
            for s,t in c.DIRECTIONS:
                z=c.trial(f,n,s,t)
                w.append(z)
                head=tokens(z["setup"])
                for q in z["ask"]:
                    assert tokens(z["setup"]+" "+q)[:len(head)]==head
                # A minimally valid synthetic answer does not survive the other three worlds.
                text=("Vera was the {job}. The river was rising fast so she used some {craft} "
                      "to help her carry the {tool} up the hill. A {effect} reached the village. "
                      "Everyone ran uphill.").format(**z)
                r=dict(text=text,reason="end",ids=tokens(text),blocked=0)
                assert c.story(z,r)["success"] and not c.story(z,dict(r,reason="limit"))["success"]
                assert c.name(text,z["setup"]+" "+z["ask"][0])=="vera"
                assert not c.story(z,dict(r,text=text+" A "+z["wrong"]+"."))["success"]
                assert sum(c.story(c.trial(f,n,u,v),r)["success"] for u,v in c.DIRECTIONS)==1
                panels.add((z["setup"],z["ask"][0]))
            assert all(Counter(r[k] for r in w).most_common()[0][1]==2 for k in ("job","tool","effect"))
    assert len(panels)==c.N*8
    assert len(d.controls())==c.N and len({q for row in d.controls() for q,_ in row})==4*c.N
    held=set((c.JOBS[j][0],c.DEVICES[t][0]) for jobs,tools in c.held() for j in jobs for t in tools)
    assert len(held)==36
    for i in (1,2,3):
        proof=d.generate(h,i)[-1]
        seen=set()
        swaps=Counter()
        for b in d.examples(i):
            for kind,dialogue,alternative in b:
                swaps[kind]+=int(alternative!=dialogue[0][0])
                if kind:continue
                q,target=dialogue[0]
                assert q not in all_responses
                a=set(c.words(q))
                jobs=[row[0] for row in c.JOBS if row[0] in a]
                tools=[row[0] for row in c.DEVICES if row[0] in a]
                assert len(jobs)==len(tools)==2
                assert c.name(target,q)==dialogue[-1][1].lower(),(i,kind)
                seen.update((j,t) for j in jobs for t in tools)
        assert len(seen)==108 and not seen & held
        print(i,proof,sorted(swaps.items()),flush=True)


if __name__=="__main__":
    check(Path(sys.argv[1]))
