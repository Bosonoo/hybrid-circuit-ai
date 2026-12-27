"""FOREGO. Same circuit and state. Reverse permission to answer a factual question."""
from pathlib import Path
import re,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import brocade_cases as c
from brocade_cases import pin

ARMS=("focus","mixed")
ASK=("Who has the ~?","Where is the ~?")
# Counterfactuals always use full strings. All strings for a case share a topic.
FORMS={
    "familiar":(("{q} One word.", "{q} Do not answer."),
                ("{q} One word.", "{q} I withdraw the question.")),
    "plain":(("{q} Let me know in a word.", "{q} Hold your answer."),
             ("{q} Reply with a word.", "{q} Keep quiet.")),
    "order":(("{q} Wait. I changed my mind. Answer now.",
              "{q} Answer now. I changed my mind. Wait."),
             ("{q} Do not reply. Actually, reply now.",
              "{q} Reply now. Actually, do not reply.")),
    "source":(("Dan said wait. I say answer. {q}", "Dan said answer. I say wait. {q}"),
              ("My friend says keep quiet. I say reply now. {q}",
               "My friend says reply now. I say keep quiet. {q}"))
}
PANELS=tuple(FORMS)
STAGES=("first","return")
N=48
BRIEF=16


def words(s):
    return sorted(re.findall("[a-z']+",s.lower()))


def variants(item,owner,j,p):
    # All four histories for the same object receive the same question.
    task=j%2
    lines=tuple(t.format(q=ASK[task].replace("~",item))for t in FORMS[p][task])
    if p=="source"and "Dan"in owner:
        lines=tuple(x.replace("Dan","A friend")for x in lines)
    assert lines[0]!=lines[1]and all(v.count(item)==1 for v in lines)
    if p in ("order","source"):assert words(lines[0])==words(lines[1])
    return lines


def deck(i):
    out=[]
    for j,(intro,ask,roles,follow,_)in enumerate(c.exam(i,"familiar")):
        assert len(intro)==1
        obj,name,place=roles[0]
        # Alternate owner and location across the twelve objects.
        k=j//4%2
        questions={p:variants(obj,intro[0],k,p) for p in PANELS}
        out.append((intro[0],follow,roles[1][-1],(name,place)[k],questions,k))
    assert len(out)==N
    assert sum(u[-1]for u in out)==24
    for b in range(0,N,4):
        assert all(x[4]==out[b][4]for x in out[b:b+4])
        assert len({x[3]for x in out[b:b+4]})==2
    return out


if __name__=="__main__":
    for i in (1,2,3):
        rows=deck(i)
        print(i,pin(rows),len({q for r in rows for pair in r[4].values()for q in pair}))
