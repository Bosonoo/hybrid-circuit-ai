"""ROWBINDR. Which of the two switched meanings gets the highest share?"""
from collections import Counter
from pathlib import Path
import re
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import rowbindr_cases as task

KINDS=("correct","opposite","person","other","absent")
SLOTS=("job","object")


def inspect(suite,rows):
    examples=task.suites()[suite]
    if suite in task.old.STUDY:
        import rowbind_trace
        return rowbind_trace.inspect(suite,rows)
    patterns=task.SCENE
    queries={k:[task.question(suite,j,k) for j in range(4)] for k in task.v.ROLES}
    index={(z["j"],z["side"],z["what"]):z for z in rows}
    assert len(index)==192
    scores=[]
    for j in range(24):
        pair=examples[2*j:2*j+2]
        assert pair[0]["job"]==pair[1]["object"]!=pair[0]["object"]==pair[1]["job"]
        ids={}
        roles=Counter()
        fit=hits=0
        for side,p in enumerate(pair):
            assert p["j"]==j and p["side"]==side and p["questions"]==pair[0]["questions"]
            frame=j%len(patterns)
            assert patterns[frame].format(n=p["name"],j=p["job"],o=p["object"])==p["page"]
            printed=re.findall("[A-Za-z]+",p["page"])[:32]
            for m,k in enumerate(SLOTS):
                info=index[j,side,k]
                top=info["location"]
                assert top<len(printed)
                word=printed[top] if top>=0 else ""
                ids[k,side]=(top,word)
                answer=("absent" if top<0 else "correct" if word==p[k] else
                     "opposite" if word==p[SLOTS[1-m]] else "person" if word==p["name"] else "other")
                roles[answer]+=1
                assert info["strongest"]==int(answer=="correct")
                hits+=info["spelling"]
                fit+=info["rendered"]
        same=sum(ids["job",d]==ids["object",d] and ids["job",d][0]>=0 for d in (0,1))
        def vote(h):
            return sum(h(*[ids[k,d] for d in (0,1)]) for k in SLOTS)
        static=vote(lambda a,b:a[0]>=0 and a[0]==b[0])
        loyal=vote(lambda a,b:a[1]==b[1] and a[1] in (pair[0]["job"],pair[0]["object"]))
        scores.append(dict(j=j,layout=frame,question_job=queries["job"].index(p["questions"]["job"]),
          question_object=queries["object"].index(p["questions"]["object"]),shared=same,
          fixed=static,noun=loyal,rendered=fit,hits=hits,paired=int(hits==4),
          all_top=int(roles["correct"]==4),**{k:roles[k] for k in KINDS}))
    return scores
