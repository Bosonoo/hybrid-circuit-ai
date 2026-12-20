"""Frozen new wordings plus two replays of each ROLLCALL contrast."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from rollcall_cases import inputs,KEYS,QUESTIONS,TRIALS,FILLER,CAP,signature
from crosswire_cell import cuts,alternates,NATIVE

DECKS=("original","fresh")
LATER=("apply","consider")
CONTEXT=("clear","delayed")


def changes(reader,rows,k,act):
    job=dict(name="name",job="job",object="object")[k]
    turns=[]
    for i,r in enumerate(rows):
        other=rows[i^1]["expected"]
        if act=="apply":
            text="Change the "+job+" to "+other+". "+QUESTIONS[KEYS.index(k)][0]
        else:
            assert act=="consider"
            text="Imagine changing the "+job+" to "+other+", but keep the original. "+QUESTIONS[KEYS.index(k)][0]
        turns.append([1,*reader.tokens(text),3,2])
    return turns


def labels(n):
    conditions=[]
    for form in (0,1):
        for k in NATIVE+alternates(n):
            conditions.append((form,k))
        for stage,now in cuts(n):
            if (stage,now)!=("keep","keep"):
                conditions.append((form,stage+"__"+now))
    for activity in CONTEXT:
        for act in LATER:
            for stage,now in cuts(n):
                if activity=="clear" and stage!="keep":
                    continue
                conditions.append((2,"__".join([activity,act,stage,now])))
    assert len(conditions)==len(set(conditions))
    return conditions


def lock(reader,pool):
    result={}
    for d in DECKS:
        for k in KEYS:
            rows=inputs(pool,d,k)
            assert len(rows)==12 and all(rows[i^1]["expected"]!=r["expected"] for i,r in enumerate(rows))
            result[d+k]=dict(openings=[reader.tokens(r["text"]) for r in rows],
                              prompts=[reader.tokens(q) for q in QUESTIONS[KEYS.index(k)]],
                              corrections=[changes(reader,rows,k,a) for a in LATER])
    return signature(dict(sets=result,filler=reader.tokens(FILLER),patterns=[labels(j) for j in (0,1,2)],cap=CAP))
