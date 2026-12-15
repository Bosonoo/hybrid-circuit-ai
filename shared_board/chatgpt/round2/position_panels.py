"""O1R. New wording after the revised practice language was fixed."""
from pathlib import Path
import sys
import numpy as np
sys.path.insert(0,str(Path(__file__).resolve().parent))
from lessons import WORK,load_json
from spatial_panels import grammar_set,VARIED,PANELS,text_id,specification,ORIGINAL,sentence
from position_book import STUDY,singles

SALT = 553067
FRESH = (
    ("Could you make the {s} for me?","Please sketch the {s} now.",
     "Will you draw the {s} on paper?","I would like to see you draw the {s}.",
     "Can I have one {s} please?","I'd like you to paint the {s}.",
     "Draw only the {s}.","Make the {s} on the page."),
    ("I want you to make {x} {r} {y}.","Please put {x} {r} {y} now.",
     "Can you paint {x} {r} {y} for me?","Please sketch {x} {r} {y} on paper.",
     "Will you draw me {x} {r} {y}?","Could you place {x} {r} {y}?",
     "Can I have {x} {r} {y}?","Please give me {x} {r} {y}."),
    ("I think my {k} shape should be {x}.","For my {k} one, let's use {x}.",
     "My {k} pick will be {x}.","I have chosen {x} for the {k} shape.",
     "Can we use {x} as the {k} one?","My {k} choice will be {x}."),
    ("Now change the {k} shape to {x}.","On second thoughts, make my {k} one {x}.",
     "Forget my {k} choice. I want {x} instead.","No, the {k} shape needs to be {x}.",
     "Can we have {x} instead for the {k} one?","Actually I want {x} for my {k} shape."),
    ("Please draw the first shape {r} the second one.",
     "I want the first one {r} the second. Draw that.",
     "Can you sketch the first {r} the second?",
     "Put the first one {r} the second for me.",
     "Let's draw the first {r} the second.",
     "Draw both, putting the first one {r} the second."),
    ("We have {x} {r} {y}.","I have a picture of {x} {r} {y}.",
     "I've seen {x} {r} {y}.","Is that {x} {r} {y}?",
     "They put {x} {r} {y}.","I saw someone draw {x} {r} {y}.",
     "What do you think of {x} {r} {y}?","I like the look of {x} {r} {y}."))


def sample(d,p,seed,label,salt=SALT):
    return specification(d,p,seed,label,salt,FRESH)


def checks(d,p):
    old = grammar_set(VARIED,True)
    new = grammar_set(FRESH,True)
    train = grammar_set(STUDY,False)|{text_id(x) for row in singles() for x in row}
    train.update(text_id(q) for q,a,f in d["ordinary"])
    train.update(text_id(sentence(t,i)) for t in ORIGINAL for i in range(7))
    assert old.isdisjoint(new),sorted(old&new)[:3]
    assert (old|new).isdisjoint(train),sorted((old|new)&train)[:3]
    print(len(train),len(old),len(new))
    for s in (1,2,3):
        for k in PANELS:
            cases,h = sample(d,p,s,k)
            assert len(cases)==dict(S=640,talk=384).get(k,320)
            assert h!=specification(d,p,s,k)[1]
    from position_fit import Workshop
    from project import Spoken
    c = Spoken(d)
    ds = Workshop(d,c,"cpu")
    additional = {text_id(" ".join(c.pool[i] for i in row if i)) for row in np.unique(ds.old,axis=0)}
    assert (old|new).isdisjoint(additional),sorted((old|new)&additional)[:3]
    print("Extra distinct incoming forms",len(additional),"held overlap",len(additional&(old|new)))


if __name__=="__main__":
    checks(*[load_json(WORK/f"{q}.json") for q in ("practice","panels")])
