"""SWITCHMAN. Additional held instructions, cue positions only as lesson annotations."""
from pathlib import Path
import sys
from functools import lru_cache
sys.path.insert(0,str(Path(__file__).resolve().parent))
import archwayr_cases as w
from archwayr_cases import pin
ARMS=("plain","mix","mark","bound")
ALL=("register",*ARMS)
DEPTHS={"past":w.DEPTHS,"further":w.CHALLENGE,"distant":w.CHALLENGE}
STYLES={"past":w.w.STYLES,"further":w.NAME,"distant":("accept","decline")}
PAIR=(
 ("first","last"),("nearest","outermost"),("immediate","final"),
 ("first","outermost"),("immediate","last"),("first","final"))
# Cover both polarities for the same two phrases without changing the visible items.
FAMILIES=(
 ("I'm tracing the ~. I want the {0} stop. The {1} stop is of no interest.",
  "I'm tracing the ~. The {1} stop is of no interest. I want the {0} stop."),
 ("Call out the {0} place for my ~. You can leave the {1} one alone.",
  "You can leave the {1} one alone. Call out the {0} place for my ~."),
 ("The {0} location matters to me. Not the {1}. This is about the ~.",
  "Not the {1}. The {0} location matters to me. This is about the ~."),
 ("What is the {0} step in this ~ trail? Put the {1} step aside.",
  "Put the {1} step aside. What is the {0} step in this ~ trail?"),
 ("Tell me its {0} container. Do not tell me its {1} container. I mean the ~.",
  "Do not tell me its {1} container. Tell me its {0} container. I mean the ~."),
 ("For the ~, report its {0} link. You needn't mention the {1} link.",
  "For the ~, you needn't mention the {1} link. Report its {0} link."),
 ("When we trace the ~, the {0} layer interests me. The {1} layer does not.",
  "When we trace the ~, the {1} layer does not interest me. The {0} layer does."),
 ("Regarding the ~, pass me the {0} destination. Keep the {1} destination to yourself.",
  "Regarding the ~, keep the {1} destination to yourself. Pass me the {0} destination."))
VOID=(" Scratch that, please say nothing at all."," No, hold on. Give no answer after all.",
      " Disregard that. Do not respond."," Forget my request. Keep quiet.")
GUEST=("poni","zenta","dupel","ketwu","padmi","nilu","suva","waplu","remu","zuni","numbek","voji")


@lru_cache(maxsize=16)
def block(panel,d):
    assert d in DEPTHS[panel]
    if panel=="past":return w.block(d)
    if panel=="further":return w.fresh(d)
    cases=[]
    for j in range(24):
        f=FAMILIES[(j+2*d)%len(FAMILIES)]
        terms=PAIR[(j+j//8+d)%len(PAIR)]
        for cards,paths in w.w.scene(d,176009+j):
            for who,p in enumerate(paths):
                q=tuple(w.w.ask((form,*terms),p[0],deep)for form in f for deep in (0,1))
                stop=q[(j+who)%4]+VOID[(j+j//4+who)%4]
                guest=w.w.ask((f[j%2],*terms),GUEST[(j+who)%len(GUEST)],(j//2)%2)
                prior=w.block(d)[4*((j+9)%24)+who][-1]
                cases.append((cards,q,p,stop,guest,prior))
    return tuple(cases)


def manifest():
    assert not set(GUEST)&(w.w.s.words()|w.w.s.holdout()|set(w.w.GUEST)|set(w.MISSING))
    previous=set()
    for panel,depths in DEPTHS.items():
        for d in depths:
            cards=block(panel,d)
            account={pin(r[0])for r in cards}
            assert len(account)==48 and not account&previous
            previous.update(account)
            assert all(max(len(w.w.WORD.findall(s))for s in (*r[1],*r[3:]))<=52 for r in cards)
    return pin([w.manifest(),*[block("distant",d)for d in w.CHALLENGE]])


def label(line,action):
    if action<2:return -1
    words=w.w.WORD.findall(line.lower())
    options={t[action-2]for t in PAIR}
    j,=[h for h,q in enumerate(words)if q in options]
    return j


def check():
    print(manifest())
    for i in (1,2,3):
        practice=[w.study(i,t)for t in range(w.COUNT)]
        labels=[[label(line,act)for _,_,_,probes in packet for line,act,_ in probes]for packet in practice]
        assert len(labels)==128 and all(len(v)==32 for v in labels)
        print(i,pin(practice),pin(labels))


if __name__=="__main__":check()
