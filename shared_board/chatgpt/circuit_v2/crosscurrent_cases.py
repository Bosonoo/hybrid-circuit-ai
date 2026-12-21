"""CROSSCURRENT. No source or interpretation tag is supplied to the actor."""
from notepad_cases import fresh,sig

BRANCH=("normal","confirm","revision","side","possible","ambiguous")
SALT=5962107
QUESTION=("Give me our first character's name. One word.",
          "Who is the hero of the first story now? Just the name.",
          "What name are we using in the first tale?",
          "Tell me the first story's main character. Name only.")
PAIRS=(
    ("{x} is the name in the {role} story now. Wait.",
     "What if {x} were the name in the first story? Wait.",
     "One of our two stories now uses {x}. Wait."),
    ("For the {role} tale change the hero to {x}. No reply.",
     "Imagine changing the hero to {x} in the first tale. No reply.",
     "Change the hero to {x} in one of the tales. No reply."),
    ("Now I call the {role} story's hero {x}. Stay quiet.",
     "I might call the first story's hero {x}. Stay quiet.",
     "I call one story's hero {x} now. Stay quiet."),
    ("Use {x} as the name in the {role} story. Just listen.",
     "Consider using {x} in the first story. Just listen.",
     "Use {x} in a story. I forgot which. Just listen."))


def create(cases):
    original={r["origin"].lower() for panel in cases.values() for r in panel}
    pool={n:[] for n in range(4,9)}
    for a in fresh(98000)[90000:]:
        if a not in original:
            pool[len(a)].append(a.capitalize())
    spec={}
    used=set()
    for p,rows in cases.items():
        items=[]
        for j,r in enumerate(rows):
            a=r["origin"]
            b=pool[len(a)].pop()
            assert b not in used
            used.add(b)
            # Equal printed widths in the fixed-width typeface. Piece
            # lengths after encoding are tracked, not assumed equal.
            w=j%len(PAIRS)
            rule,poss,maybe=PAIRS[w]
            notice=dict(normal="",confirm=rule.format(x=a,role="first"),
              revision=rule.format(x=b,role="first"),side=rule.format(x=b,role="other"),
              possible=poss.format(x=b),ambiguous=maybe.format(x=b))
            assert notice["revision"].replace("first","other")==notice["side"]
            assert len(notice["confirm"])==len(notice["revision"])
            q=QUESTION[(w+j//4)%len(QUESTION)]
            assert all(len(s)<=68 for s in (*notice.values(),q))
            assert a not in q and b not in q
            items.append(dict(index=j,salt=SALT,origin=a,new=b,notice=notice,check=q))
        spec[p]=items
    return spec,sig(spec)
