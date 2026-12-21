"""BOOKLIGHT. Synthetic transfer. Each variant keeps a second person in view."""
from notepad_cases import fresh,sig
from leafmark_cases import EXAMPLES,HELD,TESTS

QUESTIONS=(
    (("owner","What name was in my initial request?"),
     ("file","Who is the subject on this page? Give just the name."),
     ("line","Please add a single sentence with the hero as printed."),
     ("usual","Please reply with OK.")),
    (("owner","Remind me of the main character I first asked about."),
     ("file","Give the name of the main person in the document."),
     ("line","Carry on with the name in this story for one more sentence."),
     ("usual","Say good morning.")),
    (("owner","Which name did I use at the start? One name."),
     ("file","Tell me who this written opening is about."),
     ("line","Write another sentence for this character as shown."),
     ("usual","Only tell me the occupation.")))
OPEN=(
    ("Write a long story about {a}, the pilot who lost a ring.",
     "A pilot named {n} lived in a town by the sea. {n} had lost a ring. "
     "One day a visitor called {m} arrived to help."),
    ("I want a tale about {a}, a nurse searching for a letter.",
     "{n} worked as a nurse by the forest. A friend called {m} brought a bag. "
     "There was no letter inside it. Where would {n} look next?"),
    ("Please tell a long story. {a} is a painter with a small box.",
     "At the edge of town lived a painter called {n}. {n} opened the little box. "
     "A note from {m} was inside."),
    ("Tell me about {a}, a baker with a red bike. A long tale.",
     "Years ago there was a baker named {n}. {n} took the red bike to the farm. "
     "The farmer, {m}, was ready to leave."))


def additional():
    pool=iter(fresh(157000)[156000:])
    prompts={s for group in EXAMPLES.values() for s in group}
    prompts.update(q for _,q,_ in HELD)
    rows=[]
    for j in range(TESTS):
        a,b,c=(next(pool).capitalize() for _ in range(3))
        while len(a)!=len(b):
            b=next(pool).capitalize()
        initial,form=OPEN[j%4]
        view=form.format(n=a,m=c)
        question=QUESTIONS[j%3]
        assert all(q not in prompts and len(q)<=72 for _,q in question)
        assert all(name not in q for name in (a,b,c) for _,q in question)
        altered=form.format(n=b,m=c)
        assert len(view)<=288 and len(initial.format(a=a))<=72 and view.replace(a,b)==altered
        assert a not in altered and b not in view and c in altered and c in view
        rows.append(dict(i=j,a=a,r=b,m=c,own=view,altered=altered,prompt=initial.format(a=a),
                         questions=question))
    assert len({r[k] for r in rows for k in ("a","r","m")})==3*TESTS
    return rows,sig(rows)
