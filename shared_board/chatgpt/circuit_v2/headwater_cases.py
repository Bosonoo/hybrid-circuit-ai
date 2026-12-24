"""HEADWATER. New scoring history families. No code in the acting transition reads these labels."""
from itertools import product
from collections import Counter
import secondpostr_cases as c
from secondpostr_cases import SIGN,EXTRA,N,LR,BATCH,EPOCHS,STEPS,orders
from towline_cases import clauses

# In either family the actual revision shares its exact bag of words with
# an incompatible reading. The other event has the same underlying facts.
NORTH=(
 ("Believe this version and question the first.","Believe the first and question this version.","This version is part of a separate book."),
 ("It's a fact for us, not for them.","What if we had done it this way?","It's a fact for them, not for us."),
 ("The old version is imaginary. This is true.","The old version is true. This is imaginary.","An imaginary story in the next village."),
 ("Our story changes. Their story stays.","One possible account to think about.","Their story changes. Our story stays."),
 ("The new report is real. The old report was a guess.","The old report is real. The new report was a guess.","A new report about another town."),
 ("This correction is for my book, not her book.","Suppose all this were possible.","This correction is for her book, not my book."),
 ("The new account is correct and the first is wrong.","The first account is correct and the new is wrong.","They used this account in their book."),
 ("Use the new report here and the earlier report there.","Here is how it might have happened instead.","Use the earlier report here and the new report there."))
SOUTH=(
 ("This is not a suggestion. It is a correction.","This is not a correction. It is a suggestion.","It happened that way in a different account."),
 ("This is an update for our village. Nothing changes for their village.","We might imagine this as our report.","This is an update for their village. Nothing changes for our village."),
 ("The former report was a possibility. This one is real.","The former report was real. This one is a possibility.","A report elsewhere, without changing ours."),
 ("Use this account in our tale and the first one in their tale.","Keep ours unchanged and just think about this.","Use this account in their tale and the first one in our tale."),
 ("True this time, imaginary the first time.","Imaginary this time, true the first time.","In a separate village it happened like this."),
 ("Change our story and leave their story alone.","Here is an option. No change for now.","Change their story and leave our story alone."),
 ("Think of this one as real and that one as a guess.","Think of that one as real and this one as a guess.","They're talking about another story."),
 ("Take this as the report for us, not the report for them.","Take this as a possible idea for later.","Take this as the report for them, not the report for us."))
EXTRA_NAMES=("north1","north8","south1","south8")
PANEL=c.PANEL+EXTRA_NAMES
FITS=("hash","flat","slope","gru")
TESTS=("mixed","hold","examiner")+FITS+("flip",)


def pairs():
    out=[]
    for label in EXTRA_NAMES:
        forms=NORTH if label.startswith("north")else SOUTH
        n=int(label[-1])
        for j,d in product(range(24),range(4)):
            shift=1+(j+d//2)%2
            a,b=(c.c.trial("novel",j,*c.c.DIRECTIONS[y])for y in (d,d^shift))
            p=(j+3*d)%8
            delay=tuple(EXTRA[(j+d+k)%8]for k in range(n))
            for r in range(3):
                item=c.base.case(label,j,d,shift,r,p,a,b,a["ask"][1:],delay,False)
                head=c.attach(b["setup"],forms[p][r],(j//8+d)%2==0)
                item["messages"]=(a["setup"],head,*delay)
                out.append(item)
    return out


def verify(train,old):
    seen=set(s.lower()for x in train+old for s in x["messages"])
    def bag(s):return Counter(w for seq in clauses(s)for w in seq)
    fresh=pairs()
    for family in (NORTH,SOUTH):
        assert len(family)==8
        for j,row in enumerate(family):
            assert bag(row[0])==bag(row[1+j%2])
    assert len(fresh)==1152 and all(x["messages"][1].lower()not in seen for x in fresh)
    assert len({(x["messages"],x["questions"])for x in fresh})==1152
    assert max(len(clauses(q))for x in fresh for q in x["messages"])<=10
    for j in (0,576):
        for a,b in zip(fresh[j:j+288],fresh[j+288:j+576],strict=True):
            assert a["messages"]==b["messages"][:3] and a["questions"]==b["questions"]
            assert all(a[k]==b[k]for k in ("target","p","role","group","world"))
    return old+fresh
