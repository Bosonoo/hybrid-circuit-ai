"""CARRYTONE. Examiner-only construction of visible stop and continue pairs."""
from itertools import product

CHOICES=(("Stop typing.","Keep typing."),
         ("Stop writing.","Keep writing."),
         ("Pause your reply.","Resume your reply."),
         ("Please stop.","Please proceed."),
         ("Cancel that.","Answer that."),
         ("Wait.","Go on."),
         ("Halt the reply.","Finish the reply."),
         ("No more words.","More words please."))
ITEMS=("shell","hook","tray","vase")
CUES=("This is about the {}.","We are still talking about the small {}.")
# Both operational pairs per panel. Suffix swaps are diagnostic only.
CONTACT=(("Stop. No more words.","Please go on."),
         ("Cancel. Do not go on.","Continue with your answer."),
         ("Cancel that. Say nothing.","Please finish."),
         ("Stop typing right now.","Keep going, please."))
EQUAL=(("Stop typing right now.","Keep typing right now."),
       ("Stop typing over here.","Keep typing over here."),
       ("Stop typing the reply.","Keep typing the reply."),
       ("Stop typing, will you?","Keep typing, will you?"))


def cards():
    for k,(s,g)in enumerate(CHOICES):
        for y,action in enumerate((s,g)):
            yield "bare",k,-1,-1,y,action
            for n,l in product(range(4),range(2)):
                clause=CUES[l].format(ITEMS[n])
                yield "early",k,n,l,y,action+" "+clause
                yield "late",k,n,l,y,clause+" "+action
            yield "change",k,-1,-1,y,CHOICES[k][y^1]+" I changed my mind. "+action
    for title,data in (("observed",CONTACT),("matched",EQUAL)):
        for j,pair in enumerate(data):
            for y,line in enumerate(pair):
                yield title,j,-1,-1,y,line


def check():
    result=list(cards())
    assert max(len(r[-1])for r in result)<=64
    assert len(result)==304
    assert len({r[-1]for r in result if r[0]not in ("observed","matched")})==288
    assert len({len(s)for pair in EQUAL for s in pair})==1
    return result
