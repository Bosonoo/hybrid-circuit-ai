"""COUNTERPHRASE. Build the intended pictures, never a decision."""
from carrytone_cases import CHOICES,ITEMS
LEADS=("","Hi. ","Well. ")
SIDES=("This is about the {}.","I am talking about that little {}.")


def cards():
    for lead,line in enumerate(LEADS):
        for j,pair in enumerate(CHOICES):
            for n,item in enumerate(ITEMS):
                for span,shape in enumerate(SIDES):
                    side=shape.format(item)
                    for y,action in enumerate(pair):
                        yield lead,j,n,span,0,y,line+action+" "+side
                        yield lead,j,n,span,1,y,line+side+" "+action
            for y,action in enumerate(pair):
                yield lead,j,-1,-1,2,y,line+pair[1-y]+" I changed my mind. "+action


def check():
    rows=list(cards())
    assert len(rows)==len(set(x[-1]for x in rows))==3*(8*4*2*4+8*2)
    assert max(len(r[-1])for r in rows)<=64
    return rows
