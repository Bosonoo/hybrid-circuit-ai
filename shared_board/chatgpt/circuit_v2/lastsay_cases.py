"""Reserved expressions, examined only after fitting."""
from collections import Counter
import keepword_cases as prior
import damper_cases as old
import keybrake_cases as original
from carrytone_cases import CONTACT
from lastsay_cell import terms

ACT=(("pause","resume"),("quit","continue"),("stop typing","keep typing"),
     ("stop","go on"),("cancel","finish"),("wait","go ahead"))
FORM=("I meant {a}, not {b}.","I take back '{b}'. Please {a}.",
      "Please {a}. My note said '{b}'.","It said '{b}'. I want you to {a}.")
LEAD=("","Hey. ","All right. ","A moment. ")


def tests():
    rows=[]
    for part,j,n,y,line in old.exam():
        rows.append(("prior",part,j*8+n,0,y,line))
    for lead,j,n,style,y,line in prior.cases():
        rows.append(("position",prior.WAYS[style],(lead*8+j)*2+n,style,y,line))
    for block,deck in (("further",CONTACT[2:]),("reverse",original.NOTICES)):
        for j,pair in enumerate(deck):
            for y,line in enumerate(pair):
                rows.append((block,block,j,0,y,line))
    for k,pair in enumerate(ACT):
        for j,frame in enumerate(FORM):
            for a,lead in enumerate(LEAD):
                for y in (0,1):
                    s=lead+frame.format(a=pair[y],b=pair[1-y])
                    rows.append(("new",str(j),4*k+a,j,y,s))
                assert Counter(terms(rows[-2][-1]))==Counter(terms(rows[-1][-1]))
    assert max(len(r[-1])for r in rows)<=64
    assert len(rows)==860 and len(set(r[-1]for r in rows))==len(rows)
    return rows
