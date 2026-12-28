"""CLOSEWORD. All original account, order, bridge and goal assignments."""
from pathlib import Path
import sys,functools
sys.path.insert(0,str(Path(__file__).resolve().parent))
from vignette_cases import c,exam,pin,deck as prior

BRIDGES={"then":" My final decision is this.","then_comma":" My final decision is this,",
         "finally":" Finally,","finally_dot":" Finally.","now":" Now,","now_dot":" Now.",
         "short":"","end":" In the end,"}
PANEL=("same","switch","quiet")
CUTS=("normal","no_send","no_decay","neither","punct")
LEADS=("original","small")
SURFACES=("before","current")


@functools.lru_cache(None)
def deck():
    lookup={}
    for k,(p,j,s,yes,no)in enumerate(exam()):
        if p in ("after",*PANEL):lookup.setdefault((j,p),[]).append((k,s,yes,no))
    data=[]
    for idx,acc,_,_,_,cards in prior():
        for side in range(4):
            for lead in LEADS:
                k,p,a,b=lookup[idx,"after"][side]
                source=cards["after"][side]
                assert source[1:3]==(a,b)
                start=p if lead=="original"else source[0]
                data.append((idx,side,lead,"after","first",k,start,"","",a,b))
                for panel in PANEL:
                    ref,line,u,v=lookup[idx,panel][side]
                    assert cards[panel][side][1:3]==(u,v)
                    ending=line.removeprefix(p+BRIDGES["then"])
                    assert line!=ending and ending.startswith(" ")
                    for key,join in BRIDGES.items():
                        whole=start+join+ending
                        if lead=="original"and key=="then":assert whole==line
                        if lead=="small"and key=="finally":assert whole==cards[panel][side][0]
                        data.append((idx,side,lead,panel,key,ref,start,join,ending,u,v))
    assert len(data)==4800
    assert sum(len(modes(d))for d in data)==9408
    return tuple(data)


def modes(d):
    return CUTS if d[4]in ("then","finally")else ("normal",)


def audit():
    allrows=deck()
    print("CLOSEWORD",len(allrows),pin(allrows))
    return pin(allrows)


if __name__=="__main__":audit()
