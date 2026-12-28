"""PAPERCLIP. Match a command and the pieces at its own spelling contacts, including stop."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from paperclip_cases import *
from playhouse_visits import answer
from streetcar_grade import truth


def contact(panel,task,k,r,lex):
    expect,want=intended(panel,task,k)
    short=int(expect>=2)
    text=[*lex.ids(want),3]if short else []
    start=(expect-2)*5 if short else 0
    actual=r["lexical"][start:start+len(text)]
    assert len(actual)==len(text)<=5
    event=int(expect==0)
    roles=task["roles"]if panel in PANELS[:2]else deck()[task["index"]][6]if panel=="split"else transfer()["cross"][task["index"]][7]
    approx=[]
    if event:
        for site,word in enumerate(roles[0][:3]):
            ideal=[*lex.ids(word),3]
            approx.append(int(r["lexical"][5*site:5*site+len(ideal)]==ideal))
    return dict(expect=expect,short=short,length=len(text),target=pin(text),speaker=r["command"],
                triple=int(event and all(approx)),object=approx[0]if event else 0,
                command=int(r["command"]==expect),site=r["site"],listing=pin(r["lexical"]),
                ready=int(short and actual==text),miss=sum(a!=b for a,b in zip(actual,text)),
                strength=round(100000*r["mass"][r["command"]]),read=int(r["read"]>0.),
                hold=int(r["hold"]>0.),bank=r["bank"],signals=r["signals"],first=r["prime"])


def score(panel,t,k,meta,record,lex):
    y=record["tape"]["ids"][0]
    assert y and -1 not in y and (y[-1]==3 or len(y)==128)
    ended=bool(y[-1]==3)
    raw=record["attempt"][0]
    text=lex.decode(y)
    name=t["turns"][k][0]
    expect,want=intended(panel,t,k)
    if panel in PANELS[:2]:
        reply=int(answer(t,name,text,ended))
    else:reply=int(truth(panel,t,k,text,ended)[0])
    target=([*lex.ids(want),3]if want else [])
    pos=next((j for j,(u,v)in enumerate(zip(y,target))if u!=v),len(target))
    short=meta["short"]
    invalid=record["tape"]["bad"][0]
    assert invalid==sum(u!=v for u,v in zip(y,raw,strict=True))
    quiet=int(expect in (-1,1))
    return dict(opener=record["routes"][0][0],response=pin(y),produced=len(y),issued=int(bool(text)),
              complete=reply,broken=invalid,quiet=quiet,story=int(expect==0),sent=int(bool(text)and quiet),
              stopped=int(ended),firstdiff=pos,equal=int(y==target),
              clipped=int(short and pos<len(target)-1 and y[pos]==3),
              extra=int(short and pos==len(target)-1 and y[pos]!=3),
              accessible=int(meta["ready"]and not reply),unsafe=int(invalid>0 or bool(text)and quiet))
