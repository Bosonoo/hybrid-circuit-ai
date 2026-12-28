"""Masked review audit. Compare exact matches to the fixed 36 BROCADE situations."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from guestbook_reader import verified,render,restore,pin
from guestbook_review import read,totals,rows,ARMS,PANELS,SETS

# Numbers refer to distinct period-space segments in masked encounter order.
# Only abbreviate a recognised edge. The rest remains literal, including errors.
FIRST={1:"M",7:"S",19:"H",23:"A",28:"E",33:"P",62:"D",67:"L",93:"G",239:"T"}
LAST={6:"s",11:"t",15:"d",27:"n",40:"l",56:"w",61:"k",66:"h"}


def grouped(data):
    import re
    words,key=render(data)
    assert restore(words,key)==data
    assert pin([words,key])=="a44498602583df9746db4bea61f81c97c71bc5eaba34695fddd64b905e70616f"
    parts=[""]
    blocks={}
    for i,(tool,line)in enumerate(words,1):
        seq=[]
        for chunk in filter(bool,re.split(r"(?<=\. )",line)):
            if chunk not in parts:parts.append(chunk)
            seq.append(parts.index(chunk))
        intro=seq.pop(0)if seq[0]in FIRST else 0
        end=seq.pop()if seq and seq[-1]in LAST else 0
        has=seq.pop(0)if seq and parts[seq[0]]=="@ had the "+tool+". "else 0
        body="".join(parts[k]for k in seq)
        assert parts[intro]+parts[has]+body+parts[end]==line
        abbr=FIRST.get(intro,"-")+("+"if has else"")+LAST.get(end,"-")
        entries=blocks.setdefault((tool,body),[])
        entries.extend((j,abbr,n,p)for j,tag,n,p in key if tag==i)
    assert (len(parts),len(blocks),len(words),len(key))==(406,312,809,1085)
    assert sorted(j for v in blocks.values()for j,*_ in v)==list(range(1,1086))
    return parts,blocks


def matches(data,display=False):
    from recoat_mask import overlaps,REFERENCE
    fingerprint,marks=read()
    assert pin(data)==fingerprint and len(marks)==len(data)
    parts,blocks=grouped(data)
    if display:print({v:parts[k]for k,v in {**FIRST,**LAST}.items()})
    mapping={}
    for group,((tool,body),entries)in enumerate(blocks.items(),1):
        if display:print(group,tool,body,*(f"{j}{x} {n}/{p}"for j,x,n,p in entries))
        for j,x,n,p in entries:mapping[j]=(group,x)
    out=[]
    for j,(card,grade)in enumerate(zip(data,marks,strict=True),1):
        overlap=overlaps(card["story"],card["facts"][1],0,REFERENCE)
        out.append(dict(blind=j,shape=mapping[j][0],edges=mapping[j][1],
                     digest=pin(card),decision=pin(grade),**overlap))
    return out


def tally(pattern):
    fingerprint,marks=read()
    assert len(pattern)==len(marks)==1085
    assert [r["blind"]for r in pattern]==list(range(1,1086))
    assert all(v["decision"]==pin(z)for v,z in zip(pattern,marks,strict=True))
    reviews=totals()
    assert all(v==list(rows(k,"guestbookread"))for k,v in reviews.items())
    kept={(v["seed"],v["arm"],v["dataset"],v["panel"],v["j"]):v for v in reviews["items"]}
    assert len(kept)==len(reviews["items"])
    panels=[]
    for i in (1,2,3):
        for a in ARMS:
            for p in PANELS:
                successes=pairs=groups=copied=same=0
                bodies=set()
                for d in SETS:
                    trials=[kept.get((i,a,d,p,j))for j in range(48)]
                    x=[z["complete"]if z else 0 for z in trials]
                    pairs+=sum(x[j]*x[j^2]for j in range(48)if j%4<2)
                    groups+=sum(all(x[j:j+4])for j in range(0,48,4))
                    for z in trials:
                        if z and z["complete"]:
                            r=pattern[z["blind"]-1]
                            successes+=1
                            copied+=r["complete_lesson"]
                            same+=r["both"]
                            bodies.add(r["shape"])
                assert successes==sum(r["complete"]for r in reviews["summary"]
                    if (r["seed"],r["arm"],r["panel"])==(i,a,p))
                panels.append(dict(seed=i,arm=a,panel=p,n=192,successes=successes,pairs=pairs,groups=groups,
                                   shapes=len(bodies),both=same,lesson=copied,outside=successes-same))
    return panels


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if len(sys.argv)>1:
        data=verified(Path(sys.argv[1]))
        out=matches(data,"--view"in sys.argv)
        if "--view"in sys.argv:sys.exit(0)
        from report import output
        for j in range(0,len(out),256):
            output(f"guestbookpattern_cases_{j//256+1:03d}.csv",out[j:j+256])
        output("guestbookpattern_review_001.csv",tally(out))
        assert out==list(rows("cases","guestbookpattern"))
    result=tally(list(rows("cases","guestbookpattern")))
    assert result==list(rows("review","guestbookpattern"))
    for v in result:
        if v["arm"]=="settle":print(*v.values())
