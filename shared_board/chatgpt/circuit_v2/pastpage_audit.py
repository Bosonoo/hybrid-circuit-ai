"""PASTPAGE. Descriptive intervals for generated drafts. Count words, never export them."""
from pathlib import Path
from collections import Counter
import sys
import re
sys.path.insert(0,str(Path(__file__).resolve().parent))
from authorsdesk_cases import STARTS,chosen,clean
import report


def windows(tokens,subject,job,item):
    out=[]
    for part in ("whole",0,1,2,3):
        a,b=(0,len(tokens)) if part=="whole" else (part*len(tokens)//4,(part+1)*len(tokens)//4)
        block=tokens[a:b]
        stats={}
        for n in (2,4,8,16,32):
            count=Counter(zip(*(block[j:] for j in range(n))))
            assert sum(count.values())==max(0,len(block)+1-n)
            stats["types%d"%n]=len(count)
            stats["peak%d"%n]=max(count.values(),default=0)
        out.append(dict(part=part,start=a,end=b,n=b-a,unique=len(set(block)),job=block.count(job),
         item=block.count(item),name=block.count(subject) if subject else 0,
         requested=int(job in block and item in block),**stats))
    return out


def describe(text,j):
    full=clean(text)
    title=chosen(j,text).casefold() if j<2 else ""
    _,role,obj=STARTS[j]
    marks=[w.casefold() for w in re.findall("[a-zA-Z']+",text)]
    def span(w):
        where=[n for n,t in enumerate(full) if w and w==t]
        return (where[0],where[-1]) if where else (-1,-1)
    a,b=span(title)
    c,d=span(role)
    e,f=span(obj)
    return (dict(chars=len(text),spaces=len(text.split()),words=len(full),
            word_fields=len(marks),job_fields=marks.count(role),item_fields=marks.count(obj),
            name_first=a,name_last=b,job_first=c,job_last=d,item_first=e,item_last=f),
            windows(full,title,role,obj))


def emit():
    from pastpage_open import folder,ORDER,intro,verify_one,old,task,digest
    h=report.DATA
    def load(p):
        return report.read(p.relative_to(h))
    data=[]
    coverage=[]
    for i in (1,2,3):
        for a in task.c.ACTORS:
            root=folder(h,a,i)
            for j,d in ORDER:
                path=intro(root,j,d)
                if not path.is_file():
                    continue
                z,record=verify_one(root,digest(root/"settings.json"),old.folder(h,a,i),j,d,load)
                trusted=record["visit"] and record["text_match"] and record["actions_match"] and record["equal"]
                key=dict(actor=a,seed=i,j=j,draw=d,proof=digest(path),parity=int(trusted))
                title,pieces=describe(z["document"],j)
                coverage.append(dict(**key,**title))
                data.extend(dict(**key,**piece) for piece in pieces)
    if data:
        report.output("pastpage_written.csv",coverage)
        report.output("pastpage_quarters.csv",data)
    print("Written",len(coverage),len(data))


if __name__=="__main__":
    emit()
