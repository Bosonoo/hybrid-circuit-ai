"""FOOTLIGHTS. Pairs in which only the quotation marks change."""
from pathlib import Path
import sys,random
sys.path.insert(0,str(Path(__file__).resolve().parent))
from batonr_cases import SUBJECTS,word,mark,pin,code
MARKS=(('"','"'),("'","'"),("\u201c","\u201d"))
VERBS=("Write about ","Please choose ","Take ","Tell me about ","Use ","Write a story about ")
HEAD=(("Follow just the line outside quotes","Follow just the line in quotes"),
      ("The plain line is my choice","The quoted line is my choice"),
      ("Use the unquoted sentence only","Use the quoted sentence only"),
      ("Ignore the part in quotation marks","Use the part in quotation marks"))
PANELS=("lines","period","after")


def message(panel,head,left,right,target,marked,boundary):
    assert left!=right and target in (0,1)and marked in (0,1)
    code=target^marked
    chunks=[s+("%"if k==target else "#")+"."for k,s in enumerate((left[0],right[0]))]
    chunks[marked]=boundary[0]+chunks[marked]+boundary[1]
    start=head[code]+("."if panel=="period"else "")+"\n"if panel!="after"else ""
    end="\n"+head[code]+"."if panel=="after"else ""
    nouns=(left[1],right[1])
    return mark(start,"\n".join(chunks),nouns[target],nouns[target^1],end)


def deck():
    rng=random.Random(26594)
    cases=[]
    for j in range(48):
        x,y=rng.sample(SUBJECTS,2)if j%2==0 else ["pei"+code(t,True)[2:]for t in rng.sample(range(216),2)]
        v,w=rng.sample(VERBS,2)
        for name in PANELS:
            for k in (0,1):
                # k=0 requests unquoted. k=1 requests quoted.
                a=[]
                for z in (0,1):
                    line,sites,r=message(name,HEAD[(j//3)%4],(v,x),(w,y),k^z,z,MARKS[j%3])
                    a.append(dict(panel=name,j=j,part=2*k+z,line=line,sites=sites,rival=r))
                    assert 1<=len(word.findall(line))<=52
                assert a[0]["sites"]==a[1]["rival"]and a[0]["rival"]==a[1]["sites"]
                assert word.findall(a[0]["line"])==word.findall(a[1]["line"])
                cases.extend(a)
    assert len(cases)==len({r["line"]for r in cases})==576
    return cases


def contact(strings,width):
    # Only the raw characters adjacent to the current word and its terminal.
    # No parsing of the speaker, position in quotes, polarity or requested name.
    def flags(text):
        values=[]
        for w in word.finditer(text):
            a,b=w.span()
            before=text[a-1:a]if a else ""
            k=b+int(text[b:b+1]in (".",",","?","!"))
            after=text[k:k+1]
            values.append((int(before in {v[0]for v in MARKS}),
                           int(after in {v[1]for v in MARKS})))
        assert len(values)<=width
        return values+[(0,0)]*(width-len(values))
    return [flags(t)for t in strings]


if __name__=="__main__":
    data=deck()
    print(pin(data),len(data),flush=True)
