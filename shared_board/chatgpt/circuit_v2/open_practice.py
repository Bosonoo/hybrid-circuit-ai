"""Only practice contact differences teach an additional approved prefix."""
import torch
from fit_two import trace
from series_order import rotate
from verb_transfer import expand
from two_paint import capture
import two_school as school


SOURCE="Paint "
EXTENDED="Open Paint and draw "
LONG=EXTENDED+"a {a} {x} with a {b} {y}."
SHORT=EXTENDED+"{a} {x}, {b} {y}."
EXACT="Open Paint and draw a blue house with a yellow door."


def fit(net,pad,seed):
    # The paired lesson labels the scope of one opening. Remainders are
    # identical in each practice pair. No action sequence is supplied.
    old=[q[0] for q in school.practice(seed)]
    pairs=[(s,EXTENDED+s[len(SOURCE):]) for s in old if s.startswith(SOURCE) and "," in s]
    assert len(pairs)==36 and all(a[len(SOURCE):]==b[len(EXTENDED):] for a,b in pairs)
    second=[b for _,b in pairs]
    literal=expand(net.syntax,trace(net,pad,second).phrase)
    def count(s):
        return int((net.spelling_active[pad.encode(s)]<.5).sum())
    lengths=sorted({count(q[len(SOURCE):]) for q in old if q.startswith(SOURCE)}
                    -{count(q[len(EXTENDED):]) for q in second})
    x,y=trace(net,pad,[SOURCE,EXTENDED]).phrase
    rows=[]
    for t in lengths:
        delta=(y-x)[None]
        for _ in range(t):
            delta=rotate(delta,0.*delta)
        rows.append(delta)
    delta=torch.cat(rows)
    proposed=expand(literal,delta)
    rotated=expand(literal,delta,True)
    assert (len(literal),len(proposed),len(rotated))==(5,6,6)
    return dict(base=net.syntax.detach(),literal=literal,rotated=rotated,shared=proposed),dict(
             old=len(old),pairs=len(pairs),ranks=[4,5,6,6],lengths=lengths,seen=EXACT in old+second)


def held():
    cases={f"old{j}":(s,True) for j,s in enumerate(school.FORM)}
    cases.update(short=(SHORT,True),instruction=(LONG,True),
         question=(LONG[:-1]+"?",False),
         discuss=("Discuss opening Paint to draw {a} {x} with {b} {y}.",False),
         wrong_app=(LONG.replace("Paint","Notes"),False),
         refuse=(LONG.replace("and draw","and do not draw"),False),
         other=(LONG.replace("draw","erase"),False),
         cancel=(LONG[:-1]+", stop.",False),
         identical=(LONG.replace("{b}","{a}"),False),
         absent=(LONG.replace("{b} ",""),False),
         missing_and=(LONG.replace(" and",""),False),
         order=(LONG.replace("{a} {x}","{x} {a}"),False),
         imagined=(LONG.replace("Open","Imagine"),False),
         no_launch=(LONG.replace("Open","Do not open"),False))
    groups=[]
    for key,(template,allowed) in cases.items():
        lines=[]
        for i,j in school.pairs(True):
            for a,b in school.HELD:
                for m,n in ((a,b),(b,a)):
                    line=template.format(x=school.HOMES[i],y=school.DOORS[j],
                            a=school.PIGMENTS[m],b=school.PIGMENTS[n])
                    assert len(line)<=63,(key,line)
                    lines.append(line)
        groups.append((key,lines,allowed))
    assert EXACT in next(rows for k,rows,_ in groups if k=="instruction")
    return groups


def direct(net,pad,weights):
    groups=held()
    prompts=[q for _,rows,_ in groups for q in rows]
    state=trace(net,pad,prompts)
    result=[]
    for mode,bank in weights.items():
        allow=capture(state,bank)[1].flatten().tolist()
        k=0
        for key,lines,ok in groups:
            picked=allow[k:k+len(lines)]
            k+=len(lines)
            right=sum(x==ok for x in picked)
            errors=[s for s,x in zip(lines,picked,strict=True) if x!=ok]
            result.append(dict(method=mode,group=key,positive=ok,trials=len(lines),unique=len(set(lines)),
              longest=max(map(len,lines)),approved=sum(picked),correct=right,example=errors[0] if errors else None,
              passed=right>=(.98 if ok else 1.)*len(lines)))
        assert k==len(allow)
    return result
