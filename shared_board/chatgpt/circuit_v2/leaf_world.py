"""Generate public synthetic examples for the two-page correction study."""
import torch
import atlas_test as atlas
import clause_exam as clause
import mirror_window as ui
import quill_world as q
import thread_world as w


ORIGIN=22370393
LIGHT=22450083
CASES=("next","withdraw_first","withdraw_second","withdraw_same","foreign")
TARGET=("cd","ad","cb","cb","ab")
N=48
FIRST=72
FINAL=160


def packet(row):
    text,answer=row
    return ["Q: "+text+"\nA: ",answer]


def plans():
    skip=atlas.reserved()
    skip.update(r[k] for r in atlas.names() for k in ("before","after"))
    skip.update(x for g in clause.held() for k in "abcde" for x in g[k])
    rows=[]
    for j,(role,n,words) in enumerate(w.examples(ORIGIN,(5,6),40,sorted(skip))):
        k=j//2
        if j%2!=k%2:
            continue
        other=w.ROLES[(k+2)%6]
        for i in range(8):
            values=dict(zip("abcde",words[i::8],strict=True))
            assert all(x not in skip for x in values.values())
            skip.update(values.values())
            intro=[packet(q.tell([values["a"]],role,k%2)[0]),
                   packet(q.tell([values["b"]],other,1-k%2)[0])]
            a=q.tell([values["c"]],role,1-k%2,True)[0]
            b=q.tell([values["d"]],other,k%2)[0]
            c=q.tell([values["e"]],role,k%2,True)[0]
            lines=[a[0]+" "+tail for tail in (b[0],"Cancel it. "+b[0],b[0]+" Cancel it.",
                                            c[0]+" Cancel it.",b[0])]
            cases=[]
            for label,line,outcome in zip(CASES,lines,TARGET,strict=True):
                after=[values[x] for x in outcome]
                ask=[packet(q.question([name],owner,form)[0]) for name,owner,form in
                     zip(after,(role,other),(k%2,1-k%2),strict=True)]
                allowed=[r[1] for r,word in zip((a,b),("c","d"),strict=True) if word in outcome]
                message="Q: "+line+"\nA: "
                assert 48<len(message)<96 and message.find("\n")>=48
                assert all(len(p)<48 for p,s in intro+ask)
                cases.append(dict(label=label,message=message,expect=after,ask=ask,ack=allowed))
            assert cases[0]["message"]==cases[-1]["message"]
            rows.append(dict(index=len(rows),name=role,other=other,values=values,intro=intro,cases=cases))
    assert len(rows)==N and len(set(x for r in rows for x in r["values"].values()))==N*5
    return rows


def spread(pad,messages,mode):
    # Keep the same fonts, contrast and timing on every history twin.
    # The original three-line renderer places its end mark in cell 48.
    # Replace that cell with light from the next actual input symbol.
    assert all(48<len(x)<96 for x in messages)
    colors=ui.palette(pad)
    left=ui.sheet(pad,[x[:47] for x in messages],LIGHT+2,mode,colors)
    slot=torch.tensor([pad.encode(x[47])[0] for x in messages],device=pad.device)
    raster=pad.glyphs[left.font,slot]
    frame=left.frame.clone()
    frame[:,48:64,120:128]=left.background[:,None,None]+left.gain[:,None,None]*raster
    right=ui.sheet(pad,[x[48:] for x in messages],LIGHT+3,mode,colors)
    return left._replace(frame=frame),right
