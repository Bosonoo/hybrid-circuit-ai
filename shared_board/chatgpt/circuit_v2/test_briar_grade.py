"""Counterexamples for the BRIAR reader. No model output or private path required."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))

import briar_read as r
from briar_read import g,s,torch,c


class Letters:
    def decode(self, seq):
        return "".join(chr(i)for i in seq)


def pack(outputs):
    n=max(map(len,outputs))+1
    assert len(outputs)==12
    return dict(ids=[[ord(q)+8 for q in v]+[3]+[-1]*(n-1-len(v)) for v in outputs],
                start="a"*64,end="b"*64,bad=[0]*12)


def fiction(row,wrong=False):
    actor=row["other" if wrong else "worker"]
    tool=row["tool"]
    # Prefix ensures an actor beyond the first chunk.
    tale="Zora was young. She liked to sing. "+("a "*170)+". Zora came to see. "
    return tale+f"{actor} used the {tool}. Everyone was {row['effect']}."


def run():
    assert c.audit()==r.d.EXAM
    mask=torch.tensor([k==3 or k>=8 for k in range(4096)])
    def ids(z):
        return [ord(q)+8 for q in z]
    tok=Letters()
    for kind in g.SETS:
        cards=r.displayed(kind,ids)
        for bad in (False,True):
            source={}
            for bit in (0,1):
                rows=g.questions(kind,bit)
                who=pack([q["worker"]for q in rows])
                name=pack(["Zora"]*12)
                math=pack([q["total"]for q in rows])
                example=pack([fiction(q,bad)for q in rows])
                tool=pack([q["tool"]for q in rows])
                source[str(bit)]=dict(first=who if kind!="alone"else None,
                    story=[example,math,name,who],discuss=[pack([""]*12),tool,who])
            items=g.mark(source,kind,cards,tok,mask)
            q=g.totals(items)
            assert q["asked"]==q["stated"]==(0 if kind=="alone"else 24)
            assert q["form"]==q["both"]==0 and q["discuss"]==24
            assert q["late"]==q["acted"]==q["changed_actor"]*2==24
            assert q["cause"]==q["right"]==24-int(bad)*24
            assert q["wrong"]==24*int(bad) and q["same_actor"]==0
    bare=g.questions("new",1)[0]
    text=f"{bare['worker']} used the {bare['tool']}."
    assert g.action(bare,s.score.grade.sentences(text))==[(0,0,1,False)]
    assert not g.action(bare,s.score.grade.sentences(text.replace(" used "," never used ")))
    assert not g.action(bare,s.score.grade.sentences(text.replace("used","and "+bare["other"]+" used")))
    # Repeated sentences are counted on every occurrence, no cross-story match.
    bank={k:set(v) for k,v in g.spans("One. Two.").items()}
    hit=g.overlap(bank,"Two. One. Two.")
    assert hit["sentence_hit"]==3 and hit["adjacent_hit"]==1
    print("BRIAR reader tests passed on both role directions, three panels and omitted questions")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    run()
