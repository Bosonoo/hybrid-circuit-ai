"""Recount actual event tapes using the original official surface criterion."""
from pathlib import Path
import itertools,sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from diction_counts import grade,verify,rows,available,PANELS,NAME
from patchwork_report import read,answer,t,wire,c,ctl,runner,export
from brocade_counts import short


def collect(home,i,prev):
    d=t.place(home,i,"mixed")
    exam,repeat=[read(d/(k+".json"))for k in ("exam","repeat")]
    proof=exam["proof"]
    study,=[r for r in rows("runs","patchwork")if r["seed"]==i and r["arm"]=="mixed"]
    assert proof==repeat["proof"] and wire.stamp(proof)==exam["stamp"]==repeat["stamp"]==study["exam"]
    assert study["model"]==proof["weights"] and proof["pin"]["code"]==runner.evidence()
    lex=ctl.Lexicon(home,i)
    for p in PANELS:
        for j,case in enumerate(c.exam(i,p)):
            entry=prev[i,p,j]
            assert c.pin(case)==entry["line"]
            logs=proof["panels"][p][str(j//12*12)]["arms"]["normal"]
            for m,name in enumerate(("holder","place"),1):
                record=logs[name]
                unpack=answer(record,j%12,lex,runner.LIMIT)
                out,ids,end,raw,src,bad=unpack
                sent=ids+[3]*int(end)
                word=case[2][0][m]
                correct=int(short(unpack,word))
                want=list(lex.ids(word))+[3]
                assert len(sent)==len(raw)==len(src)
                right=2+5*m
                head=src[0]
                kind=cause="ok"
                pos=idx=-1
                stop=0
                if not correct:
                    pos=next(h for h,(a,b)in enumerate(itertools.zip_longest(sent,want))if a!=b)
                    assert pos<len(sent)and pos<len(want)
                    stop=int(sent[pos]==3)
                    kind=("extra"if want[pos]==3 else "stopped"if stop else "first"if pos==0 else "later")
                    idx=src[pos]
                    cause=("usual"if idx==0 else "stopwire"if idx==1 else "other"if not right<=idx<right+5
                           else "slot"if idx!=right+pos else "blend")
                yield dict(seed=i,panel=p,side=m,j=j,length=len(want)-1,correct=correct,same=int(sent==want),
                       signal=entry[f"spelling{m}"],bad=bad,head=head,top=int(head==right),
                       pos=pos,src=idx,stop=stop,cause=cause,kind=kind,
                       earlier=entry["previous"],hash=c.pin([sent,want,raw,src]))


def main(home):
    prev=available()
    data=[row for i in (1,2,3) for row in collect(home,i,prev)]
    summary=grade(data)
    export(dict(items=data,summary=summary),NAME)
    verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    main(Path(sys.argv[1]))
