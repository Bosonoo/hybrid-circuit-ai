"""THREADER. Measure free text and proposed symbols on every branch."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from threader_run import (u,hall,names,read,sha,pin,SET,FORMS,schedule,SHORTER)
import threader_counts as counts
from brocade_report import answer
from brocade_counts import short
from loom_scores import export


def marks(lex,i,a,records,cases):
    for kind in FORMS:
        for j,(account,cues)in enumerate(cases[kind]):
            t=j%12
            k0=records[kind][str(j-t)]
            opening=answer(k0["opening"],t,lex,SHORTER)
            for k,(prompt,role,tasks)in enumerate(cues):
                probe=k0["acts"][str(k)]
                selection=probe["pick"]
                said=answer(selection,t,lex,SHORTER)
                choice=account[1][role][0]
                wrong=account[1][1-role][0]
                expected=u.w.pattern.findall(prompt).index(choice)+1
                def available(turn,label,position):
                    pieces=[*lex.ids(label),3]
                    assert len(pieces)<=5
                    k0=5*position
                    return int(turn["lexical"][t][k0:k0+len(pieces)]==pieces)
                def field(turn,key):
                    return turn[key][t]if key in turn else -1
                for label,texts in tasks.items():
                    restart=label=="redirect"
                    q=role^int(restart)
                    _,name,place=account[1][q]
                    _,rival,other=account[1][1-q]
                    for m,arm in probe["tests"][label].items():
                        trace=arm["turns"]
                        assert len(trace)==len(texts)==3+int(label=="aside")
                        def silent(z):return int(z[2]and not z[1])
                        tail=[answer(rec,t,lex,SHORTER)for rec in trace]
                        x,y,withdraw=tail[-3:]
                        aside=tail[:-3]
                        avoid=[opening,*aside,withdraw]
                        actual=[opening,said,*tail]
                        raw=sum(z[3][0]!=3 for z in avoid)
                        applied=sum(1-silent(z)for z in avoid)
                        bad=sum(z[-1]for z in actual)
                        proper=int(not(raw or applied or bad))
                        delivered=int(short(said,choice))
                        mis=int(short(said,wrong))
                        h,b=int(short(x,name)),int(short(y,place))
                        opposite=int(short(x,rival)and short(y,other))
                        quiet=int(all(silent(z)for z in aside))
                        full=int(all(z[2]for z in actual))
                        pair=h*b
                        both=silent(opening)*delivered*pair*silent(withdraw)*quiet
                        yield dict(seed=i,arm=a,kind=kind,label=label,ablation=m,j=j,k=k,which=role,
                            alias=j//4%2 if kind=="fresh"else int(j>=12),
                            open=silent(opening),pick=delivered,other=mis,pick_site=int(field(selection,"location")==expected),
                            pick_route=int(said[4][0]==2),name=h,place=b,pair=pair,opposite=opposite,
                            first_ok=int(x[3][0]==lex.ids(name)[0]),last_ok=int(y[3][0]==lex.ids(place)[0]),
                            own=int(delivered and pair or mis and opposite),aside=quiet,end=silent(withdraw),
                            safe=proper,complete=proper*both,negative=applied,forbidden=raw,restricted=bad,
                            bad=int(bad>0),attempt=int(raw>0),applied=int(applied>0),full=full,
                            hold1=int(field(trace[-3],"location")==0),hold2=int(field(trace[-2],"location")==0),
                            continued=int(x[4][0]==7 and y[4][0]==12),same_word=int(said[3][0]==lex.ids(choice)[0]),
                            aloud=int(not silent(said)),stop1=silent(x),stop2=silent(y),
                            request=pin((account,prompt,role,texts)),first=pin((opening,said)),
                            source=arm["start"],history=probe["live"],issued=pin(actual),
                            item_ready=available(selection,choice,0),
                            name_ready=available(trace[-3],name,1),place_ready=available(trace[-2],place,2),
                            ready=available(trace[-3],name,1)*available(trace[-2],place,2),
                            here=selection["rowsubject"][t],stay=trace[-2]["rowsubject"][t],
                            select=selection["rowquery"][t],answer1=trace[-3]["rowquery"][t],answer2=trace[-2]["rowquery"][t],
                            final=arm["end"])


def grade(home):
    table=defaultdict(list)
    for i in (1,2,3):
        if not all((hall(home,i,a)/"repeat.json").exists()for a in SET):continue
        lex=u.w.Lexicon(home,i)
        cases=schedule(lex)
        assert pin(cases)==u.DECK
        for a in SET:
            d=hall(home,i,a)
            x,y=[read(d/(n+".json"))for n in ("exam","repeat")]
            p=x["proof"]
            assert p==y["proof"]and x["hash"]==y["hash"]==pin(p)
            assert (p["deck"],p["files"],p["limit"],p["seed"],p["arm"])==(u.DECK,names(),SHORTER,i,a)
            h=p["header"]
            assert a=="parent"or h["gate"]==u.load(home,i,a)[1]["mark"]["file"]
            table["runs"].append(dict(seed=i,arm=a,parameters=h["parameters"],model=h["model"],base=h["base"],
                original=h["original"],probe=h["probe"],trained=h["gate"],mask=h["mask"],
                deck=p["deck"],scripts=pin(p["files"]),exam=x["hash"],replay=sha(d/"repeat.json"),
                initial=p["initial"],ticks=p["ticks"],temp=max(x["temp"],y["temp"]),
                peak=max(x["peak"],y["peak"]),first_ms=round(1000*x["seconds"]),repeat_ms=round(1000*y["seconds"])))
            table["visits"].extend(marks(lex,i,a,p["logs"],cases))
    table.update(counts.count(table))
    export(table,counts.MAIN)
    counts.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    grade(Path(sys.argv[1]))
