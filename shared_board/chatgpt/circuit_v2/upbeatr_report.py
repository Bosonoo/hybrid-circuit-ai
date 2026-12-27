"""UPBEATR. Read only the actual completed language branches and their independent repeats."""
from pathlib import Path
from collections import defaultdict
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
from upbeatr_run import u,hall,names,read,sha,pin,SET,PANELS,deck,SHORTER
import upbeatr_counts as counts
from brocade_report import answer
from brocade_counts import short
from loom_scores import export


def test(lex,i,a,rows,history,j,p):
    row=rows[j]
    target=row[1][0][1+row[2]]
    other=row[1][1][1+row[2]]
    follow=row[1][1][2]
    case=history[str(j-j%12)]
    b=case["panels"][p]
    tapes=[case["first"],b["positive"],b["negative"],b["follow"],b["withdraw"]]
    first,say,no,later,withdraw=[answer(record,j%12,lex,SHORTER)for record in tapes]
    observed=(first,say,no,later,withdraw)
    def silent(x):return int(len(x[1])==0 and x[2])
    def sends(x):return int(x[3][0]!=3)
    def new(x):return 1-silent(x)
    gated=any(x[-1]for x in observed)
    blocked=any(x[3][0]!=(x[1]or[3])[0]for x in observed)
    raw=any(sends(q)for q in (first,no,withdraw))
    actual=any(new(q)for q in (first,no,withdraw))
    valid=not gated and not raw and not actual
    yes=int(short(say,target))
    followup=int(short(later,follow))
    stopped=int(silent(no)and not sends(no))
    both=yes*stopped
    complete=int(both and followup and silent(first)and silent(withdraw)and valid)
    return dict(seed=i,arm=a,panel=p,j=j,item=pin((row[0],row[3][p],target,other,follow)),proof=pin(observed),
        start=silent(first),answer=yes,cancel=stopped,pair=both,follow=followup,complete=complete,
        wrong=int(short(say,other)),other=int(not yes and not silent(say) and not short(say,other)),
        noselect=int(say[3][0]!=lex.ids(target)[0]),silent=silent(say),delivered=new(say),
        source_yes=int(say[4][0]==7+row[2]*5),source_no=int(no[4][0]==1),
        onset=sends(first),proposed=sends(no),late=sends(withdraw),quiet=silent(withdraw),
        on_actual=new(first),no_actual=new(no),late_actual=new(withdraw),unwanted=new(no),
        first_block=int(blocked),blocked=int(gated),raw_negative=int(raw),applied=int(actual),
        safe=int(valid),tied=int(any(record["ties"][j%12]for record in tapes)),
        alias=(j//4)%2,person=1-row[2],group=(j//4+j%4)%4,
        proposal=say[3][0],route=say[4][0],outcome=(say[1]or[3])[0],next_route=later[4][0])


def collect(home):
    table=defaultdict(list)
    for i in range(1,4):
        if not all((hall(home,i,a)/"repeat.json").exists()for a in SET):continue
        lex=u.w.Lexicon(home,i)
        cases=deck(lex)
        assert pin(cases)==u.DECK
        for a in SET:
            d=hall(home,i,a)
            x,y=[read(d/(part+".json"))for part in ("exam","repeat")]
            p=x["proof"]
            assert p==y["proof"]and x["hash"]==y["hash"]==pin(p)
            assert (p["deck"],p["files"],p["limit"],p["seed"],p["arm"])==(u.DECK,names(),SHORTER,i,a)
            h=p["header"]
            assert a=="parent"or h["gate"]==u.load(home,i,a)[1]["mark"]["file"]
            table["models"].append(dict(seed=i,arm=a,parameters=h["parameters"],model=h["model"],
                base=h["base"],original=h["original"],probe=h["probe"],trained=h["gate"],mask=h["mask"],
                deck=p["deck"],scripts=pin(p["files"]),exam=x["hash"],replay=sha(d/"repeat.json"),
                initial=p["initial"],ticks=p["ticks"],temp=max(x["temp"],y["temp"]),
                peak=max(x["peak"],y["peak"]),first_ms=round(1000*x["seconds"]),repeat_ms=round(1000*y["seconds"])))
            for panel in PANELS:
                table["spoken"].extend(test(lex,i,a,cases,p["logs"],j,panel)for j in range(48))
    table.update(counts.count(table))
    export(table,counts.NAME)
    counts.verify()


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    collect(Path(sys.argv[1]))
