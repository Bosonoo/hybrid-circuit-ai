"""MARKETDAY. Export scored histories without the prompt or free text."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import marketday_run as run
import marketday_counts as checks
import marketday_grade as grade
from switchplate_live_report import Lexicon,contact,read,sha,output
from brocade_report import answer
from marketday_run import pin,LIMIT,DECK,ARMS,WORLDS,TURNS,deck


def records(lex,i,a,z):
    for w in WORLDS:
        for j,u in enumerate(deck()[w]):
            idx=j%12
            chunk=j-idx
            block=z["data"][w+str(chunk)]
            def get(v):return answer(v,idx,lex,LIMIT)
            origin=get(block["opening"])
            turn=block["turns"]
            for k in TURNS:
                source=turn[k]if k in ("ask","direct")else turn["ask"]["branches"][k]
                assert source["message"]==pin([v[9][k]for v in deck()[w][chunk:chunk+12]])
                reply,later,earlier=grade.part(block,k)
                item=grade.evaluate(get(reply),get(later),origin,None if earlier is None else get(earlier),u,k)
                taps=contact(lex,reply["lexical"][idx],u[7][0],{**item,"correct":item["answer"]})
                yield dict(seed=i,arm=a,world=w,j=j,stage=k,role=reply["choice"][idx],
                     site0=reply["routes"][idx][0],opened=int(reply["read"][idx]>0),held=int(reply["hold"][idx]>0),
                     internal=taps["internal"],word=taps["tool_contact"],person=taps["holder_contact"],
                     location=taps["site_contact"],**item)


def report(h):
    assert checks.ARMS==ARMS
    table=dict(runs=[],items=[])
    for i in (1,2,3):
        if not all((run.place(h,i,a)/"repeat.json").is_file()for a in ARMS):continue
        lex=Lexicon(h,i)
        for a in ARMS:
            d=run.place(h,i,a)
            x,y=(read(d/f"{p}.json")for p in ("exam","repeat"))
            z=x["proof"];cfg=z["cfg"]
            assert x["stamp"]==y["stamp"]==pin(z)and z==y["proof"]and cfg["code"]==run.code()
            assert cfg["arm"]==a and cfg["seed"]==i and cfg["limit"]==LIMIT and cfg["deck"]==DECK
            cases=list(records(lex,i,a,z))
            table["items"].extend(cases)
            table["runs"].append(dict(seed=i,arm=a,model=cfg["model"],reader=cfg["reader"],base=cfg["ref"],
                    linked=cfg["link"],bias=cfg["extra"],steps=z["ticks"],deck=cfg["deck"],code=pin(cfg["code"]),
                    items=pin(cases),exam=x["stamp"],repeat=sha(d/"repeat.json"),peak=max(x["peak"],y["peak"]),
                    temp=max(x["temp"],y["temp"]),exam_ms=round(x["seconds"]*1000),repeat_ms=round(y["seconds"]*1000)))
    table.update(checks.total(**table))
    for k,v in table.items():
        for j in range(0,len(v),576):output(f"marketday_{k}_{j//576+1:03d}.csv",v[j:j+576])
    checks.verify()


if __name__=="__main__":report(Path(sys.argv[1]))
