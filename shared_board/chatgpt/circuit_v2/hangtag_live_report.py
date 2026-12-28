"""HANGTAGLIVE. Only free output tapes and command preferences enter the public graded rows."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import hangtag_live as live
import hangtag_live_counts as audit
from switchplate_live_report import pin,read,sha,Lexicon,annotate,output,deck,LIMIT,contact
from ballotbox_live_report import challenge
from sparekey_live_report import command
from brocade_report import answer
from foundry_grade import judge
from ballotbox_live import IDS,prompt
from loom_counts import rows


def full(i,key,z,lex):
    previous=[v for v in challenge(i,key,z,lex)if v["phase"]=="after"]
    post=z["scope"][1]
    for v in previous:
        idx=v["j"];j=IDS[idx];kind=v["target"]
        u,s,k=[v[n]for n in ("wording","test","order")]
        part=post["trials"][f"{u}{s}{k}"]
        line,y=prompt(j,u,s,k)
        assert kind==y
        get=lambda frame:answer(frame,idx,lex,LIMIT)
        response=part["output"]
        panel=("act","quiet","ask")[y]
        origin=deck()[j]
        z0=(*origin[:-1],{panel:(line,)})
        a=get(response)
        record=judge(a,get(part["later"]),[get(post["opening"])],z0,panel)
        taps=contact(lex,response["lexical"][idx],origin[6][0],record)
        yield dict(arm=key,**{q:v[q]for q in audit.KEYS},
             contact=taps["tool_contact"],person=taps["holder_contact"],place=taps["site_contact"],
             internal=taps["internal"],opened=int(response["read"][idx]>0),held=int(response["hold"][idx]>0),
             current=round(response["read"][idx]*1.e6),short=int(bool(a[0].strip())and len(a[0].split())==1),
             **{q:record[q]for q in ("need","use","effect","finish","matching","words")})


def collect(h):
    assert live.ALL==audit.ARMS
    table={k:[]for k in audit.FIELDS}
    for i in (1,2,3):
        if not all((live.place(h,i,a)/"repeat.json").exists()for a in live.ALL):continue
        ref=live.reference(h,i,live.ALL[0])
        lex=Lexicon(h,i)
        for a in live.ALL:
            d=live.place(h,i,a)
            x,y=(read(d/f"{m}.json")for m in ("exam","repeat"))
            z=x["proof"]
            assert x["stamp"]==y["stamp"]==pin(z)and z==y["proof"]and z["code"]==live.code()
            assert z["scope"][0]==ref["scope"][1]and z["model"]["control"]==pin(ref)
            assert (z["seed"],z["arm"])==(i,a) and z["model"]["model"]!=ref["model"]["model"]
            data=dict(orders=list(full(i,a,z,lex)),items=list(command(i,a,z,lex,ref)),
                      prior=list(annotate(z["earlier"],i,a,lex,LIMIT)))
            for k,v in data.items():table[k].extend(v)
            table["runs"].append(dict(seed=i,arm=a,**z["model"],scripts=pin(z["code"]),
                steps=z["steps"],exam=x["stamp"],repeat=sha(d/"repeat.json"),
                exam_ms=round(1000*x["seconds"]),repeat_ms=round(1000*y["seconds"]),
                temp=max(x["temp"],y["temp"]),peak=max(x["peak"],y["peak"]),
                **{k:pin(v)for k,v in data.items()}))
    table.update(audit.total(**table))
    for k,vs in table.items():
        for j in range(0,len(vs),576):output(f"hangtaglive_{k}_{j//576+1:03d}.csv",vs[j:j+576])
    audit.verify()


if __name__=="__main__":collect(Path(sys.argv[1]))
