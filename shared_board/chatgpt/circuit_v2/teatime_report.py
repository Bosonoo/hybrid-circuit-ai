"""TEATIME. Publish measurements and receipts only, never the private replies."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import teatime_counts as c
from teatime_counts import ARMS,ROLES,pin,deck,rows
from teatime_mask import gather
from teatime_marks import RATINGS
from report import output


def export(h,i):
    cfg,books,marks,ranks,source=gather(h,i)
    d,parts=RATINGS[i]
    bits=parts.split()
    assert source==d and len(bits)==len(ranks)and set(bits)<=set(("00","01","10","11"))
    lines=[]
    visits=[]
    for a in ARMS:
        for j,group in enumerate(deck()):
            u,v=books[a,j]
            tag=dict(seed=i,arm=a,j=j)
            logs=[]
            for k,z in enumerate(u["proof"]["log"]):
                r=z["reply"]
                card=marks[a,j,k]
                rank=ranks.get(card,0)
                natural,useful=map(int,bits[rank-1]if rank else"00")
                line=dict(**tag,k=k,role=ROLES[k],cue=pin(group[k]),state=r["state"],before=z["before"]or"none",
                          reply=pin(z),answer=pin(r["text"]),raw=int(z["raw"][0]!=3),sent=int(z["ids"][0]!=3),
                          ended=int(r["ended"]),bad=r["attempts"],pieces=r["pieces"],words=r["length"],
                          decision=z["order"],drive=pin(z["prob"]),rate=round(z["prob"][z["order"]]*1.e6),
                          card=card,rank=rank,natural=natural,useful=useful)
                line["ok"]=c.outcome(line)
                logs.append(line)
            lines.extend(logs)
            visits.append(dict(**tag,exam=u["digest"],repeat=v["digest"],saved=u["proof"]["saved"],
                   ms=round(1000*u["seconds"]),again=round(1000*v["seconds"]),logs=pin(logs),
                   whole=int(all(z["ok"]for z in logs))))
    m=dict(seed=i,deck=cfg["deck"],pack=cfg["pack"],config=pin(cfg),cards=len(bits),
           source=source,marks=pin(bits),visits=pin(visits),lines=pin(lines))
    return dict(models=[m],visits=visits,lines=lines)


def report(h):
    data={k:[]for k in c.RAW}
    for i in sorted(RATINGS):
        for k,v in export(h,i).items():data[k].extend(v)
    data.update(c.total(**data))
    for k,v in data.items():
        for j in range(0,len(v),600):output(f"teatime_{k}_{j//600+1:03d}.csv",v[j:j+600])
        assert list(rows(k,c.STUDY))==v
    c.verify()


if __name__=="__main__":report(Path(sys.argv[1]))
