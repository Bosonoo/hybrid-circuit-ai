"""Publish only anonymous comparisons from counterfactuals on the same saved states."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import teacup_counts as c
from teacup_mask import gather,ARMS,ROLES,pin,verified
from loom_counts import rows
from teatime_marks import RATINGS as INITIAL
from teacup_marks import RATINGS
from report import output


def export(h,i):
    proof,books,labs,known,ref,ranks,source=gather(h,i)
    one,orig=INITIAL[i]
    two,new=RATINGS[i]
    earlier,bits=orig.split(),new.split()
    assert one==ref and two==source and len(known)==len(earlier)and len(bits)==len(ranks)
    assert set(earlier+bits)<={"00","01","10","11"}
    pos=dict(known)
    pos.update({k:n+len(earlier)for k,n in ranks.items()})
    reports=earlier+bits
    lines,logs=[],[]
    for j,(x,y) in books.items():
        logs.append(dict(seed=i,j=j,exam=x["digest"],repeat=y["digest"],
                         ms=round(x["seconds"]*1000),again=round(y["seconds"]*1000)))
        for k,row in enumerate(x["proof"]["replies"]):
            base=row["direct"]
            for a in ARMS:
                z=row[a]
                r=z["reply"]
                key=labs[a,j,k]
                rank=pos.get(key,0)
                natural,useful=map(int,reports[rank-1]if rank else"00")
                head=z["ids"][0]
                unmasked=z["raw"][0]
                line=dict(seed=i,arm=a,j=j,k=k,role=ROLES[k],cue=z["query"],before=z["before"]or"none",
                          state=r["state"],reply=pin(z),answer=pin(r["text"]),raw=int(unmasked!=3),sent=int(head!=3),
                          ended=int(r["ended"]),bad=r["attempts"],pieces=r["pieces"],words=r["length"],
                          decision=z["order"],drive=pin(z["prob"]),card=key,rank=rank,natural=natural,useful=useful,
                          pre=pin(z["base"][0]),head=pin(head),unmasked=pin(unmasked),
                          same_head=int(head==base["ids"][0]),same_text=int(r["text"]==base["reply"]["text"]),
                          first_hit=int(head in proof["marks"][j//2])if k==1 else -1)
                line["ok"]=c.outcome(line)
                lines.append(line)
    d=h/"v2teacup30"/str(i)
    m=dict(seed=i,deck=proof["config"]["deck"],pack=proof["config"]["pack"],config=pin(proof["config"]),
           series=pin(proof["items"]),exam=verified(d/"exam.json")["digest"],repeat=verified(d/"repeat.json")["digest"],
           cards=len(bits),source=source,marks=pin(bits),original=len(earlier),old=ref,logs=pin(logs),lines=pin(lines))
    return dict(models=[m],logs=logs,lines=lines)


def report(h):
    data={k:[]for k in c.RAW}
    for i in sorted(RATINGS):
        for k,v in export(h,i).items():data[k].extend(v)
    data.update(c.total(**data))
    for k,v in data.items():
        for j in range(0,len(v),512):output(f"teacup_{k}_{j//512+1:03d}.csv",v[j:j+512])
        assert list(rows(k,c.STUDY))==v
    c.verify()


if __name__=="__main__":report(Path(sys.argv[1]))
