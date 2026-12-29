"""WORKSHEET. Matched transfer into fresh conversations, prior turns and story visits."""
from pathlib import Path
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import worksheet_prior_counts as c
from worksheet_prior_mask import gather,ARMS,indices,pin,setup
from worksheet_prior_marks import RATINGS
from openhouse_report import trace,old_visit
from report import output


def mapped(marks,old,files):
    scores=[dict(v)for v in old]
    index=[{q:n for n,q in enumerate(sorted(g),1)}for g in old]
    for k,count in enumerate((2,5)):
        reference,grades=marks[k]
        rank,digest=files[k]
        bits=grades.split()
        assert digest==reference and len(rank)==len(bits)
        for key,pos in rank.items():
            assert key not in old[k]
            val=bits[pos-1]
            assert set(val)<={"0","1"}and len(val)==count
            scores[k][key]=val
            index[k][key]=pos+len(old[k])
    return scores,index


def collect(h,i,spec):
    many,*marks=spec
    authors,books,tags,old,files=gather(h,i,many)
    score,index=mapped(marks,old,files)
    for a in ARMS[:many]:
        data={k:[]for k in c.RAW}
        for p in c.PANELS:
            for n in indices(p):
                v,g=trace(i,a,p,n,*books[a,p,n],score[0],index[0],tags)
                data["visits"].append(v)
                data["lines"].extend(g)
        for n in indices("desk"):
            v,g=old_visit(i,a,n,*books[a,"desk",n],score[1],index[1],tags)
            data["original"].append(v)
            data["speech"].extend(g)
        cfg=authors[a]
        data["runs"].append(dict(seed=i,arm=a,author=cfg["model"],fit=cfg["fit"],training=cfg["training"],
                check=pin(cfg),source=files[0][1],blind=files[1][1],marks=pin(marks),
                **{k:pin(data[k])for k in c.RAW[1:]}))
        yield data


def report(h):
    data={k:[]for k in c.RAW}
    for i,spec in sorted(RATINGS.items()):
        for block in collect(h,i,spec):
            for k,v in block.items():data[k].extend(v)
    assert data["runs"]
    data.update(c.aggregate(**data))
    for k,v in data.items():
        for j in range(0,len(v),480):output(f"worksheetprior_{k}_{j//480+1:03d}.csv",v[j:j+480])
        assert list(c.rows(k,c.STUDY))==v,k
    c.verify()


if __name__=="__main__":
    setup()
    report(Path(sys.argv[1]))
