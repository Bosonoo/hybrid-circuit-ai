"""SEATPLAN. Branch each unmodified TANDEM model after reading both assignments."""
from pathlib import Path
import time,sys,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import seatplan_cases as deck
import tandem_read as base
from tandem_read import setup,train,torch,pin,read,save,sha,guard,ready,fingerprint,Writer

ROOT="v2seatplan29"
WIDTH=32
DECK="39a05558399308557a93c5d2a310f0a258ce0b7052458b5bc1e85ef2c5be5ae8"


def folder(h,i,c,m):
    assert i in (1,2,3) and c in train.COURSES and m in train.FAMILIES
    p=h/ROOT/str(i)/(c+"_"+m)
    assert h.is_absolute()and p.resolve()==p and not any((a/".git").exists()for a in p.parents)
    p.mkdir(parents=True,exist_ok=True)
    return p


def config(fit):
    assert deck.audit()==DECK
    return dict(model=fit["tape"][-1]["model"],training=pin(fit["cfg"]),cases=DECK,
                course=sha(Path(deck.__file__)),source=sha(Path(__file__)),reader=sha(Path(base.__file__)),
                width=WIDTH,limit=base.LIMIT,engine=str(torch.__version__))


def batch(author,lex,keys,rev,watch):
    inputs=[deck.scenario(k)for k in keys]
    base_rows,carry=author.speak([d["start"]for d in inputs])
    sig=fingerprint(carry)
    assert all(base_rows[t]==base_rows[t^1]for t in range(len(inputs)))
    # Both assignments and mention orders remain in the same batch, regardless of path.
    data={}
    for path in deck.PATHS[::(-1 if rev else 1)]:
        later="brief"if path=="brief"else"now"
        if path in ("now","brief"):
            reply=[None]*len(inputs)
            present=carry
        else:reply,present=author.speak([d[path]for d in inputs],carry)
        check=fingerprint(present)
        questions=[d[later]for d in inputs]
        outputs,end=author.speak(questions,present)
        assert fingerprint(present)==check and fingerprint(carry)==sig
        for key,answer,initial,intro,s,q in zip(keys,outputs,base_rows,reply,inputs,questions,strict=True):
            assert initial["query"]==pin(s["start"])and answer["query"]==pin(q)
            if intro is not None:assert intro["query"]==pin(s[path])
            data[key,path]=dict(base=initial,intermediate=intro,answer=answer)
        del end,present
        watch()
    return data,sig


@torch.no_grad()
def run(h,i,c,m,mode):
    assert mode in ("exam","repeat")
    dest=folder(h,i,c,m)
    start=time.monotonic()
    temps=[]
    def watch():
        temps.append(guard(h,start,16*2**20))
        assert shutil.disk_usage(h).free>=17*2**30+2**24
        assert sum(v.stat().st_size for v in dest.parent.rglob("*")if v.is_file())<112*2**20
    watch()
    net,lex,fit=ready(h,i,c,m)
    cfg=config(fit)
    rev=mode=="repeat"
    file=dest/(mode+".json")
    if not file.exists():
        author=Writer(net,lex)
        rows={}
        origins={}
        assert not len(deck.KEYS)%WIDTH
        for j in range(0,len(deck.KEYS),WIDTH)[::(-1 if rev else 1)]:
            result,origins[str(j)]=batch(author,lex,deck.KEYS[j:j+WIDTH],rev,watch)
            assert not set(rows)&set(result)
            rows.update(result)
            print("SEATPLAN",i,c,m,mode,j,author.ticks,round(time.monotonic()-start,1),flush=True)
        ordered=[rows[key,p]for key in deck.KEYS for p in deck.PATHS]
        proof=dict(cfg=cfg,origins=origins,rows=ordered,ticks=author.ticks,
                    attention=author.charged,longest=author.peak)
        assert cfg["model"]==fingerprint(net.state_dict())
        if rev:assert read(dest/"exam.json")["proof"]==proof
        watch()
        save(file,dict(proof=proof,stamp=pin(proof),ms=round((time.monotonic()-start)*1.e3),
                   peak=torch.cuda.max_memory_allocated(),temp=max(temps)))
    x=read(file)
    assert x["stamp"]==pin(x["proof"])and x["proof"]["cfg"]==cfg
    if rev:assert read(dest/"exam.json")["proof"]==x["proof"]
    print("SEATPLAN receipt",mode,x["stamp"],x["ms"],flush=True)


if __name__=="__main__":
    setup()
    h=Path(sys.argv[1])
    i,c,m=sys.argv[3].split("/")
    run(h,int(i),c,m,sys.argv[2])
