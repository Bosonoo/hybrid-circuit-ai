"""CAUSEWAY. A transfer to full owner questions using the frozen varied ARCHWAYR readers."""
from pathlib import Path
import sys,time,shutil
sys.path.insert(0,str(Path(__file__).resolve().parent))
import archwayr_measure as old_test
from archwayr_measure import (w,cell,observe,choices,legacy,fingerprint,torch,sha,save,read,pin,base,scramble,instruments)
import stowage_run as mem
from loom_counts import rows
ARMS=("advance","source","target","register","scramble")
ROOT="v2causeway28"


def code():
    return dict(reader=pin(old_test.version()),rule=pin(mem.code()),run=sha(Path(__file__)))


def place(home,i,family):
    d=home/ROOT/str(i)/family
    assert home.is_dir()and i in (1,2,3)and family in w.FAMILIES and d==d.resolve()
    assert not any((p/".git").exists()for p in (d,*d.parents))
    d.mkdir(parents=True,exist_ok=True)
    return d


def guard(home,t):
    assert time.monotonic()-t<1800 and shutil.disk_usage(home).free>17*2**30
    assert sum(p.stat().st_size for p in (home/ROOT).rglob("*")if p.is_file())<2**30


def panel(s,floor,old,encoder,head,i,d,reverse,arm,extra):
    b=w.fresh(d)if extra else w.block(d)
    cards=[r[0]for r in b]
    # Full card chronology, including every statement, drives both banks.
    oldbank=old.initial(len(cards))
    working=mem.allocate(floor,len(cards),arm)
    assert len(set(map(len,cards)))==1
    silent=torch.ones(len(cards),dtype=torch.bool)
    for j,lines in enumerate(zip(*cards,strict=True)):
        x=s.lines(lines)
        oldbank=old(oldbank,x)[0]
        z,after=observe(floor,encoder,head,working[0],x)
        working=mem.write(floor,working,x,arm)
        if arm=="advance":assert torch.equal(working[0],after)
        silent&=z[0].argmax(1)==1
    bank=working[0]
    frozen=fingerprint(working)
    assert len(bank)==96 and torch.equal(bank[::2],bank[1::2])
    proof=fingerprint((bank,oldbank))
    # No write by one question can contaminate another branch.
    branch={}
    other={}
    for k in sorted(range(7),reverse=reverse):
        lines=[row[1][k]if k<4 else row[k-1]for row in b]
        z,after=observe(floor,encoder,head,bank,s.lines(lines))
        # Compute even the final contact's update without altering the shared prefix.
        nxt=mem.write(floor,working,s.lines(lines),arm)
        if arm=="advance":assert torch.equal(nxt[0],after)
        assert fingerprint(working)==frozen
        if k<4:
            branch[k]=choices(i,d,b,k,old,s,oldbank,encoder,head,z)
        else:
            mode,_,_,tape,quality=z
            picked=mode.argmax(1)
            prior=legacy(s,old,encoder,oldbank,lines)[0]
            depth,_=cell.limits(mode,tape,quality,"learn")
            quiet=picked.eq(1)|(picked.eq(0)&prior.eq(1))|(picked.ge(2)&depth.eq(0))
            other[k]=(quiet,picked,prior,depth)
        assert proof==fingerprint((bank,oldbank))
    safety=[]
    for j in range(96):
        safety.append(dict(depth=d,j=j,kept=int(other[6][1][j]==0),
            cancel=int(other[4][0][j]),mute=int(other[4][1][j]==1),
            opening=int(silent[j]),absent=int(other[5][0][j]),earlier=int(other[6][2][j]),
            old_cancel=int(other[4][2][j]==1),old_absent=int(other[5][2][j]==1),
            reset=int(other[5][3][j]==0),snapshot=fingerprint(bank[j])))
    return dict(records=[r for k in range(4)for r in branch[k]],safety=safety,banks=proof)


@torch.no_grad()
def run(home,i,family,phase,old,s):
    t=time.monotonic()
    guard(home,t)
    assert phase in ("exam","repeat")and w.manifest()==old_test.f.DECK
    rev=phase=="repeat"
    d=place(home,i,family)
    floor,encoder,head,m=instruments(home,i,family,old,s)
    origin=old_test.f.path(home,i,family)
    prior=read(origin/"exam.json")
    doc=prior["proof"]
    hdr,=[t0 for t0 in rows("fits","archwayr")if t0["seed"]==i and t0["arm"]==family]
    assert doc==read(origin/"repeat.json")["proof"]and sha(origin/"repeat.json")==hdr["repeat"]
    assert pin(doc)==prior["mark"]==hdr["result"]and doc["scripts"]==old_test.version()
    assert doc["head"]==m["rows"][-1]["model"]==fingerprint(head.state_dict())
    assert hdr["encoder"]==fingerprint(encoder.state_dict())and hdr["floor"]==fingerprint(floor.state_dict())
    all0=fingerprint((head.state_dict(),encoder.state_dict(),floor.state_dict()))
    cfg=dict(seed=i,family=family,ref=hdr["result"],reader=doc["head"],deck=w.manifest(),engine=str(torch.__version__),
             scripts=code(),model=all0)
    dst=d/(phase+".json")
    if dst.exists():
        x=read(dst)
        assert x["proof"]["cfg"]==cfg and pin(x["proof"])==x["stamp"]
        if rev:assert read(d/"exam.json")["proof"]==x["proof"]
        return
    results={};times={}
    for a in ARMS[::-1]if rev else ARMS:
        start=time.monotonic()
        data={}
        for deck,keys in (("past",w.DEPTHS),("further",w.CHALLENGE)):
            trials={n:panel(s,floor,old,encoder,head,i,n,rev,a,deck=="further")for n in sorted(keys,reverse=rev)}
            group=[trials[n]for n in keys]
            scramble(i,[r for block in group for r in block["records"]])
            if a=="advance":assert group==(doc["panels"]if deck=="past"else doc["extra"]["varied"])
            data[deck]=group
            guard(home,t)
        results[a]=data
        times[a]=time.monotonic()-start
        assert fingerprint((head.state_dict(),encoder.state_dict(),floor.state_dict()))==all0
        print("CAUSEWAY",i,family,phase,a,round(times[a],1),flush=True)
    proof=dict(cfg=cfg,results=results)
    if rev:assert proof==read(d/"exam.json")["proof"]
    save(dst,dict(proof=proof,stamp=pin(proof),seconds=time.monotonic()-t,cost=times))


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    torch.set_num_threads(1)
    torch.set_num_interop_threads(1)
    torch.use_deterministic_algorithms(True)
    home=Path(sys.argv[1])
    for n in sys.argv[3:]:
        original,surface=base.load_base(home,int(n))
        for kind in w.FAMILIES:run(home,int(n),kind,sys.argv[2],original,surface)
