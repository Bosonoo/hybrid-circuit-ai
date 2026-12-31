"""Produce a local, self-contained explorer of the public decision archives.

Run python -I -B -S explore.py --u U --v V --x X --y Y --z Z --out Browse.html
Use only the verified study bundles. Does not fit any model or access the network.
"""
import argparse
from collections import Counter, defaultdict
from hashlib import sha256
import json
from pathlib import Path
import subprocess
import sys


def decode(text, size):
    values=text.replace(".", "")
    assert len(values)==size and set(values)<=set("abcdefghijklmnopqrstuvwx")
    return values


def read(root, study):
    manifest=json.loads((root/"source_manifest.json").read_bytes())
    base=(root/"study").resolve(strict=True)
    for name, item in manifest["source"].items():
        p=(base/name).resolve(strict=True)
        assert p.is_relative_to(base)
        assert sha256(p.read_bytes()).hexdigest()==item["sha256"]
    sys.path.insert(0,str(base))
    import factortable_layout as io
    if study=="U":
        import rulepatchr_cases as cases
        name="rulepatchr"
        labels="DEF"
    elif study=="X":
        import fourcornersr as newer
        cases=newer.design()
        name="fourcornersr"
        labels="JKL"
    else:
        import fourcorners_cases as cases
        name="fourcorners"
        labels="GHI"
    def data(suffix):
        return io.load(name+"_"+suffix)
    def source_key(r):
        return int(r['table']),int(r['seed']),r['arm'],r['split']
    def audit_key(r):
        return int(r['table']),int(r['seed']),int(r['decay']),r['split']
    letters=defaultdict(dict)
    for row in data('letters'):
        values=letters[source_key(row)]
        assert int(row['stripe']) not in values
        values[int(row['stripe'])]=row['choices']
    masks=list(cases.principal_masks())
    decisions={}
    native={}
    for row in data('runs'):
        k=source_key(row)
        parts=letters[k]
        ordered=[parts[i]for i in range(len(parts))]
        assert row["digest"]==cases.signature(ordered)
        assert row["mask"]==cases.principal_masks()[row["split"]]
        flat=decode("".join(ordered),115*115)
        direct=decode(row["practice"]+row["monitor"]+row["reserved"],529)
        assert flat[::116]==direct[300:415]
        assert native.setdefault(k[:3],direct)==direct
        assert k not in decisions
        decisions[k]=flat
    assert len(decisions)==len(letters)==36*len(masks)
    hist=defaultdict(Counter)
    for row in data('hist'):
        group=audit_key(row)+(row['mode'],)
        hist[group][int(row['X']),int(row['Y'])]+=int(row['matches'])
    fixed=defaultdict(dict)
    for row in data('cases'):
        key=audit_key(row)
        j=int(row['cell'])
        assert j not in fixed[key]
        fixed[key][j]=[int(row[s])for s in ("row","col","rule","left","right","always","always_clean")]
    bounds={audit_key(r):r for r in data('bounds')}
    graphs={}
    result={}
    for tag,t in zip(labels,cases.TABLES,strict=True):
        idx,left,right,rect=cases.assignment(t)
        cells=cases.full(t)
        edges=[list(z[:2])for z in cells[300:415]]
        goals=[[*cells[i],x,y]for i,x,y in zip(idx,left,right,strict=True)]
        panels=[[idx.index(j)for j in block] for block in rect] if study!="U" else []
        assert len(panels) in (0,6) and all(len(b)==4 for b in panels)
        info=dict(id=t,revision=manifest["revision"],edges=edges,goals=goals,
                  reserved=cells[415:],blocks=panels,masks=masks)
        graphs[tag]=info
        for j,seed in enumerate(cases.STARTS,1):
            pack=dict(seed=seed,arms={},expect={})
            result[tag+str(j)]=pack
            for decay in (0,1):
                for arm in ('left','right'):
                    side=arm if decay else arm+"0"
                    key=(t,seed,side)
                    pack["arms"][side]=dict(direct=native[key],
                        letters=[decisions[key+(cut,)]for cut in masks])
                for cut in masks:
                    for suffix in ('','_reverse'):
                        key=t,seed,decay,cut+suffix
                        flags=[item for _,item in sorted(fixed[key].items())]
                        assert [row[:5] for row in flags]==goals
                        for mode,k,ext in (("paired",5,''),("strict",6,'s')):
                            records=hist[key+(mode,)]
                            total=sum(records.values())
                            assert info.setdefault('count',total)==total>0
                            bycell="".join(str(row[k])for row in flags)
                            assert bycell.count('1')==int(bounds[key]['F'+ext])
                            lo,hi=min(r[0]for r in records),max(r[0]for r in records)
                            assert (lo,hi)==(int(bounds[key]['W'+ext]),int(bounds[key]['B'+ext]))
                            ekey=str(decay)+'/'+cut+suffix+'/'+mode
                            pack['expect'][ekey]=[bycell,lo,hi,sorted([x,y,n]for (x,y),n in records.items())]
    return {"graphs":graphs,"fits":result}


def pool(root,records):
    from struct import pack,unpack
    import csv
    def files(label):
        paths=sorted((root/"study"/"metrics").glob("factortable_"+label+"_???.csv"))
        assert paths
        for p in paths:
            with p.open("r",encoding="utf8",newline="") as f:
                yield from csv.DictReader(f)
    groups={(g["id"],pair["seed"]):pair for tag,pair in records["fits"].items()
            for g in [records["graphs"][tag[0]]] if g["blocks"]}
    for cohort in ("first","fresh"):
        if not any(t[0] in ("GHI" if cohort=="first" else "JKL") for t in records["fits"]):
            continue
        for rec in files("scorepool_"+cohort+"_logits"):
            pair=groups[int(rec["table"]),int(rec["seed"])]
            src=pair["arms"][rec["arm"]]
            vals=src.setdefault("scores",[])
            assert len(vals)==int(rec["index"])
            row=[unpack(">f",pack(">I",int(rec[f"p{j}"])))[0]for j in range(23)]
            seq=sorted(range(23),key=lambda i:-row[i])
            y=seq[0] if row[seq[0]]-row[seq[1]]>1e-6 else 23
            assert ord(src["direct"][300+len(vals)])-97==y
            vals.append(row)
        for rec in files("scorepool_"+cohort+"_counts"):
            pair=groups[int(rec["table"]),int(rec["seed"])]
            k=rec["decay"]+"/"+rec["split"]
            pair.setdefault("extreme",{})[k]=[int(rec[f])for f in ("A8","N","H8","U8")]
    for pack in groups.values():
        assert len(pack["extreme"])==44
        assert all(len(s["scores"])==115 for s in pack["arms"].values())


def build(args):
    config={"graphs":{},"fits":{}}
    for name,base in (("U",args.u),("V",args.v),("X",args.x)):
        if not base:
            continue
        base=base.resolve(strict=True)
        subprocess.run([sys.executable,"-I","-B","-S",str(base/"verify.py"),"source"],
                       cwd=base,check=True)
        raw=subprocess.check_output([sys.executable,"-I","-B","-S",str(Path(__file__).resolve()),
                                  "--read",name,"--root",str(base)])
        for key,records in json.loads(raw).items():
            assert not config[key].keys() & records.keys()
            config[key].update(records)
    if args.y:
        subprocess.run([sys.executable,"-I","-B","-S",str(args.y/"verify.py"),"source"],check=True)
        pool(args.y.resolve(strict=True),config)
    if args.z:
        root=args.z.resolve(strict=True)
        subprocess.run([sys.executable,"-I","-B","-S",str(root/"verify.py"),"source"],check=True)
        flag=[] if args.x else ["--original-only"]
        rows=json.loads(subprocess.check_output([sys.executable,"-I","-B","-S",
                        str(root/"study"/"twomatch_tables.py"),"--json",*flag]))
        config["duels"]=[r for r in rows["zproof"] if r[0] in config["fits"]]
        assert len(config["duels"])==sum(r[-2] for tab in ("zpaired","zstrict")
                                              for r in rows[tab] if r[0] in config["fits"])
    buf=json.dumps(config,separators=(',',':'),sort_keys=True)
    assert all(t not in buf for t in ('<','>','&'))
    if args.out.suffix.lower()==".json":
        encoded=buf.encode('utf-8')
    else:
        template=Path(__file__).resolve().with_name("explore_template.html").read_text("utf-8")
        assert template.count("%%INSERT%%")==1
        encoded=template.replace("%%INSERT%%",buf).encode("utf-8")
    if args.out.exists():
        assert args.out.read_bytes()==encoded
    else:
        with args.out.open('xb')as f:
            f.write(encoded)
    print("Verified",len(config["fits"]),"pairs",len(encoded),"bytes",sha256(encoded).hexdigest())


if __name__=="__main__":
    if not __debug__ or not sys.flags.isolated:
        raise RuntimeError("Use -I -B -S without disabling assertions")
    cli=argparse.ArgumentParser(description=__doc__)
    for k in ("u","v","x","y","z","root","out"):
        cli.add_argument("--"+k,type=Path)
    cli.add_argument("--read",choices=("U","V","X"))
    args=cli.parse_args()
    if args.read:
        print(json.dumps(read(args.root.resolve(strict=True),args.read),separators=(',',':')))
    elif not (args.u or args.v or args.x) or not args.out:
        cli.error("supply study directories and --out")
    else:
        build(args)
