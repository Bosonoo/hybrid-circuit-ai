"""Create a reviewed numerical language training pack. Never include user data."""
import argparse
import ast
from hashlib import sha256
import io
import json
from pathlib import Path
import re
import sys
import tarfile
sys.path.insert(0,str(Path(__file__).resolve().parent))

from books_source import HOME,fingerprint

ROOT=HOME/"v2books"
BOARD=Path(__file__).resolve().parent
ALPHABET="c195c05fc4e8e3008ec03a84c667368a20be9ebbe4385627f11608446ee903d8"
PROGRAMS=("book_cell.py","book_scan.py","book_stream.py","book_train.py","book_check.py","book_control.py","book_residual.py","book_pin.py","book_affix.py","book_pad.py","book_pledge.py","book_rivet.py","book_bind.py","book_cadenza.py","book_duet.py","book_scrap.py","book_crossbar.py","book_cord.py","book_glint.py","book_moor.py","book_slate.py","book_spine.py")
REFUSE=r"(?i)(?:users[\\/]|[A-Za-z]:[\\/]|https?:|[.\w+-]+@[a-z0-9.-]+\.[a-z]+|bearer.\w+|(?:ghp_|hf_|AKIA)\w{15,})"


def bundle(label,starts,ends,code=True,mix=False,course=False,switch=False,pad=False,chronicle=False,bookmark=False,weave=False,facing=False,cast=False,ballad=False,duet=False,scrap=False,paths=False,dispatch=False,rival=False,lantern=False,moor=False,bindery=False):
    if code and (mix or course or switch or pad or chronicle or weave) or int(mix)+int(course)+int(switch)+int(pad)+int(chronicle)+int(weave)>1:
        raise ValueError("alternate mix requires existing held data")
    if not re.fullmatch("edition[a-z0-9]+",label):
        raise ValueError("unknown pack")
    edition=ROOT/"edition1"
    root=ROOT/label
    if root==edition or edition.is_symlink() or fingerprint(edition/"alphabet.json")!=ALPHABET:
        raise ValueError("unexpected data")
    root.mkdir(exist_ok=False)
    files={}
    if code:
        for name in PROGRAMS:
            body=(BOARD/name).read_text(encoding="utf8")
            if re.search(REFUSE,body):
                raise ValueError("unexpected string in program")
            tree=ast.parse(body)
            assert not any(isinstance(node,ast.Import) and any(m.name in ("subprocess","socket","requests")
                           for m in node.names) for node in ast.walk(tree))
            files[name]=BOARD/name
        for name in ("alphabet.json","bytes.json"):
            files["data/"+name]=edition/name
    types=("talk","tales","coaching") if mix else ("chat","fiction","lessons")
    if course:
        types=("discuss","chapters","practice")
    if switch:
        types=("discuss","chapters","switch")
    if pad:
        types=("discuss","chapters","inkpad")
    if bookmark:
        if not pad:
            raise ValueError("use --pad --bookmark")
        types=("discuss","chapters","bookmarks")
    if facing:
        if not bookmark:
            raise ValueError("use --pad --bookmark --facing")
        types=("discuss","chapters","facing")
    if chronicle:
        types=("discussion","library","changes")
    if weave:
        types=("dialogues","novellas","counterfacts")
    if cast:
        if not weave:
            raise ValueError("use --weave --cast")
        types=("dialogues","novellas","castclean")
    if ballad:
        if not cast:
            raise ValueError("use --weave --cast --ballad")
        types=("salon","ballads","castclean")
    if duet:
        if not weave or cast or ballad:
            raise ValueError("use --weave --duet alone")
        types=("salon","ballads","voices")
    if scrap:
        if not bookmark or facing:
            raise ValueError("use --pad --bookmark --scrap")
        types=("salon","ballads","pages")
    if dispatch:
        if not scrap:
            raise ValueError("dispatch requires the two-window simulator")
        types=("salon","ballads","dispatch")
    if bindery:
        if not dispatch or code or tuple(starts)!=(0,0,0) or tuple(ends)!=(0,2,3):
            raise ValueError("use only new volumes and errands data for BINDERY")
        types=("salon","volumes","errands")
    if paths:
        if not weave or duet or cast:
            raise ValueError("use --weave --paths")
        types=("salon","ballads","paths")
    if rival:
        if not weave or cast or paths or duet or ballad or dispatch:
            raise ValueError("use --weave --rival")
        types=("salon","ballads","rivals")
    if lantern:
        if not weave or cast or paths or duet or ballad or dispatch or rival:
            raise ValueError("use --weave --lantern")
        types=("salon","fables","situations")
    if moor:
        if not weave or cast or paths or duet or ballad or dispatch or rival or lantern:
            raise ValueError("use --weave --moor")
        types=("salon","fables","moorings")
    for tag,first,stop in zip(types,starts,ends,strict=True):
        if not (0<=first<=stop<=48):
            raise ValueError("unexpected bounds")
        for suffix in (["dev"] if code else [])+[format(i,"03d") for i in range(first,stop)]:
            stem=tag+"_"+suffix
            meta=json.loads((edition/(stem+".json")).read_text())
            path=edition/(stem+".u16")
            assert meta["name"]==stem and meta["sha256"]==fingerprint(path)
            assert meta["alphabet"]==ALPHABET and meta["tokens"]*2==path.stat().st_size
            assert set(meta)==set("name tokens bytes answer_bytes documents alphabet sha256 stats".split())
            for end in (".json",".u16"):
                files["data/"+stem+end]=edition/(stem+end)
    records={}
    dest=root/"inputs.tar"
    with tarfile.open(dest,"x",format=tarfile.USTAR_FORMAT) as tar:
        for name,path in sorted(files.items()):
            if path.is_symlink() or path.resolve().parent not in (BOARD,edition):
                raise ValueError("input scope")
            raw=path.read_bytes()
            info=tarfile.TarInfo(name)
            info.mode=0o600
            info.size=len(raw)
            records[name]=sha256(raw).hexdigest()
            tar.addfile(info,io.BytesIO(raw))
    result=dict(files=records,size=dest.stat().st_size,header=fingerprint(dest))
    with (root/"manifest.json").open("x") as out:
        json.dump(result,out,indent=2,sort_keys=True)
    print(len(files),result["size"],result["header"])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("name")
    cli.add_argument("--starts",type=int,nargs=3,default=(0,0,0))
    cli.add_argument("--ends",type=int,nargs=3,default=(1,1,1))
    cli.add_argument("--data-only",action="store_true")
    cli.add_argument("--mix",action="store_true")
    cli.add_argument("--course",action="store_true")
    cli.add_argument("--bookmark",action="store_true")
    cli.add_argument("--chronicle",action="store_true")
    cli.add_argument("--cast",action="store_true")
    cli.add_argument("--facing",action="store_true")
    cli.add_argument("--weave",action="store_true")
    cli.add_argument("--pad",action="store_true")
    cli.add_argument("--switch",action="store_true")
    cli.add_argument("--ballad",action="store_true")
    cli.add_argument("--duet",action="store_true")
    cli.add_argument("--scrap",action="store_true")
    cli.add_argument("--paths",action="store_true")
    cli.add_argument("--lantern",action="store_true")
    cli.add_argument("--moor",action="store_true")
    cli.add_argument("--rival",action="store_true")
    cli.add_argument("--dispatch",action="store_true")
    cli.add_argument("--bindery",action="store_true")
    a=cli.parse_args()
    bundle(a.name,a.starts,a.ends,not a.data_only,a.mix,a.course,a.switch,a.pad,a.chronicle,a.bookmark,a.weave,a.facing,a.cast,a.ballad,a.duet,a.scrap,a.paths,a.dispatch,a.rival,a.lantern,a.moor,a.bindery)
