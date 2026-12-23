"""Preflight the exact authorised parent and a synthetic-only numerical appendix."""
from pathlib import Path
import ast
import io
import os
import re
import sys
import tarfile
sys.path.insert(0,str(Path(__file__).resolve().parent))
import chapbook_data as course
import plotline_receive as receive
from chapbook_receive import link,check,sig
import plotline_train as training

HERE=Path(__file__).resolve().parent
PARENTS=[["b446c25641979c39c0002f920ad698ec4966544da5fca3b8875189fc59a764be","b2979bf0895c0f03031359c0292a40184a86bcd2508fb65e965741e8d5238571"],["731b5155a35a1cc929c06715253b8a571a1a4de9b6d206da2fb6f9b1065a2b74","89046b6598842dd19773c1a4414101a819a651862004494360bd6df91bc49ac2"],["5719ae5bf42392bdb6fc6cadc58cb82b1d753aabd2bcb6a5685ca89fd6300983","0022f0305024444c5a09d252386bed88c7ad35b6e79b511c51b3435af2180861"]]
IMPORTS=set(receive.SCRIPTS)|{"math","os","sys","time","torch","numpy","pathlib",
         "seafold_wire","seafold_trial","seafold_read","book_scan","book_pledge"}


def clean():
    allowed={}
    for key in receive.SCRIPTS:
        source=HERE/(key+".py")
        check(source.is_file() and source.resolve()==source,"source path")
        b=source.read_bytes()
        check(len(b)<24000 and b.isascii(),"source size")
        for z in ast.walk(ast.parse(b)):
            if isinstance(z,ast.ImportFrom):
                check(z.module.split(".")[0]in IMPORTS,"module")
            if isinstance(z,ast.Import):check(all(k.name.split(".")[0]in IMPORTS for k in z.names),"library")
            if isinstance(z,ast.Call)and isinstance(z.func,ast.Name):
                check(z.func.id not in ("exec","eval","compile","__import__"),"dynamic code")
        check(not re.search(rb"(?i)(?:users[\\/]|[A-Za-z]:[\\/]|https?://|[.\w+-]+[@][a-z0-9.-]+\.[a-z]+|bearer.\w+|(?:ghp_|hf_|AKIA)\w{15,})",b),"scan")
        allowed[source.name]=b
    return allowed


def prepare(h,i):
    assert 1<=i<=3
    base=h/("v2seafoldcourse"+str(i))
    source=h/("v2plotline"+str(i))
    p=h/("v2plotlinesource"+str(i))
    approved=h/("v2seafoldapproved"+str(i))
    info,deck=training.source(base,source,"cpu")
    seal=PARENTS[i-1][0]
    weights=info["weights"]
    check(link.input_check(base.with_suffix(".tar"),seal,weights)==23,"base")
    check(link.digest(approved/"accepted.f32")==weights==link.digest(base/"initial.f32"),"weight export")
    check(link.parse((approved/"lineage.json").read_bytes())["mark"]==weights,"lineage")
    originals=clean()
    fresh,stamp=course.produce(h,i)
    # Re-synthesise every owner message and target without accessing the
    # contents of past sessions. No other examples, memory, or saved fits.
    check(all(deck[k]==v for k,v in stamp.items()),"reproduction")
    check(set(deck)==set(stamp)|{"payload","files"}and set(deck["payload"])==set(fresh),"training fields")
    check(all(sig(b)==deck["payload"][k] for k,b in fresh.items()),"generation")
    names=("chapbook_cases","chapbook_chat","chapbook_fiction","chapbook_data","foreshadow_cases","wishbone_cases","interlude_cases",
           "incharacter_cases","incharacter_lesson","crossorder_lesson")
    check(deck["files"]=={n:link.digest(HERE/(n+".py"))for n in names},"input code")
    originals.update(fresh)
    originals["deck.json"]=course.raw(deck)
    # Numeric weights-only, no live matrix, no training state, no class heads.
    import plotline_origin as origin
    from plotline_contact import COUNT
    manifest=link.parse((source/"contacts.json").read_bytes())
    audit=link.parse((source/"audit.json").read_bytes())
    check(audit["contact"]==link.digest(source/"contacts.json"),"contacts proof")
    check(audit["files"]=={n:link.digest(HERE/(n+".py"))for n in
       ("rattan_cell","plotline_contact","plotline_origin","castlinkr_run","castlinkr_cases")},"origin")
    check(manifest["seed"]==audit["seed"]==i and manifest["parent"]==weights
       and manifest["alphabet"]==training.w.ALPHABET,"contact parent")
    check(set(manifest)=={"seed","parent","alphabet","payload"}
          and set(manifest["payload"])=={"linked.f32","pooled.f32","letter.f32"},"sensor fields")
    originals["contacts.json"]=course.raw(manifest)
    originals["letter.f32"]=origin.stream(h).numpy().astype("<f4").tobytes()
    for kind,prior in origin.LINKS.items():
        field=training.contact.load(source,kind,"cpu")
        filename=kind+".f32"
        coeff=b"".join(p.detach().numpy().astype("<f4").tobytes()for p in field.field.parameters())
        check(COUNT==9345 and len(coeff)==COUNT*4 and sig(coeff)==manifest["payload"][filename],"weights")
        info=audit["controls"][kind]
        folder=h/f"v2castlinkr{i}"/prior
        check(info["hash"]==sig(coeff)and info["steps"]==2048 and
              info["letters"]["matrix"]<.001 and info["letters"]["difference"]<.001,"regeneration")
        check(info["fit"]==link.digest(folder/"fit.json")and info["replay"]==link.digest(folder/"replay.json"),"fit")
        check(info["schedule"]==origin.r.exercise(i,"combined")["schedule"],"synthetic exercises")
        originals[filename]=coeff
    check(all((source/k).read_bytes()==originals[k]for k in receive.PAYLOAD),"no extra fields")
    check(not any((base/k).exists()for k in originals),"no replacement")
    p.mkdir(exist_ok=True)
    check(p.resolve()==p,"folder")
    file=p/"lesson.tar"
    if not file.exists():
        with tarfile.open(file,"x",format=tarfile.USTAR_FORMAT)as tar:
            for key,b in sorted(originals.items()):
                entry=tarfile.TarInfo(key)
                entry.size=len(b)
                entry.mode=0o600
                tar.addfile(entry,io.BytesIO(b))
    names={k:sig(v)for k,v in originals.items()}
    cfg=dict(seed=i,weights=weights,parent=seal,base=link.digest(base/"manifest.json"),files=names,
             size=file.stat().st_size,addon=link.digest(file),return_program=link.digest(HERE/"plotline_wire.py"))
    path=p/"receipt.json"
    signature=course.unique(path,course.raw(cfg))
    check(receive.extra(file,path,signature,seal,i)==cfg,"archive")
    try:receive.extra(file,path,"0"*64,seal,i)
    except ValueError:pass
    else:raise AssertionError("receipt bypass")
    print(i,seal,cfg["addon"],cfg["size"],signature,flush=True)


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    h=Path(sys.argv[1]).resolve()
    assert h==Path(os.environ["CIRCUIT_V2_HOME"]).resolve()
    for i in map(int,sys.argv[2:]):prepare(h,i)
