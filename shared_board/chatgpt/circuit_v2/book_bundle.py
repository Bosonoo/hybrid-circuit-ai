"""Create a private archive of only the reviewed language program and scorers.

No sources, data, models or control programs. Practice and held numerical
inputs are packaged separately. Intended for local or trusted test machines.
"""
import argparse
import ast
import hashlib
import json
from pathlib import Path
import re
import sys
import tarfile
import io
sys.path.insert(0,str(Path(__file__).resolve().parent))

from book_pack import ROOT,BOARD,PROGRAMS,REFUSE

EXAM=("desk_words.py","book_cases.py","book_exam.py","book_reply.py","book_duty.py","book_request.py")
ALLOWED={"argparse","ast","collections","contextlib","functools","hashlib","itertools","json","math",
         "numpy","os","pathlib","random","re","string","sys","time","tokenizers","torch","triton",
         "typing","types","io","statistics","copy","dataclasses","struct"}


def validate():
    payload={}
    for name in PROGRAMS+EXAM:
        path=BOARD/name
        assert re.fullmatch("[a-z_]+[.]py",name) and name not in payload
        if path.is_symlink() or path.resolve().parent!=BOARD:
            raise ValueError("program source")
        source=path.read_text(encoding="utf8")
        if re.search(REFUSE,source):
            raise ValueError(name)
        tree=ast.parse(source)
        # Only the local alphabet audit imports the package builder.
        local={z for fn in tree.body if name=="book_affix.py" and
               isinstance(fn,ast.FunctionDef) and fn.name=="verify" for z in ast.walk(fn)}
        for node in ast.walk(tree):
            if isinstance(node,ast.Import):
                imports=[k.name for k in node.names]
            elif isinstance(node,ast.ImportFrom):
                imports=[node.module]
            else:
                continue
            for label in imports:
                part=label.split(".")[0]
                if node in local and part=="book_pack":
                    continue
                if part not in ALLOWED and part+".py" not in PROGRAMS+EXAM:
                    raise ValueError((name,part))
        payload[name]=source.encode("utf8")
    return payload


def bundle(tag):
    assert re.fullmatch("[a-z][a-z0-9]{1,32}",tag)
    payload=validate()
    dest=ROOT/tag
    dest.mkdir(exist_ok=False)
    blob=dest/"code.tar"
    files={}
    with tarfile.open(blob,"x",format=tarfile.USTAR_FORMAT) as tar:
        for name,raw in payload.items():
            item=tarfile.TarInfo(name)
            item.mode=0o600
            item.size=len(raw)
            tar.addfile(item,io.BytesIO(raw))
            files[name]=hashlib.sha256(raw).hexdigest()
    manifest=dict(header=hashlib.sha256(blob.read_bytes()).hexdigest(),files=files)
    with (dest/"manifest.json").open("x",encoding="utf8") as out:
        json.dump(manifest,out,indent=2,sort_keys=True)
    print(len(files),blob.stat().st_size,manifest["header"])


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("tag")
    bundle(cli.parse_args().tag)
