"""Render the selected TAILPRESS case with its per-course source receipt.

The first viewer expected a single source receipt. This study has one per
course. The original measurement writer and its receipts stay byte-identical.
"""
from pathlib import Path
import json
import sys

sys.path.insert(0,str(Path(__file__).resolve().parent))
import tailpress_focus as study


def template():
    before=study.template()
    tag="report.source.slice(0,16)"
    assert before.count(tag)==1
    return before.replace(tag,"report.scans[report.course].slice(0,16)")


def render(root):
    p=root/"private_readings"
    assert p.is_dir() and p.resolve().parent==root.resolve()
    assert not p.resolve().is_relative_to(Path(__file__).resolve().parent)
    out=p/"tovek_writing.html"
    assert not out.is_symlink()
    old=p/"tovek_replay.html"
    if old.exists():
        assert not old.is_symlink()
        original=old.read_text(encoding="utf8")
        head,tail=study.template().split("__DATA__")
        assert original.startswith(head) and original.endswith(tail)
        raw=original[len(head):-len(tail)]
    else:
        obj=study.review(root)
        raw=json.dumps(obj,separators=(",",":"),ensure_ascii=True)
        raw=raw.replace("<",r"\u003c").replace(">",r"\u003e").replace("&",r"\u0026")
    assert not any(ch in raw for ch in "<>&")
    data=json.loads(raw)
    assert data["info"]==study.load_log(root/"v2tailpressfocus/result.json")
    assert data["comparison"]==study.info(root)[4]
    assert all(study.digest(root/"v2tailpressfocus"/(k+".json"))==v
               for k,v in data["info"]["scans"].items())
    text=template().replace("__DATA__",raw).encode("utf8")
    if out.exists():
        assert out.read_bytes()==text
    else:
        with out.open("xb") as f:
            f.write(text)
    print(len(text),study.digest(out))


if __name__=="__main__":
    render(Path(sys.argv[1]))
