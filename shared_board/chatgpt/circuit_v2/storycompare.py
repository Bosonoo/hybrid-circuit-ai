"""Offline comparison of synthetic 52M drafts on the owner's machine only.

python -I -B storycompare.py INPUTS TRIALS NEW_FILE.html
Keep the generated reader inside the existing private INPUTS folder, outside Git.
Nothing is opened in a browser. All story text is inert and no external source is used.
"""
from pathlib import Path
import sys,os,json,hashlib,base64,re,csv
sys.path.insert(0,str(Path(__file__).resolve().parent))
import fieldkit_cases as fc

HERE=Path(__file__).resolve().parent
FORBIDDEN=re.compile(r"(?i)@|(?:https?|file|data)://|(?:^|\W)www\.|\b[a-z]:[\\/]|"
                     r"\b(?:[0-9]{1,3}\.){3}\d{1,3}\b|[a-z0-9_]{40,}|\d{7,}|"
                     r"<(?:script|[!/]?html|iframe)|[\x00-\x08\x0b\x0c\x0e-\x1f]")


def clean(s):
    assert isinstance(s,str) and len(s)<18000 and not FORBIDDEN.search(s)
    return s


def tables(name):
    result=[]
    for n,f in enumerate(sorted((HERE/"metrics").glob(name+"_???.csv")),1):
        assert f.name==name+f"_{n:03d}.csv"
        with f.open(encoding="utf-8-sig",newline="")as fp:
            result.extend(csv.DictReader(fp))
    assert result
    return result


def private(home,out):
    from fieldkit_scores import b,Tokenizer,load,stamp,both,sha,g,f
    import understory as u
    from test_fieldkit_public import recount
    tok=Tokenizer.from_file(str(home/"v2books/edition1/alphabet.json"))
    ids=b.encoder(home)
    subjects=fc.cases()
    assert fc.check(subjects)==f.FIXED and fc.stamp(fc.stimuli(subjects,ids))==f.INPUTS
    queries=u.c.examples()
    assert u.c.check(queries)==u.p.HISTORIES
    packets={k:u.c.make(queries[k],ids)for k in u.c.KINDS}
    assert u.c.s.digest(packets)==u.p.SIGNALS
    counts=tables("fieldkit_items")
    books=tables("understory_items")
    collection=[]
    for record in tables("fieldkit_runs"):
        i=int(record["seed"])
        previous=next(v for v in tables("understory_runs")if v["seed"]==str(i))
        author=record["writer"]
        assert author==previous["writer"]
        for case,proof in (("fieldkit",record),("understory",previous)):
            place=out/f"v2{case}{i}"
            q=both(place)[0]
            assert q["ref"]["whole"]==author==proof["writer"]
            assert sha(place/"tapes.json")==q["tapes"]==proof["tape" if case=="fieldkit" else "tapes"]
            for part in ("exam","repeat"):assert sha(place/(part+".json"))==proof[part]
        src=out/f"v2understory{i}"
        raw=load(src/"tapes.json")
        evidence=both(src)[0]
        earlier=both(out/f"v2pilotlight{i}")[0]
        assert evidence["scripts"]==u.scripts() and earlier["scripts"]==u.p.code()
        assert stamp(earlier)==evidence["pilot"] and evidence["signals"]==u.p.SIGNALS
        rows=u.measure(raw,packets,tok,earlier["decisions"])
        assert evidence["rows"]==rows
        assert [dict(seed=str(i),**{k:str(v)for k,v in row.items()})for row in rows]==[
            v for v in books if v["seed"]==str(i)]
        rows={(v["panel"],v["j"],v["z"]):v for v in rows if v["mode"]=="free"}
        assert len(rows)==96
        panels={}
        for kind in u.c.KINDS:
            trials=[]
            for j,pair in enumerate(queries[kind]):
                for z,request in enumerate(pair):
                    rec=rows[kind,j,z]
                    piece,stop=u.content(raw[kind][str(z)]["free"]["ids"][j])
                    prose=u.decode(tok,piece)
                    assert stop==rec["stop"] and len(piece)==rec["length"]
                    assert u.cache.sha(bytes(str(piece),"ascii"))==rec["wrote"]
                    trials.append(dict(prompt=clean(request["write"]),text=clean_copy(prose),
                        owner=clean(request["actor"]),ended=int(stop),blocked=rec["bad"],
                        words=len(u.words.words(prose)),event=rec["event"],actor=rec["worker"],
                        action=rec["action"],device=rec["tool"],witness=None,later=None))
            assert len(trials)==24
            panels[kind]=trials
        d=out/f"v2fieldkit{i}"
        ref=both(d)[0]
        assert ref["scripts"]==f.scripts()
        tapes=load(d/"tapes.json")
        mask=load(home/f"v2seafoldcourse{i}/queries.json")["legal"]
        assert ref["mask"]==stamp(mask)
        marks=g.grade(subjects,tapes,tok,mask)
        assert ref["rows"]==marks
        expected=[v for v in counts if v["seed"]==str(i)]
        assert [dict(seed=str(i),**{k:str(v)for k,v in row.items()})for row in marks]==expected
        recount(expected)
        by_index={(row["mode"],row["group"],row["j"]):row for row in marks}
        for mode in fc.MODES:
            panels[mode]=[]
            for key in fc.GROUPS:
                v=tapes[mode][key]
                decoded=list(g.decode(v["replies"]["story"],tok,mask,768))
                for j,(q,a) in enumerate(zip(subjects[mode][key],decoded,strict=True)):
                    row=by_index[mode,key,j]
                    assert fc.stamp(a)==row["story"]
                    panels[mode].append(dict(prompt=clean(q["account"]+" "+fc.STORY),text=clean_copy(a["text"]),
                        owner=clean(q["person"]),ended=row["ended"],blocked=a["blocked"],
                        words=row["words"],event=row["event"],actor=row["mentions"],action=row["role"],
                        device=row["contains"],witness=row["active"],later=row["final"]))
        assert list(panels)==["known","people","items","both","taught","blind"]
        collection.append(dict(seed=i,pin=author[:12],panels=panels))
    return collection


def clean_copy(text):
    # Do not display unbroken strings which could resemble an opaque identifier.
    def replace(m):
        raw=m.group()
        if raw.isalpha() and len(raw)>=40:
            return "[… "+str(len(raw))+" joined letters hidden …]"
        raise ValueError("unexpected pattern in local draft")
    return clean(FORBIDDEN.sub(replace,text))


def encode(data):
    # JSON is never interpolated as an HTML node, attribute, style or source code.
    return json.dumps(data,ensure_ascii=True,allow_nan=False,separators=(",",":")).replace(
        "<",r"\u003c").replace(">",r"\u003e").replace("&",r"\u0026")


def render(data):
    script=(HERE/"storycompare_view.js").read_text(encoding="utf8")
    template=(HERE/"storycompare_view.html").read_text(encoding="utf8")
    assert template.count("@@PAYLOAD@@")==template.count("@@CODE@@")==template.count("@@HASH@@")==1
    signature=base64.b64encode(hashlib.sha256(script.encode()).digest()).decode("ascii")
    doc=template.replace("@@HASH@@",signature).replace("@@CODE@@",script).replace("@@PAYLOAD@@",encode(data))
    assert not re.search(r"(?i)\b(?:src|href|action)\s*=",doc.split('<body>')[0])
    assert 'innerHTML' not in script and 'fetch(' not in script
    assert doc.count("</script>")==2 and "default-src 'none'" in doc
    assert json.loads(doc.split('id="saved">')[1].split("</script>",1)[0])==data
    return doc.encode("utf8")


def target(home,dest):
    assert home.is_absolute()and home==home.resolve()
    assert dest.parent==home and dest==dest.resolve()and dest.suffix==".html"
    assert re.fullmatch(r"story-reader-[A-Za-z0-9-]+\.html",dest.name)
    assert not dest.exists()and not dest.is_symlink()and not os.path.lexists(dest)
    assert not any((v/".git").exists() for v in (home,*home.parents))


def test():
    import tempfile
    danger="</script><img src=x>"
    assert "<"not in encode([danger])and json.loads(encode([danger]))==[danger]
    for s in ("ab"+"@"+"synthetic.invalid","file"+"://bad", "A"*41, "AA\x00BB"):
        try:clean(s)
        except AssertionError:continue
        raise AssertionError("private record accepted")
    with tempfile.TemporaryDirectory()as folder:
        root=Path(folder).resolve()
        dest=root/"story-reader-test.html"
        target(root,dest)
        dest.write_bytes(b"")
        for bad in (dest,root.parent/"story-reader-test.html",root/"index.html"):
            try:target(root,bad)
            except AssertionError:continue
            raise AssertionError("unapproved location")
    assert "43 joined letters hidden" in clean_copy("b"*43)
    render([dict(example=danger)])
    print("Offline reader filters, embedding, safety and output checks passed")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if sys.argv[1:]==["check"]:test()
    else:
        assert len(sys.argv)==4
        home,out,dest=map(Path,sys.argv[1:])
        target(home,dest)
        data=private(home,out)
        binary=render(data)
        target(home,dest)
        with dest.open("xb") as fp:
            assert fp.write(binary)==len(binary)
        assert dest.read_bytes()==binary
        print("Verified private reader",len(data),"writers",len(data)*288,"drafts",hashlib.sha256(binary).hexdigest())
