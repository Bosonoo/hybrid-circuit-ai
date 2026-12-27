"""Single read-only optimisation for evaluating restored studies.

Cache only the large float file. Its expected size, configuration, SHA-256,
count, finiteness and the assembled model are checked by the same readers
against the receipts on the study volume. All measurements, checkpoints and
free-space checks continue to use that volume. A cached file with mismatched
metadata fails. No network or file exchange is required. For a cold read the
original exam commands (without this wrapper) remain valid.
"""
from pathlib import Path
import os,sys,re,gc
sys.path.insert(0,str(Path(__file__).resolve().parent))
from study_volumes import split

PAT=r"v2(crosstownr?|homeroom)[1-3]"


def mirror(volume,cache):
    assert volume==volume.resolve() and cache==cache.resolve()
    assert volume!=cache and volume.is_dir() and cache.is_dir()
    assert not any((v/".git").exists() for x in (volume,cache) for v in [x,*x.parents])

    class Returned(type(Path())):
        def __truediv__(self,other):
            original=super().__truediv__(other)
            if other!="writer.f32":return original
            folder=Path(self)
            if not folder.is_relative_to(volume):return original
            parts=folder.relative_to(volume).parts
            if len(parts)!=2 or not re.fullmatch(PAT,parts[0]) or not re.fullmatch("[a-z]+",parts[1]):
                return original
            base=cache/parts[0]/parts[1]
            buf=base/"writer.f32"
            if not buf.is_file():return original
            assert buf==buf.resolve() and buf.is_relative_to(cache)
            assert folder==folder.resolve() and folder.is_relative_to(volume)
            header="ending.json" if parts[0].startswith("v2crosstownr") else "return.json"
            assert (base/header).read_bytes()==(folder/header).read_bytes()
            assert Path(original).stat().st_size==buf.stat().st_size==52464160*4
            # The regular consumer compares the complete byte stream against
            # the original receipt and validates the model before evaluation.
            return buf
    result=Returned(volume)
    assert result==volume
    return result


def action(origin,out,cache,study,phase,requests):
    assert phase in ("exam","repeat") and requests and study in ("crosstown","crosstownr","railword","homeroom","routebook")
    working=mirror(out,cache)
    home=split(origin,out)
    if study=="crosstown":import crosstown_read as f
    if study=="crosstownr":import crosstownr_read as f
    if study=="railword":import railword_read as f
    if study=="homeroom":import homeroom_read as f
    if study=="routebook":import routebook_read as f
    for key in requests:
        i,arm=key.split("/")
        i=int(i)
        assert i in (1,2,3) and re.fullmatch("[a-z]+",arm)
        if study=="crosstown":f.run(home,working,out,i,arm,phase)
        elif study=="railword":f.examine(home,working,phase,i,arm)
        elif study=="routebook":f.run(home,working,i,arm,phase)
        else:f.read(home,working,i,arm,phase)
        gc.collect()
        f.torch.cuda.empty_cache()


def test():
    from tempfile import TemporaryDirectory
    from unittest.mock import patch
    from types import SimpleNamespace
    with TemporaryDirectory() as tmp:
        v=Path(tmp).resolve()
        cache=v/"cache"
        vol=v/"study"
        for dest in (cache,vol):
            for sub in ("v2crosstown3","v2crosstownr3","v2homeroom1"):
                root=dest/sub/"open"
                root.mkdir(parents=True)
                for item in ("return.json","ending.json","writer.f32"):
                    (root/item).write_bytes(b"one")
        home=mirror(vol,cache)
        old=Path.stat
        def sized(self,*a,**kw):
            if self.name=="writer.f32":
                import stat
                return SimpleNamespace(st_size=52464160*4,st_mode=stat.S_IFREG)
            return old(self,*a,**kw)
        with patch.object(Path,"stat",sized):
            for sub in ("v2crosstown3","v2crosstownr3","v2homeroom1"):
                p=home/sub/"open"
                assert p/"writer.f32"==cache/sub/"open"/"writer.f32"
                assert p/"exam.json"==vol/sub/"open"/"exam.json"
                assert p/"step100.pt"==vol/sub/"open"/"step100.pt"
                answer=cache/sub/"open"/("ending.json" if sub.startswith("v2crosstownr") else "return.json")
                answer.write_bytes(b"two")
                try:p/"writer.f32"
                except AssertionError:pass
                else:raise AssertionError("mismatch accepted")
            assert home/"other"/"open"/"writer.f32"==vol/"other"/"open"/"writer.f32"
    print("study_returns tested mounted paths, receipts, mismatches, output isolation")


if __name__=="__main__":
    assert sys.flags.isolated and not sys.flags.optimize
    if sys.argv[1:]==["test"]:test()
    else:action(*map(Path,sys.argv[1:4]),*sys.argv[4:6],sys.argv[6:])
