"""Load the original V10 simulator read-only. Never import a lane variant."""
from pathlib import Path
import hashlib
import os
import sys

BLOBS = dict(vision_draw="4596311641b10d8226f3401118cc36f95432bca9",
             vision_eye="64f8b834db18698588a3d8238f58bb942b871108",
             vision="4935b7818b632fd692a6974928e6e6560b449714")


def referee():
    root = Path(os.environ["BENCH_ROOT"]).resolve()
    assert sys.dont_write_bytecode,"Use -I -B"
    for stem,want in BLOBS.items():
        code = (root/f"{stem}.py").read_bytes().replace(b"\r\n",b"\n")
        assert hashlib.sha1(f"blob {len(code)}\0".encode()+code).hexdigest()==want,stem
    assert "hand_trace_toy" not in sys.modules and "hand_wish_toy" not in sys.modules
    sys.path.insert(1,str(root))
    import vision_draw as vd
    assert vd.raster.__module__=="vision_draw"
    assert all(Path(sys.modules[k].__file__).resolve()==root/f"{k}.py" for k in BLOBS)
    return vd
