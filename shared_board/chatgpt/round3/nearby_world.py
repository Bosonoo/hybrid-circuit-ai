"""R3FINDR. The same conditions and a new image formation challenge."""
from pathlib import Path
import sys
import torch
import torch.nn.functional as F

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from find_world import make_case,gallery as gallery_first,ordered,axis,AT,N

CODE="R3FINDR"
SALTS=(564569,943357)
STYLES=("plain","mixed","nearest","extra","soft")


def gallery(w,salt,k,turn):
    page=gallery_first(w,salt,"mixed" if k=="soft" else k,turn)
    if k!="soft":
        return page
    # Simulated camera softness over the *whole* colour image. Neither
    # the registered gallery slots nor the user's requested name enter.
    raw=page.pixels.permute(0,3,1,2)
    blurred=F.avg_pool2d(raw,3,1,1,count_include_pad=False)
    return page._replace(pixels=(.55*raw+.45*blurred).permute(0,2,3,1).contiguous())
