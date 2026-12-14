"""HC. Compare an order-insensitive normal fit with a continued update."""
from associations import Links

FLOOR = .25


def update(k,v,g,links,floor=FLOOR):
    p,m = links
    x = k[:,:,None]
    proj = p @ x
    gain = (g/(.025+g*(proj*x).sum(1)))[:,:,None]
    step = gain*proj
    if floor:
        direction = proj + floor*x
        rate = (g/(.025+g*(direction*x).sum(1)))[:,:,None]
        step = rate*direction
    innovation = v[:,None] - k[:,None] @ m
    return Links(p-(gain*proj) @ proj.transpose(1,2),m+step @ innovation)
