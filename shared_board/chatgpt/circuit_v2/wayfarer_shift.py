"""Seeded 24-form exposure, fixed before fitting."""
import random
N=24
SEED=4963127


def schedule(seed):
    r=random.Random(SEED+seed)
    starts=[r.sample(range(N),N)for _ in range(300)]
    return [[[v[(a+shift)%N]for v in starts]for a in range(N)]for shift in (0,1)]
