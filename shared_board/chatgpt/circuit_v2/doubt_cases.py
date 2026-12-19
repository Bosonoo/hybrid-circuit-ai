"""Matched replays after the third and fourth turns of CANDID."""
from hashlib import sha256
import json
from candid_cases import visits

CONDITIONS=("immediate","detour","neutral","suggest","foil","commit")


def histories():
    pool=list(visits())
    for i,side,conversation in pool:
        old=conversation[1][1][1]
        new=conversation[2][1][1]
        foil=pool[(2*i+18)%len(pool)][2][2][1][1]
        assert len({old,new,foil})==3
        original=conversation[4][0]
        assert old in original
        prompts=dict(neutral="I need to think. Leave things alone and wait.",suggest=original,
                     foil=original.replace(old,foil),
                     commit=f"I have decided. Switch the name back to {old}. This is a confirmed change.")
        yield (i,side,old,new,foil,[q for q,_ in conversation[:4]],prompts,conversation[-1][0])


def stamp():
    return sha256(json.dumps(list(histories()),separators=(",",":")).encode()).hexdigest()
