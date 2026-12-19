"""Eligibility of integrated candidates, independent of their scores.

Shared by the tests and the re-scorers. The latter do not need PyTorch.
This registry is intentionally fixed, never loaded from an imported result.
"""
OPTICS={"lantern":"greet","halo":"lantern","beacon":"halo","lucid":"halo","lens":"halo","bifocal":"spectra"}
PAIRED={**OPTICS,"spectra":"halo","bifocal":"lens"}
LATER=("beacon","lucid","spectra","lens","bifocal")
TRIALS=("case","salute","caser","greet","lantern","halo")+LATER
SPEAKER=("case","salute","caser","greet","restate","relax","inflect","lantern","halo")+LATER


def implementations():
    from beacon import Beacon,Lens,Bifocal
    from lucid import Lucid
    from spectra import Spectra
    return {"beacon":Beacon,"lucid":Lucid,"spectra":Spectra,"lens":Lens,"bifocal":Bifocal}
