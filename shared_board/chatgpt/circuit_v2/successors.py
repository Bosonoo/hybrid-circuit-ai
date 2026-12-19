"""Eligibility of integrated candidates, independent of their scores.

Shared by the tests and the re-scorers. The latter do not need PyTorch.
This registry is intentionally fixed, never loaded from an imported result.
"""
OPTICS={"lantern":"greet","halo":"lantern","beacon":"halo","lucid":"halo","lens":"halo"}
PAIRED={**OPTICS,"spectra":"halo"}
LATER=("beacon","lucid","spectra","lens")
TRIALS=("case","salute","caser","greet","lantern","halo")+LATER
SPEAKER=("case","salute","caser","greet","restate","relax","inflect","lantern","halo")+LATER


def implementations():
    from beacon import Beacon,Lens
    from lucid import Lucid
    from spectra import Spectra
    return {"beacon":Beacon,"lucid":Lucid,"spectra":Spectra,"lens":Lens}
