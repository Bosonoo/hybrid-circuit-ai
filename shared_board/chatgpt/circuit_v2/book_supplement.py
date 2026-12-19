"""Verified optional training sources. Only passive text, private local storage."""
from pathlib import Path
import argparse
import sys
sys.path.insert(0,str(Path(__file__).resolve().parent))
import books_source as public

EXTRA={
    "turntrain":(("styfeng/TinyDialogues","2ee0b671a0780584130337b0138b7adec21836e2"),"tinydialogue_train_ordered.txt",141294602,"ce7b4a757d23ae22fac27f12724c4a2467a32e6d89f1cf8e5ba801f069865687"),
    "turnheld":(("styfeng/TinyDialogues","2ee0b671a0780584130337b0138b7adec21836e2"),"tinydialogue_val_ordered.txt",25376876,"9ce903171cfc42963c3c3e6bbc2fcb04af5d50e653729086d9d2c92aaa526bdb"),
    "novelty0":(("ajibawa-2023/Children-Stories-Collection","fcd0d59c4970106f980ac9185928e0cfad82e4db"),"Children-Stories-0-Final.json",344470994,"f0f9505a7f2eb3bc1432cf7dc40b713e222ea341b1ef0fd9b42a64c3f28d4f1a"),
    "novelty1":(("ajibawa-2023/Children-Stories-Collection","fcd0d59c4970106f980ac9185928e0cfad82e4db"),"Children-Stories-1-Final.json",345688358,"94de71b1dd264967932829bb4af32aa017fd615f750c60648acc372e004b57e5"),
    "novelty2":(("ajibawa-2023/Children-Stories-Collection","fcd0d59c4970106f980ac9185928e0cfad82e4db"),"Children-Stories-2-Final.json",343465939,"c9de21fdb52a27445f4cdadf76c0a52afba827723c00cc219ca0b1b3dcbc6778"),
    "novelty3":(("ajibawa-2023/Children-Stories-Collection","fcd0d59c4970106f980ac9185928e0cfad82e4db"),"Children-Stories-3-Final.json",345014755,"c18602d1ba1f54f1ba5eec6b23493d0a3c2b6d2717ac0810e6a8767f8891f693"),
    "novelty4":(("ajibawa-2023/Children-Stories-Collection","fcd0d59c4970106f980ac9185928e0cfad82e4db"),"Children-Stories-4-Final.json",343963099,"539db3d00b7f23f009a7acc5b481e476f5fc66945d0c7f59849c02b6ef17b544"),
    "novelty5":(("ajibawa-2023/Children-Stories-Collection","fcd0d59c4970106f980ac9185928e0cfad82e4db"),"Children-Stories-5-Final.json",344070188,"57ba95da2b2e3185f43ee370ca878b3f80a700182747849c8bb120f6b582a571"),
    "novelty6":(("ajibawa-2023/Children-Stories-Collection","fcd0d59c4970106f980ac9185928e0cfad82e4db"),"Children-Stories-6-Final.json",345168032,"b04414a25394f75943adfe6a835889d4125b9d6e43f2dc1ab64492224aea20c3"),
    "novelty7":(("ajibawa-2023/Children-Stories-Collection","fcd0d59c4970106f980ac9185928e0cfad82e4db"),"Children-Stories-7-Final.json",345958407,"bf465d4ea1897fd0ad2ce52e8149ed3c3e182a72ffcb5bbae39ecac34db6dcfc"),
    "novelty8":(("ajibawa-2023/Children-Stories-Collection","fcd0d59c4970106f980ac9185928e0cfad82e4db"),"Children-Stories-8-Final.json",345424431,"e843ac4653f8f3ddbae198f885ebe93c06c445f711b75d733b11d1e28150b890"),
    "novelty9":(("ajibawa-2023/Children-Stories-Collection","fcd0d59c4970106f980ac9185928e0cfad82e4db"),"Children-Stories-9-Final.json",342061037,"e5b7f877e91e533e457a8967f3e5eb966daa0e48e8aa5d715018419f65dd6331"),
}


def activate():
    public.SOURCES.update(EXTRA)


if __name__=="__main__":
    cli=argparse.ArgumentParser()
    cli.add_argument("keys",choices=list(EXTRA),nargs="+")
    activate()
    for k in cli.parse_args().keys:
        public.receive(k)
        print(k,public.check(k).stat().st_size,flush=True)
