"""Same passive, pinned downloader for the second registered practice mix."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parent))
import books_source as public

EXTRA={
    "long":(("zai-org/LongWriter-6k","0db15c0624f19d63e2efe1021595af933cc5b6cc"),"long.jsonl",149216252,"baac20a6fe9fc9d8ad600c8f1e98214f4b9590d810c9c9c875237d57b8342f52"),
    "craft":(("stindardlogic/creative-writing-sft-50k","37bba4ae4f1f8ff244d734c3c385b12ae9e2891e"),"creative-writing-sft-50k.jsonl",69829678,"c8809e0971ea2037337a81306a52aed514221165f70ce95845f83742d508d707"),
    "daily":(("AIMadeSimpleResearch/simple-everyday-conversations","7d0fc8907a2fb3031aafa4ffce2076ba104864b7"),"data/train-00000-of-00001.parquet",10577277,"9ab227b784e6ef79f8560efbd214aaa7c6973c9746c1ab9a58ccc0f46d9abbb7"),
    "dailydev":(("AIMadeSimpleResearch/simple-everyday-conversations","7d0fc8907a2fb3031aafa4ffce2076ba104864b7"),"data/validation-00000-of-00001.parquet",730858,"6040a9d361e12e141438475ea0e5cf2e23866efaf764efa772855d0de99708e3"),
    "simpleread":(("SimpleStories/SimpleStories","e63b8adc3b1a1bdc7cac5b500d150b71346b0628"),"data/test-00000-of-00001.parquet",16838557,"24a513732fd6c1158e33a6130e3977749ae13d583948e5a2198ed53235e29bec"),
    "simple":(("SimpleStories/SimpleStories","e63b8adc3b1a1bdc7cac5b500d150b71346b0628"),"data/train-00000-of-00007.parquet",238015938,"ca33531b99f3bebb4125e82f56017c223a4900331b55bcf7cde1b0f750d88fd4"),
}


def activate():
    public.SOURCES.update(EXTRA)


if __name__=="__main__":
    activate()
    for k in EXTRA:
        if not public.location(k).exists():
            public.receive(k)
        print(k,public.check(k).stat().st_size,flush=True)
