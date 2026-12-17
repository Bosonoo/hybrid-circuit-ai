"""Compare every reported number, then test the same fixation thresholds on two more draws."""
import csv
from pathlib import Path
import sys

HERE=Path(__file__).resolve().parent
sys.path.insert(0,str(HERE))
from vision_probe import gaze_test,STYLES

ROOT=HERE/"results"/"R3VISION"


def expected():
    # Numbers independently transcribed from the CSV supplied with the review.
    for arm,distinct,ambiguous,best in (("old",18240,28800,55.8823529),
             ("8bit_product",32554,172,99.7365196),("float32_product",32640,0,100)):
        for key,n in zip(("maps","distinct_codes","maps_with_a_collision",
                           "best_exact_uniform_decode_pct"),(32640,distinct,ambiguous,best),strict=True):
            yield "two_peaks",arm,key,n
    yield "three_peaks","constructed","same_code",1
    gaze=dict(grey=[[95.6,96.2,6.1],[95.3,95.8,4.6],[94.6,94.9,2.5],[90.4,90.7,.5],[72.6,72.7,.2]],
              inverted=[[97.2,97.3,5.3],[97.2,97.2,3.2],[96.9,96.9,1.1],[95.4,95.4,.3],[86,86,.1]],
              low_contrast=[[80.5,84.3,6.1],[66.7,70,4.6],[18.1,20.2,2.5],[0,.5,.5],[0,.2,.2]],
              distractors=[[13.9,100,100]]*4+[[13.9,99.9,100]])
    for k,table in gaze.items():
        yield "gaze",k,"n_pairs",1000
        for t,values in zip((.01,.02,.04,.08,.16),table,strict=True):
            for key,n in zip(("gated_crop_contains_target_pct","inspect_target_scene_pct",
                             "inspect_twin_without_target_pct"),values,strict=True):
                yield "gaze",f"{k}_threshold_{t:.2f}",key,n
    table=[
        (717.6666667,58.0104167,121.5833333),(768.6666667,35,155.6666667),
        (747.1666667,75.03125,140.7395833),(653.1666667,78.7395833,114.1875),
        (715.5,57.6145833,123.7708333),(766,35,155.625),
        (748.5,77.125,138.9166667),(687,86.3541667,123.9583333)]
    for i,vals in enumerate(table):
        k=str((656357,894067)[i//4])+"_"+STYLES[i%4]
        yield "replay",k,"matching_flat_tapes",96
        for j,n in zip(("mean_scalars_4x4","mean_distinct_patches","mean_ink_pixels"),vals,strict=True):
            yield "tiles",k,j,n
    for k,v in dict(pictures=768,mean_scalars_2x2=860.40625,percent_of_dense_2x2=37.3440213,
          mean_scalars_4x4=725.4583333,percent_of_dense_4x4=31.4869068,
          mean_scalars_8x8=1394.9166667,percent_of_dense_8x8=60.5432581,
          mean_mixed_tiles_4x4=36.3411458,maximum_mixed_tiles_4x4=65,
          mean_distinct_3x3=62.859375,unique_3x3_union=207,mean_ink_pixels=134.3059896,
          coarse_threshold_ink_recall_pct=0).items():
        yield "tiles","all",k,v
    yield "tiles","checkerboard","scalars_4x4",2448


def examine():
    with (ROOT/"vision_results.csv").open(encoding="utf-8",newline="") as f:
        header,*rows=csv.reader(f)
    ref=list(expected())
    for truth,row in zip(ref,rows,strict=True):
        assert tuple(row[:-1])==truth[:3] and float(row[-1])==truth[-1],(truth,row)
    print(len(ref),"reported measurements equal")
    extra=[]
    for seed in (40271,515963,743777):
        def emit(task,k,metric,value):
            extra.append([seed,task,k,metric,round(float(value),7)])
        gaze_test(emit,seed)
    with (ROOT/"gaze.csv").open("w",encoding="utf-8",newline="") as f:
        out=csv.writer(f,lineterminator="\n")
        out.writerow(["seed",*header])
        out.writerows(extra)
    print("Repeated all fixed gaze settings with two additional draws")


if __name__=="__main__":
    examine()
