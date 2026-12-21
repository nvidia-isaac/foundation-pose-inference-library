# Comparing the optional inference policies

Use the same RGB-D frames, visible instance masks, meshes, weights, precision,
TensorRT plans and hardware for both libraries. Keep each run in its own
directory. Stock means an unmodified build from the base revision. Running
the new build with no options is a separate compatibility check.

## Prepare the two builds

Follow the [benchmark setup](README.md) with `scripts/download_bop_ycbv.sh video`.
Build stock and the proposed change in separate trees with the same build
options. Copy the stock shared library into the proposed checkout at
`benchmarks/results/stock.so` (dereference the symlink with `cp -L`).
Use the proposed checkout's benchmark script for both libraries. The examples
below use Bash and the repository's Compose services. For `--evaluate`, use
the toolkit from the download script. The older toolkit used for the reference
numbers predates the launcher's worker, device and cleanup flags.

```bash
out=/work/benchmarks/results
stock="$out/stock.so"
new=/work/build/libfoundation_pose_nvidia.so
benchmark_pose() {
    local label=$1 library=$2
    shift 2
    ./run_dev.sh run --rm bench --benchmark --library "$library" \
        --output_dir "$out/$label" --precision tf32 --n-hypotheses 252 \
        --n-refine 5 --n-track-refine 2 --prepare-estimators \
        --group-register-by-object --max-register-estimators 1 \
        --evaluate --bop-toolkit-path /work/data/BOP_datasets/bop_toolkit \
        --eval-renderer-type vispy --eval-num-workers 8 --cleanup-eval "$@"
}
```

## Independent registration

```bash
# The repository default caps the number of hypotheses per object.
benchmark_pose capped-stock "$stock" --mode register
benchmark_pose capped-both "$new" --mode register --early-selection --depth-guard

# Fix the candidate budget at 252 to isolate the policy changes.
reg=(--mode register --no-use-symmetry-hypothesis-counts)
benchmark_pose stock    "$stock" "${reg[@]}"
benchmark_pose disabled "$new"   "${reg[@]}"
benchmark_pose early    "$new"   "${reg[@]}" --early-selection
benchmark_pose guard    "$new"   "${reg[@]}" --depth-guard
benchmark_pose both     "$new"   "${reg[@]}" --early-selection --depth-guard
```

Compare the stock and disabled pose and score columns by scene, image and
object. Exclude the elapsed time column. Inspect BOP19 average recall in
`eval_official/*/*/scores_bop19.json` and per-target median and p95 in
`timing_ycbv_register.json` under `by_type.register`. BOP CSV time is the
sum across objects in one image. Timing excludes file decoding, estimator
creation and engine preparation. Report results separately for each GPU,
precision and hypothesis budget. Scores from different ranking rounds need
not be calibrated against each other.

## Tracking stability

Run ordinary tracking first. Then repeat with the same mask schedule on
both sides. In the stress test the harness supplies an extra ground-truth mask
on frames 31, 61, 91 and so on. Applications decide when to re-register.
The library never requests masks on its own.

```bash
dense=(--mode tracking --track-all-frames --save-trajectories --no-use-symmetry-hypothesis-counts)
all=(--early-selection --depth-guard --stabilize-symmetry)
benchmark_pose continuous-stock "$stock" "${dense[@]}"
benchmark_pose continuous-all "$new" "${dense[@]}" "${all[@]}"

refresh=("${dense[@]}" --re-register-every 30)
benchmark_pose refresh-stock "$stock" "${refresh[@]}"
benchmark_pose refresh-stable "$new" "${refresh[@]}" --stabilize-symmetry
benchmark_pose refresh-both "$new" "${refresh[@]}" --early-selection --depth-guard
benchmark_pose refresh-all "$new" "${refresh[@]}" "${all[@]}"

compare_tracks() {
    ./run_dev.sh run --rm test benchmarks/compare_tracking.py \
        --bop_path /work/data/BOP_datasets --stock "$out/$1" \
        --candidate "$out/$2" --output "$out/$1-vs-$2.json"
}
compare_tracks continuous-stock continuous-all
compare_tracks refresh-stock refresh-stable
compare_tracks refresh-both refresh-all
compare_tracks refresh-stock refresh-all
```

The BOP CSV contains only the selected keyframes. Each optional
`trajectories/<scene>_<object>.npz` holds every consecutive frame from
frame 1 through the last selected keyframe. It contains image IDs, reported
4×4 poses in metres, a registration flag and synchronized call times in
seconds. Use the default target manifest for the comparison script. With
`--resume --save-trajectories`, the benchmark keeps completed tracks and
replays interrupted tracks from frame 1 so their keyframes and trajectories
come from the same pass.

For adjacent frames, compute camera-frame rotation change as
`R_current @ R_previous.T`. Count a jump when the angular error of this
change relative to ground truth exceeds 90°. Both visibility fractions
must be at least 0.1 and true motion at most 10°. Compare the same steps
and registration schedule. The JSON separates symmetric objects, asymmetric
controls and re-registration events. Tracking latency uses every
non-registration call. Read accuracy alongside stability because a smooth
pose can still be wrong.

Stabilization only chooses a new equivalent orientation at re-registration.
For a single uninterrupted track, any difference in this comparison comes
from the registration policies changing the initial pose. See the
[registration](../doc/REGISTRATION_POLICY.md) and [symmetry](../doc/SYMMETRY.md)
guides for deployment limits.

## Reference comparison on YCB-V

One paired run on H100 80 GB with TF32, CUDA 13.2, TensorRT 10.16, built-in
CUDA rendering and CUDA graphs off. Stock was built from `c527b7a`. Each
row used the same weights, cached engines and ground-truth visible masks
over 4,123 targets in 12 scenes. AR is BOP19 average recall in percent
(BOP toolkit `2d81ebd`, VisPy). Timing is per object in milliseconds.

| Registration | Hypotheses | AR (%) | Median | p95 |
| --- | --- | ---: | ---: | ---: |
| Stock | Default caps | 91.548 | 145.45 | 148.40 |
| Early + guard | Default caps | 91.672 | 96.70 | 98.62 |
| Stock | 252 | 91.613 | 145.43 | 147.86 |
| New build, options off | 252 | 91.613 | 145.45 | 147.91 |
| Early | 252 | 91.752 | 96.67 | 98.25 |
| Guard | 252 | 91.613 | 145.56 | 147.87 |
| Early + guard | 252 | 91.744 | 96.74 | 98.36 |

With default caps the median fell 33.5%. The AR change was small
(+0.124 percentage points). A paired scene bootstrap interval included zero
(95%, −0.007 to +0.219, 20,000 resamples). With 252 hypotheses all exported
poses and scores matched stock when the options were off. The guard alone
did not improve YCB-V AR. Adding it to early selection reduced AR on two targets.

With one registration, stock and all three options both had zero jumps
in 92,787 eligible steps. Their keyframe AR was 90.327% and 90.276%.
With a fresh registration every 30 frames, the same 55 tracks included
819 eligible re-registrations on 14 symmetric tracks and 2,250 on 41
asymmetric tracks. Median tracking time excludes registrations.

| Every 30 frames | Symmetric jumps | Asymmetric jumps | Total jumps | AR (%) | Median track (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | 189 | 25 | 214 | 91.955 | 2.274 |
| Stabilization only | 4 | 25 | 29 | 91.957 | 2.275 |
| All three options | 4 | 34 | 38 | 91.864 | 2.277 |

Stabilization alone kept the asymmetric controls unchanged. Enabling the
registration options too added nine jumps on those controls. The test uses
known instances and ground-truth masks. It does not measure recovery after
losing an object or performance with a mask detector.
