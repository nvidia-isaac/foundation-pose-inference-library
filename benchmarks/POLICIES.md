# Measuring early selection

Compare stock, the default settings, early selection after round three or
four, and a same-instance fallback during periodic re-registration. Use the same GPU model, weights, precision, TensorRT plans,
RGB-D frames and visible instance masks. Give each run a separate directory.

## Prepare the comparison

Follow the [benchmark setup](README.md) using `scripts/download_bop_ycbv.sh video`.
Build stock and this revision in separate trees with identical build options.
Copy the stock shared library into this checkout at
`benchmarks/results/stock.so` using `cp -L` to follow symlinks.
Use this checkout's benchmark runner for both builds. The runner prints
the resolved library path, the library's build banner and the selected
runtime settings. The stock banner is a fixed string. Check the runtime
settings for the renderer and precision used in a given run.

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

## Registration

```bash
# Default, object-specific hypothesis caps.
benchmark_pose capped-stock "$stock" --mode register
benchmark_pose capped-early "$new" --mode register --early-selection 3

# Fixed budget for every object.
reg=(--mode register --no-use-symmetry-hypothesis-counts)
benchmark_pose stock    "$stock" "${reg[@]}"
benchmark_pose disabled "$new"   "${reg[@]}"
benchmark_pose round3   "$new"   "${reg[@]}" --early-selection 3
benchmark_pose round4   "$new"   "${reg[@]}" --early-selection 4
```

Compare stock and disabled poses and scores by scene, image and object.
Read BOP19 Average Recall (AR) from `eval_official/*/*/scores_bop19.json`
and median and p95 latency from `timing_ycbv_register.json` under
`by_type.register`. These timings exclude loading frames and preparing
estimators. BOP CSV times sum all objects in one image.

## Tracking after repeated registration

Supply a fresh mask every 30 frames to measure the effect of changing the
tracking seed. This schedule belongs to the benchmark. The estimator never
requests extra masks.

```bash
refresh=(--mode tracking --track-all-frames --save-trajectories
         --no-use-symmetry-hypothesis-counts --re-register-every 30)
benchmark_pose refresh-stock "$stock" "${refresh[@]}"
for round in 3 4; do
    benchmark_pose "refresh-$round" "$new" "${refresh[@]}" --early-selection "$round"
    ./run_dev.sh run --rm test benchmarks/compare_tracking.py \
        --bop_path /work/data/BOP_datasets --stock "$out/refresh-stock" \
        --candidate "$out/refresh-$round" --output "$out/stock-vs-$round.json"
done
benchmark_pose refresh-fallback "$new" "${refresh[@]}" \
    --early-selection 3 --fallback-rotation-deg 90
./run_dev.sh run --rm test benchmarks/compare_tracking.py \
    --bop_path /work/data/BOP_datasets --stock "$out/refresh-stock" \
    --candidate "$out/refresh-fallback" --output "$out/stock-vs-fallback.json"
```

The fallback angle applies to refreshes only. A first registration has no
prior pose. When enabled, each trajectory records a boolean `fallback_used`
per frame. Check `groups.all.candidate_fallbacks` against `groups.all.refreshes`.
Use `registration_ms` for the cost of all registration calls, including
initial seeds and retries, and `tracking_ms` for ordinary tracker steps.
Check the mean and p95 separately. Retrying can cost more than stock.

AR uses BOP keyframes. Each `trajectories/<scene>_<object>.npz` contains
every frame from frame 1 through the last selected keyframe. The comparison
requires identical targets and registration schedules. It uses the default
target manifest and reports tracking latency separately from registration.

For each adjacent pair, compare the predicted camera-frame rotation change
`R_current @ R_previous.T` with the ground-truth change. Count an angular
error above 90° as a jump when true motion is at most 10° and visibility
is at least 10% in both frames. Report symmetric and asymmetric objects
separately using the YCB-V model metadata.

With `--resume`, the timing JSON restores predictions and timings together,
even if CSV export was interrupted. The benchmark replays incomplete
trajectories from frame 1. Use a fresh directory if settings or selected
targets change, or if an older checkpoint lacks predictions.

## YCB-V results

These runs cover 4,123 targets in 12 scenes. Each run used an H100 80 GB,
TF32, CUDA 13.2, TensorRT 10.16, the built-in renderer, CUDA graphs off,
the same weights and cached engines, and ground-truth visible masks.
Stock rows reuse the baseline from `c527b7a` on the same targets. The
reference evaluation used VisPy and BOP toolkit `2d81ebd`. That revision
predates some launcher options, so we ran its error and scoring scripts
separately. The commands above target the toolkit in the benchmark setup.

| Registration | Hypotheses | BOP19 AR (%) | Median (ms) | p95 (ms) |
| --- | --- | ---: | ---: | ---: |
| Stock | Default caps | 91.548 | 145.45 | 148.40 |
| Round 3 | Default caps | 91.680 | 96.42 | 98.30 |
| Stock | 252 | 91.613 | 145.43 | 147.86 |
| New build, disabled | 252 | 91.613 | 145.68 | 147.62 |
| Round 3 | 252 | 91.752 | 96.65 | 98.25 |
| Round 4 | 252 | 91.766 | 120.94 | 122.47 |

With 252 hypotheses, all 4,123 exported poses and scores matched stock when
early selection was disabled. Against stock, median latency fell 33.5% with
round three and 16.8% with round four. The AR changes were small.

For tracking, all runs used 252 hypotheses, five registration refinements,
two tracking refinements and a new registration every 30 frames. We compared
92,787 eligible steps across 55 tracks, including 819 re-registrations on
14 symmetric tracks and 2,250 on 41 asymmetric tracks. Median tracking time
excludes registration calls.

| Selection | Symmetric jumps | Asymmetric jumps | Total jumps | Keyframe AR (%) | Median track (ms) |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | 189 | 25 | 214 | 91.955 | 2.274 |
| Round 3 | 197 | 36 | 233 | 91.859 | 2.275 |
| Round 4 | 172 | 33 | 205 | 91.894 | 2.279 |
| Round 3 + fallback | 137 | 15 | 152 | 91.873 | 2.272 |

All counted jumps occurred at re-registration. Seven of the eleven extra
asymmetric jumps at round three came from scene 49, object 9. Of the 36
jumps, 16 were corrections from an orientation over 90° off. This is why
the fallback re-evaluates the full pool and accepts its winner even when
that winner still implies a large rotation.

The table below covers **registration calls during tracking** in milliseconds,
including 55 initial seeds and 3,070 refreshes. The fallback threshold was
90°. These timings use all frames in the saved trajectories. The keyframe
timing JSON alone misses most refreshes.

| Selection | Retries | Mean | Median | p95 | p99 |
| --- | ---: | ---: | ---: | ---: | ---: |
| Stock | 0 | 141.98 | 141.99 | 143.73 | 144.49 |
| Round 3 | 0 | 94.85 | 94.81 | 96.03 | 96.42 |
| Round 4 | 0 | 118.06 | 118.07 | 119.39 | 120.01 |
| Round 3 + fallback | 219 | 99.77 | 94.94 | 164.34 | 166.17 |

The fallback reduced mean registration latency by 29.7% relative to stock,
but raised p95. Tracking AR changed by -0.082 percentage points from
stock (paired 95% interval -0.199 to +0.007, resampling the 12 scenes
20,000 times with target counts as weights, NumPy seed 20261220).

As a sensitivity check, we kept frame 1 as the seed and shifted refreshes
from frames 31, 61, … to 16, 46, … in a separate run of the same videos.
Stock, round three and round three with fallback had 31, 29 and 12 asymmetric
jumps, with tracking AR of 91.832%, 91.734% and 91.985%, respectively.
Validate the angle and the latency tail on your own motion, masks and
refresh schedule before enabling fallback.

The dense timings precede a numerical adjustment for very small angles.
We checked both angle calculations on all 6,162 refreshes across the two
schedules. They triggered exactly the same retries at 90°.
