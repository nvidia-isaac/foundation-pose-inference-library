# Registration policies

Two switches change how registration selects one pose. Both default to off.
They keep the RGB-D input, mask, model weights and tracking loop unchanged.
Choose them per object and validate with the depth sensor and masks used in deployment.

## Early selection

With 252 hypotheses and five rounds, the default runs RefineNet on 1,260
pose crops. Early selection runs three rounds on all 252 poses, runs ScoreNet
once on all 252, then refines only the selected pose twice. This reduces the
refinement workload to 758 crops. Peak batch size stays the same.

This saves work on registration. A candidate that would overtake the winner
in the last two rounds can be lost. A single hypothesis or three or fewer
rounds keep their original scoring schedule. CUDA graph capture must be off
when enabling early selection. Custom backends must support batch size one.

## Depth guard

When several identical objects touch, the best-scoring pose can cover the
wrong instance. At scoring time, check every candidate against the same
mask and the original depth image. This check can run after round three
with early selection, or after the final round on its own.

1. Sample a 96 × 96 window centered on the mask bounding box. Its side is
   1.3 times the longer box dimension, with at least one image pixel per step.
   Map each sample back into each candidate's existing camera-space XYZ render.
2. Count measured target pixels **T**, visible model pixels **V**, and pixels
   **A** where the target and model agree in depth. Ignore missing measurements.
   A surface behind a closer measurement by more than the tolerance is occluded.
   The tolerance is the larger of 10 mm and 3% of mesh diameter.
3. Compute support as `2A / (T + V)`. Keep the network winner if initialization
   had no valid depth, there are fewer than 32 measured target samples, or its
   support is at least 0.40.
4. Otherwise, consider candidates with support at least 0.55, at least 0.25
   above the winner, and within 0.05 of the highest support. Choose the highest
   neural score among them. If none qualify, keep the original winner.

This uses the existing scorer renders and GPU workspace. It adds no render,
model call or host synchronization. The check depends on aligned RGB, depth
in meters, a correctly scaled mesh and a mask for the intended instance.
Incorrect masks or systematic depth errors can favor the wrong pose. A low
support value alone never rejects a registration. The check cannot distinguish
exactly symmetric orientations or correct an error shared by every candidate.

## Usage

```python
# Replace the settings on an existing Estimator.
estimator.set_registration_policy(early_selection=True, depth_guard=True)
result = estimator.register(frame, n_refine=5)
estimator.set_registration_policy()  # Restore both defaults.

# For MultiObjectEstimator, use the unique ObjectSpec.name.
group.set_registration_policy("part", depth_guard=True)
```

For multi-object early selection, set `RegisterOptions(n_refine=5, ...)`
when constructing the group. The group default of three rounds leaves no
remaining refinement to save.

In C++ call `estimator.setRegistrationPolicy(true, true)`. In C use
`fp_set_registration_policy(handle, 1, 1, error, sizeof(error))` and check
for a zero return code. The same setter works on a borrowed `fp_group_handle`.
Configure between calls on a handle. Older native libraries can still be used
with the default Python settings.

The reported score belongs to the selected candidate at scoring time. It can
be lower than the largest neural score and precedes any final singleton rounds.
Treat it as a ranking value within that candidate set. The returned pose and
the tracking seed both include all refinement rounds.

See the [paired benchmark instructions](../benchmarks/README.md#compare-registration-policies)
and the [registration tests](../tests/README.md#registration-policies).
