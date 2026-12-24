# Early selection during registration

The default schedule refines every hypothesis for all requested rounds, then
scores the full batch once. Early selection trades a smaller refinement
workload for an earlier decision. A candidate that would have won after the
last round may be discarded. This can change both the pose and the tracking
seed. Both early selection and the optional fallback are off by default.

| 252 hypotheses, five rounds | RefineNet crops | ScoreNet passes |
| --- | ---: | ---: |
| Default | 1,260 | 1 |
| Select after round 3 | 758 | 1 |
| Select after round 4 | 1,009 | 1 |
| Select after round 3 and trigger fallback | 1,262 | 2 |

**Score thresholds need separate validation.** If selection happens at round
three, the score ranks the round-three candidate. The returned pose and the
tracking seed include all five refinements. On a fallback, the score comes
from the final full-batch ranking. A single score threshold can therefore
have different behavior across these paths.

## Single object

```python
est.set_early_selection(3)
initial = est.register(first_masked_frame, n_refine=5)
tracked = est.track(next_frame, n_refine=2)

# A fresh mask for the same instance in a continuous sequence.
refresh = est.register(masked_frame, n_refine=5, fallback_rotation_deg=90)
if refresh.fallback_used:
    print("Full batch rescored after round five")

# Independent registrations never consult the previous pose.
other = est.register(other_masked_frame, n_refine=5)
est.set_early_selection(0)  # Restore full refinement for subsequent calls.
```

Use fallback only if the last successful registration or tracking call
provides a meaningful orientation for this instance. The angle applies to
one call. Omit it when changing instances, after a break in the sequence,
or on an unrelated image. A normal registration starts a fresh track.

The estimator refines a copy of the early winner. If its final rotation
differs from the previous rotation by **more than** the supplied angle,
the estimator finishes the remaining rounds on the saved pool and scores
the pool again. The full winner always replaces the tentative pose, even
when it still implies a large change. This lets a new registration correct
an old error. Only the accepted pose seeds tracking. A retry can take longer
than stock registration.

- The selection round persists until changed. Zero disables it and negative
  rounds are invalid. One hypothesis or a round at or beyond `n_refine`
  uses the default schedule.
- The angle must be finite and strictly between 0° and 180°. Without an
  existing seed or active early selection there is no retry.
- Disable CUDA graph capture to enable early selection. Custom renderers
  and inference runners must support batch size one.
- Rebuild the library to use the new APIs. Python can run the default
  schedule with an older library.

## Native and group APIs

In C++, use `setEarlySelection(3)` followed by `registerFrame`. For a
same-instance refresh, call `registerFrameWithFallback` with the angle after
the intrinsics. Its optional final `bool*` reports whether a retry occurred.

In C, call `fp_set_early_selection(handle, 3, error, sizeof(error))`.
Use `fp_register_frame_with_fallback` for a refresh, passing the angle
after the hypothesis count and an optional `int*` after the result pointer.
Check the return code before reading either output. Existing C configuration
and result structures keep their layouts.

Group registration supports per-object early selection only. Use
`group.set_early_selection("part", 3)` with a unique `ObjectSpec.name` before
or after group creation, or configure a borrowed `fp_group_handle` in C.
For two remaining rounds use `RegisterOptions(n_refine=5, ...)`. The group
default of three rounds leaves no work to save when selecting at round three.

See the [benchmark protocol and results](../benchmarks/POLICIES.md) and
[regression tests](../tests/README.md#early-selection).
