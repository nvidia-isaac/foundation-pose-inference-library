# Symmetry stabilization

Enable this per object when two or more orientations are interchangeable for
your application. A round part with a keyed slot, a label or a required grasp
direction may need the original orientation. The library does not infer symmetry.

Stabilization defaults to off and works independently of
[early selection and the depth guard](REGISTRATION_POLICY.md). Rebuild the
native library and use the matching Python package to enable it.

## Single object

```python
# The part is unchanged by a half turn around its local Z axis.
est.set_symmetry_policy(enabled=True, symmetry_axes=["z_180"])
first = est.register(frame_with_mask)
tracked = est.track(next_frame)
again = est.register(later_frame_with_mask)  # Same instance, new global search.
print(again.pose)      # Reported object-to-camera transform.
print(again.raw_pose)  # Unadjusted estimate used to seed the next track call.

est.reset_tracking()   # New instance or unreliable history. Register next.
est.set_symmetry_policy()  # Disable stabilization.
```

The first pose is unchanged. On re-registration the estimator chooses the
object-local symmetry S that makes the rotation of `raw_pose @ S` closest to
the last reported orientation. It keeps S fixed during tracking, so real
motion between registrations is preserved. Selection never triggers a new
registration, changes the score, or feeds the adjusted pose to the networks.

A large real rotation between observations can look like a symmetry flip.
Call `reset_tracking()` after a long gap, loss of identity or change of target.
It clears both the seed and output history while preserving policies.
Changing the symmetry policy clears only the output history. Configure it once
per object, between calls. Treat pose arrays as read-only since the two fields
can share storage when disabled.

## Object coordinates and units

All axes, points and transforms refer to the original mesh frame in meters,
before the runtime centers the mesh. The default axis passes through the origin.
Choose one of these forms.

```python
# A 90-degree generator includes 90, 180 and 270 degrees.
est.set_symmetry_policy(enabled=True, symmetry_axes=["z_90"],
                        axis_point_m=[0.01, 0, 0])

# Free rotation around local Y. The continuous optimum is solved analytically.
est.set_symmetry_policy(enabled=True, symmetry_axes=["y_full"])

# An arbitrary continuous axis through a point given in millimeters by BOP.
import numpy as np

sym = model_info["symmetries_continuous"][0]
est.set_symmetry_policy(enabled=True, continuous_axis=sym["axis"],
                        axis_point_m=np.asarray(sym["offset"]) * 1e-3)

# BOP lists full row-major transforms for discrete symmetries.
transforms = np.array(model_info["symmetries_discrete"], dtype=float).reshape(-1, 4, 4)
transforms[:, :3, 3] *= 1e-3
est.set_symmetry_policy(enabled=True, symmetry_transforms=transforms)
```

The shorthand accepts one local axis (x, y or z) and either `full` or an
integer step from 2° to 180° dividing 360°. For an off-center rotation R around
a point o, the translation is `o - R @ o`. The shorthand and continuous axis
compute it automatically. Explicit transforms must already include it. Supply
the complete discrete set, up to 256 transforms. Identity is implicit.
An explicit continuous axis can accompany the discrete transforms. The library
evaluates the continuous rotation times each discrete transform.

## Multiple objects and native code

```python
group.set_symmetry_policy("fixture", enabled=True, symmetry_axes=["x_180"])
group.set_symmetry_policy("bowl", enabled=True, symmetry_axes=["z_full"])
group.reset_tracking("fixture")  # After group creation.
```

Each name must identify one object. Policies can be queued before group creation.
Skipped objects retain their history and return no raw pose. The Python group
register call expects masks for every object. After a reset, skip that object
in `track` until the next registration. C callers can pass a null mask per
object to skip it during registration.

In C++, use `FoundationPose::setSymmetryPolicy`, `rawPose()` and `resetTracking()`.
The corresponding C functions are `fp_set_symmetry_policy`, `fp_get_raw_pose`
and `fp_clear_tracking`. They also work on a borrowed `fp_group_handle`.
Check return codes and read the raw pose after a successful call on the same
handle. Existing result, configuration and group array layouts are unchanged.
