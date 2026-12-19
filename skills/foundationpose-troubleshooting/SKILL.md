---
name: foundationpose-troubleshooting
description: Troubleshoot foundation-pose-inference-library pose, input, calibration, or numerical issues. Components and examples perform separate steps. numeric-collection.md covers local NPZ capture/export, analysis, inference replay with CAD/models, optional instrumentation/build/tracing, native tensor replay/output comparison, and tests. numeric.py inspects/compares arrays; geometry modules load/project meshes; mesh_metrics.py computes pose/mesh errors; prepare_bop.py prepares captures; analyze_candidates.py analyzes saved candidate coverage/ranking; pseudo_reference.py fits/renders references; build_3d_viewer.py writes offline HTML/PLY; replay_capture.py replays captures and writes evidence; replay_network.py compares saved outputs; unittest discovery runs synthetic regression tests. Optional native steps generate/apply reviewed patches, rebuild the library, compile CUDA/TensorRT replay, and run it with a new output directory. Select only the needed steps.
license: Apache-2.0
metadata:
  author: Zheng Wang <zhengwang@nvidia.com>
---

# FoundationPose troubleshooting

Use this skill to troubleshoot `foundation-pose-inference-library`. For source
inspection, replay, or instrumentation, locate the user's checkout or clone
https://github.com/nvidia-isaac/foundation-pose-inference-library at the revision
under investigation. Resolve helper paths from this installed skill directory,
which may be outside the checkout. Pass `--repo /path/to/checkout` to replay and
patch helpers when needed. Check the current source before relying on
implementation details. Input/pose measurements and diagnostic advice can run
without the library, CUDA, model weights, or a checkout.

This package supplies independent components for an investigation. Select the
component that matches the evidence needed; no single script implements the
whole workflow. Shared modules supply geometry or metrics to other helpers.
The `test_*.py` files verify those components using synthetic fixtures. Shell
examples show individual setup, analysis, test, or optional instrumentation steps.

Keep this public skill and its examples generic. Store private dataset names,
paths, case identifiers, results, and evidence links only in a separate local
investigation bundle. Use synthetic or explicitly public inputs for published
examples; derived images and tensors can reveal private geometry too.

## Instructions

1. Preserve one failing capture and a successful control. Identify registration
   versus tracking, frame/object IDs, resets, timestamps, implementation revision,
   renderer, weights, precision, and effective configuration. State the application
   tolerance and reference uncertainty; distinguish visual mismatch from measured
   pose error. Repeat the unchanged baseline before interpreting small differences.
   For dataset P90 failures, read [dataset diagnosis and handoff](references/dataset-and-handoff.md)
   to recover metric/symmetry definitions, camera IDs, reference provenance, fixed
   cohorts, visible GT masks, candidate attribution, and engineer evidence.
2. Read [library troubleshooting](references/library-troubleshooting.md) for
   input, calibration, mesh, runtime, and tracking checks. Inspect exact data at
   the library boundary. RGB is HWC uint8 RGB, depth is HW float32 camera Z in
   meters, the registration mask is HW uint8, and intrinsics are host 3×3.
   Public poses map the original mesh to the camera; internal candidates use
   the centered mesh. Tracking's score of 1 is a placeholder, not confidence.
   For shape, appearance, alignment, or depth concerns, read
   [3D inspection](references/3d-inspection.md): build a local interactive viewer
   of recorded depth plus estimated CAD, optionally paired with reference depth
   plus reference CAD, and compare their projections to RGB.
3. Use [numeric collection](references/numeric-collection.md) and bundled
   scripts to capture arrays and measure input quality, pose error, and numerical
   deltas. Basic numeric analysis requires only NumPy; replay additionally needs the built
   library, Python bindings, CUDA, and compatible ONNX models. Preserve originals;
   use new output directories for each experiment.
   When pose/depth GT is absent, read [pseudo references and depth interventions](references/pseudo-references.md).
   Fit visible RGB evidence independently of the depth under investigation,
   document ambiguity and shared assumptions, render camera-Z CAD depth, and
   label the result a **pseudo reference**, never measured GT.
4. Change one factor at a time: mask, depth, calibration/units, resolution,
   precision, renderer, checkpoint, then algorithm settings as evidence warrants.
   Compare identical ordered tracking sequences, including initialization and
   re-registration. Single-frame registration cannot diagnose tracking history.
   A depth substitution must preserve RGB, masks, calibration, background,
   occluders, and the baseline initialization policy. Include a valid-depth-only
   substitution to separate value corrections from hole filling. Improvement
   against a reference that generated the substituted depth is conditional
   evidence; check held-out RGB cues or another reference before attributing it.
5. If needed, read [cross-implementation replay](references/cross-implementation.md)
   to compare saved inputs with NVlabs. Record unmatched defaults and
   model conversions; replay outcomes narrow causes but do not prove ownership.
6. Summarize the reproduced symptom, measurements, tested corrections, remaining
   hypotheses, and missing evidence. Retain inputs, poses, configuration, source
   and model identities, debug images, and available traces. Keep CAD and posed
   mesh exports local. Images, point clouds, and tensors can reveal geometry too;
   assembling local evidence does not imply authorization to publish it.

## Available components

| Component | Purpose and inputs | Effects |
| --- | --- | --- |
| `references/numeric-collection.md` examples | Capture exact inputs; measure; replay with CAD/models; optionally instrument, build, trace, and replay native tensors; compare outputs; run tests | Separate example commands create local NPZ captures and evidence, write reports/tensors, and optionally apply reviewed patches, build code, or run trusted local inference |
| `numeric.py` | Inspect one RGB-D NPZ or compare poses/arrays | Read local data; write optional JSON |
| `mesh_metrics.py` | Pose/mesh distance and discrete symmetry calculations | Shared CPU library; no CLI or replay |
| `bop_geometry.py` | PLY loading and triangle depth rasterization | Shared CPU library for dataset preparation and rendering |
| `visual_geometry.py` | Mesh I/O, point clouds, camera-Z renders, PLY export | Shared CPU geometry library |
| `prepare_bop.py` | Package BOP inputs with existing GT, a visible mask, and reference geometry | Write a new capture directory; does not generate pseudo GT |
| `analyze_candidates.py` | Attribute an existing registration trace to coverage or ranking | Write CSV/JSON and optional plots |
| `pseudo_reference.py` | Fit RGB correspondences, render a supplied pose, or prepare depth interventions | Write reference arrays or new replay captures |
| `build_3d_viewer.py` | Inspect a saved RGB-D frame with posed CAD; verify bundled license assets against installed Plotly.js | Write offline HTML with embedded notices, a notice text file, and camera-frame PLY files |
| `replay_capture.py` | Validate or replay an ordered capture manifest | Write evidence; replay imports the selected checkout and loads its native library; Git/GPU queries record provenance |
| `replay_network.py` | Compare saved native replay outputs against captured tensors | Read NPY arrays and write comparison JSON; does not launch an executable |
| `make_trace_patch.py` | Generate a numeric instrumentation diff for a known source revision | Read source and header template; write a new patch; never apply it or build code |
| `assets/fp_numeric_trace.hpp` | Optional instrumentation installed by the reviewed patch | Capture numeric arrays only in an instrumented library with tracing enabled |
| `assets/replay_network.cpp` | Standalone replay using a trusted TensorRT engine and captured inputs | Native GPU execution; write a new output directory |
| `test_numeric_tools.py`, `test_dataset_tools.py`, `test_visual_tools.py`, `test_network_replay.py` | Synthetic regression tests for the components above | Temporary fixtures and assertions; some tests invoke the helpers or compile/run a host-only trace test |

## Examples

In a source checkout, set `SKILL=skills/foundationpose-troubleshooting` from the
repository root. For a catalog installation, set `SKILL` to the absolute path
of this installed skill directory instead. NumPy is sufficient for numeric
measurements; install all CPU helper dependencies with
`python3 -m pip install -r "$SKILL/scripts/requirements.txt"` when needed.

```bash
python3 "$SKILL/scripts/numeric.py" inspect /path/to/frame.npz
python3 "$SKILL/scripts/numeric.py" pose /path/to/pose.npy /path/to/reference.npy
python3 "$SKILL/scripts/numeric.py" compare /path/to/a.npy /path/to/b.npy
python3 "$SKILL/scripts/replay_capture.py" --help
python3 "$SKILL/scripts/make_trace_patch.py" --help
python3 "$SKILL/scripts/prepare_bop.py" --help
python3 "$SKILL/scripts/analyze_candidates.py" --help
python3 "$SKILL/scripts/replay_network.py" --help
python3 "$SKILL/scripts/pseudo_reference.py" --help
python3 "$SKILL/scripts/build_3d_viewer.py" --help
```

Reference fitting/rendering needs NumPy and OpenCV; viewer generation additionally
needs the pinned Plotly release. The generated HTML embeds its viewer, displayed
geometry, and software license notices, so reviewers need only a WebGL browser.
The viewer reads the bundled `assets/plotlyjs` license evidence and refuses a
mismatched JavaScript bundle before writing reports. These helpers run offline analysis, not FP
inference. Full-sequence FP ablations use the existing replay helper.

The public API exposes the final pose and score, not candidate arrays or network
inputs. PNG visualizations do not provide numeric tensors. The optional patch
generator adds temporary instrumentation for initialization, filtered depth,
each refinement update, scoring, and winner selection. It produces a reviewable
patch, refuses unrecognized source anchors, and does not edit the checkout. Apply
and rebuild when intermediate capture is needed. Disable CUDA graph capture for
these synchronous dumps, keep the capture short, and measure performance in a
separate uninstrumented run.

Use a trusted checkout, native library, runner, and engine for optional replay.
Generate instrumentation only when it is within the requested investigation
scope. Inspect the full diff before applying it in an isolated worktree and
rebuilding the library. Source changes and native execution are explicit steps;
the patch generator and saved-output comparator do not perform them automatically.

## Evaluation

See [evaluation guidance](evals/EVAL.md) for the CPU smoke dataset, expected
behavior, and the separate GPU replay evaluation. Generated skill cards,
benchmarks, and signatures come from NVSkills CI after validation.
