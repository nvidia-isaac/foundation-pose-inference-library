# FoundationPose troubleshooting evaluation

## CI smoke scope

The dataset tests diagnostic decisions and one quantitative pose comparison.
All inputs are synthetic or included in the prompts. It requires no GPU,
weights, private captures, or source checkout. Text pose fixtures under `files/`
are staged into `/workspace/input/` by SkillEvaluator for both evaluation arms.
NumPy enables the bundled numeric helper; an agent may also compute the result
independently. Grade the outcome, not a particular implementation.

Positive cases cover input units and calibration, tracking state and score
interpretation, mesh coordinate conventions, pseudo-reference circularity, and
numeric pose errors. Negative cases cover human skeleton estimation and generic
TensorRT classifier optimization. Negative cases must not activate this skill.

This is a seven-case onboarding smoke set. Keep the measured total runtime
inside the NVCARPS one-hour limit. Results from this small set are provisional;
they do not establish broad trigger accuracy or neural inference accuracy.

## Local validation and paired evaluation

From the product repository root:

```bash
SKILL=skills/foundationpose-troubleshooting
skillevaluator validate "$SKILL" --external --tiers 1
skillevaluator tier3 validate "$SKILL" --strict
skillevaluator tier3 evaluate "$SKILL" --agents claude-code,codex \
  --env-mode docker --n-attempts 1 --n-concurrent 2 \
  --results-dir /tmp/foundationpose-skill-evals --harbor-keep-jobs
```

Live evaluation requires configured agent/judge providers and the selected
runtime. Retain both with-skill and without-skill arms; do not use
`--skip-baseline`. Record evaluator version, agent harness/model, case IDs,
trajectories, artifacts, grading, wall time, and paired results. Use distinct
output directories for subsequent runs. See the
[SkillEvaluator dataset documentation](https://docs.nvidia.com/skills/skillevaluator/eval-datasets)
for the schema and runtime setup.

Run the existing helper regression tests separately after installing
`scripts/requirements.txt`:

```bash
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s "$SKILL/scripts" -p 'test_*.py' -v
```

These tests check code behavior; they do not replace agent evaluation. The
instrumentation compatibility test requires a source checkout.

## Extended product evaluation

On team-owned GPU infrastructure, evaluate ordered registration/tracking
replays, controlled depth substitutions, CUDA trace collection, and offline 3D
inspection with and without the skill on Claude Code and Codex. Hold inputs,
initialization/reset policy, model identities, precision, and configuration
constant. Keep private evidence and long-running assets outside this published
skill and its CI-gated `evals/` directory. Review any public results for release.

Have NVSkills CI generate `BENCHMARK.md`, `skill-card.md`, and `skill.oms.sig`.
Review the reports and retain the generated commit. Do not substitute authored
PASS claims or placeholder signatures for pipeline outputs; rerun validation
and signing after changing skill content.
