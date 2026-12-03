# Agent skill validation and publication

## Source and installation

The release-facing skill is
[`skills/foundationpose-troubleshooting`](../skills/foundationpose-troubleshooting/SKILL.md).
Keep that path stable: the NVIDIA skills catalog registers each individual skill
directory. `.agents/skills` points to `../skills` for local agent discovery.
The skill name and its directory name must stay identical.

To install directly from this repository once the skill is merged:

```bash
npx skills@latest add nvidia-isaac/foundation-pose-inference-library \
  --skill foundationpose-troubleshooting
```

Verify that the target agent can load the installed skill. A catalog installation
contains the skill's helpers and references; it does not contain the product
source, built library, CUDA, model weights, or private datasets. Source-level
investigations need a separate checkout at the revision being diagnosed.

## Validate a change

Install the CPU helper dependencies in a virtual environment, then run:

```bash
SKILL=skills/foundationpose-troubleshooting
python3 -m pip install -r "$SKILL/scripts/requirements.txt"
PYTHONDONTWRITEBYTECODE=1 python3 -m unittest discover -s "$SKILL/scripts" -p 'test_*.py' -v
skillevaluator tier3 validate "$SKILL" --strict
skillevaluator validate "$SKILL" --external --tiers 1
```

Use [SkillEvaluator](https://docs.nvidia.com/skills/skillevaluator) for the
publishing checks. A scan that is incomplete because of network, provider, or
scanner setup is not a pass. Resolve findings or obtain a documented review
through the publishing process before submission.

The [evaluation guide](../skills/foundationpose-troubleshooting/evals/EVAL.md)
defines a small CI smoke set and separate extended GPU tests. Run both Claude
Code and Codex with and without the skill, retain the evidence, and record the
models and runtime. Unit tests and dataset validation do not establish agent
quality or an NVSkills verification result.

## One-time repository setup

1. Have the NVSkills CI service maintainers explicitly onboard
   `nvidia-isaac/foundation-pose-inference-library` and allow the `main` base
   branch. Confirm that the `nvidia-isaac` owner is supported; being an NVIDIA
   product repository does not substitute for service registration.
2. Install the `nv-skills-ci` GitHub App with access to this repository and
   permission to push generated artifacts to the PR branch.
3. Add the NVCARPS-provided `NVSKILLS_CI_DISPATCH_TOKEN` as an Actions secret
   on the base repository, or make an approved organization secret available.
4. Merge [the request workflow](../.github/workflows/request-nvskills-ci.yml)
   into `main` before requesting validation of a skill PR. For initial setup,
   use a separate workflow-only PR so the unsigned skill does not have to be
   merged just to enable CI. Copy the complete
   [current NVIDIA template](https://github.com/NVIDIA/skills/blob/main/.github/workflows/request-nvskills-ci.yml)
   when the service announces an update.
5. After a completed run, require
   `request / require-nvskills-ci / require-nvskills-ci` in the `main` branch
   ruleset/protection (verify the exact check name in the run). Retain existing
   branch protections. Skill changes need fresh validation before merging.

PR #8 uses a branch in this base repository, so it uses the App signing flow.
Fork support is a separate service opt-in and is not needed for this PR.

## Validate, sign, and merge a skill PR

Complete the team's IP review, scope approval, dependency review, and license
confirmation before public publication. This repository uses Apache-2.0, and
the skill declares that license. Do not infer new release approval from the
presence of a license file. `CONTRIBUTING.md` includes DCO v1.1; use
`git commit -s` for contributions.

A base-repository maintainer or admin reviews the skill changes and comments
`/nvskills-ci` on the PR. The pipeline scans and evaluates the content, then
pushes `BENCHMARK.md`, `skill-card.md`, and `skill.oms.sig` through its trusted
signing flow. Review the successful status, underlying results, and generated
artifacts; retain the signature commit. Do not hand-author substitute trust
artifacts. Request a fresh run after any skill-content change, including edits
to headers or evaluations.

## Register the signed skill in NVIDIA/skills

After the signed content is merged to this repository's `main`, submit a
separate signed-off PR to `NVIDIA/skills` adding
`components.d/foundation-pose-inference-library.yml`:

```yaml
name: FoundationPose Inference Library
repo: nvidia-isaac/foundation-pose-inference-library
description: >-
  Diagnose FoundationPose registration errors, tracking drift, RGB-D inputs,
  and numerical differences with controlled replay and visualization tools.
links:
  discussions: false
skills:
  - path: skills/foundationpose-troubleshooting/
    catalog_dir: foundationpose-troubleshooting
```

This file belongs in the catalog repository, not this product repository.
Follow the current [components.d schema](https://github.com/NVIDIA/skills/blob/main/components.d/README.md):
one entry points directly to one skill, with `SKILL.md` at that path's root.
Do not register the parent `skills/` directory for a new component. The default
source branch is `main`; the catalog tracks it continuously rather than
publishing a separate skill directory per product release. Catalog README
tables are generated automatically.

After catalog sync, verify the skill content and generated artifacts in
`NVIDIA/skills/skills/foundationpose-troubleshooting/`, then test a customer
installation in a scratch project:

```bash
npx skills@latest add nvidia/skills --skill foundationpose-troubleshooting --yes
```

Confirm agent discovery in both Claude Code and Codex, and run a representative
request. Revisit the skill, references, and eval cases on product releases, then
repeat validation and signing whenever published content changes.
