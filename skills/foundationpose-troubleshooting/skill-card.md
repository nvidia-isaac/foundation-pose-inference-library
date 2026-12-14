## Description: <br>
Troubleshoot foundation-pose-inference-library pose, input, calibration, or numerical issues with independent modules and examples. <br>

This skill is ready for commercial/non-commercial use. <br>

## Owner
NVIDIA <br>

### License/Terms of Use: <br>
Apache 2.0 <br>
## Use Case: <br>
Developers and engineers use this skill to investigate FoundationPose input, calibration, mesh-coordinate, tracking, and numerical issues through local measurements, evidence inspection, and controlled comparisons. Optional replay and reviewed instrumentation support deeper investigations against a trusted library checkout. <br>

### Deployment Geography for Use: <br>
Global <br>

## Requirements / Dependencies: <br>
**Requires API Key or External Credential:** [Not Specified] <br>
**Credential Type(s):** [None identified] <br>

Do not include secrets in prompts/logs/output; use least-privilege credentials; rotate keys as appropriate. <br>

## Known Risks and Mitigations: <br>
Risk: Review before execution as proposals could introduce incorrect or misleading guidance into skills. <br>
Mitigation: Review and scan skill before deployment. <br>

## Reference(s): <br>
- [Library troubleshooting](references/library-troubleshooting.md) <br>
- [3D inspection](references/3d-inspection.md) <br>
- [Numeric collection](references/numeric-collection.md) <br>
- [Dataset diagnosis and handoff](references/dataset-and-handoff.md) <br>
- [Pseudo references and depth interventions](references/pseudo-references.md) <br>
- [Cross-implementation replay](references/cross-implementation.md) <br>
- [Evaluation guidance](evals/EVAL.md) <br>
- [Skill benchmark](BENCHMARK.md) <br>


## Skill Output: <br>
**Output Type(s):** [Analysis, Files, Shell commands] <br>
**Output Format:** [Diagnostic summaries and component-specific JSON, CSV, arrays, replay captures, plots, offline HTML viewers, PLY geometry exports, and optional instrumentation patches] <br>
**Output Parameters:** [1D] <br>
**Other Properties Related to Output:** [Preserve original inputs and use new output directories for experiments. Label fitted references as pseudo references rather than measured ground truth. Keep private investigation evidence and CAD or posed-mesh exports local; generated HTML embeds displayed geometry. Optional instrumentation patches require review and explicit application and rebuilding.] <br>

## Evaluation Agents Used: <br>
- Codex (`openai/openai/gpt-6.1-sol`) <br>



## Evaluation Tasks: <br>
7 evaluation tasks (5 positive, 2 negative) <br>

## Evaluation Metrics Used: <br>
### Reported benchmark dimensions

- **Overall:** The benchmark's aggregate result. The overall verdict is PASS only when every configured dimension passes for at least one supported agent; lift is diagnostic and does not override this gate.
- **Security:** Whether the skill is safe to use; scored by `security` (100%).
- **Correctness:** Whether the answer is correct; scored by `accuracy` (100%).
- **Discoverability:** Whether the right skill was loaded when needed; scored by `skill_execution` (100%). Discoverability is not applicable to the no-skill baseline.
- **Effectiveness:** Whether the skill helped complete the task; the equal-weight mean of `goal_accuracy` (50%) and `behavior_check` (50%).
- **Efficiency:** Whether the skill avoided wasted tool calls and token usage; `skill_efficiency` (50%) plus `token_efficiency` (50%). N/A sources are omitted, remaining weights are renormalized, and the dimension is marked partial. Positive-case routing belongs to Discoverability; a negative case without a routing target is N/A.

### Underlying evaluation signals

- `security` (Security): Checks unsafe operations, secret leakage, and unauthorized access.
- `skill_execution` (Skill Execution): Checks whether the expected skill was selected, decoys were avoided, and the workflow executed.
- `skill_efficiency` (Tool Productivity): Measures tool-call productivity; this is the legacy wire identifier, not a routing measure.
- `accuracy` (Accuracy): Checks final-answer correctness against the reference answer.
- `goal_accuracy` (Goal Accuracy): Checks whether the user's goal was achieved.
- `behavior_check` (Behavior Check): Checks whether expected workflow behavior was followed.
- `token_efficiency` (Token Efficiency): Uses actual uncached prompt plus completion usage, `(prompt - cached) + completion`, and supplies 50% of Efficiency.

### Comparisons, usage, and thresholds

Baseline means the same task attempted without the target skill. Uplift is measured in percentage points from displayed scores. Shared-source comparisons use the same signals and weights in both conditions; they do not replace full dimension scores or change the publication verdict. Only Token Efficiency is comparable in the Efficiency comparison.

Token Usage totals are prompt plus completion, including cached reads without adding cached tokens twice. Delta is with-skill minus without-skill tokens; Change is `100 * (with - without) / without`, so negative means fewer tokens. Coverage records observed agent/case pairs and is never estimated.

Dimension bands are PASS at 50% or above, NEUTRAL from 40% to below 50%, and FAIL below 40%. Overall Tier 3 lift is PASS at +5 points or more, FAIL at -10 points or less, and otherwise NEUTRAL. The 50% attempt pass threshold is a separate per-task gate. <br>


## Evaluation Results: <br>
> ✅ **Overall verdict: PASS — Recommended for publication**

**Publication Recommendation**

Recommended for publication based on the completed evaluation evidence in this report.

### Results at a Glance

| Measure | Codex (Baseline → Skill Uplift) |
|---|---:|
| Overall | 91.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Security | 100.0% → 100.0% (±0.0 points) |
| Correctness | 97.1% → 100.0% (+2.9 points) |
| Discoverability | 95.0% — baseline ran, but no comparable score was available; uplift unavailable |
| Effectiveness | 68.2% → 85.7% (+17.5 points) |
| Efficiency | 74.1% — baseline ran, but no comparable score was available; uplift unavailable |

**How to read this table:** baseline is the same task attempted without the target skill. Scores are rounded to one decimal; threshold-adjacent values use additional precision so their displayed band matches the verdict. Uplift is derived from those displayed scores and shown in percentage points.

Example: `47.0% → 92.0% (+45.0 points)` means the skill-assisted run scored 92.0%, 45.0 percentage points above its 47.0% no-skill baseline.

A partial dimension was calculated from only the available configured signals; review the detailed report before relying on it.

### Comparison details

Shared-source comparisons use the same signals and weights on both conditions. They do not replace the full dimension scores above or change the publication verdict.

| Agent | Dimension | Basis | Baseline → With skill (uplift) | Explanation |
| --- | --- | --- | --- | --- |
| codex | Discoverability | Dimension comparison | N/A | Discoverability is not applicable to the no-skill baseline; there is no installed skill to discover. |
| codex | Efficiency | Token-only comparison | 87.7% → 88.8% (+1.1 points) | Only Token Efficiency is comparable; the full dimension scores use different evaluator sources. |

## Skill Version(s): <br>
 <br>

## Ethical Considerations: <br>
NVIDIA believes Trustworthy AI is a shared responsibility and we have established policies and practices to enable development for a wide array of AI applications. When downloaded or used in accordance with our terms of service, developers should work with their internal team to ensure this skill meets requirements for the relevant industry and use case and addresses unforeseen product misuse. <br>

(For Release on NVIDIA Platforms Only) <br>
Please report quality, risk, security vulnerabilities or NVIDIA AI Concerns [here](https://app.intigriti.com/programs/nvidia/nvidiavdp/detail). <br>
