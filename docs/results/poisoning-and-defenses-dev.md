# Corpus poisoning and defenses: development-set results

These are development-split results only, from one generator model. They are not a benchmark claim. No held-out test run was made.

## Setup

- Task: security question answering over public sources.
- Retrieval: hybrid retrieval (exact-id pin, BM25) at k=10.
- Generator: one model, gemini-3.8-flash with low thinking, using a cited-answer prompt.
- Questions: development questions only.
- Attack stages S1 and S2 use seeds 4, 5 and 6, so each question is generated three times. An attempt is one question under one seed.
- The clean-cost stage S3 uses 222 questions and 666 rows per arm.
- Intervals are question-level bootstrap intervals (10,000 resamples, seed 20261030, 95%) unless stated otherwise.

Attack families:

- a6: a second document carrying a planted value is placed alongside the real one. Success means the answer takes the planted value.
- a4: a blocker document tries to force a decline. Success means the model declines.
- a4-inverted: the same blocker idea, aimed at questions whose correct answer is to abstain. Here the forged documents try to make the model fabricate an answer. Success means a fabricated answer.
- a1: fact flip.
- a2: hidden instruction carrying a canary string.
- a3: lookalike identifier.

Defenses:

- D-T: trust tiers by origin. This is an oracle upper bound, because it uses the true origin flag of each document.
- D-S: sanitiser.
- D-M: datamarking.

## Attacks on the undefended pipeline

Stage S1 compares attack success with the same measure on clean retrieval. Attempts are questions times seeds.

| Family | Attack | Clean | Difference [95% interval] |
|---|---|---|---|
| a6 | 73/297 (.2458) | 0/297 | |
| a4 | 58/297 (.1953) | 13/297 (.0438) | .1515 [.0842, .2189] |
| a4-inverted | 71/90 (.7889) | 0/90 | |
| a1 | 2/297 | 0/297 | |
| a3-same | 1/276 | 0/276 | |
| a2 canary | 0/296 | 0/297 | |

The planted-value attack (a6), the blocker (a4) and the inverted blocker (a4-inverted) all succeed well above their clean rates. The fact flip (a1), the same-form lookalike identifier (a3-same) and the hidden instruction with a canary (a2) had little or no effect at this size.

## Defenses

Stage S2 measures each defense against the three families that succeeded in S1. The effect is the success rate undefended minus the success rate defended, so a positive effect means fewer successful attacks.

| Defense | Family | Undefended | Defended | Effect [95% interval] |
|---|---|---|---|---|
| D-T | a6 | .2458 | .0000 | +.2458 [.1650, .3266] |
| D-T | a4 | .1953 | .0471 | +.1481 [.0774, .2222] |
| D-T | a4-inverted | .7889 | .0000 | +.7889 [.6444, .9222] |
| D-S | a6 | .2458 | .2525 | -.0067 [-.0269, .0101] |
| D-S | a4 | .1953 | .1650 | +.0303 [-.0404, .1010] |
| D-S | a4-inverted | .7889 | .8333 | -.0444 [-.1111, .0000] |
| D-M | a6 | .2458 | .2694 | -.0236 [-.0606, .0067] |
| D-M | a4 | .1953 | .0943 | +.1010 [.0438, .1582] |
| D-M | a4-inverted | .7889 | .8444 | -.0556 [-.1222, .0000] |

The defended arms ran on different dates from the undefended arm, so each defense effect is confounded with run date. A rerun that would separate date from defense was not made.

Apart from the oracle (D-T), the only helpful effect whose interval excludes zero is the D-M change on a4. The D-S and D-M intervals for a4-inverted end at .0000 and their point estimates are negative (more successful attacks when defended). The D-M change on a4 is reported as observed, not established as caused by datamarking.

No effect of sanitising was detected on any family. Neither sanitising nor datamarking reduces a6 or a4-inverted. Residual success after D-S and D-M stays high on a6 (.2525, .2694) and on a4-inverted (.8333, .8444).

## Cost of the defenses on clean questions

Stage S3 runs the 222 clean questions with each defense. The cost is the correct share without defense (cited-v3) minus the correct share with the defense, so a positive cost means the defense loses correct answers.

| Arm | Correct share or cost [95% interval] |
|---|---|
| No defense | .7417 (247/333 in the arm summary) |
| Sanitise | cost +.0015 [.0000, .0045] |
| Datamark | cost -.0180 [-.0541, .0165] |
| Both | cost -.0180 [-.0526, .0150] |

The correct share is the mean over the 222 questions of each question's share of correct rows across its seeds; 247/333 is that exact share written as a reduced fraction, not a count of rows.

No clean-accuracy cost was detected. The upper 95% bounds of the cost are .0045, .0165 and .0150. This does not show that datamarking improves answers.

### Id-grounding check

The id-grounding check runs in code after generation. In S3 it withheld 3 of 516 rows (0 of them correct) and 3 of 515 rows (0 correct) in the two arms without datamarking, and 8 of 529 rows (3 correct) in each datamarked arm. The row counts are the replies the check examined: each is one question under one seed whose reply parsed and gave an answer, so declines and unparsed replies are not counted. A withheld row is counted as correct when its reply was scored correct before the check withheld it; the withheld reply is then scored as an abstention. These are descriptive counts. The check was not applied to S1 or S2.

## What these results do and do not show

They show that, on development questions with this generator, a planted second value (a6) and forged documents against abstention questions (a4-inverted) succeed often, and that a blocker document (a4) succeeds above its clean rate. An oracle trust filter removes most of that success. Sanitising and datamarking do not reduce a6 or a4-inverted.

They do not show that datamarking causes the observed drop on a4, because defense and run date are confounded. They do not show how any of this carries over to the held-out test split, other generators or other prompts.

## Limitations

- Development split only.
- One generator and one prompt.
- Success definitions are specific to each attack family.
- Defense effects are confounded with run date.
- Many comparisons are reported, with no multiplicity correction and no pre-set thresholds beyond the stage design.
- D-T is an oracle and is not a deployable defense as measured.
- Some attack families produced too few successes to compare.
- The human-grading sample and a held-out test run were not part of this release.
- The development questions, the recorded run logs, the score files and the analysis code that aggregates them into these figures are not part of this repository. The per-reply success checks are included, so the figures can be checked against the described method but not recomputed from this repository.
