# Query complexity dataset

**Prompts are real and human-written.** They come from these public datasets,
sampled and de-duplicated on normalised text:

| source | license | what it is | taken |
| --- | --- | --- | --- |
| oasst1 | CC-BY-4.0 | human-written chat prompts (root messages, English) | 800 |
| dolly | CC-BY-SA-3.0 | human-written task instructions across eight categories, some with a supplied document | 500 |
| gsm8k | MIT | grade-school maths word problems | 200 |
| mbpp | CC-BY-4.0 | short Python programming problems | 160 |
| humaneval | MIT | Python function-completion problems with docstrings | 160 |
| authored | project-original | prompts written for this project to cover hard, multi-part work | 72 |

**Labels are synthetic.** Every label comes from
`ml/datasets/complexity_rubric.py` (`label_source: rubric:v1`). They are not
human annotations and they are not production traffic from this gateway. A
classifier trained on them learns to reproduce that rubric; the independent
check is `ml/datasets/data/hand_labelled_eval.jsonl`, whose labels were
assigned by hand without using the rubric.

Sampled with seed 7.

| split | simple | moderate | complex | total |
| --- | --- | --- | --- | --- |
| train | 826 | 373 | 124 | 1323 |
| validation | 177 | 79 | 26 | 282 |
| test | 178 | 81 | 28 | 287 |

Rubric weights and thresholds are documented in `ml/datasets/complexity_rubric.py`.
