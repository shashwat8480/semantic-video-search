# Choosing a rejection rule

Verifier: Qwen/Qwen3.5-0.8B, version 2fc06364715b967f1860aea9cf38778875588b17, mps, 2.57 s per picture, 3 pictures per query.

Cut-offs chosen on 30 practice queries. Tested on the 20 official ones.

| Signal | Separation (practice) | Cut-off | Absent rejected (test) | Present kept (test) | Kept and right moment (test) |
|---|---|---|---|---|---|
| similarity: SigLIP score of the best frame | 0.57 | 0.110 | 1 of 4 | 10 of 16 | 7 of 16 |
| stand_out: best score minus the average score of all frames | 0.50 | 0.095 | 1 of 4 | 5 of 16 | 5 of 16 |
| verify_1: verifier's yes-probability for the best frame | 0.86 | 0.380 | 4 of 4 | 12 of 16 | 10 of 16 |
| verify_k: highest yes-probability among the top moments | 0.88 | 0.380 | 4 of 4 | 14 of 16 | 12 of 16 |
