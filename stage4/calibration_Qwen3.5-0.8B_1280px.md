# Choosing a rejection rule

Verifier: Qwen/Qwen3.5-0.8B, version 2fc06364715b967f1860aea9cf38778875588b17, mps, 2.57 s per picture, 3 pictures per query, 1280 px wide.

Cut-offs chosen on 30 practice queries. Tested on the 24 official ones.

| Signal | Separation (practice) | Cut-off | Absent rejected (test) | Present kept (test) | Kept and right moment (test) |
|---|---|---|---|---|---|
| similarity: SigLIP score of the best frame | 0.57 | 0.110 | 1 of 4 | 13 of 20 | 10 of 20 |
| stand_out: best score minus the average score of all frames | 0.50 | 0.095 | 1 of 4 | 6 of 20 | 6 of 20 |
| verify_1: verifier's yes-probability for the best frame | 0.87 | 0.355 | 4 of 4 | 18 of 20 | 15 of 20 |
| verify_k: highest yes-probability among the top moments | 0.87 | 0.380 | 4 of 4 | 18 of 20 | 15 of 20 |
