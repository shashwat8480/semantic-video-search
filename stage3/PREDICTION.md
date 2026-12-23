# Checkpoint 3: prediction, written before running the experiment

**Problem:** the system always answers FOUND, so it should fail all 4 queries that have no match.

**Two kinds of rule to compare**
1. Score rules: reject when the SigLIP score is low, or barely above the average frame.
2. Second opinion: a small vision-language model looks at the top 3 moments and says how sure it is that
   the picture shows everything in the description.

**Predictions**
- Score rules will be weak. A wrong answer has already scored higher (0.129) than a right one (0.092).
- The second opinion will separate present from absent better, because it can notice one wrong detail.
- It will be much slower per query, and it will wrongly reject some real matches with small details.

**Fair test:** cut-offs are chosen on 30 practice queries (`calibration_queries.json`, 15 present and
15 absent), then tested on the 20 official queries. Both sets use the same 4 videos, so this tests new
questions, not new footage.
