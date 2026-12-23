# Before and after

Rank = position of the first correct frame. 1 means the answer is right.

| Query | Before | Rank | After | Rank | Change |
|---|---|---|---|---|---|
| Q01 | V1 @ 59.5 s | 1 | V1 @ 55 s | 1 | same |
| Q02 | V2 @ 19 s | 1 | V2 @ 18.5 s | 1 | same |
| Q03 | V2 @ 32 s | 1 | V2 @ 34 s | 1 | same |
| Q04 | V1 @ 26 s | 1 | V1 @ 34.5 s | 1 | same |
| Q05 | V2 @ 33.5 s | 2 | V2 @ 19.5 s | 2 | same |
| Q06 | V1 @ 11 s | 1 | V1 @ 3 s | 1 | same |
| Q07 | V2 @ 2 s | 1 | V2 @ 44.5 s | 1 | same |
| Q08 | V3 @ 1.5 s | 1 | V3 @ 1.5 s | 1 | same |
| Q09 | V4 @ 35 s | 1 | V4 @ 58.5 s | 1 | same |
| Q10 | V3 @ 1 s | 1 | V3 @ 50 s | 3 | BROKEN |
| Q11 | V1 @ 17.5 s | 103 | V1 @ 11.5 s | 98 | better |
| Q12 | V3 @ 1 s | 9 | V3 @ 52 s | 3 | better |
| Q13 | V4 @ 27 s | 59 | V4 @ 13 s | 13 | better |

**Correct: 9 of 13 before, 8 of 13 after.**

## Cost

Device: mps

| | Frames | Vectors | Indexing (s) | Vectors on disk (MB) | Warm query (ms) |
|---|---|---|---|---|---|
| Before | 480 | 480 | 28.26 | 1.5 | 13.7 |
| After | 480 | 4320 | 190.87 | 13.3 | 14.9 |

## Ways to combine the scores (After index)

| Method | Correct | Wrong |
|---|---|---|
| full | 9 of 13 | Q05, Q11, Q12, Q13 |
| crop | 8 of 13 | Q05, Q10, Q11, Q12, Q13 |
| average (used) | 8 of 13 | Q05, Q10, Q11, Q12, Q13 |
