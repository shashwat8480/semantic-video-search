# Before and after

Rank = position of the first correct frame. 1 means the answer is right.

| Query | Before | Rank | After | Rank | Change |
|---|---|---|---|---|---|
| Q01 | V1 @ 59.5 s | 1 | V1 @ 27.5 s | 1 | same |
| Q02 | V2 @ 19 s | 1 | V2 @ 19.5 s | 1 | same |
| Q03 | V2 @ 32 s | 1 | V2 @ 32.5 s | 1 | same |
| Q04 | V1 @ 26 s | 1 | V1 @ 22 s | 1 | same |
| Q05 | V2 @ 33.5 s | 2 | V2 @ 35 s | 3 | worse |
| Q06 | V1 @ 11 s | 1 | V1 @ 14.5 s | 1 | same |
| Q07 | V2 @ 2 s | 1 | V2 @ 8 s | 1 | same |
| Q08 | V3 @ 1.5 s | 1 | V3 @ 52 s | 1 | same |
| Q09 | V4 @ 35 s | 1 | V4 @ 5.5 s | 1 | same |
| Q10 | V3 @ 1 s | 1 | V3 @ 1 s | 1 | same |
| Q11 | V1 @ 17.5 s | 103 | V1 @ 12.5 s | 133 | worse |
| Q12 | V3 @ 1 s | 9 | V3 @ 49.5 s | 1 | fixed |
| Q13 | V4 @ 27 s | 59 | V4 @ 13.5 s | 19 | better |

**Correct: 9 of 13 before, 10 of 13 after.**

## Cost

Device: mps

| | Model | Frames | Vectors | Indexing (s) | Vectors on disk (MB) | Warm query (ms) |
|---|---|---|---|---|---|---|
| Before | google/siglip2-base-patch16-256 | 480 | 480 | 28.26 | 1.5 | 12.3 |
| After | google/siglip2-base-patch16-384 | 480 | 480 | 55.28 | 1.5 | 12.8 |
