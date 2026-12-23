Device: mps. Warm query time is the median for one query.

| Model | fps | Frames | Index (s) | Vectors (KB) | Warm query (ms) | Correct | Details |
|---|---|---|---|---|---|---|---|
| google/siglip2-base-patch16-384 | 1 | 240 | 28.7 | 720 | 12.4 | 10/13 | Q01 OK V1@59, Q02 OK V2@19, Q03 OK V2@32, Q04 OK V1@22, Q05 WRONG V2@35, Q06 OK V1@14, Q07 OK V2@8, Q08 OK V3@52, Q09 OK V4@55, Q10 OK V3@1, Q11 WRONG V1@12, Q12 OK V3@50, Q13 WRONG V4@13 |
| google/siglip2-base-patch16-384 | 2 | 480 | 50.72 | 1440 | 12.2 | 10/13 | Q01 OK V1@27.5, Q02 OK V2@19.5, Q03 OK V2@32.5, Q04 OK V1@22, Q05 WRONG V2@35, Q06 OK V1@14.5, Q07 OK V2@8, Q08 OK V3@52, Q09 OK V4@5.5, Q10 OK V3@1, Q11 WRONG V1@12.5, Q12 OK V3@49.5, Q13 WRONG V4@13.5 |
