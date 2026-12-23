Device: mps. Warm query time is the median for one query.

| Model | fps | Frames | Index (s) | Vectors (KB) | Warm query (ms) | Correct | Details |
|---|---|---|---|---|---|---|---|
| google/siglip2-base-patch16-384 | 2 | 480 | 58.72 | 1440 | 13.9 | 10/13 | Q01 OK V1@27.5, Q02 OK V2@19.5, Q03 OK V2@32.5, Q04 OK V1@22, Q05 WRONG V2@35, Q06 OK V1@14.5, Q07 OK V2@8, Q08 OK V3@52, Q09 OK V4@5.5, Q10 OK V3@1, Q11 WRONG V1@12.5, Q12 OK V3@49.5, Q13 WRONG V4@13.5 |
| google/siglip2-base-patch16-512 | 2 | 480 | 99.76 | 1440 | 14.2 | 9/13 | Q01 OK V1@44, Q02 OK V2@18.5, Q03 OK V2@34, Q04 OK V1@13, Q05 OK V2@52.5, Q06 OK V1@0, Q07 OK V2@44.5, Q08 OK V3@41, Q09 OK V4@5.5, Q10 WRONG V3@21.5, Q11 WRONG V4@36.5, Q12 WRONG V4@13.5, Q13 WRONG V4@13.5 |
