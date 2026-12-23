Device: mps. Warm query time is the median for one query.

| Model | fps | Frames | Index (s) | Vectors (KB) | Warm query (ms) | Correct | Details |
|---|---|---|---|---|---|---|---|
| openai/clip-vit-base-patch16 | 1 | 120 | 8.25 | 240 | 8.0 | 4/5 | Q01 OK V1@45, Q02 OK V2@21, Q03 OK V2@34, Q04 OK V1@37, Q05 WRONG V2@34 |
| openai/clip-vit-base-patch16 | 2 | 240 | 13.44 | 480 | 6.9 | 4/5 | Q01 OK V1@45, Q02 OK V2@20.5, Q03 OK V2@34, Q04 OK V1@37, Q05 WRONG V2@20.5 |
| openai/clip-vit-base-patch16 | 4 | 480 | 23.75 | 960 | 6.9 | 4/5 | Q01 OK V1@20.767, Q02 OK V2@20.5, Q03 OK V2@32.267, Q04 OK V1@37, Q05 WRONG V2@20.5 |
| google/siglip2-base-patch16-256 | 1 | 120 | 8.11 | 360 | 13.9 | 5/5 | Q01 OK V1@8, Q02 OK V2@19, Q03 OK V2@32, Q04 OK V1@26, Q05 OK V2@58 |
| google/siglip2-base-patch16-256 | 2 | 240 | 13.57 | 720 | 13.8 | 4/5 | Q01 OK V1@59.5, Q02 OK V2@19, Q03 OK V2@32, Q04 OK V1@26, Q05 WRONG V2@33.5 |
| google/siglip2-base-patch16-256 | 4 | 480 | 24.85 | 1440 | 14.4 | 4/5 | Q01 OK V1@55.267, Q02 OK V2@19, Q03 OK V2@32.267, Q04 OK V1@25.767, Q05 WRONG V2@34.767 |
