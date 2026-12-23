# Before and after

| | Before | After |
|---|---|---|
| False matches rejected | 0 of 4 | 4 of 4 |
| Genuine matches lost (answered NOT_FOUND) | 0 of 16 | 2 of 16 |
| Genuine matches with the right moment | 12 of 16 | 12 of 16 |
| **All correct** | 12 of 20 | 16 of 20 |

| Query | Before | | After | |
|---|---|---|---|---|
| Q01 | V1 @ 27.5 s | right | V1 @ 27.5 s | right |
| Q02 | V2 @ 19.5 s | right | V2 @ 17 s | right |
| Q03 | V2 @ 32.5 s | right | V2 @ 30.5 s | right |
| Q04 | V1 @ 22 s | right | V1 @ 27.5 s | right |
| Q05 | V2 @ 35 s | wrong moment | V2 @ 51.5 s | right |
| Q06 | V1 @ 14.5 s | right | V1 @ 27.5 s | right |
| Q07 | V2 @ 8 s | right | NOT_FOUND | lost |
| Q08 | V3 @ 52 s | right | V3 @ 42.5 s | right |
| Q09 | V4 @ 5.5 s | right | V4 @ 39 s | right |
| Q10 | V3 @ 1 s | right | V3 @ 6 s | right |
| Q11 | V1 @ 12.5 s | wrong moment | NOT_FOUND | lost |
| Q12 | V3 @ 49.5 s | right | V3 @ 52.5 s | wrong moment |
| Q13 | V4 @ 13.5 s | wrong moment | V4 @ 4 s | wrong moment |
| Q14 | V3 @ 1 s | false match | NOT_FOUND | rejected |
| Q15 | V1 @ 8.5 s | right | V1 @ 8.5 s | right |
| Q16 | V2 @ 21 s | false match | NOT_FOUND | rejected |
| Q17 | V1 @ 19.5 s | right | V1 @ 19.5 s | right |
| Q18 | V4 @ 17 s | false match | NOT_FOUND | rejected |
| Q19 | V4 @ 13.5 s | wrong moment | V4 @ 51.5 s | right |
| Q20 | V1 @ 27.5 s | false match | NOT_FOUND | rejected |
