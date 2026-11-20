# Router retraining reports

One report per retraining round (newest last). Macro-F1, champion → candidate.

| Round | Candidate | Champion | New holdout | Original test | Gate | Action |
|---|---|---|---|---|---|---|
| 1 | [v2](router_v2.md) | v1 | 0.9181 → 0.9383 | 0.9975 → 0.9975 | eligible | promoted to champion (v1 kept as 'previous' for rollback) |
| 2 | [v3](router_v3.md) | v2 | 0.9791 → 0.9791 | 0.9975 → 0.9950 | rejected | champion v2 retained |
