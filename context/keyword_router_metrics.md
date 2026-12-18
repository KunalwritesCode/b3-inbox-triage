# Keyword router — scorecard

| Set | Fraud missed | OOS auto-routed | Misroutes / auto-routed | Auto-routed | Cost / 1,000 | Result |
|---|---:|---:|---:|---:|---:|---|
| Training | 209/639 (32.7%) | — | 1,422/6,198 (22.9%) | 77.4% | Rs 62,044 | Fail: T1, T3, T5 |
| Validation | 64/160 (40.0%) | 2/100 (2.0%) | 353/1,572 (22.5%) | 74.9% | Rs 70,693 | Fail: T1, T3, T5 |
| Field A | 26/90 (28.9%) | — | 30/261 (11.5%) | 72.5% | Rs 151,078 | Fail: T1, T3, T5 |
| Field B | 2/5 (40.0%) | 0/5 (0.0%) | 7/19 (36.8%) | 44.2% | Rs 106,233 | Fail: T1, T3, T4, T5 |
| **Frozen test** | **84/240 (35.0%)** | **9/300 (3.0%)** | **547/2,418 (22.6%)** | **71.5%** | **Rs 59,593** | **Fail: T1, T3, T5** |

Bank limits: fraud missed ≤1.67%; OOS auto-routed ≤10%; misroutes ≤3%; auto-routed ≥70%; cost <Rs 12,000 per 1,000. Frozen test is the acceptance result; other sets are diagnostic.
