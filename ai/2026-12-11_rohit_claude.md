# Claude Code session, 11 December 2026

**Who, tool, model, purpose:** Rohit (Baseline and Operating-Point Owner), Claude Code with Claude Sonnet 5.5: score field sample B and the frozen test, record results, list and close open issues.

## Prompts sent (as typed)

1. "there is field_b.csv run the baseline on that and record the results in the required places"
2. "did you find the field Bdata now"
3. "run the keyword router on field b as well and make a list of all the issues existing currently"
4. "19 training texts also appear in the frozen test."
5. "run keyword and baseline on frozen_test and record results", then the choice "Commit first, then run"
6. "what are the outstanding issues that exist currently"
7. "execute action fros 1 to 5 , 13 to 16 , 17 to 22"

## What the answers did (faithful summary)

- Scored field B with the saved baseline and the keyword router, and recorded the results.
- Measured the effect of the 19 overlapping texts by retraining without them: validation cost Rs 2,046 to Rs 2,051.
- Ran each system once on the frozen test and recorded the results.
- Listed open issues and closed those that did not need another person.

## What was used and rejected

- Used: the scripts `src/field_b.py` and `src/final.py` and the result files.
- Rejected: removing the 19 overlapping training rows, because it edits training data on the basis of the test for almost no change.
- Rejected: filling in reviewer names, other members' contribution blocks or how labelling disagreements were settled, since the files do not record them.

## What was verified, and how

- `src/final.py` reproduced the committed validation predictions for both systems before the frozen test.
- The `frozen_test.csv` content was checked against the client's SHA-256.
- 217 tests passed.
- Field B and frozen-test message text was not printed. Both frozen-test log lines say "dirty" because Git held old line endings in its cache; the files matched commit `7925890` byte for byte.
