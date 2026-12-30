# Proposal: size the split before recording it

Status: draft for review. Request 1's library function and its tests are built in this worktree and pass. The `lab prestep` verb, Requests 2 to 4 and the skill and spec edits are proposed here and not built.

| request | built | proposed only |
|---|---|---|
| 1. Pre-step | `src/ml_lab/sizing.py`, `tests/test_sizing.py`, `tests/drifting.py` | the `lab prestep` verb |
| 2. Time order | | skill text, a timestamp purge on `ContiguousKFold`, a guard on the later side of a block |
| 3. Power at the plan note | the formula, checked by simulation | `lab note --tag plan --val <module>` |
| 4. Risk-adjusted bar, guards | | `Bar`, `Guard`, `confirm` |

## Decisions for you

> Later note: for rows with a clock, decision 3 and sections 3 and 4 are superseded. A stage registers its rule, its deciding response and its power before any run (`ml_lab.stages`, `lab register`), and a time-ordered study holds no val range back. Decisions 1 and 2 and the pre-step stand, and `ml_lab.sizing.walk_forward` turns the pre-step's reads into a walk-forward split. The bar in `val.py` remains the proposal for rows with no time order.

1. **Is "not resolved from zero" enough to call a window cheap?** I added a second condition. A noisy read resolves nothing, so the rule as requested would reward it with the shortest window and an endless refit interval. The draft also needs the interval to exclude a loss of `tolerance`, which the user states. A window that fails only this is marked "not shown".
2. **May a blocked fold be refused for its later side?** Today the reveal guard checks only the train rows before a scored block. A fold that trains on the rows right after it passes with no purge at all. I recommend refusing it. Existing studies with too small a purge would then have to raise it, which changes their evaluation ids.
3. **Where is the bar recorded?** I recommend declaring it in `val.py` and writing its hash into the plan note's text. A new payload field would move the schema number, and every existing ledger would then be refused.

## 1. The pre-step

### API

```python
plan = Prestep(
    reference=house, seeds=(house_1, house_2), saved=(old_a, old_b),   # saved is optional
    scorer=daily, scorer_params=costs,                                  # one row per date
    metric="pnl", statistic="ic",        # sizes the val range; decides the two curves
    target_effect=0.05, tolerance=0.01,  # in pnl; in ic
    first_block="2021-01-04", block=21, windows=(63, 126, 252, 504), ages=6,
    embargo=5, dependence=5, labelled={"events": EVENT_DATES},
)
sizing = ml_lab.sizing.prestep(ledger, plan, "prices", code_root=root)
print(sizing.markdown())
```

The proposed verb is thin. `lab prestep study/sizing.py --dataset <source> [--dry-run] [--notes study/NOTES.md]` reads `prestep = Prestep(...)` from the module, prints the table, appends it to the notes file when asked, and records the recommended split as a note tagged `sizing`.

### How each read works

| read | how | cost in fits |
|---|---|---|
| a. Learning curve | each window and the full history score the same blocks | `(windows + 1) * blocks` |
| b. Staleness | the cut moves back by whole blocks, on the same scored blocks | `ages` |
| c. Noise | blocks of dates resampled from every scored date; the larger spread of seeds and saved pair | `(seeds + saved) * blocks` |
| d. Unequal dates | how far the metric moves when each date is left out | none |

No new split was needed. `CalendarWalkForward(horizon=k)` already scores the k-th block after a cut, and a fit `k` blocks old is the fresh fit of an earlier block, so the memo serves almost all of read b.

### Choices the request left open

- **The pre-step does not read the test range.** Its dataset is recorded with a provisional `test_from` and no `val_from`, so the existing guards refuse any fold that reaches the test range. The study's dataset is recorded afterwards. It has a new id, so the pre-step's fits are not reused.
- **It does read rows that become val.** Only the reference, its seeds and the saved pair are scored there, and no candidate is chosen. That is the price of drawing the noise from the whole history.
- **Staleness holds the train length fixed.** With a growing window the fresh fit also has more rows, and age would be confused with size.
- **A shorter window can win outright.** The table then says "gains" and recommends a rolling window. A floor alone would hide it.
- **Val is rounded up to whole refit steps.** A walk-forward drops a part step: 30 dates at a step of 7 score only 28. The test length should be a whole number of steps too.
- **Seeds give a minimum.** Two different models differ more than two seeds of one, so the table says so when no saved pair was given.
- **Seeds may differ from the reference in one field only.** That keeps candidates out.

Limits of this version: it needs a clock, it counts lengths in dates, and the scorer must return one row per date.

### The tests

The world in `tests/drifting.py` is a linear signal whose direction turns at a fixed rate, with every 25th date five times as loud. Its answers are known in closed form.

| planted | what must come back |
|---|---|
| no drift | windows of 10 and 30 dates cost what least squares theory says; the floor is 240; no age costs anything |
| a steady turn | every window beats full history; the loss at each age matches `cos` of the angle turned |
| 4% of dates five times as loud | the standard error at each length, and the dates needed for a target effect |
| the same | those dates carry about half the variance |
| a short window | its own spread is under 0.85 of the whole-history one |
| a noisy read | "not shown", never "affordable" |
| too few dates | a direction check, with the chance that a true target effect is resolved |
| spoiled test rows | every read is unchanged |

I broke the code in seven ways (a growing window in read b, ages off by one block, unresolved counted as free, and four more), and each break failed at least one test. Over 12 fresh worlds, the 95% intervals covered the planted staleness loss 68 times in 72. The recommendation is less certain than the curves: the floor came back as 240 in 10 of 12 still worlds, and as "not shown" in the other two.

The module adds about 27 seconds to the suite.

## 2. Time-ordered data

**Code.** Add `embargo_timestamps: int = 0` to `ContiguousKFold`, applied on both sides of the block. It has only `embargo_rows` today, which is wrong when dates hold different numbers of rows. A field at its default is left out of an id, so existing evaluations keep theirs. `refuse_unrevealed` gains the check in decision 2.

**Skill text**, a new section ahead of "Before the first model":

> ## Before the split
>
> For rows with a clock, and before `val_from` is recorded. A val range too short for the effects a study chases cannot be mended once it has been read.
>
> - Record a sizing dataset first: the same rows with a provisional `test_from` and no `val_from`. Run the pre-step on it, with the reference, two or more seeds of it, and two saved pipelines when an earlier study left some. Name no candidate. Paste its table into `NOTES.md`, then record the study's dataset with the ranges it recommends.
> - State two numbers before running it: `target_effect`, the smallest gain in the decision metric worth confirming, and `tolerance`, the largest loss in the low-variance metric you would accept from a shorter history or an older fit.
> - Read the learning and staleness curves on the low-variance metric. The decision metric is printed beside it and is usually too noisy to rank windows.
> - "Not shown" is not "free". It means the read could not exclude a loss of `tolerance`. Keep the longer history or refit sooner, or score more blocks.
> - Take the val length from the noise read. A length read from seeds alone is a minimum. When the table says **direction check**, copy those words beside every later val result: a pass there is not a confirmation.
> - Give the ranges in calendar order: train, val, test. Put no checking range before the end of the train rows.
> - Cross-validation folds on the train rows are contiguous blocks, with a purge on both sides of each at least as long as the label horizon.
> - A fold scored by a model trained on later rows is fine for screening. Screens only nominate, and both sides of the pair saw the same rows. Never quote its level as the expected result: that comes from the walk-forward on val.
> - Score val and test walk-forward, `CalendarWalkForward(step=k, test_units=k, unit="day")`, with `k` the recommended refit interval. Make each range a whole number of steps, or the last dates are dropped without a word.
> - When a val or test range holds labelled dates, report the result with and without them, and how many it holds.

**Edits to existing text.** In "Judging honestly", the plan note becomes `lab note "<reference, candidate>" --tag plan --val <study>/val.py --about <ids>`. "Confirm once" reads the result with `ml_lab.confirm` instead of `paired_metric`.

## 3. Power beside the bar

`lab note ... --tag plan --val study/val.py --about <reference> <candidate>` loads the val evaluation, and so knows the scorer and the range's length. It resamples the pair's stored cross-validation series at that length and prints:

```
val range: 84 dates, 2 comparisons after this one, alpha 0.025
  pnl  bar > 0       smallest detectable 0.061   cross-validated difference 0.048
  this range would resolve a true 0.048 about 57% of the time: a direction check
```

The numbers above are made up to show the layout. The alpha counts the read about to be spent, as `lab run` already does afterwards.

Without `--val` the note can still print a rougher figure from the ledger alone: `reach * delta_std * sqrt(fold_dates / val_dates)`, with `reach` the two t quantiles `smallest_detectable` uses. In simulation an effect of the printed size was resolved 77% to 80% of the time. One printed figure is rough, though: with five folds, 80% of them fell between 0.6 and 1.9 times the true value.

## 4. Risk-adjusted bars and guards

Part of this exists. `paired_metric(..., metrics=<mean over deviation>, chunk_rows=5)` already runs a paired block bootstrap on any metric. What is missing is a bar recorded before the read, guards, and an honest interval on a short range.

```python
bar = Bar(
    metric="pnl_ratio", at_least=0.0, dependence=5,
    guards=(Guard("ic", allow=0.002), Guard("turnover", allow=0.05)),
    labelled={"events": EVENT_DATES},
)
read = ml_lab.confirm(ledger, val, candidate.id, reference.id, bar)
read.verdict   # "pass", "fail" or "guard failed", with the guard's name
```

- `ml_lab.mean_over_std` ships as a helper, so each study does not write its own. It returns 0 for a constant series.
- A guard fails the pass unless its interval excludes a loss larger than `allow`. This is the same rule as `tolerance`.
- `confirm` refuses when no plan note older than the two val scores carries the bar's hash.
- It reports the result with and without the labelled dates. The verdict uses all dates.
- **It uses the larger of two standard errors**: the one resampled inside the val range, and the one from the cross-validation history at the val range's length. `paired_metric` uses only the first. On simulated days with volatility regimes and rare loud dates, its spread was 0.55 of the true one at 20 dates and 0.77 at 60. A nominal 5% test was wrong 13.7% and 6.7% of the time. With the larger of the two it was 3.5% and 1.8%, so the cost is some power.

Tests to add: a planted ratio gain that a mean bar misses; a guard that turns a pass into "guard failed"; a bar edited after the score is refused; loud dates placed in or out of the val range change the "without" line only as planted.

## Order of work

1. The pre-step with its verb, spec paragraph and skill section.
2. The purge field and the guard on the later side.
3. `--val` on the plan note, then `Bar`, `Guard` and `confirm`, which share its code.

One pull request, one commit for each.
