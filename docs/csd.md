# Calibrated Small-Scale Decisions (CSD): using it on your own data recipes

CSD turns small proxy runs into **calibrated probabilities that one data recipe beats
another at a larger target scale**. It does not change which recipe your small runs
rank first. It tells you how far to trust each comparison, which pairs are too close to
call, and what to run next.

## Run it

```bash
python -m pdt.decide my_runs.csv --target-compute 7.1e20 --confidence 0.9
```

`my_runs.csv` has one row per proxy run:

```
recipe,size,compute,seed,task,score
my-recipe-A,300M,5.66e19,0,my_eval,0.512
...
```

- `compute` is the training compute of that proxy run in FLOPs (about 6 × params × tokens).
- Use at least 2 seeds per recipe; 3 is better.
- Higher scores must be better.
- An example built from DataDecide's 300M runs is in `examples/csd_datadecide_300M.csv`.

## What it accounts for

| Error source | How CSD gets it |
|---|---|
| Seed noise in your proxy runs | from your own seeds |
| True reordering of recipes between your proxy and target scale | a transfer correlation that decays with the log compute ratio, fitted on the DataDecide model ladder: atanh(rho) = 2.4711 − 0.5050 · log10(C_target / C_proxy) |

The probabilities refer to your target model's **true** ranking. They do not refer to a single noisy target run.

## Evidence (pre-registered)

The method was developed on the 10 OLMES tasks only. It was then frozen and tested on three benchmarks it never saw (SciQ, LAMBADA, BLiMP), predicting 1B outcomes from 150M–530M proxies with a curve fitted only up to 530M targets. See `docs/preregistration.md` Addendum 2 and `results/n7_14_confirmatory.json`.

- **Calibration error 0.020**, against 0.047 for a noise-only rule and 0.063 for ranking with DataDecide-style constant confidence. Predicted 93% means the predicted winner won 93% of the time; predicted 99%, 98%.
- **Better Brier score than ranking with constant confidence** by 0.024, and than scaling-law extrapolation by 0.053. Both CIs exclude 0, on all three benchmarks.

## Limits

- **Validated only for targets up to about 1B parameters** (7.1e20 FLOPs) and the ladder's compute ratios. Beyond that the tool warns that the reordering risk is extrapolated.
- **Calibrated on one lab's 25 recipes.** Recipes that differ more from each other may reorder more.
- **P(best) and the next-run advice are model-based and not separately validated.** Only the pairwise probabilities were tested.
