# Decisions Log

Append-only. Every entry: date, decision, rationale, who decided. Never
edit or delete a past entry — if a decision is reversed, add a new entry
that supersedes it and says so.

---

## 2026-09-01 — Repository name, visibility, licence

**Context:** Task P0-02 requires proposing repo name, visibility, licence,
and Hugging Face namespace to the PI before creating anything (part of
GATE-0).

**Decision:**
- GitHub repo name: `pretraining-data-decision-theory`
- Visibility: private, to be flipped to public at GATE-S (submission approval)
- Licence: Apache-2.0
- Hugging Face namespace: personal (`Parth4105`), not the `Algoverse-AYJP` org

**Rationale:** Private-until-submission avoids scoop risk given the novelty
caveats already flagged in `plan/01-phase0-setup.md` (P0-07) — the source
document's own novelty check was explicitly "not provably exhaustive."
Apache-2.0 is standard for ML research code and includes a patent grant.
Personal HF namespace was chosen because this project's HF affiliation with
Algoverse-AYJP was not confirmed at time of asking.

**Decided by:** Parth (PI), via `AskUserQuestion` at the start of P0-02 execution.

---

## 2026-09-01 — Branch protection unavailable; enforced by convention instead

**Context:** Task P0-02 step 8 requires branch protection on `main`
(required review, no force-push) or, if unavailable on the current GitHub
plan, a documented fallback.

**Decision:** `gh api -X PUT .../branches/main/protection` returned
`403 — "Upgrade to GitHub Pro or make this repository public to enable this
feature."` GitHub's free plan does not support branch protection rules on
private repositories. Protection is therefore **enforced by convention**:
no session pushes directly to `main` after the bootstrap commit
(`c394495`, LICENSE + README). Every subsequent change lands via a
`phase<N>/<slug>` branch and a pull request that the PI reviews and merges.
This is a discipline the agent protocol (`plan/00-agent-protocol.md`) already
mandates for other reasons (never self-merge), so the missing platform
enforcement is a reduced-safety-net situation, not a missing-process one.

**Rationale:** Upgrading to GitHub Pro or making the repo public solely to
unlock this feature is not worth doing before GATE-S, given the
private-until-submission decision above.

**Decided by:** Agent, following the explicit fallback instruction in
`plan/01-phase0-setup.md` task P0-02, step 8.

---

## 2026-09-02 — DataDecide: what P0-06 actually downloads, and real dataset facts

**Context:** Task P0-06 ("acquire and cache DataDecide") was planned around a
secondhand description of the Hub repos (from the source PDF / an earlier
tool-mediated preview). Building the real acquisition module surfaced
several things that description got wrong or omitted, checked directly
against the live Hub.

**Findings, all verified against the live Hub on 2026-09-02:**

1. **`allenai/DataDecide-data-recipes` is 19.2 TB** (6,194 files) of raw
   preprocessed tokenized-corpus `.npy` shards -- not "the 25 corpora
   definitions" as a small table. The actual human-readable recipe
   composition table lives in that repo's `README.md` as a markdown table,
   which is the only file `src/pdt/data/datadecide.py` ever fetches from it.
   `allenai/DataDecide-eval-instances` is similarly 123 GB and is never
   touched at all (the plan already correctly said Phase 1 doesn't need it).
2. **`allenai/DataDecide-eval-results` ships two extra tables** beyond the
   documented per-instance-family rows: `data/macro_avg-*.parquet`
   (task-macro-averaged rows, including a precomputed `olmes_10_macro_avg`
   "task") and `data/scaling_law_fit-*.parquet` -- **DataDecide's own
   baseline scaling-law fit results**, with a `decision_acc` column per
   (task, mix, metric, setup). The latter lets Phase 1 cross-check its own
   reproduction directly against the authors' own numbers, not just the
   ~80% figure quoted in the abstract. Both are now downloaded and cached by
   `load_macro_avg()` / `load_scaling_law_fit()`.
3. **The `metrics` column is inconsistently serialized across these files**:
   single-quoted Python dict repr (`ast.literal_eval` required) in the main
   `train-*.parquet` shards, but proper double-quoted JSON in `macro_avg`.
   `_parse_metrics()` tries JSON first and falls back to `ast.literal_eval`.
4. **25 recipes and 14 sizes are confirmed exactly** (independently, three
   ways: the recipes README table, its per-size model-link table, and the
   `data`/`params` columns of the real eval-results table). The 14 sizes are
   4M, 6M, 8M, 10M, 14M, 16M, 20M, 60M, 90M, 150M, 300M, 530M, 750M, 1B.
5. **Seeds: 5 distinct labels in the raw union (`default`, `small aux 2`,
   `small aux 3`, `large aux 2`, `large aux 3`), not the 3 the plan
   expected -- but every individual size still has exactly 3 seeds.** Sizes
   4M through 750M use `small aux 2/3`; **1B (the target scale) uses
   `large aux 2/3` instead of `small aux 2/3`**, with `default` present
   everywhere. This resolves, positively, a risk `plan/02-phase1-datadecide.md`
   task P1-01 flagged explicitly ("if `s* = 1B` has one seed, our ground
   truth ... has irreducible measurement noise") -- the target scale does
   have full 3-seed replication, just under different auxiliary-seed names.
6. **Only one `chinchilla` value (`5xC`) appears in the eval-results table**
   -- the multi-value design-axis concern P1-01 raised does not apply here.
7. **66 distinct `task` values**, not the ~10 OLMES task families the
   `macro_avg` table's task list suggested -- the full eval-results table is
   evaluated at much finer granularity. Recorded as data for P1-01 to select
   from; not resolved or filtered here.

Full counts are in `results/p0_06_inventory.json` (regenerated from a clean
tree, reproducible byte-for-byte aside from the timestamp).

**Decision:** `download_snapshot()` and `download_file()` in
`src/pdt/data/datadecide.py` require an explicit `allow_patterns` /
`filename` argument (no safe default) specifically because of finding 1 --
every call site is restricted to the small parquet/README files actually
needed, never a bare snapshot of an entire repo.

**Decided by:** Agent, while executing task P0-06, based on direct
inspection of the live Hub rather than the plan's secondhand description.

---

## 2026-09-02 — GATE-0 cleared: target venue is COLM 2027

**Context:** GATE-0 (`plan/01-phase0-setup.md`) required PI approval of the
repo/licence/namespace choices (already settled at P0-02), the P0-06
inventory results, the P0-07 novelty verdict, and a recommended submission
target given verified deadlines.

**Decision:** PI approved GATE-0 in full: merged PRs #6 (P0-07) and #7
(P0-08), and confirmed the target venue is **COLM 2027** (paper deadline
verified as ~March 31, 2027 in `docs/related_work.md` §5, moderate
confidence pending `colmweb.org` posting its own 2027 CFP page). ICML 2027
(~Jan 22, 2027) remains a stretch option only if Phase 1 and Phase 2 land
well ahead of schedule; COLM 2027 is the plan of record.

**Rationale:** COLM 2027 had the better-verified date of the two realistic
options and leaves roughly 7 months of schedule slack from 2026-09-02,
which matters given GATE-C (compute) and GATE-T (proof review) are both
hard to schedule tightly.

**How to apply:** `plan/07-phase6-paper.md`'s deadline-dependent tasks
(P6-09's "within 2 weeks of the deadline" novelty sweep, and the general
pacing in `PLAN.md` §3) should be read against a **~2027-03-31** target
from here forward, not the placeholder windows in `PLAN.md` §4. Re-verify
the exact COLM 2027 date directly from `colmweb.org` once its 2027 CFP page
exists — the current date is from aggregator sites, not the canonical
source.

**Decided by:** Parth (PI), in chat, after reviewing the GATE-0 summary.

---

## 2026-09-02 — P1-02: eval_results is the wrong granularity for the headline reproduction

**Context:** P1-01's frame (already merged, PR #9) was built entirely from
`eval_results`, which carries 66 "tasks" -- 9 core OLMES families plus each
of the 57 individual MMLU *subject* splits (`mmlu_abstract_algebra`,
`mmlu_marketing`, ...) as its own separate task. While building P1-02's
ground-truth computation, most individual MMLU-subject tasks showed exact
ties (`delta_min = 0.0`) between top recipes at 1B, which is what you'd
expect from small per-subject eval sets producing coarse accuracy
fractions.

**Finding:** checked directly against `scaling_law_fit` (DataDecide's own
baseline results, cached since P0-06) -- its `task` column contains
exactly 11 values: the 9 core OLMES families, one aggregated `mmlu`, and
`olmes_10_macro_avg`. **This confirms DataDecide's own headline numbers
are computed at this 11-task macro-averaged granularity, not the 66-task
fine-grained one.** `eval_results` is the wrong source to reproduce their
~80% figure against; `macro_avg` (also cached since P0-06, previously
unused past its own inventory count) is the right one.

**Decision:** `src/pdt/data/frame.py`'s `build_frame()` gained a `source`
parameter (`"eval_results"` or `"macro_avg"`, default unchanged at
`"eval_results"` for backward compatibility) and a `metrics` parameter
(previously a fixed whitelist -- `macro_avg` doesn't expose
`bits_per_byte_corr`, so a fixed whitelist would have broken it). P1-02's
ground truth is now computed from **both** sources: `macro_avg` as the
primary, DataDecide-comparable result, `eval_results` retained as a
fine-grained diagnostic explaining *why* ties happen. P1-03 must read
ground truth from the `macro_avg` branch of `results/p1_02_target.json`,
not `eval_results`.

**A second, more serious bug found while making this change:** the cache
key for `build_frame()` was keyed on `source` alone. P1-02's own script
calling `build_frame(source="eval_results", metrics=("primary_metric",
"acc_per_char"))` -- only 2 metrics -- silently wrote to the *same* cache
file P1-01's default 6-metric call also uses. Re-running P1-01's script
afterward silently returned the poisoned 2-metric cache: **8,078,400 rows
became 2,692,800, a 3x undercount, with no error** -- exactly the kind of
wrong-number-with-no-signal this project's provenance system exists to
prevent, except provenance only validates git-tree cleanliness, not
semantic correctness of a cached computation, so it did not catch this.
Fixed by keying the cache filename on a hash of the sorted `metrics` tuple
as well as `source`. Caught only by manually diffing a full regeneration
against the already-merged, already-PI-reviewed P1-01 output before
trusting the refactor -- confirmed the fix restores the original
8,078,400-row result exactly. A regression test now pins this specific
failure mode directly.

**How to apply:** any future caller of `build_frame()` with a non-default
`metrics` argument is safe now, but should still be aware that the cache
directory (`data/cache/pdt/`) can accumulate one file per distinct
(source, metrics) combination ever requested -- harmless (gitignored,
small), just worth knowing if the count looks surprising.

**A third bug, in `src/pdt/analysis/ground_truth.py` itself, found by the
same discipline** (diffing two clean-tree runs of the *same* code against
each other, not just checking each run's provenance individually): task
`compute_ground_truth()` sorted recipes by `mu` descending with **no
deterministic secondary key**. Given how pervasive exact ties in `mu`
turned out to be (P1-02's own headline finding -- see below), and that
polars gives no ordering guarantee across tied sort keys, two independent
clean runs of the identical computation on identical data picked a
*different* recipe as `k_star`/`runner_up` for every task with an exact
top-of-table tie -- roughly a dozen tasks differed between two runs before
the fix. Fixed by sorting on `["mu", "recipe"]` (mu descending, recipe name
ascending as a fixed, arbitrary-but-stable tiebreaker). A regression test
constructs an explicit 3-way exact tie and asserts the *same* winner is
chosen whether the input rows arrive in forward or reversed order.

**Why this is worth internalizing, not just fixing:** none of these three
bugs would have been caught by `pdt.provenance.validate()` alone -- it
checks that a result came from a clean git commit, not that the same
commit's code is *deterministic* or *semantically correct*. The "verify
byte-for-byte reproducibility by literally diffing two runs" step this
project's tasks have been doing isn't a formality; it is what actually
caught all three of these, and would not have caught any of them if
skipped in favor of trusting a single successful run.

**Decided by:** Agent, while executing task P1-02, verified by diffing
regenerated output against the already-merged P1-01 results before and
after the fix.

---

## 2026-09-02 — P1-04 scaling-law fitters: two scoping decisions

**Context:** `plan/02-phase1-datadecide.md` P1-04 specifies an
`Extrapolator` interface (`fit`/`predict`/`jacobian`) and six concrete
fitters, one of which (`TwoStepLadder`) explicitly follows DataDecide's own
baseline method (Bhagia et al., arXiv:2412.04403).

**Decision 1 — numerical jacobian, not six hand-derived analytic ones.**
`src/pdt/scaling/base.py`'s `Extrapolator.jacobian()` is implemented once,
generically, via central-difference numerical differentiation on the
fitted parameter vector -- every subclass gets it for free by implementing
`_predict_from_theta(theta, scale)` as a pure function. Hand-deriving six
analytic gradients (one per fitter, `TwoStepLadder`'s composed through two
chained functions) is six independent chances for a sign or chain-rule
error. `plan/02-phase1-datadecide.md` P1-07 already plans to cross-check
this exact machinery against bootstrap variance rather than assume perfect
analytic exactness, so numerical precision here is squarely within what
that later step is designed to catch if it's ever insufficient.

**Decision 2 — `TwoStepLadder` is a scoped adaptation, not a literal
reproduction of Bhagia et al.** Their method's step 1 target is actual
pretraining validation loss. This project's cached tables carry task
*accuracy* (`eval_results`/`macro_avg`, built in P0-06/P1-01), not
per-recipe loss -- that lives in a separate table, `allenai/DataDecide-ppl-results`
(also cached since P0-06, via `load_ppl_results()`, but never joined
against the accuracy tables by (recipe, scale, seed) anywhere in this
project yet). Implementing the literal method would require that join.
Instead, `TwoStepLadder` here fits step 1 (a power law in compute) directly
to the task metric as its own intermediate proxy, then step 2 reshapes that
proxy through a 4-parameter sigmoid -- the closest same-data-source
analogue to "compute -> loss -> metric" without pulling in a second table.

**How to apply:** if a future task (or a reviewer) needs the literal
Bhagia et al. method for a tighter DataDecide comparison, the join needed
is `ppl_results` x `eval_results`/`macro_avg` on (recipe `data`, `params`,
`seed`) -- `ppl_results` uses the same recipe/params/seed labels (confirmed
in P0-06), so the join keys already line up; the work is building the
loss-to-metric step 2 fit on real loss data instead of the metric-as-proxy
approximation used now. Not planned as a required task, but flagged here so
it isn't rediscovered from scratch if it becomes worth doing before the
paper is finalized.

**Decided by:** Agent, while executing task P1-04. All 6 fitters verified
against clean synthetic curves generated from each one's own functional
form before being trusted on real data (`tests/test_scaling.py`).

---

## 2026-09-02 — P1-04 experiment script: scope and matched-compute handling

**Context:** `experiments/p1_04_extrapolation_baselines.py` fits all 6
`pdt.scaling` extrapolators x 3 held-out designs (`S_fit` <=150M/<=300M/<=530M)
x 11 macro_avg tasks x 25 recipes (4,950 fits total) and compares against
the single-scale baseline from P1-03 at matched compute.

**Decision 1 — one variant only (primary_metric, seed-averaged), not all
four P1-03 sensitivity variants.** P1-03's four-variant sensitivity check
(metric x seed-handling) existed because *that* task's job was specifically
to stress-test the reproduction. P1-04's job is different: compare an
extrapolation frontier against *the* single-scale frontier at matched
compute, which requires both frontiers to use an identical metric/seed
definition or the comparison is meaningless. Scoped to P1-03's headline
definition (`primary_metric`, seed-averaged) -- the one DataDecide's own
~80% figure targets.

**Decision 2 — deterministic per-fit RNG seed via `sha256(fitter|design|task|recipe)`,
not a single shared `np.random.default_rng`.** A shared mutable generator
consumed sequentially across 4,950 fits would still be reproducible run to
run, but only by accident of a frozen iteration order -- adding, removing,
or reordering any fit anywhere would silently perturb every fit after it.
Hashing the four identifying strings (via `hashlib.sha256`, not Python's
built-in `hash()`, which is salted per-process by `PYTHONHASHSEED` and
would break reproducibility across separate runs) gives every fit an
independent, order-invariant seed. Verified: two independent full runs
produced byte-identical `results/p1_04_extrapolation.json` output
(excluding `provenance.utc_timestamp`).

**Decision 3 — matched-compute comparison is `null`/"out of range" rather
than extrapolated, when a design's total compute exceeds the largest
single-scale point available.** The plan asks to compare each design
against "the single-scale design of the same total compute" via
interpolation of P1-03's real per-size points. In practice the <=530M
design's total compute (sum of 6ND over 12 sizes, ~2.24e20) exceeds the
compute of the largest available single-scale *proxy* point (750M,
~1.39e20) -- extrapolating the comparison frontier itself past its own
observed range would be a second, unrequested extrapolation stacked on top
of the one actually being evaluated. `_log_interp_accuracy()` returns
`(None, out_of_range=True)` in this case rather than guessing. This is a
real result, not a bug: it means the <=530M design's accuracy (85.1%) has
no matched-compute single-scale comparison point at all within this
project's own data, only the unmatched observation that it exceeds every
directly observed single-scale point below it.

**Decision 4 — per-(fitter, design, task) results store aggregated fit
diagnostics (mean n_converged, mean objective_spread across the 25
recipes) plus every individual failure, not every individual fit's full
diagnostics.** Satisfies the plan's "log every failed fit, never drop
silently" requirement exactly (failures are rare and individually
informative -- Claim 3 treats a failure itself as evidence). Storing all
4,950 fits' full per-restart diagnostics would bloat the results file for
information that's only useful in aggregate once a design/fitter/task
group is healthy. In this run, 0 of 4,950 fits failed.

**Decided by:** Agent, while executing task P1-04. Verified via two
independent clean full runs (see Decision 2) and a hard consistency check
in the script itself: `ConstantExtrapolator`'s per-design accuracy must
exactly equal (not approximately) the matching P1-03 single-scale point,
since it is the same computation by construction; this passed on both runs.

---

## 2026-09-03 — P1-05 noise-floor: eval-instances source, composite-task noise, sigma2_target definition, and a real reproducibility bug

**Context:** `plan/02-phase1-datadecide.md` P1-05 asks for three variance
components (seed, checkpoint, eval-sampling) and a combined
`sigma^2_target(k,t)` "as the combination appropriate to how `mu_k(s*)` was
estimated in P1-02" -- deliberately left for the agent to define and
document, not spelled out.

**Decision 1 -- `allenai/DataDecide-eval-instances` is 123GB, but the one
number P1-05 needs (`n_instances` per task) lives in a single 269MB
root-level file, `summary-metrics.jsonl`.** Confirmed via
`HfApi().list_repo_files()` / `get_paths_info()` (no download) before
touching anything: the 123GB is per-instance model predictions
(`requests/*.jsonl.gz`, `models/*.tar.gz`, `sample-evals/**`), none of
which this task needs. `summary-metrics.jsonl` reports one row per (task,
model, size, seed, step) with a `num_instances` field confirmed constant
across every row sharing a task (`load_eval_instance_counts` in
`src/pdt/data/datadecide.py` raises if this ever stops holding). Fetched
via `download_file`, the same one-named-file pattern `load_recipes` already
established for the 19.2TB data-recipes repo -- never a snapshot of either
large repo. `datadecide.py`'s module docstring, which previously said this
repo is "similarly never touched," is updated to describe the distinction.

**Decision 2 -- `olmes_10_macro_avg` has no eval set of its own; its
eval-sampling noise is the variance of a mean, not `p(1-p)/n`.** Verified
empirically before assuming it (see the module docstring's usual "confirm,
don't trust a secondhand description" discipline): sampled 16
(recipe, size) combinations from the cached frame and confirmed
`olmes_10_macro_avg`'s `primary_metric` value equals the unweighted mean of
the 10 primitive OLMES tasks' own values exactly (0.0 max absolute
difference across all 16). `summary-metrics.jsonl` has no
`olmes_10_macro_avg` row at all (only the 10 primitives), confirming it's a
downstream aggregate, not a physical eval task. Its noise is therefore
`Var((1/10) sum_i X_i) = (1/100) sum_i p_i(1-p_i)/n_i`
(`noise.eval_sampling_noise_of_mean`), using each primitive task's own `p`
at the *same* (recipe, size) and its own `n_instances`. The combined
`mmlu` task (57 MMLU subjects) is treated as one primitive with its own
pooled `n_instances=14042` straight from `summary-metrics.jsonl`, not
re-derived from the 57 subtasks -- that file already reports it under the
same `"mmlu"` task label `macro_avg.parquet` uses, so no extra aggregation
step is needed or introduced.

**Decision 3 -- `sigma^2_target(k,t) = sigma^2_seed(k, s*, t) / n_seeds`,
*not* a combination with checkpoint jitter or eval noise.** P1-02's
`compute_ground_truth()` estimates `mu_k(s*)` as a plain average over the 3
seeds present at 1B -- no checkpoint or eval-noise correction is applied
anywhere in that code. The honest noise in *that specific estimator* is
therefore exactly its own standard error, the seed variance divided by the
seed count. `sigma2_ckpt` and `sigma2_eval` are still computed and reported
at every scale (satisfying the plan's three-component requirement, and
available as the "fallback when seeds are missing" the plan describes for
other uses), but are not folded into `sigma2_target` since P1-02's actual
estimator never used them. Flagged as a modeling choice worth a second look
if a reviewer disagrees, not treated as the only defensible answer.

**Decision 4 -- checkpoint jitter uses a fixed window of the last 4
checkpoints at every size, raw variance, no detrending.** 4, not 5 or more,
because the smallest run (6M params) has exactly 4 checkpoints total
(confirmed: `min == max == mean == 4` across all 25 recipes at 6M) -- any
larger window would silently become "every checkpoint" there while staying
a genuine tail window everywhere else, making the quantity mean something
different by size. No detrending because the plan's spec is literally
"variance across the last few checkpoints"; a visual check of one run's
last 8 checkpoints (150M, arc_challenge) showed noisy fluctuation without a
strong residual trend in that narrow window, supporting raw variance as a
reasonable-enough jitter proxy without adding an undocumented detrending
step the plan didn't ask for.

**Decision 5 (a real bug, not a modeling choice) -- `noise.py`'s
`group_by(...).agg(...)` calls now sort on a fully deterministic key and
pass `maintain_order=True` before every variance/mean reduction.** Found by
this project's standard 2-independent-runs diff: `checkpoint_jitter()`
originally produced different `sigma2_ckpt` values on 333 of 3850 cells
between two runs of identical code on identical cached data. Diagnosed by
comparing the two runs' rows directly -- same recipe/size/task keys, same
checkpoint counts, differences only in `sigma2_ckpt` itself, at
~1e-14 relative magnitude (e.g. `1.6259168229488267e-05` vs
`1.6259168229488264e-05`). This is IEEE-754 float addition's
non-associativity: `var()` summed the same 4 numbers in a different order
between runs (most likely because the cached parquet's parallel/chunked
read doesn't guarantee row order), not a logic error -- the row *sets*
were always identical. Setting `POLARS_MAX_THREADS=1` alone did not fix
it; adding an explicit `.sort([...])` immediately before the `group_by`,
plus `maintain_order=True` on the `group_by` itself, did -- verified
across 5 independent runs (2 initial + 3 more after the fix), all
byte-identical excluding `provenance.utc_timestamp`. Applied to both
`seed_variance()` and `checkpoint_jitter()` for consistency, though only
the latter was observed to actually fail (small 3-row groups apparently
don't trigger whichever parallel code path causes this). **This same risk
may be latent, unverified, in P1-01 through P1-04's own `group_by().agg()`
calls** (`ground_truth.py`, `decision_accuracy.py`, `frame.py`), which have
passed every reproducibility check run against them so far but were never
specifically probed for it -- flagged as a background task
(`task_2d6c6192`) rather than touched here, since fixing already-merged,
already-verified code is out of P1-05's scope unless the audit finds an
actual problem.

**Empirical finding (not a bug):** seed variance does **not**
monotonically shrink with scale in this data -- median `sigma2_seed`
across the 25 recipes ranges narrowly (~2.9e-5 to ~5.9e-5) from 4M through
1B with no clear downward trend (`monotonically_non_increasing: false` in
`results/p1_05_noise.json`). The plan asked this as an open empirical
question ("worth checking... as expected"); the answer here is "not as
expected" -- worth carrying into the P1-06/P1-08 write-up rather than
assuming noise simply shrinks with model size.

**Decided by:** Agent, while executing task P1-05. Verified via 5
independent full runs (see Decision 5) plus a completeness assertion in
`experiments/p1_05_noise_floor.py` itself (`eval_sampling_noise` row count
must equal `seed_variance` row count, or the script raises rather than
silently dropping a cell).

---

## 2026-09-03 — Background task `task_2d6c6192`: `group_by().agg()` determinism audit across `src/pdt/`

**Context:** P1-05's own reproducibility fix (Decision 5, above) found a
real float-summation-order bug in `noise.py` and explicitly flagged that
`ground_truth.py`, `decision_accuracy.py`, and `frame.py` carry
structurally similar `group_by().agg()` calls that had "passed every
reproducibility check run against them so far but were never specifically
probed for it." This task is that probe.

**Method:** every `group_by(...).agg(...)` call under `src/pdt/` was
enumerated (`grep -rn group_by src/pdt`) and triaged by whether its
aggregation is a floating-point reduction sensitive to summation order
(`.mean()`, `.std()`, `.var()`) versus one that isn't (`.max()`, `.len()`,
`.n_unique()`, `.first()` -- see below). Every reduction-sensitive call
lacking an explicit deterministic `.sort()` + `maintain_order=True` was
then empirically tested, not assumed broken: a repro script exercised each
function against the **real cached data** (both `macro_avg` and
`eval_results` sources, every proxy size, both `recipe_means()` seed
modes), run as **25 independent fresh Python processes** (not 25 calls in
one process -- the bug is a race in how a parallel/chunked parquet read
hands back row order, which a single warm process wouldn't re-trigger
per call), diffing all 24 pairs against the first run.

**Finding 1 (real bug, confirmed) -- `decision_accuracy.recipe_means()`
(seed_mode="average") is genuinely nondeterministic on the `eval_results`
source.** All 24/24 independent-process pairs differed from each other:
185 total leaf differences, always in the returned `mu` value, always at
last-bit-of-float64 magnitude (relative difference 1.12e-16 to 3.74e-16,
e.g. `0.29677419354838713` vs `0.296774193548387` <!-- NUMBER-OK: pre-fix scratch-audit values, never written to results/ -->
for `Dolma1.7 (no Flan)` / `mmlu_high_school_biology` / 530M). Exactly the
same mechanism as `checkpoint_jitter()`'s bug: `group_by(["recipe",
"task"]).agg(mean())` with no sort and no `maintain_order`. Every
differing cell used `seed_mode="average"` (a real 3-row float sum); zero
differences ever appeared under `seed_mode="default_only"` (a 1-row
"reduction" -- no summation, nothing to reorder), consistent with the
mechanism.

**Finding 2 (tested, not reproduced under cache-hit conditions) --
`ground_truth.compute_ground_truth()` and `decision_accuracy.recipe_trajectories()`
did *not* fail in this same 24-pair test**, despite `compute_ground_truth()`
running the *same* filter + `group_by(["recipe","task"])` shape (just with
`.std()` and `.len()` added alongside `.mean()`) on the *same*
`eval_results` frame that broke `recipe_means()`, and `recipe_trajectories()`
feeding an even larger single `group_by` call (all 13 proxy sizes at once)
through a near-identical `.agg(mean(), first(), mean())`. Zero diffs also
on `recipe_means()` itself when run against `macro_avg` (11 tasks) rather
than `eval_results` (66 tasks). At the time this looked like it might mean
"whichever polars execution path causes this is sensitive to some
combination of total row/group count and the exact shape of the
aggregation expression" -- Finding 3 below shows that read is incomplete.

**Finding 3 (the real scope, found by comparing against the actual
already-committed artifacts) -- both functions *did* corrupt the actual
P1-02/P1-03/P1-04 results as originally committed, and Finding 2's clean
result was an artifact of testing under lower-risk conditions than the
original runs actually ran under.** `build_frame()` only performs its
expensive `.unpivot()` rebuild from the *raw* per-source cache
(`data/cache/datadecide/{eval_results,macro_avg}.parquet`, 204MB /
44MB) on the *first-ever* call for a given `(source, metrics)` pair;
every call after that hits the small, already-narrowed
`data/cache/pdt/frame_*.parquet` file (4.9MB / 1.5MB) instead. P1-02's
original run on 2026-09-02 *was* that first-ever call (its
`frame_eval_results__f1b83261ec.parquet` / `frame_macro_avg__f1b83261ec.parquet`
cache files were written 90 seconds before its own commit timestamp) --
meaning the original `compute_ground_truth()` calls that produced the
currently-committed P1-02/P1-03/P1-04 numbers read from the *large* raw
parquet file, while every regeneration since (including this task's
25-independent-process Finding 1/2 audit, which ran *after* the narrow
cache already existed) reads the *small* pre-narrowed one. Diffing the
true original `results/p1_02_target.json` (git SHA `0ea49ca`, from that
first-ever run) against a byte-identical-across-two-runs clean
regeneration on this fixed code found **6,674 differences**: 3,096 in
`sd_seed` and 31 in `mu` at last-bit-of-float64 magnitude (relative
<=4.9e-14, the same mechanism as Finding 1), 122 in `effect_size`
(amplified up to 65% relative, since `effect_size = delta_min /
sqrt(pooled_variance)` divides by a near-zero quantity built from those
same `sd_seed` values), **one real `is_ambiguous` flip**
(`eval_results`/`primary_metric`/`mmlu_electrical_engineering`:
`effect_size` was `0.9999999999999998` in the original run and `1.0000000000000016` in the clean regeneration <!-- NUMBER-OK: pre-fix value superseded by the regenerated results/p1_02_target.json, kept here for the audit record -->
-- literally a coin-flip
across the `AMBIGUOUS_EFFECT_SIZE_THRESHOLD = 1.0` boundary caused by
last-bit noise, not a real disagreement about the task), and **one
`runner_up` flip** (`eval_results`/`acc_per_char`/`mmlu_college_physics`).
`k_star` (the actual per-task "winner") never changed, in any of the
6,674 diffs. The equivalent comparison for `results/p1_03_single_scale.json`
found 11 diffs (`kendall_tau`/`kendall_p_value`/`macro_avg_kendall_tau`
at the 16M and 300M proxy sizes only) with `accuracy_including_ties`/
`accuracy_excluding_ties` unchanged at every size and the 76.3% headline
untouched; `results/p1_04_extrapolation.json` found 61 diffs (57
`mean_objective_spread` + 1 `mean_n_converged` optimizer-convergence
diagnostics, downstream of `recipe_trajectories()`'s perturbed input
`mu` values feeding the nonlinear fits, plus 1 `kendall_tau`/`kendall_p_value`
pair inherited from `ConstantExtrapolator`'s known exact equivalence to
a P1-03 point) with every `prediction`/`accuracy`/`beats_single_scale`
value, and the 0/18 headline, unchanged. **So: `recipe_means()` is
confirmed broken by direct repro (Finding 1); `compute_ground_truth()`
is confirmed broken by this before/after comparison against its own
real, already-committed output (Finding 3), just not reproducible under
the lower-risk cache-hit conditions Finding 2's fresh audit ran under;
`recipe_trajectories()` is a one-step-removed casualty of
`compute_ground_truth`/`recipe_means`'s bug rippling into its own fit
inputs in the already-committed P1-04 numbers, though its *own*
`group_by` was never directly shown to reorder rows itself.** The
practical lesson survives even sharper than P1-05's version of it: a
negative result from an empirical repro is scoped to the conditions it
ran under (here, "cache already warm") and does not generalize to a
structurally identical call made under different conditions (here, "cache
cold, first build") -- which is exactly why the fix was applied to all
three functions rather than only the one Finding 1 caught directly.

**Decision:** fixed all three functions
(`ground_truth.compute_ground_truth()`, `decision_accuracy.recipe_means()`,
`decision_accuracy.recipe_trajectories()`) with the same `.sort([...])` +
`maintain_order=True` pattern P1-05 established, sorting on each
function's group-by keys plus the seed (or seed+params_str) dimension
being reduced away.

**Verification:** `make check`-equivalent (147 tests, 100% coverage on
both changed files) passes unchanged. Re-ran the same 25-independent-process
repro script after the fix: all 10 sampled runs are byte-identical
(`sha256sum` match) across both sources, every function, every scale.
Regenerated `results/p1_02_target.json`, `results/p1_03_single_scale.json`,
and `results/p1_04_extrapolation.json` from a clean tree (the only three
result files whose generating scripts call one of the three fixed
functions), each verified independently deterministic (two clean
regenerations of each, byte-identical `data` payload), and each diffed
against the version already committed on its upstream branch -- see
Finding 3 above and the PR for the exact diffs and headline-number
confirmation.

**Other `group_by().agg()` calls surveyed and found not at risk** (no fix
applied): `frame.py`'s two `coverage_matrix()` calls
(`group_by("task"/"params_str").agg(pl.len())`) aggregate with an exact
integer row count, which has no floating-point summation-order
sensitivity at all. `datadecide.py`'s
`_add_params_num_and_final_flag()` groups on `.max()` (step number),
also order-independent for the same reason (max, unlike sum/mean/var, is
associative regardless of float representation). `datadecide.py`'s
`_parse_eval_instance_counts()` uses `.first()` (order-sensitive in
general) alongside `.n_unique()`, but the function raises
`RuntimeError` if `n_unique() != 1` for any task before ever trusting the
`.first()` value -- by the time a `num_instances` value is returned, every
row in its group is provably identical, so which physical row was
"first" cannot matter. Left as-is; the existing invariant check is a
stronger safety property than adding a sort would be.

**Decided by:** Agent, executing the background task P1-05's Decision 5
flagged. Verified via 25 independent full runs pre-fix (24 pairwise diffs)
and 10 independent full runs post-fix (all byte-identical), plus 3 clean
regenerations of the affected results files.

---

## 2026-09-03 — P1-09 rank-reversal census: multiple comparisons inflate the naive reversal rate

**Context:** `plan/02-phase1-datadecide.md` P1-09 asks to classify every
recipe pair per task as stable / reversing (a genuine ranking flip
somewhere across the 14-size ladder) / within-noise, using an effect-size
threshold to tell a real reversal from noise sitting near a tie. The
obvious choice was to reuse `AMBIGUOUS_EFFECT_SIZE_THRESHOLD = 1.0`, the
threshold P1-02/P1-03 already established project-wide for exactly this
"is this gap real or noise" question.

**Decision -- report classification at a Bonferroni-corrected threshold as
the primary figure, with the uncorrected 1.0 threshold kept only for
continuity.** Reusing 1.0 here is a different statistical situation than
where it was established: P1-02 applies it *once* per (task, pair) at a
single fixed scale; P1-09 applies the identical per-size significance
test *14 times* per pair (once per size on the ladder) and calls a pair
"reversing" if any two of those 14 tests disagree in sign. Run that many
times without correction, a pair whose *true* gap is near zero at most
sizes has a substantial chance of clearing `|effect_size| >= 1.0` in
*both* directions by chance alone -- `effect_size=1.0` is a fairly loose
threshold to begin with (P1-02's own comment on it: "not a calibrated
hypothesis test"), and 14 independent-ish chances to clear it in each
direction compounds that. Caught by an explicit sensitivity check before
trusting the number: on a 3-task sample, the reversing rate was 79.3% at
threshold 1.0, 40.9% at 1.96 (conventional single-test 95%), and 14.6% at
a Bonferroni-corrected 2.94 -- an enormous swing driven entirely by the
threshold, not by anything about the data changing. The full 11-task run
confirms the same pattern: 61.7% reversing at the uncorrected threshold
vs. **15.2% at the Bonferroni-corrected one** (`z = 2.9137`, from
`norm.ppf(1 - (0.05/14)/2)`, controlling family-wise error at alpha=0.05
across the 14 simultaneous per-pair tests). `results/p1_09_rank_reversals.json`
reports both, under `thresholds.uncorrected_1_0` and `thresholds.bonferroni`,
with `primary_threshold_label: "bonferroni"` naming which one should be
quoted as *the* finding. 15.2% is still a real, non-trivial reversal rate
-- meaningfully supports the impossibility-regime framing (Claim 2) -- just
not the dramatically larger uncorrected number, which would have
overstated it.

**How to apply:** anywhere this project reports "N% of pairs reverse" (the
paper draft, P1-11's figures, P5-04's stress-test seed set), cite the
Bonferroni figure, not the uncorrected one. The uncorrected variant exists
in the results file for continuity/comparison, not as an alternative
headline number to pick opportunistically.

**Decided by:** Agent, while executing task P1-09. Caught via a targeted
sensitivity check (varying the threshold on a 3-task sample) before
trusting the initial single-threshold run's headline number, in the same
spirit as this project's other threshold/variant sensitivity checks
(P1-02's ambiguity threshold, P1-03's four-variant table).

---

## 2026-09-03 — P1-06 bias/variance decomposition: compute scope, shared-draw design, and a BLAS crash

**Context:** `plan/02-phase1-datadecide.md` P1-06 is "the core result" -- for
every (extrapolator, design, recipe, task), bootstrap-resample (B>=200,
two schemes) and decompose the resulting spread into estimation variance
and squared bias. Read literally across the full grid this project has
used since P1-04 (6 fitters x 3 designs x 25 recipes x 11 tasks), this is
~2 million individual scaling-law fits.

**Decision 1 -- run the full grid (no fitter/design cuts), parallelized
across processes, not scaled down.** A back-of-envelope estimate from
P1-04's own per-fit timing (~40-80ms with 8 restarts) put a serial run at
16-40+ hours -- too long to just run, but this machine has 20 CPU cores
and each (fitter, design, task, scheme) combination's ~5,000 fits are
embarrassingly parallel. Rather than cut fitters or designs (which would
have weakened the actual scientific comparison P1-08 needs -- predicted
vs. observed accuracy for *every* method), the fix was
`concurrent.futures.ProcessPoolExecutor` over the 396 (fitter, design,
task, scheme) work units, each running its own B=200 x 25 recipes
sequentially inside one worker. Empirically verified via two smoke tests
against real data (not synthetic) before committing to the full run: a
single real fit (TwoStepLadder, the fitter expected to be slowest) took
~41.5ms, giving a full-grid estimate of ~75-90 minutes wall-clock with
20-way parallelism -- long enough to run as a background job, short enough
not to need reducing B below the plan's own "B >= 200" floor or dropping
any fitter/design from the grid.

**Decision 2 (a real bug, caught before it could waste an hour) -- BLAS
must be pinned to 1 thread per worker process.** The first real
process-pool run crashed immediately: `OpenBLAS error: Memory allocation
still failed after 10 retries, giving up`, then `BrokenProcessPool`. Root
cause: numpy/scipy link against a multi-threaded BLAS that, left to its
own defaults, spawns its own thread pool *inside every worker process* --
20 worker processes x up to 20 BLAS threads each is up to 400 threads
competing for memory on a 20-core machine, and every one of this script's
fits works on <=12 data points, far too small for BLAS multi-threading to
help even if it didn't crash. Fixed by setting
`OMP_NUM_THREADS`/`OPENBLAS_NUM_THREADS`/`MKL_NUM_THREADS`/`NUMEXPR_NUM_THREADS`
to `"1"` via `os.environ.setdefault(...)` *before* numpy/scipy are
imported anywhere in the module -- required specifically before the
import, not just before `main()` runs, because Windows' spawn-based
multiprocessing re-executes the whole module top-to-bottom in every
worker process, including its imports. Re-verified against real data
after the fix: 0 failed fits across two smoke tests (11,000 and 220,000
individual fits respectively).

**Decision 3 -- seed-bootstrap and parametric-bootstrap both draw ONE
shared random pattern per (scale, replicate), applied identically to every
recipe, rather than independent draws per recipe.** The plan requires the
pairwise statistic `D_k = mu_hat_k*(s*) - mu_hat_k(s*)` to be "computed
from the same bootstrap replicate (so the correlation between the two
arms' fits is preserved)" and calls this "a real and important effect."
If every recipe drew independent randomness, there would be no shared
condition for a correlation to survive in the first place -- two recipes
evaluated at the same scale on the same benchmark instances share real
correlated noise (a hard eval instance is hard for every recipe; a
checkpoint-timing coincidence at a given step affects whichever recipes
happen to be evaluated near it). Implemented as: one rng per (design,
task, scheme, replicate) -- deliberately *not* keyed on fitter or recipe
-- draws one resample-index pattern (seed bootstrap) or one standard-normal
`z` (parametric bootstrap) per proxy scale; every recipe's own observed
values are then perturbed by that same shared pattern/z (recipe-specific
magnitude for parametric, since each recipe keeps its own noise variance;
recipe-specific *values* selected by the same slot pattern for seed
bootstrap). See `src/pdt/analysis/bootstrap.py`'s module docstring for the
full reasoning. Each fit's own multi-start-restart randomness is still
independently seeded per (fitter, design, task, scheme, recipe, replicate)
-- that's a numerical-optimization detail, not a scientific correlation
source, and doesn't need to be shared.

**Decision 4 -- `sigma2_target` for the pairwise decomposition is
`sigma2_target(k*, t) + sigma2_target(k, t)`, not re-derived.** The plan
gives the marginal formula (`sigma2_extrap_hat_k = max(0, bias_hat_k^2 -
v_hat_k/B - sigma2_target(k,t))`) but doesn't spell out the pairwise
analogue. Following the same "these are two independent training runs"
reasoning `decision_accuracy.pairwise_decision_accuracy`'s pooled-variance
calculation already uses, the noise in the *difference* of two
independent estimates is the sum of their individual noises. Reuses
`bootstrap.bias_variance_decomposition` unchanged for both the marginal
and pairwise cases -- it doesn't care whether its input series is a raw
`mu_hat^(b)` series or a difference series `D_k^(b)`, only that `mu_true`
and `sigma2_target` are the matching quantities for whichever series was
passed.

**Decision 5 -- a per-(fitter, design, task, scheme, recipe) cell needs
>=20 successful bootstrap replicates (10% of B=200) or it's flagged
`insufficient_replicates` rather than reporting a decomposition computed
from too few points.** Individual bootstrap-replicate fit failures are
expected to be rare but not impossible (a resampled/perturbed trajectory
can occasionally be harder to fit than the original), and per this
project's standing rule (P1-04's `FitFailure` handling; the plan's own
"log every failed fit, never drop silently" for P1-04) a failure is
evidence, not noise to average away. In the actual run: 0 fits failed
across both smoke tests; the real full run's failure count is recorded in
`results/p1_06_decomposition.json`'s `n_fits_total_failed`.

**Decided by:** Agent, while executing task P1-06. Verified via two
end-to-end smoke tests against real (not synthetic) cached data before
launching the full run: a reduced-scope run through the actual `main()`
entry point (2 fitters, 1 design, all 11 tasks, B=10, 44 work units,
220,000 individual fits, 0 failures) confirmed the full pipeline --
multiprocessing, JSON serialization of numpy float64 results via the
existing `provenance` encoder, aggregation -- end to end before spending
the ~75-90 minutes on the real B=200 full-grid run.

**Decision 6 (found after the first full run completed) -- results file
must round to 8 significant figures and drop two redundant fields per
recipe entry.** The first full run wrote a 7.4MB
`results/p1_06_decomposition.json` -- over this project's 5MB
pre-commit limit (`check-added-large-files --maxkb=5000`). Root cause:
~19,400 per-recipe decomposition entries (9,900 marginal + 9,504
pairwise across 396 combos), each serializing 3 float64 values at full
~17-digit precision (pure noise for a bootstrap estimate off B=200
replicates -- roughly 2 meaningful digits at best) plus two fields
(`mean_prediction`, `n_replicates`) that are either derivable
(`mean_prediction = mu_true + bias_hat`) or constant in the overwhelmingly
common case (`n_replicates == 200` whenever not flagged
`insufficient_replicates`) and read by no downstream consumer. Fixed by
rounding every reported float to 8 significant figures
(`_round_sigfigs`) and dropping both redundant fields, verified against
the *actual already-computed* first run's data (not a synthetic guess)
before spending another ~2.5 hours re-running: projected 2.79MB, comfortable
headroom under the limit. Did not hand-edit the existing 7.4MB file into a
smaller one and commit that -- results here must be exactly what running
`experiments/p1_06_decomposition.py` produces, so the fix went into the
script and the whole ~2.5-hour computation was re-run from scratch rather
than post-processed.

---

## 2026-09-04 — P1-06 finding: the sigma2_extrap/v ratio falls with compute, not rises

**Context:** `plan/02-phase1-datadecide.md` P1-06 states an explicit
"signature prediction": *"the ratio `sigma2_extrap_hat / v_hat` grows with
compute [in `S_fit`], because `v` shrinks and `sigma2_extrap` does not."*
This is presented as the theory's own falsifiable expectation, not a
tentative guess.

**Finding: the opposite happens, for every one of the 6 fitters, at every
step from `<=150M` to `<=300M` to `<=530M`.** From
`results/p1_06_decomposition.json`'s `ratio_vs_compute` (median across all
275 (task, recipe) cells, `seed_bootstrap` scheme):

| Fitter | ratio @150M | ratio @300M | ratio @530M |
|---|---|---|---|
| ConstantExtrapolator | 1612.6 | 574.0 | 195.1 |
| PowerLawN | 9.57 | 7.21 | 5.20 |
| PowerLawC | 20.79 | 16.10 | 11.98 |
| ChinchillaND | 8.81 | 5.20 | 3.42 |
| TwoStepLadder | 16.37 | 11.32 | 10.70 |
| LogLinear | 310.5 | 272.7 | 230.2 |

Every single row falls monotonically. Looking at `median_sigma2_extrap_hat`
and `median_v_hat` separately (not just their ratio) shows why: both
*do* shrink as the design grows, but `sigma2_extrap_hat` shrinks
faster than `v_hat` -- e.g. PowerLawN's `v_hat` is roughly flat
(2.72e-3 -> 3.48e-3 -> 3.47e-3, if anything drifting up slightly) while
its `sigma2_extrap_hat` falls by more than 30% (2.10e-2 -> 1.79e-2 ->
1.45e-2). The plan's prediction assumed `v` would be the one doing the
shrinking; empirically here it's `sigma2_extrap` that responds most to a
larger design.

**Why this is plausible, not just noise:** a design with a larger largest
size (530M vs 150M) is extrapolating a shorter *relative* distance to the
1B target, which should plausibly reduce bias more than it reduces the
bootstrap-estimated variance of an already-well-identified fit (`v_hat`'s
flatness suggests these fits are not variance-starved even at the
smallest design -- 10 scales is already comfortably above every fitter's
minimum data requirement, so adding more scales mostly sharpens *where*
the curve is anchored, i.e. bias, more than it sharpens the *spread*
across bootstrap replicates).

**How to apply:** do not average over this or reframe it as "roughly
matches the theory." State it plainly in `docs/findings/p1_06.md` (the
plan's own required deliverable, which must say "plainly whether
`sigma2_extrap` is large, small, or task-dependent") as a real
discrepancy between the stated theoretical expectation and this
empirical ladder, and flag it forward into P1-08 (does the bound predict
the 80% ceiling) and, per the plan's own P1-07 instructions, into P2 as a
theory-refinement candidate if P1-07's actual bound-tightness check also
shows something inconsistent with the marginal-form theory as currently
stated. This is exactly the kind of result the plan's own review gates
(plan/09-review-gates.md) exist to surface to the PI rather than paper
over -- reported here, not adjusted to fit the prediction.

**Decided by:** Agent, while executing task P1-06, reading the actual
`ratio_vs_compute` table before writing STATUS.md rather than assuming
the plan's stated direction would hold.

---

## 2026-09-14 — Two real bugs found by external review, fixed, results regenerated

**Context:** PR #12's reviewer found two real correctness bugs in `src/pdt/scaling/`,
both with concrete, executable reproductions, and flagged that the resulting
mis-fits/mis-predictions propagate through every downstream task that fits a scaling
law (essentially all of Phase 1 onward) since PowerLawN/ConstantExtrapolator are used
throughout.

**Bug 1 (P1): `multi_start_fit`'s uniform-random restart initialization can silently
converge to the wrong answer with all restarts agreeing.** `x0 = rng.uniform(bounds[0],
bounds[1])` samples an exponent parameter like `alpha` linearly over `[1e-3, 10]` --
almost all of that mass lands on `alpha >~ 1`, where `N^-alpha` and its derivatives
underflow to numerically zero for the parameter counts this project fits over
(1e6-1e9): a flat region with no gradient signal. `scipy.optimize.least_squares` can
report `success=True` there anyway (it stops on step size, not residual, going to
zero), so **every one of the default 8 restarts can land in that flat region and agree
with each other** -- passing the function's own `objective_spread`-based multi-start
sanity check while still being badly wrong. Reproduced exactly as the reviewer gave it:
`PowerLawN(rng=np.random.default_rng(1))` fit to a noiseless `y = 0.9 - 2*N^-0.1` curve
(`N` from 1e6 to 1.5e8) predicted 0.504 at the target scale instead of the true 0.648,
with all 8 restarts converging to the identical wrong point (`objective_spread` ~1e-18).

**Fix:** `multi_start_fit` gained a `log_uniform_dims` parameter naming which parameter
indices are decay-rate exponents; those are now drawn log-uniformly over their own
bounds instead of linearly, concentrating restarts in the region where the fit's
gradient signal actually exists. Applied to every fitter with an exponent parameter:
`PowerLawN`, `PowerLawC` (`alpha`, index 2), `ChinchillaND` (`alpha` and `beta`,
indices 2 and 4), `TwoStepLadder`'s step 1 (`alpha1`, index 2). Re-running the exact
counterexample now recovers the true curve exactly (`theta = [0.9, -2.0, 0.1]`,
`best_cost ~4.5e-30`). Regression tests added:
`tests/test_scaling.py::test_power_law_n_recovers_a_small_alpha_noiseless_curve_across_seeds`
(the exact counterexample, checked across 5 seeds, not just the one reported) and
`test_multi_start_fit_log_uniform_dims_avoids_the_flat_high_alpha_region` (a direct,
model-agnostic before/after check of the fix itself).

**Bug 2 (P2): `ConstantExtrapolator` used the first observation at the largest scale,
not the average of every replicate there.** `values[idx]` for whichever row happened to
be first at max-`N`, when the interface accepts (and every real caller passes) a
replicate history -- several seeds at the same size. Reproduced exactly as given:
scales `[(1,1),(2,1),(2,1)]`, `y=[0,0.1,0.9]` predicted 0.1 (the first n=2 row), not the
mean 0.5; reordering the last two rows changed the answer.

**Fix:** average every observation at the largest scale (respecting the `weights`
argument when given), not just the first one encountered. Three regression tests
added, covering averaging, order-independence, and weighted averaging.

`results/p1_04_extrapolation.json` (and every downstream results file computed from a
scaling-law fit) needs regenerating with both fixes in place -- see the follow-up
decisions.md entry for the regenerated numbers.

**Decided by:** Agent, addressing PR #12's review. Full suite: 136 passed, 100%
coverage on `src/pdt/scaling/base.py` and `src/pdt/scaling/fitters.py`.

## 2026-09-14 — P1-04 results regenerated with both fixes: headline finding unchanged, individual fitter accuracies shift

**Context:** follow-up to the entry immediately above. `results/p1_04_extrapolation.json`
regenerated via `PDT_OVERWRITE=1 uv run python experiments/p1_04_extrapolation_baselines.py`
on a clean tree with both scaling-law bugs fixed.

**Headline finding is unchanged:** still 0/18 (fitter, design) combinations beat
single-scale training at matched compute. `summary.n_beat_single_scale_at_matched_compute`
is `0` both before and after, same as `summary.winners == []`. The consistency check
(`ConstantExtrapolator`'s predictions matching P1-03's own reported numbers) still
passes.

**Individual accuracies moved, in the direction the bug predicts.** Every fitter with a
decay-rate exponent parameter (the ones the `log_uniform_dims` fix touches) changed;
`ConstantExtrapolator` and `LogLinear` (no exponent parameter, untouched by the fix) are
bit-for-bit identical before and after, which is itself a useful sanity check that the
fix is scoped correctly. Macro-averaged decision accuracy (including ties), by fitter
and design:

| fitter | design | before | after |
|---|---|---|---|
| PowerLawN | S_fit≤150M | 0.6452 | 0.7376 |
| PowerLawN | S_fit≤300M | 0.6006 | 0.8097 |
| PowerLawN | S_fit≤530M | 0.6891 | 0.8273 |
| PowerLawC | S_fit≤150M | 0.6973 | 0.7358 |
| PowerLawC | S_fit≤300M | 0.6915 | 0.7645 |
| PowerLawC | S_fit≤530M | 0.7164 | 0.8179 |
| ChinchillaND | S_fit≤150M | 0.7203 | 0.7624 |
| ChinchillaND | S_fit≤300M | 0.7497 | 0.8148 |
| ChinchillaND | S_fit≤530M | 0.7858 | 0.8482 |
| TwoStepLadder | S_fit≤150M | 0.6942 | 0.5979 |
| TwoStepLadder | S_fit≤300M | 0.7082 | 0.6197 |
| TwoStepLadder | S_fit≤530M | 0.7697 | 0.6773 |
| ConstantExtrapolator | (all 3) | 0.7627 / 0.8252 / 0.8509 | unchanged |
| LogLinear | (all 3) | 0.7639 / 0.8148 / 0.8494 | unchanged |

`PowerLawN`, `PowerLawC`, and `ChinchillaND` all got *more* accurate after the fix (by
4-21 points) -- the old buggy initialization was landing genuine fits in the numerically
flat high-alpha region often enough to measurably drag down decision accuracy, not just
occasionally. `TwoStepLadder` moved the other way, *down* by 9-11 points: its step 1 also
fits an `alpha`-like exponent, and the old bug's flat-region fits apparently happened to
produce extrapolations that agreed with the true ranking more often than the genuinely
optimal fits now do. Neither direction is surprising once the mechanism is understood --
the old numbers weren't measuring "how good is this functional form", they were partly
measuring "how did this particular numerical failure mode happen to land" -- but it means
any pre-fix conclusion about `TwoStepLadder` specifically (e.g. "it's the best of the
exponent-based fitters") should be treated as an artifact of the bug, not a real result.

**Decided by:** Agent. Regeneration run completed cleanly (`git_dirty: false` in the
written provenance); no code changes in this entry, data only.

---

## 2026-09-14 — P1-04 results regenerated again: both the scaling-fitter fix and the group_by determinism fix are now in the same file

**Context:** this branch (`phase1/groupby-determinism-audit`, PR #14) and
`phase1/scaling-fitters` (PR #12) each independently regenerated
`results/p1_04_extrapolation.json` from a clean tree, from two different
fixes to two different bugs (the group_by summation-order bug above, and
the scaling-law initialization/replicate-averaging bugs in the entries
above that). Merging PR #12's fix forward into this branch produced a
real conflict in the results file itself -- both versions are genuine,
correct regenerations of their own fix in isolation, but neither reflects
both fixes at once. Per this project's provenance discipline (never
hand-merge a generated results file), resolved by regenerating fresh from
the merged code, which now has both fixes applied together, rather than
attempting to reconcile the two JSON payloads by hand.

**Result:** `PDT_OVERWRITE=1 uv run python experiments/p1_04_extrapolation_baselines.py`
on the merged, clean tree. Headline finding still unchanged (0/18 combinations
beat single-scale at matched compute); the `ConstantExtrapolator`-vs-P1-03
consistency check still passes. Superseded both parents' versions of this
file; no further diffing against either parent version individually is
meaningful since both were missing one of the two now-combined fixes.

**Decided by:** Agent, resolving the merge of PR #12 into PR #14.

---

## 2026-09-14 — P1-09's Bonferroni threshold was actually a ~12x-too-loose normal approximation; corrected reversal rate is 1.0%, not 15.2%

**Context:** PR #15's reviewer found that `pair_effect_size` is a t-like
statistic -- both `sigma2_a` and `sigma2_b` are estimated from only
`n_seeds=3` observations each -- but the Bonferroni-corrected significance
threshold used `scipy.stats.norm.ppf`, a standard-normal quantile, as if
the variances were known exactly. Reproduced exactly as given: at `df=4`
(the pooled-equal-variance case this project's real `n_seeds=3` gives
everywhere), the normal-based cutoff's actual two-sided false-positive
rate under the correct `t(4)` distribution is 0.0435, not the intended
`0.05/14=0.00357` -- **more than 12x the nominal rate**, meaning the
previously-committed "Bonferroni-corrected" 15.2% reversal rate
(2026-09-03 entry above) was substantially inflated by the same kind of
multiple-comparisons problem it was supposed to be correcting for, just a
smaller version of it.

**Fix:** `rank_reversal.welch_satterthwaite_df()` computes a per-(task,
size, pair) cell Welch-Satterthwaite degrees of freedom from each
recipe's own seed variance (they differ in practice, so pooling them into
a single fixed df is itself an approximation this avoids), and
`p1_09_rank_reversals._bonferroni_t_threshold()` uses `scipy.stats.t.ppf`
at that df instead of a single fixed normal quantile shared across every
cell. Four regression tests added (equal-variance recovers the pooled
`df=4` case, unequal variance gives a lower df, both degenerate cases
return `None` and fall back to an infinite threshold rather than
crashing).

**Regenerated `results/p1_09_rank_reversals.json` with the fix (plus the
inherited P1-04 fitter fixes and the group_by determinism fix, both
already merged forward into this branch) on a clean tree.** The corrected
Bonferroni-calibrated reversal rate is **1.0%** (32/3300 pairs), down from
the previously-reported 15.2% -- a much sharper conclusion than the earlier
number suggested, though still nonzero (rank reversals are real, just far
rarer at the properly-calibrated significance level than the miscalibrated
threshold made them look). The uncorrected `1.0`-threshold figure is
unaffected by this fix (61.7%, matching the earlier entry almost exactly --
the small residual difference is downstream of the P1-04/group_by fixes'
effect on `seed_variance`, not this fix) since it never used the Bonferroni
threshold at all.

**How to apply:** any paper draft, figure, or claim citing "15.2% of pairs
reverse" (the number this project's own earlier decisions.md entry and
`primary_threshold_label: "bonferroni"` pointed to) must be updated to
1.0% -- the earlier number was wrong, not superseded by a policy choice.
The uncorrected 61.7% figure's status as "kept for continuity, not the
headline" (2026-09-03 entry) is unchanged.

**Decided by:** Agent, addressing PR #15's review. Full suite: 172 passed.
`results/p1_09_rank_reversals.json` regenerated on a clean tree
(`git_dirty: false`).

---

## 2026-09-16 — P1-06 results regenerated with all upstream fixes: the sigma2_extrap/v ratio still falls with compute, more starkly for some fitters

**Context:** follow-up to this branch's own PR #16 review-fix commit
(correlation+1, squared-bias estimator, bootstrap-ID-alignment) and to
every upstream fix merged forward into this branch (`phase1/scaling-fitters`'s
fitter-initialization/replicate-averaging bugs, `phase1/groupby-determinism-audit`'s
summation-order fix, `phase1/rank-reversals`'s calibration fix -- none of
the latter two touch `p1_06_decomposition.py`'s own computation, but the
fitter fix does, directly). `results/p1_06_decomposition.json` regenerated
via `PDT_OVERWRITE=1 uv run python experiments/p1_06_decomposition.py` on
a clean tree: the full grid (6 fitters x 3 designs x 11 tasks x 2 schemes
= 396 work units, B=200 replicates x 25 recipes each), 1,980,000
individual bootstrap fits, **0 failures**. Took ~19.4 hours wall-clock this
run (vs. the ~75-90 minutes the original 2026-09-03 run took) -- almost
entirely because the fitter-initialization fix means restarts now do
genuine optimization work instead of instantly "converging" in the flat
high-alpha region for a large fraction of fits; this is a real, expected
cost of the correctness fix, not a regression to chase down.

**The core P1-06 finding (`sigma2_extrap_hat / v_hat` falls with compute,
contradicting the plan's stated theoretical expectation that it should
rise) survives, for every one of the 6 fitters, with some fitters' ratios
shifting substantially in magnitude.** Median ratio by fitter and design
(`seed_bootstrap` scheme, before -> after both this branch's own fix and
every upstream fix):

| Fitter | @150M before -> after | @300M before -> after | @530M before -> after |
|---|---|---|---|
| ConstantExtrapolator | 1612.6 -> 1611.6 | 574.0 -> 573.0 | 195.1 -> 194.1 |
| PowerLawN | 9.57 -> 31.68 | 7.21 -> 22.57 | 5.20 -> 14.36 |
| PowerLawC | 20.79 -> 14.27 | 16.10 -> 8.34 | 11.98 -> 5.07 |
| ChinchillaND | 8.81 -> 368.69 | 5.20 -> 307.22 | 3.42 -> 275.05 |
| TwoStepLadder | 16.37 -> 0.87 | 11.32 -> 0.21 | 10.70 -> 0.01 |
| LogLinear | 310.5 -> 309.5 | 272.7 -> 271.7 | 230.2 -> 229.2 |

`ConstantExtrapolator` and `LogLinear` (no exponent parameter, untouched
by the P1-04 fitter fix) are essentially unchanged, as expected -- the
small residual shift is from this PR's own squared-bias-formula
correction (always non-increasing, since it subtracts an additional
`v_hat` term) and the group_by determinism fix's last-bit noise, not the
fitter fix. `PowerLawN`, `PowerLawC`, `ChinchillaND`, and `TwoStepLadder`
(all fit an exponent parameter) moved substantially -- most strikingly
`ChinchillaND` (8.81 -> 368.69 at 150M) and `TwoStepLadder` (16.37 -> 0.87,
now falling all the way to **0.01** at 530M). Every single fitter still
falls monotonically across the three designs, exactly as the original
finding reported -- the magnitude shifted (for the affected fitters,
substantially), but the qualitative conclusion (the theory's own stated
signature prediction is contradicted by this data, across the board) is
unchanged and, if anything, now stated with cleaner numbers since they no
longer reflect the numerical-initialization artifact P1-04's bugs
introduced.

**Decided by:** Agent. Regeneration completed cleanly (`git_dirty: false`,
`git_sha` matches this branch's merge commit). `results/p1_07_bound_coverage.json`,
`results/p1_08_ceiling_prediction.json`, and every other downstream
results file computed from P1-06's output still need regenerating once
their own branches merge this fix forward.

---

## 2026-09-19 — Second-round review of P1-06's squared-bias correction: calibrate v_hat for the n=3 bootstrap

**Context:** PR #16's re-review accepted the direction of the previous fix
(subtract the original estimator's own sampling variance) but showed it is
mis-calibrated for the *actual* resampling scheme. n-out-of-n bootstrap
variance of a sample mean is the plug-in variance `s_plug^2/n`, a factor
`(n-1)/n` below the unbiased `sigma^2/n`. With n=3 real seeds, `E[v_hat] = 2/9`
against a true `Var(original mean) = 1/3`, so after subtracting `v_hat` the
unclipped correction still has expectation `1/9` when the true squared bias is
zero. Reproduced independently on 20,000 three-observation datasets with the
shipped function (B=200): mean `v_hat` 0.2225, mean unclipped correction
+0.106, and the *clipped* reported value averaged 0.218 -- the earlier
alternating-values regression test could not detect this because it never
repeated across independent datasets.

**Fix:** `bias_variance_decomposition(..., variance_inflation=...)` now
subtracts `variance_inflation * v_hat`; the seed bootstrap passes
`bootstrap.seed_bootstrap_variance_inflation(n_seeds) = n/(n-1)` (3/2 for three
seeds), for both the marginal and the pairwise (paired-seed difference)
decomposition, since a difference of two seed-means resampled with the same index
pattern is itself an n-out-of-n bootstrap of the n paired differences. The
parametric bootstrap uses 1.0: its `v_hat` is a model-based variance, not the
plug-in variance of an n-observation resample. `p1_06_decomposition._variance_inflation`
computes n from the data and raises if seed counts differ across cells.

**What is and isn't justified.** Exact for a sample mean. For the smooth fits used
here it is the first-order (delta-method) statement of the same fact, and is an
approximation at n=3 and for boundary-pinned or otherwise non-smooth fits -- an
approximation, not a proof, and documented as such in the function docstrings.

**Clipped vs unbiased, now distinguished.** Results carry
`sigma2_extrap_unclipped` (the approximately unbiased squared-bias estimate,
negative about half the time when the true bias is small) alongside
`sigma2_extrap_hat = max(0, .)`, a nonnegative *heuristic* biased upward for
small true bias (E[max(0,X)] > E[X]; checked directly: mean clipped value > 0.05
with zero true bias). Any average over cells that is meant to estimate a mean
squared bias -- including the `ratio_vs_compute` medians -- should be read with
that in mind, and consumers wanting an estimate rather than a floor should use
the unclipped field.

**Validation across independent datasets (not one hand-built series):**
`tests/test_bootstrap.py` simulates 3,000 independent three-observation datasets:
without the calibration the mean unclipped estimate is > 0.08 and > 8 standard
errors above 0; with n/(n-1) it is within 4 standard errors of 0 (and within
0.03). The first, reproducing the reviewer's number, is asserted as a regression
guard so the defect cannot silently return.

**Mechanical:** the added field would push the pretty-printed
`results/p1_06_decomposition.json` (already 4.9 MB) past the repository's 5 MB
`check-added-large-files` limit, so `provenance.write_result` gained
`indent=None` (compact single-line output; default unchanged) and this one
script uses it.

**Also corrected:** `bootstrap.py`'s module docstring still said both schemes
share one draw across recipes, which stopped being true for the parametric scheme
in the previous fix.

**Not yet done in this entry:** `results/p1_06_decomposition.json` regeneration
(requires the new fitters merged in first) and `docs/findings/p1_06.md`.

**Decided by:** Agent, addressing the PR #16 re-review.
## 2026-09-19 — Second-round review of the fitter fix: random starts are not enough; "0/18" was mis-stated

**Context:** PR #12's re-review (and the identical blocker restated on #13-#19,
#27-#34, since they all inherit the fitter blobs) found that the log-uniform
restart fix repaired the original `PowerLawN` counterexample (100/100 seeds) but
the compute-based `PowerLawC` still silently fails: noiseless in-family
`y = 0.9 - 2*C^-0.03` with `default_rng(30)` (and `54`) predicts 0.2463 instead of
0.4004, all eight restarts "converged", `objective_spread ~ 1e-11`, 2 of 100
seeds. Reproduced exactly. Randomized starts can only lower the probability that
every start lands in a flat region, never remove it.

**Fix:** deterministic *informative* starts by variable projection.
`fitters._power_law_starts` (used by `PowerLawN`, `PowerLawC`, and
`TwoStepLadder`'s step 1) and `_chinchilla_starts` (`ChinchillaND`) evaluate a
dense log grid over the exponent(s); for each grid point the linear parameters
are solved exactly by weighted least squares (then clipped to their bounds), and
the three lowest-cost grid points become starting points for `least_squares`,
via a new `multi_start_fit(..., extra_starts=...)` argument, alongside five
(down from eight) random log-uniform restarts, so per-fit cost is essentially
unchanged (measured: `ChinchillaND` 602 ms vs 509 ms per fit on a hard synthetic
curve; power laws 22-240 ms). A start is now informative by construction rather
than by luck. Verified: 100/100 seeds recover noiseless curves for
alpha in {0.01, 0.03, 0.1, 0.3, 0.6}, for both N- and compute-based power laws,
including the reviewer's seeds 30 and 54; `ChinchillaND` recovers across seeds.
Regression tests added for compute-based models, not just `PowerLawN`
(`tests/test_scaling.py`).

**Correction to the headline wording (supersedes the phrasing of the
2026-09-14 entries above, which are left intact per this log's append-only
rule):** "0/18 (fitter, design) combinations beat single-scale at matched
compute" counted the six `<=530M` combinations as losses, but those have *no*
matched-compute comparison at all (`matched_compute_out_of_range: true`,
`beats: null`) -- a missing comparison is not a negative result. The correct
statement is **0 wins among the 12 evaluable comparisons, and 6 unassessed**.
`experiments/p1_04_extrapolation_baselines.py` now reports
`n_evaluable_at_matched_compute` and `n_unassessed_out_of_range` in its summary
and headline print; any downstream text still saying "0/18" (notably the Phase-1
memo, PR #21) must be corrected the same way.

**Not yet done in this entry:** `results/p1_04_extrapolation.json` regeneration
with the new fitters (running as the next commit), and every downstream result.

**Decided by:** Agent, addressing the PR #12 re-review. Full suite: 149 passed.

## 2026-09-19 — P1-04 regenerated with variable-projection fitter starts (PR #12)

`results/p1_04_extrapolation.json` was regenerated on a clean tree
(`git_dirty: false`, `git_sha` b0d1deb) with the robust power-law starts. Headline: **0 / 12
evaluable (fitter, design) combinations beat the single-scale frontier at matched compute; 6 more
have no matched-compute comparison** (the design's compute lies past the single-scale frontier's
range) and are *unassessed*, not losses. Versus the previous run, macro-average accuracy (incl.
ties) rose for every PowerLawN/PowerLawC design (e.g. PowerLawN 150M 0.738 -> 0.761, PowerLawC 300M
0.765 -> 0.815, PowerLawC 530M 0.818 -> 0.848); ChinchillaND was unchanged to within 0.001;
TwoStepLadder changed by at most 0.024 (150M +0.008, 300M -0.024, 530M +0.002). The qualitative
conclusion (extrapolation does not beat single-scale at matched compute on this data) is
unchanged, now resting on fits that recover the true optimum on a 100/100-seed sweep.

**Decided by:** Agent, following the second-round review.

## 2026-09-20 — P1-06 regenerated on the repaired fitters with the calibrated squared-bias estimator (PR #16)

`results/p1_06_decomposition.json` regenerated on a clean tree (`git_dirty: false`, base `f728bc5`): 396 (fitter, design, task) work units,
B = 200 replicates x 2 schemes, **0 of 1,980,000 individual bootstrap fits failed**, ~24.9 h wall (the machine slept for part of it). It uses the variable-projection power-law starts (PR #12), the
`n/(n-1)` seed-bootstrap variance inflation and the unclipped estimator (`sigma2_extrap_unclipped`, stored alongside the clipped heuristic), and compact output (3.4 MB).

Median per-cell `sigma2_extrap_hat / v_hat` (`seed_bootstrap`), previous committed run -> this run, @150M / @300M / @530M:

| Fitter | @150M | @300M | @530M |
|---|---|---|---|
| ConstantExtrapolator | 1611.56 -> 1611.06 | 573.00 -> 572.50 | 194.07 -> 193.57 |
| PowerLawN | 31.68 -> 359.74 | 22.57 -> 305.71 | 14.36 -> 274.08 |
| PowerLawC | 14.27 -> 356.72 | 8.34 -> 308.23 | 5.07 -> 265.69 |
| ChinchillaND | 368.69 -> 376.51 | 307.22 -> 306.72 | 275.05 -> 274.06 |
| TwoStepLadder | 0.87 -> 0.15 | 0.21 -> 0.00 | 0.01 -> 0.00 |
| LogLinear | 309.50 -> 309.00 | 271.67 -> 271.17 | 229.17 -> 228.67 |

Readings (all from this table and the file, not from theory):
- The ratio still **falls as the design grows toward the target for every fitter** (P1-06's original, plan-contradicting finding survives).
- **PowerLawN and PowerLawC moved from 5-32 to 266-360**, i.e. they now behave like ChinchillaND and LogLinear. The old small values are consistent with their
  power-law fits having been stuck in flat-exponent regions before the initialization repair (the reviewers' seed-1/30/54 counterexamples); the new values are
  what a working fit gives. That attribution is an inference from the coincident P1-04 fix, not separately proved.
- **Bias dominates estimation variance by ~200-1600x for every fitter except TwoStepLadder**, whose variance is large (median `v_hat` ~6e-3) and whose bias is not distinguishable from zero.
- **13.6% of cells (672/4950) have a negative unclipped bias-squared estimate** -- the bias is undetectable against the estimation variance there; the clipped `sigma2_extrap_hat` reports 0 for those, which is why any average of the clipped field overstates the mean squared bias.
- The `n/(n-1)` correction is negligible for Constant/LogLinear/ChinchillaND-type cells (their `v_hat` is tiny) and matters only where `v_hat` is large (TwoStepLadder).
- Highest per-task bias at 150M: `hellaswag` (~0.055 for PowerLawN and ChinchillaND); the lowest tasks are near zero/negative (`boolq`).

**Decided by:** Agent, following the second-round review.

## 2026-11-20 — Open Phase 7: target-noise decomposition replaces ETS as the paper's main line

A hostile internal review (outside the repo, at `../paper_plan/PAPER_PLAN.md`) reached three conclusions:
- The course report adds little beyond DataDecide.
- ETS and Theorems 1–4 cannot carry a paper: ETS never certifies on the real replay, the guarantees do not cover the realistic regime, and the plug-in bound is vacuous.
- The usable insight is that observed decision accuracy mixes proxy noise, target (1B) seed noise and true reordering.

An exploratory probe on DataDecide `primary_metric` final checkpoints, not yet a committed result, motivated the phase. Its specific numbers are deliberately not recorded here (Rule 1); N7-02 regenerates them under provenance. Every RQ1–RQ3 analysis of that exact data is therefore labelled exploratory. Confirmatory claims are limited to data frozen in N7-05 and not touched by the probe.

ETS/theory PRs #17–#35 stay open for their own review and are not dependencies of Phase 7. No training without GATE-C7 approval; local GPUs (RTX 4060 laptop, Colab/Kaggle T4) are inference-only.

**Decided by:** PI (2026-11-20, "start executing everything in this plan").

## 2026-11-21 — N7-02 reliability core: results and estimator decisions

Source: `results/n7_02_reliability.json` (DataDecide `primary_metric`, final checkpoints, target 1B, recipe-cluster bootstrap B=1000). **Exploratory** in the Phase 7 sense.

### Results

- **1B test-retest** (one seed vs the mean of the other two), 10-task mean: 0.843 [0.812, 0.874].
- **1-seed proxies against the same held-out 2-seed targets:**
  - 150M: 0.725 [0.700, 0.750]
  - 300M: 0.785 [0.757, 0.809]
  - 530M: 0.810 [0.784, 0.832]
- **Paired gap to test-retest at 530M:** -0.033 [-0.064, -0.002].
- **Seed-held-out strata (circularity-safe).** On the top bin (|z| >= 3 on two seeds), the 3-seed 530M proxy agrees with the held-out third seed 0.952 [0.885, 0.969]. The target's own two-seed mean agrees with that seed 0.973 [0.911, 0.985].
- **Seeds vs scale** (10-task mean, paired CIs):
  - Every pre-listed matched-cost comparison is a near-tie, with a CI covering 0, except 150M x3 vs 300M x1 (-0.033 [-0.063, -0.001]), where scale wins.
  - 530M x3 (0.64 of a 1B run) vs 1B test-retest: -0.005 [-0.038, 0.028].
- **Noise model.**
  - The seed-label ANOVA finds no shared seed effect (median seed-variance share <= 0.02 at every size).
  - The log-variance dispersion test rejects homoscedasticity in at most 3 of 10 tasks at any size, against an expected 0.5 under the null. So pooled per-(task, size) seed SDs are a reasonable first model, but per-recipe variance heterogeneity must be allowed for in N7-03.

### Estimator decisions

- **Brown-Forsythe** has almost no power with 3 seeds per recipe; a 100x SD contrast was not detected in testing. It is kept only as a secondary diagnostic. The new primary heteroscedasticity check is `log_variance_dispersion`, with an exact Monte-Carlo null.
- **Pooled SD** is recomputed on each bootstrap resample.
- **Self-pairs** among duplicated resampled recipes are dropped by recipe id.
- **Bin and 10-task aggregation.** Held-out strata pool hit/scored counts over the three held-out seeds. The 10-task mean is the mean of per-task values.
- **Mutation test.** It caught binning with the held-out seed (a shift of 0.077). An earlier version of the test computed its oracle with the code under test and missed the mutation; it was fixed before commit.

**Decided by:** Agent (orchestrator), N7-02.

## 2026-11-21 — N7-03 decomposition estimator validation: shares fail coverage, error components pass

Source: `results/n7_03_simulation.json`. The design covers 4 tasks x {150M, 530M} vs 1B and 3 generators (Gaussian, empirical recipe structure, heteroscedastic Student-t). Each cell uses 100 simulated suites, each with a recipe-cluster bootstrap CI (B=100).

**The pre-stated criteria were fixed before the first run. One of them FAILED.**

### Coverage over cells (nominal 0.95)

| Estimand | Coverage |
|---|---|
| `da_latent` (proxy vs noise-free target) | 0.99–1.00 |
| `reorder` | 0.94–0.99 |
| `target_noise_err` | 0.91–0.93 |
| Shares of observed error (`share_target_noise`, `share_reorder`) | 0.82–0.87 (fails the ≥0.90 criterion under G1/G2) |

Bias of the error components is at most 0.005 in absolute value. The shares have RMSE 0.11–0.27: they are ratios with a small, noisy denominator (the observed error).

### Posterior predictive checks

These pass:
- The observed 1B test-retest falls inside its 95% predictive interval for **11/11** tasks.
- The held-out-seed stratified agreement falls inside for **95.5%** of 88 (task, size, bin) checks.

So the Gaussian empirical-Bayes noise model reproduces the observed reliability structure.

### Decision

This is not a re-tuning of the estimator; the failure is reported as is.

- The paper's **primary, CI-bearing estimands** are the absolute error components: `da_latent`, `target_noise_err` (equivalently `ceiling`), `reorder` and `proxy_noise_err`. All are in units of the fraction of recipe pairs, with valid coverage.
- The shares are reported **only as descriptive point summaries without CIs**, labelled as such.
- N7-05 freezes this choice before any confirmatory data is touched.
- `target_noise_err` coverage at 0.91–0.93 is slightly below nominal. Its intervals are reported as approximately 95%, and a sensitivity analysis using a wider (99%) interval is part of N7-06.

**Decided by:** Agent (orchestrator), N7-03; flagged to the PI.

## 2026-11-21 — N7-06 exploratory decomposition: target noise caps decision accuracy near 0.92, but true reordering is real at every proxy scale

Source: `results/n7_06_decomposition.json`. DataDecide `primary_metric`, 3-seed proxies vs the 3-seed 1B target, recipe-cluster bootstrap B=200. **Exploratory.** 19 of 143 cells had their between-recipe covariance clipped to PSD (recorded per cell).

10-task mean with 95% CIs:

| Proxy | da_obs | ceiling (1 - target_noise_err) | reorder | proxy_noise_err |
|---|---|---|---|---|
| 150M | 0.758 | 0.915 [0.891, 0.937] | 0.220 [0.125, 0.286] | 0.125 [0.107, 0.152] |
| 300M | 0.825 | 0.915 [0.894, 0.936] | 0.098 [0.049, 0.128] | 0.114 |
| 530M | 0.849 [0.823, 0.872] | 0.914 [0.895, 0.938] | 0.078 [0.036, 0.118] | 0.096 [0.079, 0.119] |

### Readings

- **The ceiling.** The 3-seed 1B target itself misorders about 8.5% of recipe pairs relative to its noise-free means. So DataDecide-style decision accuracy cannot be expected to exceed about 0.915 for ANY proxy.
- **Cross-task spread of the ceiling.** Per task it ranges from 0.78 (BoolQ) and 0.84 (SocialIQA) to 0.98 (HellaSwag, MMLU).
- **True reordering is real at every scale.** The genuine cross-scale reordering of recipe means falls from 0.22 at 150M to 0.078 at 530M. Its CI excludes 0 at 530M.
- **Correction to the plan's framing.** The plan's working thesis that most residual error at 300M and above is target noise is **not supported**. On the sequential split, removing target noise fixes only about 13% of the observed error at 530M. Target errors concentrate on near-tied pairs, where the proxy is already close to a coin flip. True reordering (about 52%) and proxy noise (about 35%) account for the rest.
- **What survives.** The defensible headline is:
  - the measurable ceiling, of about 0.915;
  - the three-way decomposition by scale;
  - high accuracy on pairs the target resolves (N7-02: 0.952 at 530M on the top bin).
- **Hypothesis thresholds.** N7-05 uses these numbers to set its thresholds and labels them as derived from exploratory data.

**Decided by:** Agent (orchestrator), N7-06; flagged to the PI as a framing change.

## 2026-11-21 — N7-09 implementation choices (recorded before the confirmatory run)

These fill in details that `docs/preregistration.md` section 4 left open. None changes a hypothesis or a criterion.

- **I0: what decides a match.** It is decided by **scores**: all 10 tasks within 1e-6 of the frame's `primary_metric`, with one seed-name mapping per size.
  - The archive's checkpoint is the step nearest the frame's final step.
  - Whether the step label equals the frame's final step is recorded per cell, but does not decide the outcome. Some archives label checkpoints with slightly different step numbers.
  - The primary normalisation per task is the one that reproduced the C4 1B `default` scores exactly:
    - `acc_uncond` for ARC-Challenge, CSQA and OBQA;
    - `acc_per_char` for ARC-Easy, HellaSwag, PIQA and SocialIQA;
    - `acc_raw` for BoolQ and Winogrande;
    - for MMLU, the macro average of `acc_raw` over its 57 subjects.
- **I1: item variance of a pairwise gap.** This is the with-replacement variance of the seed-averaged per-item difference, computed within each MMLU subject block.
- **I2: population-level ceiling.**
  - The EB estimator gains an optional `extra_target_noise_var` argument. Its default is 0, which leaves every earlier result unchanged; a test checks this.
  - It is set to half the mean paired item-gap variance of the task. That is an approximation, because item noise is correlated across recipes that are scored on the same items.
  - The 530M proxy is used to estimate the between-recipe covariance.
- **I3: resolved share.** A Welch test with zero variance in both arms (a NaN p-value) counts as unresolved.

**Decided by:** Agent (orchestrator), N7-09, before the run.

## 2026-11-21 — N7-10 S1 implementation choices (recorded before the run)

- **Metric.** The comparison uses `acc_per_char` on both sides. It is the only accuracy metric available in both `signal-and-noise` and the DataDecide frame for all 10 shared OLMES tasks, whereas the frame's `primary_metric` mixes normalisations.
- **Runs.** Only the 10 initialisation-seed runs (`run_type == "seed"`) are used, scored at each run's final step. The data-order runs and the high-eval-interval rerun are excluded.
- **Data.** The parquet file is pinned to the dataset revision recorded in the result's provenance.

**Decided by:** Agent (orchestrator), N7-10, before the run.

## 2026-11-21 — Confirmatory outcomes so far: N7-09 I0 GATE, N7-10 S1 not met

### N7-09 I0 failed, so the task is at a GATE per the pre-registration

Source: `results/n7_09_instances.json`.

- **What matched.** 469 of 475 prefetched (recipe, size, seed) archives reproduce the frame's `primary_metric` exactly, under a consistent seed mapping:
  - `seed-2` = `default`;
  - `seed-14`/`seed-15` = `small aux 2/3`;
  - at 1B, `seed-4`/`seed-5` = `large aux 2/3`.
- **What failed.** 6 cells do not: DCLM-Baseline (QC 20%) at 530M and 750M, one DCLM 75/25 750M seed, and **Dolma1.7 (no math, code) at 1B, seed `large aux 2`**.
- **Why.** In every one of these the released instance archive simply lacks the frame-final checkpoint. For example, the 1B archive stops at step 57500 rather than 69369.
- **Status.** I1–I3 were not run. The PI decides.

### N7-10 S1: the pre-registered criterion was not met

Source: `results/n7_10_seed_noise.json`.

- 5 of 8 shared tasks have a DataDecide/Signal-&-Noise 1B seed-SD ratio within [0.5, 2]; the criterion needed 7. The ratios outside the range are:
  - ARC-Easy 2.68;
  - CSQA 2.02;
  - HellaSwag 0.48.
- BoolQ and OBQA have no `acc_per_char` rows in Signal & Noise.
- **Reading.** This is descriptive only (different data mix, OLMo-2 vs OLMo-1, different pipeline). It says the seed-noise level is not transferable across setups. It does not say whether DataDecide's own 3-seed estimate is wrong; S2 (PolyPythia, same pipeline) tests that.

**Decided by:** Agent (orchestrator); N7-09 GATE raised to the PI.

## 2026-11-21 — N7-09 GATE resolved by the PI: one recipe dropped (pre-registered deviation)

- **Decision.** The PI chose to run I1–I3 on the **24 recipes** whose 1B instance archives are complete. Dolma1.7 (no math, code) is excluded, because its 1B `large aux 2` archive stops at step 57500 instead of 69369.
- **Status.** This is a deviation from `docs/preregistration.md` section 4, recorded here before the re-run.
- **Unchanged.** I0 is still reported as failed (6/475 cells). The hypotheses and criteria are unchanged.
- **Scope.** The 530M and 750M archive gaps do not affect I1–I3, which use only 1B, plus the 530M frame scores for the between-recipe covariance.

**Decided by:** PI (2026-11-21, GATE answer "Drop 1 recipe").

## 2026-11-21 — N7-09 confirmatory results (24 recipes, 1B target)

Source: `results/n7_09_instances.json`. Two independent runs gave identical payloads.

### I1 (estimation)

Item sampling contributes a median **0.44** of the variance of a 1B pairwise score gap (mean over the 10 tasks of the per-task median over pairs). The rest is 3-seed seed noise.

- **Per task:** it ranges from 0.04 (BoolQ) to 0.69 (MMLU).
- **Implication.** Benchmark-item noise is about as large as training-seed noise for recipe decisions at 1B. Seed-only analyses, including DataDecide's own, understate target noise relative to the task population.

### I2: criterion met

- **Ceilings.** The population-level ceiling is 0.892, against a fixed-item ceiling of 0.917. The 3-seed 1B ranking is judged against recipe means over the item population (I2) or on the fixed benchmark items (fixed).
- **Difference.** −0.025 [−0.031, −0.018].
- **Per task:** the largest drops are OBQA (0.893 → 0.839), WinoGrande (0.909 → 0.851) and PIQA (0.899 → 0.855).

### I3: criterion met, with an interpretation limit

- **Result.** The paired item-level sign test resolves 0.481 of 1B pairs, against 0.095 for the seed-only Welch test (Bonferroni over 300 pairs, alpha 0.05).
- **Limit.** The sign test conditions on the trained models: seed-averaged correctness per item, with no seed variance. So it answers "do these trained models differ on this item population?", not "do the recipes differ?".
- **Consequence for the paper.** It is presented as evidence that, **with the trained models held fixed, the benchmark items separate most pairs**, so recipe-level resolution is limited mainly by training-seed noise. It is never presented as more recipe pairs being resolved.

**Decided by:** Agent (orchestrator), N7-09.

## 2026-11-22 — Pre-registration Amendment 1: S2 criterion recalibrated (PI-approved deviation)

- **Problem.** The pre-registered S2 threshold (≤ 0.30) is below what ideal Gaussian noise produces: 0.39 with known σ, and a median of about 0.33 against a 10-seed SD. The check would have failed whatever the data.
- **Fix.** It is replaced by a one-sided test against the exact Gaussian Monte-Carlo null of the same statistic (`src/pdt/analysis/seed_noise.py`).
- **Tests** (`tests/test_seed_noise.py`):
  - The test holds its size under Gaussian noise: at most 7 of 40 rejections, against an expected 2.
  - It rejects when one seed per cell is an outlier.
- **Status.** Recorded before any PolyPythia data existed. The analysis script `experiments/n7_10_s2_polypythia.py` is committed now, before the data.

**Decided by:** PI (2026-11-22: "fix this in the best way possible").

## 2026-11-29 — N7-08 and N7-12 (exploratory): the decomposition is robust to the target choice; a tie-aware rule fixes noise errors but not reordering errors

### N7-08: target-definition sensitivity

Source: `results/n7_08_alt_targets.json`. The N7-06 decomposition was repeated with a 530M target instead of 1B, and with `acc_per_char` instead of `primary_metric`.

- **The ceiling is stable.** It is 0.895–0.915 in all four configurations; at 1B, 0.915 on `primary_metric` and 0.906–0.912 on `acc_per_char`. Test–retest is 0.833–0.843.
- **True reordering shrinks as the proxy approaches the target in every configuration:**

| Target, metric | Proxy | reorder |
|---|---|---|
| 1B, `primary_metric` | 150M | 0.221 |
| | 530M | 0.078 |
| 530M, `primary_metric` | 150M | 0.165 |
| | 300M | 0.061 |
| 1B, `acc_per_char` | 150M | 0.200 |
| | 530M | 0.046 |

- **Caveat.** `acc_per_char` shares models and items with `primary_metric`, so it is a sensitivity check, not independent evidence.

### N7-12: tie-aware decision rule

Source: `results/n7_12_tie_rule.json`.

- **The rule.** Declare the proxy's winner only when the proxy |z| ≥ c. The threshold c is chosen by leave-one-task-out calibration to a requested latent accuracy; latent means against the noise-free 1B means under the EB model.
- **Results at a requested latent accuracy of 0.95:**

| Proxy | Pairs decided | Mean latent accuracy | Worst task | Accuracy vs the noisy 3-seed target |
|---|---|---|---|---|
| 530M | 0.72 | 0.945 | 0.864 | 0.924 |
| 300M | 0.62 | 0.946 | — | — |
| 150M | 0.31 | 0.933 | — | — |
| 60M | 0.18 | 0.903 | 0.47 | — |

  If 530M always decides, its latent accuracy is 0.868.
- **The pairs it abstains on are true near-ties.** At 530M the median true 1B gap is about 1.0 seed-SD for abstained pairs, against 4.7 for decided pairs.
- **The limitation.** At small scale the rule cannot reach the requested accuracy, because most errors there are true reordering (N7-06), which no confidence threshold detects.
- **The usable recommendation for the paper.** Abstain on |z| below about 1.3 at 300M–530M and report "too close to call"; do not trust any threshold at 150M or below. All of this is exploratory.

**Decided by:** Agent (orchestrator), N7-08 and N7-12.

## 2026-11-29 — N7-14 CSD: exploratory development on OLMES-10, then frozen (Addendum 2)

Source: `results/n7_14_dev.json`, leave-one-task-out on OLMES-10, predicting observed 1B pair outcomes.

- **Calibration.** CSD-pooled is well calibrated: ECE 0.015–0.042 across proxies 60M–530M. The noise-only rule (rho = 1) gives 0.035–0.102 and is overconfident at small scales.
- **Against ranking with constant confidence.** CSD's Brier score is better by 0.024–0.027 at every proxy size, and every CI excludes 0.
- **Against plain ranking and extrapolation.** Better by 0.045–0.110.
- **Against noise-only.** The Brier difference is small (≤ 0.008), and its CI includes 0.
- **Decisions are unchanged.** Accuracy of the predicted winner is identical by construction: CSD changes how far each decision should be trusted, not which recipe it picks.
- **Fitting only up to 530M** (the "scale extrapolation" regime) gives the same results as fitting up to 1B. The curve barely moves: a = 2.47 vs 2.41, b = −0.50 vs −0.46.
- **No proxy-size term.** Adding log proxy compute to the curve changes little (0.07 per decade), so the ratio-only form is kept.
- **Anchored variant.** It helps only at 60M. CSD-pooled is primary because it needs just one proxy scale.

**Decided by:** Agent (orchestrator), N7-14. The confirmatory test is pre-registered in `docs/preregistration.md`, Addendum 2.

## 2026-11-29 — N7-14 CONFIRMATORY: CSD supported on all four pre-registered hypotheses

Source: `results/n7_14_confirmatory.json`, frozen at `ff2f362`. The data are SciQ, LAMBADA and BLiMP for proxies 150M, 300M and 530M, predicting the observed 3-seed 1B outcomes. The transfer curve was fit on OLMES-10 using targets ≤ 530M only.

| | Comparison | Result | Benchmarks in direction | Verdict |
|---|---|---|---|---|
| H1 | Brier(CSD) − Brier(ranking with constant confidence) | −0.024 [−0.032, −0.017] | 3/3 | supported |
| H2 | ECE: CSD 0.020 vs noise-only 0.047 vs constant confidence 0.063 | criterion met | 3/3 | supported |
| H3 | Brier(CSD) − Brier(extrapolation), at 300M and 530M | −0.053 [−0.085, −0.028] | 3/3 | supported |
| H4 | Brier(CSD) − Brier(noise-only) | −0.003 [−0.009, +0.002] | 3/3 | supported (non-inferior) |

- **Pooled Brier scores:** CSD 0.091, noise-only 0.094, constant confidence 0.115, plain ranking 0.127, extrapolation 0.134.
- **Reliability.** Predicted probability against observed frequency: 0.93 → 0.93 and 0.99 → 0.98. One mid range is under-confident: 0.72 → 0.82.
- **Determinism.** A re-run gave an identical payload.
- **Interpretation.** CSD's gain over a seed-aware noise-only rule is calibration, not Brier score. Its large gains are over what labs typically use: ranking with or without a constant confidence, and extrapolation.
## 2026-11-29 — CONFIRMATORY results: N7-11 (C1–C5 all supported) and N7-10 S2 (passed)

### Scoring

All 350 jobs completed with 0 outstanding failures:
- **DataDecide:** 300 final checkpoints, i.e. 25 recipes × 3 seeds × {150M, 300M, 530M, 1B}, on SciQ, LAMBADA and BLiMP.
- **PolyPythia:** 50 checkpoints.

The work ran on the RTX 4060 laptop GPU, plus 27 DataDecide jobs (19 at 150M, 8 at 1B) on Colab T4s; each job's GPU is recorded in its `done.json`. All scoring used fp16. Throughput is in `results/n7_04_throughput.json`. A 1B checkpoint took 269 s on the 4060 and 614 s on a T4, scoring only.

### N7-11

Source: `results/n7_11_confirmatory.json`, analysed with the script committed before the data existed. No benchmark was dropped. The 1B mean scores are SciQ 0.872, LAMBADA 0.556 and BLiMP 0.821. Three-benchmark mean with 95% recipe-cluster CIs:

| | Statistic | Estimate | Criterion met | Benchmarks in predicted direction | Supported |
|---|---|---|---|---|---|
| C1 | `target_noise_err` | 0.056 [0.039, 0.077] | yes (lower bound > 0.02) | 2/3 | **SUPPORTED** |
| C2 | `reorder(150M) − reorder(530M)` | 0.096 [0.035, 0.132] | yes (> 0) | 3/3 | **SUPPORTED** |
| C3 | `reorder(530M)` | 0.039 [0.012, 0.081] | yes (lower bound > 0) | 2/3 | **SUPPORTED** |
| C4 | held-out top-bin agreement, 530M ×3 | 0.986 [0.960, 0.997] | yes (≥ 0.90) | 3/3 | **SUPPORTED** |
| C5 | `acc(300M×2) − acc(530M×1)` | 0.012 [−0.013, 0.039] | yes (within ±0.05) | 3/3 | **SUPPORTED** |

- **Effect sizes compared with the exploratory OLMES-10 analysis (N7-06):**
  - The target-noise error is smaller here: 0.056 against 0.085.
  - Reordering at 530M is smaller: 0.039 against 0.078.
  - The resolvable-pair agreement is higher: 0.986 against 0.952.
- **Weakest per-benchmark results:** LAMBADA's target-noise error is 0.017, and BLiMP's reordering at 530M is a point estimate of 0.
- **Determinism.** A re-run of the analysis gave an identical payload.

### N7-10 S2

Source: `results/n7_10_s2_polypythia.json`, PolyPythia with 10 seeds × 5 sizes × 3 benchmarks.

- **S2a (Amendment 1): passed.** The median over 15 cells of the 3-of-10 subset SD error is 0.350. The Gaussian Monte-Carlo null has median 0.334 and 95th percentile 0.365 (one-sided p = 0.18).
- **S2b: passed.** Shapiro–Wilk p > 0.01 in 87% of cells; at least 80% was required.
- **Outlier seeds.** Individual cells show them, for example Pythia-410M on LAMBADA with seed SD 0.079. This is consistent with the PolyPythia paper.
- **Conclusion.** The Gaussian 3-seed noise model is adequate.
- **Determinism.** A re-run gave an identical payload.

**Decided by:** Agent (orchestrator). The results are reported as obtained.
