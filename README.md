# AI Finance Controller: payment reconciliation that knows when *not* to decide

An agentic reconciliation engine for a Razorpay-style payments flow. It matches an internal ledger to the bank statement and **auto-resolves only when the evidence supports it**. Everything else is routed to `HUMAN_REVIEW`, `ABSTAIN` or `EXCEPTION`, with an explanation grounded in the underlying records.

Originally built for the Razorpay Buildthon (code in [`finance_controller/`](finance_controller/)), then stress-tested on **~100k real e-commerce payments** (Olist, Kaggle) against three baseline systems on held-out data.

## Headline result

Ten held-out datasets, about 64,000 ledger rows, built from real payment amounts and timestamps:

| System | Wrongly auto-resolved | Problems caught | Clean rows straight-through |
|---|---|---|---|
| Exact-reference join | 6.7% | 48.6% | 72.6% |
| Amount + date match | 11.7% | 48.7% | 95.8% |
| Strict rules engine | 2.7% | 75.7% | 90.1% |
| **AI Finance Controller** | **0 of 52,469 auto-resolved** (95% upper bound 0.01%) | **100%** | 90.1% |

On a 50%-problem stress mix the baselines wrongly resolve 22-46% of rows. The controller still resolves 0.
Against an unrelated bank statement (placebo test) the controller auto-resolves **0 of 32,107** rows; amount+date matching "reconciles" 22,811 of them.

**What this does and does not show.** The safety result comes from contention and duplicate handling: refusing to auto-resolve when two ledger rows claim one bank row, or when a lookalike credit exists. The controller does **not** beat the strict rules engine on straight-through rate (both about 90%). Its edge is safety and triage, not coverage.

![overview](docs/figures/benchmark_overview.png)

Interactive version: [live dashboard](https://aranya-19.github.io/ai-payment-reconciliation-agent/dashboard.html) and [case study](https://aranya-19.github.io/ai-payment-reconciliation-agent/). Full tables with confidence intervals: [`finance_controller/results/benchmark_summary.md`](finance_controller/results/benchmark_summary.md).

## Real data vs simulated data

No public dataset contains a payment gateway's ledger matched to a bank statement, so the benchmark is a hybrid. This is stated up front because it limits what the numbers mean.

| Real (from Olist) | Simulated (by this repo) |
|---|---|
| Payment amounts and their distribution | Internal ledger (2% MDR + 18% GST, T+2 business-day settlement) |
| Approval timestamps | Bank statement and bank references |
| Payment type and instalment counts | Injected problems: variance, missing or delayed settlement, refunds, duplicates, lookalike credits |
| Amount collisions between unrelated payments | Reference noise: formatting, truncation, typos, missing references |

Notes:
- Olist is Brazilian (BRL). Amounts are used **as-is and treated as INR**, with no FX conversion.
- Method mapping: `credit_card` → CARD (EMI if instalments > 1), `debit_card` → CARD, `boleto` → NETBANKING, `voucher` → WALLET. Olist has no UPI.
- The noise model is the author's own. Perfect safety partly reflects how the simulation is designed, so treat 0% as "held up against everything I thought to inject", not "will hold in production".
- Settlements are one bank credit per payment. Real gateways batch and net many payments into one credit. **That is not modelled and is the biggest gap to production.**

Dataset: [Olist Brazilian E-Commerce](https://www.kaggle.com/datasets/olistbr/brazilian-ecommerce), CC BY-NC-SA 4.0 (non-commercial, share-alike). The raw CSVs are **not committed**; `download_data.py` fetches them from a public GitHub mirror (Kaggle and Hugging Face were not reachable from the build environment). Attribution: Olist, and André Sionek for publishing the dataset.

## How the controller decides

Candidate bank rows are found through hash indexes (exact reference, truncated reference, typo-tolerant thirds, amount buckets). Each candidate is scored:

`confidence = 100 × (0.5 × reference + 0.35 × amount + 0.15 × date)`

Reference evidence is exact (1.0) or partial (0.8: truncated, or a 1-character typo or swap). Dates are compared in business days.

Decisions:
- **AUTO_RESOLVE**: strong, unique, uncontested evidence.
- **HUMAN_REVIEW**: plausible match with something off (variance, partial reference, delay, refund).
- **ABSTAIN**: ambiguous (duplicates, two entities contending for one bank row). Refuses to guess.
- **EXCEPTION**: nothing credible in the bank statement (missing settlement, missing refund).

Contention is resolved globally: a weak claim loses to a clearly stronger one, comparable claims go to ABSTAIN. Bank rows that no ledger entry points at are reported separately (unknown credits, duplicate credits).

`finance_controller/agent_explain.py` writes the human-readable explanation per case from the evidence only. Without `ANTHROPIC_API_KEY` it uses a deterministic offline responder.

## Evaluation design

- **Hidden ground truth.** Only `evaluate.py` and `benchmark.py` read it. `tests/test_no_leakage.py` checks (via the AST) that the matcher never touches it.
- **Strict grading.** An auto-resolve counts as correct only if the entity is clean **and** the matched bank transaction id is the true one.
- **Seed hygiene.** Seeds 1-2 were used while developing. Reported results use held-out seeds: 101-110 (realistic, ~9% problems), 201-205 (stress, 50% problems), 301-303 (sweeps). Each seed draws a different random sample of real payments.
- **Intervals.** Mean with 95% t-interval across seeds, plus pooled Wilson intervals for rates.
- **Baselines** (`baselines.py`): exact-reference join, amount+date greedy match, a strict rules engine, and the controller.
- **Placebo test.** Ledger vs an unrelated bank statement; correct answer is to resolve nothing.

![sweeps](docs/figures/benchmark_sweeps.png)

**Sweeps.**
- *Reference noise 0× to 5×.* The controller's false-reconciliation stays at 0. Its straight-through falls 100% → 90% (1×) → 55% (5×) because it escalates instead of guessing. Amount+date keeps ~95% straight-through but is wrong ~11% of the time at every noise level.
- *Scale 500 to 7,500 payments.* Straight-through is flat at ~90%.

**Bank-side check.** 98.6% (95% CI 97.8-99.3) of 1,611 unrelated bank rows are flagged as unmatched. 25 genuinely matched bank rows were flagged across 10 datasets, all of them payments whose bank row carried no reference at all.

## What broke when it met real data

Built first on a 100-order synthetic set where it scored 100%. Real amounts exposed four problems:
1. **Junk candidates.** The ±₹2 amount tolerance suited synthetic data but produced ~10 spurious candidates per row on real amounts of ₹40-150, causing abstentions on truly missing settlements. Tightened to ₹0.02.
2. **Hostage matches.** A weak amount/date claim from an unrelated ledger row made a correct reference-anchored match look "contended" and abstain (~135 clean rows). Fixed with margin-based contention resolution.
3. **Bank-side blind spot.** The original only graded ledger rows; unknown bank credits went unseen. Added orphan detection and grading.
4. **Partial references.** Truncated or typo'd references were either ignored or over-trusted. Added a `REFERENCE_MISMATCH` class that always goes to a human.

Regression guard: on the original 117-row synthetic set the new matcher reproduces the old decisions exactly in calendar-day mode (`FC_BUSINESS_DAYS=0`); in business-day mode only 7 confidence scores shift and no decision changes (`tests/golden_legacy_v1.csv`).

## Known limitations

- No batched or netted settlements (one credit covering many payments).
- Synthetic noise and problem injection; real gateway-to-bank data would behave differently.
- Currency re-denominated (BRL treated as INR).
- No UPI in the real data.
- The controller trades coverage for safety under heavy reference noise (55% straight-through at 5×).
- Triage agreement (problem sent to the *expected* queue) is 74-81% on dev seeds; some cases are inherently judgment calls between REVIEW and ABSTAIN.

## Run it

```bash
cd finance_controller
pip install -r requirements-dev.txt

# 1. Original 100-order synthetic demo
python generate_data.py && python reconcile.py && python evaluate.py

# 2. Real-data pipeline
python download_data.py                       # fetches Olist CSVs into data/raw (not committed)
python generate_realistic.py --seed 1 --n 6000 --out data_olist
FC_DATA_DIR=$PWD/data_olist python reconcile.py
FC_DATA_DIR=$PWD/data_olist python evaluate.py

# 3. Full benchmark (about 3 minutes) -> results/
python benchmark.py            # add --quick for a fast smoke run

# 4. Tests
pytest -q tests
```

A small committed sample (`finance_controller/data_olist_sample/`, 400 real payments) lets you run step 2's reconcile and evaluate without downloading anything.

Optional: copy `.env.example` to `.env` and set `ANTHROPIC_API_KEY` for LLM-written explanations.

## Layout

| File | Role |
|---|---|
| `reconcile.py` | Matching, contention, decisions, case types |
| `evaluate.py` | Grading against hidden ground truth, intervals |
| `baselines.py` | Comparison systems |
| `generate_realistic.py` | Olist-based dataset builder with injected problems |
| `benchmark.py` | Held-out seeds, placebo, sweeps, figures |
| `agent_explain.py` | Evidence-grounded explanations |
| `tests/` | 36 tests: units, legacy regression, leakage, grounding |
| `docs/` (repo root) | Dashboard, case study page and PDF (served by GitHub Pages) |
