# Simulating Concussion Data from Injury-Surveillance Literature

**How do you build a concussion dataset that doesn't exist — faithful enough to published injury rates, and calibrated tightly enough to a clinical spec, that a standard analysis pipeline runs on it as if it were real?**

This is a data-simulation project, first and last. There is no real cohort here and nothing to discover about real concussions. The work is the *generation*: turning published sport- and sex-specific concussion rates into a synthetic season for 200 elite athletes — events, occurrence and resolution dates, SCAT5 severity scores, and recovery times — that hits a prescribed clinical spec (~0.28 concussions per athlete; a 9-day median recovery) while reproducing the distributions and ratios documented in the injury-surveillance literature.

A second, smaller half runs a clean modeling and reporting workflow on that synthetic data — a simple return-to-play regression and a set of clinician-facing figures. Its job is to show the pipeline runs end-to-end and behaves sensibly, **not** to produce findings about real concussions. Every relationship the model surfaces is one the simulation was built to contain; recovering them confirms the workflow works — it is not evidence about the world.

In short: the simulation hits its targets and matches the literature's shapes, and the modeling pipeline cleanly recovers the structure encoded in the data. The skill on display is generating realistic health data to spec and analyzing it responsibly — not drawing clinical conclusions from numbers I made up.

> **On the data:** every athlete record is *simulated* and represents no real individual. The source dataset was provided as part of a structured analytics brief and is not redistributable, so it and its row-level derivatives are excluded from this repo (see [Data & reproducibility](#data--reproducibility)). The figures below were produced on that original dataset.

**[→ Part 1: Simulated Concussion Data Report (PDF)](Part_1_Simulated_Concussion_Data_Report.pdf)** · **[→ Part 2: Return-to-Play Model Summary (PDF)](Part_2_Return_To_Play_Model_Summary.pdf)**

---

## Results at a glance

Two halves: a simulation that had to hit a clinical spec while staying literature-faithful, and a modeling pipeline that had to run cleanly on the result.

**Simulation fidelity — the actual deliverable**

| | Target (brief) | Achieved |
|---|---|---|
| Concussions per athlete | ~0.28 | **0.27** |
| Median recovery | 9 days | **9.0 days** |
| Recovery distribution | — | Log-normal, range 6–51 days |
| Cohort outcome | — | 54 events across 200 athletes (83% concussion-free) |

The generator hit both spec targets without those values being hard-coded, and reproduced the literature's cross-sport and cross-sex ratios: rugby carried ~48% of all events on its far higher base rate, and female athletes sustained nearly twice the events of males in sex-comparable sports.

![Concussion counts by sport and sex](output/concussions_by_sex_and_sport.png)

**Modeling pipeline — output, not findings**

| | Value |
|---|---|
| Model | OLS — most severe concussion per athlete-season |
| Sample | 47 athlete-seasons |
| R² / Adj. R² | 0.76 / 0.69 |
| Significant predictors | 1 of ~10 — initial SCAT5 severity (p < 0.001) |

Because the generator encodes a per-concussion history multiplier and severity-driven recovery, repeat concussions in the simulated data escalate in both severity and time lost:

| Concussion | n | Avg SCAT5 | Avg days out |
|---|---|---|---|
| 1st | 34 | 21.0 | 9.3 |
| 2nd | 10 | 28.4 | 11.3 |
| 3rd+ | 10 | 50.7 | 20.1 |

This escalation is a *designed* property of the simulation, shown here as a check that the data behaves the way it was specified to — not as an empirical discovery about athletes.

---

## The most interesting thing about modeling your own simulation

When I inspected the fitted coefficients, only one of the model's ~ten terms was statistically significant: initial SCAT5 severity (p < 0.001). Prior-concussion count, sex, and every sport dummy washed out — including the prior-concussion term, even though the escalation table above makes it obvious that history shapes the data.

On a real dataset that would be a puzzle. Here it isn't, and that's the interesting part: I know exactly why, because I built the generator. Recovery was drawn as a function of severity, and severity rises with concussion history — so by the time the model conditions on severity, it has already absorbed the history signal, and the separate history term adds almost nothing.

> **Modeling data you generated yourself isn't about discovery — it's about confirming the structure you built is actually there, and being able to explain, mechanism and all, exactly why each term behaves the way it does.**

The redundancy isn't a finding about athletes; it's a fingerprint of the data-generating process I designed. The honest version of "feature importance" here is not *"severity matters most for concussions"* but *"severity is the channel I routed history and recovery through, and the model correctly detects that."*

![SCAT5 initial score vs. recovery duration — the designed severity–recovery relationship; repeat concussions cluster toward higher severity and longer recovery by construction](output/scat5_vs_days_out_scatter.png)

---

## Approach

### The data & the brief

A roster of 200 elite athletes across 8 sports and 8 training centers (each center maps 1:1 to one sport — e.g. San Diego → Rugby, Chicago → Hockey), with multi-season elite-experience records. The brief asked for two things: simulate concussion events (occurrence and resolution dates, plus two SCAT5 scores per event — at injury and before return to play), calibrated to ~0.28 concussions/athlete and a 9-day median recovery, with all events inside each athlete's elite years; then run a simple, appropriate model on the result to support **either** a prevention **or** a return-to-play intervention.

### Simulating concussions — the core of the project

The engine walks every athlete-exposure (~45,800 of them) and rolls a per-exposure concussion probability drawn from sport × sex rates in the injury-surveillance literature — principally NCAA ISP (Kerr et al., 2017) and collegiate rugby (Willigenburg et al., 2016). Two design choices give the output its realism:

- **A stepped history multiplier** raises an athlete's per-exposure risk after each prior concussion, reproducing the documented elevation in re-injury risk.
- **Log-normal draws** for both SCAT5 severity and recovery days, with a 6-day protocol floor, producing the right-skewed shapes seen in real recovery data.

One honest craft note: hitting the prescribed concussion frequency *exactly* required a global scale factor on the per-exposure probabilities — a reminder that published rates and this cohort's specific exposure structure don't line up one-to-one, and that calibration is a deliberate tuning step, not an emergent property.

![Recovery duration with log-normal fit](output/days_out_distribution.png)

### The modeling workflow

A simple OLS regression predicting recovery duration (days out) from five inputs, fit on the 47 athlete-seasons with at least one concussion (most severe concussion per season):

| Feature | Role in the simulated data |
|---|---|
| `scat5_initial` | Symptom burden at the moment of injury |
| `prior_concussions` | Cumulative concussion history |
| `sex` | M / F |
| `sport` (dummies, Baseball reference) | Sport-level risk and recovery profile |

OLS was a deliberate choice over something fancier: the brief asked for "simple but appropriate," and a linear model keeps every coefficient interpretable for a clinical audience. On real data I'd reach for something better suited to the outcome's shape (see [Limitations](#limitations--what-id-do-next)).

### The recommendation the brief asked for

The brief required choosing one intervention direction and supporting it with the model. On this simulated data the analysis points to **return-to-play**: initial SCAT5 severity is the strongest predictor of recovery, history compounds it, and severity is the quantity a clinician can measure at the point of injury — a natural backbone for RTP decisions. To be explicit, though: this is a demonstration of how the pipeline would *surface* a recommendation, and it inherits every assumption baked into the simulation. It is not clinical evidence.

---

## Validating the simulation

Since there's no real outcome to check against, validation means confirming the generator reproduces things it wasn't directly handed:

1. **Calibration.** It hit its spec targets — 0.27 concussions/athlete (target ~0.28) and a 9.0-day median recovery (target 9) — without those values being hard-coded.
2. **Distributional realism.** Both severity and recovery came out right-skewed and well-approximated by log-normal curves, matching documented recovery-time distributions, and the cross-sport / cross-sex event ratios track the literature.

What *cannot* be validated is the model's predictive accuracy against reality — the data is synthetic, and recovery was generated partly as a function of severity, so the 0.76 R² reflects the simulation's own structure rather than any discoverable real-world relationship. That's not a flaw to apologize for; it's the nature of a simulation, and it's why this project is framed as a data-generation exercise rather than an analysis of real concussions.

---

## Repository structure

```
.
├── README.md
├── src/
│   ├── single_complete_db.py        # generate synthetic source DB
│   ├── data_extraction.py           # join DB tables -> flat athlete table
│   ├── prep_for_simulation.py       # attach literature-based rates
│   ├── simulation.py                # Monte Carlo concussion simulation
│   ├── modeling.py                  # OLS return-to-play model
│   └── reporting.py                 # figures + summary tables
├── research/
│   └── concussion_rate_sources.md   # rate tables + literature citations
├── data/
│   └── processed/
│       └── concussion_rates_by_sport_sex.csv   # hand-authored inputs (only data file shipped)
├── output/                          # generated figures + aggregate summary CSVs
├── Part_1_Simulated_Concussion_Data_Report.pdf
└── Part_2_Return_To_Play_Model_Summary.pdf
```

The provided source dataset and its row-level derivatives are git-ignored and not present in this repo.

## Running the pipeline

```bash
python src/single_complete_db.py     # builds a synthetic DB from scratch — no external data
python src/data_extraction.py
python src/prep_for_simulation.py
python src/simulation.py
python src/modeling.py
python src/reporting.py
```

---

## Data & reproducibility

The source dataset (`data/raw/athlete_data.db`) was provided as part of the brief and is **not redistributable**, so it and every row-level file derived from it are git-ignored. The numbers and figures above were produced on that original dataset.

This repo is therefore **not bit-for-bit reproducible from a clone, by design.** `single_complete_db.py` generates a structurally identical synthetic cohort (200 synthetic athletes, 8 sports, 8 training centers) entirely on its own, so the full pipeline above runs end-to-end — but because that source differs from the original provided data, **your numbers will differ from those reported here.** The methodology and pipeline are what reproduce, not the exact figures.

---

## Limitations & what I'd do next

Being candid about where this is weak is part of the point:

- **It models its own data-generating process.** SCAT5 severity and recovery time were produced by the same simulation, with recovery drawn as a function of severity — so the model "predicting" recovery from severity (R² = 0.76) reflects that designed relationship, not an independent effect. Nothing here generalizes to real athletes, and the project doesn't claim it does.
- **Small n, many parameters.** 47 athlete-seasons against ~10 predictors. Only SCAT5 clears significance; the other terms are underpowered, which is itself a property of how sparse the simulated concussion data is.
- **OLS on a bounded, skewed outcome.** Recovery is right-skewed, floored at the 6-day protocol minimum, and generated log-normally — a log-transformed response or a gamma GLM would be more appropriate. OLS was chosen for interpretability and the brief's "simple but appropriate" framing.
- **"By training center" is "by sport" relabeled.** The 1:1 center-to-sport mapping means a training-center breakdown carries no signal beyond the sport breakdown.

**What I'd do next:** move to a log/gamma GLM for the recovery outcome; simulate a much larger cohort (or many cohorts) so the sparse-data limitations ease and the generator's behavior can be stress-tested across draws; add athlete-level random effects to respect the repeated-measures structure; and, if a de-identified real surveillance feed were ever available, validate the generator's output distributions against it directly.

---

## Tech stack

Python (pandas, NumPy, statsmodels, matplotlib, seaborn, sqlite3) for the full pipeline — data generation, simulation, modeling, and reporting.

## References

Concussion rates were grounded in published injury-surveillance work — principally **Kerr et al. (2017)** (NCAA Injury Surveillance Program) and **Willigenburg et al. (2016)** (collegiate rugby). Full rate tables and citations are in [`research/concussion_rate_sources.md`](research/concussion_rate_sources.md).

---

**Carter Taffe**
[GitHub](https://github.com/YOUR-USERNAME) · [LinkedIn](https://linkedin.com/in/YOUR-PROFILE)

*Independent project built to a sports-medicine analytics brief. All athlete data is simulated and represents no real individuals; the provided source dataset is not redistributable and is excluded from this repository.*
