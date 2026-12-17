# Predicting sodium-ion electrode voltage from composition

Can you predict the average voltage of a sodium insertion electrode knowing only its
chemical formula — no crystal structure, no DFT calculation of your own?

> **Result at a glance** — a random forest on 132 composition descriptors predicts average
> voltage to **0.546 V MAE** (R² 0.60) on host frameworks it has never seen, against a
> 0.956 V mean baseline. A measured **0.22 V floor** comes from polymorphs: identical
> formulas with different structures and different voltages.

## Data

| | |
|---|---|
| Source | Materials Project, every sodium insertion electrode (`working_ion = Na`) |
| Downloaded | 416 entries, December 2026 |
| After cleaning | **398 electrodes, 306 distinct host frameworks** |
| Target | `average_voltage`, 0.05 – 7.51 V (mean 3.16, sd 1.19) |
| Features | 132 Magpie element statistics from matminer, computed from `formula_discharge` |

![Average voltage across 398 sodium insertion electrodes.](figures/01_voltage_distribution.png)

*Average voltage across 398 sodium insertion electrodes.*

### What was removed, and why

| Removed | Reason |
|---|---|
| 13 | Negative average voltage. Sodiation is not favourable, so these are alloying or conversion anodes (Na₃Fe, Na₃Ni, Na₂Sn, Na₂InBi), not insertion cathodes. |
| 5 | Volume change above 100%, up to 1770%. That is not insertion into a stable host. |

Both filters select the same kind of material — pure metals and intermetallics — and both
were applied on physical grounds, not because they hurt the score.

## Validation

**Framework-grouped 5-fold.** The same host, say MnO₂, appears up to 8 times with different
sodium content. A random split could put near-copies of a test entry into training, so
entries are grouped by reduced framework formula and a whole framework goes to one fold.

Both schemes are reported, so the size of the effect is visible rather than assumed.


## Results

| Model | Random MAE | Grouped MAE | Grouped RMSE | Grouped R² |
|---|---|---|---|---|
| Mean baseline | 0.955 V | 0.956 V | 1.188 V | 0.00 |
| Ridge regression | 0.604 V | 0.617 V | 0.836 V | 0.50 |
| Gradient boosting | 0.538 V | 0.552 V | 0.761 V | 0.59 |
| **Random forest** | **0.517 V** | **0.546 V** | **0.749 V** | **0.60** |

The random forest cuts the error roughly in half against predicting the mean, and explains
60% of the variance on frameworks it has never seen.

![Predicted against DFT voltage](figures/02_pred_vs_actual.png)

*Predicted against DFT voltage, framework-grouped cross-validation.*

![Random against grouped split](figures/03_split_comparison.png)

*Grouping by host framework costs only 0.03 V here — few near-copies to leak.*

**Grouping cost 0.03 V.** With 306 frameworks across 398 entries there are few near-copies,
so the random split was not leaking much. That is a result, not an assumption: on a dataset
with heavier framework repetition the same test would expose a much larger gap.

## What drives the prediction

![Permutation importance on a held-out framework fold.](figures/04_feature_importance.png)

*Permutation importance on a held-out framework fold.*


Permutation importance on a held-out framework fold:

| Feature | Drop in R² when shuffled |
|---|---|
| mean covalent radius | 0.198 |
| mean electronegativity | 0.086 |
| maximum atomic weight | 0.032 |
| maximum atomic number | 0.032 |
| mean melting temperature | 0.026 |

**This is the inductive effect.** A more electronegative environment pulls electron density
away from the redox-active transition metal, lowers its d-band energy and raises the voltage.
The dataset shows it directly:

| Chemistry | Mean voltage |
|---|---|
| Fluorides | 3.69 V |
| Polyanionic (phosphates, sulfates) | 3.62 V |
| Simple oxides | 2.94 V |
| Sulfides and selenides | 1.37 V |

Covalent radius ranking first is the size counterpart: it tracks which elements are present
and how much room the framework leaves for sodium.

So the model is not learning electrochemistry. It is learning which elements raise voltage,
through descriptors that happen to encode anion identity and metal size.

## Why it cannot do better: polymorphs

**Composition alone cannot distinguish two structures with the same formula.** In this
dataset 36 formulas appear more than once, covering 90 of the 398 entries, with a mean
spread of 0.47 V and a worst case of 3.74 V:

| Formula | Entries | Voltage range | Spread |
|---|---|---|---|
| NaCr₂O₄ | 3 | 3.77 – 7.51 V | 3.74 V |
| Na₂CoP₂O₇ | 2 | 2.31 – 4.39 V | 2.08 V |
| NaMn₂O₄ | 3 | 2.26 – 3.64 V | 1.38 V |

These are identical inputs with different answers. Even a perfect model predicting each
group's own mean would still make **0.219 V of error** on those rows. The model's 0.546 V
is about 2.5× that floor — so roughly 40% of the remaining error is structural information
the features simply do not contain.

The largest single failure, NaCr₂O₄ predicted at 3.2 V against a listed 7.5 V, is also the
most suspect entry in the dataset: 7.5 V is far outside any practical electrolyte window
and looks like a DFT artifact rather than a material.

## Limits

- The labels are DFT voltages, which differ from measured ones.
- Composition cannot separate polymorphs; see above for how much that costs.
- 398 entries against 132 features is a wide, shallow dataset, so the random forest's
  advantage over ridge is modest and could shift with a different seed.
- No new DFT calculations were run here.
- The model ranks candidates; it does not decide which to synthesise.

## Walkthrough

`notebooks/na_ion_voltage_walkthrough.ipynb` steps through the whole analysis — cleaning,
descriptors, both validation schemes, feature importance and the polymorph floor — with the
output of each step visible.

## Reproducing

```bash
pip install mp-api matminer scikit-learn pandas matplotlib
export MP_API_KEY=...        # never commit this
python src/download.py       # writes data/na_electrodes.csv
python src/featurise.py
python src/model.py
python src/figures.py
```

## Files

```
notebooks/         a step-by-step walkthrough of the analysis
src/download.py    Materials Project query
src/featurise.py   cleaning rules and Magpie features
src/model.py       both validation schemes, model comparison, error analysis
src/figures.py     distribution, parity, split comparison, importance
data/results.json  every metric above
data/worst_predictions.csv   the ten largest errors
```
