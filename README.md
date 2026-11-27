# 🧬 BioDose: Radiation Dose Estimation from Chromosome Damage

An interactive tool that estimates how much radiation a person received by counting a specific kind of chromosome damage in their blood cells. This is the **dicentric chromosome assay**, the gold-standard method in *biological dosimetry*. It is used after radiation accidents, when people were not wearing a physical dosimeter.

> ⚠️ **Educational project.** The demo calibration curve is *simulated* with magnitudes typical of published gamma-ray curves. It is not any real laboratory's curve and must not be used for real exposure assessment.

---

## The biology

**1. Radiation breaks chromosomes.** Ionising radiation (gamma rays, X-rays, neutrons) deposits energy in cells and causes double-strand breaks in DNA.

**2. Repair goes wrong.** Cells rejoin broken ends, but sometimes they join the wrong pieces. When two broken chromosomes, each still holding its centromere, fuse together, the result is a **dicentric**: one chromosome with *two* centromeres. It is usually paired with a small acentric fragment.

**3. Dicentrics are a biological dosimeter.** They are rare in unexposed people (about 1 in 1,000 cells) and almost specific to radiation. Their frequency rises predictably with dose. Lymphocytes circulate through the whole body and are normally resting (G0), so a blood sample records the damage. Stimulating them to divide and blocking them at metaphase makes the chromosomes visible under a microscope.

**4. The dose-response curve is linear-quadratic:**

$$Y = C + \alpha D + \beta D^2$$

| Term | Meaning |
|---|---|
| `Y` | dicentrics per cell (the *yield*) |
| `C` | background yield in unexposed people |
| `αD` | both breaks made by **one** radiation track; dominant at low doses and for densely ionising radiation |
| `βD²` | breaks made by **two independent** tracks; dominant at higher doses of sparsely ionising radiation like gamma rays |

**5. Whole-body or partial-body?** After a uniform whole-body exposure, dicentrics land in cells at random, so the per-cell counts follow a **Poisson** distribution (variance = mean). If only part of the body was exposed (a hand near a source, say), the blood mixes damaged cells with untouched ones. That gives **extra zero-dicentric cells and more spread than Poisson**, which this tool tests for.

---

## What the app does

| Step | Method |
|---|---|
| **Fit a calibration curve** from (dose, cells scored, dicentrics) data | Poisson regression with identity link, solved by **iteratively reweighted least squares**, with standard errors and a χ²/df goodness-of-fit check |
| **Estimate whole-body dose** for a patient | Invert the curve; **exact Poisson (Garwood) 95% confidence limits** on the dicentric count, carried through to dose (IAEA "Case A") |
| **Test for partial-body exposure** | Papworth's **u-test** on the dicentrics-per-cell distribution (|u| > 1.96 is significant) |
| **Estimate partial-body dose** | **Dolphin's contaminated-Poisson method**: solves `Y_f / (1 − e^(−Y_f)) = X / (N − n₀)` for the yield in exposed cells, plus the fraction of scored cells that came from the exposed region |

Visuals: the calibration curve with error bars, the patient's estimate and confidence band on the curve, and observed vs Poisson-expected cell distributions.

## Run it

```bash
python -m venv .venv
.venv\Scripts\activate          # Windows  (macOS/Linux: source .venv/bin/activate)
pip install -r requirements.txt
streamlit run app.py
```

Run the tests:

```bash
pytest
```

To try the upload feature, use [`data/demo_calibration.csv`](data/demo_calibration.csv) (columns: `dose_gy, cells, dicentrics`).

## Project structure

```
biodose.py          core maths: curve fitting, dose estimation, u-test, Dolphin method
app.py              Streamlit interface
test_biodose.py     tests: round trips, known Poisson limits, recovery of simulated exposures
data/               demo calibration data
```

## Limitations and next steps

- Confidence intervals include **counting uncertainty only**. A next step is to add curve-coefficient uncertainty (IAEA "Case C" / Merkle method) or a Bayesian approach.
- The Dolphin fraction is of **scored cells**, not of the body. Converting it needs corrections for interphase death and mitotic delay of heavily irradiated cells (the D₀ / Lloyd-Edwards approach).
- Dose-rate effects and protracted exposures are not modelled.
- A natural extension is automatic **dicentric detection in metaphase images** with deep learning, which would replace slow manual scoring.

## Reference

International Atomic Energy Agency (2011). *Cytogenetic Dosimetry: Applications in Preparedness for and Response to Radiation Emergencies.* EPR-Biodosimetry 2011, IAEA, Vienna.

---

*Built by Yuvasree Prabubalaji, B.Tech Computing & Data Science with a minor in Biological Sciences, Sai University.*
