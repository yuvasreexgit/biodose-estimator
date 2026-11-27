"""BioDose: radiation dose estimation from the dicentric chromosome assay.

Run with:  streamlit run app.py
"""

import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st
from scipy.stats import poisson

from biodose import (
    Curve,
    demo_calibration,
    dispersion_test,
    dolphin_estimate,
    estimate_dose,
    fit_curve,
    poisson_ci,
)

st.set_page_config(page_title="BioDose", page_icon="🧬", layout="wide")

ACCENT = "#6B2D5C"
PALE = "rgba(107, 45, 92, 0.15)"

st.title("🧬 BioDose")
st.markdown(
    "**Estimate a radiation dose from chromosome damage in blood cells**, using the "
    "*dicentric assay*, the gold-standard method in biological dosimetry."
)
st.warning(
    "Educational project. The demo calibration curve is simulated with typical published "
    "magnitudes and does **not** belong to a real laboratory. Do not use it for real exposures.",
    icon="⚠️",
)

with st.expander("🔬 What is going on here? (the biology in 60 seconds)"):
    st.markdown(
        """
When ionising radiation (like gamma rays) passes through a white blood cell, it can **break chromosomes**.
The cell tries to repair the breaks, but sometimes it joins the wrong pieces together. One classic
mistake is a **dicentric**: a single chromosome with **two centromeres** instead of one.
Dicentrics are rare in healthy people and almost specific to radiation, which makes them a great *biological dosimeter*.

1. **Calibrate.** A lab irradiates blood samples at known doses, grows the lymphocytes to metaphase,
   and counts dicentrics per cell. The yield follows a linear-quadratic curve:
   **Y = C + αD + βD²**. Here *C* is the background, *αD* is damage from one radiation track, and
   *βD²* is two separate tracks interacting.
2. **Estimate.** For an exposed person, count dicentrics in a few hundred cells, compute the yield,
   and read the dose off the curve. Because dicentrics are random (Poisson) events, we also get a confidence interval.
3. **Whole or partial body?** If the whole body was exposed evenly, dicentrics are spread through cells at
   random (variance ≈ mean). If only part of the body was exposed, many cells are untouched, so there are
   extra zeros and **more spread**. The *u-test* detects this, and *Dolphin's method* then estimates the
   dose to the exposed part.
"""
    )

# --------------------------------------------------------------------------- #
# Sidebar: calibration curve
# --------------------------------------------------------------------------- #
st.sidebar.header("1 · Calibration curve")
source = st.sidebar.radio(
    "Where does the curve come from?",
    ["Demo data (simulated)", "Upload my lab's data (CSV)", "Type in coefficients"],
)

fit = None
calib = None
curve = None
try:
    if source == "Demo data (simulated)":
        d, n, x = demo_calibration()
        calib = pd.DataFrame({"dose_gy": d, "cells": n, "dicentrics": x})
    elif source == "Upload my lab's data (CSV)":
        st.sidebar.caption("Columns needed: `dose_gy`, `cells`, `dicentrics` (at least 4 doses).")
        up = st.sidebar.file_uploader("Calibration CSV", type="csv")
        if up is not None:
            calib = pd.read_csv(up)
            missing = {"dose_gy", "cells", "dicentrics"} - set(calib.columns)
            if missing:
                st.sidebar.error(f"Missing columns: {', '.join(sorted(missing))}")
                calib = None
    else:
        c_in = st.sidebar.number_input("C (dicentrics/cell)", min_value=0.0, value=0.001, step=0.0005, format="%.4f")
        a_in = st.sidebar.number_input("α (per Gy)", min_value=0.0, value=0.020, step=0.005, format="%.4f")
        b_in = st.sidebar.number_input("β (per Gy²)", min_value=0.0, value=0.060, step=0.005, format="%.4f")
        curve = Curve(c_in, a_in, b_in)

    if calib is not None:
        fit = fit_curve(calib["dose_gy"], calib["cells"], calib["dicentrics"])
        curve = fit.curve
except ValueError as e:
    st.sidebar.error(str(e))

if curve is None:
    st.info("👈 Choose or upload a calibration curve to begin.")
    st.stop()

# --------------------------------------------------------------------------- #
# Sidebar: patient sample
# --------------------------------------------------------------------------- #
st.sidebar.header("2 · Patient blood sample")
EXAMPLES = {
    "Whole-body exposure example": [405, 86, 9, 0, 0, 0],
    "Partial-body exposure example": [420, 60, 15, 4, 1, 0],
    "My own counts": [500, 0, 0, 0, 0, 0],
}
example = st.sidebar.selectbox("Start from", list(EXAMPLES))
st.sidebar.caption("How many cells had 0, 1, 2 … dicentrics?")
counts = []
cols = st.sidebar.columns(3)
for k, default in enumerate(EXAMPLES[example]):
    label = f"{k}+ dicentrics" if k == 5 else f"{k} dicentric{'s' if k != 1 else ''}"
    counts.append(
        cols[k % 3].number_input(label, min_value=0, value=default, step=1, key=f"{example}-{k}")
    )
counts = np.array(counts)
# Trim trailing empty classes so the dispersion test sees the real distribution
while len(counts) > 1 and counts[-1] == 0:
    counts = counts[:-1]

n_cells = int(counts.sum())
n_dic = int((np.arange(len(counts)) * counts).sum())

# --------------------------------------------------------------------------- #
# Main panel: calibration curve
# --------------------------------------------------------------------------- #
left, right = st.columns([1.1, 1])

with left:
    st.subheader("Calibration curve")
    if fit is not None:
        se = fit.std_errors
        st.markdown(
            f"**Y = C + αD + βD²**\n\n"
            f"| | value | ± std. error |\n|---|---|---|\n"
            f"| **C** (background, dic/cell) | {curve.C:.4f} | {se[0]:.4f} |\n"
            f"| **α** (per Gy) | {curve.alpha:.4f} | {se[1]:.4f} |\n"
            f"| **β** (per Gy²) | {curve.beta:.4f} | {se[2]:.4f} |"
        )
        st.caption(
            f"Fitted by Poisson regression (IRLS). Goodness of fit: χ²/df = {fit.dispersion:.2f} "
            "(≈ 1 means the data scatter just as Poisson statistics predict)."
        )
    else:
        st.markdown(f"**Y = {curve.C:.4f} + {curve.alpha:.4f}·D + {curve.beta:.4f}·D²**")

dmax = 5.0 if calib is None else max(5.0, float(calib["dose_gy"].max()))
grid = np.linspace(0, dmax, 300)
fig = go.Figure()
fig.add_trace(go.Scatter(x=grid, y=curve.yield_at(grid), mode="lines", name="Fitted curve",
                         line=dict(color=ACCENT, width=3)))
if calib is not None:
    lo_hi = np.array([poisson_ci(int(v)) for v in calib["dicentrics"]])
    yv = calib["dicentrics"] / calib["cells"]
    fig.add_trace(go.Scatter(
        x=calib["dose_gy"], y=yv, mode="markers", name="Calibration data (95% CI)",
        marker=dict(color="#2A9D8F", size=8),
        error_y=dict(type="data", symmetric=False,
                     array=lo_hi[:, 1] / calib["cells"] - yv,
                     arrayminus=yv - lo_hi[:, 0] / calib["cells"]),
    ))

# --------------------------------------------------------------------------- #
# Dose estimate
# --------------------------------------------------------------------------- #
with right:
    st.subheader("Dose estimate")
    if n_cells == 0:
        st.info("Enter the patient's cell counts in the sidebar.")
        est = None
    else:
        est = estimate_dose(curve, n_dic, n_cells)
        a, b = st.columns(2)
        a.metric("Cells scored", f"{n_cells:,}")
        b.metric("Dicentrics found", f"{n_dic:,}")
        st.metric("Whole-body dose estimate", f"{est.dose:.2f} Gy")
        st.markdown(f"**95% confidence interval: {est.dose_low:.2f} – {est.dose_high:.2f} Gy**")
        st.caption(
            f"Yield = {est.yield_:.4f} dicentrics/cell. The interval reflects counting (Poisson) "
            "uncertainty only, not the uncertainty in the curve itself."
        )
        if est.dose >= 1:
            st.error("A dose of 1 Gy or more to the whole body could cause acute radiation symptoms. "
                     "In real triage this person would be prioritised for medical follow-up.")

if est is not None:
    fig.add_hrect(y0=est.yield_low, y1=est.yield_high, fillcolor=PALE, line_width=0)
    fig.add_vrect(x0=est.dose_low, x1=est.dose_high, fillcolor=PALE, line_width=0)
    fig.add_trace(go.Scatter(x=[est.dose], y=[est.yield_], mode="markers", name="Patient",
                             marker=dict(color="#E4572E", size=14, symbol="star")))
fig.update_layout(xaxis_title="Dose (Gy)", yaxis_title="Dicentrics per cell",
                  height=420, margin=dict(l=10, r=10, t=10, b=10),
                  legend=dict(orientation="h", y=1.08))
with left:
    st.plotly_chart(fig, use_container_width=True)

# --------------------------------------------------------------------------- #
# Whole vs partial body
# --------------------------------------------------------------------------- #
with right:
    st.subheader("Whole-body or partial-body?")
    try:
        disp = dispersion_test(counts)
    except ValueError as e:
        st.info(f"Dispersion test not possible yet: {e}")
        disp = None

    if disp is not None:
        c1, c2 = st.columns(2)
        c1.metric("Variance / mean", f"{disp.dispersion_index:.2f}")
        c2.metric("u-test", f"{disp.u:+.2f}")
        st.caption("Variance/mean is 1.00 for a perfect Poisson; |u| > 1.96 is statistically significant.")
        if disp.overdispersed:
            st.warning("**Overdispersed.** Dicentrics are clumped into fewer cells than chance predicts, "
                       "which suggests a **partial-body** exposure. The whole-body estimate above is "
                       "an average and underestimates the dose to the exposed region.")
            try:
                pb = dolphin_estimate(curve, counts)
                p1, p2 = st.columns(2)
                p1.metric("Dose to exposed part", f"{pb.dose:.2f} Gy")
                p2.metric("Scored cells from exposed part", f"{pb.fraction_cells_exposed:.0%}")
                st.caption("Dolphin's contaminated-Poisson method. The fraction is of scored cells, "
                           "not of the body (no correction for cell death or delayed division).")
            except ValueError as e:
                st.info(str(e))
        elif disp.underdispersed:
            st.info("**Underdispersed** (more even than chance). This can happen with high-LET radiation "
                    "such as neutrons or alpha particles, or by chance in small samples.")
        else:
            st.success("**Consistent with Poisson**, as expected for a uniform **whole-body** exposure.")

    if n_cells > 0:
        ks = np.arange(len(counts))
        expected = n_cells * poisson.pmf(ks, est.yield_)
        bar = go.Figure()
        bar.add_trace(go.Bar(x=ks, y=counts, name="Observed", marker_color=ACCENT))
        bar.add_trace(go.Bar(x=ks, y=expected, name="Expected if whole-body (Poisson)",
                             marker_color="#BBBBBB"))
        bar.update_layout(barmode="group", height=260, margin=dict(l=10, r=10, t=10, b=10),
                          xaxis_title="Dicentrics in a cell", yaxis_title="Number of cells",
                          yaxis_type="log", legend=dict(orientation="h", y=1.15))
        st.plotly_chart(bar, use_container_width=True)
        st.caption("Log scale, so the rare multi-dicentric cells stay visible.")

if calib is not None:
    with st.expander("📋 Calibration data"):
        show = calib.copy()
        show["yield (dic/cell)"] = show["dicentrics"] / show["cells"]
        show["fitted yield"] = curve.yield_at(show["dose_gy"].to_numpy())
        st.dataframe(show, hide_index=True, use_container_width=True)

st.divider()
st.caption(
    "Methods follow the IAEA manual *Cytogenetic Dosimetry: Applications in Preparedness for and "
    "Response to Radiation Emergencies* (EPR-Biodosimetry 2011). Built by Yuvasree Prabubalaji."
)
