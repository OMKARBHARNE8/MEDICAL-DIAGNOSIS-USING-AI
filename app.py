"""
AI-Powered Disease Risk Screening (educational demo)

All input fields, ranges and defaults come from models/meta.json, which is written by
train_models.py, so the form can never drift out of sync with the trained models.
"""
import json
import pickle
from pathlib import Path

import pandas as pd
import streamlit as st

st.set_page_config(page_title="Disease Risk Screening", page_icon="⚕️", layout="wide")

MODEL_DIR = Path(__file__).parent / "models"

# Small, version-proof styling (no auto-generated "st-emotion-cache" selectors).
st.markdown(
    """
    <style>
    [data-testid="stAppViewContainer"] {
        background: linear-gradient(135deg, #1a1a2e 0%, #16213e 100%);
    }
    h1 { text-align: center; }
    .result-card {
        padding: 14px 18px; border-radius: 10px; margin: 12px 0;
        border: 1px solid rgba(255,255,255,0.15); background: rgba(255,255,255,0.06);
    }
    .result-high { border-color: rgba(255,99,71,0.6);  background: rgba(255,99,71,0.10); }
    .result-low  { border-color: rgba(76,175,80,0.6); background: rgba(76,175,80,0.10); }
    </style>
    """,
    unsafe_allow_html=True,
)


@st.cache_resource(show_spinner=False)
def load_everything():
    """Load meta.json and every model once per server process."""
    meta_path = MODEL_DIR / "meta.json"
    if not meta_path.exists():
        return None, {}, "models/meta.json not found. Run:  python train_models.py"
    meta = json.loads(meta_path.read_text())
    models, errors = {}, []
    for key, spec in meta["models"].items():
        path = MODEL_DIR / spec["file"]
        try:
            with open(path, "rb") as fh:          # only load .sav files you trust
                models[key] = pickle.load(fh)
        except Exception as exc:                  # missing file, version mismatch, ...
            errors.append(f"{spec['title']}: {exc}")
    return meta, models, "\n".join(errors)


def render_inputs(key, spec):
    """Draw the widgets for one disease and return {column: value}."""
    values = {}
    fields = spec["fields"]
    n_cols = 4 if len(fields) <= 16 else 6
    cols = st.columns(n_cols)
    for i, f in enumerate(fields):
        wkey = f"{key}:{f['col']}"
        with cols[i % n_cols]:
            if f["kind"] == "choice":
                options = f["options"]
                default_idx = next((j for j, (v, _) in enumerate(options)
                                    if float(v) == float(f["default"])), 0)
                picked = st.selectbox(f["label"], options, index=default_idx, key=wkey,
                                      format_func=lambda o: o[1], help=f.get("help"))
                values[f["col"]] = picked[0]
            elif f["kind"] == "int":
                values[f["col"]] = st.number_input(
                    f["label"], min_value=int(f["lo"]), max_value=int(f["hi"]),
                    value=int(f["default"]), step=1, key=wkey, help=f.get("help"))
            else:
                values[f["col"]] = st.number_input(
                    f["label"], min_value=float(f["lo"]), max_value=float(f["hi"]),
                    value=float(f["default"]), step=float(f["step"]),
                    format=f"%.{f['decimals']}f", key=wkey, help=f.get("help"))
    return values


def apply_dependencies(spec, values):
    """e.g. thyroid: if T3 was not measured, use the training-set average for T3."""
    for f in spec["fields"]:
        gate = f.get("fill_if_zero")
        if gate and values.get(gate) == 0:
            values[f["col"]] = f["fill_value"]
    return values


def show_result(model, spec, values):
    row = pd.DataFrame([values], columns=spec["columns"])       # keeps column order
    try:
        score = float(model.predict_proba(row)[0, 1])
    except Exception as exc:
        st.error(f"Could not compute a result: {exc}")
        return
    high = score >= 0.5
    cls = "result-high" if high else "result-low"
    verdict = "Higher likelihood" if high else "Lower likelihood"
    icon = "⚠️" if high else "✅"
    st.markdown(
        f"""<div class="result-card {cls}">
        <h3>{icon} {verdict} of {spec['title']}</h3>
        <p>Model risk score: <b>{score:.0%}</b>
        (a model output, not a diagnosis)</p></div>""",
        unsafe_allow_html=True,
    )
    st.progress(min(max(score, 0.0), 1.0))
    st.caption("This tool is an educational demo and cannot diagnose any condition. "
               "Please talk to a doctor about symptoms or concerns.")


def render_model_info(spec):
    m = spec["metrics"]
    if "LOW" in spec["note"]:
        st.warning(spec["note"])
    else:
        st.info(spec["note"])
    with st.expander("How well does this model work?"):
        st.write(f"Evaluated with {spec['evaluation']} on {spec['n_rows']} records "
                 f"({spec['n_positive']} positive).")
        st.table(pd.DataFrame({
            "Metric": ["Accuracy", "Sensitivity (sick people caught)",
                       "Specificity (healthy people cleared)", "F1", "ROC-AUC"],
            "Score": [f"{m['accuracy']:.2f}", f"{m['sensitivity']:.2f}",
                      f"{m['specificity']:.2f}", f"{m['f1']:.2f}", f"{m['roc_auc']:.2f}"],
        }).set_index("Metric"))


# ------------------------------------------------------------------------- page
st.title("AI-Powered Disease Risk Screening")
st.warning("**Educational demo - not medical advice.** The models below were trained on small "
           "public datasets and can be wrong. Never use them to decide on diagnosis or treatment.")

meta, models, load_errors = load_everything()
if meta is None:
    st.error(load_errors)
    st.stop()
if load_errors:
    st.error("Some models could not be loaded:\n\n" + load_errors +
             "\n\nRe-run `python train_models.py` with the same scikit-learn version as the app.")

keys = list(meta["models"].keys())
tabs = st.tabs([meta["models"][k]["title"] for k in keys])
for tab, key in zip(tabs, keys):
    spec = meta["models"][key]
    with tab:
        render_model_info(spec)
        if key not in models:
            st.error("This model is unavailable (see the error above).")
            continue
        with st.form(f"form_{key}"):
            st.subheader("Patient information")
            values = render_inputs(key, spec)
            submitted = st.form_submit_button(f"Check {spec['title']} risk")
        if submitted:
            show_result(models[key], spec, apply_dependencies(spec, values))
