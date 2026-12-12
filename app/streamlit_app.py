"""Research dashboard (Streamlit) for the landslide-occurrence study.

Reads only files written by the analysis pipeline (reports/tables, reports/five_model, data/*). Where a result file is absent
the page shows a 'not available' panel instead of a number; nothing is simulated.

Run:  streamlit run app/streamlit_app.py      (set LANDSLIDE_ROOT to point at another project folder)
Exploratory research prototype: not an operational early-warning system (no real-time prediction, lead times or alerts).
"""
import json
import os
import sys
from pathlib import Path

import altair as alt
import numpy as np
import pandas as pd
import streamlit as st
import streamlit.components.v1 as components

CODE_ROOT = Path(__file__).resolve().parents[1]
ROOT = Path(os.environ.get("LANDSLIDE_ROOT", CODE_ROOT)).resolve()
if str(CODE_ROOT) not in sys.path:
    sys.path.insert(0, str(CODE_ROOT))
from src import app_data as D  # noqa: E402

# ----------------------------------------------------------------------------------------------- theme
NAVY, TEAL, AMBER, RED, SLATE, INK = "#1b365d", "#2a9d8f", "#e9a23b", "#c0504d", "#64748b", "#0f172a"
MODEL_COLOURS = {"RF": "#1b365d", "XGBoost": "#2a9d8f", "MLP": "#8e6bbf", "LightGBM": "#e9a23b", "ExtraTrees": "#c0504d"}
MODEL_LABELS = {"RF": "Random Forest", "XGBoost": "XGBoost", "MLP": "MLP", "LightGBM": "LightGBM", "ExtraTrees": "Extra Trees"}
RULES = {"t05": "Default cut-off (0.5)", "f1": "Cut-off maximising training F1", "acc": "Cut-off maximising training accuracy",
         "bacc": "Cut-off maximising training balanced accuracy"}

st.set_page_config(page_title="Landslide Occurrence Study | Garhwal Himalaya", page_icon="⛰️", layout="wide")
st.markdown(f"""
<style>
  .block-container {{ padding-top: 1.4rem; max-width: 1280px; }}
  html, body, [class*="css"] {{ font-family: "Inter", "Segoe UI", Roboto, Helvetica, Arial, sans-serif; }}
  .hero {{ background: linear-gradient(120deg, {NAVY} 0%, #24508a 100%); color: #fff; padding: 1.5rem 1.8rem; border-radius: 14px; margin-bottom: 1.1rem; }}
  .hero h1 {{ font-size: 1.55rem; line-height: 1.25; margin: 0 0 .35rem 0; color: #fff; font-weight: 650; }}
  .hero p {{ margin: 0; color: #d6e2f3; font-size: .95rem; }}
  .badge {{ display:inline-block; background: rgba(255,255,255,.16); border:1px solid rgba(255,255,255,.35); color:#fff; padding:2px 10px;
            border-radius: 999px; font-size:.74rem; letter-spacing:.04em; margin-bottom:.6rem; text-transform: uppercase; }}
  .card {{ background:#fff; border:1px solid #e2e8f0; border-top: 4px solid {NAVY}; border-radius: 10px; padding: .9rem 1.05rem; height: 100%;
           box-shadow: 0 1px 2px rgba(15,23,42,.05); }}
  .card .lab {{ color:{SLATE}; font-size:.76rem; text-transform: uppercase; letter-spacing:.05em; }}
  .card .val {{ color:{INK}; font-size:1.75rem; font-weight:650; line-height:1.15; }}
  .card .sub {{ color:{SLATE}; font-size:.78rem; }}
  .note {{ background:#f8fafc; border-left:4px solid {AMBER}; padding:.7rem 1rem; border-radius: 6px; color:#334155; font-size:.9rem; margin:.4rem 0 1rem 0; }}
  .empty {{ background:#f8fafc; border:1px dashed #cbd5e1; border-radius:10px; padding:1.1rem 1.3rem; color:#475569; }}
  .stTabs [data-baseweb="tab-list"] {{ gap: 4px; border-bottom: 1px solid #e2e8f0; }}
  .stTabs [data-baseweb="tab"] {{ padding: .55rem 1rem; border-radius: 8px 8px 0 0; font-weight: 550; }}
  .stTabs [aria-selected="true"] {{ color: {NAVY}; }}
  h2, h3 {{ color: {NAVY}; }}
  footer {{ visibility: hidden; }}
</style>
""", unsafe_allow_html=True)


# ----------------------------------------------------------------------------------------------- helpers
def card(col, label, value, sub=""):
    col.markdown(f'<div class="card"><div class="lab">{label}</div><div class="val">{value}</div><div class="sub">{sub}</div></div>',
                 unsafe_allow_html=True)


def note(text):
    st.markdown(f'<div class="note">{text}</div>', unsafe_allow_html=True)


def empty(msg, cmd=None):
    extra = f"<br><code>{cmd}</code>" if cmd else ""
    st.markdown(f'<div class="empty"><b>Not available yet.</b> {msg}{extra}</div>', unsafe_allow_html=True)


def show_md(rel, title=None):
    t = D.read_text(ROOT, rel)
    if t is None:
        return False
    if title:
        st.subheader(title)
    st.markdown(t)
    return True


@st.cache_data(show_spinner=False)
def load_json(path: str):
    p = Path(path)
    return json.loads(p.read_text()) if p.exists() else None


def five_model_dir():
    for rel in ("reports/five_model", "analysis", "../final_submission/analysis", "final_submission/analysis"):
        p = (ROOT / rel).resolve()
        if (p / "metrics.json").exists():
            return p
    return None


def style_chart(ch):
    return (ch.configure_axis(labelColor="#334155", titleColor="#334155", gridColor="#e2e8f0", domainColor="#94a3b8")
              .configure_legend(labelColor="#334155", titleColor="#334155", orient="bottom")
              .configure_view(strokeWidth=0))


FM = five_model_dir()
METRICS = load_json(str(FM / "metrics.json")) if FM else None
CURVES = load_json(str(FM / "curves.json")) if FM else None
FIVE = [m for m in MODEL_LABELS if METRICS and m in METRICS]


def five_table(rule):
    rows = []
    for m in FIVE:
        r = METRICS[m][rule]
        ci = r.get("ci", {})
        rows.append({"Model": MODEL_LABELS[m], "key": m, "PR-AUC": r["pr_auc"], "ROC-AUC": r["roc_auc"], "Brier": r["brier"],
                     "Precision": r["prec"], "Recall": r["rec"], "F1": r["f1"], "Accuracy": r["acc"], "Balanced accuracy": r["bacc"],
                     "Cut-off": r["thr"], "PR-AUC 95% CI": f"[{ci['pr_auc'][0]:.3f}, {ci['pr_auc'][1]:.3f}]" if "pr_auc" in ci else "",
                     "Accuracy 95% CI": f"[{ci['acc'][0]:.3f}, {ci['acc'][1]:.3f}]" if "acc" in ci else "",
                     "TP": r["tp"], "FP": r["fp"], "FN": r["fn"], "TN": r["tn"]})
    return pd.DataFrame(rows)


def n_events_rows():
    r = METRICS[FIVE[0]]["t05"]
    pos, tot = r["tp"] + r["fn"], r["tp"] + r["fn"] + r["fp"] + r["tn"]
    return pos, tot


# ----------------------------------------------------------------------------------------------- header
st.markdown("""
<div class="hero">
  <span class="badge">Exploratory research prototype</span>
  <h1>Early Disaster Prediction for Mountain Regions: Landslide Occurrence in the Garhwal Himalaya</h1>
  <p>Event-day classification from rainfall, terrain, vegetation and land-cover indicators, evaluated on spatially separated test blocks.</p>
</div>
""", unsafe_allow_html=True)

with st.sidebar:
    st.markdown("### Study scope")
    st.caption("Garhwal division, Uttarakhand (pooled); Rudraprayag district reserved for a transfer test.")
    st.markdown("### Interpretation")
    st.caption("Scores are relative and derived from a sampled panel (about 1 event to 5 non-events). They are not real-world "
               "probabilities, carry no lead time and must not be used for warning decisions.")
    st.markdown("### Results source")
    st.caption(f"`{FM}`" if FM else "Five-model result files not found.")

TABS = st.tabs(["Overview", "Model performance", "Confusion matrices", "Curves & drivers", "Data & inventory", "Geospatial view", "Model demonstration"])

# ----------------------------------------------------------------------------------------------- 1 overview
with TABS[0]:
    if METRICS:
        pos, tot = n_events_rows()
        base = 1 - pos / tot
        tab = five_table("acc")
        best_pr, best_acc, best_bal = tab.loc[tab["PR-AUC"].idxmax()], tab.loc[tab["Accuracy"].idxmax()], tab.loc[tab["Balanced accuracy"].idxmax()]
        c = st.columns(5)
        card(c[0], "Hold-out test rows", f"{tot:,}", f"{pos} events ({pos / tot:.1%})")
        card(c[1], "Best PR-AUC", f"{best_pr['PR-AUC']:.3f}", f"{best_pr['Model']} · chance {pos / tot:.3f}")
        card(c[2], "Best ROC-AUC", f"{tab['ROC-AUC'].max():.3f}", tab.loc[tab['ROC-AUC'].idxmax(), 'Model'])
        card(c[3], "Best accuracy", f"{best_acc['Accuracy']:.3f}", f"{best_acc['Model']} · majority rule {base:.3f}")
        card(c[4], "Best balanced accuracy", f"{best_bal['Balanced accuracy']:.3f}", best_bal["Model"])
        st.write("")
        note("Accuracy is interpreted against the majority-class rule (always predicting <i>no event</i>), which already attains "
             f"{base:.3f} on this test set. PR-AUC, balanced accuracy and recall are therefore reported alongside it; thresholds are fixed on training data only.")
    else:
        empty("The five-model hold-out results were not found.", "python main.py fivemodel")
    left, right = st.columns([3, 2])
    with left:
        st.subheader("Study design")
        st.markdown("""
- **Question.** Do machine-learning classifiers discriminate documented landslide days from sampled non-event days more effectively than published rainfall intensity–duration thresholds when evaluated on spatially separated data?
- **Data.** De-duplicated, dated Garhwal inventory; IMERG rainfall windows, terrain, MODIS vegetation, soil moisture and land-cover predictors.
- **Candidate classifiers.** Random Forest, XGBoost, multilayer perceptron, LightGBM and Extra Trees, against threshold, logistic and road-only baselines.
- **Safeguards.** 30-day optical gap, season-matched negatives, ±3-day exclusion window, 10 km spatial blocks, fold-wise preprocessing, training-only threshold selection.
""")
    with right:
        st.subheader("Pipeline status")
        st.dataframe(D.status(ROOT), width="stretch", hide_index=True)
    gate = D.read_text(ROOT, "reports/results/decision_gate.md")
    if gate:
        with st.expander("Data-availability decision gate"):
            st.markdown(gate)

# ----------------------------------------------------------------------------------------------- 2 performance
with TABS[1]:
    st.subheader("Comparative performance of the candidate classifiers")
    if not METRICS:
        empty("No five-model results available.", "python main.py fivemodel")
    else:
        rule = st.radio("Decision rule", list(RULES), format_func=RULES.get, horizontal=True, index=2)
        tab = five_table(rule)
        pos, tot = n_events_rows()
        shown = tab[["Model", "PR-AUC", "PR-AUC 95% CI", "ROC-AUC", "Brier", "F1", "Precision", "Recall", "Accuracy", "Accuracy 95% CI", "Balanced accuracy", "Cut-off"]]
        st.dataframe(shown.style.format({c: "{:.3f}" for c in ["PR-AUC", "ROC-AUC", "Brier", "F1", "Precision", "Recall", "Accuracy", "Balanced accuracy"]} | {"Cut-off": "{:.2f}"})
                     .highlight_max(subset=["PR-AUC", "ROC-AUC", "F1", "Accuracy", "Balanced accuracy"], color="#dff3ee")
                     .highlight_min(subset=["Brier"], color="#dff3ee"), width="stretch", hide_index=True)
        long = tab.melt(id_vars=["Model"], value_vars=["PR-AUC", "ROC-AUC", "Accuracy", "Balanced accuracy"], var_name="Metric", value_name="Score")
        bars = alt.Chart(long).mark_bar(cornerRadiusTopLeft=3, cornerRadiusTopRight=3).encode(
            x=alt.X("Model:N", sort=[MODEL_LABELS[m] for m in FIVE], axis=alt.Axis(labelAngle=0), title=None),
            xOffset="Metric:N", y=alt.Y("Score:Q", scale=alt.Scale(domain=[0, 1]), title="Score"),
            color=alt.Color("Metric:N", scale=alt.Scale(range=[NAVY, TEAL, AMBER, SLATE])),
            tooltip=["Model", "Metric", alt.Tooltip("Score:Q", format=".3f")])
        base_rule = alt.Chart(pd.DataFrame({"y": [1 - pos / tot]})).mark_rule(color=RED, strokeDash=[6, 4], size=2).encode(y="y:Q")
        base_txt = alt.Chart(pd.DataFrame({"y": [1 - pos / tot], "t": [f"Majority-class accuracy {1 - pos / tot:.3f}"]})).mark_text(
            align="left", dx=4, dy=-6, color=RED, fontSize=11).encode(y="y:Q", text="t:N", x=alt.value(4))
        st.altair_chart(style_chart((bars + base_rule + base_txt).properties(height=340)), width="stretch")
        st.caption("Dashed line: accuracy of the majority-class rule. Intervals are 95% block-bootstrap intervals and reflect test-sample variability only; "
                   "a single split with 138 events does not support ranking models whose differences are small.")

    st.subheader("Baselines and extended models (70/30 grouped hold-out)")
    ho = D.read_csv(ROOT, "reports/tables/holdout_70_30_metrics.csv")
    if ho is None:
        empty("70/30 hold-out table not found.", "python main.py holdout --leaky-compare")
    else:
        cols = [c for c in ["model", "pr_auc", "pr_auc_lo", "pr_auc_hi", "roc_auc", "brier", "precision", "recall", "f1"] if c in ho]
        st.dataframe(ho[cols].round(3), width="stretch", hide_index=True)
        ci = D.read_csv(ROOT, "reports/tables/holdout_70_30_paired_ci.csv")
        if ci is not None:
            with st.expander("Paired differences and block-bootstrap intervals"):
                st.dataframe(ci.round(3), width="stretch", hide_index=True)
                st.caption("A paired interval containing zero indicates no demonstrated difference.")
        lk = D.read_csv(ROOT, "reports/tables/holdout_random_leaky_metrics.csv")
        if lk is not None:
            with st.expander("Random row split (leaky; inflated, shown for comparison only)"):
                st.dataframe(lk.round(3), width="stretch", hide_index=True)
        show_md("reports/results/holdout_70_30.md", "Hold-out report")

# ----------------------------------------------------------------------------------------------- 3 confusion matrices
with TABS[2]:
    st.subheader("Confusion matrices on the hold-out test set")
    if not METRICS:
        empty("No five-model results available.")
    else:
        rule = st.radio("Decision rule ", list(RULES), format_func=RULES.get, horizontal=True, index=2, key="cm_rule")
        tab = five_table(rule)
        cols = st.columns(len(FIVE))
        for col, (_, r) in zip(cols, tab.iterrows()):
            df = pd.DataFrame({"Actual": ["Event", "Event", "No event", "No event"], "Predicted": ["Event", "No event", "Event", "No event"],
                               "Count": [r.TP, r.FN, r.FP, r.TN], "ok": ["Correct", "Missed", "False alarm", "Correct"]})
            base = alt.Chart(df).encode(x=alt.X("Predicted:N", sort=["No event", "Event"], axis=alt.Axis(labelAngle=0, orient="top"), title=None),
                                        y=alt.Y("Actual:N", sort=["Event", "No event"], title=None))
            heat = base.mark_rect(stroke="white", strokeWidth=3).encode(
                color=alt.Color("ok:N", legend=None, scale=alt.Scale(domain=["Correct", "Missed", "False alarm"], range=["#cfe8e3", "#f2c4c0", "#f7e0b5"])))
            txt = base.mark_text(fontSize=18, fontWeight="bold", color=INK).encode(text="Count:Q")
            col.markdown(f"**{r.Model}**")
            col.altair_chart(style_chart((heat + txt).properties(height=170)), width="stretch")
            col.caption(f"Recall {r.Recall:.2f} · Precision {r.Precision:.2f}<br>Accuracy {r.Accuracy:.3f} · Bal. acc. {r['Balanced accuracy']:.3f}", unsafe_allow_html=True)
        note("At the accuracy-maximising cut-off the classifiers raise few alerts: false alarms are rare but many events are missed. "
             "Selecting the F1 or default cut-off trades accuracy for recall; the preferred operating point depends on the relative cost of missed events and false alarms.")

# ----------------------------------------------------------------------------------------------- 4 curves
with TABS[3]:
    if not CURVES:
        empty("Curve data not found (curves.json).")
    else:
        pos, tot = n_events_rows()
        a, b = st.columns(2)
        for col, kind, xl, yl in ((a, "pr", "Recall", "Precision"), (b, "roc", "False-positive rate", "True-positive rate")):
            frames = []
            for m in FIVE:
                pts = CURVES.get(f"{m}_{kind}")
                if pts:
                    frames.append(pd.DataFrame(pts, columns=["x", "y"]).assign(Model=MODEL_LABELS[m]))
            if not frames:
                continue
            df = pd.concat(frames)
            ch = alt.Chart(df).mark_line(strokeWidth=2).encode(
                x=alt.X("x:Q", title=xl, scale=alt.Scale(domain=[0, 1])), y=alt.Y("y:Q", title=yl, scale=alt.Scale(domain=[0, 1])),
                color=alt.Color("Model:N", scale=alt.Scale(domain=list(MODEL_LABELS.values()), range=list(MODEL_COLOURS.values()))),
                order="x:Q", tooltip=["Model", alt.Tooltip("x:Q", format=".3f"), alt.Tooltip("y:Q", format=".3f")])
            ref = pd.DataFrame({"x": [0, 1], "y": [pos / tot, pos / tot] if kind == "pr" else [0, 1]})
            chance = alt.Chart(ref).mark_line(color=SLATE, strokeDash=[4, 4]).encode(x="x:Q", y="y:Q")
            col.markdown("**Precision–recall curves**" if kind == "pr" else "**Receiver operating characteristic curves**")
            col.altair_chart(style_chart((ch + chance).properties(height=360)), width="stretch")
        st.caption("Dashed line: chance level (event prevalence for precision–recall; diagonal for ROC).")
        grp = CURVES.get("perm_group")
        if grp:
            st.subheader("Random Forest permutation importance by feature group")
            try:
                gdf = pd.DataFrame(grp.items(), columns=["Group", "Mean PR-AUC drop"]) if isinstance(grp, dict) else pd.DataFrame(grp)
                gdf = gdf.iloc[:, :2]
                gdf.columns = ["Group", "Mean PR-AUC drop"]
                st.altair_chart(style_chart(alt.Chart(gdf).mark_bar(color=NAVY).encode(
                    y=alt.Y("Group:N", sort="-x", title=None), x=alt.X("Mean PR-AUC drop:Q"),
                    tooltip=["Group", alt.Tooltip("Mean PR-AUC drop:Q", format=".3f")]).properties(height=200)), width="stretch")
                st.caption("Association only, not causation. Same-location negatives share static features with their event, which favours rainfall by design.")
            except Exception:  # noqa: BLE001
                st.json(grp)

# ----------------------------------------------------------------------------------------------- 5 data
with TABS[4]:
    inv = D.read_csv(ROOT, "data/inventory/inventory_deduplicated.csv", parse_dates=["event_date"])
    if inv is None:
        empty("The landslide inventory has not been built.", "python main.py phase1")
    else:
        kept = inv[~inv.is_duplicate.astype(bool) & inv.in_domain.astype(bool)]
        c = st.columns(4)
        card(c[0], "Raw records", f"{len(inv):,}")
        card(c[1], "Unique, in domain", f"{len(kept):,}")
        card(c[2], "In Garhwal", f"{int(kept.in_garhwal.sum()):,}", "provisional without district polygons")
        card(c[3], "In Rudraprayag", f"{int(kept.in_rudraprayag.sum()):,}")
        st.write("")
        scope = st.selectbox("Events shown", ["All unique events in domain", "Garhwal", "Rudraprayag"])
        sel = kept if scope.startswith("All") else kept[kept.in_garhwal.astype(bool)] if scope == "Garhwal" else kept[kept.in_rudraprayag.astype(bool)]
        yr = sel.groupby(sel.event_date.dt.year).size().rename("Events").reset_index().rename(columns={"event_date": "Year"})
        mo = sel.groupby(sel.event_date.dt.month).size().rename("Events").reset_index().rename(columns={"event_date": "Month"})
        a, b = st.columns(2)
        a.markdown("**Events per year**")
        a.altair_chart(style_chart(alt.Chart(yr).mark_bar(color=NAVY).encode(x=alt.X("Year:O", title=None), y="Events:Q", tooltip=["Year", "Events"]).properties(height=260)), width="stretch")
        b.markdown("**Events per month**")
        b.altair_chart(style_chart(alt.Chart(mo).mark_bar(color=TEAL).encode(x=alt.X("Month:O", title=None), y="Events:Q", tooltip=["Month", "Events"]).properties(height=260)), width="stretch")
        note("Reported events only: counts reflect reporting as well as occurrence, and a single storm can dominate a year.")
        lic = sorted(set(inv.licence_status.dropna())) if "licence_status" in inv else []
        if any("UNVERIFIED" in x for x in lic):
            st.warning("The licence or provenance of at least one inventory source is unverified (see the audit report).")
        with st.expander("Dataset quality report"):
            if not show_md("reports/results/data_audit.md"):
                empty("No audit report found.", "python main.py phase1")
    pf = D.read_csv(ROOT, "data/processed/panel_features.csv")
    if pf is not None:
        st.subheader("Predictor summary")
        num = pf.select_dtypes("number").drop(columns=["label"], errors="ignore")
        st.dataframe(num.describe().T.round(3), width="stretch")

# ----------------------------------------------------------------------------------------------- 6 geospatial
with TABS[5]:
    try:
        import folium
    except ImportError:
        folium = None
    inv = D.read_csv(ROOT, "data/inventory/inventory_deduplicated.csv", parse_dates=["event_date"])
    if inv is None:
        empty("The inventory is missing.", "python main.py phase1")
    else:
        kept = inv[~inv.is_duplicate.astype(bool) & inv.in_domain.astype(bool) & inv.in_garhwal.astype(bool)]
        area = st.radio("Area", ["Garhwal", "Rudraprayag"], horizontal=True)
        d = kept if area == "Garhwal" else kept[kept.in_rudraprayag.astype(bool)]
        yrs = sorted(d.event_date.dt.year.unique())
        if len(yrs) > 1:
            lo, hi = st.select_slider("Years", yrs, value=(yrs[0], yrs[-1]))
            d = d[d.event_date.dt.year.between(lo, hi)]
        if not len(d):
            empty("No events fall within this selection.")
        else:
            st.caption(f"{len(d):,} reported events. Locations are reporting positions; region membership is approximate unless district polygons were used.")
            if folium:
                m = folium.Map(location=[d.lat.mean(), d.lon.mean()], zoom_start=8 if area == "Garhwal" else 10, tiles="CartoDB positron")
                for r in d.head(2500).itertuples():
                    folium.CircleMarker([r.lat, r.lon], radius=3, color=RED, fill=True, fill_opacity=0.6, tooltip=f"{r.event_date.date()} | {r.source}").add_to(m)
                components.html(m._repr_html_(), height=520)
            else:
                st.map(d.rename(columns={"lat": "latitude", "lon": "longitude"})[["latitude", "longitude"]])
    st.subheader("Out-of-fold evaluation scores")
    st.caption("Scores for panel points while held out of training. This view evaluates models; it is not a hazard map or an early-warning product.")
    panel = D.read_csv(ROOT, "data/processed/panel_features.csv")
    oof_files = sorted((ROOT / "reports/tables").glob("oof_*.csv"))
    if panel is None or not oof_files:
        empty("The merged feature panel or out-of-fold predictions are not available in this folder.")
    else:
        oof = pd.read_csv(st.selectbox("Validation scheme", oof_files, format_func=lambda p: p.stem))
        mods = [c[2:] for c in oof.columns if c.startswith("S_")]
        c1, c2 = st.columns(2)
        ma, mb = c1.selectbox("Model A", mods, index=0), c2.selectbox("Model B", mods, index=min(1, len(mods) - 1))
        j = oof.merge(panel[["point_id", "latitude", "longitude"]], on="point_id")
        for col, nm in ((c1, ma), (c2, mb)):
            s = j[f"S_{nm}"].rank(pct=True)
            col.caption(f"{nm}: colour encodes score rank (red = high); black ring = documented event.")
            if folium and len(j):
                m = folium.Map(location=[j.latitude.mean(), j.longitude.mean()], zoom_start=8, tiles="CartoDB positron")
                for r, sc in zip(j.head(2000).itertuples(), s.head(2000)):
                    red = int(255 * sc)
                    folium.CircleMarker([r.latitude, r.longitude], radius=3, color="black" if r.label == 1 else f"#{red:02x}40{255 - red:02x}", fill=True,
                                        fill_color=f"#{red:02x}40{255 - red:02x}", fill_opacity=0.7).add_to(m)
                with col:
                    components.html(m._repr_html_(), height=420)

# ----------------------------------------------------------------------------------------------- 7 demonstration
with TABS[6]:
    note("Model demonstration only. The output is a relative score from a model fitted on a sampled panel; it is not a landslide probability and carries no timing information.")
    models, err = D.load_models(ROOT)
    man = D.load_manifest(ROOT)
    off = not models
    if err:
        empty(err)
    feats_all, ref = [], None
    if man:
        feats_all = man["features"]["primary"] + man["features"].get("anthro", [])
        pf = D.read_csv(ROOT, "data/processed/panel_features.csv")
        ref = pf[feats_all].median(numeric_only=True) if pf is not None else None
    if not off:
        name = st.selectbox("Model", list(models))
        vals = {}
        cols = st.columns(3)
        for i, (label, key, hint) in enumerate(D.DEMO_INPUTS):
            f = D.match_feature(feats_all, key) if feats_all else None
            default = float(ref[f]) if (ref is not None and f in ref.index and np.isfinite(ref[f])) else 0.0
            v = cols[i % 3].number_input(label, value=default, help=hint, disabled=f is None, key=f"in_{key}")
            if f:
                vals[f] = v
        st.caption("Inputs left unset are treated as missing and imputed with training medians inside the model.")
        if st.button("Compute relative score", type="primary"):
            m = models[name]
            row = pd.DataFrame([{f: np.nan for f in m.features}])
            for f, v in vals.items():
                if f in row:
                    row[f] = v
            p = float(m.predict_proba(row)[0])
            k1, k2 = st.columns(2)
            card(k1, "Relative occurrence score", f"{p:.2f}", "sampled-panel scale")
            card(k2, "At the default 0.5 cut-off", "Above" if p >= 0.5 else "Below", "event-like pattern" if p >= 0.5 else "non-event-like pattern")
            if ref is not None:
                eff = D.occlusion_effects(m, row, ref, m.features)
                if len(eff):
                    st.subheader("Indicators with the largest influence on this output")
                    st.bar_chart(eff.head(8))
                    st.caption("One-at-a-time sensitivity (replacement by the panel median); not SHAP values and not causal.")
            st.caption("Reported events cluster near roads and in a few storms, so a high score may reflect reporting patterns as well as terrain or rainfall.")
