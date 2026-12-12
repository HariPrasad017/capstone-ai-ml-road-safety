"""Recorded results from Parts 2-4. Nothing is trained, predicted or sent to an API."""
from html import escape

import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import data as d
import theme as t


def missing(what, where):
    st.info(f"{what} is not available: it could not be read from {where}.")


def image(root, rel, caption):
    path = d.Path(root) / rel
    if path.is_file() and path.stat().st_size > 1000:
        st.image(str(path), caption=f"{caption} (saved plot: {rel})", width="stretch")
    else:
        missing(caption, rel)


def auc_track(rows, title_note):
    """Every AUC on a road from below chance to perfect."""
    fig = go.Figure()
    names = [r[0] for r in rows]
    fig.add_scatter(x=[r[1] for r in rows], y=names, mode="markers+text",
                    text=[f"{r[1]:.3f}" for r in rows], textposition="top center",
                    error_x=dict(type="data", array=[r[2] for r in rows], color=t.MUTED, thickness=2),
                    marker=dict(size=14, color=t.AMBER, line=dict(color=t.PANEL, width=2)),
                    hovertemplate="%{y}<br>AUC %{x:.4f}<extra></extra>")
    fig.add_vline(x=0.5, line=dict(color=t.SEVERITY["Fatal"], width=2, dash="dash"),
                  annotation_text="coin flip 0.5", annotation_position="top")
    fig.add_vline(x=1.0, line=dict(color=t.SEVERITY["Minor"], width=2),
                  annotation_text="perfect 1.0", annotation_position="top left")
    fig.update_xaxes(range=[0.4, 1.02], title=title_note)
    fig.update_yaxes(autorange="reversed", showgrid=False)
    t.show(t.style(fig, height=70 * len(rows) + 130))


def supervised(root):
    md = d.read_text(root, "part2/README.md")
    if not md:
        return missing("Part 2 results", "part2/README.md")
    cm = d.confusion(md)
    auc = d.find(md, r"\*\*AUC = (\d\.\d+)\*\*")

    st.subheader("Classification: fatal vs not fatal (logistic regression)")
    if cm:
        (tn, fp), (fn, tp) = cm
        total = tn + fp + fn + tp
        precision, recall = tp / (tp + fp), tp / (tp + fn)
        t.stones([
            (f"{(tp + tn) / total:.1%}", "test accuracy", "#e8702a"),
            (f"{precision:.2f}", "precision (Fatal)", "#f2b705"),
            (f"{recall:.2f}", "recall (Fatal)", "#2f6fc4"),
            (f"{2 * precision * recall / (precision + recall):.2f}", "F1 (Fatal)", "#1e8a5a"),
            (f"{float(auc[0]):.3f}" if auc else "n/a", "ROC-AUC", "#e5484d"),
        ])
    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Confusion matrix on the test set**")
        if cm:
            st.markdown(f"""<table class="matrix"><tr><th></th><th>Predicted not fatal</th><th>Predicted fatal</th></tr>
<tr><th>Actually not fatal</th><td class="hit"><b>{tn}</b>correct</td><td class="miss"><b>{fp}</b>false alarm</td></tr>
<tr><th>Actually fatal</th><td class="miss"><b>{fn}</b>missed</td><td class="hit"><b>{tp}</b>caught</td></tr></table>""",
                        unsafe_allow_html=True)
            st.caption(f"Predicting “not fatal” every time would score {(tn + fp) / total:.1%} accuracy on this "
                       "test set (calculated from the matrix totals).")
        else:
            missing("The confusion matrix", "part2/README.md")
    with right:
        image(root, "part2/plots/roc_curve.png", "ROC curve, logistic regression")

    st.subheader("Move the decision threshold")
    th = d.table(md, "Threshold", "Precision", "Recall", "F1")
    if th is None:
        missing("Threshold results", "part2/README.md")
    else:
        th = th.map(d.number)
        pick = st.select_slider("Flag as fatal when predicted probability is at least",
                                options=list(th["Threshold"]), value=0.5 if 0.5 in set(th["Threshold"]) else th["Threshold"].iloc[0],
                                format_func=lambda v: f"{v:.2f}")
        row = th[th["Threshold"] == pick].iloc[0]
        a, b = st.columns([1, 3], gap="large")
        a.metric("Precision", f"{row['Precision']:.3f}")
        a.metric("Recall", f"{row['Recall']:.3f}")
        a.metric("F1", f"{row['F1']:.3f}")
        fig = go.Figure()
        for name, colour, dash in (("Precision", t.BLUE, "solid"), ("Recall", t.AMBER, "solid"), ("F1", t.INK, "dot")):
            fig.add_scatter(x=th["Threshold"], y=th[name], name=name, mode="lines+markers",
                            line=dict(color=colour, width=2, dash=dash), marker_size=8)
        fig.add_vline(x=pick, line=dict(color=t.MUTED, width=1))
        fig.update_xaxes(title="Decision threshold", tickvals=list(th["Threshold"]))
        with b:
            t.show(t.style(fig, height=300, legend=True, hovermode="x unified"))
        st.caption("Only the five thresholds tested in Part 2 are shown.")

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Regression: number of casualties")
        reg = d.table(md, "Model", "MSE", "R²")
        if reg is None:
            missing("Regression results", "part2/README.md")
        else:
            st.dataframe(reg, hide_index=True, width="stretch")
            t.note("A negative R² means both models predict casualties slightly worse than always "
                   "guessing the average.")
    with right:
        st.subheader("Does stronger regularisation help?")
        regz = d.table(md, "Model", "Precision", "Recall", "AUC")
        if regz is None:
            missing("The regularisation comparison", "part2/README.md")
        else:
            st.dataframe(regz, hide_index=True, width="stretch")
        ci = d.find(md, r"95% CI \(500 bootstrap resamples\): \*\*\[(-?[\d.]+), (-?[\d.]+)\]")
        if ci:
            t.note(f"Bootstrap 95% interval for the AUC difference (C=1.0 minus C=0.01): "
                   f"<b>{ci[0]} to {ci[1]}</b>. It includes zero, so the difference is not reliable.")

    with st.expander("Other saved plots in part2/plots"):
        st.caption("These two files are in the repository, but the current Part 2 notebook does not create them "
                   "and the README does not discuss them. They are shown unchanged and are not used elsewhere.")
        a, b = st.columns(2)
        with a:
            image(root, "part2/plots/confusion_matrix_rf.png", "Three-class random forest matrix")
        with b:
            image(root, "part2/plots/feature_importance.png", "Top 10 feature importances")


def ensembles(root):
    md = d.read_text(root, "part3/README.md")
    if not md:
        return missing("Part 3 results", "part3/README.md")

    st.subheader("Training score vs test score")
    rows = []
    dt = d.table(md, "Metric", "Unconstrained", "Controlled")
    if dt is not None:
        v = dt.set_index("Metric")
        for name, col in (("Decision tree, no limit", "Unconstrained"), ("Decision tree, depth 5", "Controlled")):
            rows.append((name, d.number(v.at["Training Accuracy", col]), d.number(v.at["Test Accuracy", col])))
    for name, head in (("Random forest", "Random Forest"), ("Gradient boosting", "Gradient Boosting")):
        frame = d.table(md, "Metric", "Value", heading=head)
        if frame is not None:
            v = frame.set_index("Metric")["Value"]
            rows.append((name, d.number(v["Training Accuracy"]), d.number(v["Test Accuracy"])))
    if rows:
        fig = go.Figure()
        for name, train, test in rows:
            fig.add_scatter(x=[test, train], y=[name, name], mode="lines", showlegend=False,
                            hoverinfo="skip", line=dict(color="#5a5f68", width=5))
        for i, label, colour, symbol in ((1, "Training accuracy", t.BLUE, "diamond"), (2, "Test accuracy", t.AMBER, "circle")):
            fig.add_scatter(x=[r[i] for r in rows], y=[r[0] for r in rows], mode="markers", name=label,
                            marker=dict(size=15, color=colour, symbol=symbol, line=dict(color=t.PANEL, width=2)),
                            hovertemplate="%{y}<br>" + label + " %{x:.2%}<extra></extra>")
        cm = d.confusion(d.read_text(root, "part2/README.md"))
        if cm:
            base = sum(cm[0]) / (sum(cm[0]) + sum(cm[1]))
            fig.add_vline(x=base, line=dict(color=t.SEVERITY["Fatal"], width=2, dash="dash"),
                          annotation_text=f"always “not fatal” {base:.1%}", annotation_position="bottom right")
        fig.update_xaxes(tickformat=".0%", range=[0.45, 1.03])
        fig.update_yaxes(autorange="reversed", showgrid=False)
        t.show(t.style(fig, height=330, legend=True))
        t.note("A long bar means the model memorised the training data. Compare test scores with the dashed "
               "line, calculated from the Part 2 test-set totals (same split): none is meaningfully above it.")
    else:
        missing("Train and test accuracy", "part3/README.md")

    summary = d.table(md, "Model", "5-Fold CV Mean AUC", "Test-Set AUC")
    st.subheader("Can any model rank a fatal accident above a non-fatal one?")
    if summary is None:
        missing("The AUC summary", "part3/README.md")
    else:
        view = st.radio("AUC measured by", ["5-fold cross-validation (mean ± std)", "Single test set"], horizontal=True)
        cv = view.startswith("5-fold")
        col = "5-Fold CV Mean AUC" if cv else "Test-Set AUC"
        track = [(r["Model"], d.number(r[col]),
                  d.number(r["5-Fold CV Std AUC"]) if cv and pd.notna(d.number(r["5-Fold CV Std AUC"])) else 0)
                 for _, r in summary.iterrows() if pd.notna(d.number(r[col]))]
        auc_track(track, "ROC-AUC")
        st.dataframe(summary, hide_index=True, width="stretch")

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("Random forest feature importance")
        imp = d.table(md, "Feature", "Importance")
        if imp is None:
            missing("Feature importance", "part3/README.md")
        else:
            values = imp["Importance"].map(d.number)
            fig = go.Figure(go.Bar(x=values, y=imp["Feature"], orientation="h", marker_color=t.AMBER,
                                   text=[f"{v:.3f}" for v in values], textposition="outside",
                                   hovertemplate="%{y}: %{x:.3f}<extra></extra>"))
            fig.update_yaxes(autorange="reversed", showgrid=False)
            fig.update_xaxes(range=[0, values.max() * 1.2])
            t.show(t.style(fig, height=300))
            t.note("Importance shows what the trees split on. With AUC near 0.5 it is not evidence that "
                   "these features affect severity.")
    with right:
        st.subheader("Learning curve")
        lc = d.table(md, "Training Fraction", "Training AUC", "Test AUC")
        if lc is None:
            missing("The learning curve", "part3/README.md")
        else:
            x = lc["Training Fraction"].map(d.number)
            fig = go.Figure()
            for name, colour in (("Training AUC", t.BLUE), ("Test AUC", t.AMBER)):
                fig.add_scatter(x=x, y=lc[name].map(d.number), name=name, mode="lines+markers",
                                line=dict(color=colour, width=2), marker_size=9)
            fig.add_hline(y=0.5, line=dict(color=t.SEVERITY["Fatal"], width=1, dash="dash"))
            fig.update_xaxes(title="Share of training data used (%)", tickvals=list(x))
            fig.update_yaxes(range=[0.4, 1.02])
            t.show(t.style(fig, height=300, legend=True, hovermode="x unified"))
            t.note("More data does not close the gap. Test AUC stays around the coin-flip line.")

    left, mid, right = st.columns(3, gap="large")
    with left:
        st.subheader("Grid search")
        best = d.find(md, r"\*\*Best Parameters:\*\* (.*?)\n\*\*Best CV Score \(AUC\):\*\* ([\d.]+)")
        if best:
            st.metric("Best cross-validation AUC", best[1])
            st.markdown(best[0].strip())
        else:
            missing("Tuning results", "part3/README.md")
    with mid:
        st.subheader("Feature ablation")
        abl = d.table(md, "Model", "Test AUC")
        if abl is None:
            missing("Ablation results", "part3/README.md")
        else:
            st.dataframe(abl, hide_index=True, width="stretch")
    with right:
        st.subheader("Gini vs entropy")
        ge = d.table(md, "Criterion", "Test Accuracy")
        if ge is None:
            missing("The criterion comparison", "part3/README.md")
        else:
            st.dataframe(ge, hide_index=True, width="stretch")

    st.subheader("Recommendation recorded in Part 3")
    t.note("Logistic regression is the preferred choice among these models, but <b>no model here should be "
           "deployed</b> for accident-severity prediction on this dataset.")


def assessor(root, df):
    md = d.read_text(root, "part4/README.md")
    st.subheader("Language-model review against a written rubric")
    t.note("This is <b>not</b> one of the trained models. Llama 3.1 (llama-3.1-8b-instant, via Groq) applies "
           "hand-written rules to five fields of a record. Its risk tier describes the conditions; it does not "
           "predict severity and has not been validated against outcomes. Only the outputs recorded in "
           "part4/README.md are shown, and no API is called.")
    records = d.llm_records(md)
    if not records:
        missing("Recorded assessments", "part4/README.md")
    else:
        tiers = sorted({r["result"].get("risk_tier", "") for r in records} - {""})
        chosen = st.multiselect("Show risk tiers", tiers, default=tiers)
        only_alcohol = st.checkbox("Only records with alcohol involvement")
        shown = [(i, r) for i, r in enumerate(records)
                 if r["result"].get("risk_tier") in chosen
                 and (not only_alcohol or r["inputs"].get("Alcohol") == "Yes")]
        if not shown:
            st.info("No recorded assessment matches this selection.")
        else:
            for column, (i, r) in zip(st.columns(max(3, len(shown))), shown):
                res = {k: escape(str(v)) for k, v in r["result"].items()}
                tier = r["result"].get("risk_tier")
                colour = t.SEVERITY["Fatal" if tier == "high" else "Serious" if tier == "medium" else "Minor"]
                inputs = " / ".join(escape(f"{k}: {v}") for k, v in r["inputs"].items())
                flag = "Yes" if r["result"].get("flag_for_review") else "No"
                column.markdown(f"""<div class="ticket" style="--tier:{colour}">
<span class="tier">{res.get('risk_tier', 'n/a')} risk</span> &nbsp;Record {i + 1}
<dl><dt>Conditions sent to the model</dt><dd>{inputs}</dd>
<dt>Primary signal</dt><dd>{res.get('primary_signal', 'n/a')}</dd>
<dt>Confidence (self-reported by the model)</dt><dd>{res.get('confidence', 'n/a')}</dd>
<dt>Flag for review</dt><dd>{flag}</dd>
<dt>Recommended action</dt><dd>{res.get('recommended_action', 'n/a')}</dd>
<dt>Schema validation</dt><dd>{escape(r['status'])}</dd></dl></div>""", unsafe_allow_html=True)
        st.caption(f"{len(records)} records were scored in the demonstration. This is too few to judge how the "
                   "rubric behaves across the dataset.")

    temps = d.table(md, "Input", "Output (temp=0)", "Output (temp=0.7)")
    if temps is not None:
        st.subheader("Temperature 0 vs 0.7")
        pick = st.selectbox("Record", list(temps["Input"]))
        row = temps[temps["Input"] == pick].iloc[0]
        a, b = st.columns(2)
        a.markdown(f"**Temperature 0**\n\n{row['Output (temp=0)']}")
        b.markdown(f"**Temperature 0.7**\n\n{row['Output (temp=0.7)']}")
        if "Key Difference" in temps:
            t.note(escape(row["Key Difference"]))

    left, right = st.columns(2, gap="large")
    with left:
        st.subheader("PII guardrail")
        check = d.source_object(root, "part4/guardrails.py", "has_pii")
        if check is None:
            missing("The guardrail function", "part4/guardrails.py")
        else:
            text = st.text_input("Try your own text", placeholder="Weather was rainy, speed limit 80 km/h")
            if text:
                if check(text):
                    st.error("Blocked: PII pattern detected. The pipeline would not call the model.")
                else:
                    st.success("No email or phone pattern found. The pipeline would proceed.")
            st.caption("Runs the project's own regex locally. It only looks for email addresses and "
                       "phone-number formats, not names or addresses.")
    with right:
        st.subheader("Rubric and output schema")
        prompt = d.source_object(root, "part4/prompts.py", "SYSTEM_PROMPT")
        schema = d.source_object(root, "part4/schema.py", "RISK_ASSESSMENT_SCHEMA")
        with st.expander("System prompt"):
            st.code(prompt or "Unavailable: part4/prompts.py", language=None, wrap_lines=True)
        with st.expander("JSON schema"):
            st.json(schema) if schema else missing("The schema", "part4/schema.py")
