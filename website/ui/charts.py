"""Altair charts that follow the app's design tokens (light or dark)."""
import altair as alt
import pandas as pd

STANDARD, ROBUST = "Standard model", "Robust model"
MODELS = [STANDARD, ROBUST]


def _scale(t):
    return alt.Scale(domain=MODELS, range=[t["standard"], t["robust"]])


def _style(chart, t, height=None):
    if height is not None:
        chart = chart.properties(height=height)
    return (chart.configure(background="transparent", font="Inter")
            .configure_view(strokeWidth=0)
            .configure_axis(labelColor=t["muted"], titleColor=t["muted"], gridColor=t["grid"], domainColor=t["border"],
                            tickColor=t["border"], labelFontSize=12, titleFontSize=12, titleFontWeight=500)
            .configure_legend(labelColor=t["muted"], labelFontSize=12, orient="bottom", title=None, columnPadding=18,
                              symbolType="square", symbolSize=110)
            .configure_title(color=t["text"], fontSize=13, fontWeight=600, anchor="start"))


def grouped_bars(df, t, x, value="Accuracy", height=260, unit="%", x_sort=None, label_angle=0, labels=True):
    """One bar per model inside each group, value labels on top, tooltip on hover."""
    base = alt.Chart(df).encode(
        x=alt.X(f"{x}:N", title=None, sort=x_sort or list(dict.fromkeys(df[x])),
                axis=alt.Axis(labelAngle=label_angle, labelLimit=220, labelOverlap=False)),
        xOffset=alt.XOffset("Model:N", sort=MODELS),
        y=alt.Y(f"{value}:Q", title=f"{value} ({unit})", scale=alt.Scale(domain=[0, 100])),
        color=alt.Color("Model:N", scale=_scale(t)),
        tooltip=[alt.Tooltip("Model:N"), alt.Tooltip(f"{x}:N"), alt.Tooltip(f"{value}:Q", format=".1f", title=f"{value} ({unit})")])
    bars = base.mark_bar(cornerRadiusTopLeft=4, cornerRadiusTopRight=4, width={"band": 0.82})
    if not labels:
        return _style(bars, t, height)
    text = base.mark_text(dy=-7, fontSize=11).encode(text=alt.Text(f"{value}:Q", format=".1f"), color=alt.value(t["muted"]))
    return _style(bars + text, t, height)


def profile_lines(df, t, height=260):
    """Accuracy of each model across Clean → FGSM → PGD (a robustness profile)."""
    order = list(dict.fromkeys(df["Test"]))
    base = alt.Chart(df).encode(
        x=alt.X("Test:N", sort=order, title=None, axis=alt.Axis(labelAngle=0)),
        y=alt.Y("Accuracy:Q", title="Accuracy (%)", scale=alt.Scale(domain=[0, 100])),
        color=alt.Color("Model:N", scale=_scale(t)),
        tooltip=["Model", "Test", alt.Tooltip("Accuracy:Q", format=".1f", title="Accuracy (%)")])
    line = base.mark_line(strokeWidth=2.5)
    pts = base.mark_point(filled=True, size=80, opacity=1)
    end = base.transform_filter(alt.datum.Test == order[-1]).mark_text(align="left", dx=8, fontSize=12, fontWeight=600).encode(
        text="Model:N")
    return _style((line + pts + end).properties(padding={"left": 5, "top": 5, "bottom": 5, "right": 100}), t, height).configure_legend(disable=True)


def class_probs(res, t, test, names):
    """Probability of every one of the 10 classes, one horizontal bar chart per model."""
    charts = []
    for key, name in names.items():
        m = res["models"][key]
        preds = m.get("clean_all" if test else "attacked_all") or m["clean" if test else "attacked"]
        df = pd.DataFrame([{"Model": name, "Class": p["label"], "Probability": p["prob"] * 100} for p in preds])
        color = t["standard"] if key == "normal" else t["robust"]
        base = alt.Chart(df).encode(
            y=alt.Y("Class:N", sort=[p["label"] for p in preds], title=None, axis=alt.Axis(labelOverlap=False),
                    scale=alt.Scale(paddingInner=0.3, paddingOuter=0.15)),
            x=alt.X("Probability:Q", title="Probability (%)", scale=alt.Scale(domain=[0, 112]),
                    axis=alt.Axis(values=[0, 25, 50, 75, 100])),
            tooltip=["Model", "Class", alt.Tooltip("Probability:Q", format=".1f", title="Probability (%)")])
        bars = base.mark_bar(cornerRadiusTopRight=4, cornerRadiusBottomRight=4, color=color)
        text = base.mark_text(align="left", dx=4, fontSize=11).encode(text=alt.Text("Probability:Q", format=".1f"),
                                                                      color=alt.value(t["muted"]))
        charts.append(_style((bars + text).properties(title=name), t, 26 * len(preds) + 40))
    return charts


def metric_bars(df, t, height=260):
    """Accuracy / Precision / Recall / F1 for both models under one test condition."""
    return grouped_bars(df, t, "Metric", "Score", height=height, unit="%",
                        x_sort=["Accuracy", "Precision", "Recall", "F1-score"])


def per_class_bars(df, t, value="F1-score", height=280):
    """Ten class groups are too tight for value labels; the tooltip gives exact numbers."""
    return grouped_bars(df, t, "Class", value, height=height, unit="%", label_angle=-35, labels=False)


def confusion(cm, classes, color, t, title, height=360):
    """Confusion matrix as a heatmap: rows are the true class, columns the prediction."""
    rows = [{"True class": classes[i], "Predicted": classes[j], "Images": int(v)}
            for i, r in enumerate(cm) for j, v in enumerate(r)]
    df = pd.DataFrame(rows)
    base = alt.Chart(df).encode(
        x=alt.X("Predicted:N", sort=classes, title="Predicted class", axis=alt.Axis(labelAngle=-40, labelOverlap=False)),
        y=alt.Y("True class:N", sort=classes, title="True class", axis=alt.Axis(labelOverlap=False)))
    cells = base.mark_rect(cornerRadius=2, color=color).encode(
        opacity=alt.Opacity("Images:Q", scale=alt.Scale(domain=[0, max(max(r) for r in cm)], range=[0.04, 0.95]),
                            legend=None),
        tooltip=["True class", "Predicted", "Images"])
    text = base.mark_text(fontSize=10).encode(
        text=alt.condition(alt.datum.Images > 0, alt.Text("Images:Q"), alt.value("")),
        color=alt.value(t["text"]))
    return _style((cells + text).properties(title=title), t, height)


def session_bars(df, t, height=220):
    """How often each model's prediction changed in this session's attack experiments."""
    return grouped_bars(df, t, "Measure", "Percent", height=height, unit="%")


def before_after(res, t, names, height=250):
    rows = []
    for key, name in names.items():
        m = res["models"][key]
        rows += [{"Model": name, "Stage": "Before attack", "Confidence": m["clean_conf"] * 100},
                 {"Model": name, "Stage": "After attack", "Confidence": max(m["clean_conf"] - m["conf_drop"], 0) * 100}]
    return grouped_bars(pd.DataFrame(rows), t, "Stage", "Confidence", height=height)


def strength_curve(sw, t, eps_now, names, height=290):
    rows = []
    for key, name in names.items():
        for e, c, f in zip(sw["eps"], sw[key]["conf"], sw[key]["flipped"]):
            rows.append({"ε (×1/255)": e, "Confidence": c * 100, "Model": name,
                         "Prediction": "changed" if f else "unchanged"})
    df = pd.DataFrame(rows)
    base = alt.Chart(df).encode(
        x=alt.X("ε (×1/255):Q", title="Attack strength ε (×1/255)", scale=alt.Scale(domain=[0, 16]),
                axis=alt.Axis(values=list(sw["eps"]))),
        y=alt.Y("Confidence:Q", title="Confidence in first answer (%)", scale=alt.Scale(domain=[0, 100])),
        color=alt.Color("Model:N", scale=_scale(t)))
    line = base.mark_line(strokeWidth=2.5)
    pts = base.mark_point(size=80, filled=True, opacity=1).encode(
        shape=alt.Shape("Prediction:N", scale=alt.Scale(domain=["unchanged", "changed"], range=["circle", "cross"]),
                        legend=None),
        tooltip=["Model", "ε (×1/255)", alt.Tooltip("Confidence:Q", format=".1f", title="Confidence (%)"), "Prediction"])
    rule = alt.Chart(pd.DataFrame({"x": [eps_now], "l": [f"your ε = {eps_now}"]})).encode(x="x:Q")
    rl = rule.mark_rule(color=t["accent"], strokeDash=[4, 4], opacity=.7)
    rt = rule.mark_text(align="left", dx=5, y=8, fontSize=11, color=t["accent"]).encode(text="l:N")
    return _style(line + pts + rl + rt, t, height)


def noise_compare(df, t, height=260):
    """Confidence of the standard model: random noise vs FGSM at the same ε."""
    base = alt.Chart(df).encode(
        x=alt.X("ε:Q", title="ε (×1/255)", axis=alt.Axis(values=sorted(df["ε"].unique().tolist()))),
        y=alt.Y("Confidence:Q", title="Confidence (%)", scale=alt.Scale(domain=[0, 100])),
        color=alt.Color("Noise:N", scale=alt.Scale(domain=["Random noise", "FGSM (adversarial)"],
                                                   range=[t["subtle"], t["standard"]])),
        strokeDash=alt.StrokeDash("Noise:N", scale=alt.Scale(domain=["Random noise", "FGSM (adversarial)"],
                                                             range=[[5, 4], [1, 0]])),
        tooltip=["Noise", "ε", alt.Tooltip("Confidence:Q", format=".1f")])
    line = base.mark_line(strokeWidth=2.5)
    pts = base.mark_point(filled=True, size=60, opacity=1)
    return _style(line + pts, t, height)
