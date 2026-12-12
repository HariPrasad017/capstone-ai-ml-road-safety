"""Overview and investigation views, computed from the cleaned dataset."""
import numpy as np
import pandas as pd
import plotly.graph_objects as go
import streamlit as st

import theme as t

SEV = list(t.SEVERITY)
MONTHS = ["January", "February", "March", "April", "May", "June", "July",
          "August", "September", "October", "November", "December"]
ORDERS = {
    "Month": MONTHS,
    "Day of Week": ["Monday", "Tuesday", "Wednesday", "Thursday", "Friday", "Saturday", "Sunday"],
    "Time Bucket": ["Morning", "Afternoon", "Evening", "Night"],
    "Lighting Conditions": ["Dawn", "Daylight", "Dusk", "Dark"],
}
FILTERS = [
    ("State Name", "State"), ("Accident Severity", "Severity"), ("Weather Conditions", "Weather"),
    ("Lighting Conditions", "Lighting"), ("Time Bucket", "Time of day"), ("Road Type", "Road type"),
    ("Vehicle Type Involved", "Vehicle"), ("Alcohol Involvement", "Alcohol"), ("Year", "Year"),
]
FACTORS = {
    "Weather": "Weather Conditions", "Lighting": "Lighting Conditions", "Time of day": "Time Bucket",
    "Speed limit (km/h)": "Speed Band", "Vehicle type": "Vehicle Type Involved", "Road type": "Road Type",
    "Road condition": "Road Condition", "Alcohol involvement": "Alcohol Involvement",
    "Traffic control": "Traffic Control Presence", "Licence status": "Driver License Status",
    "Driver age": "Age Band", "Driver gender": "Driver Gender", "Location": "Accident Location Details",
    "Vehicles involved": "Number of Vehicles Involved", "Day of week": "Day of Week",
    "Month": "Month", "Year": "Year",
}


def ordered(frame, col):
    present = set(frame[col].dropna().unique())
    if col in ORDERS:
        return [v for v in ORDERS[col] if v in present]
    return sorted(present)


def wilson(k, n, z=1.96):
    """95% score interval for a proportion."""
    p = k / n
    centre = (p + z * z / (2 * n)) / (1 + z * z / n)
    half = z * np.sqrt(p * (1 - p) / n + z * z / (4 * n * n)) / (1 + z * z / n)
    return centre - half, centre + half


def reset_filters():
    for col, _ in FILTERS:
        st.session_state[f"f_{col}"] = []
    st.session_state["click_gen"] = st.session_state.get("click_gen", 0) + 1


def filter_bar(df):
    """Render the filters and return (filtered data, filtered ignoring state)."""
    active = sum(bool(st.session_state.get(f"f_{c}")) for c, _ in FILTERS if c in df)
    with st.expander(f"Filters ({active} active)" if active else "Filters (showing all records)", expanded=True):
        cols = st.columns(5)
        for i, (col, label) in enumerate([f for f in FILTERS if f[0] in df]):
            cols[i % 5].multiselect(label, ordered(df, col), key=f"f_{col}", placeholder="All")
        cols[4].button("Reset all filters", on_click=reset_filters, width="stretch")
    mask = pd.Series(True, index=df.index)
    state_mask = mask.copy()
    for col, _ in FILTERS:
        chosen = st.session_state.get(f"f_{col}")
        if not chosen or col not in df:
            continue
        if col == "State Name":
            state_mask = df[col].isin(chosen)
        else:
            mask &= df[col].isin(chosen)
    return df[mask & state_mask], df[mask]


def severity_road(f):
    counts = f["Accident Severity"].value_counts().reindex(SEV, fill_value=0)
    fig = go.Figure()
    for sev in SEV:
        share = counts[sev] / len(f)
        fig.add_bar(y=["Severity"], x=[counts[sev]], name=sev, orientation="h",
                    marker=dict(color=t.SEVERITY[sev], line=dict(color=t.PANEL, width=3)),
                    text=f"{sev}  {counts[sev]:,}  ({share:.1%})" if share > 0.08 else "",
                    textposition="inside", insidetextanchor="middle", textfont=dict(color="#101113", size=15),
                    hovertemplate=f"{sev}: {counts[sev]:,} records ({share:.1%})<extra></extra>")
    fig.update_layout(barmode="stack")
    fig.update_xaxes(visible=False)
    fig.update_yaxes(visible=False)
    t.show(t.style(fig, height=120, legend=True))


def overview(f, all_states):
    if f.empty:
        st.warning("No records match these filters. Use “Reset all filters” to start again.")
        return
    t.stones([
        (f"{len(f):,}", "accident records", "#f2b705"),
        (f"{int(f['Number of Casualties'].sum()):,}", "casualties", "#e8702a"),
        (f"{int(f['Number of Fatalities'].sum()):,}", "fatalities", "#e5484d"),
        (f"{(f['Accident Severity'] == 'Fatal').mean():.1%}", "records classed Fatal", "#2f6fc4"),
        (f"{f['State Name'].nunique()}", "states and UTs", "#1e8a5a"),
    ])
    st.subheader("Severity of the records in view")
    severity_road(f)

    left, right = st.columns([5, 6], gap="large")
    with left:
        st.subheader("State board")
        measure = st.selectbox("Rank states by", ["Accident records", "Casualties", "Fatalities",
                                                  "Average casualties per accident", "Fatal share"])
        g = all_states.assign(fatal=all_states["Accident Severity"].eq("Fatal")).groupby("State Name")
        stats = pd.DataFrame({
            "Accident records": g.size(), "Casualties": g["Number of Casualties"].sum(),
            "Fatalities": g["Number of Fatalities"].sum(),
            "Average casualties per accident": g["Number of Casualties"].mean(), "Fatal share": g["fatal"].mean(),
        }).sort_values(measure)
        chosen = st.session_state.get("f_State Name") or []
        colours = [t.AMBER if not chosen or s in chosen else "#4a4e56" for s in stats.index]
        fmt = ".1%" if measure == "Fatal share" else ".2f" if measure.startswith("Average") else ",.0f"
        fig = go.Figure(go.Bar(
            x=stats[measure], y=stats.index, orientation="h", marker_color=colours,
            customdata=stats["Accident records"],
            hovertemplate="%{y}<br>" + measure + ": %{x:" + fmt + "}<br>%{customdata} records<extra></extra>"))
        fig.update_xaxes(tickformat=".0%" if measure == "Fatal share" else None, side="top")
        fig.update_yaxes(dtick=1, tickfont=dict(size=11), showgrid=False)
        st.caption("Click a bar to filter the whole dashboard to that state.")
        event = t.show(t.style(fig, height=max(260, 20 * len(stats) + 60)), on_select="rerun",
                       selection_mode="points", key=f"states_{st.session_state.get('click_gen', 0)}")
        points = event.selection.points if event and event.selection else []
        if points:
            # Applied on the next run, before the filter widgets are created.
            st.session_state["pending_state"] = points[0]["y"]
            st.rerun()

    with right:
        st.subheader("Is any state unusual, or is it small-sample noise?")
        p = (all_states["Accident Severity"] == "Fatal").mean()
        n = g.size()
        rate = g["fatal"].mean()
        if 0 < p < 1:
            xs = np.linspace(max(1, n.min() * 0.85), n.max() * 1.1, 80)
            half = 1.96 * np.sqrt(p * (1 - p) / xs)
            outside = (np.abs(rate - p) > 1.96 * np.sqrt(p * (1 - p) / n))
            fig = go.Figure()
            for edge in (p + half, p - half):
                fig.add_scatter(x=xs, y=edge, mode="lines", hoverinfo="skip",
                                line=dict(color=t.MUTED, width=1, dash="dot"))
            fig.add_hline(y=p, line=dict(color=t.INK, width=1))
            fig.add_scatter(
                x=n, y=rate, mode="markers+text", text=[s if o else "" for s, o in zip(n.index, outside)],
                textposition="top center", customdata=n.index,
                marker=dict(size=11, color=[t.SEVERITY["Fatal"] if o else t.AMBER for o in outside],
                            symbol=["diamond" if o else "circle" for o in outside],
                            line=dict(color=t.PANEL, width=2)),
                hovertemplate="%{customdata}<br>Fatal share %{y:.1%}<br>%{x} records<extra></extra>")
            fig.update_xaxes(title="Records from the state")
            fig.update_yaxes(title="Fatal share", tickformat=".0%")
            t.show(t.style(fig, height=380))
            t.note(f"<b>{int(outside.sum())} of {len(n)} states</b> fall outside the dotted 95% limits around the "
                   f"overall {p:.1%}. About {0.05 * len(n):.1f} would be expected outside by chance alone.")

        st.subheader("When were accidents recorded?")
        grid = f.pivot_table(index="Year", columns="Month", values="State Name", aggfunc="count", fill_value=0)
        grid = grid.reindex(columns=[m for m in MONTHS if m in grid.columns])
        fig = go.Figure(go.Heatmap(
            z=grid.values, x=[m[:3] for m in grid.columns], y=grid.index.astype(str), colorscale=t.HEAT,
            xgap=3, ygap=3, colorbar=dict(thickness=10),
            hovertemplate="%{x} %{y}: %{z} records<extra></extra>"))
        fig.update_yaxes(autorange="reversed", type="category")
        t.show(t.style(fig, height=290))


def investigate(f):
    if f.empty:
        st.warning("No records match these filters. Use “Reset all filters” to start again.")
        return
    st.subheader("Factor bench")
    c1, c2 = st.columns([2, 3])
    options = [k for k, v in FACTORS.items() if v in f.columns]
    label = c1.selectbox("Factor to examine", options)
    measure = c2.radio("Compare groups by", ["Fatal share", "Average casualties"], horizontal=True)
    col = FACTORS[label]
    cats = ordered(f, col)
    names = [str(c) for c in cats]
    sizes = f[col].value_counts().reindex(cats)
    ticks = [f"{name}  (n={size})" for name, size in zip(names, sizes)]
    height = max(280, 40 * len(cats) + 90)

    left, right = st.columns(2, gap="large")
    with left:
        st.markdown("**Severity mix within each group**")
        mix = pd.crosstab(f[col], f["Accident Severity"], normalize="index").reindex(index=cats, columns=SEV, fill_value=0)
        fig = go.Figure()
        for sev in SEV:
            fig.add_bar(y=ticks, x=mix[sev], name=sev, orientation="h",
                        marker=dict(color=t.SEVERITY[sev], line=dict(color=t.PANEL, width=2)),
                        text=[f"{v:.0%}" if v >= 0.1 else "" for v in mix[sev]], textposition="inside",
                        insidetextanchor="middle", textfont_color="#101113",
                        hovertemplate="%{y}<br>" + sev + ": %{x:.1%}<extra></extra>")
        fig.update_layout(barmode="stack")
        fig.update_xaxes(tickformat=".0%", range=[0, 1])
        fig.update_yaxes(autorange="reversed")
        t.show(t.style(fig, height=height, legend=True))

    with right:
        st.markdown(f"**{measure}, with 95% uncertainty range**")
        groups = f.groupby(col)
        if measure == "Fatal share":
            k = groups["Accident Severity"].apply(lambda s: (s == "Fatal").sum()).reindex(cats)
            value = k / sizes
            low, high = wilson(k, sizes)
            overall, fmt, axis = (f["Accident Severity"] == "Fatal").mean(), ".1%", ".0%"
        else:
            value = groups["Number of Casualties"].mean().reindex(cats)
            err = 1.96 * groups["Number of Casualties"].std().reindex(cats) / np.sqrt(sizes)
            err = err.fillna(0)
            low, high = value - err, value + err
            overall, fmt, axis = f["Number of Casualties"].mean(), ".2f", None
        clear = (low > overall) | (high < overall)
        fig = go.Figure(go.Scatter(
            x=value, y=ticks, mode="markers",
            marker=dict(size=12, color=[t.BLUE if c else t.AMBER for c in clear],
                        symbol=["diamond" if c else "circle" for c in clear]),
            error_x=dict(type="data", array=high - value, arrayminus=value - low, color=t.MUTED, thickness=2),
            hovertemplate="%{y}<br>" + measure + ": %{x:" + fmt + "}<extra></extra>"))
        fig.add_vline(x=overall, line=dict(color=t.INK, width=1, dash="dash"),
                      annotation_text=f"all in view {overall:{fmt}}", annotation_position="top")
        fig.update_xaxes(tickformat=axis)
        fig.update_yaxes(autorange="reversed", showgrid=False)
        t.show(t.style(fig, height=height))
    t.note(f"<b>{int(clear.sum())} of {len(cats)} groups</b> have a range that misses the dashed line "
           "(blue diamonds). Checking many groups and filters will turn up some by chance, "
           "and a difference here is an association, not a cause.")

    left, right = st.columns([2, 3], gap="large")
    with left:
        st.subheader("24-hour accident clock")
        fig = go.Figure()
        for sev in SEV:
            hours = f.loc[f["Accident Severity"] == sev, "Hour"].value_counts().reindex(range(24), fill_value=0)
            fig.add_barpolar(r=hours.values, theta=[h * 15 for h in range(24)], width=13, name=sev,
                             marker=dict(color=t.SEVERITY[sev], line=dict(color=t.PANEL, width=1)),
                             customdata=list(range(24)),
                             hovertemplate="%{customdata}:00 hour<br>" + sev + ": %{r}<extra></extra>")
        fig.update_layout(polar=dict(
            bgcolor=t.PANEL, hole=0.22,
            angularaxis=dict(direction="clockwise", rotation=90, tickvals=list(range(0, 360, 45)),
                             ticktext=[f"{h:02d}h" for h in range(0, 24, 3)], gridcolor=t.GRID),
            radialaxis=dict(gridcolor=t.GRID, showticklabels=False, ticks="")))
        t.style(fig, height=430, legend=True)
        fig.update_layout(margin=dict(l=40, r=40, t=70, b=36))
        t.show(fig)
        st.caption("Longer spokes mean more records in that hour. Hover for counts.")

    with right:
        st.subheader("Two factors together")
        a, b = st.columns(2)
        first = a.selectbox("Rows", options, index=options.index("Lighting"))
        second = b.selectbox("Columns", options, index=options.index("Weather"))
        rc, cc = FACTORS[first], FACTORS[second]
        if rc == cc:
            st.info("Pick two different factors.")
        else:
            fatal = f["Accident Severity"].eq("Fatal")
            count = pd.crosstab(f[rc], f[cc]).reindex(index=ordered(f, rc), columns=ordered(f, cc), fill_value=0)
            hits = pd.crosstab(f[rc], f[cc], values=fatal, aggfunc="sum").reindex_like(count).fillna(0)
            share = (hits / count).where(count >= 20)
            fig = go.Figure(go.Heatmap(
                z=share.values, x=[str(c) for c in count.columns], y=[str(i) for i in count.index],
                colorscale=t.HEAT, xgap=3, ygap=3, customdata=count.values,
                text=[[f"{v:.0%}" if pd.notna(v) else "" for v in row] for row in share.values],
                texttemplate="%{text}", colorbar=dict(tickformat=".0%", thickness=10),
                hovertemplate="%{y} / %{x}<br>Fatal share %{z:.1%}<br>%{customdata} records<extra></extra>"))
            fig.update_xaxes(type="category", showgrid=False)
            fig.update_yaxes(type="category", autorange="reversed", showgrid=False)
            t.show(t.style(fig, height=350))
            st.caption("Fatal share per combination. Cells with fewer than 20 records are left blank. "
                       "Colour is stretched to the values shown, so read the percentages.")

    with st.expander(f"Accident records in view ({len(f):,})"):
        raw = f.drop(columns=["Time Bucket", "Hour", "Speed Band", "Age Band"], errors="ignore")
        st.dataframe(raw, width="stretch", hide_index=True)
        st.download_button("Download these records as CSV", raw.to_csv(index=False).encode("utf-8"),
                           "filtered_accidents.csv", "text/csv")
