import streamlit as st
import pandas as pd
import plotly.graph_objects as go
import numpy as np

st.set_page_config(page_title="Excel Sensor Visualizer & Trend Analyzer (app-10)", layout="wide")

# -------------------------
# Data Loading Helpers
# -------------------------
def load_excel(file):
    return pd.ExcelFile(file)

def load_sheet(file, sheet_name):
    df = pd.read_excel(file, sheet_name=sheet_name)
    df.columns = df.columns.str.strip()
    # Drop unnamed columns
    df = df.loc[:, ~df.columns.str.startswith("Unnamed")]
    # Standardize Date/Time column
    if "Date/Time" in df.columns:
        df["Date/Time"] = pd.to_datetime(df["Date/Time"], errors="coerce", dayfirst=True)
        df = df.dropna(subset=["Date/Time"]).sort_values("Date/Time").reset_index(drop=True)
    return df

# -------------------------
# Utilities
# -------------------------
def shorten_label(name: str, max_len: int = 18, smart: bool = True) -> str:
    if not isinstance(name, str):
        name = str(name)

    if smart:
        for sep in ["/", "\\\\", "_", "-"]:
            if sep in name:
                name = name.split(sep)[-1]

    if len(name) <= max_len:
        return name
    if max_len <= 1:
        return name[:max_len]
    return name[: max_len - 1] + "…"

def make_tickvals_texts(t0, t1, unit, step, label_style="Both"):
    step = max(1, int(step))
    vals = []
    texts = []
    cur = t0
    delta = pd.to_timedelta(step, unit='h' if unit == "Hours" else 'm')
    while cur <= t1:
        day_idx = (cur.normalize() - t0.normalize()).days  # Day 0 start
        if label_style == "Days only":
            text = f"Day {day_idx}"
        elif label_style == "Timestamp only":
            text = f"{cur.strftime('%d/%m/%Y %I:%M:%S %p')}"
        else:  # Both
            text = f"Day {day_idx}<br>{cur.strftime('%d/%m/%Y %I:%M:%S %p')}"
        vals.append(cur)
        texts.append(text)
        cur += delta
    return vals, texts

# -------------------------
# Plotting
# -------------------------
def plot_graph(
    df,
    threshold_vals,
    tick_unit,
    tick_interval_value,
    title,
    show_line,
    selected_hour,
    selected_loggers,
    legend_font_size,
    legend_shorten,
    legend_max_len,
    x_label_style,
    fig_width_px,
    axis_font_size,
    title_font_size,
    tick_font_size,
):
    fig = go.Figure()

    # Determine sensor columns
    if len(df.columns) > 3:
        sensor_cols = [c for c in df.columns[3:] if c != "Day"]
    else:
        sensor_cols = [c for c in df.columns if c not in ["Date/Time", "Day"] and pd.api.types.is_numeric_dtype(df[c])]

    # Filter by user selection
    if selected_loggers:
        sensor_cols = [c for c in sensor_cols if c in selected_loggers]

    # Plot traces
    for col in sensor_cols:
        yvals = pd.to_numeric(df[col], errors="coerce")
        name = shorten_label(str(col), max_len=legend_max_len, smart=True) if legend_shorten else str(col)
        fig.add_trace(go.Scatter(
            x=df["Date/Time"],
            y=yvals,
            mode="lines",
            name=name,
            connectgaps=True
        ))

    # Threshold lines
    threshold_list = []
    if threshold_vals:
        for t in threshold_vals:
            if t is None:
                continue
            try:
                t_val = float(t)
            except Exception:
                continue
            threshold_list.append(t_val)
            fig.add_hline(y=t_val, line_color="red", line_width=2, line_dash="solid", layer="above")

    # Build custom ticks
    t0 = df["Date/Time"].min()
    t1 = df["Date/Time"].max()
    tickvals, ticktext = make_tickvals_texts(t0, t1, tick_unit, int(tick_interval_value), x_label_style)

    # High-contrast axis & tick styling
    axis_color = "#111111"
    grid_color = "rgba(0,0,0,0.12)"  # subtle, but visible on white

    fig.update_xaxes(
        tickmode="array",
        tickvals=tickvals,
        ticktext=ticktext,
        tickangle=0,
        showgrid=True,
        gridcolor=grid_color,
        title_text="",
        tickfont=dict(size=tick_font_size, color=axis_color),
        showline=True, linecolor=axis_color, linewidth=1, mirror=True,
        zeroline=False,
    )
    fig.update_yaxes(
        showgrid=True,
        gridcolor=grid_color,
        title_text="Value",
        title_font=dict(size=axis_font_size, color=axis_color),
        tickfont=dict(size=tick_font_size, color=axis_color),
        showline=True, linecolor=axis_color, linewidth=1, mirror=True,
        zeroline=False,
    )

    # Expand y-range to include thresholds if needed
    if len(threshold_list) > 0:
        ymins, ymaxs = [], []
        for tr in fig.data:
            try:
                arr = np.array(tr.y, dtype=float)
                if len(arr) > 0:
                    ymins.append(np.nanmin(arr))
                    ymaxs.append(np.nanmax(arr))
            except Exception:
                pass
        if len(ymins) > 0 and len(ymaxs) > 0:
            data_min = float(np.nanmin(ymins))
            data_max = float(np.nanmax(ymaxs))
        else:
            data_min, data_max = min(threshold_list), max(threshold_list)
        y_low = min(data_min, min(threshold_list))
        y_high = max(data_max, max(threshold_list))
        padding = (y_high - y_low) * 0.05 if (y_high - y_low) > 0 else 1.0
        fig.update_yaxes(range=[y_low - padding, y_high + padding])

    # Red vertical line with BOXED label "N Hours" (capital H), flush to top of plotting area
    if show_line and selected_hour is not None:
        x_at = t0 + pd.to_timedelta(int(selected_hour), unit="h")
        fig.add_vline(x=x_at, line=dict(width=2), line_color="red")
        label_text = f"{int(selected_hour)} Hours"
        fig.add_annotation(
            x=x_at, y=1.0, xref="x", yref="paper",
            text=label_text,
            showarrow=False,
            font=dict(size=12, color="#b00020"),  # deeper red for better readability
            bgcolor="rgba(255,0,0,0.10)",
            bordercolor="red",
            borderwidth=1,
            align="center",
            xanchor="center",
            yanchor="bottom",
            yshift=2,
        )

    # Layout: strong, dark text on white background for clarity
    fig.update_layout(
        title=title or "Excel Sensor Visualizer & Trend Analyzer",
        title_font=dict(size=title_font_size, color=axis_color),
        font=dict(family="Arial, sans-serif", size=axis_font_size, color=axis_color),
        legend=dict(
            orientation="h",
            yanchor="top",
            y=-0.18,
            xanchor="center",
            x=0.5,
            font=dict(size=legend_font_size, color=axis_color),
            itemwidth=80,
        ),
        margin=dict(l=40, r=20, t=90, b=110),
        hovermode="x unified",
        hoverlabel=dict(bgcolor="white", font_size=max(10, tick_font_size-1), font_color=axis_color),
        width=int(fig_width_px) if fig_width_px else None,
        paper_bgcolor="white",
        plot_bgcolor="white",
    )

    return fig

# -------------------------
# UI
# -------------------------
def main():
    st.title("Excel Sensor Visualizer & Trend Analyzer (app-10)")

    with st.sidebar:
        st.header("1) Upload Excel")
        uploaded_file = st.file_uploader("Choose an Excel file", type=["xlsx", "xls"])

        st.header("2) View Mode")
        mode = st.radio("Pick a view", ["Graph"], horizontal=True)

    if not uploaded_file:
        st.info("Upload an Excel file to begin.")
        return

    # Load sheets
    xls = load_excel(uploaded_file)
    sheet = st.selectbox("Sheet", xls.sheet_names)

    df = load_sheet(uploaded_file, sheet)
    if df.empty or "Date/Time" not in df.columns:
        st.error("Couldn't find a valid 'Date/Time' column after parsing. Please check your sheet.")
        return

    # Determine sensor columns for selection
    if len(df.columns) > 3:
        all_sensor_cols = [c for c in df.columns[3:] if c != "Day"]
    else:
        all_sensor_cols = [c for c in df.columns if c not in ["Date/Time", "Day"] and pd.api.types.is_numeric_dtype(df[c])]

    # Graph controls
    with st.expander("Thresholds (solid red lines)", expanded=False):
        c1, c2 = st.columns(2)
        show_t1 = c1.checkbox("Show Threshold 1", value=False)
        t1 = c1.number_input("Threshold 1 value", value=0.0, step=0.1, format="%.3f")
        show_t2 = c2.checkbox("Show Threshold 2", value=False)
        t2 = c2.number_input("Threshold 2 value", value=0.0, step=0.1, format="%.3f")
        threshold_vals = []
        if show_t1: threshold_vals.append(t1)
        if show_t2: threshold_vals.append(t2)

    with st.expander("X-axis Interval & Labels", expanded=True):
        c1, c2 = st.columns([1,1])
        tick_unit = c1.selectbox("Tick unit", ["Hours", "Minutes"], index=0)
        tick_interval_value = c1.number_input("Tick every", min_value=1, value=6 if tick_unit=="Hours" else 30, step=1)
        x_label_style = c2.selectbox("X-axis label style", ["Both", "Days only", "Timestamp only"], index=0)

    with st.expander("Hour Marker (Red Vertical Line)", expanded=False):
        show_line = st.checkbox("Enable red vertical line for hour marker", value=False)
        selected_hour = None
        if show_line:
            min_time = df["Date/Time"].min()
            max_time = df["Date/Time"].max()
            total_hours = int((max_time - min_time).total_seconds() // 3600)
            selected_hour = st.slider("Hour since start", 0, max(0, total_hours), value=0)

    with st.expander("Series & Legend", expanded=True):
        c1, c2 = st.columns([1,1])
        selected_loggers = c1.multiselect(
            "Select loggers to include",
            options=all_sensor_cols,
            default=all_sensor_cols,
            help="Only the selected series will appear in the chart (others are not plotted).",
        )
        legend_font_size = c2.slider("Legend font size", min_value=8, max_value=20, value=12, step=1)
        c3, c4 = st.columns([1,1])
        legend_shorten = c3.checkbox("Shorten legend labels", value=False, help="Strip prefixes and truncate with ellipsis to reduce overlap.")
        legend_max_len = c4.slider("Max legend length", min_value=8, max_value=30, value=18, step=1)

    with st.expander("Export / Layout", expanded=False):
        fig_width_px = st.number_input("Figure width (px) for PNG export & layout", min_value=600, max_value=2400, value=1200, step=50)
        # New: font clarity controls
        st.caption("Font clarity (increase for sharper text in exports)")
        c5, c6, c7 = st.columns(3)
        axis_font_size = c5.slider("Axis title font", min_value=10, max_value=24, value=14, step=1)
        title_font_size = c6.slider("Chart title font", min_value=12, max_value=30, value=18, step=1)
        tick_font_size = c7.slider("Tick label font", min_value=8, max_value=22, value=12, step=1)

    fig = plot_graph(
        df=df,
        threshold_vals=threshold_vals,
        tick_unit=tick_unit,
        tick_interval_value=int(tick_interval_value),
        title=uploaded_file.name,
        show_line=show_line,
        selected_hour=selected_hour,
        selected_loggers=selected_loggers,
        legend_font_size=legend_font_size,
        legend_shorten=legend_shorten,
        legend_max_len=legend_max_len,
        x_label_style=x_label_style,
        fig_width_px=fig_width_px,
        axis_font_size=axis_font_size,
        title_font_size=title_font_size,
        tick_font_size=tick_font_size,
    )
    st.plotly_chart(fig, use_container_width=True)

if __name__ == "__main__":
    main()
