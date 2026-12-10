"""Interactive Plotly charts for NETRIX analytics screens."""

from typing import Any, Dict, Sequence

import pandas as pd  # noqa: F401 - Ensure pandas is fully initialized for Plotly validators
import plotly.graph_objects as go

from config import THEME_COLORS
from core.analytics import TimeSeriesPoint


def _base_layout(title: str, height: int = 310) -> Dict[str, Any]:
    c = THEME_COLORS
    return dict(
        title=dict(text=title, font=dict(size=14, color=c["text_primary"]), x=0.02, y=0.96),
        height=height,
        margin=dict(l=40, r=20, t=46, b=64),
        paper_bgcolor=c["bg_card"],
        plot_bgcolor=c["bg_secondary"],
        font=dict(color=c["text_primary"], size=12),
        xaxis=dict(gridcolor=c["border"], zerolinecolor=c["border"]),
        yaxis=dict(gridcolor=c["border"], zerolinecolor=c["border"]),
        legend=dict(orientation="h", yanchor="top", y=-0.24, xanchor="center", x=0.5),
    )


def build_class_distribution_chart(class_counts: Dict[str, int]) -> go.Figure:
    """Bar chart of unique tracked object counts by class."""
    fig = go.Figure()
    if class_counts:
        labels = list(class_counts.keys())
        values = list(class_counts.values())
        fig.add_trace(
            go.Bar(
                x=labels,
                y=values,
                marker_color=THEME_COLORS["accent_cyan"],
                text=values,
                textposition="auto",
            )
        )
    fig.update_layout(**_base_layout("Unique Tracks by Class"))
    return fig


def build_detections_over_time_chart(history: Sequence[TimeSeriesPoint]) -> go.Figure:
    """Line chart comparing active tracks and cumulative unique tracks over time."""
    fig = go.Figure()
    if history:
        ts = [p.timestamp_sec for p in history]
        fig.add_trace(
            go.Scatter(
                x=ts,
                y=[p.active_tracks for p in history],
                mode="lines",
                name="Active Tracks",
                line=dict(color=THEME_COLORS["accent_cyan"], width=2),
            )
        )
        fig.add_trace(
            go.Scatter(
                x=ts,
                y=[p.unique_tracks for p in history],
                mode="lines",
                name="Cumulative Unique",
                line=dict(color=THEME_COLORS["accent_teal"], width=2, dash="dot"),
            )
        )
    layout = _base_layout("Detections & Unique Tracks Over Time")
    layout["xaxis"]["title"] = "Time (s)"
    layout["yaxis"]["title"] = "Count"
    fig.update_layout(**layout)
    return fig


def build_occupancy_chart(history: Sequence[TimeSeriesPoint]) -> go.Figure:
    """Area chart of zone occupancy over time."""
    fig = go.Figure()
    if history:
        fig.add_trace(
            go.Scatter(
                x=[p.timestamp_sec for p in history],
                y=[p.occupancy for p in history],
                mode="lines",
                fill="tozeroy",
                name="Zone Occupancy",
                line=dict(color=THEME_COLORS["status_warn"], width=2),
            )
        )
    layout = _base_layout("Zone Occupancy Over Time")
    layout["xaxis"]["title"] = "Time (s)"
    layout["yaxis"]["title"] = "Objects in Zones"
    fig.update_layout(**layout)
    return fig


def build_event_timeline_chart(events: Sequence[Dict[str, Any]]) -> go.Figure:
    """Bar chart summarizing events grouped by type."""
    counts: Dict[str, int] = {}
    for evt in events:
        etype = str(evt.get("event_type", "unknown"))
        counts[etype] = counts.get(etype, 0) + 1

    fig = go.Figure()
    if counts:
        fig.add_trace(
            go.Bar(
                x=list(counts.keys()),
                y=list(counts.values()),
                marker_color=THEME_COLORS["accent_teal"],
                text=list(counts.values()),
                textposition="auto",
            )
        )
    fig.update_layout(**_base_layout("Event Breakdown by Type"))
    return fig


def build_traffic_flow_chart(line_counts: Dict[str, Dict[str, int]]) -> go.Figure:
    """Grouped bar chart for virtual line directional traffic/flow counts."""
    fig = go.Figure()
    if line_counts:
        line_names = list(line_counts.keys())
        pos_vals = []
        neg_vals = []
        for lid in line_names:
            bucket = line_counts[lid]
            keys = [k for k in bucket.keys() if k != "total"]
            pos_vals.append(bucket[keys[0]] if len(keys) >= 1 else 0)
            neg_vals.append(bucket[keys[1]] if len(keys) >= 2 else 0)

        fig.add_trace(
            go.Bar(
                name="Direction A (In)",
                x=line_names,
                y=pos_vals,
                marker_color=THEME_COLORS["accent_cyan"],
            )
        )
        fig.add_trace(
            go.Bar(
                name="Direction B (Out)",
                x=line_names,
                y=neg_vals,
                marker_color=THEME_COLORS["status_ok"],
            )
        )
    layout = _base_layout("Directional Line Flow")
    layout["barmode"] = "group"
    fig.update_layout(**layout)
    return fig
