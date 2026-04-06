import streamlit as st
import numpy as np
import pandas as pd
import networkx as nx
import matplotlib.pyplot as plt

LABEL_OFFSETS = {
    # ── North-South Line (Red)
    "Kranji":           (-0.7,  0.0),   
    "Yew Tee":          (-0.7,  0.0),
    "Choa Chu Kang":    (-0.7,  0.0),
    "Bukit Gombak":     (-0.7,  0.0),
    "Bukit Batok":      (-0.7,  0.0),
    "Jurong East":      ( 0.0, -0.7),   

    # ── East-West Line (Green)
    "Boon Lay":         ( 0.0, -0.7),   
    "Lakeside":         ( 0.0, -0.7),
    "Chinese Garden":   ( 0.0, -0.7),
    "Clementi":         ( 0.0, -0.7),
    "Dover":            ( 0.0, -0.7),
    "Buona Vista":      ( 0.5, -0.3),   

    # ── Circle Line (Orange) 
    "Kent Ridge":       ( 0.7,  0.0),
    "One-North":        ( 0.7,  0.0),
    "Holland Village":  ( 0.7,  0.0),
    "Farrer Road":      ( 0.7,  0.0),
    "Botanic Gardens":  ( 0.0,  0.7),   

    # ── Downtown Line (Blue)
    "Bukit Panjang":    ( 0.7,  0.0),   
    "Cashew":           ( 0.7,  0.0),
    "Hillview":         ( 0.7,  0.0),
    "Beauty World":     ( 0.7,  0.0),
    "King Albert Park": ( 0.7,  0.5),
    "Sixth Avenue":     ( 0.0, -0.7),
    "Tan Kah Kee":      ( 0.0, -0.7),
    "Stevens":          ( 0.7,  0.0),   

    # ── Thomson-East Coast Line (Brown)
    "Mount Pleasant":   ( 0.7,  0.0),
    "Caldecott":        ( 0.7,  0.0),
    "Upper Thomson":    ( 0.7,  0.0),
    "Bright Hill":      ( 0.7,  0.0),
    "Mayflower":        ( 0.7,  0.0),
}



def compute_label_positions(G, positions, offsets, default_offset=0.60):
    all_x = [p[0] for p in positions.values()]
    all_y = [p[1] for p in positions.values()]
    cx = float(np.mean(all_x))
    cy = float(np.mean(all_y))

    label_pos = {}

    for node in G.nodes():
        x0, y0 = positions[node]

        # ── manual override ───────────────────────────────────────────────
        if node in offsets:
            dx, dy = offsets[node]
            label_pos[node] = (x0 + dx, y0 + dy)
            continue

        # ── auto: perpendicular to dominant edge direction ─────────────
        neighbours = list(G.neighbors(node))
        if not neighbours:
            label_pos[node] = (x0, y0 + default_offset)
            continue

        dirs = []
        for n in neighbours:
            ex, ey = positions[n][0] - x0, positions[n][1] - y0
            ln = np.hypot(ex, ey)
            if ln > 1e-9:
                dirs.append((ex / ln, ey / ln))

        if not dirs:
            label_pos[node] = (x0, y0 + default_offset)
            continue

        avg_dx = np.mean([d[0] for d in dirs])
        avg_dy = np.mean([d[1] for d in dirs])
        avg_len = np.hypot(avg_dx, avg_dy)

        if avg_len > 1e-6:
            avg_dx /= avg_len
            avg_dy /= avg_len
            perp_x, perp_y = -avg_dy, avg_dx
        else:
            cdx, cdy = x0 - cx, y0 - cy
            cl = np.hypot(cdx, cdy)
            perp_x, perp_y = (cdx / cl, cdy / cl) if cl > 1e-9 else (0.0, 1.0)

        dot = perp_x * (cx - x0) + perp_y * (cy - y0)
        if dot > 0:
            perp_x, perp_y = -perp_x, -perp_y

        label_pos[node] = (x0 + perp_x * default_offset,
                           y0 + perp_y * default_offset)

    return label_pos


def main():
    st.set_page_config(page_title="Singapore MRT Map", layout="wide")

    st.markdown("""
        <h1 style='text-align:center; color:#1a3a5c;'>
            🚇 Singapore MRT Transport Network
        </h1>
        <p style='text-align:center; color:#555; font-size:16px;'>
            Western / Central Segment
        </p>
        <hr>
    """, unsafe_allow_html=True)

    st.sidebar.header("⚙️ User Settings")
    unit = st.sidebar.radio(
        "Choose edge attribute to visualise:",
        ("km", "miles"),
        format_func=lambda x: "Kilometers (km)" if x == "km" else "Miles"
    )
    unit_long = "Kilometers" if unit == "km" else "Miles"
    st.sidebar.markdown("---")
    st.sidebar.info(
        "📌 **Note:** Interchange stations are marked in **light grey**.\n\n"
        "🔵 Edge **thickness** is proportional to the distance — "
        "thicker = longer segment."
    )

    G = nx.Graph()

    positions = {
        # North-South Line (Red)
        "Kranji":           (0, 14),
        "Yew Tee":          (0, 11.5),
        "Choa Chu Kang":    (0,  9),
        "Bukit Gombak":     (0,  6.5),
        "Bukit Batok":      (0,  4),
        "Jurong East":      (0,  0),
        # East-West Line (Green)
        "Boon Lay":         (-3, 0),
        "Lakeside":         (-2, 0),
        "Chinese Garden":   (-1, 0),
        "Clementi":         ( 2, 0),
        "Dover":            ( 4, 0),
        "Buona Vista":      ( 6, 0),
        # Circle Line (Orange)
        "Kent Ridge":       (5.5, -3.0),
        "One-North":        (5.7, -1.5),
        "Holland Village":  (6.5,  1.5),
        "Farrer Road":      (7.5,  3.5),
        "Botanic Gardens":  (9.5,  5.5),
        # Downtown Line (Blue)
        "Bukit Panjang":    (2.5, 14.0),
        "Cashew":           (2.5, 12.0),
        "Hillview":         (2.5, 10.0),
        "Beauty World":     (2.5,  8.0),
        "King Albert Park": (2.5,  6.0),
        "Sixth Avenue":     (4.5,  5.8),
        "Tan Kah Kee":      (7.0,  5.9),
        "Stevens":          (12.0, 5.5),
        # Thomson-East Coast Line (Brown)
        "Mount Pleasant":   (12.0,  7.5),
        "Caldecott":        (11.5,  9.5),
        "Upper Thomson":    (10.5, 11.5),
        "Bright Hill":      ( 9.5, 13.5),
        "Mayflower":        ( 8.5, 15.5),
    }

    for node, pos in positions.items():
        G.add_node(node, pos=pos)

    edges_data = [
        ("Kranji",           "Yew Tee",           "North-South Line",        "red",      1.5),
        ("Yew Tee",          "Choa Chu Kang",      "North-South Line",        "red",      1.4),
        ("Choa Chu Kang",    "Bukit Gombak",       "North-South Line",        "red",      1.2),
        ("Bukit Gombak",     "Bukit Batok",        "North-South Line",        "red",      1.0),
        ("Bukit Batok",      "Jurong East",        "North-South Line",        "red",      1.5),
        ("Boon Lay",         "Lakeside",           "East-West Line",          "green",    1.2),
        ("Lakeside",         "Chinese Garden",     "East-West Line",          "green",    0.9),
        ("Chinese Garden",   "Jurong East",        "East-West Line",          "green",    1.4),
        ("Jurong East",      "Clementi",           "East-West Line",          "green",    2.3),
        ("Clementi",         "Dover",              "East-West Line",          "green",    1.6),
        ("Dover",            "Buona Vista",        "East-West Line",          "green",    0.8),
        ("Kent Ridge",       "One-North",          "Circle Line",             "orange",   1.0),
        ("One-North",        "Buona Vista",        "Circle Line",             "orange",   0.7),
        ("Buona Vista",      "Holland Village",    "Circle Line",             "orange",   0.8),
        ("Holland Village",  "Farrer Road",        "Circle Line",             "orange",   1.2),
        ("Farrer Road",      "Botanic Gardens",    "Circle Line",             "orange",   1.5),
        ("Bukit Panjang",    "Cashew",             "Downtown Line",           "#0077b6",  0.8),
        ("Cashew",           "Hillview",           "Downtown Line",           "#0077b6",  0.9),
        ("Hillview",         "Beauty World",       "Downtown Line",           "#0077b6",  1.8),
        ("Beauty World",     "King Albert Park",   "Downtown Line",           "#0077b6",  1.0),
        ("King Albert Park", "Sixth Avenue",       "Downtown Line",           "#0077b6",  1.2),
        ("Sixth Avenue",     "Tan Kah Kee",        "Downtown Line",           "#0077b6",  1.0),
        ("Tan Kah Kee",      "Botanic Gardens",    "Downtown Line",           "#0077b6",  1.1),
        ("Botanic Gardens",  "Stevens",            "Downtown Line",           "#0077b6",  1.4),
        ("Stevens",          "Mount Pleasant",     "Thomson-East Coast Line", "#8b5a2b",  1.6),
        ("Mount Pleasant",   "Caldecott",          "Thomson-East Coast Line", "#8b5a2b",  1.0),
        ("Caldecott",        "Upper Thomson",      "Thomson-East Coast Line", "#8b5a2b",  1.2),
        ("Upper Thomson",    "Bright Hill",        "Thomson-East Coast Line", "#8b5a2b",  1.4),
        ("Bright Hill",      "Mayflower",          "Thomson-East Coast Line", "#8b5a2b",  1.1),
    ]

    for u, v, line, color, dist_km in edges_data:
        dist_miles = round(dist_km * 0.621371, 2)
        G.add_edge(u, v, line=line, color=color,
                   dist_km=dist_km, dist_miles=dist_miles)

    # ── Task 2 ─────────────────────────────────────────────────────────────
    df = pd.DataFrame(
        [(u, v, data["line"], data["dist_km"], data["dist_miles"])
         for u, v, data in G.edges(data=True)],
        columns=["From Station", "To Station", "Line",
                 "Distance (km)", "Distance (miles)"],
    )
    dist_km_arr    = np.array(df["Distance (km)"])
    dist_miles_arr = np.array(df["Distance (miles)"])
    total_km    = float(np.sum(dist_km_arr))
    total_miles = float(np.sum(dist_miles_arr))
    avg_km      = float(np.mean(dist_km_arr))
    avg_miles   = float(np.mean(dist_miles_arr))
    num_stations = G.number_of_nodes()
    num_edges    = G.number_of_edges()

    st.subheader("📊 Network Data Analysis (Task 2)")
    c1, c2, c3, c4 = st.columns(4)
    c1.metric("🚉 Stations",    str(num_stations))
    c2.metric("🔗 Connections", str(num_edges))
    if unit == "km":
        c3.metric("📏 Total Network Length",     f"{total_km:.2f} km")
        c4.metric("📐 Avg Distance per Segment", f"{avg_km:.2f} km")
    else:
        c3.metric("📏 Total Network Length",     f"{total_miles:.2f} miles")
        c4.metric("📐 Avg Distance per Segment", f"{avg_miles:.2f} miles")

    with st.expander("📋 Full Summary Table (km & miles)", expanded=True):
        summary_df = pd.DataFrame({
            "Metric": [
                "Number of Stations",
                "Number of Connections (Edges)",
                "Total Network Length",
                "Average Distance Between Stations",
            ],
            "Value (Kilometers)": [
                str(num_stations), str(num_edges),
                f"{total_km:.2f} km", f"{avg_km:.2f} km",
            ],
            "Value (Miles)": [
                str(num_stations), str(num_edges),
                f"{total_miles:.2f} miles", f"{avg_miles:.2f} miles",
            ],
        })
        st.dataframe(summary_df, use_container_width=True, hide_index=True)

    st.markdown("---")

    # ── Map ────────────────────────────────────────────────────────────────
    st.subheader(f"🗺️ Network Map  —  Distances in {unit_long}")
    fig, ax = plt.subplots(figsize=(22, 15), facecolor="#f0f4f8")
    ax.set_facecolor("#f0f4f8")

    node_line_set = {}
    for u, v, data in G.edges(data=True):
        for node in (u, v):
            node_line_set.setdefault(node, set()).add(data["color"])
    node_colors = [
        "lightgrey" if len(node_line_set[n]) > 1 else list(node_line_set[n])[0]
        for n in G.nodes()
    ]

    raw = np.array([data[f"dist_{unit}"] for u, v, data in G.edges(data=True)])
    lo, hi = raw.min(), raw.max()
    edge_widths = (1.5 + 5.5 * (raw - lo) / (hi - lo + 1e-9)).tolist()
    edge_colors = [data["color"] for u, v, data in G.edges(data=True)]

    nx.draw_networkx_edges(G, positions, edge_color=edge_colors,
                           width=edge_widths, alpha=0.88, ax=ax)
    nx.draw_networkx_nodes(G, positions, node_color=node_colors,
                           node_size=430, edgecolors="#444444",
                           linewidths=1.5, ax=ax)

    label_pos = compute_label_positions(G, positions, LABEL_OFFSETS)
    for node, (lx, ly) in label_pos.items():
        ax.text(lx, ly, node, fontsize=8, fontweight="bold",
                ha="center", va="center", zorder=5)

    edge_labels = {
        (u, v): f"{data[f'dist_{unit}']} {unit}"
        for u, v, data in G.edges(data=True)
    }
    nx.draw_networkx_edge_labels(
        G, positions, edge_labels=edge_labels, font_size=7.5,
        bbox=dict(boxstyle="round,pad=0.15", facecolor="white",
                  alpha=0.70, edgecolor="none"),
        ax=ax,
    )

    legend_spec = {
        "North-South Line":        "red",
        "East-West Line":          "green",
        "Circle Line":             "orange",
        "Downtown Line":           "#0077b6",
        "Thomson-East Coast Line": "#8b5a2b",
    }
    handles = [ax.plot([], [], color=c, linewidth=4, label=n)[0]
               for n, c in legend_spec.items()]
    handles.append(ax.plot([], [], "o", color="lightgrey",
                           markeredgecolor="#444", markeredgewidth=1.5,
                           markersize=11, label="Interchange Station")[0])
    handles.append(ax.plot([], [], color="grey", linewidth=3,
                           label=f"Thicker = Longer distance ({unit})")[0])

    ax.legend(handles=handles, title="Key", loc="lower right",
              frameon=True, shadow=True, fontsize=9,
              title_fontsize=10, framealpha=0.93)
    ax.set_title(
        f"Singapore MRT — Western/Central Segment  |  Distances in {unit_long}  "
        f"|  Edge thickness ∝ distance",
        fontsize=12, fontweight="bold", pad=14,
    )
    ax.axis("off")
    plt.tight_layout()
    st.pyplot(fig)

    with st.expander("🔍 Per-Line Distance Breakdown", expanded=False):
        line_stats = (
            df.groupby("Line")
            .agg(
                Segments    =("Distance (km)", "count"),
                Total_km    =("Distance (km)", "sum"),
                Avg_km      =("Distance (km)", "mean"),
                Total_miles =("Distance (miles)", "sum"),
                Avg_miles   =("Distance (miles)", "mean"),
            )
            .reset_index()
            .rename(columns={
                "Segments":    "Segments",
                "Total_km":    "Total (km)",
                "Avg_km":      "Avg (km)",
                "Total_miles": "Total (miles)",
                "Avg_miles":   "Avg (miles)",
            })
        )
        for col in ("Total (km)", "Avg (km)", "Total (miles)", "Avg (miles)"):
            line_stats[col] = line_stats[col].map("{:.2f}".format)
        st.dataframe(line_stats, use_container_width=True, hide_index=True)


if __name__ == "__main__":
    main()