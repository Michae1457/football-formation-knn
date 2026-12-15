import numpy as np
import pandas as pd
from typing import Dict, Any, Tuple
import matplotlib as mpl
from matplotlib.colors import LinearSegmentedColormap
from matplotlib import pyplot as plt
from mplsoccer import Pitch, VerticalPitch, Sbopen
import cmasher as cmr


# ========== THEME ==========
BG      = "#0E1220"   # page
PANEL   = "#161B2E"   # panel
TXT     = "#E6EDF3"   # main text
SUBTXT  = "#C9D1E8"   # secondary text
GRID    = "#2A3251"

COL_WALK   = "#61A8FF"
COL_JOG    = "#5EDB8A"
COL_RUN    = "#F2C84B"
COL_SPRINT = "#F65A59"
COL_SPEED  = "#B9C4FF"
COL_CUM    = "#C779FF"

mpl.rcParams.update({
    "figure.facecolor": BG, "savefig.facecolor": BG,
    "axes.facecolor": PANEL, "axes.edgecolor": PANEL,
    "axes.labelcolor": TXT, "text.color": TXT,
    "xtick.color": SUBTXT, "ytick.color": SUBTXT,
    "font.size": 11
})


def _safe_float(x: Any) -> float:
    try:
        return float(x)
    except Exception:
        return float("nan")


def visualize_knn(
    df_team: pd.DataFrame,
    frame_result: Dict[str, Any],
    *,
    gk_player: int = 11,
    pitch_length: float = 105.0,
    pitch_width: float = 68.0,
    figsize: Tuple[float, float] = (16, 10.4),
):
    """
    Visualize one frame:
      - plot every player's location from df_team
      - for each line in frame_result['lines'], connect the players in that line
        in the order of player_ids.
    """
    frame_idx = int(frame_result["frame"])

    # --- build player positions from the tracking data ---
    player_xy: Dict[int, Tuple[float, float]] = {}
    for pid in range(1, 12):
        x = float(df_team.loc[frame_idx, f"player{pid}_x"])
        y = float(df_team.loc[frame_idx, f"player{pid}_y"])
        if np.isfinite(x) and np.isfinite(y):
            player_xy[pid] = (x, y)

    # GK position (optional highlight)
    gk_xy = player_xy.get(gk_player, None)

    # --- ball position ---
    ball_x = _safe_float(df_team.loc[frame_idx, "ball_x"])
    ball_y = _safe_float(df_team.loc[frame_idx, "ball_y"])
    ball_xy = None
    if np.isfinite(ball_x) and np.isfinite(ball_y):
        ball_xy = (ball_x, ball_y)

    # --- pitch (same style as team formation analysis) ---
    pitch = Pitch(
        pitch_type="custom",
        pitch_width=pitch_width,
        pitch_length=pitch_length,
        pitch_color="grass",
        line_color="white",
        linewidth=1.5,
    )
    fig, ax = pitch.draw(figsize=figsize)
    fig.patch.set_facecolor(BG)

    # --- draw all players ---
    for pid, (x, y) in player_xy.items():
        if pid == gk_player:
            # goalkeeper in blue
            ax.plot(
                x, y, "o", ms=14,
                markerfacecolor="#00AEEF",
                markeredgecolor="black",
                markeredgewidth=2,
                zorder=8, alpha=0.95,
            )
            ax.text(
                x, y, "GK",
                fontsize=11, fontweight="bold",
                ha="center", va="center",
                color="white", zorder=9,
            )
        else:
            # outfield players in red
            ax.plot(
                x, y, "o", ms=14,
                markerfacecolor="red",
                markeredgecolor="black",
                markeredgewidth=2,
                zorder=8, alpha=0.95,
            )
            ax.text(
                x, y, str(pid),
                fontsize=11, fontweight="bold",
                ha="center", va="center",
                color="white", zorder=9,
            )

    # --- draw ball ---
    if ball_xy is not None:
        bx, by = ball_xy
        ax.plot(
            bx, by, "o", ms=10,
            markerfacecolor="white",
            markeredgecolor="black",
            markeredgewidth=1.5,
            zorder=7, alpha=0.9,
        )

    # --- connect players inside each KNN line ---
    for li, line in enumerate(frame_result.get("lines", [])):
        pids = [int(p) for p in line.get("player_ids", [])]

        # take only players that exist in this frame
        pts = [(pid, player_xy.get(pid)) for pid in pids if pid in player_xy]
        pts = [(pid, xy) for pid, xy in pts if xy is not None]

        # sort by y-coordinate (bottom to top) so lines are vertical
        pts.sort(key=lambda t: t[1][1])  # sort by y-coordinate

        # connect players sorted by y-coordinate
        for (pid_a, (x1, y1)), (pid_b, (x2, y2)) in zip(pts[:-1], pts[1:]):
            ax.plot(
                [x1, x2], [y1, y2],
                color="white",
                alpha=0.9,
                linewidth=3.0,
                zorder=3,
            )

    # --- title ---
    formation = frame_result.get("formation", "")
    ax.set_title(
        f"frame={frame_idx}  formation={formation}",
        color="white", fontsize=14, fontweight="bold",
    )
    return fig, ax