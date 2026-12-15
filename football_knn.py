from __future__ import annotations

from dataclasses import dataclass
from typing import Dict, List, Tuple, Optional, Union, Any

import numpy as np
import pandas as pd

import json

XY = Tuple[float, float]


# -----------------------------
# Utility
# -----------------------------

def _safe_float(x: Any) -> float:
    try:
        return float(x)
    except Exception:
        return float("nan")

def _rolling_smooth(df: pd.DataFrame, window: int, method: str = "median") -> pd.DataFrame:
    """
    Smooth numeric columns using rolling median/mean.
    window: number of frames (rows). If window <= 1, returns original copy.
    """
    if window is None or window <= 1:
        return df.copy()

    numeric = df.select_dtypes(include=[np.number]).columns
    out = df.copy()

    if method == "median":
        out[numeric] = df[numeric].rolling(window=window, min_periods=1, center=True).median()
    elif method == "mean":
        out[numeric] = df[numeric].rolling(window=window, min_periods=1, center=True).mean()
    else:
        raise ValueError("method must be 'median' or 'mean'")
    return out

def _parse_players_from_row(
    row: pd.Series,
    n_players: int,
    gk_player: int,
) -> Dict[int, XY]:
    """
    Return dict: {player_id: (x,y)} for players excluding GK if you want (handled outside).
    """
    players: Dict[int, XY] = {}
    for pid in range(1, n_players + 1):
        x = _safe_float(row.get(f"player{pid}_x", np.nan))
        y = _safe_float(row.get(f"player{pid}_y", np.nan))
        players[pid] = (x, y)
    return players

def _infer_defending_goal_x_from_gk_position(
    gk_x: float,
    pitch_length: float,
) -> float:
    """
    Infer which goal this team is defending by looking at GK x position for a single frame.
    If GK is closer to 0 => defending x=0 (left goal)
    If GK is closer to pitch_length => defending x=pitch_length (right goal)
    
    This should be called per frame since teams switch sides at halftime.
    """
    if not np.isfinite(gk_x):
        # fallback: assume defending right goal
        return pitch_length
    
    # Check which goal the GK is closer to
    distance_to_left = abs(gk_x - 0.0)
    distance_to_right = abs(gk_x - pitch_length)
    
    # If GK is closer to left goal (0), team is defending left goal (x=0)
    # If GK is closer to right goal (pitch_length), team is defending right goal (x=pitch_length)
    return 0.0 if distance_to_left < distance_to_right else float(pitch_length)

def _median_center(points: List[Tuple[int, XY]]) -> XY:
    xs = [p[1][0] for p in points]
    ys = [p[1][1] for p in points]
    return (float(np.nanmedian(xs)), float(np.nanmedian(ys)))


def _depth(x: float, defending_goal_x: float) -> float:
    return abs(x - defending_goal_x)


def _euclid(a: XY, b: XY) -> float:
    return float(np.hypot(a[0] - b[0], a[1] - b[1]))


def _connected_components_by_dy(
    line: List[Tuple[int, XY]],
    dy_line: float,
) -> List[List[Tuple[int, XY]]]:
    """
    Split a line into connected components based on y-axis distance.
    Two players are connected if |y_i - y_j| <= dy_line.
    
    Uses Union-Find algorithm to group players.
    """
    if len(line) <= 1:
        return [line] if line else []
    
    # Sort by y-coordinate for easier processing
    sorted_line = sorted(line, key=lambda t: t[1][1])
    
    # Build adjacency based on y-distance
    n = len(sorted_line)
    parent = list(range(n))
    
    def find(x):
        if parent[x] != x:
            parent[x] = find(parent[x])
        return parent[x]
    
    def union(x, y):
        px, py = find(x), find(y)
        if px != py:
            parent[px] = py
    
    # Connect adjacent players in y-sorted order if within dy_line
    for i in range(n - 1):
        y_i = sorted_line[i][1][1]
        y_j = sorted_line[i + 1][1][1]
        if abs(y_j - y_i) <= dy_line:
            union(i, i + 1)
    
    # Group by connected components
    groups: Dict[int, List[Tuple[int, XY]]] = {}
    for i in range(n):
        root = find(i)
        if root not in groups:
            groups[root] = []
        groups[root].append(sorted_line[i])
    
    return list(groups.values())


# -----------------------------
# Postprocess: merge singleton depth-lines
# -----------------------------


def _merge_singletons(
    lines: List[List[Tuple[int, XY]]],
    defending_goal_x: float,
    merge_dx: float,
) -> List[List[Tuple[int, XY]]]:
    """
    Merge size-1 lines into neighbor line if depth distance small enough.
    """
    if len(lines) <= 1:
        return lines

    def line_depth_center(line: List[Tuple[int, XY]]) -> float:
        ds = [_depth(xy[0], defending_goal_x) for _, xy in line]
        return float(np.nanmedian(ds))

    i = 0
    out: List[List[Tuple[int, XY]]] = []
    while i < len(lines):
        line = lines[i]
        if len(line) != 1:
            out.append(line)
            i += 1
            continue

        singleton = line[0]
        s_depth = _depth(singleton[1][0], defending_goal_x)

        # candidate neighbors in out (previous) and remaining (next)
        prev_idx = len(out) - 1 if len(out) > 0 else None
        next_idx = i + 1 if (i + 1) < len(lines) else None

        best = None  # ("prev"/"next", idx, dd)
        if prev_idx is not None:
            prev_depth = line_depth_center(out[prev_idx])
            dd = abs(s_depth - prev_depth)
            best = ("prev", prev_idx, dd)

        if next_idx is not None:
            next_depth = line_depth_center(lines[next_idx])
            dd = abs(s_depth - next_depth)
            if best is None or dd < best[2]:
                best = ("next", next_idx, dd)

        if best is not None and best[2] <= merge_dx:
            if best[0] == "prev":
                out[best[1]].append(singleton)
            else:
                # merge into next line by inserting singleton at its front
                lines[next_idx] = [singleton] + lines[next_idx]
            # skip singleton line
            i += 1
        else:
            out.append(line)
            i += 1

    return out


def _compute_line_distance_stats(
    line: List[Tuple[int, XY]],
    defending_goal_x: float,
    dx_line: float,
    dy_line: Optional[float],
    d_euclid: Optional[float],
) -> Dict[str, float]:
    """
    Compute distance statistics for a defense line:
    - x-axis distances (depth differences)
    - y-axis distances
    - euclidean distances
    
    Returns stats including mean, max, std for each distance type.
    """
    if len(line) <= 1:
        return {
            "x_dist_mean": 0.0,
            "y_dist_mean": 0.0,
            "euclid_dist_mean": 0.0,
        }

    # Extract coordinates
    xs = np.array([xy[0] for _, xy in line], dtype=float)
    ys = np.array([xy[1] for _, xy in line], dtype=float)
    center = _median_center(line)
    
    # X-axis distances (depth differences)
    depths = np.array([_depth(x, defending_goal_x) for x in xs], dtype=float)
    x_diffs = []
    for i in range(len(depths)):
        for j in range(i + 1, len(depths)):
            x_diffs.append(abs(depths[i] - depths[j]))
    
    # Y-axis distances
    y_diffs = []
    for i in range(len(ys)):
        for j in range(i + 1, len(ys)):
            y_diffs.append(abs(ys[i] - ys[j]))
    
    # Euclidean distances
    euclid_dists = []
    for i in range(len(line)):
        for j in range(i + 1, len(line)):
            euclid_dists.append(_euclid(line[i][1], line[j][1]))
    
    return {
        "x_dist_mean": float(np.mean(x_diffs)) if x_diffs else 0.0,
        "y_dist_mean": float(np.mean(y_diffs)) if y_diffs else 0.0,
        "euclid_dist_mean": float(np.mean(euclid_dists)) if euclid_dists else 0.0,
    }


def _cluster_lines_by_depth_scan(
    players: Dict[int, XY],
    gk_player: int,
    defending_goal_x: float,
    dx_line: float,
    d_euclid: Optional[float],
    merge_dx: float,
    min_valid_players: int,
    mode: str = "formation",
    dy_line: Optional[float] = None,
    merge_singletons: bool = False,
) -> List[List[Tuple[int, XY]]]:
    """
    Your Method-1 style:
    - sort by depth to defending goal
    - grow a line while candidate depth stays within dx_line (x-axis) and optional euclid threshold
    - otherwise start new line
    - finally merge singleton lines
    
    For defense_lines mode:
    - First clusters by x-axis (depth) and euclidean distance
    - Then splits each line by y-axis connectivity (dy_line threshold)
    - All three distance metrics (x, y, euclidean) are evaluated
    """
    pts = [(pid, xy) for pid, xy in players.items() if pid != gk_player]
    # drop invalid
    pts = [(pid, xy) for pid, xy in pts if np.isfinite(xy[0]) and np.isfinite(xy[1])]

    if len(pts) < min_valid_players:
        return []

    pts.sort(key=lambda t: _depth(t[1][0], defending_goal_x))

    lines: List[List[Tuple[int, XY]]] = []
    current: List[Tuple[int, XY]] = [pts[0]]
    c_center = _median_center(current)
    c_depth = float(np.nanmedian([_depth(current[0][1][0], defending_goal_x)]))

    for pid, xy in pts[1:]:
        # Evaluate x-axis distance (depth difference)
        dd = abs(_depth(xy[0], defending_goal_x) - c_depth)
        # Evaluate euclidean distance
        de = _euclid(xy, c_center)

        # Check x-axis threshold (required)
        same_line = (dd <= dx_line)
        # Check euclidean threshold (optional)
        if d_euclid is not None:
            same_line = same_line and (de <= d_euclid)

        if same_line:
            current.append((pid, xy))
            c_center = _median_center(current)
            c_depth = float(np.nanmedian([_depth(p[1][0], defending_goal_x) for p in current]))
        else:
            lines.append(current)
            current = [(pid, xy)]
            c_center = _median_center(current)
            c_depth = float(np.nanmedian([_depth(xy[0], defending_goal_x)]))

    lines.append(current)

    # merge singletons
    if merge_singletons:
        lines = _merge_singletons(lines, defending_goal_x=defending_goal_x, merge_dx=merge_dx)

    # if detecting defense lines, split each candidate line by y-connectivity
    # This evaluates y-axis distances using dy_line threshold
    if mode == "defense_lines":
        if dy_line is None:
            raise ValueError("mode='defense_lines' requires dy_line (e.g., 10~18m).")

        refined: List[List[Tuple[int, XY]]] = []
        for line in lines:
            # Split by y-axis connectivity: players connected if |y_i - y_j| <= dy_line
            refined.extend(_connected_components_by_dy(line, dy_line=dy_line))
        
        lines = refined

    # Always sort lines by depth_mean (defensive -> attacking) for consistent ordering
    # Defensive line has smallest depth (closest to defending goal)
    def line_depth_mean(line: List[Tuple[int, XY]]) -> float:
        if not line:
            return float('inf')
        ds = [_depth(xy[0], defending_goal_x) for _, xy in line]
        return float(np.nanmean(ds))
    
    lines.sort(key=line_depth_mean)

    return lines


def _formation_label(lines: List[List[Tuple[int, XY]]]) -> str:
    """
    Return a simple label like '4-4-2' from defensive->attacking line sizes.
    (GK excluded by design.)
    """
    if not lines:
        return ""
        
    sizes = [len(line) for line in lines]
    return "-".join(str(s) for s in sizes)


def football_knn(
    data: Union[str, pd.DataFrame],
    *,
    mode: str = "formation",
    gk_player: int = 11,
    n_players: int = 11,
    pitch_length: float = 105.0,
    pitch_width: float = 68.0,
    defending_goal_x: Optional[float] = None,
    smooth_window: int = 5,
    smooth_method: str = "median",
    dx_line: float = 8.0,
    dy_line: Optional[float] = None, 
    d_euclid: Optional[float] = None,
    merge_dx: Optional[float] = None,
    min_valid_players: int = 8,
    every_n: int = 1,
    max_frames: Optional[int] = None,
    merge_singletons: bool = False,
) -> List[Dict[str, Any]]:
    """
    Full pipeline for your '足球阵型KNN' (depth-scan line clustering + formation edges).

    Parameters
    ----------
    data:
        CSV path or pandas DataFrame in wide format:
        player1_x,player1_y,...,player11_x,player11_y,ball_x,ball_y
        Each row = one frame.
    gk_player:
        GK player index in [1..n_players]. Default 11.
    defending_goal_x:
        If None, inferred from GK median x (left -> 0, right -> pitch_length).
    smooth_window:
        Rolling window (#frames) for smoothing positions.
    dx_line:
        Depth threshold (meters) deciding whether a player belongs to current line.
        (Depth defined as abs(x - defending_goal_x).)
    d_euclid:
        Optional extra constraint: euclidean distance to line center <= d_euclid.
    merge_dx:
        Threshold to merge singleton lines into neighbor lines.
        If None -> 1.5 * dx_line.
    max_gap_y:
        For within-line edges: connect adjacent y-sorted players only if y-gap <= max_gap_y.
    between_lines_k:
        For between-line edges: each player connects to k nearest in previous line.
    every_n:
        Subsample frames: keep 1 out of every_n frames.
    max_frames:
        Limit number of processed frames for quick tests.

    Returns
    -------
    results: list of dict per frame
        {
          "frame": int,
          "defending_goal_x": float,
          "lines": [ { "player_ids": [...], "center": (x,y), "depth_mean": float, "spread_y": float }, ... ],
          "edges_within": [(a,b), ...],
          "edges_between": [(a,b), ...],
          "formation": "4-4-2"
        }
    """
    if isinstance(data, str):
        df = pd.read_csv(data)
    else:
        df = data.copy()

    # Ensure numeric columns are properly typed
    for c in df.columns:
        try:
            df[c] = pd.to_numeric(df[c], errors='coerce')
        except Exception:
            pass  # Keep non-numeric columns as is

    # Smooth
    df_s = _rolling_smooth(df, window=smooth_window, method=smooth_method)

    if merge_dx is None:
        merge_dx = 1.5 * dx_line

    results: List[Dict[str, Any]] = []

    total = len(df_s)
    frame_indices = range(0, total, max(1, every_n))
    if max_frames is not None:
        frame_indices = list(frame_indices)[:max_frames]

    for fi in frame_indices:
        row = df_s.iloc[fi]
        players = _parse_players_from_row(row, n_players=n_players, gk_player=gk_player)

        # Infer defending goal per frame (teams switch sides at halftime)
        # If defending_goal_x is explicitly provided, use it; otherwise infer from GK position
        if defending_goal_x is None:
            gk_x = _safe_float(row.get(f"player{gk_player}_x", np.nan))
            frame_defending_goal_x = _infer_defending_goal_x_from_gk_position(
                gk_x=gk_x,
                pitch_length=pitch_length,
            )
        else:
            frame_defending_goal_x = float(defending_goal_x)

        lines_raw = _cluster_lines_by_depth_scan(
            mode=mode, 
            players=players,
            gk_player=gk_player,
            defending_goal_x=frame_defending_goal_x,
            dx_line=dx_line,
            dy_line=dy_line,
            d_euclid=d_euclid,
            merge_dx=float(merge_dx),
            min_valid_players=min_valid_players,
            merge_singletons=merge_singletons,
        )

        # Build line summaries
        line_summaries: List[Dict[str, Any]] = []
        for line in lines_raw:
            pids = [pid for pid, _ in line]
            center = _median_center(line)
            depths = [_depth(xy[0], frame_defending_goal_x) for _, xy in line]
            ys = [xy[1] for _, xy in line]
            
            line_summary: Dict[str, Any] = {
                "player_ids": pids,
                "center": center,
                "depth_mean": float(np.nanmean(depths)) if len(depths) else float("nan"),
                "spread_y": float(np.nanmax(ys) - np.nanmin(ys)) if len(ys) else 0.0,
            }
            
            # For defense_lines mode, include distance statistics (x, y, euclidean)
            if mode == "defense_lines":
                dist_stats = _compute_line_distance_stats(
                    line=line,
                    defending_goal_x=frame_defending_goal_x,
                    dx_line=dx_line,
                    dy_line=dy_line,
                    d_euclid=d_euclid,
                )
                line_summary.update(dist_stats)
            
            line_summaries.append(line_summary)

        formation = _formation_label(lines_raw)

        if mode == "formation":
            results.append(
                {
                    "frame": int(fi),
                    "defending_goal_x": float(frame_defending_goal_x),
                    "lines": line_summaries,
                    "formation": formation,
                }
            )
        else:
            results.append(
                {
                    "frame": int(fi),
                    "defending_goal_x": float(frame_defending_goal_x),
                    "lines": line_summaries,
                }
            )

    return results


# -----------------------------
# Example usage
# -----------------------------


def football_knn_formation():
    import os
    os.makedirs("Formation Data", exist_ok=True)
    
    df_team = pd.read_csv("df_home_player.csv")

    formation = football_knn(
        df_team,
        mode="formation",
        gk_player=11,              # adjust if your GK is another index
        dx_line=6.0,                # try 4~10; smaller => more lines
        every_n=1,                 # speed-up: take 1/10 frames
    )

    with open("Formation Data/formation.json", "w") as f:
        json.dump(formation, f, indent=2)
    
    print(f"✓ Formation analysis complete: {len(formation)} frames processed")
    print(f"✓ Output saved to: Formation Data/formation.json")


def football_knn_formation_with_merge_singletons():
    import os
    os.makedirs("Formation Data", exist_ok=True)
    
    df_team = pd.read_csv("df_home_player.csv")

    formation = football_knn(
        df_team,
        mode="formation",
        gk_player=11,              # adjust if your GK is another index
        dx_line=6.0,                # try 4~10; smaller => more lines
        every_n=1,                 # speed-up: take 1/10 frames
        merge_singletons=True,
    )

    with open("Formation Data/formation_with_merge_singletons.json", "w") as f:
        json.dump(formation, f, indent=2)
    
    print(f"✓ Formation analysis (with merge singletons) complete: {len(formation)} frames processed")
    print(f"✓ Output saved to: Formation Data/formation_with_merge_singletons.json")


def football_knn_defense_lines():
    import os
    os.makedirs("Formation Data", exist_ok=True)
    
    df_team = pd.read_csv("df_home_player.csv")

    defense_lines = football_knn(
        df_team,
        mode="defense_lines",
        gk_player=11,              # adjust if your GK is another index
        dx_line=6.0,                # try 4~10; smaller => more lines
        dy_line=15.0,              # y-axis connectivity threshold
        every_n=1,                 # speed-up: take 1/10 frames
    )

    with open("Formation Data/defense_lines.json", "w") as f:
        json.dump(defense_lines, f, indent=2)
    
    print(f"✓ Defense lines analysis complete: {len(defense_lines)} frames processed")
    print(f"✓ Output saved to: Formation Data/defense_lines.json")

if __name__ == "__main__":
    football_knn_formation()
    #football_knn_formation_with_merge_singletons()
    #football_knn_defense_lines()