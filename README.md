# Football Formation Analysis

This project analyzes football (soccer) tracking data to identify team formations and defensive lines using a depth-based clustering algorithm (KNN approach).

## 📋 Table of Contents
- [Project Overview](#project-overview)
- [Features](#features)
- [Project Structure](#project-structure)
- [Installation](#installation)
- [Usage](#usage)
- [Visualization](#visualization)
- [Configuration](#configuration)
- [Output Format](#output-format)
- [Technical Details](#technical-details)
- [Troubleshooting](#troubleshooting)

## Project Overview

This codebase implements an automated formation detection system for football tracking data. It uses a depth-based clustering algorithm to identify defensive, midfield, and attacking lines, generating formation labels (e.g., 4-4-2, 4-3-3) and detailed statistics.

### Key Capabilities
- Automatic formation detection from tracking data
- Defensive line analysis with compactness metrics
- Halftime side-switching detection
- Interactive visualization on football pitch
- Processing 142,000+ frames in ~5 minutes

## Features

### 1. Data Preprocessing (`preprocessing.py`)
- Loads tracking data from NPZ files (home, away, ball)
- Converts to structured DataFrames with player coordinates
- Aligns player numbers between first and second half
- Handles player number mapping across halves
- Exports cleaned CSV files for analysis

### 2. Formation Detection (`football_knn.py`)

#### Formation Mode
- Identifies team formation structure (e.g., 4-4-2, 4-3-3, 2-3-5)
- Clusters players by depth (distance to defending goal)
- Uses x-axis (depth) and optional euclidean distance thresholds
- Automatically infers defending goal from goalkeeper position
- Handles halftime side-switching seamlessly

#### Defense Lines Mode
- Detects specific defensive lines
- Additional y-axis connectivity analysis
- Computes distance statistics:
  - X-axis distance (depth compactness)
  - Y-axis distance (width compactness)
  - Euclidean distance (overall compactness)
- Identifies compact vs stretched defensive structures

### 3. Visualization (`visualization.py` + `visualize_football_knn.py`)
- Renders formations on mplsoccer pitch
- Plots all player positions with jersey numbers
- Highlights goalkeeper in blue
- Connects players within formation lines
- Shows ball position
- Exports high-quality PNG images

## Visual Examples

### Formation Detection Mode (`2-2-3-2-1` and `4-3-3`)
![Formation 2-2-3-2-1 at Frame 10000](assets/formation_22321_frame10000.png)
![Formation 4-3-3 at Frame 1000](assets/formation_433_frame1000.png)

### Defense Lines Mode
![Defense Lines Detection at Frame 1000](assets/defense_lines_frame1000.png)

## Project Structure

```text
football-formation-knn/
├── README.md
├── requirements.txt
├── main.py                      # Complete pipeline runner
├── preprocessing.py             # Step 1: Load NPZ files & align halves
├── football_knn.py              # Step 2: Formation & defense line clustering
├── visualization.py             # Step 3: Pitch visualization utilities
├── visualize_football_knn.py    # CLI script to render a single frame
└── assets/                      # Sample formation & defense-line visualizations
```

> **Note:** Raw input tracking files (`Tracking Data/*.npz`), generated CSVs (`df_home_player.csv`, `df_away_player.csv`, `df_ball.csv`), and output JSONs (`Formation Data/*.json`) are excluded via `.gitignore`. Place your match `.npz` files (`home_1.npz`, `home_2.npz`, `away_1.npz`, `away_2.npz`, `ball_1.npz`, `ball_2.npz`) inside `Tracking Data/` before running `main.py`.

## Installation

### Prerequisites
- Python 3.9+
- pip package manager

### Step 1: Clone & Set up Virtual Environment

```bash
git clone https://github.com/Michae1457/football-formation-knn.git
cd football-formation-knn

# Create virtual environment
python3 -m venv venv

# Activate virtual environment
# On macOS/Linux:
source venv/bin/activate

# On Windows:
venv\Scripts\activate
```

### Step 2: Install Dependencies

```bash
# Install required packages
pip install -r requirements.txt
```

**Dependencies installed:**
- `numpy` - Numerical computations
- `pandas` - Data manipulation
- `matplotlib` - Plotting library
- `mplsoccer` - Football pitch visualization
- `cmasher` - Colormap utilities

### Step 3: Verify Installation

```bash
python3 -c "import numpy, pandas, matplotlib, mplsoccer; print('✓ All dependencies installed')"
```

## Usage

### Quick Start - Run Complete Pipeline

The easiest way to run the entire analysis:

```bash
# Make sure virtual environment is activated
source venv/bin/activate  # or venv\Scripts\activate on Windows

# Run the full pipeline
python3 main.py
```

**What this does:**
1. Preprocesses tracking data → generates CSV files
2. Runs formation analysis (3 modes) → generates JSON files
3. Displays summary statistics

**Expected runtime:** 5-10 minutes for full dataset (142,684 frames)

**Expected output:**
```
======================================================================
FOOTBALL FORMATION ANALYSIS PIPELINE
======================================================================

[Step 1/3] Preprocessing tracking data...
  ✓ df_home_player.csv: 142684 frames
  ✓ df_away_player.csv: 142684 frames
  ✓ df_ball.csv: 142684 frames

[Step 2/3] Running formation analysis...
  ✓ Formation analysis complete: 142684 frames processed
  ✓ Formation analysis (with merge singletons) complete: 142684 frames processed
  ✓ Defense lines analysis complete: 142684 frames processed

[Step 3/3] Summary Statistics
  📊 Formation Distribution (Top 5):
    2-3-5       :  5548 frames (  3.9%)
    2-4-4       :  4762 frames (  3.3%)
    4-3-3       :  3492 frames (  2.4%)
```

### Step-by-Step Usage

#### 1. Preprocess Data

```bash
python3 preprocessing.py
```

**Outputs:**
- `df_home_player.csv` - Home team tracking data (player1_x, player1_y, ..., ball_x, ball_y)
- `df_away_player.csv` - Away team tracking data
- `df_ball.csv` - Ball tracking data

#### 2. Run Formation Analysis

```bash
python3 football_knn.py
```

This runs three analysis modes:
- Standard formation detection
- Formation with singleton merging (cleaner formations)
- Defense lines with distance statistics

**Outputs:**
- `Formation Data/formation.json`
- `Formation Data/formation_with_merge_singletons.json`
- `Formation Data/defense_lines.json`

#### 3. Visualize Results

```bash
python3 visualize_football_knn.py [frame_number]
```

**Examples:**

```bash
# Visualize frame 1000 (default)
python3 visualize_football_knn.py

# Visualize frame 5000
python3 visualize_football_knn.py 5000

# Visualize frame 10000
python3 visualize_football_knn.py 10000
```

**Output:**
- `formation_frame_[number].png` - High-quality pitch visualization

**Sample output:**
```
Loading data for frame 5000...
Frame 5000 formation: 2-4-2-2
Lines: 4
  Line 1: 2 players - [4, 8]
  Line 2: 4 players - [5, 9, 6, 7]
  Line 3: 2 players - [1, 3]
  Line 4: 2 players - [2, 10]

Generating visualization...
✓ Visualization saved to: formation_frame_5000.png
```

## Visualization

### Using the Visualization Script

The `visualize_football_knn.py` script provides an easy way to explore formation analysis results:

```bash
# Basic usage
python3 visualize_football_knn.py [frame_number]
```

**Features:**
- Displays formation label (e.g., 4-4-2)
- Shows all player positions with jersey numbers
- Highlights goalkeeper in blue
- Connects players within formation lines
- Shows ball position
- Saves high-resolution PNG (150 DPI)

**Tips:**
- Try different frames to see formation changes
- Use frames during attacking phases (higher frame numbers)
- Use frames during defensive phases (lower frame numbers)
- Compare before/after key events

### Programmatic Visualization

You can also create custom visualizations in your own scripts:

```python
import pandas as pd
import json
import matplotlib.pyplot as plt
from visualization import visualize_knn

# Load data
df_team = pd.read_csv("df_home_player.csv")
with open("Formation Data/formation.json") as f:
    results = json.load(f)

# Visualize specific frame
frame_result = results[1000]
fig, ax = visualize_knn(df_team, frame_result, gk_player=11)

# Customize further
ax.set_title(f"Custom Title - Frame {frame_result['frame']}", fontsize=16)

# Save or show
plt.savefig("custom_formation.png", dpi=200)
plt.show()
```

### Batch Visualization

Create multiple visualizations at once:

```bash
# Visualize frames 1000, 5000, 10000, 20000
for frame in 1000 5000 10000 20000; do
    python3 visualize_football_knn.py $frame
done
```

## Configuration

### Algorithm Parameters

Edit the main functions in `football_knn.py` (lines 537-574) to adjust parameters:

```python
formation = football_knn(
    df_team,
    mode="formation",           # "formation" or "defense_lines"
    gk_player=11,               # Goalkeeper jersey number
    dx_line=6.0,                # Depth threshold (meters)
    dy_line=15.0,               # Y-axis threshold (defense_lines only)
    d_euclid=None,              # Optional euclidean distance constraint
    merge_singletons=False,     # Merge isolated players into lines
    smooth_window=5,            # Smoothing window (frames)
    every_n=1,                  # Process every n-th frame
    max_frames=None,            # Limit number of frames (for testing)
)
```

### Parameter Tuning Guide

| Parameter | Description | Effect | Recommended Range |
|-----------|-------------|--------|-------------------|
| `dx_line` | Depth threshold (meters) | Smaller → more lines detected (e.g., 2-3-2-3)<br>Larger → fewer lines (e.g., 4-4-2) | 4.0 - 10.0 |
| `dy_line` | Y-axis connectivity | Only for defense_lines mode<br>Splits lines by horizontal distance | 10.0 - 18.0 |
| `d_euclid` | Euclidean distance limit | Stricter clustering<br>Breaks up spread formations | 15.0 - 25.0 |
| `merge_singletons` | Clean up isolated players | True → cleaner formations<br>False → more granular | True/False |
| `smooth_window` | Position smoothing | Larger → smoother trajectories<br>Smaller → more responsive | 3 - 10 |
| `every_n` | Frame subsampling | Larger → faster processing<br>1 → all frames | 1 - 10 |

### Example Configurations

**Conservative (Fewer, Broader Lines):**
```python
formation = football_knn(
    df_team,
    dx_line=10.0,           # Larger depth threshold
    merge_singletons=True,  # Clean up isolated players
    d_euclid=25.0,          # Allow spread formations
)
```

**Aggressive (More, Narrower Lines):**
```python
formation = football_knn(
    df_team,
    dx_line=4.0,            # Smaller depth threshold
    merge_singletons=False, # Keep all clusters
    d_euclid=15.0,          # Strict euclidean limit
)
```

**Fast Testing (Quick Results):**
```python
formation = football_knn(
    df_team,
    every_n=10,             # Process every 10th frame
    max_frames=1000,        # Only first 1000 frames
    smooth_window=3,        # Less smoothing
)
```

## Output Format

### Formation JSON Structure

```json
[
  {
    "frame": 0,
    "defending_goal_x": 105.0,
    "formation": "2-4-4",
    "lines": [
      {
        "player_ids": [4, 8],
        "center": [71.33, 34.95],
        "depth_mean": 33.67,
        "spread_y": 13.41
      },
      {
        "player_ids": [5, 9, 6, 7],
        "center": [62.96, 33.61],
        "depth_mean": 42.08,
        "spread_y": 38.33
      },
      {
        "player_ids": [1, 3],
        "center": [52.45, 34.12],
        "depth_mean": 52.55,
        "spread_y": 28.40
      }
    ]
  }
]
```

**Field Descriptions:**
- `frame` - Frame number (0-indexed)
- `defending_goal_x` - X-coordinate of goal being defended (0 or 105)
- `formation` - Formation label (e.g., "4-4-2", "4-3-3")
- `lines` - Array of defensive/midfield/attacking lines (ordered defensive → attacking)
  - `player_ids` - Jersey numbers of players in this line
  - `center` - [x, y] median center of the line
  - `depth_mean` - Average distance from defending goal
  - `spread_y` - Y-axis spread (width) of the line

### Defense Lines JSON Structure

Includes additional distance statistics:

```json
{
  "frame": 0,
  "defending_goal_x": 105.0,
  "lines": [
    {
      "player_ids": [4, 5, 8],
      "center": [65.2, 34.0],
      "depth_mean": 39.8,
      "spread_y": 42.5,
      "x_dist_mean": 1.23,      // Avg x-axis distance between players
      "y_dist_mean": 4.30,      // Avg y-axis distance between players
      "euclid_dist_mean": 4.65  // Avg euclidean distance between players
    }
  ]
}
```

## Technical Details

### Coordinate System
- **X-axis:** 0 to 105 meters (pitch length)
- **Y-axis:** 0 to 68 meters (pitch width)
- **Origin:** Bottom-left corner of pitch
- **Units:** Meters

### Defending Goal Inference

The algorithm automatically determines which goal the team is defending:

1. Finds goalkeeper position (x-coordinate)
2. Calculates distance to both goals (x=0 and x=105)
3. Team defends the goal closer to goalkeeper
4. Recalculated every frame to handle halftime side-switching

**Example:**
- Goalkeeper at x=10 → Defending left goal (x=0)
- Goalkeeper at x=95 → Defending right goal (x=105)

### Formation Labeling

Lines are ordered from defensive to attacking based on depth:
- **First line** (smallest depth) = defensive line
- **Middle lines** = midfield
- **Last line** (largest depth) = attacking line

Formation label format: `"[def]-[mid]-[att]"` (e.g., "4-4-2")

### Clustering Algorithm

The depth-based clustering algorithm:

1. **Sort players by depth** (distance to defending goal)
2. **Initialize first line** with the deepest player
3. **For each remaining player:**
   - Calculate depth difference to current line center
   - Calculate euclidean distance to current line center (optional)
   - If within thresholds → add to current line
   - Otherwise → start new line
4. **Merge singleton lines** (optional)
5. **Split by y-connectivity** (defense_lines mode only)

### Data Smoothing

Position data is smoothed using rolling median/mean:
- Reduces noise from tracking errors
- Smooths player trajectories
- Makes formation detection more stable
- Default: 5-frame rolling median

## Related Projects

- [football-tracking-analysis](https://github.com/Michae1457/football-tracking-analysis) — Movement event detection, possession analysis, tactical heatmaps, and player dashboards
- [ucl-league-phase-simulation](https://github.com/Michae1457/ucl-league-phase-simulation) — UEFA Champions League Monte Carlo league-phase simulator
