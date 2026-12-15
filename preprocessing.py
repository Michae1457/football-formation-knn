"""
Tracking Data Analysis

- Each row of the array represents one frame in time (e.g., every 0.04 seconds if sampled at 25 Hz).
- Each column corresponds to a specific x- or y-coordinate of a player or the ball.
- Typical coordinate values:
    - X: horizontal distance along the pitch (e.g. 0 to 105 m)
    - Y: vertical distance across the pitch (e.g. 0 to 68 m)

| Column Index | Example Meaning                            |
| ------------ | ------------------------------------------ |
| 0            | Player 1 X position                        |
| 1            | Player 1 Y position                        |
| 2            | Player 2 X position                        |
| 3            | Player 2 Y position                        |
| …            | … (continues for all players) |

"""

import numpy as np
import pandas as pd
import os

# Load NPZ files from Tracking Data subdirectory
data_dir = 'Tracking Data'
home_1 = np.load(os.path.join(data_dir, 'home_1.npz'))
home_2 = np.load(os.path.join(data_dir, 'home_2.npz'))
away_1 = np.load(os.path.join(data_dir, 'away_1.npz'))
away_2 = np.load(os.path.join(data_dir, 'away_2.npz'))
ball_1 = np.load(os.path.join(data_dir, 'ball_1.npz'))
ball_2 = np.load(os.path.join(data_dir, 'ball_2.npz'))

df_home_player_1 = pd.DataFrame()
df_away_player_1 = pd.DataFrame()
df_home_player_2 = pd.DataFrame()
df_away_player_2 = pd.DataFrame()
df_ball_1 = pd.DataFrame()
df_ball_2 = pd.DataFrame()

n = 0
for i in range(11):
    df_home_player_1[f'player{i+1}_x'] = home_1['arr_0'][:, n]
    df_home_player_1[f'player{i+1}_y'] = home_1['arr_0'][:, n + 1]
    df_home_player_2[f'player{i+1}_x'] = home_2['arr_0'][:, n]
    df_home_player_2[f'player{i+1}_y'] = home_2['arr_0'][:, n + 1]
    df_away_player_1[f'player{i+1}_x'] = away_1['arr_0'][:, n]
    df_away_player_1[f'player{i+1}_y'] = away_1['arr_0'][:, n + 1]
    df_away_player_2[f'player{i+1}_x'] = away_2['arr_0'][:, n]
    df_away_player_2[f'player{i+1}_y'] = away_2['arr_0'][:, n + 1]
    n += 2

df_home_player_1['ball_x'] = ball_1['arr_0'][:, 0]
df_home_player_1['ball_y'] = ball_1['arr_0'][:, 1]
df_home_player_2['ball_x'] = ball_2['arr_0'][:, 0]
df_home_player_2['ball_y'] = ball_2['arr_0'][:, 1]
df_away_player_1['ball_x'] = ball_1['arr_0'][:, 0]
df_away_player_1['ball_y'] = ball_1['arr_0'][:, 1]
df_away_player_2['ball_x'] = ball_2['arr_0'][:, 0]
df_away_player_2['ball_y'] = ball_2['arr_0'][:, 1]

df_ball_1[f'ball_x'] = ball_1['arr_0'][:, 0]
df_ball_1[f'ball_y'] = ball_1['arr_0'][:, 1]
df_ball_2[f'ball_x'] = ball_2['arr_0'][:, 0]
df_ball_2[f'ball_y'] = ball_2['arr_0'][:, 1]


# Player number mapping: first half -> second half
# This mapping shows how player numbers change between halves
home_player_mapping = {
    # first half: second half
    "player1": "player11",
    "player2": "player3",
    "player3": "player2",
    "player4": "player6",
    "player5": "player10",
    "player6": "player7",
    "player7": "player8",
    "player8": "player4",
    "player9": "player5",
    "player10": "player9",
    "player11": "player1"
}

away_player_mapping = {
    "player1": "player11",
    "player2": "player9",
    "player3": "player3",
    "player4": "player10",
    "player5": "player2",
    "player6": "player8",
    "player7": "player1",
    "player8": "player5",
    "player9": "player7",
    "player10": "player6",
    "player11": "player4"
}

# Create reverse mappings (second half -> first half) to rename columns
# This will make second half player numbers match first half
home_reverse_mapping = {v: k for k, v in home_player_mapping.items()}
away_reverse_mapping = {v: k for k, v in away_player_mapping.items()}

# Function to rename player columns in a DataFrame
def align_player_numbers(df, reverse_mapping):
    """
    Rename player columns in second half DataFrame to match first half numbering.
    
    Parameters:
    - df: DataFrame with player columns (e.g., player1_x, player1_y)
    - reverse_mapping: dict mapping second half player numbers to first half
    
    Returns:
    - DataFrame with renamed columns
    """
    
    df_aligned = df.copy()
    rename_dict = {}
    
    for second_half_player, first_half_player in reverse_mapping.items():
        # Rename both x and y columns
        rename_dict[f'{second_half_player}_x'] = f'{first_half_player}_x'
        rename_dict[f'{second_half_player}_y'] = f'{first_half_player}_y'

    order = ['player1_x', 'player1_y', 'player2_x', 'player2_y', 'player3_x', 'player3_y', 'player4_x', 'player4_y', 'player5_x', 'player5_y', 'player6_x', 'player6_y', 'player7_x', 'player7_y', 'player8_x', 'player8_y', 'player9_x', 'player9_y', 'player10_x', 'player10_y', 'player11_x', 'player11_y', 'ball_x', 'ball_y']
    
    df_aligned.rename(columns=rename_dict, inplace=True)
    df_aligned = df_aligned[order]

    return df_aligned

# Apply alignment to second half data
df_home_player_2_aligned = align_player_numbers(df_home_player_2, home_reverse_mapping)
df_away_player_2_aligned = align_player_numbers(df_away_player_2, away_reverse_mapping)

# Concatenate first and second half data
df_home_player = pd.concat([df_home_player_1, df_home_player_2_aligned], ignore_index=True)
df_away_player = pd.concat([df_away_player_1, df_away_player_2_aligned], ignore_index=True)
df_ball = pd.concat([df_ball_1, df_ball_2], ignore_index=True)

# Verify halftime index
first_half_frames = len(df_home_player_1)
second_half_frames = len(df_home_player_2_aligned)
halftime_frame_index = first_half_frames  # This is where second half starts (0-indexed)

print(f"✓ Halftime index verification:")
print(f"  First half frames: {first_half_frames}")
print(f"  Second half frames: {second_half_frames}")
print(f"  Total frames: {len(df_home_player)}")

df_home_player.to_csv('df_home_player.csv', index=False)
df_away_player.to_csv('df_away_player.csv', index=False)
df_ball.to_csv('df_ball.csv', index=False)