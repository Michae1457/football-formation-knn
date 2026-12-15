"""
Visualize a sample formation

Usage:
    python3 visualize_football_knn.py [frame_number]
    
Example:
    python3 visualize_football_knn.py 1000
"""

import sys
import json
import os
import pandas as pd
import matplotlib.pyplot as plt
from visualization import visualize_knn


def main():
    # Get frame number from command line or use default
    frame_idx = int(sys.argv[1]) if len(sys.argv) > 1 else 1000
    
    print(f"Loading data for frame {frame_idx}...")
    
    # Load tracking data
    df_team = pd.read_csv("df_home_player.csv")
    
    # Load formation results
    with open("Formation Data/formation.json") as f:
        results = json.load(f)
    
    # Validate frame index
    if frame_idx >= len(results):
        print(f"Error: Frame {frame_idx} out of range (max: {len(results)-1})")
        return
    
    # Get specific frame result
    frame_result = results[frame_idx]
    
    print(f"Frame {frame_idx} formation: {frame_result['formation']}")
    print(f"Lines: {len(frame_result['lines'])}")
    for i, line in enumerate(frame_result['lines']):
        print(f"  Line {i+1}: {len(line['player_ids'])} players - {line['player_ids']}")
    
    # Visualize
    print("\nGenerating visualization...")
    fig, ax = visualize_knn(df_team, frame_result, gk_player=11)
    
    # Save figure
    output_file = f"formation_frame_{frame_idx}.png"
    plt.savefig(output_file, dpi=150, bbox_inches='tight')
    print(f"✓ Visualization saved to: {output_file}")
    
    # Optionally show (comment out if running headless)
    # plt.show()


if __name__ == "__main__":
    main()
