"""
Main Pipeline Runner for Football Formation Analysis

This script runs the complete analysis pipeline:
1. Preprocessing: Load and align tracking data
2. Formation Detection: Run KNN clustering on team formations
3. Summary: Display key statistics

Usage:
    python main.py
"""

import os
import json
import pandas as pd
import numpy as np


def run_pipeline():
    """Run the complete football formation analysis pipeline."""
    
    print("=" * 70)
    print("FOOTBALL FORMATION ANALYSIS PIPELINE")
    print("=" * 70)
    print()
    
    # ===========================
    # Step 1: Preprocessing
    # ===========================
    print("[Step 1/3] Preprocessing tracking data...")
    print("-" * 70)
    
    try:
        import preprocessing
        print("✓ Preprocessing complete")
        print()
    except Exception as e:
        print(f"✗ Preprocessing failed: {e}")
        return
    
    # Verify CSV outputs
    required_files = ["df_home_player.csv", "df_away_player.csv", "df_ball.csv"]
    for f in required_files:
        if os.path.exists(f):
            df = pd.read_csv(f)
            print(f"  ✓ {f}: {len(df)} frames")
        else:
            print(f"  ✗ Missing: {f}")
            return
    
    print()
    
    # ===========================
    # Step 2: Formation Analysis
    # ===========================
    print("[Step 2/3] Running formation analysis...")
    print("-" * 70)
    
    try:
        from football_knn import (
            football_knn_formation,
            football_knn_formation_with_merge_singletons,
            football_knn_defense_lines
        )
        
        # Run all three analysis modes
        print("  → Running standard formation detection...")
        football_knn_formation()
        
        print("  → Running formation detection with singleton merging...")
        football_knn_formation_with_merge_singletons()
        
        print("  → Running defensive line analysis...")
        football_knn_defense_lines()
        
        print()
    except Exception as e:
        print(f"✗ Formation analysis failed: {e}")
        import traceback
        traceback.print_exc()
        return
    
    # ===========================
    # Step 3: Summary Statistics
    # ===========================
    print("[Step 3/3] Summary Statistics")
    print("-" * 70)
    
    try:
        # Load formation results
        with open("Formation Data/formation.json") as f:
            formation_results = json.load(f)
        
        # Analyze formations
        formations = [frame.get("formation", "") for frame in formation_results]
        unique_formations = pd.Series(formations).value_counts()
        
        print(f"\n📊 Formation Distribution (Top 5):")
        for formation, count in unique_formations.head(5).items():
            percentage = (count / len(formations)) * 100
            print(f"  {formation:12s}: {count:5d} frames ({percentage:5.1f}%)")
        
        # Analyze line statistics
        all_line_counts = []
        all_depths = []
        all_spreads = []
        
        for frame in formation_results:
            lines = frame.get("lines", [])
            all_line_counts.append(len(lines))
            
            for line in lines:
                all_depths.append(line.get("depth_mean", 0))
                all_spreads.append(line.get("spread_y", 0))
        
        print(f"\n📏 Line Statistics:")
        print(f"  Average lines per frame: {np.mean(all_line_counts):.2f}")
        print(f"  Average line depth:      {np.mean(all_depths):.2f} m")
        print(f"  Average line spread (y): {np.mean(all_spreads):.2f} m")
        
        # Check defense lines output
        if os.path.exists("Formation Data/defense_lines.json"):
            with open("Formation Data/defense_lines.json") as f:
                defense_results = json.load(f)
            
            # Analyze distance statistics
            x_dists, y_dists, euclid_dists = [], [], []
            for frame in defense_results:
                for line in frame.get("lines", []):
                    if "x_dist_mean" in line:
                        x_dists.append(line["x_dist_mean"])
                    if "y_dist_mean" in line:
                        y_dists.append(line["y_dist_mean"])
                    if "euclid_dist_mean" in line:
                        euclid_dists.append(line["euclid_dist_mean"])
            
            if x_dists:
                print(f"\n🛡️  Defense Line Compactness:")
                print(f"  Avg X-axis distance: {np.mean(x_dists):.2f} m")
                print(f"  Avg Y-axis distance: {np.mean(y_dists):.2f} m")
                print(f"  Avg Euclidean dist:  {np.mean(euclid_dists):.2f} m")
        
        print()
        print("=" * 70)
        print("✓ PIPELINE COMPLETE")
        print("=" * 70)
        print()
        print("📁 Output files:")
        print("  • Formation Data/formation.json")
        print("  • Formation Data/formation_with_merge_singletons.json")
        print("  • Formation Data/defense_lines.json")
        print()
        print("💡 Next steps:")
        print("  • Use visualization.py to plot formations")
        print("  • Adjust parameters in football_knn.py for different results")
        print("  • See README.md for detailed documentation")
        print()
        
    except Exception as e:
        print(f"✗ Summary failed: {e}")
        import traceback
        traceback.print_exc()


if __name__ == "__main__":
    # Change to script directory
    script_dir = os.path.dirname(os.path.abspath(__file__))
    os.chdir(script_dir)
    
    run_pipeline()
