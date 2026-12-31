#!/usr/bin/env python3
"""
Synthetic Traffic Dataset Generator

Generates realistic urban traffic data for signalized intersections.
Dataset includes temporal variations, vehicle arrival rates, and environmental metrics.
"""

from pathlib import Path

import numpy as np
import pandas as pd


def generate_traffic_dataset(time_steps=500, output_file="traffic_dataset.csv"):
    """Generate synthetic traffic dataset.
    
    Args:
        time_steps: Number of time intervals (seconds)
        output_file: Path to save the CSV file
        
    Returns:
        DataFrame: Generated traffic dataset
    """
    
    # Set random seed for reproducibility
    np.random.seed(42)
    
    print(f"Generating synthetic traffic dataset ({time_steps} time steps)...")
    
    # Generate base data
    data = pd.DataFrame({
        "time_step": np.arange(time_steps),
        "vehicle_count": np.random.poisson(lam=20, size=time_steps),
        "avg_speed": np.random.normal(loc=40, scale=10, size=time_steps),
        "queue_length": np.random.randint(5, 50, size=time_steps),
        "signal_phase": np.random.randint(1, 5, size=time_steps),
    })
    
    # Ensure speeds are within realistic bounds (5-80 km/h)
    data["avg_speed"] = data["avg_speed"].clip(5, 80)
    
    # Calculate environmental metrics
    data["fuel_consumption"] = data["vehicle_count"] * np.random.uniform(0.8, 1.2, size=time_steps)
    data["co2_emission"] = data["fuel_consumption"] * 2.31  # Standard conversion factor
    
    # Save to CSV
    data.to_csv(output_file, index=False)
    
    print(f"\n✅ Dataset generated successfully!")
    print(f"   Output file: {output_file}")
    print(f"   Total records: {len(data)}")
    print(f"\nDataset Statistics:")
    print(data.describe())
    print(f"\nFirst 5 rows:")
    print(data.head())
    
    return data


if __name__ == "__main__":
    # Save next to this file, so it works from any folder.
    generate_traffic_dataset(output_file=Path(__file__).resolve().parent / "traffic_dataset.csv")
