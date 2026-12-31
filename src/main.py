#!/usr/bin/env python3
"""
Main entry point for the Hybrid GA + NN Traffic Signal Optimization Framework.

This script runs the complete pipeline:
1. Generates synthetic traffic dataset
2. Trains neural network for traffic prediction
3. Uses GA with NN predictions to optimize signal timings
4. Reports optimal signal configuration
"""

import sys
import os

# Add parent directory to path
sys.path.insert(0, os.path.dirname(os.path.abspath(__file__)))

import tensorflow as tf

from hybrid_framework import HybridTrafficOptimizer

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))


def main():
    """Run the complete hybrid optimization framework."""
    
    # Path to dataset
    dataset_path = os.path.join(ROOT, "dataset", "traffic_dataset.csv")
    
    # Check if dataset exists, if not generate it
    if not os.path.exists(dataset_path):
        print("Dataset not found. Please run the dataset generator first.")
        print(f"Expected path: {dataset_path}")
        return
    
    # Same result on every run (seeds Python, NumPy and TensorFlow)
    tf.keras.utils.set_random_seed(42)
    
    # Initialize hybrid optimizer
    optimizer = HybridTrafficOptimizer(dataset_path)
    
    # Run the complete pipeline
    # Parameters:
    # - nn_epochs: Number of neural network training epochs (default: 20)
    # - ga_generations: Number of GA evolution generations (default: 50)
    results = optimizer.run_full_pipeline(nn_epochs=20, ga_generations=50)
    
    # Save results to file
    results_path = os.path.join(ROOT, "results", "optimization_results.txt")
    os.makedirs(os.path.dirname(results_path), exist_ok=True)
    optimizer.save_results(results_path)
    
    print("\n✅ Hybrid optimization complete!")


if __name__ == "__main__":
    main()
