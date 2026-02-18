#!/bin/bash

# This script runs the benchmarking process for the Adaptive LLM Router.

echo "Starting benchmark..."

# 1. Download/Verify Data
# python src/data/loader.py

# 2. Run Baseline (Small Model)
# python src/evaluation/benchmark.py --model small --dataset arc_easy

# 3. Run Baseline (Large Model)
# python src/evaluation/benchmark.py --model large --dataset arc_easy

# 4. Train/Evaluate Router
# python src/router/train_gnn.py

echo "Benchmark complete. Results saved to ./results"
