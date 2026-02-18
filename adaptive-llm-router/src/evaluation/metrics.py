import time
from typing import List, Any
import numpy as np

def calculate_accuracy(predictions: List[str], ground_truth: List[str]) -> float:
    """
    Computes the accuracy of model predictions against ground truth.
    """
    correct = sum([1 for p, g in zip(predictions, ground_truth) if p.strip() == g.strip()])
    return correct / len(predictions) if predictions else 0.0

def measure_latency(func, *args, **kwargs) -> float:
    """
    Measures the execution time of a function in milliseconds.
    """
    start_time = time.time()
    result = func(*args, **kwargs)
    end_time = time.time()
    latency_ms = (end_time - start_time) * 1000
    return result, latency_ms

def calculate_cost(tokens_generated: int, model_type: str) -> float:
    """
    Estimates the cost based on token count and model type.

    TODO: update pricing per 1k tokens based on actual provider.
    """
    # Example pricing (placeholder)
    pricing = {
        "small": 0.0001, # per 1k tokens
        "large": 0.0005  # per 1k tokens
    }

    return (tokens_generated / 1000) * pricing.get(model_type, 0.0)
