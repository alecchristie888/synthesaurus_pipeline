import numpy as np
from scipy.optimize import curve_fit
from scipy.stats import poisson
from typing import Dict, List, Optional, Tuple, Union, Any, TypedDict, Callable
import warnings
from scipy.integrate import simpson
import logging
import matplotlib.pyplot as plt

# draws heavily from "Stopping Methods for Technology-assisted Reviews Based on Point Processes" https://dl.acm.org/doi/10.1145/3631990

class FitResult(TypedDict):
    parameters: Dict[str, float]
    nrmse: float
    percentiles: Dict[int, Tuple[float, float, float]]
    total_relevant: float
    total_percentiles: Tuple[float, float]

def hyperbolic_rank_function(
    x: np.ndarray,
    a: float,
    b: float,
    c: float
) -> np.ndarray:
    """
    Hyperbolic rank function to model the occurrence of relevant documents.

    The function is defined as: λ(x) = a / (1 + bcx)^(1/b)
    Special cases:
    - When b ≈ 0: λ(x) = a * e^(-cx) (exponential function)
    - When b ≈ 1: λ(x) = a / (1 + cx) (harmonic function)

    Parameters:
    -----------
    x : np.ndarray
        Ranks of documents
    a : float
        Scale parameter (a > 0)
    b : float
        Shape parameter (0 ≤ b ≤ 1)
    c : float
        Decay parameter (c > 0)

    Returns:
    --------
    np.ndarray
        Rate values λ(x) for each value in x
    """
    # Ensure parameters are within valid ranges
    a = max(min(a, 1.0), 1e-10)  # Ensure a is positive
    c = max(c, 1e-10)  # Ensure c is positive
    b = max(0, min(b, 1.0))  # Constrain b between 0 and 1

    # Handle the b=0 case (exponential function)
    if np.abs(b) < 1e-8:  # Increased threshold for better stability
        return a * np.exp(-c * x)

    # Handle b=1 case (harmonic function)
    if np.abs(b - 1.0) < 1e-8:  # Specific handling for b≈1
        return a / (1.0 + c * x)

    # General case - ensure denominator is positive
    denominator = np.maximum(1.0 + b * c * x, 1e-10)  # Avoid negative or zero values
    return a / (denominator ** (1.0/b))

def calculate_lambda_integral(
    i: float,
    j: float,
    a: float,
    b: float,
    c: float
) -> float:
    """
    Calculate the integral of the rate function between ranks i and j.

    Parameters:
    -----------
    i : float
        Starting rank
    j : float
        Ending rank
    a : float
        Scale parameter
    b : float
        Shape parameter
    c : float
        Decay parameter

    Returns:
    --------
    float
        The integral Λ(i,j) = ∫ₑλ(x)dx from i to j
    """
    # Ensure parameters are within valid ranges
    a = max(a, 1e-10)
    c = max(c, 1e-10)
    b = max(0, min(b, 1.0))

    # Ensure i < j
    if i >= j:
        return 0.0

    # Handle the b=0 case (exponential function)
    if np.abs(b) < 1e-8:
        return (a/c) * (np.exp(-c*i) - np.exp(-c*j))

    # Handle the b=1 case (harmonic function)
    if np.abs(b - 1.0) < 1e-8:
        # Use log1p for better numerical stability when c*i or c*j is small
        return (a/c) * (np.log1p(c*j) - np.log1p(c*i))

    # General case - handle potential numerical issues
    try:
        # Standard formula otherwise
        factor = a / (c * (b - 1.0))
        term1 = (1.0 + b * c * j) ** (1.0 - 1.0/b)
        term2 = (1.0 + b * c * i) ** (1.0 - 1.0/b)
        return factor * (term1 - term2)

    except (OverflowError, ZeroDivisionError, FloatingPointError) as e:
        # Fall back to numerical integration for problematic cases
        warnings.warn(f"Error in analytical integration: {e}. Using numerical integration (Simpson's Rule).")

        # Fallback to numerical integration (Simpson's Rule)
        x = np.linspace(i, j, 1001) # Increased points to improve Simpson's rule accuracy
        y = hyperbolic_rank_function(x, a, b, c)
        return simpson(y, x) # Using Simpson's rule

def fit_inhomogeneous_poisson_process(
    data: np.ndarray,
    from_rank: int = 1,
    to_rank: Optional[int] = None,
    window_size: int = 100,
    nrmse_threshold: float = 0.1
) -> Optional[FitResult]:
    """
    Fit an inhomogeneous Poisson process with a hyperbolic rank function to model
    the occurrence of relevant documents in a ranked list.

    Parameters:
    -----------
    data : np.ndarray
        NumPy array of [rank:int, relevant:int] pairs where relevant is 0 or 1
    from_rank : int, optional (default=1)
        Starting rank for percentile calculation
    to_rank : int, optional (default=None)
        Ending rank for percentile calculation. If None, uses the maximum rank in data.
    window_size : int, optional (default=10)
        Size of sliding window for probability estimation
    nrmse_threshold : float, optional (default=0.1)
        Threshold for NRMSE to consider the fit acceptable

    Returns:
    --------
    Optional[FitResult]
        Dictionary containing:
        - 'parameters': Dict with fitted parameters a, b, c of the hyperbolic function
        - 'nrmse': Normalized Root Mean Squared Error as a goodness of fit measure
        - 'percentiles': Dict mapping each rank to its percentiles of expected
                         relevant documents remaining after that rank
        Returns None if fitting fails.
    """
    # Validate input data
    if data.shape[0] < 20:  # Need sufficient data for fitting
        warnings.warn("Insufficient data points for reliable fitting (< 20)")

    if data.shape[1] != 2:
        raise ValueError("Data must be a 2D array with columns [rank, relevant]")

    # Extract ranks and relevance status
    ranks = data[:, 0].astype(int)
    relevance = data[:, 1].astype(int)

    if not np.all((relevance == 0) | (relevance == 1)):
        raise ValueError("Relevance values must be binary (0 or 1)")

    if to_rank is None:
        to_rank = int(np.max(ranks))

    # Create sliding window to estimate probability of relevant document
    # Adjust window size based on data, with min and max constraints
    window_size: int = window_size

    # Ensure we have enough data points
    if len(ranks) <= window_size:
        window_size = max(len(ranks) // 3, window_size)

    # Vectorized sliding window probability calculation
    num_windows = len(ranks) - window_size + 1
    if num_windows > 0: # Check if there are valid windows
        window_relevance_matrix = np.lib.stride_tricks.sliding_window_view(relevance, window_size)
        window_ranks_matrix = np.lib.stride_tricks.sliding_window_view(ranks, window_size)
        avg_probs = np.mean(window_relevance_matrix, axis=1)
        # uses the midpoint of the ranks
        avg_ranks = (np.min(window_ranks_matrix, axis=1) + np.max(window_ranks_matrix, axis=1)) / 2
        rank_width = np.max(window_ranks_matrix, axis=1) - np.min(window_ranks_matrix, axis=1)
    else: # Handle case where no valid windows exist
        avg_probs: List[float] = [] # Empty lists if no valid windows
        avg_ranks: List[float] = []

    # Check if we have enough data points for fitting
    if len(avg_probs) < 5:
        logging.warning(f"Only {len(avg_probs)} data points for fitting, results may be unreliable")
        if len(avg_probs) < 3:
            return None

    logging.info(f"Fitting hyperbolic function to {len(avg_probs)} data points")
    # Check if we have enough data points after filtering
    if len(avg_probs) < 5:
        logging.warning(f"Only {len(avg_probs)} data points after filtering, results may be unreliable")
        return None

    if len(avg_probs) > 0:
        # Estimate initial 'a' parameter (starting rate)
        initial_a = avg_probs[0] if avg_probs[0] > 0 else 0.1

        # Estimate decay rate (c) from data if possible
        if len(avg_probs) > 5 and avg_probs[0] > avg_probs[-1] and avg_probs[0] > 0:
            # Rough estimate of exponential decay
            decay_ratio = avg_probs[-1] / avg_probs[0]
            rank_diff = avg_ranks[-1] - avg_ranks[0]
            if decay_ratio > 0 and rank_diff > 0:
                initial_c = -np.log(decay_ratio) / rank_diff
                initial_c = max(0.001, min(initial_c, 0.1))  # Keep within reasonable bounds
            else:
                initial_c = 0.01
        else:
            initial_c = 0.01

        # Initial guess for 'b' - try middle of range
        initial_b = 0.5
    else:
        # Fallback default guesses
        initial_a, initial_b, initial_c = 0.1, 0.5, 0.01

    # Initial parameter guesses
    p0: List[float] = [initial_a, initial_b, initial_c / 2.0]

    # Bounds for parameters (a > 0, 0 <= b <= 1, c > 0)
    # Add a small epsilon to upper bound of b to avoid numerical issues at exact boundaries
    bounds: Tuple[List[float], List[float]] = ([1e-10, 0, 1e-10], [1.0, 1.0, np.inf])

    try:
        # Convert to numpy arrays for curve_fit
        x_data = np.array(avg_ranks)
        y_data = np.array(avg_probs)

        # Apply constraints to y_data to ensure probabilities are valid
        y_data = np.clip(y_data, 0.0, 1.0)

        # Fit the hyperbolic function to the observed data
        with warnings.catch_warnings():
            popt, pcov = curve_fit(
                hyperbolic_rank_function,
                x_data,
                y_data,
                p0=p0,
                bounds=bounds,
                maxfev=20000,  # Increased max iterations
                method='trf'
            )

        a, b, c = popt

        # Calculate predicted values for NRMSE
        predicted_probs = hyperbolic_rank_function(x_data, a, b, c)

        # Calculate NRMSE
        y_obs = y_data
        y_pred = predicted_probs
        y_range = np.max(y_obs) - np.min(y_obs)

        # Handle case where all observed values are identical
        if y_range <= 1e-10:
            y_range = 1.0  # Use a default range to avoid division by zero

        nrmse = np.sqrt(np.mean((y_pred - y_obs) ** 2)) / y_range

        # If NRMSE is too high, warn but continue
        if nrmse > nrmse_threshold:
            logging.warning(f"High NRMSE: {nrmse:.4f} (threshold: {nrmse_threshold}), fit may be poor")

        # Calculate percentiles for ranks
        percentiles: Dict[int, Dict[str, float]] = {}

        ranks_percentile = np.arange(from_rank, to_rank + 1, 512) # Ranks for percentile calculation
        lambda_values_percentile = np.vectorize(calculate_lambda_integral, excluded=['a', 'b', 'c'])(ranks_percentile, to_rank, a=a, b=b, c=c) # Vectorized lambda calculation

        # Handle potential numerical issues - Vectorized clipping
        lambda_values_percentile = np.clip(lambda_values_percentile, 0.0, 1000.0)

        percentile_95_values = poisson.ppf(0.95, lambda_values_percentile) # Vectorized 95th percentile
        percentile_05_values = poisson.ppf(0.05, lambda_values_percentile) # Vectorized 5th percentile

        total_relevant = calculate_lambda_integral(0, to_rank + 1, a=a, b=b, c=c) # Total relevant documents
        total_percentiles = (poisson.ppf(0.05, total_relevant), poisson.ppf(0.95, total_relevant)) # Total percent

        for rank_idx, rank in enumerate(ranks_percentile): # Iterate through ranks and pre-calculated percentiles
            percentiles[rank] = (
                float(percentile_05_values[rank_idx]),
                float(percentile_95_values[rank_idx]),
                float(lambda_values_percentile[rank_idx])
            )

        plt.figure(figsize=(10, 6))
        plt.scatter(avg_ranks, avg_probs, label='Observed Probabilities (Sliding Window)', s=20) # Scatter plot of observed probabilities
        rank_range_plot = np.linspace(min(avg_ranks), to_rank, 500) # Ranks for plotting fitted function
        plt.plot(rank_range_plot, hyperbolic_rank_function(rank_range_plot, a, b, c), color='red', label='Fitted Hyperbolic Rate Function') # Plot fitted function
        plt.xlabel('Rank')
        plt.ylabel('Probability of Relevance')
        plt.title(f'Observed Relevance vs. Fitted Hyperbolic Function')
        plt.legend()
        plt.grid(True)
        plt.savefig(f'tmp/relevance_curve.png') # Save plot to tmp/relevance_curve.png
        plt.close()            

        result: FitResult = {
            'parameters': {'a': float(a), 'b': float(b), 'c': float(c)},
            'nrmse': float(nrmse),
            'percentiles': percentiles,
            'total_relevant': total_relevant,
            'total_percentiles': total_percentiles
        }

        return result

    except (RuntimeError, ValueError, OverflowError) as e:
        warnings.warn(f"Error in curve fitting: {e}")
        return None