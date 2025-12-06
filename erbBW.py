import numpy as np

def erbBW(fc):
    """
    Calculates the Equivalent Rectangular Bandwidth (ERB) for a given center frequency.
    
    Args:
        fc: Center frequency in Hz (scalar or array).
        
    Returns:
        ERB bandwidth in Hz.
    """
    return 24.7 * (0.00437 * fc + 1)
