def resolution_sensitivity(resolution):
    """
    Sensitivity of quantum measurement
    depends on resolution granularity.
    """
    if resolution == "high":
        return 1.0
    elif resolution == "medium":
        return 1.0 # Was 0.5, but quantized values still span 0-1 range
    elif resolution == "low":
        return 1.0 # Was 0.1, CRITICAL FIX: Binary {0,1} sensitivity is 1.0
    else:
        raise ValueError("Unknown resolution level")
