import numpy as numpy

def normalize_features(x):
    min_val=x.min(axis=0)
    max_val=x.max(axis=0)
    return (x-min_val)/(max_val-min_val+1e-8)