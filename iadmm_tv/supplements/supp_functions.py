## Helper functions for the inexact ADMM denoising algorithm

import numpy as np

def grad_forward(x):
    D1x = np.roll(x, -1, axis=0) - x
    D2x = np.roll(x, -1, axis=1) - x

    return D1x, D2x ## Returns D1x, D2x as defined in Xie's paper

def div_forward(p1, p2):
    div1 = np.roll(p1, 1, axis=0) - p1
    div2 = np.roll(p2, 1, axis=1) - p2

    return div1 + div2

def lap_forward(x):
    D1x, D2x = grad_forward(x)

    return div_forward(D1x, D2x) ## return D1^T(D1x) + D2^T(D2x)

def grad_f(x, c, mu): return (x - c) / mu