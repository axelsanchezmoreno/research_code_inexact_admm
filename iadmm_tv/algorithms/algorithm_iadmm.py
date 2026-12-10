import numpy as np
from .cg_algorithm import cg_algorithm

## NOTES:
# In the TV image-denoising problem, s = 2 * n since D is stacked for both horizontal and vertical differences.  

################################################################################
##### Helper Functions #####
################################################################################

def grad_forward(x):
    d1 = np.roll(x, -1, axis=0) - x
    d2 = np.roll(x, -1, axis=1) - x

    return d1, d2

def div_forward(p1, p2):
    div1 = np.roll(p1, 1, axis=0) - p1
    div2 = np.roll(p2, 1, axis=1) - p2

    return div1 + div2

def lap_forward(x):
    d1, d2 = grad_forward(x)

    return div_forward(d1, d2)

def grad_f(x, c, mu): return (x - c) / mu

################################################################################

def inexact_admm(image, c, alg_num, method, alpha, tau, beta, mu, sigma):
    H, W = np.shape(c)

    w1  = np.zeros_like(c)
    x_p = np.copy(c)
    y_p = np.zeros((2, H, W))
    l_d = np.zeros((2, H, W))

    while True:
        ## Step 1: Solve the x-subproblem
        cg_algorithm(x_p, y_p, l_d, w1, c, beta, tau, mu, alpha, sigma)

        # Code details are here ...

        ## Step 2: Solve the y-subproblem

        # Code details are here ...

        break 

    # n = np.shape(c)

    # while True: 
    #     # Step 1 - Computing x_p in subproblem 
    #     x_p, d = cg_algorithm(x_p, y_p, l_d, c, beta, tau, mu, alpha)

    #     # Step 2 - Check the x-subproblem condition