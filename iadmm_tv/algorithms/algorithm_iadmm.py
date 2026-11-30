import numpy as np
from .algorithm_cg import cg_algorithm

## NOTES:
# In the TV image-denoising problem, s = 2 * n since D is stacked for both horizontal and vertical differences.  

def inexact_admm(image, c, alg_num, method, alpha, tau, beta, mu):
    H, W = np.shape(c)

    w1  = np.zeros_like(c)
    x_p = np.copy(c)
    y_p = np.zeros((2, H, W))
    l_d = np.zeros((2, H, W))

    while True:
        ## Step 1: Solve the x-subproblem

        # Code details are here ...

        ## Step 2: Solve the y-subproblem

        # Code details are here ...

        break 

    # n = np.shape(c)

    # while True: 
    #     # Step 1 - Computing x_p in subproblem 
    #     x_p, d = cg_algorithm(x_p, y_p, l_d, c, beta, tau, mu, alpha)

    #     # Step 2 - Check the x-subproblem condition