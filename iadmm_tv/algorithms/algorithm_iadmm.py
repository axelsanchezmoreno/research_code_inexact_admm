import numpy as np
from algorithms.cg_alg import cg_algorithm
from supplements import supp_functions

## NOTES:
## In the TV image-denoising problem, s = 2 * n since D is stacked for both horizontal and vertical differences.  

def inexact_admm(image, c, alg_num, method, alpha, tau, beta, mu, eta, sigma, stop_cond):
    H, W = np.shape(c)

    w1  = np.zeros_like(c)
    x_p = np.copy(c)
    y_p = np.zeros((2, H, W))
    y_prev = np.zeros((2, H, W))
    l_d = np.zeros((2, H, W))
    while True:

        ## Step 1: Solve the x-subproblem - CG algorithm
        x_p = cg_algorithm(x_p, y_p, l_d, w1, c, beta, tau, mu, alpha, sigma, stop_cond)

        ## Step 2: Solve the y-subproblem - Shrinkage operator 
        ## Task: Look at the implementation for computing y_p (0 and 1) in the matlab file. 

        Dx1_p, Dx2_p = supp_functions.grad_forward(x_p)
        
        y_p[0] = np.sign(Dx1_p - l_d[0] / beta) * np.maximum(np.abs(Dx1_p - l_d[0] / beta) - 1/beta, 0)
        y_p[1] = np.sign(Dx2_p - l_d[1] / beta) * np.maximum(np.abs(Dx2_p - l_d[1] / beta) - 1/beta, 0)

        r1 = Dx1_p - y_p[0]
        r2 = Dx2_p - y_p[1]

        l_d[0] = l_d[0] - tau * beta * r1
        l_d[1] = l_d[1] - tau * beta * r2

        ## Check stopping condition 
        t1_num = np.sqrt(np.sum(r1**2) + np.sum(r2**2))

        t1_t1_den = np.sqrt(np.sum(Dx1_p**2) + np.sum(Dx2_p**2))
        t1_t2_den = np.sqrt(np.sum(y_p[0]**2) + np.sum(y_p[1]**2))
        t1_den = max(t1_t1_den, t1_t2_den, 1)

        D1_y = y_p[0] - y_prev[0]
        D2_y = y_p[1] - y_prev[1]
        DT_dy = supp_functions.div_forward(D1_y, D2_y)
        t2_num = beta * np.sqrt(np.sum(DT_dy**2))

        DT_dl = supp_functions.div_forward(l_d[0], l_d[1])
        t2_den = max(np.sqrt(np.sum(DT_dl**2)), 1)

        error = max(t1_num/t1_den, t2_num/t2_den)
        print(f"Error: {error}")

        if error < eta: 
            return x_p

        ## Step 3: Computing the vectors d and w1.
        d = supp_functions.grad_f(x_p, c, mu) - supp_functions.div_forward(
            l_d[0] - beta * r1,
            l_d[1] - beta * r2
        )
        w1 = w1 - beta * d

        y_prev[0] = np.copy(y_p[0])
        y_prev[1] = np.copy(y_p[1])
