import numpy as np
from supplements import supp_functions

def matrix_A(z, mu, beta):
    return z + mu * beta * supp_functions.lap_forward(z) 
    # return z + mu * beta * (D1^T(D1x) + D2^T(D2x)) where lap_forwad(z) computes (D1^T(D1z) + D2^T(D2z)) for a given point z. 

def cg_algorithm(x_p, y_p, l_d, w1, c, beta, tau, mu, alpha, sigma, stop_cond):
    x = x_p.copy()

    b_vec = c + mu * supp_functions.div_forward(l_d[0] + beta * y_p[0], l_d[1] + beta * y_p[1])
    r_curr = b_vec - matrix_A(x, mu, beta)
    r_prev = r_curr.copy()
    p = r_curr.copy()

    while True:
        Ap = matrix_A(p, mu, beta)
        denominator = float(np.sum(p * Ap))

        r_prev_inner = float(np.vdot(r_prev, r_prev))
        step = r_prev_inner / denominator
        x = x + step * p

        r_curr = r_curr - step * Ap
        r_curr_inner = float(np.vdot(r_curr, r_curr))

        [D1x, D2x] = supp_functions.grad_forward(x)
        res1 = D1x - y_p[0]
        res2 = D2x - y_p[1]
        d = supp_functions.grad_f(x, c, mu) - supp_functions.div_forward(l_d[0] - beta * res1, l_d[1] - beta * res2)

        if stop_cond == 'grad' and np.sqrt(r_curr_inner) <= float(tau): break
        elif stop_cond == 'rel':
            left = (2 / beta) * abs(np.sum((w1 - x) * d)) + np.linalg.norm(d, 'fro') ** 2
            right = sigma * alpha * (np.linalg.norm(res1, 'fro') ** 2 + np.linalg.norm(res2, 'fro') ** 2)
            if left <= right: break
        else: raise ValueError("Error: stop_cond must be either 'rel' or 'grad' on stopping the CG algorithm.")

        p = r_curr + (r_curr_inner / r_prev_inner) * p
        r_prev = r_curr.copy()

    return x
