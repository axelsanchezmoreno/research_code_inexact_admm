from main_data import data
from algorithms.algorithm_iadmm import inexact_admm
import numpy as np
import sys

## Comments:
## This code implements the total variation (TV) edition of inexact ADMM with 
## relative error criterion algorithm. The main loop is performing the minimization problem. 
## Author(s): Jiaxin Xie

def main():
    if (len(sys.argv) != 4
        or sys.argv[1] not in ("1", "2")
        or sys.argv[2] not in ("cg", "chol")):
        print(f"Usage: python3 {sys.argv[0]} 1|2 cg|chol image_name")
        sys.exit(1)

    ## Specifying which algorithm to use (partial or full inexact ADMM)
    algorithm_number = int(sys.argv[1])

    ## Specify how we solve the x-subproblem ('cg' or 'chol')
    method_def = sys.argv[2]

    ## Name of the image to read
    image_name = sys.argv[3]

    # ## Parameters
    # mu = 0.05;
    # beta = 20;
    # eta = 1e-2;

    # alpha = 0.4;
    # gamma = 1 - alpha;
    # zeta = (2*gamma - 1 + sqrt(4*gamma^2 + 1)) / (2*gamma);
    # tau = zeta;

    mu = 0.05
    beta = 20
    alpha = 1.0
    tau = 1.468
    if algorithm_number == 1:       ## Reinitialize alpha and tau if we're working with algorithm #1 (partial inexact ADMM)
        alpha = 0.4 
        gamma = 1.0 - alpha
        zeta = (2.0 * gamma - 1.0 + np.sqrt(4.0 * gamma**2.0 + 1.0)) / (2.0 * gamma)
        is_frac = np.floor(1000 * zeta) / 1000 % 1 != 0
        if is_frac: tau = np.floor(1000 * zeta) / 1000
        else: tau = (np.floor(1000 * zeta) - 1) / 1000

    image, c = data(image_name)

    inexact_admm(
        image, c,
        algorithm_number, method_def, alpha, tau, beta, mu, 0.99
    )

if __name__ == '__main__':
	main()