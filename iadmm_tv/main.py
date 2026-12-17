from main_data import data
from algorithms.algorithm_iadmm import inexact_admm
import numpy as np
import sys
import matplotlib.pyplot as plt

## Comments:
## This code implements the total variation (TV) edition of inexact ADMM with 
## relative error criterion algorithm. The main loop is performing the minimization problem. 
## Author(s): Jiaxin Xie

def main():
    if (len(sys.argv) != 5
        or sys.argv[1] not in ("1", "2")
        or sys.argv[2] not in ("cg", "chol")
        or sys.argv[4] not in ("rel", "grad")):
        print(f"Usage: python3 {sys.argv[0]} 1|2 cg|chol image_name rel/grad")
        sys.exit(1)

    ## Specifying which algorithm to use (partial or full inexact ADMM)
    algorithm_number = int(sys.argv[1])

    ## Specify how we solve the x-subproblem ('cg' or 'chol')
    method_def = sys.argv[2]

    ## Name of the image to read
    image_name = sys.argv[3]

    ## Stopping condition
    stop_cond = sys.argv[4]

    # ## Parameters
    # mu = 0.05;
    # beta = 20;
    # eta = 1e-2;

    # alpha = 0.4;
    # gamma = 1 - alpha;
    # zeta = (2*gamma - 1 + sqrt(4*gamma^2 + 1)) / (2*gamma);
    # tau = zeta;

    mu = 0.125
    beta = 50
    alpha = 0.4
    tau = 1.468
    eta = 1e-5
    if algorithm_number == 1:       ## Reinitialize alpha and tau if we're working with algorithm #1 (partial inexact ADMM)
        alpha = 0.4 
        gamma = 1.0 - alpha
        zeta = (2.0 * gamma - 1.0 + np.sqrt(4.0 * gamma**2.0 + 1.0)) / (2.0 * gamma)
        is_frac = np.floor(1000 * zeta) / 1000 % 1 != 0
        if is_frac: tau = np.floor(1000 * zeta) / 1000
        else: tau = (np.floor(1000 * zeta) - 1) / 1000

    image, c = data(image_name)
    output = inexact_admm(
        image, c,
        algorithm_number, method_def, alpha, 
        tau, beta, mu, eta, 0.99, stop_cond
    )

    ## stop_cond == 'gradnorm' or stop_cond == 'relative'

    # Display the original, noisy, and resulting images
    plt.figure(figsize=(15, 5))

    # Original image
    plt.subplot(1, 3, 1)
    plt.title("Original Image")
    plt.imshow(image, cmap='gray')
    plt.axis('off')

    # Noisy image
    plt.subplot(1, 3, 2)
    plt.title("Noisy Image")
    plt.imshow(c, cmap='gray')
    plt.axis('off')

    # Output image
    plt.subplot(1, 3, 3)
    plt.title("Output Image")
    plt.imshow(output, cmap='gray')
    plt.axis('off')

    plt.show()

    ## Task: Create a table on the results on the image
    ## - Relative Error
    ## - PSNR 

if __name__ == '__main__':
	main()