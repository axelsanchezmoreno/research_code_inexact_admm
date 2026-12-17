from PIL import Image
import numpy as np

def data(image_name):

    ## Reading in image
    image_path = f"images/{image_name}.png"

    with Image.open(image_path) as image_file:
        image = np.asarray(image_file.convert("L"), dtype=float) / 255.0

    m, n = image.shape
    print(f"Image shape: {image.shape}")

    ## Adding Gaussian noise to obtain degraded image c
    delta = 0.01
    noise = np.random.normal(
        loc=0,
        scale=np.sqrt(delta),
        size=image.shape
    )

    ## Generating img_noise (or c), the 'noisy' version of stretched image (x_true)
    img_noise = image + noise                  

    return image, img_noise
