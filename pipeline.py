import cv2
import numpy as np
import matplotlib.pyplot as plt

# ===============================
# LOAD IMAGES
# ===============================

img_under = cv2.imread("underexposed.jpeg",0)
img_over = cv2.imread("overexposed.jpeg",0)
img_uneven = cv2.imread("uneven.jpeg",0)


# ===============================
# POINT PROCESSING
# ===============================

def negative_transform(image):
    return 255 - image


def log_transform(image):

    c = 255 / np.log(1 + np.max(image))
    log_image = c * np.log(1 + image)

    return np.array(log_image, dtype=np.uint8)


def gamma_transform(image, gamma):

    normalized = image / 255.0
    gamma_corrected = np.power(normalized, gamma)

    return np.uint8(gamma_corrected * 255)


# ===============================
# HISTOGRAM ENHANCEMENT
# ===============================

def contrast_stretching(image):

    r_min = np.min(image)
    r_max = np.max(image)

    stretched = (image - r_min) * (255 / (r_max - r_min))

    return stretched.astype(np.uint8)


def histogram_equalization(image):

    return cv2.equalizeHist(image)


def clahe_enhancement(image):

    clahe = cv2.createCLAHE(
        clipLimit=2.0,
        tileGridSize=(8,8)
    )

    return clahe.apply(image)


# ===============================
# VISUALIZATION
# ===============================

def show_all_results(image, title):

    negative = negative_transform(image)
    log_img = log_transform(image)

    gamma05 = gamma_transform(image,0.5)
    gamma15 = gamma_transform(image,1.5)
    gamma25 = gamma_transform(image,2.5)

    stretch = contrast_stretching(image)
    equal = histogram_equalization(image)
    clahe = clahe_enhancement(image)

    images = [
        image, negative, log_img,
        gamma05, gamma15, gamma25,
        stretch, equal, clahe
    ]

    titles = [
        "Original", "Negative", "Log",
        "Gamma 0.5", "Gamma 1.5", "Gamma 2.5",
        "Stretching", "Equalization", "CLAHE"
    ]

    plt.figure(figsize=(14,16))
    plt.suptitle(title, fontsize=16)

    for i in range(9):

        # gambar
        plt.subplot(9,2,2*i+1)
        plt.imshow(images[i], cmap='gray')
        plt.title(titles[i])
        plt.axis('off')

        # histogram
        plt.subplot(9,2,2*i+2)
        plt.hist(images[i].ravel(),256,[0,256])
        plt.title("Histogram")

    plt.tight_layout()
    plt.show()


# ===============================
# RUN PIPELINE
# ===============================

show_all_results(img_under,"Underexposed Enhancement")
show_all_results(img_over,"Overexposed Enhancement")
show_all_results(img_uneven,"Uneven Illumination Enhancement")