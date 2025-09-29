import numpy as np
import cv2



def u_matrix_kernel_watershed_segmentation(image, obs_map, kernel_size=2, iterations=1, threshold=0.2):
    u_matrix_normalized = image.astype(np.uint8)

    # apply thresholding
    ret, thresh = cv2.threshold(u_matrix_normalized, 0, 255, cv2.THRESH_BINARY_INV + cv2.THRESH_OTSU)

    # Morphological Transformations
    kernel = np.ones((kernel_size, kernel_size), np.uint8)
    opening = cv2.morphologyEx(thresh, cv2.MORPH_OPEN, kernel, iterations=iterations)

    # determine background area
    sure_bg = cv2.dilate(opening, kernel, iterations=1)

    # find foreground region
    dist_transform = cv2.distanceTransform(opening, cv2.DIST_L2, 5)
    ret, sure_fg = cv2.threshold(dist_transform, threshold * dist_transform.max(), 255, 0)

    # find unknown region
    sure_fg = np.uint8(sure_fg)
    unknown = cv2.subtract(sure_bg, sure_fg)

    # marker labelling
    ret, markers = cv2.connectedComponents(sure_fg)

    # mark the unknown region with zero
    markers = markers + 1
    markers[unknown == 255] = 0

    # apply watershed algorithm
    color_image = cv2.cvtColor(u_matrix_normalized, cv2.COLOR_GRAY2BGR)
    cv2.watershed(color_image, markers)

    segmented_regions = [np.argwhere(markers == group) for group in np.unique(markers) if group != 1 and group != -1]

    valid_regions = []

    for region in segmented_regions:
        star_in_group = np.any(np.all(obs_map[:, None, :] == np.array(region), axis=2), axis=1)
        if np.sum(star_in_group) >= 50:
            valid_regions.append(region)

    return valid_regions

