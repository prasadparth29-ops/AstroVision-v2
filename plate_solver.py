import cv2
import numpy as np
import matplotlib.pyplot as plt
from scipy import ndimage
from scipy.spatial import KDTree
from itertools import combinations
import pandas as pd
from collections import Counter

NEIGHBOURS=8

#
def adaptive_thresholding(input):
    thresh=cv2.adaptiveThreshold(input,255,cv2.ADAPTIVE_THRESH_GAUSSIAN_C,cv2.THRESH_BINARY,51,-3)
    return thresh

#
def LoG(input_image, sigma):
    log=ndimage.gaussian_laplace(input_image, sigma=sigma)
    return log

#
def find_blobs(image):
    image_gray = cv2.cvtColor(image, cv2.COLOR_BGR2GRAY)
    log_img = LoG(image_gray.astype(np.float32) / 255.0, sigma=2.0)
    log_img = -log_img
    log_norm = cv2.normalize(log_img, None, 0, 255, cv2.NORM_MINMAX).astype(np.uint8)
    stars = adaptive_thresholding(log_norm)
    kernel = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (3, 3))
    binary = cv2.morphologyEx(stars, cv2.MORPH_OPEN, kernel)
    binary = cv2.morphologyEx(binary, cv2.MORPH_CLOSE, kernel)
    num_labels, labels, stats, centroids = cv2.connectedComponentsWithStats(binary)
    features_list = []
    coords_list = []
    for i in range(1, num_labels):
        area = stats[i, cv2.CC_STAT_AREA]
        if 5 <= area <200:
            x = stats[i, cv2.CC_STAT_LEFT]
            y = stats[i, cv2.CC_STAT_TOP]
            h = stats[i, cv2.CC_STAT_HEIGHT]
            w = stats[i, cv2.CC_STAT_WIDTH]
            compactness = area / (h * w)
            inside = labels[y:y+h, x:x+w] == i #inside the blob's box only!
            mean_intensity = image_gray[y:y+h, x:x+w][inside].mean()
            features_list.append([area, compactness, mean_intensity])
            coords_list.append(centroids[i])
    features_arr = np.array(features_list, dtype=np.float32)
    coords_arr = np.array(coords_list, dtype=np.float32)
    return features_arr, coords_arr

#
def get_quad_hash(quad_pts):
    dist_matrix = np.linalg.norm(quad_pts[:, None] - quad_pts, axis=2)
    i, j = np.unravel_index(np.argmax(dist_matrix), dist_matrix.shape)
    o1, o2 = [k for k in range(4) if k not in (i, j)]
    C, D = quad_pts[o1], quad_pts[o2]
    def transform(P, A, B):
        vec_AB = B - A
        L2 = np.dot(vec_AB, vec_AB)
        vec_AP = P - A
        x = np.dot(vec_AP, vec_AB) / L2
        y = np.dot(vec_AP, np.array([-vec_AB[1], vec_AB[0]])) / L2
        return x, y
    a, b = i, j
    xc, yc = transform(C, quad_pts[a], quad_pts[b])
    xd, yd = transform(D, quad_pts[a], quad_pts[b])
    if xc + xd > 1:
        a, b = b, a
        xc, yc = transform(C, quad_pts[a], quad_pts[b])
        xd, yd = transform(D, quad_pts[a], quad_pts[b])
    c, d = o1, o2
    if xc > xd:
        xc, xd = xd, xc
        yc, yd = yd, yc
        c, d = d, c
    return (xc, yc, xd, yd), [a, b, c, d]

#
def sky_centre(ra_d, dec_d):
    ra, dec = np.radians(ra_d), np.radians(dec_d)
    v = np.array([np.median(np.cos(dec)*np.cos(ra)), np.median(np.cos(dec)*np.sin(ra)), np.median(np.sin(dec))])
    return np.degrees(np.arctan2(v[1], v[0])) % 360, np.degrees(np.arcsin(v[2]/np.linalg.norm(v)))

#
def sky_to_plane(ra_d, dec_d, ra0, dec0):#flat surface as a camera sees from the gnomonic sphere
    ra, dec = np.radians(np.atleast_1d(ra_d)), np.radians(np.atleast_1d(dec_d))
    a0, d0 = np.radians(ra0), np.radians(dec0)
    cosc = np.sin(d0)*np.sin(dec) + np.cos(d0)*np.cos(dec)*np.cos(ra-a0)
    x = np.cos(dec)*np.sin(ra-a0) / cosc
    y = (np.cos(d0)*np.sin(dec) - np.sin(d0)*np.cos(dec)*np.cos(ra-a0)) / cosc
    pts = np.degrees(np.column_stack((x, y)))
    pts[cosc <= 0.01] = np.nan
    return pts

#
def build_index(mag=3.5):
    catalog=pd.read_csv("hygdata_v41.csv")
    catalog=catalog[catalog['id']!=0] # id 0==sun
    bright_stars=catalog[catalog['mag']<mag].copy().reset_index(drop=True)
    catalog_ra_d=bright_stars['ra'].values*15.0
    catalog_dec=bright_stars['dec'].values
    ra, dec = np.radians(catalog_ra_d), np.radians(catalog_dec)
    catalog_xyz=np.column_stack((np.cos(dec)*np.cos(ra), np.cos(dec)*np.sin(ra), np.sin(dec)))
    print(f'generated {len(catalog_xyz)} stars')
    #
    cat_tree = KDTree(catalog_xyz)
    catalog_quad={}
    for i, point in enumerate(catalog_xyz):
        distances, indices= cat_tree.query(point, k=NEIGHBOURS)
        for combo in combinations(indices, 4):
            ras, decs = catalog_ra_d[list(combo)], catalog_dec[list(combo)]
            ra0, dec0 = sky_centre(ras, decs)
            pts = sky_to_plane(ras, decs, ra0, dec0)#hash the quad on the tangent plane
            q_hash, order = get_quad_hash(pts)
            catalog_quad[tuple(q_hash)] = tuple(combo[k] for k in order)   #stars stored in A,B,C,D order
    catalog_hashes=np.array(list(catalog_quad.keys()))
    catalog_indices=list(catalog_quad.values())
    #
    coords_lookup = catalog.set_index('hr')[['ra', 'dec']]
    const_lines = pd.read_csv("ConstellationLines.csv")
    const_lines.columns = const_lines.columns.str.strip()
    index = {"ra_d": catalog_ra_d, "dec": catalog_dec, "hash_tree": KDTree(catalog_hashes),
            "indices": catalog_indices, "coords_lookup": coords_lookup, "const_lines": const_lines}
    return index

#
def match_stars(stars, blobs, image_shape, index, min_stars=6, verbose=False):
    tree = KDTree(stars)
    quad_hashes = []
    for i, point in enumerate(stars):
        distances, indices = tree.query(point, k=NEIGHBOURS)
        for combo in combinations(indices, 4):
            pts = stars[list(combo)]
            q_hash, order=get_quad_hash(pts)
            if np.all(np.isfinite(q_hash)):
                quad_hashes.append({"indices": tuple(combo[k] for k in order), "hash": q_hash})
    #
    matches={}
    unique=[]
    tolerence=0.02
    for img in quad_hashes:
        img_h = np.array(img['hash'])
        distance, i=index["hash_tree"].query(img_h, k=1)
        if distance<tolerence:
            for k in range(4):
                img_idx=img['indices'][k]
                cat_idx=index["indices"][i][k]
                unique.append((img_idx, cat_idx))
    counts0=Counter(unique)
    counts=sorted(counts0.items(), key=lambda x: x[1], reverse=True)
    used_img=set()
    used_cat=set()
    for(img_idx, cat_idx), number in counts:
        if img_idx not in used_img:
            if cat_idx not in used_cat:
                matches[img_idx]=cat_idx
                used_img.add(img_idx)
                used_cat.add(cat_idx)
    if verbose:
        print('Total unique stars matched before checking the fit: ',len(matches))
    #
    if len(matches) < 4:
        return None
    img_points = np.array([stars[k] for k in matches.keys()])
    cat_ra = index["ra_d"][list(matches.values())]
    cat_dec = index["dec"][list(matches.values())]
    ra0, dec0 = sky_centre(cat_ra, cat_dec)
    cat_plane = sky_to_plane(cat_ra, cat_dec, ra0, dec0)
    ok = ~np.isnan(cat_plane[:, 0])
    if ok.sum() < 4:
        return None
    src_pts = np.array(cat_plane[ok], dtype='float32')
    dst_pts = np.array(img_points[ok], dtype='float32')
    H, masks = cv2.findHomography(src_pts, dst_pts, cv2.RANSAC, 5.0)
    if H is None:
        return None
    keep = masks.ravel() == 1
    if keep.sum() < min_stars:
        return None
    H, _ = cv2.findHomography(src_pts[keep], dst_pts[keep], 0)#final fit on the good ones
    if H is None:
        return None
    in_img_coords = dst_pts[keep]
    img_h, img_w = image_shape[:2]
    if cv2.contourArea(cv2.convexHull(in_img_coords)) < 0.02 * img_w * img_h:
        return None
    plane = sky_to_plane(index["ra_d"], index["dec"], ra0, dec0)
    seen = ~np.isnan(plane[:, 0])
    pred = cv2.perspectiveTransform(np.array(plane[seen], dtype='float32').reshape(-1, 1, 2), H).reshape(-1, 2)
    in_view = (pred[:, 0] > 0) & (pred[:, 0] < img_w) & (pred[:, 1] > 0) & (pred[:, 1] < img_h)
    pred = pred[in_view]
    if len(pred) == 0:
        return None
    close = max(4.0, 0.004 * np.hypot(img_w, img_h))
    hits = (KDTree(blobs).query(pred)[0] < close).sum()
    if verbose:
        print(f"verification: {hits} of {len(pred)} predicted stars have a blob")
    if hits < min_stars or hits < 0.5 * len(pred):
        return None
    if verbose:
        print(f"Found {len(in_img_coords)} consistent stars!")
    return in_img_coords, H, ra0, dec0

#
def solve(image, index, min_stars=6, verbose=False):
    features_arr, coords_arr = find_blobs(image)
    if len(coords_arr) < NEIGHBOURS:
        return None
    for percentile in (98, 96, 94, 92, 90, 88):
        brightness= np.percentile(features_arr[:, 2], percentile) #percentile
        stars = coords_arr[features_arr[:, 2] > brightness]
        if len(stars) < NEIGHBOURS:
            continue
        found = match_stars(stars, coords_arr, image.shape, index, min_stars, verbose)
        if found is not None:
            return found
    return None

#
def project_to_image(ra_h, dec_d, H, ra0, dec0):
    ra_deg = ra_h * 15.0
    plane = sky_to_plane(ra_deg, dec_d, ra0, dec0)
    if np.isnan(plane[0, 0]):
        return None
    point = np.array(plane, dtype='float32').reshape(-1, 1, 2)
    dst = cv2.perspectiveTransform(point, H)
    return dst[0][0]

#
def draw_lines(image, H, ra0, dec0, index):
    coords_lookup = index["coords_lookup"]
    const_lines = index["const_lines"]
    annotated_image = image.copy()
    img_h, img_w = annotated_image.shape[:2]
    big = max(1.0, max(img_h, img_w) / 800)
    inside = lambda p: (-0.2*img_w < p[0] < 1.2*img_w) and (-0.2*img_h < p[1] < 1.2*img_h)
    for row_no, row in const_lines.iterrows():
        abr = str(row['abr']).strip()
        num_stars = int(row['nr'])
        for i in range(1, num_stars):
            s1_key, s2_key = f's{i:02d}', f's{i+1:02d}'
            val1 = str(row[s1_key]).strip()
            val2 = str(row[s2_key]).strip()
            if val1 and val2 and val1 != 'nan' and val2 != 'nan':
                try:
                    hr1 = int(float(val1))
                    hr2 = int(float(val2))
                    if hr1 in coords_lookup.index:
                        if hr2 in coords_lookup.index:
                            star1 = coords_lookup.loc[hr1]
                            star2 = coords_lookup.loc[hr2]
                            p1 = project_to_image(star1['ra'], star1['dec'], H, ra0, dec0)
                            p2 = project_to_image(star2['ra'], star2['dec'], H, ra0, dec0)
                            if p1 is None or p2 is None:
                                continue
                            if max(np.abs(p1).max(), np.abs(p2).max()) > 1e6:
                                continue
                            if inside(p1) or inside(p2):
                                cv2.line(annotated_image, (int(p1[0]), int(p1[1])),
                                        (int(p2[0]), int(p2[1])), (255, 255, 255), max(1, round(big)), cv2.LINE_AA)
                                if i == 1 and inside(p1):
                                    cv2.putText(annotated_image, abr, (int(p1[0]), int(p1[1]-25*big)),
                                                cv2.FONT_HERSHEY_SIMPLEX, 0.7*big, (0, 0, 255), 2)
                except (ValueError, KeyError, OverflowError):
                    continue
    return annotated_image

#
if __name__ == "__main__":
    image = cv2.imread("test2.jpg")
    index = build_index()
    found = solve(image, index, verbose=True)
    if found is None:
        print("could not solve this picture")
    else:
        in_img_coords, H, ra0, dec0 = found
        plt.figure(figsize=(15, 10))
        plt.imshow(cv2.cvtColor(image, cv2.COLOR_BGR2RGB))
        plt.scatter(in_img_coords[:, 0], in_img_coords[:, 1],
                    s=100, edgecolors='lime', facecolors='none', linewidth=2, label='Inliers')
        plt.legend()
        annotated_image = draw_lines(image, H, ra0, dec0, index)
        plt.figure(figsize=(15, 10))
        plt.imshow(cv2.cvtColor(annotated_image, cv2.COLOR_BGR2RGB))
        plt.scatter(in_img_coords[:, 0], in_img_coords[:, 1],
                    s=100, edgecolors='lime', facecolors='none', linewidth=2, label='Inliers')
        plt.show()