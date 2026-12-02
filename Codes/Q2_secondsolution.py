import os, json, math
import numpy as np
import cv2


IMAGE_PATH       = r"C:\Users\ali14\OneDrive\Desktop\Multimedia-HW3-Q2-pic-1.jpg"
OUT_DIR          = r"C:\Users\ali14\OneDrive\Desktop\Final_Out"
MIN_AREA_FRAC    = 0.0001

# Stage 1
ANIMAL_MATCH_THR = 0.0040 

# Stage 2
HOLE_MIN_AREA_FRAC    = 0.015  # hole >= 1.5% of object area
WHITE_GRAY_THR        = 245    # pixels counted as white (0..255)
HOLE_WHITE_RATIO_MIN  = 0.85   # hole mostly white

# Stage 3
APPLE_MIN_FILL_FRAC   = 0.50   # you said 0.5 works

# Stage 4
CUCUMBER_MAX_FATNESS  = 0.30   # elongated (bananas thinner) → cucumber must be <= this
GREEN_HUE_RANGE       = (35, 95)  # HSV hue band for green (0..180)
GREEN_SAT_MIN         = 40         # require some saturation so gray/yellow won't pass

# Stage 5
SEVEN_BANANA_MATCH_THR   = 0.4   # your tuned value; keeping as-is
SEVEN_MIN_CLUSTER_SIZE   = 1     # allow singleton 7 if needed


PIPE_DIR   = os.path.join(OUT_DIR, "pipeline") 
CLASSES_DIR= os.path.join(OUT_DIR, "classes")  
os.makedirs(PIPE_DIR, exist_ok=True)
os.makedirs(CLASSES_DIR, exist_ok=True)


def foreground_mask(bgr):
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv  = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat, val = hsv[:,:,1], hsv[:,:,2]
    m = (((gray < 245) | (sat > 10) | (val < 250))).astype(np.uint8) * 255
    m = cv2.medianBlur(m, 3)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN,  np.ones((3,3), np.uint8), 1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5,5), np.uint8), 1)
    return m

def find_objects(bgr):
    mask = foreground_mask(bgr)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    H, W = bgr.shape[:2]
    area_thr = max(50.0, MIN_AREA_FRAC * H * W)
    cnts = [c for c in cnts if cv2.contourArea(c) > area_thr]
    cnts = sorted(cnts, key=lambda c: (cv2.boundingRect(c)[1]//30, cv2.boundingRect(c)[0]))
    return cnts

def pca_norm(cnt):
    """Normalize contour orientation/scale for stable matchShapes."""
    pts = cnt.reshape(-1,2).astype(np.float32)
    M = cv2.moments(cnt)
    if abs(M["m00"]) < 1e-6:
        cx, cy = pts[:,0].mean(), pts[:,1].mean()
    else:
        cx, cy = M["m10"]/M["m00"], M["m01"]/M["m00"]
    pts -= np.array([cx, cy], np.float32)
    cov = np.cov(pts.T)
    w, V = np.linalg.eigh(cov)
    u = V[:,1].astype(np.float32)
    if u[0] < 0: u = -u
    R = np.array([[u[0], u[1]], [-u[1], u[0]]], np.float32)
    pts = pts @ R.T
    area = max(cv2.contourArea(cnt), 1.0)
    scale = math.sqrt(area)
    pts /= (scale / 50.0)
    return pts.reshape(-1,1,2).astype(np.float32)

def crop_on_white(bgr, cnt, pad=8):
    x,y,w,h = cv2.boundingRect(cnt)
    x0 = max(0, x+2); y0 = max(0, y+2)
    x1 = min(bgr.shape[1], x+w-2); y1 = min(bgr.shape[0], y+h-2)
    crop = bgr[y0:y1, x0:x1].copy()
    mask = np.zeros(bgr.shape[:2], np.uint8)
    cv2.drawContours(mask, [cnt], -1, 255, cv2.FILLED)
    mask_c = mask[y0:y1, x0:x1]
    out = np.full_like(crop, 255)
    out[mask_c==255] = crop[mask_c==255]
    return out

def geom_feats(cnt):
    area = float(cv2.contourArea(cnt))
    peri = float(cv2.arcLength(cnt, True))
    circ = (4.0*math.pi*area) / (peri*peri + 1e-6) if peri>1e-6 else 0.0
    x,y,w,h = cv2.boundingRect(cnt)
    aspect = (w/float(h)) if h>0 else 0.0
    elong  = max(aspect, 1.0/aspect) if aspect>0 else 0.0
    return circ, aspect, elong, area, peri

def corner_count(cnt, eps_frac=0.01):
    peri = cv2.arcLength(cnt, True)
    approx = cv2.approxPolyDP(cnt, eps_frac*peri, True)
    return len(approx)

def mean_hue_and_sat_foreground(img_crop):
    hsv = cv2.cvtColor(img_crop, cv2.COLOR_BGR2HSV)
    h,s,v = cv2.split(hsv)
    fg = (v < 250).astype(np.uint8)
    if fg.sum() == 0:
        return 0.0, 0.0
    return float(h[fg==1].mean()), float(s[fg==1].mean())

def rotated_rect_fatness(cnt):
    (cx, cy), (w, h), ang = cv2.minAreaRect(cnt)
    w = float(max(w, 1e-6)); h = float(max(h, 1e-6))
    return min(w, h) / max(w, h)

# ----------------- Stage 1: animals -----------------
def cluster_animals(cnts, thr=ANIMAL_MATCH_THR):
    n = len(cnts)
    norms = [pca_norm(c) for c in cnts]
    assigned = [False]*n
    groups = []
    for i in range(n):
        if assigned[i]: continue
        gi = [i]; assigned[i] = True
        for j in range(i+1, n):
            if assigned[j]: continue
            d = cv2.matchShapes(norms[i], norms[j], cv2.CONTOURS_MATCH_I3, 0.0)
            if d <= thr:
                gi.append(j); assigned[j] = True
        if len(gi) >= 2:
            groups.append(gi)
    in_any = set(idx for g in groups for idx in g)
    non_animal = [i for i in range(n) if i not in in_any]
    return groups, non_animal

# ----------------- Stage 2: holes => (0,1,2) -----------------
def count_white_holes(bgr_crop):
    gray = cv2.cvtColor(bgr_crop, cv2.COLOR_BGR2GRAY)
    fg = (gray < 250).astype(np.uint8) * 255
    cnts, hier = cv2.findContours(fg, cv2.RETR_CCOMP, cv2.CHAIN_APPROX_SIMPLE)
    if hier is None: return 0
    fg_area = float(fg.sum()) / 255.0
    if fg_area <= 0: return 0
    holes = 0
    for k, h in enumerate(hier[0]):
        if h[3] < 0: 
            continue
        hole_mask = np.zeros_like(fg)
        cv2.drawContours(hole_mask, [cnts[k]], -1, 255, cv2.FILLED)
        hole_area = float(hole_mask.sum()) / 255.0
        if hole_area / fg_area < HOLE_MIN_AREA_FRAC:
            continue
        white_ratio = float((gray[hole_mask==255] >= WHITE_GRAY_THR).mean()) if hole_area>0 else 0.0
        if white_ratio >= HOLE_WHITE_RATIO_MIN:
            holes += 1
    return holes

def split_by_hole_count(bgr, cnts, idxs):
    zero, one, two = [], [], []
    for i in idxs:
        crop = crop_on_white(bgr, cnts[i])
        h = count_white_holes(crop)
        if h >= 2: two.append(i)   # 8
        elif h == 1: one.append(i) # 9
        else: zero.append(i)
    return zero, one, two

# ----------------- Stage 3: apples -----------------
def circle_fill_fraction(cnt):
    area = float(cv2.contourArea(cnt))
    if area <= 0: return 0.0
    (_, _), r = cv2.minEnclosingCircle(cnt)
    circ_area = math.pi * (r**2)
    if circ_area <= 0: return 0.0
    return area / circ_area

def stage3_apples_by_circle(cnts, zero_idxs, min_fill=APPLE_MIN_FILL_FRAC):
    apples, rest, stats = [], [], []
    for i in zero_idxs:
        fr = circle_fill_fraction(cnts[i])
        is_apple = (fr >= min_fill)
        (apples if is_apple else rest).append(i)
        stats.append((i, round(fr,3)))
    print("[Stage3] apple fill ratios:", stats)
    return apples, rest, stats

# ----------------- Stage 4: cucumbers by fatness + green -----------------
def stage4_cucumbers_by_fatness_and_green(bgr, cnts, idxs,
                                          max_fat=CUCUMBER_MAX_FATNESS,
                                          hue_range=GREEN_HUE_RANGE,
                                          sat_min=GREEN_SAT_MIN):
    cucumbers, leftover, stats = [], [], []
    for i in idxs:
        fat = rotated_rect_fatness(cnts[i])
        crop = crop_on_white(bgr, cnts[i])
        hue, sat = mean_hue_and_sat_foreground(crop)
        is_green = (hue_range[0] <= hue <= hue_range[1]) and (sat >= sat_min)
        is_cucumber = (fat <= max_fat) and is_green
        (cucumbers if is_cucumber else leftover).append(i)
        x,y,w,h = cv2.boundingRect(cnts[i])
        stats.append((i, round(fat,2), round(hue,1), round(sat,1), "cucumber" if is_cucumber else "rest", (x,y,w,h)))
    print("[Stage4] cucumber test (idx, fatness, hue, sat, label, bbox):")
    print(stats)
    return cucumbers, leftover, stats

# ----------------- Stage 5: 7 vs banana by contour matching ONLY -----------------
def pairwise_match_graph(cnts, idxs, thr):
    """Adjacency by matchShapes on PCA-normalized contours."""
    norms = {i: pca_norm(cnts[i]) for i in idxs}
    adj = {i: set() for i in idxs}
    L = len(idxs)
    for a in range(L):
        i = idxs[a]
        for b in range(a+1, L):
            j = idxs[b]
            d = cv2.matchShapes(norms[i], norms[j], cv2.CONTOURS_MATCH_I3, 0.0)
            if d <= thr:
                adj[i].add(j)
                adj[j].add(i)
    return adj

def connected_components(adj):
    seen = set()
    comps = []
    for i in adj:
        if i in seen: continue
        q = [i]; seen.add(i); comp = [i]
        while q:
            u = q.pop()
            for v in adj[u]:
                if v not in seen:
                    seen.add(v); q.append(v); comp.append(v)
        comps.append(comp)
    return comps

def cluster_by_match(cnts, idxs, thr):
    if not idxs:
        return []
    adj = pairwise_match_graph(cnts, idxs, thr)
    return connected_components(adj)

def choose_7_or_bananas_cluster(cnts, clusters, min_size=SEVEN_MIN_CLUSTER_SIZE):

    best = None
    best_score = -1e9
    for comp in clusters:
        if len(comp) < min_size:
            continue
        corners = []
        elongs  = []
        circs   = []
        for i in comp:
            cir, asp, elo, area, peri = geom_feats(cnts[i])
            circs.append(cir)
            elongs.append(elo)
            corners.append(corner_count(cnts[i], eps_frac=0.01))
        c_avg  = float(np.mean(corners)) if corners else 0.0
        e_avg  = float(np.mean(elongs))  if elongs  else 0.0
        ci_avg = float(np.mean(circs))   if circs   else 1.0
        score  = c_avg - 0.8*e_avg - 4.0*ci_avg
        if score > best_score:
            best_score = score
            best = comp
    return best if best is not None else []

def stage5_seven_vs_banana_by_match(cnts, idxs, thr=SEVEN_BANANA_MATCH_THR):
    clusters = cluster_by_match(cnts, idxs, thr)
    seven_cluster = choose_7_or_bananas_cluster(cnts, clusters, SEVEN_MIN_CLUSTER_SIZE)
    group1 = list(seven_cluster) if seven_cluster else []
    group2 = [i for i in idxs if i not in group1]
    print("[Stage5] clusters:", clusters)
    print("[Stage5] 7s or bananas 1:", group1)
    print("[Stage5] 7s or bananas 2:", group2)
    return group1, group2, clusters

# ----------------- Export helpers -----------------
def composite_from_indices(bgr, cnts, idxs):
    H, W = bgr.shape[:2]
    canvas = np.full_like(bgr, 255)
    for i in idxs:
        m = np.zeros((H,W), np.uint8)
        cv2.drawContours(m, [cnts[i]], -1, 255, cv2.FILLED)
        canvas[m==255] = bgr[m==255]
    return canvas

def export_groups_as_images(bgr, cnts, groups, prefix, dest_dir=PIPE_DIR):
    for gid, g in enumerate(groups):
        img = composite_from_indices(bgr, cnts, g)
        cv2.imwrite(os.path.join(dest_dir, f"{prefix}_{gid}.png"), img)

def export_indices_as_image(bgr, cnts, idxs, name, dest_dir=PIPE_DIR):
    img = composite_from_indices(bgr, cnts, idxs)
    cv2.imwrite(os.path.join(dest_dir, f"{name}.png"), img)


CLASS_NAMES = {
    1: "animal_type_1",
    2: "animal_type_2",
    3: "animal_type_3",
    4: "",            # Stage-5 group A (was 'digit_7'): unlabeled
    5: "digit_8",
    6: "digit_9",
    7: "apple",
    8: "",            # Stage-5 group B (was 'banana'): unlabeled
    9: "cucumber",
}

def save_class_images(bgr, cnts, class_map):
    """
    class_map: {1:[idxs], 2:[idxs], ... 9:[idxs]}
    Saves CLASSES_DIR/1.png ... 9.png and classes_mapping.json
    """
    mapping_json = {}
    for k in range(1,10):
        idxs = class_map.get(k, [])
        img = composite_from_indices(bgr, cnts, idxs)
        outp = os.path.join(CLASSES_DIR, f"{k}.png")
        cv2.imwrite(outp, img)
        mapping_json[str(k)] = {
            "name": CLASS_NAMES.get(k, ""),
            "indices": idxs
        }
    with open(os.path.join(CLASSES_DIR, "classes_mapping.json"), "w") as f:
        json.dump(mapping_json, f, indent=2)

def top_k_groups(groups, k=3):
    """Pick up to k largest groups (by size)."""
    if not groups:
        return []
    gs = sorted(groups, key=lambda g: -len(g))
    return gs[:k]

# ----------------- Main -----------------
def main():
    os.makedirs(PIPE_DIR, exist_ok=True)
    os.makedirs(CLASSES_DIR, exist_ok=True)

    bgr = cv2.imread(IMAGE_PATH)
    assert bgr is not None, f"Cannot read {IMAGE_PATH}"

    # Detect
    cnts = find_objects(bgr)
    print(f"[Init] Detected {len(cnts)} objects")

    # Stage 1: animals
    animal_groups, remaining = cluster_animals(cnts, ANIMAL_MATCH_THR)
    print("[Stage1] Animal groups:", animal_groups)
    export_groups_as_images(bgr, cnts, animal_groups, "animals_group", PIPE_DIR)

    # Stage 2: holes (8/9) on remaining
    zero, one, two = split_by_hole_count(bgr, cnts, remaining)
    print(f"[Stage2] Holes -> zero:{len(zero)}  one(=9):{len(one)}  two(=8):{len(two)}")
    export_indices_as_image(bgr, cnts, one, "holes_1_9", PIPE_DIR)
    export_indices_as_image(bgr, cnts, two, "holes_2_8", PIPE_DIR)

    # Stage 3: apples from zero-hole
    apples, zero_rest, stats3 = stage3_apples_by_circle(cnts, zero, APPLE_MIN_FILL_FRAC)
    export_indices_as_image(bgr, cnts, apples,    "stage3_apples", PIPE_DIR)
    export_indices_as_image(bgr, cnts, zero_rest, "stage3_zero_after_apple", PIPE_DIR)

    # Stage 4: cucumbers by fatness + green color
    cucumbers, zero_after_cucumber, stats4 = stage4_cucumbers_by_fatness_and_green(
        bgr, cnts, zero_rest, CUCUMBER_MAX_FATNESS, GREEN_HUE_RANGE, GREEN_SAT_MIN
    )
    export_indices_as_image(bgr, cnts, cucumbers,           "stage4_cucumbers", PIPE_DIR)
    export_indices_as_image(bgr, cnts, zero_after_cucumber, "stage4_leftover",  PIPE_DIR)

    # Stage 5: 7 vs banana by contour matching only
    group1, group2, clusters5 = stage5_seven_vs_banana_by_match(
        cnts, zero_after_cucumber, SEVEN_BANANA_MATCH_THR
    )
    export_indices_as_image(bgr, cnts, group1,  "stage5_sevens_or_bananas0",  PIPE_DIR)
    export_indices_as_image(bgr, cnts, group1, "stage5_sevens_or_bananas1", PIPE_DIR)

    # ---------- Save final 9-class images ----------
    animals_top3 = top_k_groups(animal_groups, 3)
    animal1 = animals_top3[0] if len(animals_top3) > 0 else []
    animal2 = animals_top3[1] if len(animals_top3) > 1 else []
    animal3 = animals_top3[2] if len(animals_top3) > 2 else []


    class_map = {
        1: animal1,      # animal type 1
        2: animal2,      # animal type 2
        3: animal3,      # animal type 3
        4: group1,       # Stage-5 group A (unlabeled)
        5: two,          # digit 8
        6: one,          # digit 9
        7: apples,       # apple
        8: group2,      # Stage-5 group B (unlabeled)
        9: cucumbers,    # cucumber
    }
    save_class_images(bgr, cnts, class_map)

    summary = {
        "animals_all_groups": animal_groups,
        "animals_top3": animals_top3,
        "holes_one_9": one,
        "holes_two_8": two,
        "apples": apples,
        "zero_after_apple": zero_rest,
        "cucumbers": cucumbers,
        "zero_after_cucumber": zero_after_cucumber,
        "stage5_clusters": clusters5,
        "sevens_or_banana1": group1,
        "sevens_or_banana1": group2,
        "class_names_for_export": CLASS_NAMES
    }
    with open(os.path.join(PIPE_DIR, "pipeline_summary.json"), "w") as f:
        json.dump(summary, f, indent=2)

    print("\n[Classes] wrote 1..9.png in:", os.path.abspath(CLASSES_DIR))
    print("[Pipeline] debug imgs + JSON in:", os.path.abspath(PIPE_DIR))
    print("[Done] Root OUT_DIR:", os.path.abspath(OUT_DIR))

if __name__ == "__main__":
    main()
