import os, math, glob, json
import numpy as np
import cv2

IMAGE_PATH     = r"C:\Users\ali14\OneDrive\Desktop\Multimedia-HW3-Q2-pic-1.jpg"
TEMPLATES_PATH = r"C:\Users\ali14\OneDrive\Desktop\templates"  
OUT_DIR        = r"C:\Users\ali14\OneDrive\Desktop\out_templates"
MIN_AREA_FRAC  = 0.0001   


def foreground_mask(bgr):
    """Segment non-white foreground robustly across colors."""
    gray = cv2.cvtColor(bgr, cv2.COLOR_BGR2GRAY)
    hsv  = cv2.cvtColor(bgr, cv2.COLOR_BGR2HSV)
    sat, val = hsv[:,:,1], hsv[:,:,2]
    m = (((gray < 245) | (sat > 10) | (val < 250))).astype(np.uint8) * 255
    m = cv2.medianBlur(m, 3)
    m = cv2.morphologyEx(m, cv2.MORPH_OPEN,  np.ones((3,3), np.uint8), 1)
    m = cv2.morphologyEx(m, cv2.MORPH_CLOSE, np.ones((5,5), np.uint8), 1)
    return m

def find_objects(bgr):
    """Find external contours of items on white background, filtered by area."""
    mask = foreground_mask(bgr)
    cnts, _ = cv2.findContours(mask, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    H, W = bgr.shape[:2]
    area_thr = max(50.0, MIN_AREA_FRAC * H * W)
    cnts = [c for c in cnts if cv2.contourArea(c) > area_thr]
    cnts = sorted(cnts, key=lambda c: (cv2.boundingRect(c)[1]//30, cv2.boundingRect(c)[0]))
    return cnts

def largest_nonwhite_contour(img):
    """Largest non-white contour inside a (template) image."""
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    hsv  = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    sat, val = hsv[:,:,1], hsv[:,:,2]
    m = (((gray < 245) | (sat > 10) | (val < 250))).astype(np.uint8) * 255
    m = cv2.medianBlur(m, 3)
    cnts, _ = cv2.findContours(m, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not cnts: return None
    return max(cnts, key=cv2.contourArea)

def pca_norm(cnt):
    """Normalize contour by PCA orientation and scale ~sqrt(area) for shape match."""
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

def hu_geom(cnt):
    """Hu moments (log-scaled) + simple geometric features for tie-breaks."""
    x,y,w,h = cv2.boundingRect(cnt)
    area = float(cv2.contourArea(cnt))
    peri = float(cv2.arcLength(cnt, True))
    rect_area = max(w*h, 1)
    extent = area / rect_area
    aspect = (w / float(h)) if h>0 else 0.0
    hull = cv2.convexHull(cnt)
    hull_area = max(cv2.contourArea(hull), 1e-6)
    solidity = area / hull_area
    circularity = (4.0*math.pi*area) / (peri*peri + 1e-6) if peri>1e-6 else 0.0
    hu = cv2.HuMoments(cv2.moments(cnt)).flatten()
    with np.errstate(divide='ignore', invalid='ignore'):
        loghu = -np.sign(hu) * np.log10(np.abs(hu) + 1e-30)
    return np.hstack([loghu, [aspect, extent, solidity, circularity]]).astype(np.float32)

def crop_on_white(bgr, cnt, pad=8):
    """Crop object on white; used to compute color histogram."""
    x,y,w,h = cv2.boundingRect(cnt)
    x0 = max(0, x-pad); y0 = max(0, y-pad)
    x1 = min(bgr.shape[1], x+w+pad); y1 = min(bgr.shape[0], y+h+pad)
    crop = bgr[y0:y1, x0:x1].copy()
    mask = np.zeros(bgr.shape[:2], np.uint8)
    cv2.drawContours(mask, [cnt], -1, 255, cv2.FILLED)
    mask_c = mask[y0:y1, x0:x1]
    out = np.full_like(crop, 255)
    out[mask_c==255] = crop[mask_c==255]
    return out

def color_hist_HS(img, Hbins=16, Sbins=16):
    """HS histogram on foreground-only pixels."""
    hsv = cv2.cvtColor(img, cv2.COLOR_BGR2HSV)
    gray = cv2.cvtColor(img, cv2.COLOR_BGR2GRAY)
    mask = (gray < 250).astype(np.uint8)*255
    hist = cv2.calcHist([hsv], [0,1], mask, [Hbins,Sbins], [0,180, 0,256]).astype(np.float32)
    hist = hist.flatten()
    hist /= (hist.sum() + 1e-6)
    return hist

def chi2(h1,h2):
    return 0.5*np.sum((h1-h2)**2/(h1+h2+1e-12))


def _desc_from_image(img):
    c = largest_nonwhite_contour(img)
    if c is None: return None
    return {
        "norm": pca_norm(c),
        "hu":   hu_geom(c),
        "col":  color_hist_HS(img)
    }

def load_templates(templates_dir):
    classes, tpl_desc = [], {}
    paths = []
    for ext in ("*.png","*.jpg","*.jpeg","*.bmp"):
        paths += glob.glob(os.path.join(templates_dir, ext))
    for sub in os.listdir(templates_dir):
        d = os.path.join(templates_dir, sub)
        if os.path.isdir(d):
            for ext in ("*.png","*.jpg","*.jpeg","*.bmp"):
                paths += glob.glob(os.path.join(d, ext))

    if not paths:
        raise FileNotFoundError("No template images found in: " + templates_dir)

    for p in sorted(set(paths)):
        cls = os.path.splitext(os.path.basename(p))[0]
        parent = os.path.basename(os.path.dirname(p))
        if parent and parent != os.path.basename(templates_dir):
            cls = parent

        im = cv2.imread(p)
        if im is None: continue
        d = _desc_from_image(im)
        if d is None: continue

        tpl_desc.setdefault(cls, []).append(d)

        im_flipped = cv2.flip(im, 1)
        d2 = _desc_from_image(im_flipped)
        if d2 is not None:
            tpl_desc[cls].append(d2)

        if cls not in classes:
            classes.append(cls)

    classes = sorted(classes, key=lambda s: s.lower())
    if not classes:
        raise RuntimeError("No valid templates after preprocessing.")
    return classes, tpl_desc

def weights_for(cls):
    name = cls.lower()
    if name in {"7","8","9"}:            # digits: shape only
        return (25.0, 0.1, 0.0)          # (shape, hu-geom, color)
    if name in {"apple","banana","cucumber"}:   # fruits: color heavy
        return (1.3, 0.3, 6.0)
    return (30.0, 1.0, 0.0)     # animals: very shape heavy

def best_distance(bgr, cnt, templates, wS,wH,wC):
    obj_norm = pca_norm(cnt)
    obj_hu   = hu_geom(cnt)
    obj_col  = color_hist_HS(crop_on_white(bgr, cnt))
    best = 1e9
    for t in templates:
        d = wS*cv2.matchShapes(obj_norm, t["norm"], cv2.CONTOURS_MATCH_I3, 0.0) \
          + wH*np.linalg.norm(obj_hu - t["hu"]) \
          + wC*chi2(obj_col, t["col"])
        if d < best: best = d
    return float(best)

def main():
    # Load image + templates
    bgr = cv2.imread(IMAGE_PATH)
    assert bgr is not None, f"Cannot read {IMAGE_PATH}"
    classes, tpl = load_templates(TEMPLATES_PATH)
    print("Classes:", classes)

    cnts = find_objects(bgr)
    print("Detected objects:", len(cnts))

    # Assign each object to best class
    labels = []
    scores = []
    for c in cnts:
        best_cls, best_d = None, 1e18
        for cls in classes:
            wS,wH,wC = weights_for(cls)
            d = best_distance(bgr, c, tpl[cls], wS,wH,wC)
            if d < best_d:
                best_d, best_cls = d, cls
        labels.append(best_cls)
        scores.append(float(best_d))

    # Export white canvases (preserve exact position/size/orientation)
    os.makedirs(OUT_DIR, exist_ok=True)
    H,W = bgr.shape[:2]
    for cls in classes:
        canvas = np.full_like(bgr, 255)
        for lab, c in zip(labels, cnts):
            if lab != cls: continue
            m = np.zeros((H,W), np.uint8)
            cv2.drawContours(m, [c], -1, 255, cv2.FILLED)
            canvas[m==255] = bgr[m==255]
        cv2.imwrite(os.path.join(OUT_DIR, f"{cls}.png"), canvas)

    # Preview overlay
    rng = np.random.RandomState(0)
    pal = (rng.rand(len(classes),3)*200+30).astype(np.uint8)
    preview = bgr.copy()
    for lab, c in zip(labels, cnts):
        col = tuple(int(v) for v in pal[classes.index(lab)])
        cv2.drawContours(preview, [c], -1, col, 3)
    cv2.imwrite(os.path.join(OUT_DIR, "cluster_preview.png"), preview)

    assignments = []
    for lab, sc, c in zip(labels, scores, cnts):
        x,y,w,h = cv2.boundingRect(c)
        assignments.append({"class": lab, "score": sc, "bbox": [int(x),int(y),int(w),int(h)], "area": float(cv2.contourArea(c))})
    with open(os.path.join(OUT_DIR, "assignments.json"), "w") as f:
        json.dump(assignments, f, indent=2)

    print("Saved:", os.path.abspath(OUT_DIR))
    for cls in classes:
        print(f"{cls}: {sum(1 for x in labels if x==cls)} objects")

if __name__ == "__main__":
    main()
