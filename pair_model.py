"""Reference-assisted color fitting on geometrically corresponding sRGB patches."""
import numpy as np
from scipy.interpolate import PchipInterpolator
from skimage.color import deltaE_ciede2000, lab2rgb, rgb2lab

FAMILIES = ("identity","lightness","ccm","rpcc","affine","quadratic",
            "anchored_tone","anchored_color")


def color_features(lab, quadratic=False):
    l,a,b = (lab/100).T
    l = l-.5
    items = [np.ones(len(l)),l,a,b]
    if quadratic:
        items.extend((l*l,a*a,b*b,l*a,l*b,a*b))
    return np.column_stack(items)


def robust_fit(x, y, weight, penalty):
    weights = weight
    for _ in range(5):
        coef = np.linalg.solve(x.T @ (x*weights[:,None]) + np.diag(penalty),
                               x.T @ (y*weights[:,None]))
        error = np.linalg.norm(x@coef-y,axis=1)
        weights = weight*np.minimum(1,7/np.maximum(error,.001))
    return coef.tolist()


def monotone_curve(source, target):
    order = np.argsort(source)
    segments = np.array_split(order, min(12,max(3,len(order)//40)))
    x,y = [0.], [0.]
    for ids in segments:
        light = float(np.median(source[ids]))
        if light < 1 or light > 99 or light <= x[-1]+.3:
            continue
        x.append(light)
        y.append(float(np.median(target[ids])))
    x.append(100.)
    y.append(100.)
    # Weighted pool-adjacent-violators, with zero/white as explicit anchors.
    pools=[]
    for index,value in enumerate(y):
        pools.append((index,index+1,value,1))
        while len(pools)>1 and pools[-2][2]>pools[-1][2]:
            lo,hi=pools[-2:]
            count=lo[3]+hi[3]
            pools[-2:]=[(lo[0],hi[1],(lo[2]*lo[3]+hi[2]*hi[3])/count,count)]
    for start,stop,value,_ in pools:
        y[start:stop]=[value]*(stop-start)
    y=(.95*np.asarray(y)+.05*np.asarray(x)).tolist()
    return x,y


def linearize(rgb):
    return np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)


def encode(rgb):
    rgb = np.clip(rgb,0,1)
    return np.where(rgb <= .0031308,12.92*rgb,1.055*rgb**(1/2.4)-.055)


def rgb_basis(rgb, polynomial):
    if not polynomial:
        return rgb
    r,g,b = rgb.T
    return np.column_stack((rgb,np.sqrt(r*g),np.sqrt(g*b),np.sqrt(b*r)))


def train(src,dst,kind):
    model={"kind":kind}
    if kind=="identity":
        return model
    weights=np.ones(len(src))/len(src)
    if kind in ("ccm","rpcc"):
        linear = linearize(lab2rgb(src))
        x = rgb_basis(linear,kind=="rpcc")
        residual = linearize(lab2rgb(dst))-linear
        model["coef"] = robust_fit(x,residual,weights,[.002]*x.shape[1])
        return model
    if kind.startswith("anchored"):
        model["tone"]=monotone_curve(src[:,0],dst[:,0])
        if kind=="anchored_color":
            x=color_features(src)
            model["coef"]=robust_fit(x,dst[:,1:]-src[:,1:],weights,[.01,.09,.13,.13])
            model["support"]=np.quantile(src,[.025,.975],axis=0).tolist()
        return model
    x=color_features(src,kind=="quadratic")
    y=dst-src
    if kind=="lightness":
        x=x[:,:2]
        y=y[:,:1]
    model["coef"]=robust_fit(x,y,weights,[.007]+[.18]*(x.shape[1]-1))
    return model


def predict_lab(src,model,strength=1.):
    kind=model["kind"]
    if strength==0 or kind=="identity":
        return src.copy()
    result=src.copy()
    if kind in ("ccm","rpcc"):
        linear = linearize(lab2rgb(src))
        rgb = encode(linear+rgb_basis(linear,kind=="rpcc")@model["coef"])
        return rgb2lab(lab2rgb(src)+strength*(rgb-lab2rgb(src)))
    if kind.startswith("anchored"):
        knots,values=model["tone"]
        result[:,0]=PchipInterpolator(knots,values)(np.clip(src[:,0],0,100))
        if kind=="anchored_color":
            low,high=np.asarray(model["support"])
            clipped=np.clip(src,low,high)
            remaining=np.linalg.norm(src-clipped,axis=1)
            reliability=1/(1+remaining/20)
            result[:,1:]+=reliability[:,None]*(color_features(clipped)@model["coef"])
    else:
        x=color_features(src,kind=="quadratic")
        if kind=="lightness":
            result[:,0]+=(x[:,:2]@model["coef"]).ravel()
        else:
            result+=x@model["coef"]
    result=src+strength*(result-src)
    result[:,0]=np.clip(result[:,0],0,100)
    return rgb2lab(lab2rgb(result))


def evaluate(src,dst,mask,model,strength):
    pred=predict_lab(src[mask],model,strength)
    return deltaE_ciede2000(pred,dst[mask])


def spatial_blocks(points, shape, tiles=5):
    """Split by checkerboard cells, rejecting samples straddling any boundary."""
    width,height=shape
    x=points[:,0]*tiles/width
    y=points[:,1]*tiles/height
    clearance=np.minimum(np.minimum(x%1,1-x%1)*width/tiles,
                         np.minimum(y%1,1-y%1)*height/tiles)
    return np.where(clearance>=8,(x.astype(int)+2*y.astype(int))%5,-1)


def compare(src_rgb,ref_rgb,folds):
    """Fit on blocks 0–2, select on block 3 and measure only on block 4."""
    src,dst=rgb2lab(src_rgb),rgb2lab(ref_rgb)
    train_mask=(folds>=0)&(folds<3)
    selection=folds==3
    test=folds==4
    counts=tuple(int(mask.sum()) for mask in (train_mask,selection,test))
    if min(counts)<8:
        return {"status":"insufficient", "counts":counts}
    estimates={}
    for kind in FAMILIES:
        model=train(src[train_mask],dst[train_mask],kind)
        for strength in ((0.,) if kind=="identity" else (.5,1.)):
            potential=evaluate(src,dst,selection,model,strength)
            estimates[(kind,strength)]=(model,float(potential.mean()),
                                        float(np.quantile(potential,.9)))
    classic=[key for key in estimates if not key[0].startswith("anchored")]
    def selection_score(key):
        _,mean,tail=estimates[key]
        return mean+.15*tail
    baseline=min(classic,key=selection_score)
    selected=min(estimates,key=selection_score)
    anchor=min([key for key in estimates if key[0].startswith("anchored")],key=selection_score)
    methods={"identity":("identity",0.),"classic":baseline,"anchored":anchor,"selected":selected}
    diagnostic={}
    for name,key in methods.items():
        model=estimates[key][0]
        delta=evaluate(src,dst,test,model,key[1])
        diagnostic[name]=dict(mean=float(delta.mean()),p90=float(np.quantile(delta,.9)),
                              kind=key[0],strength=key[1])
    winner=estimates[selected][0]
    return dict(status="scored",counts=counts,metrics=diagnostic,
                model=winner,strength=selected[1])


def fit_monotone_1d(x_vals, y_vals, n_bins=8, shrink=0.08):
    """Smooth monotone 1D curve on [0, 1] with soft identity shrinkage."""
    order = np.argsort(x_vals)
    x_sorted = x_vals[order]
    y_sorted = y_vals[order]
    n_seg = min(n_bins, max(3, len(order) // 12))
    edges = np.linspace(0, len(order), n_seg + 1, dtype=int)
    xs, ys = [], []
    for k in range(n_seg):
        s_i, e_i = edges[k], edges[k + 1]
        if e_i <= s_i:
            continue
        xv = float(x_sorted[(s_i + e_i) // 2])
        yv = float(np.mean(y_sorted[s_i:e_i]))
        if not xs or xv > xs[-1] + 0.015:
            xs.append(xv)
            ys.append(yv)
    if len(xs) < 2:
        return np.array([0.0, 1.0]), np.array([0.0, 1.0])
    lo_slope = np.clip((ys[1] - ys[0]) / max(xs[1] - xs[0], 0.05), 0.35, 2.2)
    hi_slope = np.clip((ys[-1] - ys[-2]) / max(xs[-1] - xs[-2], 0.05), 0.35, 2.2)
    y0 = float(np.clip(ys[0] - lo_slope * xs[0], 0.0, min(0.18, ys[0])))
    y1 = float(np.clip(ys[-1] + hi_slope * (1.0 - xs[-1]), max(0.82, ys[-1]), 1.0))
    if xs[0] > 0.02:
        xs = [0.0] + xs
        ys = [y0] + ys
    if xs[-1] < 0.98:
        xs = xs + [1.0]
        ys = ys + [y1]
    pools = []
    for idx, val in enumerate(ys):
        pools.append((idx, idx + 1, val, 1))
        while len(pools) > 1 and pools[-2][2] > pools[-1][2]:
            lo, hi = pools[-2:]
            cnt = lo[3] + hi[3]
            pools[-2:] = [(lo[0], hi[1], (lo[2] * lo[3] + hi[2] * hi[3]) / cnt, cnt)]
    for start, stop, val, _ in pools:
        ys[start:stop] = [val] * (stop - start)
    xs_arr = np.asarray(xs, dtype=float)
    ys_arr = (1.0 - shrink) * np.asarray(ys, dtype=float) + shrink * xs_arr
    for i in range(1, len(xs_arr)):
        if xs_arr[i] <= xs_arr[i - 1]:
            xs_arr[i] = xs_arr[i - 1] + 1e-4
    return xs_arr, np.clip(ys_arr, 0.0, 1.0)


def apply_3x1d(rgb, curves):
    out = np.empty_like(rgb)
    for c in range(3):
        kx, ky = curves[c]
        out[:, c] = np.interp(np.clip(rgb[:, c], 0.0, 1.0), kx, ky)
    return out


def huber_ridge_residual(X, Y, base_M, reg_diag, iters=5, delta=0.05):
    """Fit M = base_M + delta_M minimizing Huber(X @ M - Y) + ||reg * delta_M||^2."""
    M = base_M.copy()
    R = np.diag(reg_diag)
    target_res = Y - X @ base_M
    w = np.ones(len(X), dtype=float)
    for _ in range(iters):
        Xw = X * w[:, None]
        A = Xw.T @ X + R
        B = Xw.T @ target_res
        delta_M = np.linalg.solve(A, B)
        M = base_M + delta_M
        err = np.linalg.norm(X @ M - Y, axis=1)
        w = np.where(err <= delta, 1.0, delta / np.maximum(err, 1e-6))
    return M


def fit_pa_dcr_family(prior_rgb, ref_rgb, family="als_rpcc"):
    """Fit residual transform from prior-mapped sRGB -> ref sRGB with physical regularization."""
    luma_p = 0.2126 * prior_rgb[:, 0] + 0.7152 * prior_rgb[:, 1] + 0.0722 * prior_rgb[:, 2]
    luma_r = 0.2126 * ref_rgb[:, 0] + 0.7152 * ref_rgb[:, 1] + 0.0722 * ref_rgb[:, 2]
    clean = (luma_p > 0.02) & (luma_p < 0.96) & (luma_r > 0.02) & (luma_r < 0.96)
    if clean.sum() < 12:
        clean = np.ones(len(prior_rgb), dtype=bool)
    src, dst = prior_rgb[clean], ref_rgb[clean]
    n = len(src)

    src_lab = rgb2lab(src)
    chroma_spread = float(np.quantile(np.hypot(src_lab[:, 1], src_lab[:, 2]), 0.85)) if n >= 5 else 0.0
    sample_factor = np.clip(25.0 / max(n, 1), 0.5, 4.0)
    chroma_factor = 2.0 if chroma_spread < 18.0 else 1.0
    reg_scale = sample_factor * chroma_factor

    if family == "tone_only":
        curves = [fit_monotone_1d(src[:, c], dst[:, c], n_bins=7, shrink=0.10) for c in range(3)]
        return {"kind": "tone_only", "curves": curves}

    if family == "anchored_lab_tone_chroma":
        src_l, dst_l = src_lab, rgb2lab(dst)
        kx, ky = monotone_curve(src_l[:, 0], dst_l[:, 0])
        X = np.column_stack([np.ones(n), (src_l[:, 0] - 50.0) / 100.0, src_l[:, 1] / 100.0, src_l[:, 2] / 100.0])
        Y = dst_l[:, 1:] - src_l[:, 1:]
        reg = np.array([0.05, 0.25, 0.35, 0.35]) * reg_scale
        coef = huber_ridge_residual(X, Y, np.zeros((4, 2)), reg, iters=5, delta=5.0)
        support = np.quantile(src_l, [0.05, 0.95], axis=0)
        return {"kind": "anchored_lab_tone_chroma", "tone": (kx, ky), "coef": coef, "support": support}

    use_rpcc = (family == "als_rpcc")
    S = np.ones(n, dtype=float)
    reg_als = 0.05 * reg_scale * np.eye(3)
    for _ in range(4):
        XS = src * S[:, None]
        H = np.linalg.solve(XS.T @ XS + reg_als, XS.T @ dst + reg_als)
        V = src @ H
        S = np.clip(np.sum(V * dst, axis=1) / (np.sum(V * V, axis=1) + 1e-6), 0.25, 4.0)
    target_curve = np.clip(src * S[:, None], 0.0, 1.0)
    curves = [fit_monotone_1d(src[:, c], target_curve[:, c], n_bins=7, shrink=0.08) for c in range(3)]

    pred1 = apply_3x1d(src, curves)
    err1 = np.linalg.norm(pred1 - dst, axis=1)
    mad = float(np.median(np.abs(err1 - np.median(err1)))) + 1e-4
    inliers = err1 <= (np.median(err1) + 3.5 * 1.4826 * mad)
    if inliers.sum() >= 10:
        src_in, dst_in = src[inliers], dst[inliers]
        target_in = target_curve[inliers]
        curves = [fit_monotone_1d(src_in[:, c], target_in[:, c], n_bins=7, shrink=0.08) for c in range(3)]
    else:
        src_in, dst_in = src, dst

    lin_s = linearize(apply_3x1d(src_in, curves))
    lin_d = linearize(dst_in)
    X_lin = rgb_basis(lin_s, use_rpcc)
    base_M = np.zeros((X_lin.shape[1], 3), dtype=float)
    base_M[:3, :3] = np.eye(3)
    reg_diag = (np.array([0.04, 0.04, 0.04, 0.18, 0.18, 0.18]) if use_rpcc else np.array([0.04, 0.04, 0.04])) * reg_scale
    M = huber_ridge_residual(X_lin, lin_d, base_M, reg_diag, iters=5, delta=0.04)
    return {"kind": family, "curves": curves, "M": M, "use_rpcc": use_rpcc}


def apply_pa_dcr_family(prior_rgb, model, strength=1.0):
    if strength <= 0.0 or model is None:
        return prior_rgb.copy()
    kind = model["kind"]
    if kind == "tone_only":
        out = apply_3x1d(prior_rgb, model["curves"])
    elif kind == "anchored_lab_tone_chroma":
        lab = rgb2lab(prior_rgb)
        res = lab.copy()
        kx, ky = model["tone"]
        res[:, 0] = np.interp(np.clip(lab[:, 0], 0.0, 100.0), kx, ky)
        low, high = model["support"]
        clipped = np.clip(lab, low, high)
        rem = np.linalg.norm(lab - clipped, axis=1)
        rel = 1.0 / (1.0 + rem / 20.0)
        X = np.column_stack([np.ones(len(lab)), (clipped[:, 0] - 50.0) / 100.0, clipped[:, 1] / 100.0, clipped[:, 2] / 100.0])
        res[:, 1:] += rel[:, None] * (X @ model["coef"])
        res[:, 0] = np.clip(res[:, 0], 0.0, 100.0)
        out = np.clip(lab2rgb(res), 0.0, 1.0)
    else:
        toned = apply_3x1d(prior_rgb, model["curves"])
        lin = linearize(toned)
        X_lin = rgb_basis(lin, model["use_rpcc"])
        out = encode(X_lin @ model["M"])
    if strength < 1.0:
        lab0 = rgb2lab(prior_rgb)
        lab1 = rgb2lab(out)
        blended = lab0 + strength * (lab1 - lab0)
        blended[:, 0] = np.clip(blended[:, 0], 0.0, 100.0)
        return np.clip(lab2rgb(blended), 0.0, 1.0)
    return out


def fit_pa_dcr_with_loo(prior_rgb, ref_rgb, block_ids):
    """Zero-leakage 3-fold spatial-block LOO gating strictly inside blocks 0, 1, 2."""
    families = ("tone_only", "anchored_lab_tone_chroma", "als_ccm", "als_rpcc")
    strengths = (0.25, 0.5, 0.75, 1.0)
    unique_blocks = [b for b in (0, 1, 2) if np.sum(block_ids == b) >= 4]
    if len(unique_blocks) < 2:
        m = fit_pa_dcr_family(prior_rgb, ref_rgb, "anchored_lab_tone_chroma")
        return m, 0.5, "fallback_low_blocks"

    prior_lab = rgb2lab(prior_rgb)
    ref_lab = rgb2lab(ref_rgb)
    prior_de = np.linalg.norm(prior_lab - ref_lab, axis=1)
    prior_score = float(prior_de.mean() + 0.15 * np.quantile(prior_de, 0.9))

    best_score = prior_score
    best_cfg = ("prior", 0.0)

    for fam in families:
        oof_lab_full = np.zeros_like(ref_lab)
        oof_mask = np.zeros(len(prior_rgb), dtype=bool)
        for val_b in unique_blocks:
            tr = block_ids != val_b
            va = block_ids == val_b
            if tr.sum() < 8 or va.sum() < 2:
                continue
            m_fold = fit_pa_dcr_family(prior_rgb[tr], ref_rgb[tr], fam)
            out_va = apply_pa_dcr_family(prior_rgb[va], m_fold, 1.0)
            oof_lab_full[va] = rgb2lab(out_va)
            oof_mask |= va
        if oof_mask.sum() < 8:
            continue
        base_de_oof = prior_de[oof_mask]
        base_p90_oof = float(np.quantile(base_de_oof, 0.9))
        p0_oof = prior_lab[oof_mask]
        p1_oof = oof_lab_full[oof_mask]
        ref_oof = ref_lab[oof_mask]
        diff_oof = p1_oof - p0_oof
        for s in strengths:
            pred_lab = p0_oof + s * diff_oof if s < 1.0 else p1_oof
            de = np.linalg.norm(pred_lab - ref_oof, axis=1)
            mean_de = float(de.mean())
            p90_de = float(np.quantile(de, 0.9))
            if p90_de > base_p90_oof + 1.5:
                continue
            score = mean_de + 0.15 * p90_de
            if score < best_score - 0.15:
                best_score = score
                best_cfg = (fam, s)

    if best_cfg[1] == 0.0:
        return None, 0.0, "abstained_to_prior"
    final_model = fit_pa_dcr_family(prior_rgb, ref_rgb, best_cfg[0])
    return final_model, best_cfg[1], f"{best_cfg[0]}@{best_cfg[1]}"
