"""Small scene-conditioned CIELAB residual models for sRGB photographs."""
import numpy as np
from skimage.color import lab2rgb, rgb2lab

MODES = ("identity", "global", "context", "context_exif")
LAB_SCALE = np.array([50.,50.,50.])
LAB_ORIGIN = np.array([50.,0.,0.])


def context(rgb, exposure=None):
    """Return source-only scene descriptors from RGB in [0,1] and optional EXIF."""
    lab = rgb2lab(rgb.reshape(-1,3))
    light = lab[:,0]/100
    a,b = lab[:,1:].T/100
    q = np.quantile(light,[.1,.5,.9])
    neutral = (np.hypot(a,b)<.18) & (light>.1) & (light<.92)
    med_a,med_b = np.median(lab[neutral,1:],axis=0)/100 if neutral.any() else (0.,0.)
    result = [*q, med_a, med_b, np.mean(light<.18), np.mean(rgb.reshape(-1,3).max(axis=1)>.98)]
    if exposure is None:
        result += [0.,0.,0.]
    else:
        iso, seconds, f_number = exposure
        result += [np.log2(max(iso,1)/100),np.log2(max(seconds,1e-5)*100),
                   np.log2(max(f_number,1)/2)]
    return np.array(result, dtype=float)


def base_features(lab):
    l,a,b = ((lab-LAB_ORIGIN)/LAB_SCALE).T
    return np.column_stack((np.ones(len(l)),l,a,b,l*l,l*a,l*b))


def design(lab, descriptor, mode, center, scale):
    base = base_features(lab)
    if mode == "global":
        return base
    n = 7 if mode == "context" else len(center)
    v = np.clip((descriptor[:n]-center[:n])/scale[:n], -3, 3)
    modulated = base[:, :4, None] * v
    return np.column_stack((base, modulated.reshape(len(base), -1)))


def fit(rows, mode):
    if mode == "identity":
        return {"mode": mode}
    desc = np.stack([r["desc"] for r in rows])
    center = np.median(desc,axis=0)
    scale = np.maximum(np.std(desc,axis=0),.025)
    x = np.concatenate([design(r["src_lab"],r["desc"],mode,center,scale) for r in rows])
    y = np.concatenate([r["dst_lab"]-r["src_lab"] for r in rows])
    base_weights = np.concatenate([np.full(len(r["src_lab"]),1/len(r["src_lab"])) for r in rows])
    # Keep the common map weakly regularized and penalize context interactions more.
    reg = np.full(x.shape[1],.25)
    reg[0] = .05
    reg[7:] = 3.
    weights = base_weights
    for _ in range(4):
        matrix = np.linalg.solve(x.T@(x*weights[:,None])+np.diag(reg),x.T@(y*weights[:,None]))
        error = np.linalg.norm(x@matrix-y,axis=1)
        weights = base_weights*np.minimum(1.,7./np.maximum(error,.01))
    return {"mode":mode, "center":center.tolist(), "scale":scale.tolist(), "matrix":matrix.tolist()}


def apply_lab(lab, descriptor, model, strength=1.):
    if model["mode"] == "identity" or not np.any(strength):
        return lab.copy()
    x = design(lab, descriptor, model["mode"], np.asarray(model["center"]), np.asarray(model["scale"]))
    gain = strength if np.ndim(strength) == 0 else np.asarray([strength[0], strength[1], strength[1]])
    corrected = lab + gain*(x@np.asarray(model["matrix"]))
    corrected[:,0] = np.clip(corrected[:,0],0,100)
    return rgb2lab(lab2rgb(corrected))


def strength_for_scene(descriptor, policy):
    """Select lightness and chroma gains from nearby out-of-fold examples."""
    centered = (descriptor - policy["center"]) / policy["scale"]
    distances = np.linalg.norm(np.asarray(policy["examples"]) - centered, axis=1)
    neighbors = np.argsort(distances, kind="stable")[:policy["neighbors"]]
    if distances[neighbors[-1]] > policy["distance_limit"]:
        return [0., 0.]
    weights = 1 / (1 + distances[neighbors]**2)
    changes = np.asarray(policy["error_changes"])[neighbors]

    def choose_gains(risk_margin, risk_penalty):
        risky = changes + risk_penalty * np.maximum(changes - risk_margin, 0)
        expected = np.average(risky, axis=0, weights=weights)
        return policy["candidates"][int(np.argmin(expected))]

    gains = choose_gains(policy.get("risk_margin", 1.), policy["risk_penalty"])
    fallback = policy.get("weak_fallback")
    if any(gains) or fallback is None:
        return gains
    original_gains = choose_gains(fallback["risk_margin"], fallback["risk_penalty"])
    return [fallback["scale"] * gain for gain in original_gains]


def is_dark(descriptor):
    """Identify low-light inputs using source statistics available at inference."""
    return bool(descriptor[1]<.35 or descriptor[7]>=4)
