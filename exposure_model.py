"""Scene-level signed tone maps and conservative chroma correction."""
import numpy as np
from skimage.color import lab2rgb, rgb2lab

import scene_color


def regional_features(rgb, global_features):
    light = rgb2lab(rgb)[...,0] / 100
    h,w = light.shape
    rows,cols = np.indices(light.shape)
    center = ((rows+.5)/h >= .22) & ((rows+.5)/h <= .78) & ((cols+.5)/w >= .22) & ((cols+.5)/w <= .78)
    masks = (center, ~center, (rows+.5)/h < .33, (rows+.5)/h > .67)
    stats = []
    for mask in masks:
        region = light[mask]
        if not region.size:
            region = light.ravel()
        stats.extend(np.quantile(region, (.5,.9)))
    return np.concatenate((global_features,stats))


def tone_curve(lightness, shift):
    light = np.clip(lightness / 100,0,1)
    factor = np.exp(shift)
    return 100 * factor * light / (1 + light * (factor-1))


def tone_shift(features, params):
    scaled = np.clip((features-params["center"])/params["scale"],-3,3)
    amount = float(np.clip(params["coeff"][0]+scaled@params["coeff"][1:],-1.4,1.4))
    return 0. if abs(amount) < .06 else amount


def apply(lab, descriptor, model, method, tone_gain, chroma_gain, signed_shift):
    if not tone_gain and not chroma_gain:
        return lab.copy()
    if method == "residual":
        return scene_color.apply_lab(lab,descriptor,model,[tone_gain,chroma_gain])
    out = scene_color.apply_lab(lab,descriptor,model,[0,chroma_gain])
    out[:,0] = tone_curve(lab[:,0],signed_shift*tone_gain)
    return rgb2lab(lab2rgb(out))
