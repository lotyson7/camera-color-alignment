"""CPU CLI to calibrate two camera views or apply a trained color mapping."""
import argparse
from io import BytesIO
import json
from pathlib import Path
import sys

import cv2 as cv
import numpy as np
from PIL import Image, ImageCms, ImageFilter, ImageOps
from skimage.color import lab2rgb, rgb2lab

import exposure_model
import pair_model
import scene_color

SRGB = ImageCms.ImageCmsProfile(ImageCms.createProfile("sRGB"))


def read_srgb(path):
    with Image.open(path) as file:
        image = ImageOps.exif_transpose(file)
        exif = image.getexif().get_ifd(34665)
        icc = image.info.get("icc_profile")
        if icc:
            profile = ImageCms.ImageCmsProfile(BytesIO(icc))
            image = ImageCms.profileToProfile(image, profile, SRGB, outputMode="RGB")
        else:
            image = image.convert("RGB")
    return image, exif


def align_samples(source, reference):
    """Match views and sample only structurally consistent corresponding patches."""
    images = []
    detector = cv.SIFT_create(2500, contrastThreshold=.015)
    equalize = cv.createCLAHE(2., (8,8))
    for image in (source, reference):
        image = image.copy()
        image.thumbnail((1050,1050))
        rgb = np.asarray(image)
        gray = cv.cvtColor(rgb, cv.COLOR_RGB2GRAY)
        coords, descriptors = detector.detectAndCompute(equalize.apply(gray),None)
        images.append((rgb,gray,coords,descriptors))
    src, gray, kp, desc = images[0]
    ref, ref_gray, ref_kp, ref_desc = images[1]
    if desc is None or ref_desc is None or min(len(desc),len(ref_desc))<12:
        raise ValueError("Too few image features to establish correspondence")
    matcher = cv.BFMatcher()
    def good(a,b):
        return {m.queryIdx:m.trainIdx for m,n in matcher.knnMatch(a,b,k=2)
                if m.distance < .76*n.distance}
    forward,backward=good(desc,ref_desc),good(ref_desc,desc)
    matches=[(i,j) for i,j in forward.items() if backward.get(j)==i]
    if len(matches)<12:
        raise ValueError("Too few mutual correspondences")
    points=np.float32([kp[i].pt for i,_ in matches])
    targets=np.float32([ref_kp[j].pt for _,j in matches])
    matrix,mask=cv.findHomography(points,targets,cv.RANSAC,3,maxIters=1500)
    if matrix is None or mask.sum()<12 or mask.mean()<.45:
        raise ValueError("Geometric alignment did not reach the consistency threshold")
    hull=cv.convexHull(points[mask.ravel()>0])
    if cv.contourArea(hull)<1500:
        raise ValueError("Correspondence support is too small")
    height,width=gray.shape
    size=width,height
    flags=cv.INTER_LINEAR|cv.WARP_INVERSE_MAP
    aligned=cv.warpPerspective(ref,matrix,size,flags=flags)
    aligned_gray=cv.warpPerspective(ref_gray,matrix,size,flags=flags)
    positions,colors,targets=[],[],[]
    for y in range(12,height-12,14):
        for x in range(12,width-12,14):
            if cv.pointPolygonTest(hull,(x,y),True)<8:
                continue
            patch=np.s_[y-5:y+6,x-5:x+6]
            a,b=gray[patch].ravel(),aligned_gray[patch].ravel()
            if min(a.std(),b.std())<2 or np.corrcoef(a,b)[0,1]<.75:
                continue
            a,b=np.median(src[patch],axis=(0,1)),np.median(aligned[patch],axis=(0,1))
            if min(a.mean(),b.mean())<=9 or max(a.max(),b.max())>=250:
                continue
            positions.append((x,y))
            colors.append(a)
            targets.append(b)
    if not positions:
        raise ValueError("No reliable color patches after alignment")
    return np.array(colors)/255,np.array(targets)/255,pair_model.spatial_blocks(np.array(positions),size)


def descriptor(image, exif):
    small=image.copy()
    small.thumbnail((140,140))
    exposure=tuple(float(exif.get(tag,default) or default)
                   for tag,default in ((34855,100),(33434,.01),(33437,2)))
    return scene_color.context(np.asarray(small)/255.,exposure)


def exposure_descriptor(image, global_features):
    small=image.copy()
    small.thumbnail((140,140))
    return exposure_model.regional_features(np.asarray(small)/255.,global_features)


def correction(rgb, bundle):
    if bundle["strength"]==0:
        return rgb.copy()
    lab=rgb2lab(rgb)
    if bundle["type"]=="pair":
        corrected=pair_model.predict_lab(lab,bundle["model"],bundle["strength"])
    elif bundle["type"]=="regional_scene":
        corrected=exposure_model.apply(lab,np.asarray(bundle["descriptor"]),bundle["model"],
                                       bundle["method"],*bundle["strength"],bundle["signed_shift"])
    else:
        corrected=scene_color.apply_lab(lab,np.asarray(bundle["descriptor"]),bundle["model"],
                                        bundle["strength"])
    return lab2rgb(corrected)


def bake_lut(bundle,size=33):
    axis=np.linspace(0,1,size)
    b,g,r=np.meshgrid(axis,axis,axis,indexing="ij")
    colors=np.column_stack((r.ravel(),g.ravel(),b.ravel()))
    table=correction(colors,bundle)
    return ImageFilter.Color3DLUT(size, table.ravel().tolist())


def render(image,bundle,*,lut_size=33):
    if bundle["strength"]==0:
        return image.copy()
    if lut_size:
        return image.filter(bake_lut(bundle,lut_size))
    rgb=np.asarray(image)
    target=np.empty_like(rgb)
    for j in range(0,image.height,64):
        block=rgb[j:j+64]
        converted=correction(block.reshape(-1,3)/255.,bundle)
        target[j:j+64]=np.uint8(np.rint(255*converted.reshape(block.shape)))
    return Image.fromarray(target)


def write_cube(path,lut):
    with path.open("w",encoding="ascii") as stream:
        stream.write(f'TITLE "Camera Color Alignment"\nLUT_3D_SIZE {lut.size[0]}\n')
        for rgb in np.asarray(lut.table).reshape(-1,3):
            stream.write(" ".join(f"{x:.7f}" for x in rgb)+"\n")


def apply_pair(args, source):
    reference,_=read_srgb(args.reference)
    try:
        source_colors,target_colors,folds=align_samples(source,reference)
        comparison=pair_model.compare(source_colors,target_colors,folds)
    except ValueError as exc:
        comparison={"status":"insufficient","reason":str(exc)}
    if comparison["status"]!="scored":
        return {"type":"pair","model":{"kind":"identity"},"strength":0.}, comparison
    return {"type":"pair","model":comparison["model"],"strength":comparison["strength"]}, comparison


def apply_scene(args,source,exif):
    metadata=json.loads(args.model.read_text(encoding="utf-8"))
    lens=args.lens or f"{float(exif.get(37386,0))}"
    if lens not in metadata["lenses"]:
        raise ValueError("Source camera/lens is unsupported by this model. Use the pair command or specify the matching lens.")
    calibrated=metadata["lenses"][lens]
    desc=descriptor(source,exif)
    if "regional_exposure" in calibrated:
        profile=calibrated["regional_exposure"]
        method,tone,chroma=profile["choices"][str(scene_color.is_dark(desc))]
        features=exposure_descriptor(source,desc) if profile["spatial"] else desc
        shift=exposure_model.tone_shift(features,profile["tone"])
        gains=[tone,chroma]
        if not any(gains):
            return {"type":"scene","strength":0.}, {"lens":lens,"mode":"identity","strength":0.}
        bundle={"type":"regional_scene","model":profile["color"],"strength":gains,
                "descriptor":desc.tolist(),"method":method,"signed_shift":shift}
        return bundle, {"lens":lens,"mode":method,"strength":gains,
                        "signed_lightness_shift":shift*tone if method=="anchored" else None}
    mode,strength=calibrated["choices"][str(scene_color.is_dark(desc))]
    if "policy" in calibrated:
        factors=scene_color.strength_for_scene(desc,calibrated["policy"])
        gains=[strength*factor for factor in factors]
        strength=gains if any(gains) else 0.
    return {"type":"scene","model":calibrated["models"][mode],"strength":strength,
            "descriptor":desc.tolist()}, {"lens":lens,"mode":mode,"strength":strength}


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    commands=parser.add_subparsers(dest="command",required=True)
    pair=commands.add_parser("pair",help="Fit from a same-scene pair")
    pair.add_argument("source",type=Path)
    pair.add_argument("reference",type=Path)
    scene=commands.add_parser("scene",help="Apply a trained model without a reference")
    scene.add_argument("source",type=Path)
    scene.add_argument("--model",type=Path,required=True)
    scene.add_argument("--lens")
    for command in (pair,scene):
        command.add_argument("output",type=Path)
        command.add_argument("--report",type=Path)
        command.add_argument("--cube",type=Path)
        command.add_argument("--lut-size",type=int,choices=(0,17,33,65),default=33)
    args=parser.parse_args()
    try:
        inputs={args.source.resolve()}
        inputs.add((args.reference if args.command=="pair" else args.model).resolve())
        outputs=[p.resolve() for p in (args.output,args.report,args.cube) if p]
        if inputs.intersection(outputs) or len(set(outputs))!=len(outputs):
            raise ValueError("Output and sidecar paths must be distinct from inputs and one another")
        source,exif=read_srgb(args.source)
        bundle,audit=apply_pair(args,source) if args.command=="pair" else apply_scene(args,source,exif)
        output=render(source,bundle,lut_size=args.lut_size)
        icc=SRGB.tobytes()
        output.save(args.output,icc_profile=icc,quality=95)
        if args.cube:
            write_cube(args.cube,bake_lut(bundle,args.lut_size or 33))
        report={"applied_strength":bundle["strength"],"audit":audit}
        if args.report:
            args.report.write_text(json.dumps(report,indent=2),encoding="utf-8")
        print(json.dumps(report))
    except (ValueError,OSError) as exc:
        print(str(exc),file=sys.stderr)
        return 1
    return 0


if __name__=="__main__":
    raise SystemExit(main())

