"""Build registered periocular crops from the two original LPS maps, offline.

Pixel polygons below use the 4096-square color source, upper-left origin.
Region assignments are conservative manual inspection, not anatomical labels
from the creator. Eye apertures, edited red spots and eyebrow hairs are masked.
"""

import hashlib
import json
from pathlib import Path

import numpy as np
from PIL import Image, ImageDraw, ImageFont
from scipy.ndimage import gaussian_filter


ROOT = Path(__file__).resolve().parent
COLOR_SIZE = 4096
HEIGHT_SIZE = 6000
RATIO = HEIGHT_SIZE / COLOR_SIZE
REGION_CLASSES = {
    "upper_lid_skin": (2, "#27a8ef"),
    "lower_lid_skin": (3, "#ffe04b"),
    "infraorbital_skin": (4, "#7dd375"),
    "temporal_skin": (5, "#aa81f0"),
    "medial_nasal_skin": (6, "#fa9a50"),
}

# On this UV layout the medial canthus lies to the right of the image-left eye.
LEFT = {
    "domain": [(1443,1241),(1511,1225),(1582,1178),(1645,1137),(1690,1120),(1765,1119),(1814,1123),(1875,1142),(1935,1151),(1982,1153),(1982,1460),(1443,1460)],
    "brow": [(1433,1206),(1484,1154),(1520,1100),(1560,1052),(1622,998),(1710,977),(1890,985),(1978,1018),(1980,1119),(1950,1137),(1903,1139),(1850,1118),(1809,1110),(1767,1115),(1714,1110),(1671,1121),(1626,1140),(1585,1166),(1528,1201),(1472,1228)],
    "aperture": [(1605,1201),(1615,1189),(1635,1178),(1664,1171),(1707,1166),(1750,1164),(1793,1167),(1832,1173),(1864,1182),(1880,1192),(1891,1205),(1893,1221),(1884,1237),(1863,1249),(1826,1256),(1777,1262),(1736,1264),(1695,1262),(1657,1257),(1634,1247),(1616,1233),(1607,1216)],
    "edited_medial_spot": [(1820,1198),(1832,1189),(1851,1185),(1870,1189),(1884,1200),(1885,1222),(1877,1236),(1859,1244),(1837,1243),(1821,1236),(1815,1221)],
    "upper_lid_skin": [(1612,1168),(1640,1147),(1687,1130),(1734,1123),(1777,1125),(1814,1131),(1843,1145),(1862,1162),(1866,1175),(1836,1167),(1793,1162),(1745,1159),(1705,1160),(1661,1166),(1626,1180),(1607,1188)],
    "lower_lid_skin": [(1625,1253),(1656,1265),(1692,1271),(1735,1271),(1780,1270),(1826,1263),(1862,1254),(1877,1247),(1862,1267),(1823,1281),(1778,1290),(1725,1298),(1684,1295),(1647,1283)],
    "infraorbital_skin": [(1540,1305),(1606,1297),(1671,1310),(1727,1320),(1782,1312),(1851,1289),(1897,1284),(1897,1337),(1867,1399),(1808,1432),(1709,1441),(1624,1420),(1545,1384)],
    "temporal_skin": [(1482,1243),(1534,1217),(1584,1198),(1595,1224),(1610,1253),(1635,1288),(1594,1292),(1547,1308),(1503,1337),(1477,1322)],
    "medial_nasal_skin": [(1912,1160),(1950,1159),(1970,1174),(1974,1225),(1963,1288),(1945,1330),(1911,1321),(1905,1287),(1897,1252),(1903,1224),(1905,1190)],
}

# Measured horizontally against both eyes. The right aperture is narrower and
# its temporal corner and upper rim lie a few pixels lower on this color map.
def point_right(x, y):
    return round(2220 + (1882 - x) * .94), round(y + 2 + .012 * (1830 - x))


def polygons(side):
    if side == "image_left":
        return {key: list(xy) for key, xy in LEFT.items()}
    return {key: [point_right(x, y) for x, y in xy] for key, xy in LEFT.items()}


def dimensions(points):
    a = np.asarray(points)
    lo, hi = a.min(axis=0), a.max(axis=0) + 1
    return [int(lo[0]), int(lo[1]), int(hi[0]), int(hi[1])]


def relative(points, bounds, ratio):
    return [(round(x * ratio - bounds[0]), round(y * ratio - bounds[1])) for x, y in points]


def label_mask(regions, bounds, ratio):
    mask = Image.new("L", (bounds[2]-bounds[0], bounds[3]-bounds[1]))
    draw = ImageDraw.Draw(mask)
    draw.polygon(relative(regions["domain"], bounds, ratio), fill=1)
    approved = np.asarray(mask).copy()
    for name, (label, _) in REGION_CLASSES.items():
        draw.polygon(relative(regions[name], bounds, ratio), fill=label)
    for name in ["brow", "aperture", "edited_medial_spot"]:
        draw.polygon(relative(regions[name], bounds, ratio), fill=0)
    arr = np.asarray(mask).copy()
    arr[approved == 0] = 0
    return arr


def digest(file):
    return hashlib.sha256(file.read_bytes()).hexdigest()


def preview_relief(height, valid):
    # Mask-aware local mean removes broad uncalibrated displacement. All gains
    # are for display and never affect the original normalized GPU payload.
    w = valid.astype(np.float32)
    smoothed = gaussian_filter(height*w, 9) / np.maximum(gaussian_filter(w, 9), 1e-6)
    high = (height - smoothed) * w
    lower, upper = np.percentile(high[valid], [1, 99])
    s = max(abs(lower), abs(upper), 1e-5)
    gray = np.uint8(127.5 + np.clip(high / s, -1, 1) * 126)
    dy, dx = np.gradient(gaussian_filter(high, .8))
    mag = np.hypot(dx, dy)
    interior = gaussian_filter(w, 3) > .999
    slope = max(np.percentile(mag[interior], 90), 1e-7)
    scale = np.tan(np.deg2rad(18.0)) / slope
    normals = np.stack([-dx * scale, dy * scale, np.ones_like(height)], axis=-1)
    normals /= np.linalg.norm(normals, axis=-1, keepdims=True)
    nrgb = np.uint8(np.clip((normals * .5 + .5)*255 + .5, 0, 255))
    gray[~valid] = 70
    nrgb[~valid] = [68,65,70]
    return Image.fromarray(gray), Image.fromarray(nrgb)


def chroma_ab(color):
    rgb = np.asarray(color, dtype=np.float32) / 255
    linear = np.where(rgb <= .04045, rgb/12.92, ((rgb+.055)/1.055)**2.4)
    xyz = linear @ np.array([[.4124564,.2126729,.0193339],
                             [.3575761,.7151522,.1191920],
                             [.1804375,.0721750,.9503041]], dtype=np.float32)
    xyz /= [.95047,1.,1.08883]
    epsilon = (6/29)**3
    fc = np.where(xyz > epsilon, np.cbrt(xyz), xyz/(3*(6/29)**2)+4/29)
    return np.stack([500*(fc[...,0]-fc[...,1]),200*(fc[...,1]-fc[...,2])], axis=-1)


def make_eye(side, color, height):
    pts = polygons(side)
    box = [1390,950,2000,1490] if side == "image_left" else [2090,950,2700,1490]
    hb = [int(np.floor(v*RATIO)) if i<2 else int(np.ceil(v*RATIO)) for i,v in enumerate(box)]
    pixels = np.asarray(height.crop(hb)).astype(np.uint16)
    field = pixels.astype("<f4") / np.float32(65535)
    labels = label_mask(pts, hb, RATIO)
    valid = labels > 0
    clabels = label_mask(pts, box, 1)
    ccrop = color.crop(box)
    ab = chroma_ab(ccrop)
    chroma_origin = np.median(ab[clabels>0], axis=0)
    name = side.replace("_", "-")
    field_name = f"{name}-height-f32le.bin"
    valid_name = f"{name}-valid-u8.bin"
    class_name = f"{name}-regions-u8.bin"
    field.tofile(ROOT/field_name)
    (valid.astype("u1") * np.uint8(255)).tofile(ROOT/valid_name)
    labels.tofile(ROOT/class_name)
    ccrop.save(ROOT/f"{name}-color.png")
    Image.fromarray(valid.astype("u1")*255).save(ROOT/f"{name}-valid.png")
    gray, normals = preview_relief(field, valid)
    gray.save(ROOT/f"{name}-relief-preview.png")
    normals.save(ROOT/f"{name}-normal-preview.png")

    outlines = ccrop.convert("RGBA")
    overlay = Image.new("RGBA", ccrop.size)
    brush = ImageDraw.Draw(overlay)
    brush.line(relative(pts["domain"] + pts["domain"][:1],box,1), fill="#c0ffbf", width=2)
    for key, (label, rgb) in REGION_CLASSES.items():
        p = relative(pts[key],box,1)
        brush.polygon(p, fill=rgb+"36", outline=rgb, width=2)
        cx, cy = np.mean(p, axis=0)
        brush.ellipse((cx-7,cy-7,cx+7,cy+7),fill=(16,20,18,210))
        brush.text((cx-3,cy-7),str(label),fill="white")
    for key in ["brow", "aperture", "edited_medial_spot"]:
        p = relative(pts[key],box,1)
        brush.polygon(p,fill="#da274742",outline="#e53f55",width=2)
    outlines.alpha_composite(overlay)
    outlines.convert("RGB").save(ROOT/f"{name}-annotated.png")

    output_dir = ROOT/"patches"
    output_dir.mkdir(exist_ok=True)
    details = {}
    for key, (label, _) in REGION_CLASSES.items():
        bb = dimensions(pts[key]); hbb = dimensions([(round(x*RATIO),round(y*RATIO)) for x,y in pts[key]])
        crop = color.crop(bb).convert("RGBA")
        sub_color = clabels[bb[1]-box[1]:bb[3]-box[1],bb[0]-box[0]:bb[2]-box[0]]
        crop.putalpha(Image.fromarray(np.uint8(sub_color==label)*255))
        base = f"patches/{name}-{key}"
        crop.save(ROOT/(base+"-color.png"))
        height.crop(hbb).save(ROOT/(base+"-height16.png"))
        sub_labels = labels[hbb[1]-hb[1]:hbb[3]-hb[1], hbb[0]-hb[0]:hbb[2]-hb[0]]
        Image.fromarray(np.uint8(sub_labels==label)*255).save(ROOT/(base+"-mask.png"))
        region = field[labels == label]
        regional_ab = ab[clabels==label]
        ab50 = np.median(regional_ab,axis=0)
        details[key] = {
            "class": label, "polygon4096": pts[key],
            "polygonUV_image_top_left": [[round(x/COLOR_SIZE,7),round(y/COLOR_SIZE,7)] for x,y in pts[key]],
            "colorRect4096": bb, "heightRect6000": hbb,
            "heightMeanNormalized": float(region.mean(dtype=np.float64)),
            "heightValidTexels": int(region.size),
            "chromaMedianDeltaAB_vsEye": np.round(ab50-chroma_origin,3).tolist(),
            "chromaWithinZoneIQR_AB": np.round(np.percentile(regional_ab,75,axis=0)-np.percentile(regional_ab,25,axis=0),3).tolist(),
            "colorRGBA": base+"-color.png","height16": base+"-height16.png","heightMask":base+"-mask.png",
        }
    raw_anchors={"medial":[1880,1218],"temporal":[1620,1208]}
    if side=="image_right":
        raw_anchors={key:list(point_right(*xy)) for key,xy in raw_anchors.items()}
    return {
        "atlasSide": side, "width": field.shape[1], "height": field.shape[0],
        "sourceRect6000": hb, "sourceUV": [v/HEIGHT_SIZE for v in hb],
        "sourceUVConvention": "normalized crop edge coordinates [left,top,right,bottom], top-left image origin",
        "colorRect4096":box, "colorSourceUV": [v/COLOR_SIZE for v in box],
        "heightFloat32": field_name, "validUint8":valid_name,"regionsUint8":class_name,
        "mean": float(field[valid].mean(dtype=np.float64)),
        "meanIncludes": "valid mask only", "validFraction": float(valid.mean()),
        "rangeValid":[float(field[valid].min()),float(field[valid].max())],
        "sha256":{f:digest(ROOT/f) for f in [field_name,valid_name,class_name]},
        "landmarkApprox4096": raw_anchors,
        "maskPolygons4096":{key:pts[key] for key in ["domain","brow","aperture","edited_medial_spot"]},
        "zones":details,
        "color": f"{name}-color.png", "annotated": f"{name}-annotated.png",
        "reliefPreview": f"{name}-relief-preview.png", "normalPreview":f"{name}-normal-preview.png",
    }


def overview(eyes):
    size=(1220,696)
    out=Image.new("RGB",size,"#202528")
    draw=ImageDraw.Draw(out)
    font=ImageFont.truetype("segoeui.ttf",15)
    small=ImageFont.truetype("segoeui.ttf",13)
    w,h=300,260
    draw.text((9,5),"LPS / periorbital skin in the original UV atlas",font=font,fill="white")
    for j,eye in enumerate(eyes.values()):
        row=32+j*300
        draw.text((10,row),f"{eye['atlasSide']}   |   4K color, 6K 16-bit displacement",font=small,fill="#dae6e6")
        for col,(key,text) in enumerate([("color","Source color"),("annotated","Skin zones + exclusions"),("reliefPreview","Masked band-pass height"),("normalPreview","Derived normals, visual gain")]):
            x=6+304*col
            thumb=Image.open(ROOT/eye[key]).convert("RGB")
            thumb.thumbnail((w,h),Image.Resampling.LANCZOS)
            out.paste(thumb,(x,row+22))
            draw.text((x+3,row+h+21),text,font=small,fill="#e3eeee")
    draw.text((10,635),"2  Upper lid skin      3  Lower lid skin      4  Infraorbital      5  Temporal      6  Medial nasal      |      Red: artificial aperture / red spots / brow hair",font=small,fill="#e4eded")
    draw.text((10,660),"Lee Perry-Smith / Infinite-Realities, CC BY 3.0. Atlas conversion: Morgan McGuire and Guedis Cardenas. Manual regions and previews are derivatives.",font=small,fill="#afc2c4")
    out.save(ROOT/"periocular-regions.png")


def main():
    color=Image.open(ROOT/"lambertian.jpg").convert("RGB")
    height=Image.open(ROOT/"bump.png")
    assert color.size==(4096,4096) and height.size==(6000,6000) and height.mode=="I;16"
    eyes={key:make_eye(key,color,height) for key in ["image_left","image_right"]}
    report={
        "version":1,"source":"Lee Perry-Smith / Infinite-Realities, LPS Head",
        "scanCollection":"https://casual-effects.com/g3d/data10/",
        "sourceZIP":"https://casual-effects.com/g3d/data10/research/model/lpshead/lpshead.zip",
        "license":"CC BY 3.0 Unported","licenseURL":"https://creativecommons.org/licenses/by/3.0/",
        "derivation":"Manual exclusion masks and regional crops. Raw height decoded directly from the original 16-bit grayscale PNG without rescaling or interpolation.",
        "heightFormat":"One IEEE754 Float32 little-endian per pixel, original uint16 / 65535, top-to-bottom row major, no header, no color transfer, physical scale unknown.",
        "maskFormat":"UInt8 row major with same width, height and rows. valid equals 255 in accepted skin, 0 elsewhere. Class 0 excluded, 1 surrounding skin, 2 upper, 3 lower, 4 infraorbital, 5 temporal, 6 medial nasal.",
        "chromaStats":"Each region's median CIE L*a*b* a*,b* relative to the median of the same eye's valid skin; approximate uncalibrated sRGB/D65 decode. Luminance and absolute donor color are deliberately omitted.",
        "uvInstruction":"For a conventional bottom-left UV in the source head, set source=(u,1-v), crop=(source-sourceUV.xy)/(sourceUV.zw-sourceUV.xy). A Three DataTexture with flipY=false and the supplied row order samples this crop directly. Use NoColorSpace. Sample masks nearest or compare a separately filtered coverage; never clamp excluded aperture into a skin donor.",
        "targetInstruction":"The eye lab skinBind is [canonical nasal-to-temporal x mm, open restY mm, signed distance from the rim mm]. It is not the donor UV. Register medial/temporal directions and destination tissue bands once. The open source donor has no measured closed-lid center: map exposed outer-upper-lid tissue and let it follow the upper eyelid through closure; keep broad folds, wet rim and lash geometry independent.",
        "previewNotes":"Normal RGB and gray are contrast-adjusted visualization only. Raw float height carries the original integer information. Both maps have artwork in the eye aperture. Neither measures the target identity, absolute tissue height, or specular roughness.",
        "eyes":eyes,
    }
    (ROOT/"regions.json").write_text(json.dumps(report,ensure_ascii=False,indent=2)+"\n",encoding="utf-8")
    overview(eyes)
    for side,eye in eyes.items():
        print(side,eye["width"],eye["height"],"valid",round(eye["validFraction"],3),"mean",round(eye["mean"],6))


if __name__=="__main__":
    main()
