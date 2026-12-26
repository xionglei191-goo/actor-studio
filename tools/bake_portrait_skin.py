"""Adapt the host's own MetaHuman skin maps to the studio portrait."""

import argparse
import json
from pathlib import Path

import cv2
import numpy as np
from PIL import Image


# MetaHuman's T_Pores_RegionMask encodes anatomical regions as palette values.
# Entries are changes in CIELAB L*, a*, b*, spot contrast correction and
# linear roughness. The vermilion surface pass below also adjusts lip reflectance.
REGIONS = {
    (0, 0, 0):     (0, 0, 0, 0, 0),
    (125, 0, 0):   (-3.8, 1.8, -3.7, .14, -.018),   # forehead
    (60, 0, 0):    (-1.8, 1.1, -3.0, .16, -.022),   # glabella
    (0, 60, 0):    (0, .2, -1.8, .05, 0),           # eyelids
    (0, 190, 0):   (.9, -.5, -5.9, .42, .010),      # cheeks
    (0, 255, 0):   (-1.5, 1.1, -1.8, .24, -.038),   # nose
    (0, 0, 60):    (.35, -.4, -3.5, .08, -.006),    # philtrum
    (0, 0, 190):   (0, 0, 0, 0, 0),                  # lips
    (190, 0, 0):   (1.3, -1.5, -7.6, .24, -.006),   # chin
    (0, 0, 255):   (0, .3, -3.0, .08, 0),           # ears
    (0, 125, 0):   (.8, -1.0, -5.4, .21, .002),     # temples, jaw, scalp
    (255, 0, 0):   (.4, -.8, -4.3, .04, .003),      # neck
    (0, 0, 125):   (0, 0, 0, 0, 0),                  # body connection
}

T_ZONE_DETAIL = {(125, 0, 0): .65, (60, 0, 0): .40, (0, 255, 0): .34}
# Fine adjustments from the two-sided studio/photo comparison, in CIELAB.
PORTRAIT_TONE = {
    (125, 0, 0): (-4.4, -1.4, -3.0), (60, 0, 0): (-3.1, -.9, -1.0),
    (0, 190, 0): (-2.8, -2.5, -1.1), (0, 255, 0): (-3.3, .2, 1.5),
    (190, 0, 0): (1.7, -2.4, -.4), (0, 125, 0): (-1.0, -.7, -.3),
}
COMPLEXION_REGIONS = {
    (0, 190, 0): 1, (0, 255, 0): 1, (190, 0, 0): 1,
    (125, 0, 0): 1, (60, 0, 0): .96, (0, 125, 0): .93,
    (0, 0, 60): 1,  # skin above the upper lip
}
PROFILE = Path(__file__).resolve().parents[1] / "ue5/ActorStudioUE/Staging/PortraitSkin/profile.json"


def smoothstep(low, high, values):
    unit = np.clip((values - low) / (high - low), 0, 1)
    return unit * unit * (3 - 2 * unit)


def eye_apertures(palette):
    height, width = palette.shape[:2]
    row, col = np.ogrid[:height, :width]
    slits = ((palette.max(axis=2) < 20) & (row > .31*height) & (row < .43*height)
             & (col > .25*width) & (col < .75*width))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(slits.astype(np.uint8))
    # The glabella contains a few isolated texels with the same palette value.
    openings = [i for i in range(1, len(stats)) if stats[i, cv2.CC_STAT_AREA] > .00035*height*width]
    return labels, stats, openings


def tone_lash_roots(rgb, region_path, strength=.78):
    """Neutralize pigment at the upper lash roots following the two UV openings."""
    palette = np.asarray(Image.open(region_path).convert("RGB"))
    h, w = palette.shape[:2]
    y = np.arange(h, dtype=np.float32)[:, None]
    labels, stats, openings = eye_apertures(palette)
    weight = np.zeros((h, w), np.float32)
    for index in openings:
        left, top, width, height, _ = stats[index]
        opening = labels[top:top+height, left:left+width] == index
        first = np.argmax(opening, axis=0).astype(np.float32) + top
        edge = cv2.GaussianBlur(first[None, :], (0, 0), .0014*w)[0]
        px = np.arange(width, dtype=np.float32)
        outer = (px+.5) / width if left > w/2 else 1-(px+.5)/width
        corners = smoothstep(.02, .36, outer) * (1-smoothstep(.91, 1., outer))
        # Allow for the stronger pigmentation toward the outer third and
        # follow the arched root line onto the mobile upper lid.
        depth = edge[None, :] - y
        width_px = w * (.0021 + .0029*outer)
        roots = np.exp(-.5*(np.maximum(depth, 0)/width_px)**2)
        last = top + height-1 - np.argmax(opening[::-1], axis=0)
        gap = np.maximum(1., last-edge)
        # The upper row of follicles lies roughly one palette texel inside
        # the aperture. Fade on its upper-facing margin before the lower lid.
        skin_side = 1 - smoothstep(.24, .64, -depth/gap[None, :])
        weight[:, left:left+width] = roots * corners * skin_side
    alpha = cv2.resize(weight, (rgb.shape[1], rgb.shape[0]), interpolation=cv2.INTER_LINEAR)
    active = alpha > .009
    result = rgb.copy()
    if active.any():
        sample = rgb[active].reshape(-1, 1, 3).astype(np.float32) / 255
        lab = cv2.cvtColor(sample, cv2.COLOR_RGB2Lab)
        a = (strength*alpha[active]).reshape(-1, 1)
        lab[:, :, 0] *= 1 - .40*a
        lab[:, :, 1] += a * .94 * (-4.8-lab[:, :, 1])
        lab[:, :, 2] += a * .96 * (-6.4-lab[:, :, 2])
        restored = cv2.cvtColor(lab, cv2.COLOR_Lab2RGB)
        result[active] = np.rint(255*np.clip(restored[:, 0], 0, 1)).astype(np.uint8)
    return result


def adjustment_fields(region_path):
    regions = np.asarray(Image.open(region_path).convert("RGB"), dtype=np.float32)
    h, w = regions.shape[:2]
    best = np.full((h, w), np.inf, dtype=np.float32)
    fields = np.zeros((h, w, 7), dtype=np.float32)
    lateral_face = np.zeros((h, w), dtype=np.float32)
    complexion = np.zeros((h, w), dtype=np.float32)
    tone = np.zeros((h, w, 3), dtype=np.float32)
    orbital = np.zeros((h, w), dtype=bool)
    for color, adjustment in REGIONS.items():
        distance = np.sum((regions - np.array(color, dtype=np.float32)) ** 2, axis=2)
        closer = distance < best
        neck_or_body = color in ((255, 0, 0), (0, 0, 125))
        fields[closer] = (*adjustment, T_ZONE_DETAIL.get(color, 0), neck_or_body)
        lateral_face[closer] = color in ((0, 190, 0), (0, 125, 0))
        complexion[closer] = COMPLEXION_REGIONS.get(color, 0)
        tone[closer] = PORTRAIT_TONE.get(color, (0, 0, 0))
        orbital[closer] = color == (0, 60, 0)
        best[closer] = distance[closer]
    x = np.linspace(-.5, .5, w, dtype=np.float32)
    y = np.linspace(0, 1, h, dtype=np.float32)
    jaw = lateral_face * smoothstep(.51, .66, y[:, None]) * smoothstep(.10, .24, np.abs(x))
    fields[:, :, :3] += jaw[:, :, None] * np.array([1.4, -1.9, -3.0], dtype=np.float32)
    fields = cv2.GaussianBlur(fields, (0, 0), w * .009)
    # Fade facial grading into the same linear tint used by the body material.
    neck = 1 - smoothstep(.72, .88, y)
    fields[:, :, :6] *= neck[:, None, None]
    fields[:, :, 6] = np.maximum(fields[:, :, 6], 1 - neck[:, None])
    # The orbital palette extends down onto the upper cheek. Follow the actual
    # lower lid edge in each UV column to reach that skin without crossing the lid.
    row, col = np.ogrid[:h, :w]
    labels, stats, openings = eye_apertures(regions)
    eye_slits = np.isin(labels, openings)
    lower_edge = np.where(eye_slits, row, -1).max(axis=0)
    samples = np.flatnonzero(lower_edge >= 0)
    if samples.size:
        below_lid = row - np.interp(np.arange(w), samples, lower_edge[samples])
        complexion[orbital] = smoothstep(.0025*w, .012*w, below_lid)[orbital]
        # Fade the warm infraorbital pigment correction by distance from each
        # eye opening. The wet margin and the upper lid have separate colors.
        for index in openings:
            start, _, width, _, _ = stats[index]
            opening = labels == index
            gap = cv2.distanceTransform((~opening).astype(np.uint8), cv2.DIST_L2, 5)
            along = smoothstep(start-.010*w, start+.012*w, col)
            along *= 1 - smoothstep(start+width-.012*w, start+width+.010*w, col)
            socket = along * smoothstep(.0005*w, .0025*w, gap) * (1 - smoothstep(.012*w, .044*w, gap))
            fields[:, :, :3] += socket[:, :, None] * np.array([-1.1, -2.4, -3.0], np.float32)
            lower = socket * smoothstep(-.005*w, .005*w, below_lid)
            fields[:, :, :3] += lower[:, :, None] * np.array([-3.35, -4.05, -6.0], np.float32)
            rim = lower * (1 - smoothstep(.0028*w, .009*w, gap))
            fields[:, :, :3] += rim[:, :, None] * np.array([-3.2, -2.6, -3.0], np.float32)
    # Inset the correction from the seams around the eyes, lips, ears and neck.
    distance = cv2.distanceTransform((complexion > 0).astype(np.uint8), cv2.DIST_L2, 5)
    complexion = cv2.GaussianBlur(complexion, (0, 0), w * .003) * smoothstep(w * .002, w * .012, distance)
    complexion *= (smoothstep(.11, .18, y) * (1 - smoothstep(.69, .75, y)))[:, None]
    complexion *= 1 - smoothstep(.33, .42, np.abs(x))
    fields[:, :, :3] += cv2.GaussianBlur(tone, (0, 0), w * .016) * complexion[:, :, None]
    return fields, complexion


def pigment_contrast(surround, center):
    delta_l, delta_a, delta_b = cv2.split(surround - center)
    return np.maximum(delta_l - .85 * delta_a - .28 * delta_b, -2.1 * delta_a + .4 * delta_l)


def clean_complexion(rgb, region):
    """Replace concentrated red/brown pigment with the tone of nearby clear skin."""
    h, w = rgb.shape[:2]
    scale = w / 2048
    lab = cv2.cvtColor(rgb.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    y, x = np.ogrid[:h, :w]
    nostrils = (x > .39*w) & (x < .61*w) & (y > .46*h) & (y < .55*h) & (lab[:, :, 0] < 38)
    distance = cv2.distanceTransform((~nostrils).astype(np.uint8), cv2.DIST_L2, 5)
    allowed = cv2.resize(region, (w, h), interpolation=cv2.INTER_LINEAR) * smoothstep(5*scale, 20*scale, distance)
    mid = cv2.GaussianBlur(lab, (0, 0), 1.35*scale)
    broad = cv2.GaussianBlur(mid, (0, 0), 17*scale)
    clean = allowed * (1 - .95 * smoothstep(.45, 3.4, pigment_contrast(broad, mid)))
    total = cv2.GaussianBlur(clean, (0, 0), 14*scale)
    nearby = cv2.GaussianBlur(mid * clean[:, :, None], (0, 0), 14*scale)
    nearby /= np.maximum(total[:, :, None], 1e-4)
    nearby[total <= .09] = mid[total <= .09]
    score = pigment_contrast(nearby, mid)
    weight = smoothstep(.32, 2.7, score) * allowed
    detail = (lab - mid) * (1 - .58 * smoothstep(1.75, 6, score))[:, :, None]
    corrected = lab + weight[:, :, None] * (nearby + detail - lab)
    # Small pale islands can also stand out in the studio lights. Correct only
    # their middle frequencies so the surrounding pore pattern stays continuous.
    center = cv2.GaussianBlur(corrected, (0, 0), 1.35*scale)
    surround = cv2.GaussianBlur(center, (0, 0), 10*scale)
    pale = smoothstep(.70, 2.1, center[:, :, 0] - surround[:, :, 0]) * allowed
    corrected += (.86 * pale[:, :, None]) * (surround - center)
    output = rgb.copy()
    used = (weight > .001) | (pale > .001)
    converted = cv2.cvtColor(corrected, cv2.COLOR_Lab2RGB)
    output[used] = np.rint(255 * np.clip(converted[used], 0, 1)).astype(np.uint8)
    relief_sites = np.maximum(smoothstep(3.4, 7.8, score) * allowed, pale)
    return output, relief_sites, allowed


def clean_raised_marks(normal_source, sites, allowed):
    """Soften compact relief while retaining directional folds and native pore detail."""
    packed = np.array(Image.open(normal_source).convert("RGB"))
    h, w = sites.shape
    scale = w / 2048
    xy = cv2.resize(packed[:, :, :2], (w, h), interpolation=cv2.INTER_AREA).astype(np.float32) / 127.5 - 1
    band = cv2.GaussianBlur(xy, (0, 0), 1.35*scale) - cv2.GaussianBlur(xy, (0, 0), 7.5*scale)
    radius = max(1, round(4*scale))
    rim = cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (2*radius + 1, 2*radius + 1))
    amplitude = cv2.dilate(np.linalg.norm(band, axis=2), rim)
    support = cv2.GaussianBlur(cv2.dilate(sites, rim), (0, 0), 1.65*scale) * allowed
    # A light-colored or unpigmented bump can throw a shadow as the head
    # turns. Select compact changes of slope, excluding long creases.
    dx, dy = cv2.split(band)
    tensor = cv2.merge((dx*dx, dy*dy, dx*dy))
    xx, yy, xy = cv2.split(cv2.GaussianBlur(tensor, (0, 0), 3.3*scale))
    energy = np.sqrt(xx + yy)
    isotropy = 1 - np.sqrt((xx-yy)**2 + 4*xy**2) / (xx + yy + 1e-7)
    excess = energy - cv2.GaussianBlur(energy, (0, 0), 12*scale)
    compact = smoothstep(.0035, .014, excess) * smoothstep(.32, .68, isotropy)
    compact *= smoothstep(.027, .059, energy) * allowed
    repair = np.maximum(support * smoothstep(.053, .112, amplitude), compact)
    correction = band * (.90 * repair)[:, :, None]
    # Correct only the coarse slope. The native 4K pore detail remains in the original channels.
    offset = cv2.resize(correction, (packed.shape[1], packed.shape[0]), interpolation=cv2.INTER_LINEAR)
    offset = np.rint(offset * 127.5).astype(np.int16)
    changed = np.any(offset != 0, axis=2)
    cleaned = np.clip(packed[changed, :2].astype(np.int16) - offset[changed], 0, 255).astype(np.uint8)
    packed[changed, :2] = cleaned
    tangent_xy = cleaned.astype(np.float32) / 127.5 - 1
    z = np.sqrt(np.maximum(0, 1 - np.sum(tangent_xy*tangent_xy, axis=1)))
    packed[changed, 2] = np.rint((z + 1) * 127.5).astype(np.uint8)
    return packed, repair


def lip_island(palette):
    height, width = palette.shape[:2]
    row, col = np.ogrid[:height, :width]
    r, g, b = cv2.split(palette)
    region = ((r < 35) & (g < 35) & (b > 155) & (b < 225)
              & (col > .31*width) & (col < .69*width)
              & (row > .48*height) & (row < .69*height))
    _, labels, stats, _ = cv2.connectedComponentsWithStats(region.astype(np.uint8))
    if len(stats) < 2:
        raise ValueError("Lip region missing from the MetaHuman palette")
    label = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    left, top, span, depth, area = stats[label]
    if area < .006*width*height:
        raise ValueError("Unexpected lip UV coverage")
    return (labels == label).astype(np.uint8), (left, top, span, depth)


def lip_surface(region_path, shape):
    """Locate the vermilion and its upper/lower axis in the host's authored UVs."""
    palette = np.asarray(Image.open(region_path).convert("RGB"))
    height, width = palette.shape[:2]
    mask, (left, top, span, depth) = lip_island(palette)
    rx = shape[1] / width
    ry = shape[0] / height
    x0, x1 = round((left-2)*rx), round((left+span+2)*rx)
    y0, y1 = round((top-2)*ry), round((top+depth+2)*ry)
    # Pixel-center mapping puts the same boundary on the color and roughness maps.
    xx, yy = np.meshgrid((np.arange(x0, x1, dtype=np.float32)+.5)/rx-.5,
                         (np.arange(y0, y1, dtype=np.float32)+.5)/ry-.5)
    inner_distance = cv2.distanceTransform(mask, cv2.DIST_L2, 5)
    weight = cv2.remap(inner_distance, xx, yy, cv2.INTER_LINEAR)
    weight = smoothstep(.0010*width, .007*width, weight)
    columns = mask[top:top+depth, left:left+span]
    upper = top + np.argmax(columns, axis=0).astype(np.float32)
    lower = top+depth-1 - np.argmax(columns[::-1], axis=0).astype(np.float32)
    upper = cv2.GaussianBlur(upper[None], (0, 0), .0015*width)[0]
    lower = cv2.GaussianBlur(lower[None], (0, 0), .0015*width)[0]
    xs = np.arange(left, left+span)
    first = np.interp(xx[0], xs, upper).astype(np.float32)
    last = np.interp(xx[0], xs, lower).astype(np.float32)
    vertical = np.clip((yy-first)/np.maximum(last-first, 1), 0, 1)
    return (slice(y0, y1), slice(x0, x1)), weight, vertical


def grade_lip_color(rgb, region_path):
    """Balance the two lips separately while preserving their native pigmentation."""
    window, weight, vertical = lip_surface(region_path, rgb.shape)
    pixels = rgb[window]
    lab = cv2.cvtColor(pixels.astype(np.float32)/255, cv2.COLOR_RGB2Lab)
    lower = smoothstep(.40, .59, vertical)
    upper_shift = np.array((4.0, -2.45, -8.65), np.float32)
    lower_shift = np.array((-2.25, .85, -5.5), np.float32)
    lab += weight[:, :, None] * (upper_shift + lower[:, :, None]*(lower_shift-upper_shift))
    changed = weight > .001
    restored = cv2.cvtColor(lab, cv2.COLOR_Lab2RGB)
    pixels[changed] = np.rint(255*np.clip(restored[changed], 0, 1)).astype(np.uint8)


def grade_lip_roughness(packed, region_path):
    """Model the change from the moist oral margin to the drier outer lip."""
    window, weight, vertical = lip_surface(region_path, packed.shape)
    rough = packed[window][:, :, 1]
    lower = smoothstep(.40, .59, vertical)
    spec = packed[window][:, :, 0].astype(np.float32)
    scale = packed.shape[1] * .00145
    facets = np.clip((spec-cv2.GaussianBlur(spec, (0, 0), scale))/24, -1, 1)
    # The scan's relief breaks the thin surface film across existing folds.
    film = np.exp(-.5 * ((vertical-.75)/.054)**2)
    mucosa = .065 * (1-smoothstep(.56, .69, vertical))
    dry_edge = .028 * smoothstep(.78, .94, vertical)
    drop = (1-lower)*.057 + lower*(mucosa + film*(.265 + .058*facets) - dry_edge)
    rough[:] = np.rint(np.clip(rough.astype(np.float32)-255*weight*drop, 0, 255)).astype(np.uint8)


def cheek_weights(region_path):
    """Feather the two maxillary regions inside their native MetaHuman UV boundaries."""
    palette = np.asarray(Image.open(region_path).convert("RGB"))
    cheek = ((palette[:, :, 0] < 25) & (palette[:, :, 2] < 25)
             & (palette[:, :, 1] > 160) & (palette[:, :, 1] < 216))
    distance = cv2.distanceTransform(cheek.astype(np.uint8), cv2.DIST_L2, 5)
    width = palette.shape[1]
    return smoothstep(.002 * width, .018 * width, distance)


def cheek_window(image, weights):
    height, width = image.shape[:2]
    alpha = cv2.resize(weights, (width, height), interpolation=cv2.INTER_LINEAR)
    x, y, dx, dy = cv2.boundingRect((alpha > 0).astype(np.uint8))
    if not dx or not dy:
        raise ValueError("No cheek region in the host UV mask")
    pad = int(np.ceil(width * .015))
    window = (slice(max(0, y-pad), min(height, y+dy+pad)),
              slice(max(0, x-pad), min(width, x+dx+pad)))
    return image[window], alpha[window]


def cheek_band(field, scale, fine, broad):
    return (cv2.GaussianBlur(field, (0, 0), fine * scale)
            - cv2.GaussianBlur(field, (0, 0), broad * scale))


def cheek_pigment(rgb, weights, strength):
    """Bring out fine scan detail while limiting bright islands in the cleaned pigment."""
    skin, alpha = cheek_window(rgb, weights)
    lab = cv2.cvtColor(skin.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    scale = rgb.shape[1] / 2048
    native = cheek_band(lab[:, :, 0], scale, .49, 2.45)
    limit = np.where(native > 0, .82, 1.06).astype(np.float32)
    limited = limit * np.tanh(native / limit)
    balanced = limited - cv2.GaussianBlur(limited, (0, 0), 4.4 * scale)
    lab[:, :, 0] += alpha * strength * balanced
    result = cv2.cvtColor(lab, cv2.COLOR_Lab2RGB)
    active = alpha > 0
    skin[active] = np.rint(255 * np.clip(result[active], 0, 1)).astype(np.uint8)


def cheek_relief(normal, weights, strength):
    """Strengthen the scan's local tangent-plane slopes without deepening isolated pits."""
    skin, alpha = cheek_window(normal, weights)
    xy = skin[:, :, :2].astype(np.float32) / 127.5 - 1
    z = np.sqrt(np.maximum(.01, 1 - np.sum(xy * xy, axis=2)))
    slopes = xy / z[:, :, None]
    scale = normal.shape[1] / 2048
    band = cheek_band(slopes, scale, .67, 5.4)
    amplitude = np.linalg.norm(band, axis=2)
    limited = .073 * np.tanh(amplitude / .073) / np.maximum(amplitude, 1e-6)
    slopes += band * (alpha * strength * limited)[:, :, None]
    nz = 1 / np.sqrt(1 + np.sum(slopes * slopes, axis=2))
    unit = np.dstack((slopes * nz[:, :, None], nz))
    active = alpha > 0
    skin[active] = np.rint((np.clip(unit[active], -1, 1) + 1) * 127.5).astype(np.uint8)


def nose_field(rgb, region_path):
    """Feather the nasal skin inside its UV island and around the two nostrils."""
    palette = np.asarray(Image.open(region_path).convert("RGB"))
    height, width = palette.shape[:2]
    r, g, b = cv2.split(palette)
    mask = ((r < 26) & (g > 226) & (b < 26)).astype(np.uint8)
    count, labels, stats, _ = cv2.connectedComponentsWithStats(mask)
    if count < 2:
        raise ValueError("Missing nasal region in the host UV palette")
    index = 1 + np.argmax(stats[1:, cv2.CC_STAT_AREA])
    left, top, span, depth, area = map(int, stats[index])
    if area < .009*width*height or not .46 < (left + span/2)/width < .54:
        raise ValueError("Unexpected nasal UV island")
    nose = labels == index
    distance = cv2.distanceTransform(nose.astype(np.uint8), cv2.DIST_L2, 5)
    base = cv2.resize(rgb, (width, height), interpolation=cv2.INTER_AREA)
    lightness = cv2.cvtColor(base.astype(np.float32)/255, cv2.COLOR_RGB2Lab)[:, :, 0]
    rows = np.arange(height)[:, None]
    cavities = nose & (rows > top + .60*depth) & (lightness < 33)
    clearance = cv2.distanceTransform((~cavities).astype(np.uint8), cv2.DIST_L2, 5)
    weight = smoothstep(.0015*width, .013*width, distance) * smoothstep(.0018*width, .010*width, clearance)
    return weight, (left, top, span, depth)


def nose_patch(image, field):
    weight, (left, top, span, depth) = field
    height, width = weight.shape
    sx, sy = image.shape[1]/width, image.shape[0]/height
    x0, x1 = max(0, int(left*sx)-2), min(image.shape[1], int(np.ceil((left+span)*sx))+2)
    y0, y1 = max(0, int(top*sy)-2), min(image.shape[0], int(np.ceil((top+depth)*sy))+2)
    xx, yy = np.meshgrid((np.arange(x0, x1, dtype=np.float32)+.5)/sx-.5,
                         (np.arange(y0, y1, dtype=np.float32)+.5)/sy-.5)
    alpha = cv2.remap(weight, xx, yy, cv2.INTER_LINEAR)
    u = (xx+.5-left-span*.5)/(span*.5)
    v = (yy+.5-top)/depth
    return image[y0:y1, x0:x1], alpha, u, v


def grade_nose(rgb, packed, region_path):
    field = nose_field(rgb, region_path)
    pigment, alpha, _, v = nose_patch(rgb, field)
    lab = cv2.cvtColor(pigment.astype(np.float32)/255, cv2.COLOR_RGB2Lab)
    lower = smoothstep(.55, .80, v)
    lobule = smoothstep(.615, .795, v)
    # The original lower nasal pigment is warmer than the bridge. Calibrate
    # its broad color separately from the zero-mean detail in the scan.
    shifts = np.stack((-2.7 - .7*np.exp(-.5*((v-.575)/.16)**2) + 6.45*lobule,
                       -2.05 - 6.*lower, -4.25 - 4.4*lower + .75*lobule), axis=-1)
    scale = rgb.shape[1]/2048
    lightness = lab[:, :, 0]
    band = cv2.GaussianBlur(lightness, (0, 0), .55*scale) - cv2.GaussianBlur(lightness, (0, 0), 2.45*scale)
    limited = .96*np.tanh(band/.96)
    detail = limited - cv2.GaussianBlur(limited, (0, 0), 4.1*scale)
    gain = (.75 + .25*np.exp(-.5*((v-.58)/.20)**2)) * (1 - .17*smoothstep(.66, .85, v))
    lab += alpha[:, :, None]*shifts
    lab[:, :, 0] += 5.3*gain*alpha*detail
    active = alpha > 0
    restored = cv2.cvtColor(lab, cv2.COLOR_Lab2RGB)
    pigment[active] = np.rint(255*np.clip(restored[active], 0, 1)).astype(np.uint8)

    surface, alpha, u, v = nose_patch(packed, field)
    rough = surface[:, :, 1].astype(np.float32)/255
    # Use the host's pore-scale roughness to break up the narrow oil film.
    # The wider, drier alae keep their own response as the head turns.
    tip = np.exp(-.5*((u/.20)**2 + ((v-.64)/.085)**2))
    bridge = np.exp(-.5*(u/.145)**2) * smoothstep(.06, .29, v) * (1-smoothstep(.45, .65, v))
    film = np.maximum(tip, .56*bridge)
    facets = np.clip(rough-cv2.GaussianBlur(rough, (0, 0), 2.2*packed.shape[1]/2048), -.055, .055)
    change = .046*(1-film) - .138*film + .7*film*facets
    surface[:, :, 1] = np.rint(255*np.clip(rough+alpha*change, 0, 1)).astype(np.uint8)


def perioral_patch(image, palette):
    """Locate cutaneous skin around the mouth in the host's lip UV island."""
    lip, bounds = lip_island(palette)
    left, top, span, depth = map(int, bounds)
    height, width = palette.shape[:2]
    sx, sy = image.shape[1] / width, image.shape[0] / height
    center = left + (span - 1) / 2
    x0, x1 = int((center - .88*span)*sx), int(np.ceil((center + .88*span)*sx))
    y0, y1 = int((top - .63*depth)*sy), int(np.ceil((top + 1.48*depth)*sy))
    xx, yy = np.meshgrid((np.arange(x0, x1, dtype=np.float32) + .5)/sx - .5,
                         (np.arange(y0, y1, dtype=np.float32) + .5)/sy - .5)
    u = np.abs((xx - center) / (.5*span))
    v = (yy - top) / depth

    r, g, b = cv2.split(palette)
    upper = (r < 38) & (g < 38) & (b >= 35) & (b < 97)
    chin = (r > 152) & (r < 228) & (g < 45) & (b < 45)
    skin = (upper | chin | lip).astype(np.uint8)
    skin = cv2.morphologyEx(skin, cv2.MORPH_CLOSE, cv2.getStructuringElement(cv2.MORPH_ELLIPSE, (5, 5)))
    edge = cv2.distanceTransform(skin, cv2.DIST_L2, 5)
    alpha = smoothstep(.0010*width, .0060*width, cv2.remap(edge, xx, yy, cv2.INTER_LINEAR))
    alpha *= (1 - smoothstep(1.28, 1.66, u)) * smoothstep(-.59, -.31, v) * (1 - smoothstep(1.17, 1.45, v))
    nominal = cv2.remap(lip.astype(np.uint8), xx, yy, cv2.INTER_NEAREST)
    return (slice(y0, y1), slice(x0, x1)), alpha, u, v, nominal


def vermilion_clearance(lab, nominal, scale):
    # The pore-region palette includes some skin beyond the red lip border.
    # Trace the host's own pigment and enclose its folds and oral opening.
    redness = cv2.GaussianBlur(lab[:, :, 1] - lab[:, :, 2], (0, 0), 1.05*scale)
    seed = (nominal.astype(bool) & (redness > 8.25)).astype(np.uint8)
    contours, _ = cv2.findContours(seed, cv2.RETR_EXTERNAL, cv2.CHAIN_APPROX_SIMPLE)
    if not contours:
        raise ValueError("Missing vermilion pigment in the MetaHuman lip region")
    core = np.zeros_like(seed)
    cv2.drawContours(core, [max(contours, key=cv2.contourArea)], -1, 1, cv2.FILLED)
    if not .48*nominal.sum() <= core.sum() <= .99*nominal.sum():
        raise ValueError("Unexpected vermilion coverage in the MetaHuman lip region")
    distance = cv2.distanceTransform(1 - core, cv2.DIST_L2, 5)
    return smoothstep(.32*scale, 3.8*scale, distance), distance


def grade_perioral_skin(rgb, region_path):
    palette = np.asarray(Image.open(region_path).convert("RGB"))
    window, alpha, u, v, nominal = perioral_patch(rgb, palette)
    pixels = rgb[window]
    lab = cv2.cvtColor(pixels.astype(np.float32)/255, cv2.COLOR_RGB2Lab)
    scale = rgb.shape[1] / 2048
    outside, distance = vermilion_clearance(lab, nominal, scale)
    alpha *= outside

    # Average skin alone so the neighboring red tissue cannot tint the margin.
    support = cv2.GaussianBlur(outside, (0, 0), 4.1*scale)
    broad = cv2.GaussianBlur(lab * outside[:, :, None], (0, 0), 4.1*scale) / np.maximum(.001, support[:, :, None])
    center = np.exp(-.5 * ((u/.285)**2 + ((v+.08)/.27)**2))
    upper = np.exp(-.5 * ((u/.96)**2 + ((v+.05)/.26)**2))
    fold = np.exp(-.5 * (((u-.76)/.25)**2 + ((v+.095)/.17)**2))
    corner = np.exp(-.5 * (((u-1.025)/.265)**2 + ((v-.455)/.275)**2))
    lower = np.exp(-.5 * (((u-.735)/.355)**2 + ((v-.852)/.246)**2))
    groove = np.exp(-.5 * ((u/.50)**2 + ((v-1.048)/.164)**2))
    margin = np.exp(-.5 * (distance/(11.5*scale))**2)
    influence = np.maximum.reduce((upper, corner, lower, .87*groove, .88*margin))

    yellow_target = 15.8 - 4.15*center - 1.30*upper - 1.6*corner - 3.9*lower - 3.65*groove
    red_target = 17.4 - 1.9*center - .85*upper - 2.65*corner - 1.9*lower - .75*groove
    db = -np.clip(broad[:, :, 2] - yellow_target, 0, 15) * influence
    da = -np.clip(broad[:, :, 1] - red_target, 0, 10) * influence
    dl = (np.clip(57.0 - broad[:, :, 0], 0, 9) * (.49*center + .43*corner + .36*lower + .42*groove)
          + 3.95*corner + 2.18*lower + 1.25*groove - 3.65*fold)

    upper_rim = margin * (1 - smoothstep(.085, .42, v)) * (1 - smoothstep(.26, .83, u))
    lower_center = groove * (1 - smoothstep(.42, .91, u))
    low_yellow = 1 - smoothstep(19., 23.8, broad[:, :, 2])
    edge_gain = 1.26
    db += edge_gain * (1.8*upper_rim + 2.5*low_yellow*(corner + .48*lower) - 2.7*lower_center)
    da += edge_gain * (1.65*upper_rim - 2.10*lower_center)
    dl += edge_gain * (-3.25*upper_rim - 1.80*fold + np.clip(60.6 - broad[:, :, 0], 0, 6.6)*.95*lower_center)
    correction = np.stack((dl, da, db), axis=-1) * np.array((0.97, 0.93, 0.99), np.float32) * alpha[:, :, None]
    active = np.abs(correction).max(axis=2) > .025
    restored = cv2.cvtColor(lab + correction, cv2.COLOR_Lab2RGB)
    pixels[active] = np.rint(np.clip(restored[active], 0, 1) * 255).astype(np.uint8)
    core = np.zeros(rgb.shape[:2], np.uint8)
    core[window] = distance == 0
    return core


def finish_lip_pigment(pixels, weight, vertical, scale):
    """Keep the scan's irregular vertical folds in the pigmented vermilion."""
    lab = cv2.cvtColor(pixels.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    lightness = lab[:, :, 0]
    upper = 1 - smoothstep(.32, .53, vertical)
    fine = cv2.GaussianBlur(lightness, (0, 0), .56 * scale, sigmaY=.65 * scale)
    broad = cv2.GaussianBlur(lightness, (0, 0), 4.4 * scale, sigmaY=1.65 * scale)
    folds = 1.55 * np.tanh((fine - broad) / 1.55)
    outside = 1 - smoothstep(.095, .235, vertical)
    edge = 1 - smoothstep(.085, .16, vertical)
    upper_tone = -4.2 * outside - 4.4 * edge + 3.5 * smoothstep(.16, .28, vertical)
    inner_lower = np.exp(-.5 * ((vertical - .70) / .055) ** 2)
    lower_tone = -2.85 + 4.35 * inner_lower + .75 * smoothstep(.82, .95, vertical)
    lightness += weight * (upper * upper_tone + (1 - upper) * lower_tone + (2.20 + .15 * upper) * folds)
    lab[:, :, 1] -= weight * (.65 + upper)
    lab[:, :, 2] += weight * (.60 - 1.50 * upper)
    active = weight > 0
    color = cv2.cvtColor(lab, cv2.COLOR_Lab2RGB)
    pixels[active] = np.rint(255 * np.clip(color[active], 0, 1)).astype(np.uint8)


def finish_lip_normals(pixels, weight, vertical, scale):
    """Shape the wet margin in tangent space so its reflection follows the lip."""
    xy = pixels[:, :, :2].astype(np.float32) / 127.5 - 1
    z = np.sqrt(np.maximum(.015, 1 - np.sum(xy * xy, axis=2)))
    slopes = xy / z[:, :, None]
    upper = 1 - smoothstep(.33, .54, vertical)
    fine = cv2.GaussianBlur(slopes, (0, 0), .60 * scale)
    broad = cv2.GaussianBlur(slopes, (0, 0), 4.6 * scale)
    folds = .14 * np.tanh((fine - broad) / .14)
    slopes += (weight * (.95 + .35 * upper))[:, :, None] * folds

    # The gradient of the UV lip coordinate follows its arch on both sides.
    dy, dx = np.gradient(vertical)
    length = np.maximum(np.sqrt(dy * dy + dx * dx), 1e-6)
    across = (np.arange(pixels.shape[1], dtype=np.float32) + .5) / pixels.shape[1] * 2 - 1
    center = .84 + .26 * np.exp(-.5 * (across / .29) ** 2)
    wet = np.exp(-.5 * ((vertical - .731) / .062) ** 2)
    dry = np.exp(-.5 * ((vertical - .845) / .052) ** 2)
    curve = .225 * center[None, :] * wet - .045 * dry
    slopes[:, :, 0] += weight * curve * (dx / length)
    slopes[:, :, 1] += weight * curve * (dy / length)
    unit = np.dstack((slopes, np.ones_like(vertical)))
    unit /= np.linalg.norm(unit, axis=2)[:, :, None]
    active = weight > 0
    pixels[active] = np.rint((np.clip(unit[active], -1, 1) + 1) * 127.5).astype(np.uint8)


def finish_lip_reflection(pixels, weight, vertical, scale):
    """Vary the surface film across the host's scanned folds."""
    specular = pixels[:, :, 0].astype(np.float32) / 255
    roughness = pixels[:, :, 1].astype(np.float32)
    fine = cv2.GaussianBlur(specular, (0, 0), .62 * scale)
    broad = cv2.GaussianBlur(specular, (0, 0), 4.25 * scale)
    folds = np.clip((fine - broad) / .095, -1, 1)
    wet = np.exp(-.5 * ((vertical - .709) / .046) ** 2)
    middle = np.exp(-.5 * ((vertical - .808) / .068) ** 2)
    dry_edge = .033 * smoothstep(.79, .90, vertical)
    rough_shift = -wet * (.23 + .085 * folds) + middle * .16 + dry_edge
    active = weight > 0
    # The moist inner rim and its drier transition have distinct reflectances.
    inner_coat = np.exp(-.5 * ((vertical - .73) / .042) ** 2)
    transition = np.exp(-.5 * ((vertical - .810) / .066) ** 2)
    specular *= 1 + weight * (.48 * inner_coat - .34 * transition)
    rough_shift += .0177 * np.exp(-.5 * ((vertical - .815) / .061) ** 2)
    pixels[:, :, 0][active] = np.rint(255 * np.clip(specular[active], 0, 1)).astype(np.uint8)
    pixels[:, :, 1][active] = np.rint(np.clip(roughness[active] + 255 * weight[active] * rough_shift[active], 0, 255)).astype(np.uint8)


def finish_vermilion(rgb, normal, packed, region_path, core):
    window, _, vertical = lip_surface(region_path, rgb.shape)
    scale = rgb.shape[1] / 2048
    distance = cv2.distanceTransform(core[window], cv2.DIST_L2, 5)
    inset = smoothstep(2 * scale, 8 * scale, distance)
    finish_lip_pigment(rgb[window], inset, vertical, scale)
    for texture, finish in ((normal, finish_lip_normals), (packed, finish_lip_reflection)):
        window, _, vertical = lip_surface(region_path, texture.shape)
        pixels = texture[window]
        weight = cv2.resize(inset, (pixels.shape[1], pixels.shape[0]), interpolation=cv2.INTER_LINEAR)
        finish(pixels, weight, vertical, texture.shape[1] / 2048)


# UV landmarks on one ear, mirrored on the other ear. The last three columns
# are smooth CIELAB corrections for the rim, bowl, ridge, antitragus and lobe.
EAR_PIGMENT = np.array([
    (.39893, .49091, 13.28676, 3.15957, -3.98160),
    (.50527, .44787, -2.64163, -2.44000, 2.44914),
    (.45743, .56621, -8.12963, -7.66563, 1.47659),
    (.69110, .67654, -2.76705, -4.48989, -2.17312),
    (.66377, .79860, 7.39031, 1.19452, 2.01380),
], dtype=np.float32)


def ear_regions(region_path):
    palette = np.asarray(Image.open(region_path).convert("RGB"))
    r, g, b = cv2.split(palette)
    ears = ((r < 22) & (g < 22) & (b > 230)).astype(np.uint8)
    _, labels, stats, _ = cv2.connectedComponentsWithStats(ears)
    parts = [i for i in range(1, len(stats)) if stats[i, 4] > .006 * ears.size]
    if len(parts) != 2:
        raise ValueError("Expected both ears in the host's anatomical region mask")
    for side, index in enumerate(sorted(parts, key=lambda i: stats[i, 0])):
        x, y, w, h = map(int, stats[index, :4])
        inside = (labels[y-1:y+h+1, x-1:x+w+1] == index).astype(np.uint8)
        distance = cv2.distanceTransform(inside, cv2.DIST_L2, 5)[1:-1, 1:-1]
        weight = smoothstep(.7, 6.8, distance)
        v, u = np.indices((h, w), dtype=np.float32)
        v, u = (v + .5) / h, (u + .5) / w
        if side:
            u = 1 - u
        cartilage = smoothstep(.07, .26, v) * (1 - smoothstep(.66, .827, v))
        bowl = np.exp(-.5 * (((u-.46)/.23)**2 + ((v-.47)/.225)**2))
        antitragus = np.exp(-.5 * (((u-.64)/.185)**2 + ((v-.662)/.079)**2))
        folds = np.minimum(1, .9 * bowl + .8 * antitragus)
        anchor_weights = np.exp(-.5 * (((u[:, :, None] - EAR_PIGMENT[:, 0]) / .19)**2
                                    + ((v[:, :, None] - EAR_PIGMENT[:, 1]) / .091)**2))
        local = (anchor_weights @ EAR_PIGMENT[:, 2:]) * weight[:, :, None]
        field = np.dstack((weight, cartilage, folds, antitragus, local))
        yield (x, y, w, h), palette.shape[:2], field


def ear_window(image, bounds, palette_shape, field):
    x, y, w, h = bounds
    sy, sx = image.shape[0] / palette_shape[0], image.shape[1] / palette_shape[1]
    pixels = image[round(y*sy):round((y+h)*sy), round(x*sx):round((x+w)*sx)]
    # Resize the anatomical fields independently for the pigment and normal maps.
    layers = [cv2.resize(layer, (pixels.shape[1], pixels.shape[0]), interpolation=cv2.INTER_LINEAR)
              for layer in cv2.split(field)]
    return pixels, layers


def concha_relief(weight):
    """Model the curved border between the antihelix and the conchal bowl."""
    h, w = weight.shape
    v, u = np.indices((h, w), dtype=np.float32)
    u, v = (u + .5) / w, (v + .5) / h
    region = weight * smoothstep(.325, .369, u) * (1 - smoothstep(.615, .68, u))
    region *= smoothstep(.463, .510, v) * (1 - smoothstep(.646, .689, v))
    crest_u = .408 + .18 * (v - .505) + 8.2 * np.maximum(v - .538, 0) ** 2
    crest = np.exp(-.5 * ((u - crest_u) / .030) ** 2)
    bowl = np.exp(-.5 * ((u - crest_u - .072) / .040) ** 2)
    bowl *= 1 - smoothstep(.581, .619, v)
    lower_turn = np.exp(-.5 * (((u - .482) / .064) ** 2
                              + ((v - .625 - .16 * (u - .482)) / .022) ** 2))
    inlet = np.exp(-.5 * (((u - .594) / .044) ** 2
                         + ((v - .656 - .08 * (u - .594)) / .025) ** 2))
    height_mm = region * (.85 * crest - 1.25 * bowl + .32 * lower_turn - .30 * inlet)
    return region, crest, bowl, lower_turn, inlet, height_mm


def sculpt_left_concha(rgb, normal, bounds, palette_shape, ear_mask):
    """Refine the studio camera's left concha on its own ear UV island."""
    pixels, (weight,) = ear_window(rgb, bounds, palette_shape, ear_mask)
    region, crest, bowl, lower_turn, inlet, _ = concha_relief(weight)
    active = region > .002
    lab = cv2.cvtColor(pixels.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    pigment = 1.32 * region
    lab[:, :, 0] += pigment * (3.5 * crest - 10.6 * bowl + 14.8 * lower_turn - 4.3 * inlet)
    lab[:, :, 1] += pigment * (4.8 * bowl - 2.9 * crest + 2.6 * lower_turn + .64 * inlet)
    lab[:, :, 2] += pigment * (1.3 * bowl - 3.0 * crest + 4.3 * lower_turn + .30 * inlet)
    pixels[active] = np.rint(255 * cv2.cvtColor(lab, cv2.COLOR_Lab2RGB)[active]).astype(np.uint8)

    pixels, (weight,) = ear_window(normal, bounds, palette_shape, ear_mask)
    region, _, _, lower_turn, _, height = concha_relief(weight)
    # The scanned mesh spans about 70 mm per U and 110 mm per V near the bowl.
    # Convert UV-space height derivatives to tangent slopes before combining
    # them with the original normal, which still carries the fine skin detail.
    dv, du = np.gradient(height)
    slope_u = du * weight.shape[1] / 70
    slope_v = (dv * weight.shape[0] - 12 * slope_u) / 110
    xy = pixels[:, :, :2].astype(np.float32) / 127.5 - 1
    slope = xy / np.sqrt(np.maximum(.02, 1 - (xy * xy).sum(axis=2)))[:, :, None]
    broad = cv2.GaussianBlur(slope, (0, 0), 3.4 * normal.shape[1] / 2048)
    slope -= 1.04 * (.42 * region * lower_turn)[:, :, None] * broad
    slope -= 1.04 * np.dstack((slope_u, slope_v))
    surface = np.dstack((slope, np.ones_like(weight)))
    surface /= np.linalg.norm(surface, axis=2)[:, :, None]
    active = region > .002
    pixels[active] = np.rint(127.5 * (np.clip(surface[active], -1, 1) + 1)).astype(np.uint8)


def grade_concha_return(rgb, bounds, palette_shape, ear_mask):
    """Soften the pigment break beneath the left conchal fold on the neutral sculpt."""
    pixels, (weight,) = ear_window(rgb, bounds, palette_shape, ear_mask)
    h, w = weight.shape
    v, u = np.indices((h, w), dtype=np.float32)
    u, v = (u + .5) / w, (v + .5) / h
    region = weight * smoothstep(.302, .360, u) * (1 - smoothstep(.666, .739, u))
    region *= smoothstep(.590, .612, v) * (1 - smoothstep(.727, .761, v))
    # Follow the slanted surface directly below the antitragus toward the lobe.
    floor = np.exp(-.5 * (((u - .474) / .099) ** 2
                         + ((v - .687 - .14 * (u - .474)) / .029) ** 2))
    rim = np.exp(-.5 * (((u - .463) / .075) ** 2
                       + ((v - .624 - .12 * (u - .463)) / .018) ** 2))
    inner = np.exp(-.5 * (((u - .597) / .061) ** 2
                         + ((v - .656 - .09 * (u - .597)) / .022) ** 2))
    lab = cv2.cvtColor(pixels.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    amount = 1.19 * region
    lab[:, :, 0] += amount * (20.2 * floor - 6.7 * rim - 3.2 * inner)
    lab[:, :, 1] -= amount * (2.4 * floor + 3.1 * inner)
    lab[:, :, 2] += amount * (2.9 * floor - 1.1 * inner)
    active = amount * (floor + rim + inner) > .002
    pixels[active] = np.rint(255 * cv2.cvtColor(lab, cv2.COLOR_Lab2RGB)[active]).astype(np.uint8)


def concha_inner_fields(weight):
    h, w = weight.shape
    v, u = np.indices((h, w), dtype=np.float32)
    v, u = (v + .5) / h, (u + .5) / w
    gate = weight * smoothstep(.431, .463, u) * (1 - smoothstep(.645, .691, u))
    gate *= smoothstep(.543, .568, v) * (1 - smoothstep(.709, .735, v))
    # The narrow groove curves beneath the inner end of the antihelix.
    center = .6665 + .020 * np.tanh((u - .540) / .052)
    center += .0135 * smoothstep(.509, .623, u)
    groove = gate * np.exp(-.5 * (((u - .557) / .086) ** 2
                                 + ((v - center) / .015) ** 2))
    crest = gate * np.exp(-.5 * (((u - .507 - .48 * (v - .596)) / .027) ** 2
                                + ((v - .596) / .029) ** 2))
    # A short extension turns onto the adjacent conchal wall.
    tip = np.exp(-.5 * (((u - .551) / .035) ** 2
                       + ((v - .644 + .14 * (u - .551)) / .013) ** 2))
    crest += .38 * gate * tip
    return crest, groove


def refine_inner_concha(rgb, normal, bounds, palette_shape, ear_mask):
    """Carry the slanted fold into the conchal wall on the camera-left ear."""
    pixels, (weight,) = ear_window(rgb, bounds, palette_shape, ear_mask)
    crest, groove = concha_inner_fields(weight)
    lab = cv2.cvtColor(pixels.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    lab[:, :, 0] += 14.3 * crest - 8.5 * groove
    lab[:, :, 1] += 7.6 * groove + 2.2 * crest
    lab[:, :, 2] += 5.9 * groove + 1.9 * crest
    active = crest + groove > .002
    pixels[active] = np.rint(255 * cv2.cvtColor(lab, cv2.COLOR_Lab2RGB)[active]).astype(np.uint8)

    pixels, (weight,) = ear_window(normal, bounds, palette_shape, ear_mask)
    crest, groove = concha_inner_fields(weight)
    # Reference-mesh triangle derivatives give local distances in millimetres per
    # normalized ear-island UV unit. The crest and groove lie on different slopes.
    dv_crest, du_crest = np.gradient(.3404 * crest)
    dv_groove, du_groove = np.gradient(-.3496 * groove)
    crest_x = du_crest * weight.shape[1] / 63.
    groove_x = du_groove * weight.shape[1] / 49.
    su = crest_x + groove_x
    sv = (dv_crest * weight.shape[0] + 7.5 * crest_x) / 101.
    sv += (dv_groove * weight.shape[0] - 2.0 * groove_x) / 88.
    xy = pixels[:, :, :2].astype(np.float32) / 127.5 - 1.
    z = np.sqrt(np.maximum(.02, 1. - (xy * xy).sum(axis=2)))
    slope = xy / z[:, :, None] - np.dstack((su, sv))
    surface = np.dstack((slope, np.ones_like(weight)))
    surface /= np.linalg.norm(surface, axis=2)[:, :, None]
    active = np.hypot(su, sv) > .0008
    pixels[active] = np.rint(127.5 * (np.clip(surface[active], -1, 1) + 1)).astype(np.uint8)


def grade_ear_surface(rgb, normal, region_path):
    for bounds, shape, field in ear_regions(region_path):
        pixels, (weight, cartilage, folds, spur, dl, da, db) = ear_window(rgb, bounds, shape, field)
        active = weight > .002
        lab = cv2.cvtColor(pixels.astype(np.float32)/255, cv2.COLOR_RGB2Lab)
        lightness = lab[:, :, 0]
        original_fold = np.clip(cv2.GaussianBlur(lightness, (0, 0), 5*rgb.shape[1]/2048) - lightness, -1.4, 4)
        strength = 1.14 * weight
        lab[:, :, 0] += dl - strength * (1.2 + 7.4*cartilage + 3.3*folds + 2.25*spur + 1.2*folds*original_fold)
        lab[:, :, 1] += da + strength * (-1.5 + 1.35*cartilage + spur)
        lab[:, :, 2] += db - strength * (3.1 + 4.2*cartilage + 1.6*folds)
        pixels[active] = np.rint(255*cv2.cvtColor(lab, cv2.COLOR_Lab2RGB)[active]).astype(np.uint8)

        pixels, (weight, cartilage, folds) = ear_window(normal, bounds, shape, field[:, :, :3])
        xy = pixels[:, :, :2].astype(np.float32)/127.5 - 1
        z = np.sqrt(np.maximum(.02, 1 - (xy*xy).sum(axis=2)))
        slope = xy / z[:, :, None]
        scale = normal.shape[1] / 2048
        broad = cv2.GaussianBlur(slope, (0, 0), 1.5*scale)
        fine = slope - cv2.GaussianBlur(slope, (0, 0), 4*scale)
        slope += (2*weight*(.24+.92*cartilage+.36*folds))[:, :, None] * .25 * np.tanh(broad/.25)
        slope += (.96*weight)[:, :, None] * .075 * np.tanh(fine/.075)
        unit = np.dstack((slope, np.ones_like(weight)))
        unit /= np.linalg.norm(unit, axis=2)[:, :, None]
        active = weight > .002
        pixels[active] = np.rint(127.5 * (np.clip(unit[active], -1, 1) + 1)).astype(np.uint8)

        if bounds[0] < shape[1] / 2:
            sculpt_left_concha(rgb, normal, bounds, shape, field[:, :, :1])
            grade_concha_return(rgb, bounds, shape, field[:, :, :1])
            refine_inner_concha(rgb, normal, bounds, shape, field[:, :, :1])


def lower_lid_patches(image, palette):
    """Locate the skin below each lower lid in the host's own UV layout."""
    labels, stats, openings = eye_apertures(palette)
    row_scale, col_scale = np.array(image.shape[:2]) / palette.shape[:2]
    for index in openings:
        left, top, width, height, _ = stats[index]
        opening = labels[top:top+height, left:left+width] == index
        lower = top + height - 1 - np.argmax(opening[::-1], axis=0)
        edge = cv2.GaussianBlur(lower.astype(np.float32)[None, :], (0, 0), .024 * width)[0]
        x0, x1 = round(left * col_scale), round((left + width) * col_scale)
        y0 = int(np.floor((edge.min() - .06 * width) * row_scale))
        y1 = int(np.ceil((edge.max() + .35 * width) * row_scale))
        x = (np.arange(x0, x1, dtype=np.float32) + .5) / col_scale - left - .5
        y = (np.arange(y0, y1, dtype=np.float32) + .5) / row_scale - .5
        arc = np.interp(x, np.arange(width), edge).astype(np.float32)
        depth = (y[:, None] - arc) / width
        along = np.clip((x + .5) / width, 0., 1.)
        mirrored = left > palette.shape[1] / 2
        if mirrored:
            along = 1. - along
        yield image[y0:y1, x0:x1], along, depth, width * col_scale, width * row_scale, mirrored, (x0, y0)


def lower_lid_profile(along, depth):
    skin = smoothstep(.003, .023, depth) * (1. - smoothstep(.215, .312, depth))
    lateral = 1. - smoothstep(.33, .72, along)
    span = smoothstep(.025, .18, along) * (1. - smoothstep(.66, .965, along))
    center = .059 + .025 * np.sin(np.pi * along) - .027 * smoothstep(.51, .84, along)
    taper = skin * span * (1. - .54 * smoothstep(.50, .80, along))
    roll = taper * np.exp(-.5 * ((depth - center) / .037) ** 2)
    fold = taper * np.exp(-.5 * ((depth - center - .067) / .031) ** 2)
    warmth = skin * span * np.exp(-.5 * ((depth - .066) / .049) ** 2)
    inner = skin * smoothstep(.57, .77, along) * (1. - smoothstep(.84, .98, along))
    inner *= np.exp(-.5 * ((depth - .089) / .100) ** 2)
    return lateral, roll, fold, warmth, inner


def follicle_shading(size, origin, atlas_shape, roots):
    """Soft pigment at the projected roots of the host's rendered lower lashes."""
    height, width = atlas_shape[:2]
    scale = width / 2048.
    coverage = np.zeros(size, np.float32)
    for u, v in roots:
        x = u * width - .5 - origin[0]
        y = v * height - .5 - origin[1]
        x0, x1 = max(0, int(np.floor(x-9*scale))), min(size[1], int(np.ceil(x+9*scale))+1)
        y0, y1 = max(0, int(np.floor(y-8*scale))), min(size[0], int(np.ceil(y+11*scale))+1)
        if x0 >= x1 or y0 >= y1:
            continue
        dx = (np.arange(x0, x1, dtype=np.float32) - x) / scale
        dy = (np.arange(y0, y1, dtype=np.float32)[:, None] - y) / scale
        core = np.exp(-.5 * ((dx / 1.05) ** 2 + ((dy-.22) / 1.42) ** 2))
        halo = np.exp(-.5 * ((dx / 2.65) ** 2 + ((dy-1.0) / 2.55) ** 2))
        patch = coverage[y0:y1, x0:x1]
        np.maximum(patch, .73 * core + .27 * halo, out=patch)
    return coverage


def refine_lower_lids(rgb, normal, region_path, roots):
    palette = np.asarray(Image.open(region_path).convert("RGB"))
    for pixels, along, depth, _, _, mirrored, origin in lower_lid_patches(rgb, palette):
        lateral, roll, fold, warmth, inner = lower_lid_profile(along, depth)
        follicles = follicle_shading(depth.shape, origin, rgb.shape, roots)
        follicles *= smoothstep(-.060, -.034, depth) * (1. - smoothstep(.047, .09, depth))
        margin = smoothstep(-.009, .013, depth) * np.exp(-.5 * ((depth - .015) / .022) ** 2)
        margin *= smoothstep(.045, .22, along) * (1. - smoothstep(.50, .80, along))
        lab = cv2.cvtColor(pixels.astype(np.float32) / 255., cv2.COLOR_RGB2Lab)
        tone = (1. + (.02 if mirrored else .22) * lateral)
        lab[:, :, 0] += 3.1 * roll + 1.7 * fold - tone * (26 * follicles + 7.5 * margin)
        lab[:, :, 0] += (4.0 if mirrored else -.65) * inner
        lab[:, :, 1] += (.8 * lateral - .45) * warmth - (2.6 if mirrored else .65) * inner
        lab[:, :, 2] += (2.0 + (1.1 if mirrored else 2.8) * lateral) * warmth
        active = roll + fold + warmth + inner + margin + follicles > .003
        pixels[active] = np.rint(255 * cv2.cvtColor(lab, cv2.COLOR_Lab2RGB)[active]).astype(np.uint8)

    for pixels, along, depth, texels_u, texels_v, mirrored, _ in lower_lid_patches(normal, palette):
        _, roll, fold, _, _ = lower_lid_profile(along, depth)
        dv, du = np.gradient(0.3 * roll - 0.045 * fold)
        # Surface distances from both lower lids on the host mesh, in millimetres.
        sx = du * texels_u / 31.7
        sy = (dv * texels_v - (-4.6 if mirrored else 4.6) * sx) / 31.8
        xy = pixels[:, :, :2].astype(np.float32) / 127.5 - 1.
        nz = np.sqrt(np.maximum(.02, 1. - (xy * xy).sum(axis=2)))
        n = np.dstack((xy / nz[:, :, None] - np.dstack((sx, sy)), np.ones_like(depth)))
        n /= np.linalg.norm(n, axis=2)[:, :, None]
        active = np.hypot(sx, sy) > .0008
        pixels[active] = np.rint(127.5 * (np.clip(n[active], -1., 1.) + 1.)).astype(np.uint8)


def bake(inputs, output):
    fields, complexion = adjustment_fields(inputs / "region.tga")
    profile = json.loads(PROFILE.read_text(encoding="utf-8"))
    body_tint = np.array(profile["body_linear_tint"], dtype=np.float32)
    source_rgb = np.asarray(Image.open(inputs / "base.tga").convert("RGB"))
    h, w = source_rgb.shape[:2]
    face = cv2.resize(fields[:, :, :4], (w, h), interpolation=cv2.INTER_LINEAR)
    lab = cv2.cvtColor(source_rgb.astype(np.float32) / 255, cv2.COLOR_RGB2Lab)
    lightness = lab[:, :, 0]
    # Reduce mid-sized pigment spots selectively. The fine albedo detail and
    # the original 4K normal and animated wrinkle maps retain their own bandwidth.
    fine = cv2.GaussianBlur(lightness, (0, 0), w * .00070)
    local = cv2.GaussianBlur(lightness, (0, 0), w * .0034)
    spot = np.clip(local - fine - .55, 0, 6.0)
    # Keep broad pigmentation variation present in the host's original diffuse map.
    t_zone = cv2.resize(fields[:, :, 5], (w, h), interpolation=cv2.INTER_LINEAR)
    broad = cv2.GaussianBlur(lightness, (0, 0), w * .023)
    pigment = np.clip(local - broad, -2.2, 2.2)
    protect = smoothstep(22, 44, lightness)
    lab += face[:, :, :3] * protect[:, :, None]
    lab[:, :, 0] += (face[:, :, 3] * spot + t_zone * pigment) * protect
    rgb = np.rint(cv2.cvtColor(lab, cv2.COLOR_Lab2RGB) * 255).astype(np.uint8)
    # Preserve exact bytes where the palette makes no change.
    untouched = ~np.any(face != 0, axis=2)
    rgb[untouched] = source_rgb[untouched]
    skin_join = cv2.resize(fields[:, :, 6], (w, h), interpolation=cv2.INTER_LINEAR)
    srgb = rgb.astype(np.float32) / 255
    linear = np.where(srgb <= .04045, srgb / 12.92, ((srgb + .055) / 1.055) ** 2.4)
    linear *= 1 + skin_join[:, :, None] * (body_tint - 1)
    tinted = np.where(linear <= .0031308, 12.92 * linear, 1.055 * linear ** (1 / 2.4) - .055)
    rgb = np.rint(np.clip(tinted, 0, 1) * 255).astype(np.uint8)
    rgb, sites, allowed = clean_complexion(rgb, complexion)
    rgb = tone_lash_roots(rgb, inputs / "region.tga")
    grade_lip_color(rgb, inputs / "region.tga")
    normal, repaired_relief = clean_raised_marks(inputs / "normal.tga", sites, allowed)

    packed = np.array(Image.open(inputs / "srmf.tga").convert("RGBA"))
    h, w = packed.shape[:2]
    delta = cv2.resize(fields[:, :, 4], (w, h), interpolation=cv2.INTER_LINEAR)
    t_zone = cv2.resize(fields[:, :, 5], (w, h), interpolation=cv2.INTER_LINEAR)
    original = packed[:, :, 1].astype(np.float32)
    local = cv2.GaussianBlur(original, (0, 0), w * .0035)
    roughness = original + 255 * delta + .55 * t_zone * np.clip(original - local, -20, 20)
    # Reduce isolated shiny flecks at the same repaired sites in the
    # specular-roughness map. Keep the finer oil/pore texture of the skin.
    support = cv2.resize(repaired_relief, (w, h), interpolation=cv2.INTER_LINEAR)
    fine = cv2.GaussianBlur(original, (0, 0), w * .00068)
    roughness += .80 * support * np.maximum(local - fine, 0)
    packed[:, :, 1] = np.rint(np.clip(roughness, 0, 255)).astype(np.uint8)
    grade_lip_roughness(packed, inputs / "region.tga")
    cheeks = cheek_weights(inputs / "region.tga")
    # The normal map already carries pore relief. Keep the corresponding
    # pigment contrast low enough to avoid bright patches in both studio views.
    cheek_pigment(rgb, cheeks, strength=2.6)
    cheek_relief(normal, cheeks, strength=0.78)
    grade_nose(rgb, packed, inputs / "region.tga")
    core = grade_perioral_skin(rgb, inputs / "region.tga")
    finish_vermilion(rgb, normal, packed, inputs / "region.tga", core)
    grade_ear_surface(rgb, normal, inputs / "region.tga")
    refine_lower_lids(rgb, normal, inputs / "region.tga", profile.get("lower_lash_roots", {}).get("uv", ()))
    output.mkdir(parents=True, exist_ok=True)
    Image.fromarray(rgb).save(output / "T_StudioPortraitSkin_BC.png")
    Image.fromarray(packed).save(output / "T_StudioPortraitSkin_SRMF.png")
    Image.fromarray(normal).save(output / "T_StudioPortraitSkin_N.png")


if __name__ == "__main__":
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("inputs", type=Path, help="Directory containing the exported base.tga, normal.tga, srmf.tga and region.tga.")
    parser.add_argument("output", type=Path, help="Texture reimport directory.")
    args = parser.parse_args()
    bake(args.inputs, args.output)
