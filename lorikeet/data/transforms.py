import math
import cv2
import numpy as np

DEPTH_EPS = 0.1
DEPTH_FAR = 50.0
_LOG_E = math.log(DEPTH_EPS)
_LOG_F = math.log(DEPTH_FAR)
SR_SCALE = 2
ERP_TASKS = frozenset({'depth_erp', 'instance_erp', 'normal_erp', 'sr_erp'})
INPUT_TB = 'Input: a top partial equirectangular view and a bottom partial equirectangular view, each with a validity mask.'
INPUT_ERP = 'Input: a full equirectangular panorama.'
TASK_PROMPTS = {'stitch': dict(task=INPUT_TB + ' Task: equirectangular panorama stitching.', detail='Stitch the top and bottom partial equirectangular views into one seamless full panorama. Preserve the original pixels faithfully in the valid region of either input view. In the overlapping band blend consistently without ghosting, doubling, or color shift. Ensure the left and right image borders wrap around continuously, since the panorama is cyclic in longitude. Do not invent new objects in regions already covered by either input view.'), 'depth': dict(task=INPUT_TB + ' Task: equirectangular monocular panoramic depth estimation.', detail='Predict a dense depth map for the full equirectangular panorama implied by the top and bottom views. Render the depth on a logarithmic scale replicated across RGB channels, with near surfaces dark and far surfaces bright; regions without geometry such as sky are pure white. Preserve sharp depth discontinuities at object boundaries, keep large planar surfaces such as walls, floors and ceilings smooth, and ensure the depth is continuous across the left-right seam.'), 'instance': dict(task=INPUT_TB + ' Task: equirectangular panoramic instance segmentation.', detail='Predict a dense instance segmentation map for the full equirectangular panorama, rendered as a colour-coded image drawn from a fixed quantised palette. Every pixel of one object instance must carry exactly the same flat colour, with no gradients, texture, shading or noise inside a region. Keep boundaries crisp and tightly aligned with real object contours, merge sub-pixel fragments into the surrounding instance, and keep the labelling continuous across the left-right seam.'), 'normal': dict(task=INPUT_TB + ' Task: equirectangular panoramic surface normal estimation.', detail='Predict a dense surface normal map for the full equirectangular panorama, encoded as an RGB image whose channels carry the unit normal expressed in the local tangent frame of each pixel, mapped from [-1, 1] to [0, 1]. Every pixel must encode a unit-length vector. Keep the normal constant over flat surfaces such as walls, floors and ceilings, let it vary smoothly over curved surfaces, and change it sharply only at genuine geometric edges. Keep the field continuous across the left-right seam.'), 'sr': dict(task=INPUT_TB + ' Task: equirectangular panorama stitching and 2x detail restoration from blurred low-resolution views.', detail='Restore one sharp, high-fidelity panorama from the blurred, low-resolution top and bottom views. Recover fine high-frequency detail such as text, edges, thin structures and material texture, while keeping the global layout, geometry and colour of the inputs unchanged. Do not invent objects that are absent from the inputs, and do not over-sharpen into ringing or aliasing. Blend the overlapping band consistently and keep the restoration continuous across the left-right seam.'), 'depth_erp': dict(task=INPUT_ERP + ' Task: equirectangular monocular panoramic depth estimation.', detail='Predict a dense depth map for the full equirectangular panorama. Render the depth on a logarithmic scale replicated across RGB channels, with near surfaces dark and far surfaces bright; regions without geometry such as sky are pure white. Preserve sharp depth discontinuities at object boundaries, keep large planar surfaces such as walls, floors and ceilings smooth, and ensure the depth is continuous across the left-right seam.'), 'instance_erp': dict(task=INPUT_ERP + ' Task: equirectangular panoramic instance segmentation.', detail='Predict a dense instance segmentation map for the full equirectangular panorama, rendered as a colour-coded image drawn from a fixed quantised palette. Every pixel of one object instance must carry exactly the same flat colour, with no gradients, texture, shading or noise inside a region. Keep boundaries crisp and tightly aligned with real object contours, merge sub-pixel fragments into the surrounding instance, and keep the labelling continuous across the left-right seam.'), 'normal_erp': dict(task=INPUT_ERP + ' Task: equirectangular panoramic surface normal estimation.', detail='Predict a dense surface normal map for the full equirectangular panorama, encoded as an RGB image whose channels carry the unit normal expressed in the local tangent frame of each pixel, mapped from [-1, 1] to [0, 1]. Every pixel must encode a unit-length vector. Keep the normal constant over flat surfaces such as walls, floors and ceilings, let it vary smoothly over curved surfaces, and change it sharply only at genuine geometric edges. Keep the field continuous across the left-right seam.'), 'sr_erp': dict(task=INPUT_ERP + ' Task: equirectangular panorama 2x detail restoration from a blurred low-resolution view.', detail='Restore one sharp, high-fidelity panorama from the blurred, low-resolution equirectangular input. Recover fine high-frequency detail such as text, edges, thin structures and material texture, while keeping the global layout, geometry and colour of the input unchanged. Do not invent objects that are absent from the input, and do not over-sharpen into ringing or aliasing. Keep the restoration continuous across the left-right seam.')}

def format_baseline_sentence(baseline_m):
    if baseline_m is None:
        return 'The camera baseline is unknown.'
    return f'The camera baseline is {float(baseline_m):.3f} meters.'

def depth_to_norm(depth_m):
    d = np.clip(depth_m, DEPTH_EPS, DEPTH_FAR)
    return ((np.log(d) - _LOG_E) / (_LOG_F - _LOG_E)).astype(np.float32)

def norm_to_depth(v):
    return np.exp(np.clip(v, 0.0, 1.0) * (_LOG_F - _LOG_E) + _LOG_E)

def blur_masked(img_uint8, mask_hw, scale=SR_SCALE):
    (h, w) = img_uint8.shape[:2]
    m = mask_hw[..., None].astype(np.float32)
    x = img_uint8.astype(np.float32) * m
    lo_num = cv2.resize(x, (w // scale, h // scale), interpolation=cv2.INTER_AREA)
    lo_den = cv2.resize(m, (w // scale, h // scale), interpolation=cv2.INTER_AREA)
    lo = lo_num / np.maximum(lo_den[..., None] if lo_den.ndim == 2 else lo_den, 1e-06)
    up = cv2.resize(lo, (w, h), interpolation=cv2.INTER_CUBIC)
    return np.clip(up * m, 0, 255).astype(np.uint8)
