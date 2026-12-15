import cv2
import numpy as np

ERP_W, ERP_H = 1024, 512
VIEWS = ('front', 'right', 'back', 'left', 'top', 'bottom')
CAPTION_PROMPTS = ('Describe this panoramic view.', 'What can you see in this panoramic image?', 'Provide a brief description of this scene.', 'Describe the main elements visible in this panoramic view.')
_YAW_ROLL = {'front': 0, 'right': -(ERP_W // 4), 'back': ERP_W // 2, 'left': ERP_W // 4}
_PITCH_REMAP: dict = {}

def _build_pitch_remap(pitch_deg: float):
    if pitch_deg in _PITCH_REMAP:
        return _PITCH_REMAP[pitch_deg]
    theta = np.radians(pitch_deg)
    cos_t = np.cos(theta)
    sin_t = np.sin(theta)
    (H, W) = (ERP_H, ERP_W)
    (cols, rows) = np.meshgrid(np.arange(W, dtype=np.float64), np.arange(H, dtype=np.float64))
    lon_out = (cols / W - 0.5) * 2.0 * np.pi
    lat_out = (0.5 - rows / H) * np.pi
    x = np.cos(lat_out) * np.sin(lon_out)
    y = np.sin(lat_out)
    z = np.cos(lat_out) * np.cos(lon_out)
    y_src = cos_t * y + sin_t * z
    z_src = -sin_t * y + cos_t * z
    lon_src = np.arctan2(x, z_src)
    lat_src = np.arcsin(np.clip(y_src, -1.0, 1.0))
    map_x = ((lon_src / (2.0 * np.pi) + 0.5) * W).astype(np.float32)
    map_y = np.clip((0.5 - lat_src / np.pi) * H, 0.0, H - 1.001).astype(np.float32)
    _PITCH_REMAP[pitch_deg] = (map_x, map_y)
    return (map_x, map_y)

def rotate_erp_rgb(erp_rgb: np.ndarray, view: str) -> np.ndarray:
    if view in _YAW_ROLL:
        shift = _YAW_ROLL[view]
        return np.roll(erp_rgb, shift, axis=1) if shift else erp_rgb.copy()
    pitch = 90.0 if view == 'top' else -90.0
    (mx, my) = _build_pitch_remap(pitch)
    bgr = cv2.cvtColor(erp_rgb, cv2.COLOR_RGB2BGR)
    out = cv2.remap(bgr, mx, my, cv2.INTER_LINEAR, borderMode=cv2.BORDER_WRAP)
    return cv2.cvtColor(out, cv2.COLOR_BGR2RGB)
