from pathlib import Path

import cv2
import numpy as np
import torch

from lorikeet.data.transforms import TASK_PROMPTS, blur_masked, format_baseline_sentence

HEIGHT, WIDTH = 512, 1024
TASK_ORDER = ('stitch', 'depth', 'depth_erp', 'normal', 'normal_erp', 'instance', 'instance_erp',
              'sr', 'sr_erp', 'inpainting', 'outpainting', 'addition', 'erasure', 'caption_erp')
EDITING_PROMPTS = {
    'addition': 'Input: a full equirectangular panorama. Task: ERP object addition.',
    'erasure': 'Input: a full equirectangular panorama. Task: ERP object removal.',
    'inpainting': 'Input: a full equirectangular panorama. Task: ERP inpainting.',
    'outpainting': 'Input: a full equirectangular panorama with a black masked region indicating the area to expand. Task: ERP outpainting.',
}
PATH_FIELDS = ('image', 'top', 'bottom', 'mask_top', 'mask_bottom')
REQUEST_FIELDS = frozenset(('id', 'task', 'prompt', 'baseline', 'sr_input', 'caption_views',
                            'seed', 'steps', 'guidance', 'depth_ensemble', 'max_new_tokens', *PATH_FIELDS))


def validate_request(request, check_files=True):
    unknown = set(request) - REQUEST_FIELDS
    if unknown:
        raise ValueError(f'Unsupported request fields: {sorted(unknown)}')
    task = request.get('task')
    if task not in TASK_ORDER:
        raise ValueError(f'Unknown task: {task}')
    single_image = task.endswith('_erp') or task in EDITING_PROMPTS
    required = ('image',) if single_image else ('top', 'bottom', 'mask_top', 'mask_bottom')
    forbidden = ('top', 'bottom', 'mask_top', 'mask_bottom') if single_image else ('image',)
    if any(request.get(key) for key in forbidden):
        raise ValueError(f'{task} does not accept {forbidden}.')
    for key in required:
        if not request.get(key):
            raise ValueError(f'{task} requires {key}.')
        if check_files and not Path(request[key]).is_file():
            raise FileNotFoundError(f'The required {key} file is missing.')
    prompt = request.get('prompt')
    if prompt is not None and (not isinstance(prompt, str) or not prompt.strip()):
        raise ValueError('The prompt must be a nonempty string.')
    if task in EDITING_PROMPTS and not prompt:
        raise ValueError(f'{task} requires an instruction in prompt.')
    if prompt and task not in EDITING_PROMPTS and task != 'caption_erp':
        raise ValueError('Custom prompts are supported for editing and captioning only.')
    if request.get('sr_input', 'sharp') not in ('sharp', 'degraded'):
        raise ValueError('sr_input must be sharp or degraded.')
    if request.get('caption_views', 'single') not in ('single', 'six'):
        raise ValueError('caption_views must be single or six.')
    if request.get('caption_views', 'single') == 'six' and task != 'caption_erp':
        raise ValueError('Six-view inference is available for caption_erp only.')
    if not isinstance(request.get('depth_ensemble', True), bool):
        raise ValueError('depth_ensemble must be a boolean.')
    seed = request.get('seed', 42)
    if not isinstance(seed, int) or isinstance(seed, bool) or not 0 <= seed < 2 ** 63 - 2000:
        raise ValueError('The seed must be an integer in [0, 2**63 - 2000).')
    for key, default in (('steps', 50), ('max_new_tokens', 256)):
        value = request.get(key, default)
        if not isinstance(value, int) or isinstance(value, bool) or value < 1:
            raise ValueError(f'{key} must be a positive integer.')
    guidance = request.get('guidance', 4.5)
    if not isinstance(guidance, (int, float)) or not np.isfinite(guidance) or guidance < 0:
        raise ValueError('guidance must be finite and nonnegative.')
    baseline = request.get('baseline')
    if baseline is not None:
        if single_image:
            raise ValueError('Camera baseline applies to paired partial views only.')
        if not isinstance(baseline, (int, float)) or not np.isfinite(baseline) or baseline < 0:
            raise ValueError('baseline must be a finite nonnegative distance in meters.')


def read_rgb(path):
    value = cv2.imdecode(np.frombuffer(Path(path).read_bytes(), dtype=np.uint8), cv2.IMREAD_COLOR)
    if value is None:
        raise ValueError('Cannot decode the RGB image.')
    value = cv2.cvtColor(value, cv2.COLOR_BGR2RGB)
    if value.shape[:2] != (HEIGHT, WIDTH):
        value = cv2.resize(value, (WIDTH, HEIGHT), interpolation=cv2.INTER_AREA)
    return value


def read_mask(path):
    value = cv2.imdecode(np.frombuffer(Path(path).read_bytes(), dtype=np.uint8), cv2.IMREAD_GRAYSCALE)
    if value is None:
        raise ValueError('Cannot decode the validity mask.')
    if value.shape != (HEIGHT, WIDTH):
        value = cv2.resize(value, (WIDTH, HEIGHT), interpolation=cv2.INTER_NEAREST)
    return value > 127


def rgb_tensor(value):
    return torch.from_numpy(np.ascontiguousarray(value.transpose(2, 0, 1))).float() / 127.5 - 1


def prepare_inputs(request):
    validate_request(request)
    task = request['task']
    if task == 'caption_erp':
        from lorikeet.data.caption_views import VIEWS, rotate_erp_rgb

        rgb = read_rgb(request['image'])
        names = VIEWS if request.get('caption_views', 'single') == 'six' else ('front',)
        return {'views': torch.stack([rgb_tensor(rotate_erp_rgb(rgb, view)) for view in names]),
                'prompt': request.get('prompt', 'Describe this panoramic view.'),
                'max_new_tokens': request.get('max_new_tokens', 256)}
    if task.endswith('_erp') or task in EDITING_PROMPTS:
        image = read_rgb(request['image'])
        if task == 'sr_erp' and request.get('sr_input', 'sharp') == 'sharp':
            image = blur_masked(image, np.ones((HEIGHT, WIDTH), np.float32))
        top, bottom = rgb_tensor(image), torch.zeros(3, HEIGHT, WIDTH)
        mt, mb = torch.ones(HEIGHT, WIDTH), torch.zeros(HEIGHT, WIDTH)
        baseline = None
    else:
        mt, mb = [torch.from_numpy(read_mask(request[key]).astype(np.float32))
                  for key in ('mask_top', 'mask_bottom')]
        top, bottom = read_rgb(request['top']), read_rgb(request['bottom'])
        if task == 'sr' and request.get('sr_input', 'sharp') == 'sharp':
            top, bottom = blur_masked(top, mt.numpy()), blur_masked(bottom, mb.numpy())
        top, bottom = rgb_tensor(top), rgb_tensor(bottom)
        baseline = request.get('baseline')
    result = dict(pixel_values_top=top, pixel_values_bottom=bottom, mask_top=mt, mask_bottom=mb,
                  task=task)
    if task in EDITING_PROMPTS:
        result.update(task_text=EDITING_PROMPTS[task], detail_text=request['prompt'])
    else:
        result.update(task_text=TASK_PROMPTS[task]['task'], detail_text=TASK_PROMPTS[task]['detail'],
                      baseline_text=format_baseline_sentence(baseline))
    return result
