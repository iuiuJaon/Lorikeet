import json
import contextlib
import io
import subprocess
import sys
import tempfile
import unittest
from pathlib import Path
from types import SimpleNamespace
from unittest.mock import patch

import cv2
import numpy as np
import torch
from torch import nn

from lorikeet.checkpoint import load_checkpoint, read_checkpoint
from lorikeet.cli import read_requests
from lorikeet.diagnostics import run_cli
from lorikeet.data.transforms import blur_masked, depth_to_norm
from lorikeet.inputs import EDITING_PROMPTS, TASK_ORDER, prepare_inputs, validate_request
from lorikeet.models.flux2_vae_utils import pack_latents, patchify_latents, unpack_latents, unpatchify_latents
from lorikeet.pipeline import geometric_depth_ensemble, predict, save_prediction

ROOT = Path(__file__).resolve().parents[1]


class FakeModel:
    device = torch.device('cpu')

    def __init__(self, depths=None):
        self.calls = []
        self.depths = iter(depths or [1])

    def generate_erp(self, **inputs):
        self.calls.append(inputs)
        value = float(depth_to_norm(next(self.depths))) * 2 - 1
        return torch.full((1, 3, 512, 1024), value)

    def caption(self, **inputs):
        return ['A room with a table.'] * len(inputs['views'])


class InferenceTests(unittest.TestCase):
    @classmethod
    def setUpClass(cls):
        torch.set_num_threads(1)

    def setUp(self):
        self.directory = tempfile.TemporaryDirectory()
        self.addCleanup(self.directory.cleanup)
        self.root = Path(self.directory.name)
        self.image = self.root / 'image.png'
        self.mt, self.mb = self.root / 'mt.png', self.root / 'mb.png'
        self.rgb = np.full((512, 1024, 3), 80, np.uint8)
        cv2.imwrite(str(self.image), self.rgb)
        cv2.imwrite(str(self.mt), np.full((512, 1024), 255, np.uint8))
        cv2.imwrite(str(self.mb), np.zeros((512, 1024), np.uint8))

    def request(self, task):
        if task.endswith('_erp') or task in EDITING_PROMPTS:
            value = {'task': task, 'image': str(self.image)}
        else:
            value = {'task': task, 'top': str(self.image), 'bottom': str(self.image),
                     'mask_top': str(self.mt), 'mask_bottom': str(self.mb)}
        if task in EDITING_PROMPTS:
            value['prompt'] = 'Remove the chair.'
        return value

    def test_all_fourteen_branches_prepare_without_training_data(self):
        self.assertEqual(len(TASK_ORDER), 14)
        for task in TASK_ORDER:
            with self.subTest(task=task):
                inputs = prepare_inputs(self.request(task))
                if task == 'caption_erp':
                    self.assertEqual(inputs['views'].shape, (1, 3, 512, 1024))
                else:
                    self.assertEqual(inputs['pixel_values_top'].shape, (3, 512, 1024))
                    self.assertEqual(inputs['pixel_values_bottom'].shape, (3, 512, 1024))
                    self.assertEqual(inputs['mask_top'].shape, (512, 1024))
                    self.assertNotIn('edit_mask', inputs)

    def test_one_editing_instruction_and_no_reference_conditioning(self):
        for task in EDITING_PROMPTS:
            request = self.request(task)
            inputs = prepare_inputs(request)
            self.assertEqual(inputs['detail_text'], request['prompt'])
            self.assertEqual(inputs['task_text'], EDITING_PROMPTS[task])
            self.assertTrue(inputs['mask_top'].all())
            self.assertFalse(inputs['mask_bottom'].any())
            self.assertEqual(inputs['pixel_values_bottom'].count_nonzero(), 0)
        for key in ('target', 'edit_mask', 'roi'):
            with self.assertRaisesRegex(ValueError, 'Unsupported request fields'):
                validate_request({**self.request('erasure'), key: 'unused'})

    def test_invalid_requests_fail_before_model_loading(self):
        cases = [
            {'task': 'unknown'}, {'task': 'stitch', 'image': str(self.image)},
            {**self.request('erasure'), 'prompt': ''},
            {**self.request('depth_erp'), 'baseline': 0.1},
            {**self.request('depth_erp'), 'steps': 0},
            {**self.request('depth_erp'), 'guidance': float('nan')},
            {**self.request('depth_erp'), 'depth_ensemble': 1},
        ]
        for value in cases:
            with self.subTest(value=value), self.assertRaises(ValueError):
                validate_request(value)

    def test_sr_degradation_is_applied_exactly_once(self):
        rng = np.random.default_rng(7)
        rgb = rng.integers(0, 256, (512, 1024, 3), dtype=np.uint8)
        cv2.imwrite(str(self.image), cv2.cvtColor(rgb, cv2.COLOR_RGB2BGR))
        for task in ('sr', 'sr_erp'):
            request = self.request(task)
            sharp = prepare_inputs(request)['pixel_values_top'].numpy()
            degraded = prepare_inputs({**request, 'sr_input': 'degraded'})['pixel_values_top'].numpy()
            expected = blur_masked(rgb, np.ones((512, 1024), np.float32))
            np.testing.assert_allclose(sharp, expected.transpose(2, 0, 1) / 127.5 - 1, atol=1e-7)
            np.testing.assert_allclose(degraded, rgb.transpose(2, 0, 1) / 127.5 - 1, atol=1e-7)
            self.assertFalse(np.array_equal(sharp, degraded))

    def test_partial_views_preserve_baseline_and_masks(self):
        inputs = prepare_inputs({**self.request('stitch'), 'baseline': 0.15})
        self.assertEqual(inputs['baseline_text'], 'The camera baseline is 0.150 meters.')
        self.assertTrue(inputs['mask_top'].all())
        self.assertFalse(inputs['mask_bottom'].any())

    def test_three_seed_depth_ensemble_matches_meter_geometry(self):
        model = FakeModel([1, 8, 27])
        result = predict(model, {**self.request('depth_erp'), 'seed': 42}, progress_bar=False)
        self.assertEqual(result['seeds'], [42, 1042, 2042])
        self.assertEqual([c['generator'].initial_seed() for c in model.calls], [42, 1042, 2042])
        np.testing.assert_allclose(result['arrays']['depth_ensemble.npy'], 6, rtol=1e-6)
        np.testing.assert_allclose(result['arrays']['depth_single.npy'], 1, rtol=1e-6)
        self.assertTrue(all(c['num_steps'] == 50 and c['cfg_scale'] == 4.5 for c in model.calls))
        with self.assertRaises(ValueError):
            geometric_depth_ensemble([np.zeros((2, 3))] * 3)

    def test_single_seed_depth_and_raw_normals_are_preserved(self):
        result = predict(FakeModel([8]), {**self.request('depth_erp'), 'depth_ensemble': False})
        self.assertEqual(result['seeds'], [42])
        self.assertNotIn('depth_ensemble.npy', result['arrays'])
        model = FakeModel([8])
        result = predict(model, self.request('normal_erp'))
        self.assertEqual(result['arrays']['normals.npy'].shape, (512, 1024, 3))
        expected = float(depth_to_norm(8)) * 2 - 1
        np.testing.assert_allclose(result['arrays']['normals.npy'], expected)

    def test_caption_six_views_return_complete_mapping(self):
        result = predict(FakeModel(), {**self.request('caption_erp'), 'caption_views': 'six'})
        self.assertEqual(list(result['captions']), ['front', 'right', 'back', 'left', 'top', 'bottom'])

    def test_outputs_and_overwrite_protection(self):
        result = predict(FakeModel([1, 8, 27]), self.request('depth_erp'))
        output = self.root / 'output'
        metadata = save_prediction(result, output)
        np.testing.assert_allclose(np.load(output / 'depth_ensemble.npy'), 6, rtol=1e-6)
        self.assertEqual(cv2.imread(str(output / 'prediction.png')).shape, (512, 1024, 3))
        self.assertEqual(json.loads((output / 'metadata.json').read_text()), metadata)
        with self.assertRaises(FileExistsError):
            save_prediction(result, output)

    def test_manifest_paths_and_unsafe_or_colliding_ids(self):
        manifest = self.root / 'requests.jsonl'
        request = {**self.request('erasure'), 'image': 'image.png', 'id': 'erasure/sample'}
        manifest.write_text(json.dumps(request) + '\n')
        rows = read_requests(manifest)
        self.assertEqual(rows[0]['image'], str(self.image))
        for ident in ('../escape', '/absolute', 'double//slash', 'back\\slash', '.'):
            manifest.write_text(json.dumps({**request, 'id': ident}) + '\n')
            with self.assertRaises(ValueError):
                read_requests(manifest)
        for ids in (('a', 'a'), ('a', 'a/b')):
            manifest.write_text(''.join(json.dumps({**request, 'id': i}) + '\n' for i in ids))
            with self.assertRaises(ValueError):
                read_requests(manifest)

    def test_checkpoint_omissions_only_allow_backbone_parameters(self):
        model = nn.Module()
        model.vae = nn.Linear(2, 2)
        model.vae.register_buffer('running_mean', torch.zeros(2))
        model.visual_encoder = nn.Linear(2, 2)
        model.connector_2 = nn.Linear(2, 2)
        model.requires_grad_(False)
        weights = {k: v.clone() for k, v in model.state_dict().items()
                   if not k.startswith(('vae.weight', 'vae.bias', 'visual_encoder.'))}
        self.assertEqual(load_checkpoint(model, weights)['omitted_backbone_parameters'], 4)
        for key in ('connector_2.weight', 'vae.running_mean'):
            bad = {k: v for k, v in weights.items() if k != key}
            with self.assertRaisesRegex(ValueError, 'missing='):
                load_checkpoint(model, bad)
        with self.assertRaisesRegex(ValueError, 'shape_mismatch='):
            load_checkpoint(model, {**weights, 'connector_2.weight': torch.zeros(3, 2)})
        with self.assertRaisesRegex(ValueError, 'unexpected='):
            load_checkpoint(model, {**weights, 'unknown': torch.zeros(1)})

    def test_tensor_checkpoint_formats_and_external_export(self):
        weights = {'layer.weight': torch.ones(2, 3)}
        for index, payload in enumerate((weights, {'module': weights}, {'state_dict': weights})):
            path = self.root / f'checkpoint_{index}.pt'
            torch.save(payload, path)
            torch.testing.assert_close(read_checkpoint(path)['layer.weight'], weights['layer.weight'])
        source, destination = self.root / 'checkpoint_1.pt', self.root / 'exported.pt'
        result = subprocess.run([sys.executable, '-B', str(ROOT / 'tools/export_inference_checkpoint.py'),
                                 '--input', str(source), '--output', str(destination)], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertEqual(json.loads(result.stdout)['status'], 'export_complete')
        self.assertNotIn(str(self.root), result.stdout + result.stderr)
        torch.testing.assert_close(read_checkpoint(destination)['layer.weight'], weights['layer.weight'])
        malformed = self.root / 'malformed.pt'
        torch.save({'not_a_tensor': 'value'}, malformed)
        with self.assertRaises(ValueError):
            read_checkpoint(malformed)

    def test_latent_layout_round_trips(self):
        value = torch.arange(2 * 3 * 8 * 16).reshape(2, 3, 8, 16).float()
        torch.testing.assert_close(unpatchify_latents(patchify_latents(value)), value)
        tokens, hw = pack_latents(value)
        torch.testing.assert_close(unpack_latents(tokens, hw), value)

    def test_instance_decoder_preserves_cyclic_object_identity(self):
        from lorikeet.instance import decode_v32
        from lorikeet.models.instance_palette import PALETTE

        rgb = np.zeros((64, 128, 3), np.uint8)
        rgb[:, :20] = PALETTE[0]
        rgb[:, -20:] = PALETTE[0]
        rgb[:, 40:80] = PALETTE[1]
        labels = decode_v32(rgb)
        self.assertEqual(labels.dtype, np.int32)
        self.assertGreater(labels[32, 0], 0)
        self.assertEqual(labels[32, 0], labels[32, -1])
        self.assertNotEqual(labels[32, 0], labels[32, 60])

    def test_cli_help_and_input_validation_need_no_model_files(self):
        result = subprocess.run([sys.executable, '-B', str(ROOT / 'infer.py'), '--help'], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        result = subprocess.run([sys.executable, '-B', str(ROOT / 'infer.py'), '--checkpoint', 'absent.pt',
                                 '--task', 'erasure', '--image', str(self.image), '--prompt', 'Remove the chair.',
                                 '--output', str(self.root / 'unused'), '--validate-only'], capture_output=True, text=True)
        self.assertEqual(result.returncode, 0, result.stderr)
        self.assertIn('inputs_valid', result.stdout)
        self.assertFalse((self.root / 'unused').exists())

    def test_cli_failures_do_not_echo_paths_arguments_or_tracebacks(self):
        missing = str(self.root / 'private_model.pt')
        for extra in ([
            '--checkpoint', missing, '--task', 'erasure', '--image', str(self.image),
            '--prompt', 'Remove the chair.', '--output', str(self.root / 'output'),
        ], ['--checkpoint', missing, '--output', str(self.root), '--unknown', missing]):
            result = subprocess.run([sys.executable, '-B', str(ROOT / 'infer.py'), *extra],
                                    capture_output=True, text=True)
            self.assertNotEqual(result.returncode, 0)
            text = result.stdout + result.stderr
            self.assertNotIn(str(self.root), text)
            self.assertNotIn(str(ROOT), text)
            self.assertNotIn('Traceback', text)
        result = subprocess.run([
            sys.executable, '-B', str(ROOT / 'tools/export_inference_checkpoint.py'),
            '--input', missing, '--output', str(self.root / 'exported.pt'),
        ], capture_output=True, text=True)
        self.assertNotEqual(result.returncode, 0)
        self.assertEqual(json.loads(result.stderr)['error'], 'missing_file')
        self.assertNotIn(str(self.root), result.stdout + result.stderr)

    def test_dependency_exceptions_are_reported_without_raw_details(self):
        output = io.StringIO()
        error = RuntimeError(f'Cannot load {self.root}; credential=private-test-value')
        with contextlib.redirect_stderr(output):
            status = run_cli(lambda: (_ for _ in ()).throw(error))
        self.assertEqual(status, 1)
        self.assertEqual(json.loads(output.getvalue())['error'], 'runtime_error')
        self.assertNotIn(str(self.root), output.getvalue())
        self.assertNotIn('private-test-value', output.getvalue())

    def test_successful_cli_output_and_metadata_omit_local_paths(self):
        from lorikeet.cli import main

        output = self.root / 'prediction'
        checkpoint = self.root / 'dummy.pt'
        checkpoint.touch()
        stdout = io.StringIO()
        with patch('lorikeet.loading.build_model', return_value=(FakeModel(), {'loaded_tensors': 1})), \
                contextlib.redirect_stdout(stdout):
            status = main([
                '--checkpoint', str(checkpoint), '--task', 'erasure', '--image', str(self.image),
                '--prompt', 'Remove the chair.', '--output', str(output), '--quiet',
            ])
        self.assertEqual(status, 0)
        records = [json.loads(line) for line in stdout.getvalue().splitlines()]
        self.assertEqual(records[-1]['status'], 'complete')
        self.assertNotIn('output', records[-1])
        self.assertNotIn(str(self.root), stdout.getvalue())
        metadata = (output / 'metadata.json').read_text()
        self.assertNotIn(str(self.root), metadata)
        self.assertEqual(json.loads(metadata)['instruction'], 'Remove the chair.')


if __name__ == '__main__':
    unittest.main()
