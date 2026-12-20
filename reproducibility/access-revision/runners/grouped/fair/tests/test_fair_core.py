"""Independent objective oracle plus mandatory-on-server Torch CPU tests."""
import copy
import importlib.util
import math
from pathlib import Path
import random
import sys
import unittest

import numpy as np

ROOT = Path(__file__).resolve().parents[1]
sys.path.insert(0, str(ROOT))
import fair_core as fair

HAS_TORCH = importlib.util.find_spec("torch") is not None
if HAS_TORCH:
    import torch


class NumpyObjectiveTests(unittest.TestCase):
    def fixture(self):
        rng = np.random.default_rng(20261119)
        return (rng.normal(size=(3, 5)), rng.normal(size=(2, 5)),
                rng.normal(size=(3, 2)), rng.normal(size=(3, 2)) / 10)

    def test_official_column_cosine_and_squared_norm_formula(self):
        target, a, b, delta = self.fixture()
        predicted = (b + delta) @ a
        expected = 1 - np.mean(np.sum(target * predicted, axis=0) /
                               (np.linalg.norm(target, axis=0) * np.linalg.norm(predicted, axis=0)))
        expected += .17 * np.sum(delta * delta)
        observed, gradient = fair.numpy_objective_gradient(target, a, b, delta, .17)
        self.assertAlmostEqual(observed, expected, places=14)
        self.assertEqual(gradient.shape, b.shape)

    def test_analytic_gradient_matches_central_differences(self):
        target, a, b, delta = self.fixture()
        _, gradient = fair.numpy_objective_gradient(target, a, b, delta, .17)
        numerical = np.zeros_like(delta)
        step = 1e-6
        for position in np.ndindex(delta.shape):
            plus, minus = delta.copy(), delta.copy()
            plus[position] += step; minus[position] -= step
            left, _ = fair.numpy_objective_gradient(target, a, b, plus, .17)
            right, _ = fair.numpy_objective_gradient(target, a, b, minus, .17)
            numerical[position] = (left - right) / (2 * step)
        np.testing.assert_allclose(gradient, numerical, rtol=2e-6, atol=2e-9)

    def test_zero_target_is_finite_and_only_regularization_has_gradient(self):
        target, a, b, delta = self.fixture()
        value, gradient = fair.numpy_objective_gradient(np.zeros_like(target), a, b, delta, .3)
        self.assertAlmostEqual(value, 1 + .3 * np.sum(delta * delta))
        np.testing.assert_allclose(gradient, .6 * delta, rtol=0, atol=0)

    def test_zero_prediction_is_finite(self):
        target, a, b, delta = self.fixture()
        value, gradient = fair.numpy_objective_gradient(target, a, np.zeros_like(b), np.zeros_like(delta))
        self.assertEqual(value, 1)
        self.assertTrue(np.isfinite(gradient).all())

    def test_sample_weights_are_not_silently_uniform(self):
        weights = fair.normalized_weights([2, 5, 3], 3)
        np.testing.assert_array_equal(weights, np.array([.2, .5, .3]))
        a = [np.array([[1., 2.]]), np.array([[3., 1.]]), np.array([[-2., 4.]])]
        b = [np.array([[2.], [1.]]), np.array([[-1.], [3.]]), np.array([[4.], [-2.]])]
        average_a = sum(w * x for w, x in zip(weights, a))
        average_b = sum(w * x for w, x in zip(weights, b))
        ideal = sum(w * y @ x for w, x, y in zip(weights, a, b))
        self.assertGreater(np.linalg.norm(ideal - average_b @ average_a), 1)

    def test_bad_weights_fail_closed(self):
        for values in ([], [0, 1], [-1, 2], [float('inf'), 2], [float('nan'), 2], [[1, 2]]):
            with self.subTest(values=values), self.assertRaises(ValueError):
                fair.normalized_weights(values)
        with self.assertRaises(ValueError):
            fair.normalized_weights([1, 2], 3)

    def test_settings_reject_unknown_nonfinite_and_invalid_values(self):
        for settings in ({'iterations': 0}, {'iterations': True}, {'iterations': 1.5},
                         {'learning_rate': 0}, {'lambda_reg': -1}, {'epsilon': 0},
                         {'learning_rate': float('nan')}, {'unknown': 1}):
            with self.subTest(settings=settings), self.assertRaises(ValueError):
                fair.validate_settings(settings)
        self.assertEqual(fair.validate_settings(), fair.DEFAULT_SETTINGS)

    def test_invalid_shapes_and_nonfinite_oracle_inputs_are_rejected(self):
        target, a, b, delta = self.fixture()
        for bad_target in (target[:, :2], np.full_like(target, np.nan), target[0]):
            with self.assertRaises(ValueError):
                fair.numpy_objective_gradient(bad_target, a, b, delta)

    def test_full_thousand_step_reference_is_deterministic_and_improves_objective(self):
        target, a, b, delta = self.fixture()
        first, d1 = fair.refine_numpy(target, a, b, seed=11)
        second, d2 = fair.refine_numpy(target, a, b, seed=11)
        np.testing.assert_array_equal(first, second)
        self.assertEqual(d1, d2)
        self.assertEqual(d1['iterations'], 1000)
        self.assertLess(d1['final_objective'], d1['initial_objective'])

    def test_rank_degenerate_mean_A_is_not_claimed_exact_reconstruction(self):
        target = np.eye(2)
        a, b = np.zeros((1, 2)), np.zeros((2, 1))
        corrected, detail = fair.refine_numpy(target, a, b, {'iterations': 20}, seed=3)
        np.testing.assert_array_equal(corrected @ a, np.zeros_like(target))
        self.assertEqual(np.linalg.norm(target - corrected @ a), math.sqrt(2))
        self.assertLess(detail['final_objective'], detail['initial_objective'])

    def test_reference_never_mutates_inputs_or_global_numpy_rng(self):
        target, a, b, delta = self.fixture()
        old = [x.copy() for x in (target, a, b, delta)]
        state = copy.deepcopy(np.random.get_state())
        fair.refine_numpy(target, a, b, {'iterations': 3}, initial_delta=delta)
        for before, after in zip(old, (target, a, b, delta)):
            np.testing.assert_array_equal(before, after)
        after = np.random.get_state()
        self.assertEqual(state[0], after[0]); np.testing.assert_array_equal(state[1], after[1])
        self.assertEqual(state[2:], after[2:])


@unittest.skipUnless(HAS_TORCH, 'Torch absent locally; mandatory CPU tests on server')
class TorchAggregateTests(unittest.TestCase):
    def setUp(self):
        torch.set_num_threads(1)
        generator = torch.Generator(device='cpu').manual_seed(17)
        shapes = {'lin.lora_A': (2, 4), 'lin.lora_B': (3, 2),
                  'conv.lora_A': (2, 1, 3, 3), 'conv.lora_B': (4, 2, 1, 1),
                  'attn.lora_A': (3, 2, 4), 'attn.lora_B': (3, 4, 2), 'head.weight': (2, 3)}
        self.clients = [{key: torch.randn(shape, generator=generator) for key, shape in shapes.items()} for _ in range(3)]
        for index, client in enumerate(self.clients):
            client['counter'] = torch.tensor(index, dtype=torch.int64)
        self.previous = {key: value.clone() for key, value in self.clients[0].items()}
        self.previous['counter'] = torch.tensor(19, dtype=torch.int64)
        self.specs = [{'a_key': prefix + '.lora_A', 'b_key': prefix + '.lora_B', 'kind': kind, 'scaling': 2.}
                      for prefix, kind in [('lin', 'linear'), ('conv', 'conv2d'), ('attn', 'mha_qkv')]]
        self.settings = {'iterations': 3, 'learning_rate': .01, 'lambda_reg': 1.}

    def aggregate(self, **kwargs):
        return fair.aggregate_fair(kwargs.pop('clients', self.clients), [2, 5, 3], self.previous,
                                   kwargs.pop('specs', self.specs), kwargs.pop('settings', self.settings),
                                   kwargs.pop('seed', 5), **kwargs)

    def test_float64_objective_and_autograd_match_independent_oracle(self):
        target, a, b, delta = NumpyObjectiveTests().fixture()
        expected, gradient = fair.numpy_objective_gradient(target, a, b, delta, .17)
        target, a, b = [torch.tensor(x, dtype=torch.float64) for x in (target, a, b)]
        correction = torch.tensor(delta, dtype=torch.float64, requires_grad=True)
        actual = 1 - torch.nn.functional.cosine_similarity(target, (b + correction) @ a, dim=0, eps=1e-8).mean()
        actual = actual + .17 * correction.square().sum()
        actual.backward()
        self.assertAlmostEqual(float(actual.detach()), expected, places=13)
        np.testing.assert_allclose(correction.grad.numpy(), gradient, rtol=1e-11, atol=1e-12)

    def test_shapes_dtypes_payload_and_five_independent_blocks_are_preserved(self):
        result, diagnostics = self.aggregate()
        self.assertEqual(set(result), set(self.previous))
        self.assertEqual(diagnostics['adapter_count'], 3)
        self.assertEqual(diagnostics['factor_block_count'], 5)
        self.assertEqual(sum(x.numel() * x.element_size() for x in result.values()),
                         sum(x.numel() * x.element_size() for x in self.previous.values()))
        for key, value in result.items():
            self.assertEqual(value.shape, self.previous[key].shape)
            self.assertEqual(value.dtype, self.previous[key].dtype)
            self.assertEqual(value.device.type, 'cpu')
            self.assertTrue(bool(torch.isfinite(value).all()))

    def test_non_B_values_match_original_server_accumulation_exactly(self):
        result, _ = self.aggregate()
        for key in result:
            if key.endswith('lora_B'):
                continue
            if key == 'counter':
                expected = self.previous[key]
            else:
                expected = torch.zeros_like(result[key])
                for weight, state in zip(fair.normalized_weights([2, 5, 3]), self.clients):
                    expected.add_(state[key], alpha=float(weight))
            self.assertTrue(torch.equal(result[key], expected), key)

    def test_all_inputs_and_global_RNGs_are_preserved(self):
        before_clients = [{k: v.clone() for k, v in c.items()} for c in self.clients]
        before_previous = {k: v.clone() for k, v in self.previous.items()}
        torch_before = torch.get_rng_state().clone()
        numpy_before = copy.deepcopy(np.random.get_state()); python_before = random.getstate()
        self.aggregate()
        self.assertTrue(torch.equal(torch_before, torch.get_rng_state()))
        self.assertEqual(python_before, random.getstate())
        numpy_after = np.random.get_state()
        np.testing.assert_array_equal(numpy_before[1], numpy_after[1])
        self.assertEqual(numpy_before[0], numpy_after[0]); self.assertEqual(numpy_before[2:], numpy_after[2:])
        for left, right in zip(before_clients, self.clients):
            self.assertTrue(all(torch.equal(left[k], right[k]) for k in left))
        self.assertTrue(all(torch.equal(before_previous[k], self.previous[k]) for k in before_previous))

    def test_seeded_output_is_deterministic_and_spec_order_independent(self):
        first, d1 = self.aggregate()
        second, d2 = self.aggregate(specs=list(reversed(self.specs)))
        self.assertTrue(all(torch.equal(first[k], second[k]) for k in first))
        self.assertEqual(d1, d2)

    def test_refinement_runs_inside_no_grad_without_leaking_grad_mode(self):
        with torch.no_grad():
            result, diagnostics = self.aggregate()
            self.assertFalse(torch.is_grad_enabled())
        self.assertEqual(diagnostics['factor_block_count'], 5)

    def test_missing_duplicate_or_mispaired_factors_fail_closed(self):
        bads = [self.specs[:-1], self.specs + [self.specs[0]],
                [dict(self.specs[0], b_key='head.weight')] + self.specs[1:]]
        for specs in bads:
            with self.subTest(specs=specs), self.assertRaises(ValueError):
                self.aggregate(specs=specs)

    def test_client_key_dtype_and_nonfinite_mismatches_are_rejected(self):
        for case in ('key', 'dtype', 'nan'):
            clients = [{k: v.clone() for k, v in c.items()} for c in self.clients]
            if case == 'key':
                del clients[1]['lin.lora_A']
            elif case == 'dtype':
                clients[1]['lin.lora_A'] = clients[1]['lin.lora_A'].double()
            else:
                clients[1]['lin.lora_A'][0, 0] = float('nan')
            with self.subTest(case=case), self.assertRaises(ValueError):
                self.aggregate(clients=clients)

    def test_bad_seed_scaling_and_kind_are_rejected(self):
        for seed in (-1, True, 2 ** 63):
            with self.assertRaises(ValueError):
                self.aggregate(seed=seed)
        for change in ({'scaling': 0}, {'scaling': float('inf')}, {'kind': 'unknown'}):
            specs = [dict(self.specs[0], **change)] + self.specs[1:]
            with self.assertRaises(ValueError):
                self.aggregate(specs=specs)

    def test_bad_MHA_and_conv_shapes_are_rejected(self):
        with self.assertRaises(ValueError):
            fair._factor_blocks(torch.zeros(2, 3, 4), torch.zeros(2, 4, 3), 'mha_qkv')
        with self.assertRaises(ValueError):
            fair._factor_blocks(torch.zeros(2, 3, 3, 3), torch.zeros(4, 2, 3, 3), 'conv2d')

    def test_numpy_and_torch_one_step_match_for_identical_initial_correction(self):
        target, a, b, delta = NumpyObjectiveTests().fixture()
        settings = {'iterations': 1, 'learning_rate': .01, 'lambda_reg': .17}
        expected, _ = fair.refine_numpy(target, a, b, settings, initial_delta=delta)
        tensor_delta = torch.tensor(delta, dtype=torch.float64, requires_grad=True)
        ta, tb, tt = [torch.tensor(x, dtype=torch.float64) for x in (a, b, target)]
        loss = 1 - torch.nn.functional.cosine_similarity(tt, (tb + tensor_delta) @ ta, dim=0).mean()
        loss += .17 * tensor_delta.square().sum()
        loss.backward()
        with torch.no_grad():
            tensor_delta.add_(tensor_delta.grad, alpha=-.01)
        np.testing.assert_allclose((tb + tensor_delta.detach()).numpy(), expected, rtol=1e-13, atol=1e-14)


if __name__ == '__main__':
    unittest.main()
