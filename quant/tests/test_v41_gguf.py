"""CPU-only export checks; no checkpoint or GPU required."""
import os
from pathlib import Path
import sys
from types import SimpleNamespace
import unittest
from unittest.mock import patch

sys.path.insert(0, str(Path(__file__).parents[1] / 'v41'))
import v41_gguf as gguf


class ExportIdentity(unittest.TestCase):
    def setUp(self):
        env = patch.dict(os.environ)  # restores the caller's environment after each test
        env.start()
        self.addCleanup(env.stop)
        os.environ.pop('V41_NAME', None)
        os.environ.pop('V41_URL', None)

    def test_official_1214_index(self):
        digest = 'defec104573adef334cdd62afa003f4b939dbfdd5b027c1b429b040a6972e05e'
        self.assertEqual(gguf.source_identity(digest), (
            'DeepSeek V4.1 Flash 1214',
            'https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1214'))

    def test_legacy_identity(self):
        digest = '74b0686a3d2891980d5e303251b075a3bccae2c2ff650747db2620a649b98fa8'
        self.assertEqual(gguf.source_identity(digest), (
            'DeepSeek V4.1 Flash 1017 (ds41-102 quant)',
            'https://huggingface.co/deepseek-ai/DeepSeek-V4.1-Flash-1017'))

    def test_repacked_index_needs_explicit_release(self):
        with self.assertRaisesRegex(ValueError, '--source-release'):
            gguf.source_identity('0' * 64)
        self.assertEqual(gguf.source_identity('0' * 64, '1214')[0], 'DeepSeek V4.1 Flash 1214')

    def test_conflicting_release(self):
        digest = 'defec104573adef334cdd62afa003f4b939dbfdd5b027c1b429b040a6972e05e'
        with self.assertRaisesRegex(ValueError, '1214'):
            gguf.source_identity(digest, '1017')

    def test_env_overrides_text_but_not_release_checks(self):
        digest = 'defec104573adef334cdd62afa003f4b939dbfdd5b027c1b429b040a6972e05e'
        with patch.dict(os.environ, {'V41_NAME': 'custom', 'V41_URL': 'https://example.invalid/m'}):
            self.assertEqual(gguf.source_identity(digest), ('custom', 'https://example.invalid/m'))
            with self.assertRaisesRegex(ValueError, 'conflicts'):
                gguf.source_identity(digest, '1017')
            with self.assertRaisesRegex(ValueError, '--source-release'):
                gguf.source_identity('0' * 64)


class ScaleLayout(unittest.TestCase):
    def test_dry_run_checks_scales_without_reading_weights(self):
        # Exercise just the global tensors. FP4 stores two values per I8 byte;
        # FP8 has one scale per 32x32 block instead of one per row and 32 values.
        cfg = {'quantization_config': {'weight_block_size': [32, 32]}, 'text_config': dict(
            hidden_size=64, vocab_size=32, moe_intermediate_size=32, num_attention_heads=1,
            head_dim=32, q_lora_rank=32, o_lora_rank=32, o_groups=1, hc_mult=4,
            n_routed_experts=1, index_n_heads=1, index_head_dim=32)}
        info = {'embed.weight': ('BF16', [32, 64], 0, 0), 'norm.weight': ('BF16', [64], 0, 0)}
        for dtype, shape in [('F8_E4M3', [1, 2]), ('I8', [32, 4])]:
            with self.subTest(dtype=dtype):
                info['head.weight'] = (dtype, [32, 64], 0, 0)
                info['head.scale'] = ('F8_E8M0', shape, 0, 0)
                src = SimpleNamespace(info=info.__getitem__)
                _, _, claimed = gguf.build_plan(cfg, src, None, [])
                self.assertIn('head.scale', claimed)
                for bad in [('BF16', shape), ('F8_E8M0', [1, 1])]:
                    info['head.scale'] = (*bad, 0, 0)
                    with self.assertRaisesRegex(ValueError, 'head.scale'):
                        gguf.build_plan(cfg, src, None, [])
