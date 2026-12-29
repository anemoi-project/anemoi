import unittest
from unittest.mock import patch

import torch

from anemoi.layers.attention.mpa.backends.flashinfer_sm100 import flashinfer_sm100_sparse_attention
from anemoi.layers.attention.mpa.backends.native_sparse import ExplicitBlockMetadata


class FlashInferSM100ContractTests(unittest.TestCase):
    def test_other_architectures_never_import_a_fallback(self):
        query = torch.empty(1, 2, 64, 128, dtype=torch.bfloat16)
        for capability in ((9, 0), (12, 0)):
            with patch("torch.cuda.get_device_capability", return_value=capability):
                with self.assertRaises(RuntimeError):
                    flashinfer_sm100_sparse_attention(query, query, query, None, None, softmax_scale=0.1)

    def test_fp16_and_auto_split_are_not_silently_changed(self):
        query = torch.empty(1, 2, 64, 128, dtype=torch.float16)
        with patch("torch.cuda.get_device_capability", return_value=(10, 0)):
            with self.assertRaises(ValueError):
                flashinfer_sm100_sparse_attention(query, query, query, None, None, softmax_scale=0.1)
            with self.assertRaises(ValueError):
                query = query.bfloat16()
                flashinfer_sm100_sparse_attention(query, query, query, None, None, softmax_scale=0.1, kv_splits="auto")

    def test_cpu_mapping_only_preserves_explicit_metadata_and_input_views(self):
        query = torch.randn(1, 2, 128, 128, dtype=torch.bfloat16)
        key = torch.randn(1, 2, 192, 128, dtype=torch.bfloat16)
        value = torch.randn_like(key)
        metadata = ExplicitBlockMetadata(torch.arange(3, dtype=torch.int32).view(1, 1, 1, 3).expand(1, 2, 2, 3).contiguous(),
                                         torch.tensor([[[0, 2], [1, 3]]], dtype=torch.int32))
        lengths = torch.tensor([[64, 63, 1]], dtype=torch.int32)

        def fake_native(query_bshd, key_bshd, value_bshd, indices, **options):
            self.assertEqual(query_bshd.data_ptr(), query.data_ptr())
            self.assertEqual(key_bshd.data_ptr(), key.data_ptr())
            self.assertEqual(value_bshd.data_ptr(), value.data_ptr())
            self.assertIs(indices, metadata.indices)
            self.assertIs(options["q2k_block_nums"], metadata.counts)
            self.assertIs(options["block_sizes"], lengths)
            self.assertEqual(options["block_sparse_num"], 1)
            self.assertEqual(options["backend"], "cute")
            self.assertEqual(options["kv_splits"], 1)
            self.assertFalse(options["use_clc"])
            self.assertEqual([options[name] for name in ("q_scale", "k_scale", "v_scale")], [None, None, None])
            return query_bshd.contiguous(), torch.zeros(1, 2, 128)

        module = "anemoi.layers.attention.mpa.backends.flashinfer_sm100"
        with patch("torch.cuda.get_device_capability", return_value=(10, 0)), \
             patch(module + "._validate_native_sparse_inputs"), \
             patch(module + "._flashinfer_sm100_operator", return_value=fake_native):
            output, lse = flashinfer_sm100_sparse_attention(
                query, key, value, metadata, lengths, softmax_scale=0.071, allow_empty=True,
            )
        self.assertTrue(torch.equal(output, query))
        self.assertTrue(output.is_contiguous())
        self.assertEqual(lse.shape, (1, 2, 128))
