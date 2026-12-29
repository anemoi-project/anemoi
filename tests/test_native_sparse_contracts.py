import unittest
from unittest.mock import patch

import torch

from anemoi.layers.attention.mpa.backends.native_sparse import fastvideo_hopper_sparse_attention


class FastVideoHopperContractTests(unittest.TestCase):
    def test_sm120_is_not_hopper(self):
        query = torch.empty(1, 2, 64, 128, dtype=torch.bfloat16)
        with patch("torch.cuda.get_device_capability", return_value=(12, 0)):
            with self.assertRaises(RuntimeError):
                fastvideo_hopper_sparse_attention(query, query, query, None, None, softmax_scale=128 ** -0.5)

    def test_fp16_is_not_implicitly_converted(self):
        query = torch.empty(1, 2, 64, 128, dtype=torch.float16)
        with patch("torch.cuda.get_device_capability", return_value=(9, 0)):
            with self.assertRaises(ValueError):
                fastvideo_hopper_sparse_attention(query, query, query, None, None, softmax_scale=128 ** -0.5)

    def test_custom_scale_is_not_silently_ignored(self):
        query = torch.empty(1, 2, 64, 128, dtype=torch.bfloat16)
        with patch("torch.cuda.get_device_capability", return_value=(9, 0)):
            with self.assertRaises(ValueError):
                fastvideo_hopper_sparse_attention(query, query, query, None, None, softmax_scale=0.071)
