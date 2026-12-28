import os
import unittest
from unittest.mock import patch

from anemoi.layers.attention.mpa.executor import _sparse_execution_backend


class NativeSparseDispatchTests(unittest.TestCase):
    def test_default_is_explicit_legacy(self):
        with patch.dict(os.environ, {"ANEMOI_SPARSE_BACKEND": "legacy"}):
            self.assertEqual(_sparse_execution_backend(64, True), "legacy")

    def test_native_requires_pure_fp16_q64(self):
        with patch.dict(os.environ, {"ANEMOI_SPARSE_BACKEND": "cudnn"}):
            self.assertEqual(_sparse_execution_backend(64, True), "cudnn")
            for block_size, pure_fp16 in ((128, True), (64, False)):
                with self.assertRaises(ValueError):
                    _sparse_execution_backend(block_size, pure_fp16)

    def test_unknown_backend_never_falls_back(self):
        with patch.dict(os.environ, {"ANEMOI_SPARSE_BACKEND": "missing"}):
            with self.assertRaises(ValueError):
                _sparse_execution_backend(64, True)
