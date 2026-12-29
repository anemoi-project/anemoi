"""CPU tests of architecture/precision admission and per-call default isolation."""
import os
from unittest import TestCase
from unittest.mock import patch

import torch

from anemoi.layers.attention.mpa.hopper_runtime import active_hopper_profile, hopper_defaults, runtime_option


class HopperRuntimeDispatchTests(TestCase):
    def call(self, capability=(9,0), dtype=torch.bfloat16, backend="auto", **options):
        tensor = torch.empty(1,64,2,128,dtype=dtype)
        args = dict(prefix_tokens=0,query_block_size=64,retained_int8_ratio=0.,retained_fp16_ratio=1.)
        args.update(options)
        @hopper_defaults
        def body(*a,**kw):
            return active_hopper_profile(),runtime_option("ANEMOI_HOPPER_PREPARATION","original")
        with patch.dict(os.environ,{"ANEMOI_SPARSE_BACKEND":backend}), \
             patch("torch.cuda.get_device_capability",return_value=capability):
            return body(tensor,tensor,tensor,**args)

    def test_only_sm90_bf16_q64_auto_selects_optimized_path(self):
        self.assertEqual(self.call(),(True,"vector_fused"))
        for capability in ((8,9),(12,0),(10,0)):
            self.assertEqual(self.call(capability=capability),(False,"original"))
        self.assertEqual(self.call(dtype=torch.float16),(False,"original"))
        self.assertEqual(self.call(query_block_size=128),(False,"original"))
        self.assertEqual(self.call(retained_int8_ratio=.5,retained_fp16_ratio=.5),(False,"original"))

    def test_explicit_unsupported_never_falls_back(self):
        for options in (dict(capability=(12,0)),dict(dtype=torch.float16),dict(query_block_size=128),
                        dict(prefix_tokens=1,prefix_kv_precision="int8",prefix_query_precision="fp16")):
            with self.assertRaisesRegex(ValueError,"no fallback"):
                self.call(backend="hopper_cudnn",**options)

    def test_legacy_and_owned_opt_out_and_no_defaults_escape(self):
        for backend in ("legacy","hopper_native","cudnn","sm90"):
            self.assertEqual(self.call(backend=backend),(False,"original"))
        self.call()
        self.assertFalse(active_hopper_profile())
        self.assertEqual(runtime_option("ANEMOI_HOPPER_PREPARATION","original"),"original")

    def test_explicit_peripheral_override_is_honored(self):
        with patch.dict(os.environ,{"ANEMOI_HOPPER_PREPARATION":"original"}):
            self.assertEqual(self.call(),(True,"original"))
