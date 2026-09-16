"""Online P-scale/layout check on actual Dense-captured activations.

Run with ANEMOI_SM120_D64_CAPTURE set, as for test_sm120_d64_cuda.
The software calculation checks the specified quantization arithmetic;
reported quality metrics continue to use the original Dense output only.
"""
import unittest

import torch

from tests.test_sm120_d64_cuda import CAPTURE, prepare_case, phase_call


def unpack_fp4(data):
    code = torch.stack((data & 15, data >> 4), -1).flatten(-2).long()
    values = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], device=data.device)
    return values[code & 7] * torch.where(code < 8, 1., -1.)


def quantize_positive(value):
    midpoints = torch.tensor([.25, .75, 1.25, 1.75, 2.5, 3.5, 5.], device=value.device)
    codes = torch.bucketize(value.contiguous(), midpoints)
    ties = value == midpoints[codes.clamp_max(6)]
    codes += (ties & (codes % 2 == 1)).long()
    values = torch.tensor([0., .5, 1., 1.5, 2., 3., 4., 6.], device=value.device)
    return values[codes]


@unittest.skipUnless(CAPTURE.is_file() and torch.cuda.is_available()
                     and torch.cuda.get_device_capability() == (12, 0),
                     "requires indexed Dense capture and SM120")
class OnlineProbabilityTests(unittest.TestCase):
    @torch.inference_mode()
    def test_physical_k16_groups_and_row_selectors(self):
        for dim in (64, 128):
            for block in (64, 128):
                for tokens in (13, 64, 197):
                    with self.subTest(dim=dim, block=block, tokens=tokens):
                        p, _, _, valid, _, scales = prepare_case(block, head_dim=dim, tokens=tokens)
                        q = unpack_fp4(p[5]) * p[6].view(torch.float8_e4m3fn).float().repeat_interleave(16, -1)
                        k = unpack_fp4(p[7]) * p[8].view(torch.float8_e4m3fn).float().repeat_interleave(16, -1)
                        rows = torch.arange(k.size(2), device=k.device)
                        local = rows % 32
                        permutation = rows - local + (local // 8) * 2 + ((local % 8) // 2) * 8 + local % 2
                        k = k[:, ::2, permutation].repeat_interleave(2, 1)
                        vscale = p[10].view(1, 4, -1, dim, 4).permute(0, 1, 3, 2, 4).flatten(-2)
                        v = (unpack_fp4(p[9]) * vscale.view(torch.float8_e4m3fn).float().repeat_interleave(16, -1))
                        v = v[:, ::2].repeat_interleave(2, 1).transpose(-1, -2)
                        scores = (q @ k.transpose(-1, -2)) * (dim ** -.5)
                        scores[..., tokens:] = -torch.inf
                        maximum = torch.full_like(scores[..., :1], -torch.inf)
                        denominator = torch.zeros_like(maximum)
                        numerator = torch.zeros_like(q)
                        for start in range(0, k.size(2), 64):
                            current = scores[..., start:start + 64]
                            new_max = torch.maximum(maximum, current.amax(-1, keepdim=True))
                            rescale = torch.exp(maximum - new_max)
                            probability = torch.exp(current - new_max)
                            groups = probability.unflatten(-1, (4, 16))
                            encoded = (groups.amax(-1, keepdim=True) * 448).to(torch.float8_e4m3fn).float()
                            inverse = torch.where(encoded != 0, 2688 / encoded, 0.)
                            quantized = (quantize_positive(groups * inverse) * (encoded / 2688)).flatten(-2)
                            numerator = numerator * rescale + quantized @ v[..., start:start + 64, :]
                            denominator = denominator * rescale + probability.sum(-1, keepdim=True)
                            maximum = new_max
                        expected = numerator / denominator
                        valid_k = valid.view(1, -1, 64).sum(-1).int()
                        call, _, _ = phase_call(p, scales, block, "nvfp4", valid_k)
                        actual, _ = call()
                        torch.testing.assert_close(actual[:, :, :tokens].float(), expected[:, :, :tokens],
                                                   atol=3e-3, rtol=1e-2)


if __name__ == "__main__":
    unittest.main()
