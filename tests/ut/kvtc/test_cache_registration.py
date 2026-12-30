# SPDX-License-Identifier: Apache-2.0
import unittest
from types import SimpleNamespace

import torch

from vllm_ascend.kvtc.kvtc_config import KVTCConfig
from vllm_ascend.kvtc.kvtc_offload_connector import AscendKVTCOffloadConnector
from vllm_ascend.kvtc.worker import KVTCOffloadWorker


class TestKVTCCacheRegistration(unittest.TestCase):
    def setUp(self):
        self.worker = KVTCOffloadWorker.__new__(KVTCOffloadWorker)
        self.worker.device = torch.device("cpu")
        self.worker.num_gpu_blocks = 2
        self.worker.num_kv_heads = 1
        self.worker.head_size = 16
        self.worker.block_size = 8

    def test_basis_sharing_is_opt_in(self):
        extra = {"svd_path": "test.pt"}
        self.assertFalse(KVTCConfig.from_extra(extra).kvtc_share_pca_basis)
        extra["kvtc_share_pca_basis"] = True
        self.assertTrue(KVTCConfig.from_extra(extra).kvtc_share_pca_basis)
        for invalid in ("false", 1, None):
            extra["kvtc_share_pca_basis"] = invalid
            with self.assertRaisesRegex(ValueError, "kvtc_share_pca_basis"):
                KVTCConfig.from_extra(extra)

    def test_shared_basis_has_identical_values_bias_and_padding(self):
        worker = self.worker
        worker.k = 64
        item = {"mu": torch.linspace(-1, 1, 64), "basis": torch.linspace(-2, 2, 64 * 32).view(64, 32)}
        for kind, prefix in (("keys", "kvtc_k"), ("values", "kvtc_v")):
            for dim, padded in ((25, 32), (16, None)):
                for share in (False, True):
                    worker.share_pca_basis = share
                    worker._load_projection({kind: {"rank": item}}, kind, "rank", dim, padded)
                    proj = getattr(worker, prefix + "_proj")
                    deproj = getattr(worker, prefix + "_deproj")
                    bias = getattr(worker, prefix + "_projected_bias_bf16")
                    self.assertTrue(deproj.is_contiguous())
                    self.assertEqual(proj.is_contiguous(), not share)
                    self.assertEqual(proj.data_ptr() == deproj.data_ptr(), share)
                    self.assertTrue(torch.equal(proj, deproj.t()))
                    self.assertTrue(torch.equal(proj[:, :dim], item["basis"][:, :dim].bfloat16()))
                    self.assertEqual(torch.count_nonzero(proj[:, dim:]), 0)
                    self.assertEqual(torch.count_nonzero(bias[dim:]), 0)
                    if not share:
                        expected_bias = bias
                    else:
                        self.assertTrue(torch.equal(expected_bias, bias))

    def test_restore_writes_to_original_kernel_block_storage(self):
        caches = [torch.zeros(4, 4, 1, 16, dtype=torch.bfloat16) for _ in range(2)]
        key, value = self.worker._layer_pair("layer", caches)
        self.assertEqual(key.shape, (2, 8, 1, 16))
        key[1].fill_(3)
        value[0].fill_(7)
        self.assertTrue(torch.all(caches[0][2:] == 3))
        self.assertTrue(torch.all(caches[1][:2] == 7))

    def test_interleaved_views_fail_before_a_detached_copy_can_be_written(self):
        backing = torch.zeros(4, 2, 4, 1, 16, dtype=torch.bfloat16)
        with self.assertRaisesRegex(RuntimeError, "contiguous"):
            self.worker._layer_pair("layer", backing.unbind(dim=1))

    def test_lossy_restores_do_not_advertise_canonical_kv(self):
        config = SimpleNamespace(kv_connector_extra_config={"canonical_kv": True, "kcr": 4, "vcr": 4})
        self.assertFalse(AscendKVTCOffloadConnector.only_restores_canonical_kv(config))
