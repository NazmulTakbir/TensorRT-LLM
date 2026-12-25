# SPDX-FileCopyrightText: Copyright (c) 2026 NVIDIA CORPORATION & AFFILIATES. All rights reserved.
# SPDX-License-Identifier: Apache-2.0
"""Reproduce two ordinary eager decode steps on one H100 and inspect KV writes.

Run in the rc5 environment. Uses a single Qwen TP2-shaped layer, five groups
of eight and six shared full pages. Each step
writes a different constant to V. Compares real incremental metadata with a
control that also calls the shared planner after the lengths advance.
"""

import torch
from types import SimpleNamespace

from tensorrt_llm._torch.attention.backends import trtllm
from tensorrt_llm._torch.attention.backends.fmha import sampling_shared_prefix as lib
from tensorrt_llm.functional import PositionEmbeddingType


class Attrs(SimpleNamespace):
    """A weak-referenceable metadata or manager stand-in."""


class Layer(Attrs):
    def out_head_size(self, is_gen_only):
        return self.head_dim


def run(replan, cross_page):
    rows, heads, kv_heads, dim, tpb = 40, 16, 2, 128, 16
    host = torch.zeros(1, rows, 2, 8, dtype=torch.int32)
    for r in range(rows):
        host[0, r, 0, :6] = torch.arange(1, 7) + 6 * (r // 8)
        host[0, r, 0, 6] = 32 + r
    pool = torch.zeros(32 + 2*rows, 2, kv_heads, tpb, dim, device="cuda", dtype=torch.bfloat16)
    def stage_offsets(dst, request_ids, beam_width, num_contexts, num_seqs, *, max_blocks):
        assert max_blocks == 8 and num_seqs == rows
        dst[..., :max_blocks].copy_(host[..., :max_blocks] * 2)

    manager = Attrs(tokens_per_block=tpb, max_beam_width=1, kv_factor=2,
                    host_kv_cache_block_offsets=host,
                    copy_batch_block_offsets=stage_offsets,
                    layer_offsets={0: 0}, layer_to_pool_mapping_dict={0: 0},
                    get_layer_page_index_scale=lambda _: 2,
                    index_mapper=Attrs(get_index=lambda rid: rid-1),
                    get_buffers=lambda layer, kv_layout: pool)
    start = 112 if cross_page else 101
    host_lengths = torch.full((rows,), start, dtype=torch.int32)
    meta = Attrs(num_seqs=rows, num_generations=rows, num_contexts=0, is_cuda_graph=False,
                 beam_width=1, is_cross=False, enable_helix=False, is_spec_dec_tree=False,
                 is_spec_dec_dynamic_tree=False, kv_cache_params=Attrs(use_cache=True, num_extra_kv_tokens=0),
                 draft_kv_cache_manager=None, is_spec_decoding_enabled=False, runtime_features=None,
                 mamba_metadata=None, host_total_kv_lens=torch.zeros(2),
                 kv_lens=host_lengths.clone(), kv_lens_cuda=host_lengths.cuda(),
                 kv_lens_runtime=host_lengths, tokens_per_block=tpb,
                 host_kv_cache_block_offsets=host, kv_cache_block_offsets=(host*2).cuda(),
                 kv_cache_manager=manager, fmha_plan_caches={}, num_tokens=rows,
                 request_ids=list(range(1, rows+1)), max_num_heads_per_kv=heads//kv_heads)
    meta.kv_lens_cuda_runtime = meta.kv_lens_cuda
    layer = Layer(num_heads=heads, num_kv_heads=kv_heads, head_dim=dim, q_scaling=1.,
                  layer_idx=0, is_mla_enable=False,
                  position_embedding_type=PositionEmbeddingType.learned_absolute)
    library = lib.SamplingSharedPrefixFmha(layer)
    qkv = torch.zeros((rows, (heads + 2*kv_heads)*dim), dtype=pool.dtype, device="cuda")
    params = Attrs(attn=layer, meta=meta, qkv_input=qkv, num_tokens=rows,
                   output=torch.empty((rows, heads, dim), dtype=pool.dtype, device="cuda"))
    lib._plan_sampling_step(meta)
    assert meta.fmha_plan_caches[lib.SAMPLING_KEY].plan.grouping.num_sharing == 5
    qkv[:, -kv_heads*dim:] = 1
    library.run_generation(params)
    first_slot = (start - 1) % tpb
    assert pool[32, 1, 0, first_slot, 0].item() == 1
    if cross_page:
        host[0, :, 0, 7] = 32 + rows + torch.arange(rows)
    trtllm.TrtllmAttentionMetadata.prepare_steady_gen_step(meta, rows, refresh_block_offsets=cross_page)
    if replan:
        lib._plan_sampling_step(meta)
    qkv[:, -kv_heads*dim:] = 2
    library.run_generation(params)
    second_page = 32 + rows if cross_page else 32
    slots = torch.stack((pool[32:32+rows, 1, 0, first_slot, 0],
                         pool[second_page:second_page+rows, 1, 0, start % tpb, 0]), dim=1).tolist()
    assert all(pair == slots[0] for pair in slots)
    return slots[0]


if __name__ == "__main__":
    for cross_page in (False, True):
        control, actual = run(True, cross_page), run(False, cross_page)
        print(f"Across page boundary={cross_page}, 40 rows: explicit replan={control}, "
              f"incremental prepare={actual}", flush=True)
        assert control == [1., 2.]
        assert actual == control, "The second eager step did not write to its own KV slot."
