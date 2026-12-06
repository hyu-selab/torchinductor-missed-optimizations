class <lambda>(torch.nn.Module):
    def forward(self, arg273_1: "i64[1, 48]"):
        # No stacktrace found for following nodes
        arg0_1: "f32[49152, 576]" = self._frozen_param0
        arg1_1: "f32[576]" = self._frozen_param1
        arg6_1: "f32[576]" = self._frozen_param6
        arg10_1: "f32[576]" = self._frozen_param10
        arg15_1: "f32[576]" = self._frozen_param15
        arg19_1: "f32[576]" = self._frozen_param19
        arg24_1: "f32[576]" = self._frozen_param24
        arg28_1: "f32[576]" = self._frozen_param28
        arg33_1: "f32[576]" = self._frozen_param33
        arg37_1: "f32[576]" = self._frozen_param37
        arg42_1: "f32[576]" = self._frozen_param42
        arg46_1: "f32[576]" = self._frozen_param46
        arg51_1: "f32[576]" = self._frozen_param51
        arg55_1: "f32[576]" = self._frozen_param55
        arg60_1: "f32[576]" = self._frozen_param60
        arg64_1: "f32[576]" = self._frozen_param64
        arg69_1: "f32[576]" = self._frozen_param69
        arg73_1: "f32[576]" = self._frozen_param73
        arg78_1: "f32[576]" = self._frozen_param78
        arg82_1: "f32[576]" = self._frozen_param82
        arg87_1: "f32[576]" = self._frozen_param87
        arg91_1: "f32[576]" = self._frozen_param91
        arg96_1: "f32[576]" = self._frozen_param96
        arg100_1: "f32[576]" = self._frozen_param100
        arg105_1: "f32[576]" = self._frozen_param105
        arg109_1: "f32[576]" = self._frozen_param109
        arg114_1: "f32[576]" = self._frozen_param114
        arg118_1: "f32[576]" = self._frozen_param118
        arg123_1: "f32[576]" = self._frozen_param123
        arg127_1: "f32[576]" = self._frozen_param127
        arg132_1: "f32[576]" = self._frozen_param132
        arg136_1: "f32[576]" = self._frozen_param136
        arg141_1: "f32[576]" = self._frozen_param141
        arg145_1: "f32[576]" = self._frozen_param145
        arg150_1: "f32[576]" = self._frozen_param150
        arg154_1: "f32[576]" = self._frozen_param154
        arg159_1: "f32[576]" = self._frozen_param159
        arg163_1: "f32[576]" = self._frozen_param163
        arg168_1: "f32[576]" = self._frozen_param168
        arg172_1: "f32[576]" = self._frozen_param172
        arg177_1: "f32[576]" = self._frozen_param177
        arg181_1: "f32[576]" = self._frozen_param181
        arg186_1: "f32[576]" = self._frozen_param186
        arg190_1: "f32[576]" = self._frozen_param190
        arg195_1: "f32[576]" = self._frozen_param195
        arg199_1: "f32[576]" = self._frozen_param199
        arg204_1: "f32[576]" = self._frozen_param204
        arg208_1: "f32[576]" = self._frozen_param208
        arg213_1: "f32[576]" = self._frozen_param213
        arg217_1: "f32[576]" = self._frozen_param217
        arg222_1: "f32[576]" = self._frozen_param222
        arg226_1: "f32[576]" = self._frozen_param226
        arg231_1: "f32[576]" = self._frozen_param231
        arg235_1: "f32[576]" = self._frozen_param235
        arg240_1: "f32[576]" = self._frozen_param240
        arg244_1: "f32[576]" = self._frozen_param244
        arg249_1: "f32[576]" = self._frozen_param249
        arg253_1: "f32[576]" = self._frozen_param253
        arg258_1: "f32[576]" = self._frozen_param258
        arg262_1: "f32[576]" = self._frozen_param262
        arg267_1: "f32[576]" = self._frozen_param267
        arg271_1: "f32[576]" = self._frozen_param271
        arg272_1: "f32[32]" = self._frozen_param272
        cat_default_59: "f32[576, 960]" = self._frozen_param484

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:372 in forward, code: inputs_embeds: torch.Tensor = self.embed_tokens(input_ids)
        embedding: "f32[1, 48, 576]" = torch.ops.aten.embedding.default(arg0_1, arg273_1);  arg0_1 = arg273_1 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_1: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(embedding, 2)
        mean: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_1, [-1], True);  pow_1 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_3: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean, 1e-05);  mean = None
        rsqrt: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_3);  add_3 = None
        mul_3: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(embedding, rsqrt);  rsqrt = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_4: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg1_1, mul_3);  arg1_1 = mul_3 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_1: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_4, [48, 576]);  mul_4 = None

        # No stacktrace found for following nodes
        mm_default_59: "f32[48, 960]" = torch.ops.aten.mm.default(view_1, cat_default_59);  view_1 = cat_default_59 = None
        split_with_sizes_default_59 = torch.ops.aten.split_with_sizes.default(mm_default_59, [192, 576, 192], 1);  mm_default_59 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_264: "f32[48, 192]" = split_with_sizes_default_59[0]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_265: "f32[48, 576]" = split_with_sizes_default_59[1]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_266: "f32[48, 192]" = split_with_sizes_default_59[2];  split_with_sizes_default_59 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_2: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(getitem_265, [1, 48, 576]);  getitem_265 = None
        view_3: "f32[1, 48, 9, 64]" = torch.ops.aten.reshape.default(view_2, [1, 48, -1, 64]);  view_2 = None
        permute_1: "f32[1, 9, 48, 64]" = torch.ops.aten.permute.default(view_3, [0, 2, 1, 3]);  view_3 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:379 in forward, code: position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
        iota: "i64[48]" = torch.ops.prims.iota.default(48, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:380 in forward, code: position_ids = position_ids.unsqueeze(0)
        unsqueeze: "i64[1, 48]" = torch.ops.aten.unsqueeze.default(iota, 0);  iota = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:111 in forward, code: freqs = position_ids[..., None].float() * self.inv_freq.to(device=x.device, dtype=torch.float)
        unsqueeze_10: "i64[1, 48, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze, 2)
        convert_element_type: "f32[1, 48, 1]" = torch.ops.prims.convert_element_type.default(unsqueeze_10, torch.float32);  unsqueeze_10 = None
        mul: "f32[1, 48, 32]" = torch.ops.aten.mul.Tensor(convert_element_type, arg272_1);  convert_element_type = arg272_1 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:112 in forward, code: emb = torch.cat((freqs, freqs), dim=-1)
        unsqueeze_11: "f32[1, 48, 1, 32]" = torch.ops.aten.unsqueeze.default(mul, 2);  mul = None
        expand_2: "f32[1, 48, 2, 32]" = torch.ops.aten.expand.default(unsqueeze_11, [1, 48, 2, 32]);  unsqueeze_11 = None
        clone: "f32[1, 48, 2, 32]" = torch.ops.aten.clone.default(expand_2, memory_format = torch.contiguous_format);  expand_2 = None
        view: "f32[1, 48, 64]" = torch.ops.aten.reshape.default(clone, [1, 48, 64]);  clone = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:113 in forward, code: cos = emb.cos() * self.attention_scaling
        cos: "f32[1, 48, 64]" = torch.ops.aten.cos.default(view)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:145 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        unsqueeze_12: "f32[1, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(cos, 1);  cos = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_5: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(permute_1, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_5: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_1, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg: "f32[1, 9, 48, 32]" = torch.ops.aten.neg.default(slice_5);  slice_5 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_4: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_1, 3, 0, 32);  permute_1 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_1: "f32[1, 9, 48, 64]" = torch.ops.aten.cat.default([neg, slice_4], -1);  neg = slice_4 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:114 in forward, code: sin = emb.sin() * self.attention_scaling
        sin: "f32[1, 48, 64]" = torch.ops.aten.sin.default(view);  view = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:146 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        unsqueeze_13: "f32[1, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(sin, 1);  sin = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_6: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(cat_1, unsqueeze_13);  cat_1 = None
        add_4: "f32[1, 9, 48, 64]" = torch.ops.aten.add.Tensor(mul_5, mul_6);  mul_5 = mul_6 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_5: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_266, [1, 48, 192]);  getitem_266 = None
        view_6: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_5, [1, 48, -1, 64]);  view_5 = None
        permute_3: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_6, [0, 2, 1, 3]);  view_6 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_7: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(permute_3, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_7: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_3, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_1: "f32[1, 3, 48, 32]" = torch.ops.aten.neg.default(slice_7);  slice_7 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_6: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_3, 3, 0, 32);  permute_3 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_2: "f32[1, 3, 48, 64]" = torch.ops.aten.cat.default([neg_1, slice_6], -1);  neg_1 = slice_6 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_8: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(cat_2, unsqueeze_13);  cat_2 = None
        add_5: "f32[1, 3, 48, 64]" = torch.ops.aten.add.Tensor(mul_7, mul_8);  mul_7 = mul_8 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_14: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(add_5, 2);  add_5 = None
        expand_3: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_14, [1, 3, 3, 48, 64]);  unsqueeze_14 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_2: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_3, memory_format = torch.contiguous_format);  expand_3 = None
        view_10: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_2, [1, 9, 48, 64]);  clone_2 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_8: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_264, [1, 48, 192]);  getitem_264 = None
        view_9: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_8, [1, 48, -1, 64]);  view_8 = None
        permute_5: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_9, [0, 2, 1, 3]);  view_9 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_15: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(permute_5, 2);  permute_5 = None
        expand_4: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_15, [1, 3, 3, 48, 64]);  unsqueeze_15 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_3: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_4, memory_format = torch.contiguous_format);  expand_4 = None
        view_11: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_3, [1, 9, 48, 64]);  clone_3 = None

        # File: /workspace/work/model/deps/transformers/masking_utils.py:52 in and_mask, code: result = q_idx.new_ones((), dtype=torch.bool)
        full_default: "b8[]" = torch.ops.aten.full.default([], True, dtype = torch.bool, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # File: /workspace/work/model/deps/transformers/masking_utils.py:994 in create_causal_mask, code: mask_factory_function, position_ids.expand(batch_size, -1)
        expand: "i64[1, 48]" = torch.ops.aten.expand.default(unsqueeze, [1, -1])

        # File: /workspace/work/model/deps/transformers/masking_utils.py:528 in sdpa_mask, code: batch_arange = torch.arange(batch_size, device=device)
        iota_1: "i64[1]" = torch.ops.prims.iota.default(1, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)

        # File: /workspace/work/model/deps/transformers/masking_utils.py:388 in _non_vmap_expansion_sdpa, code: batch_indices = batch_indices[:, None, None, None]
        unsqueeze_1: "i64[1, 1]" = torch.ops.aten.unsqueeze.default(iota_1, 1);  iota_1 = None
        unsqueeze_2: "i64[1, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_1, 2);  unsqueeze_1 = None
        unsqueeze_3: "i64[1, 1, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_2, 3);  unsqueeze_2 = None

        # File: /workspace/work/model/deps/transformers/masking_utils.py:390 in _non_vmap_expansion_sdpa, code: q_indices = q_indices[None, None, :, None]
        unsqueeze_5: "i64[1, 1, 48]" = torch.ops.aten.unsqueeze.default(unsqueeze, 1)

        # File: /workspace/work/model/deps/transformers/masking_utils.py:391 in _non_vmap_expansion_sdpa, code: kv_indices = kv_indices[None, None, None, :]
        unsqueeze_9: "i64[1, 1, 1, 48]" = torch.ops.aten.unsqueeze.default(unsqueeze_5, 2)

        # File: /workspace/work/model/deps/transformers/masking_utils.py:205 in inner_mask, code: return mask_function(batch_idx, head_idx, position_ids[batch_idx, q_idx], position_ids[batch_idx, kv_idx])
        index_1: "i64[1, 1, 1, 48]" = torch.ops.aten.index.Tensor(expand, [unsqueeze_3, unsqueeze_9])

        # File: /workspace/work/model/deps/transformers/masking_utils.py:390 in _non_vmap_expansion_sdpa, code: q_indices = q_indices[None, None, :, None]
        unsqueeze_6: "i64[1, 1, 48, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_5, 3);  unsqueeze_5 = None

        # File: /workspace/work/model/deps/transformers/masking_utils.py:205 in inner_mask, code: return mask_function(batch_idx, head_idx, position_ids[batch_idx, q_idx], position_ids[batch_idx, kv_idx])
        index: "i64[1, 1, 48, 1]" = torch.ops.aten.index.Tensor(expand, [unsqueeze_3, unsqueeze_6]);  expand = None

        # File: /workspace/work/model/deps/transformers/masking_utils.py:78 in causal_mask_function, code: return kv_idx <= q_idx
        le: "b8[1, 1, 48, 48]" = torch.ops.aten.le.Tensor(index_1, index);  index_1 = index = None

        # File: /workspace/work/model/deps/transformers/masking_utils.py:54 in and_mask, code: result = result & mask(batch_idx, head_idx, q_idx, kv_idx).to(result.device)
        bitwise_and: "b8[1, 1, 48, 48]" = torch.ops.aten.bitwise_and.Tensor(full_default, le);  full_default = le = None

        # File: /workspace/work/model/deps/transformers/masking_utils.py:756 in find_packed_sequence_indices, code: first_dummy_value = position_ids[:, :1] - 1  # We just need the diff on this first value to be 1
        slice_1: "i64[1, 1]" = torch.ops.aten.slice.Tensor(unsqueeze, 1, 0, 1)
        sub: "i64[1, 1]" = torch.ops.aten.sub.Tensor(slice_1, 1);  slice_1 = None

        # File: /workspace/work/model/deps/transformers/masking_utils.py:757 in find_packed_sequence_indices, code: position_diff = torch.diff(position_ids, prepend=first_dummy_value, dim=-1)
        cat: "i64[1, 49]" = torch.ops.aten.cat.default([sub, unsqueeze], -1);  sub = unsqueeze = None
        slice_3: "i64[1, 48]" = torch.ops.aten.slice.Tensor(cat, -1, 1, 49)
        slice_2: "i64[1, 48]" = torch.ops.aten.slice.Tensor(cat, -1, 0, 48);  cat = None
        sub_1: "i64[1, 48]" = torch.ops.aten.sub.Tensor(slice_3, slice_2);  slice_3 = slice_2 = None

        # File: /workspace/work/model/deps/transformers/masking_utils.py:758 in find_packed_sequence_indices, code: packed_sequence_mask = (position_diff != 1).cumsum(-1)
        ne: "b8[1, 48]" = torch.ops.aten.ne.Scalar(sub_1, 1);  sub_1 = None
        cumsum: "i64[1, 48]" = torch.ops.aten.cumsum.default(ne, -1);  ne = None

        # File: /workspace/work/model/deps/transformers/masking_utils.py:190 in inner_mask, code: return packed_sequence_mask[batch_idx, q_idx] == packed_sequence_mask[batch_idx, kv_idx]
        index_2: "i64[1, 1, 48, 1]" = torch.ops.aten.index.Tensor(cumsum, [unsqueeze_3, unsqueeze_6]);  unsqueeze_6 = None
        index_3: "i64[1, 1, 1, 48]" = torch.ops.aten.index.Tensor(cumsum, [unsqueeze_3, unsqueeze_9]);  cumsum = unsqueeze_3 = unsqueeze_9 = None
        eq: "b8[1, 1, 48, 48]" = torch.ops.aten.eq.Tensor(index_2, index_3);  index_2 = index_3 = None

        # File: /workspace/work/model/deps/transformers/masking_utils.py:54 in and_mask, code: result = result & mask(batch_idx, head_idx, q_idx, kv_idx).to(result.device)
        bitwise_and_1: "b8[1, 1, 48, 48]" = torch.ops.aten.bitwise_and.Tensor(bitwise_and, eq);  bitwise_and = eq = None

        # File: /workspace/work/model/deps/transformers/masking_utils.py:539 in sdpa_mask, code: attention_mask = attention_mask.expand(batch_size, -1, q_length, kv_length)
        expand_1: "b8[1, 1, 48, 48]" = torch.ops.aten.expand.default(bitwise_and_1, [1, -1, 48, 48]);  bitwise_and_1 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        full_default_2: "f32[]" = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        full_default_1: "f32[]" = torch.ops.aten.full.default([], -inf, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where: "f32[1, 1, 48, 48]" = torch.ops.aten.where.self(expand_1, full_default_2, full_default_1);  expand_1 = full_default_2 = full_default_1 = None
        expand_5: "f32[1, 9, 48, 48]" = torch.ops.aten.expand.default(where, [1, 9, 48, 48]);  where = None
        _scaled_dot_product_efficient_attention = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_4, view_10, view_11, expand_5, False, scale = 0.125);  add_4 = view_10 = view_11 = None
        getitem: "f32[1, 9, 48, 64]" = _scaled_dot_product_efficient_attention[0];  _scaled_dot_product_efficient_attention = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        permute_7: "f32[576, 576]" = self._frozen_param276

        # No stacktrace found for following nodes
        cat_default_58: "f32[576, 3072]" = self._frozen_param485

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_16: "f32[48, 576]" = torch.ops.aten.reshape.default(embedding, [48, 576]);  embedding = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_6: "f32[1, 48, 9, 64]" = torch.ops.aten.permute.default(getitem, [0, 2, 1, 3]);  getitem = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:269 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_13: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(permute_6, [1, 48, -1]);  permute_6 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        view_14: "f32[48, 576]" = torch.ops.aten.reshape.default(view_13, [48, 576]);  view_13 = None

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_59: "f32[48, 576]" = torch.ops.aten.addmm.default(view_16, view_14, permute_7);  view_16 = view_14 = permute_7 = None
        view_18: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_59, [1, 48, 576]);  addmm_default_59 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_2: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_18, 2)
        mean_1: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_2, [-1], True);  pow_2 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_7: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_1, 1e-05);  mean_1 = None
        rsqrt_1: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_7);  add_7 = None
        mul_9: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_18, rsqrt_1);  rsqrt_1 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_10: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg6_1, mul_9);  arg6_1 = mul_9 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_19: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_10, [48, 576]);  mul_10 = None

        # No stacktrace found for following nodes
        mm_default_58: "f32[48, 3072]" = torch.ops.aten.mm.default(view_19, cat_default_58);  view_19 = cat_default_58 = None
        split_with_sizes_default_58 = torch.ops.aten.split_with_sizes.default(mm_default_58, [1536, 1536], 1);  mm_default_58 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        getitem_262: "f32[48, 1536]" = split_with_sizes_default_58[0]
        getitem_263: "f32[48, 1536]" = split_with_sizes_default_58[1];  split_with_sizes_default_58 = None
        permute_10: "f32[1536, 576]" = self._frozen_param279

        # No stacktrace found for following nodes
        cat_default_57: "f32[576, 960]" = self._frozen_param486

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_25: "f32[48, 576]" = torch.ops.aten.reshape.default(view_18, [48, 576]);  view_18 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_20: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_263, [1, 48, 1536]);  getitem_263 = None

        # File: /workspace/work/model/deps/transformers/activations.py:103 in forward, code: return nn.functional.silu(input)
        neg_2: "f32[1, 48, 1536]" = torch.ops.aten.neg.default(view_20)
        exp: "f32[1, 48, 1536]" = torch.ops.aten.exp.default(neg_2);  neg_2 = None
        add_8: "f32[1, 48, 1536]" = torch.ops.aten.add.Tensor(exp, 1);  exp = None
        div: "f32[1, 48, 1536]" = torch.ops.aten.div.Tensor(view_20, add_8);  view_20 = add_8 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_22: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_262, [1, 48, 1536]);  getitem_262 = None
        mul_11: "f32[1, 48, 1536]" = torch.ops.aten.mul.Tensor(div, view_22);  div = view_22 = None
        view_23: "f32[48, 1536]" = torch.ops.aten.reshape.default(mul_11, [48, 1536]);  mul_11 = None

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_58: "f32[48, 576]" = torch.ops.aten.addmm.default(view_25, view_23, permute_10);  view_25 = view_23 = permute_10 = None
        view_27: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_58, [1, 48, 576]);  addmm_default_58 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_3: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_27, 2)
        mean_2: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_3, [-1], True);  pow_3 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_10: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_2, 1e-05);  mean_2 = None
        rsqrt_2: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_10);  add_10 = None
        mul_12: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_27, rsqrt_2);  rsqrt_2 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_13: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg10_1, mul_12);  arg10_1 = mul_12 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_28: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_13, [48, 576]);  mul_13 = None

        # No stacktrace found for following nodes
        mm_default_57: "f32[48, 960]" = torch.ops.aten.mm.default(view_28, cat_default_57);  view_28 = cat_default_57 = None
        split_with_sizes_default_57 = torch.ops.aten.split_with_sizes.default(mm_default_57, [192, 576, 192], 1);  mm_default_57 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_259: "f32[48, 192]" = split_with_sizes_default_57[0]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_260: "f32[48, 576]" = split_with_sizes_default_57[1]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_261: "f32[48, 192]" = split_with_sizes_default_57[2];  split_with_sizes_default_57 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_29: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(getitem_260, [1, 48, 576]);  getitem_260 = None
        view_30: "f32[1, 48, 9, 64]" = torch.ops.aten.reshape.default(view_29, [1, 48, -1, 64]);  view_29 = None
        permute_12: "f32[1, 9, 48, 64]" = torch.ops.aten.permute.default(view_30, [0, 2, 1, 3]);  view_30 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_14: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(permute_12, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_9: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_12, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_3: "f32[1, 9, 48, 32]" = torch.ops.aten.neg.default(slice_9);  slice_9 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_8: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_12, 3, 0, 32);  permute_12 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_3: "f32[1, 9, 48, 64]" = torch.ops.aten.cat.default([neg_3, slice_8], -1);  neg_3 = slice_8 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_15: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(cat_3, unsqueeze_13);  cat_3 = None
        add_11: "f32[1, 9, 48, 64]" = torch.ops.aten.add.Tensor(mul_14, mul_15);  mul_14 = mul_15 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_32: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_261, [1, 48, 192]);  getitem_261 = None
        view_33: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_32, [1, 48, -1, 64]);  view_32 = None
        permute_14: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_33, [0, 2, 1, 3]);  view_33 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_16: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(permute_14, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_11: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_14, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_4: "f32[1, 3, 48, 32]" = torch.ops.aten.neg.default(slice_11);  slice_11 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_10: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_14, 3, 0, 32);  permute_14 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_4: "f32[1, 3, 48, 64]" = torch.ops.aten.cat.default([neg_4, slice_10], -1);  neg_4 = slice_10 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_17: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(cat_4, unsqueeze_13);  cat_4 = None
        add_12: "f32[1, 3, 48, 64]" = torch.ops.aten.add.Tensor(mul_16, mul_17);  mul_16 = mul_17 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_18: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(add_12, 2);  add_12 = None
        expand_6: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_18, [1, 3, 3, 48, 64]);  unsqueeze_18 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_4: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_6, memory_format = torch.contiguous_format);  expand_6 = None
        view_37: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_4, [1, 9, 48, 64]);  clone_4 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_35: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_259, [1, 48, 192]);  getitem_259 = None
        view_36: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_35, [1, 48, -1, 64]);  view_35 = None
        permute_16: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_36, [0, 2, 1, 3]);  view_36 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_19: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(permute_16, 2);  permute_16 = None
        expand_7: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_19, [1, 3, 3, 48, 64]);  unsqueeze_19 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_5: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_7, memory_format = torch.contiguous_format);  expand_7 = None
        view_38: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_5, [1, 9, 48, 64]);  clone_5 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_1 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_11, view_37, view_38, expand_5, False, scale = 0.125);  add_11 = view_37 = view_38 = None
        getitem_4: "f32[1, 9, 48, 64]" = _scaled_dot_product_efficient_attention_1[0];  _scaled_dot_product_efficient_attention_1 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        permute_18: "f32[576, 576]" = self._frozen_param283

        # No stacktrace found for following nodes
        cat_default_56: "f32[576, 3072]" = self._frozen_param487

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_43: "f32[48, 576]" = torch.ops.aten.reshape.default(view_27, [48, 576]);  view_27 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_17: "f32[1, 48, 9, 64]" = torch.ops.aten.permute.default(getitem_4, [0, 2, 1, 3]);  getitem_4 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:269 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_40: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(permute_17, [1, 48, -1]);  permute_17 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        view_41: "f32[48, 576]" = torch.ops.aten.reshape.default(view_40, [48, 576]);  view_40 = None

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_57: "f32[48, 576]" = torch.ops.aten.addmm.default(view_43, view_41, permute_18);  view_43 = view_41 = permute_18 = None
        view_45: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_57, [1, 48, 576]);  addmm_default_57 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_4: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_45, 2)
        mean_3: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_4, [-1], True);  pow_4 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_14: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_3, 1e-05);  mean_3 = None
        rsqrt_3: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_14);  add_14 = None
        mul_18: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_45, rsqrt_3);  rsqrt_3 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_19: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg15_1, mul_18);  arg15_1 = mul_18 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_46: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_19, [48, 576]);  mul_19 = None

        # No stacktrace found for following nodes
        mm_default_56: "f32[48, 3072]" = torch.ops.aten.mm.default(view_46, cat_default_56);  view_46 = cat_default_56 = None
        split_with_sizes_default_56 = torch.ops.aten.split_with_sizes.default(mm_default_56, [1536, 1536], 1);  mm_default_56 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        getitem_257: "f32[48, 1536]" = split_with_sizes_default_56[0]
        getitem_258: "f32[48, 1536]" = split_with_sizes_default_56[1];  split_with_sizes_default_56 = None
        permute_21: "f32[1536, 576]" = self._frozen_param286

        # No stacktrace found for following nodes
        cat_default_55: "f32[576, 960]" = self._frozen_param488

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_52: "f32[48, 576]" = torch.ops.aten.reshape.default(view_45, [48, 576]);  view_45 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_47: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_258, [1, 48, 1536]);  getitem_258 = None

        # File: /workspace/work/model/deps/transformers/activations.py:103 in forward, code: return nn.functional.silu(input)
        neg_5: "f32[1, 48, 1536]" = torch.ops.aten.neg.default(view_47)
        exp_1: "f32[1, 48, 1536]" = torch.ops.aten.exp.default(neg_5);  neg_5 = None
        add_15: "f32[1, 48, 1536]" = torch.ops.aten.add.Tensor(exp_1, 1);  exp_1 = None
        div_1: "f32[1, 48, 1536]" = torch.ops.aten.div.Tensor(view_47, add_15);  view_47 = add_15 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_49: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_257, [1, 48, 1536]);  getitem_257 = None
        mul_20: "f32[1, 48, 1536]" = torch.ops.aten.mul.Tensor(div_1, view_49);  div_1 = view_49 = None
        view_50: "f32[48, 1536]" = torch.ops.aten.reshape.default(mul_20, [48, 1536]);  mul_20 = None

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_56: "f32[48, 576]" = torch.ops.aten.addmm.default(view_52, view_50, permute_21);  view_52 = view_50 = permute_21 = None
        view_54: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_56, [1, 48, 576]);  addmm_default_56 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_5: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_54, 2)
        mean_4: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_5, [-1], True);  pow_5 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_17: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_4, 1e-05);  mean_4 = None
        rsqrt_4: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_17);  add_17 = None
        mul_21: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_54, rsqrt_4);  rsqrt_4 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_22: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg19_1, mul_21);  arg19_1 = mul_21 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_55: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_22, [48, 576]);  mul_22 = None

        # No stacktrace found for following nodes
        mm_default_55: "f32[48, 960]" = torch.ops.aten.mm.default(view_55, cat_default_55);  view_55 = cat_default_55 = None
        split_with_sizes_default_55 = torch.ops.aten.split_with_sizes.default(mm_default_55, [192, 576, 192], 1);  mm_default_55 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_254: "f32[48, 192]" = split_with_sizes_default_55[0]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_255: "f32[48, 576]" = split_with_sizes_default_55[1]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_256: "f32[48, 192]" = split_with_sizes_default_55[2];  split_with_sizes_default_55 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_56: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(getitem_255, [1, 48, 576]);  getitem_255 = None
        view_57: "f32[1, 48, 9, 64]" = torch.ops.aten.reshape.default(view_56, [1, 48, -1, 64]);  view_56 = None
        permute_23: "f32[1, 9, 48, 64]" = torch.ops.aten.permute.default(view_57, [0, 2, 1, 3]);  view_57 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_23: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(permute_23, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_13: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_23, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_6: "f32[1, 9, 48, 32]" = torch.ops.aten.neg.default(slice_13);  slice_13 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_12: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_23, 3, 0, 32);  permute_23 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_5: "f32[1, 9, 48, 64]" = torch.ops.aten.cat.default([neg_6, slice_12], -1);  neg_6 = slice_12 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_24: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(cat_5, unsqueeze_13);  cat_5 = None
        add_18: "f32[1, 9, 48, 64]" = torch.ops.aten.add.Tensor(mul_23, mul_24);  mul_23 = mul_24 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_59: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_256, [1, 48, 192]);  getitem_256 = None
        view_60: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_59, [1, 48, -1, 64]);  view_59 = None
        permute_25: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_60, [0, 2, 1, 3]);  view_60 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_25: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(permute_25, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_15: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_25, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_7: "f32[1, 3, 48, 32]" = torch.ops.aten.neg.default(slice_15);  slice_15 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_14: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_25, 3, 0, 32);  permute_25 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_6: "f32[1, 3, 48, 64]" = torch.ops.aten.cat.default([neg_7, slice_14], -1);  neg_7 = slice_14 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_26: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(cat_6, unsqueeze_13);  cat_6 = None
        add_19: "f32[1, 3, 48, 64]" = torch.ops.aten.add.Tensor(mul_25, mul_26);  mul_25 = mul_26 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_22: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(add_19, 2);  add_19 = None
        expand_9: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_22, [1, 3, 3, 48, 64]);  unsqueeze_22 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_6: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_9, memory_format = torch.contiguous_format);  expand_9 = None
        view_64: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_6, [1, 9, 48, 64]);  clone_6 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_62: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_254, [1, 48, 192]);  getitem_254 = None
        view_63: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_62, [1, 48, -1, 64]);  view_62 = None
        permute_27: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_63, [0, 2, 1, 3]);  view_63 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_23: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(permute_27, 2);  permute_27 = None
        expand_10: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_23, [1, 3, 3, 48, 64]);  unsqueeze_23 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_7: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_10, memory_format = torch.contiguous_format);  expand_10 = None
        view_65: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_7, [1, 9, 48, 64]);  clone_7 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_2 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_18, view_64, view_65, expand_5, False, scale = 0.125);  add_18 = view_64 = view_65 = None
        getitem_8: "f32[1, 9, 48, 64]" = _scaled_dot_product_efficient_attention_2[0];  _scaled_dot_product_efficient_attention_2 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        permute_29: "f32[576, 576]" = self._frozen_param290

        # No stacktrace found for following nodes
        cat_default_54: "f32[576, 3072]" = self._frozen_param489

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_70: "f32[48, 576]" = torch.ops.aten.reshape.default(view_54, [48, 576]);  view_54 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_28: "f32[1, 48, 9, 64]" = torch.ops.aten.permute.default(getitem_8, [0, 2, 1, 3]);  getitem_8 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:269 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_67: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(permute_28, [1, 48, -1]);  permute_28 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        view_68: "f32[48, 576]" = torch.ops.aten.reshape.default(view_67, [48, 576]);  view_67 = None

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_55: "f32[48, 576]" = torch.ops.aten.addmm.default(view_70, view_68, permute_29);  view_70 = view_68 = permute_29 = None
        view_72: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_55, [1, 48, 576]);  addmm_default_55 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_6: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_72, 2)
        mean_5: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_6, [-1], True);  pow_6 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_21: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_5, 1e-05);  mean_5 = None
        rsqrt_5: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_21);  add_21 = None
        mul_27: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_72, rsqrt_5);  rsqrt_5 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_28: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg24_1, mul_27);  arg24_1 = mul_27 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_73: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_28, [48, 576]);  mul_28 = None

        # No stacktrace found for following nodes
        mm_default_54: "f32[48, 3072]" = torch.ops.aten.mm.default(view_73, cat_default_54);  view_73 = cat_default_54 = None
        split_with_sizes_default_54 = torch.ops.aten.split_with_sizes.default(mm_default_54, [1536, 1536], 1);  mm_default_54 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        getitem_252: "f32[48, 1536]" = split_with_sizes_default_54[0]
        getitem_253: "f32[48, 1536]" = split_with_sizes_default_54[1];  split_with_sizes_default_54 = None
        permute_32: "f32[1536, 576]" = self._frozen_param293

        # No stacktrace found for following nodes
        cat_default_53: "f32[576, 960]" = self._frozen_param490

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_79: "f32[48, 576]" = torch.ops.aten.reshape.default(view_72, [48, 576]);  view_72 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_74: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_253, [1, 48, 1536]);  getitem_253 = None

        # File: /workspace/work/model/deps/transformers/activations.py:103 in forward, code: return nn.functional.silu(input)
        neg_8: "f32[1, 48, 1536]" = torch.ops.aten.neg.default(view_74)
        exp_2: "f32[1, 48, 1536]" = torch.ops.aten.exp.default(neg_8);  neg_8 = None
        add_22: "f32[1, 48, 1536]" = torch.ops.aten.add.Tensor(exp_2, 1);  exp_2 = None
        div_2: "f32[1, 48, 1536]" = torch.ops.aten.div.Tensor(view_74, add_22);  view_74 = add_22 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_76: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_252, [1, 48, 1536]);  getitem_252 = None
        mul_29: "f32[1, 48, 1536]" = torch.ops.aten.mul.Tensor(div_2, view_76);  div_2 = view_76 = None
        view_77: "f32[48, 1536]" = torch.ops.aten.reshape.default(mul_29, [48, 1536]);  mul_29 = None

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_54: "f32[48, 576]" = torch.ops.aten.addmm.default(view_79, view_77, permute_32);  view_79 = view_77 = permute_32 = None
        view_81: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_54, [1, 48, 576]);  addmm_default_54 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_7: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_81, 2)
        mean_6: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_7, [-1], True);  pow_7 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_24: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_6, 1e-05);  mean_6 = None
        rsqrt_6: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_24);  add_24 = None
        mul_30: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_81, rsqrt_6);  rsqrt_6 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_31: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg28_1, mul_30);  arg28_1 = mul_30 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_82: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_31, [48, 576]);  mul_31 = None

        # No stacktrace found for following nodes
        mm_default_53: "f32[48, 960]" = torch.ops.aten.mm.default(view_82, cat_default_53);  view_82 = cat_default_53 = None
        split_with_sizes_default_53 = torch.ops.aten.split_with_sizes.default(mm_default_53, [192, 576, 192], 1);  mm_default_53 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_249: "f32[48, 192]" = split_with_sizes_default_53[0]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_250: "f32[48, 576]" = split_with_sizes_default_53[1]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_251: "f32[48, 192]" = split_with_sizes_default_53[2];  split_with_sizes_default_53 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_83: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(getitem_250, [1, 48, 576]);  getitem_250 = None
        view_84: "f32[1, 48, 9, 64]" = torch.ops.aten.reshape.default(view_83, [1, 48, -1, 64]);  view_83 = None
        permute_34: "f32[1, 9, 48, 64]" = torch.ops.aten.permute.default(view_84, [0, 2, 1, 3]);  view_84 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_32: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(permute_34, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_17: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_34, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_9: "f32[1, 9, 48, 32]" = torch.ops.aten.neg.default(slice_17);  slice_17 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_16: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_34, 3, 0, 32);  permute_34 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_7: "f32[1, 9, 48, 64]" = torch.ops.aten.cat.default([neg_9, slice_16], -1);  neg_9 = slice_16 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_33: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(cat_7, unsqueeze_13);  cat_7 = None
        add_25: "f32[1, 9, 48, 64]" = torch.ops.aten.add.Tensor(mul_32, mul_33);  mul_32 = mul_33 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_86: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_251, [1, 48, 192]);  getitem_251 = None
        view_87: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_86, [1, 48, -1, 64]);  view_86 = None
        permute_36: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_87, [0, 2, 1, 3]);  view_87 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_34: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(permute_36, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_19: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_36, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_10: "f32[1, 3, 48, 32]" = torch.ops.aten.neg.default(slice_19);  slice_19 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_18: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_36, 3, 0, 32);  permute_36 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_8: "f32[1, 3, 48, 64]" = torch.ops.aten.cat.default([neg_10, slice_18], -1);  neg_10 = slice_18 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_35: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(cat_8, unsqueeze_13);  cat_8 = None
        add_26: "f32[1, 3, 48, 64]" = torch.ops.aten.add.Tensor(mul_34, mul_35);  mul_34 = mul_35 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_26: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(add_26, 2);  add_26 = None
        expand_12: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_26, [1, 3, 3, 48, 64]);  unsqueeze_26 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_8: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_12, memory_format = torch.contiguous_format);  expand_12 = None
        view_91: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_8, [1, 9, 48, 64]);  clone_8 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_89: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_249, [1, 48, 192]);  getitem_249 = None
        view_90: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_89, [1, 48, -1, 64]);  view_89 = None
        permute_38: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_90, [0, 2, 1, 3]);  view_90 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_27: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(permute_38, 2);  permute_38 = None
        expand_13: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_27, [1, 3, 3, 48, 64]);  unsqueeze_27 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_9: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_13, memory_format = torch.contiguous_format);  expand_13 = None
        view_92: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_9, [1, 9, 48, 64]);  clone_9 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_3 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_25, view_91, view_92, expand_5, False, scale = 0.125);  add_25 = view_91 = view_92 = None
        getitem_12: "f32[1, 9, 48, 64]" = _scaled_dot_product_efficient_attention_3[0];  _scaled_dot_product_efficient_attention_3 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        permute_40: "f32[576, 576]" = self._frozen_param297

        # No stacktrace found for following nodes
        cat_default_52: "f32[576, 3072]" = self._frozen_param491

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_97: "f32[48, 576]" = torch.ops.aten.reshape.default(view_81, [48, 576]);  view_81 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_39: "f32[1, 48, 9, 64]" = torch.ops.aten.permute.default(getitem_12, [0, 2, 1, 3]);  getitem_12 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:269 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_94: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(permute_39, [1, 48, -1]);  permute_39 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        view_95: "f32[48, 576]" = torch.ops.aten.reshape.default(view_94, [48, 576]);  view_94 = None

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_53: "f32[48, 576]" = torch.ops.aten.addmm.default(view_97, view_95, permute_40);  view_97 = view_95 = permute_40 = None
        view_99: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_53, [1, 48, 576]);  addmm_default_53 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_8: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_99, 2)
        mean_7: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_8, [-1], True);  pow_8 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_28: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_7, 1e-05);  mean_7 = None
        rsqrt_7: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_28);  add_28 = None
        mul_36: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_99, rsqrt_7);  rsqrt_7 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_37: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg33_1, mul_36);  arg33_1 = mul_36 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_100: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_37, [48, 576]);  mul_37 = None

        # No stacktrace found for following nodes
        mm_default_52: "f32[48, 3072]" = torch.ops.aten.mm.default(view_100, cat_default_52);  view_100 = cat_default_52 = None
        split_with_sizes_default_52 = torch.ops.aten.split_with_sizes.default(mm_default_52, [1536, 1536], 1);  mm_default_52 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        getitem_247: "f32[48, 1536]" = split_with_sizes_default_52[0]
        getitem_248: "f32[48, 1536]" = split_with_sizes_default_52[1];  split_with_sizes_default_52 = None
        permute_43: "f32[1536, 576]" = self._frozen_param300

        # No stacktrace found for following nodes
        cat_default_51: "f32[576, 960]" = self._frozen_param492

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_106: "f32[48, 576]" = torch.ops.aten.reshape.default(view_99, [48, 576]);  view_99 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_101: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_248, [1, 48, 1536]);  getitem_248 = None

        # File: /workspace/work/model/deps/transformers/activations.py:103 in forward, code: return nn.functional.silu(input)
        neg_11: "f32[1, 48, 1536]" = torch.ops.aten.neg.default(view_101)
        exp_3: "f32[1, 48, 1536]" = torch.ops.aten.exp.default(neg_11);  neg_11 = None
        add_29: "f32[1, 48, 1536]" = torch.ops.aten.add.Tensor(exp_3, 1);  exp_3 = None
        div_3: "f32[1, 48, 1536]" = torch.ops.aten.div.Tensor(view_101, add_29);  view_101 = add_29 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_103: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_247, [1, 48, 1536]);  getitem_247 = None
        mul_38: "f32[1, 48, 1536]" = torch.ops.aten.mul.Tensor(div_3, view_103);  div_3 = view_103 = None
        view_104: "f32[48, 1536]" = torch.ops.aten.reshape.default(mul_38, [48, 1536]);  mul_38 = None

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_52: "f32[48, 576]" = torch.ops.aten.addmm.default(view_106, view_104, permute_43);  view_106 = view_104 = permute_43 = None
        view_108: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_52, [1, 48, 576]);  addmm_default_52 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_9: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_108, 2)
        mean_8: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_9, [-1], True);  pow_9 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_31: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_8, 1e-05);  mean_8 = None
        rsqrt_8: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_31);  add_31 = None
        mul_39: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_108, rsqrt_8);  rsqrt_8 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_40: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg37_1, mul_39);  arg37_1 = mul_39 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_109: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_40, [48, 576]);  mul_40 = None

        # No stacktrace found for following nodes
        mm_default_51: "f32[48, 960]" = torch.ops.aten.mm.default(view_109, cat_default_51);  view_109 = cat_default_51 = None
        split_with_sizes_default_51 = torch.ops.aten.split_with_sizes.default(mm_default_51, [192, 576, 192], 1);  mm_default_51 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_244: "f32[48, 192]" = split_with_sizes_default_51[0]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_245: "f32[48, 576]" = split_with_sizes_default_51[1]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_246: "f32[48, 192]" = split_with_sizes_default_51[2];  split_with_sizes_default_51 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_110: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(getitem_245, [1, 48, 576]);  getitem_245 = None
        view_111: "f32[1, 48, 9, 64]" = torch.ops.aten.reshape.default(view_110, [1, 48, -1, 64]);  view_110 = None
        permute_45: "f32[1, 9, 48, 64]" = torch.ops.aten.permute.default(view_111, [0, 2, 1, 3]);  view_111 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_41: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(permute_45, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_21: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_45, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_12: "f32[1, 9, 48, 32]" = torch.ops.aten.neg.default(slice_21);  slice_21 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_20: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_45, 3, 0, 32);  permute_45 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_9: "f32[1, 9, 48, 64]" = torch.ops.aten.cat.default([neg_12, slice_20], -1);  neg_12 = slice_20 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_42: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(cat_9, unsqueeze_13);  cat_9 = None
        add_32: "f32[1, 9, 48, 64]" = torch.ops.aten.add.Tensor(mul_41, mul_42);  mul_41 = mul_42 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_113: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_246, [1, 48, 192]);  getitem_246 = None
        view_114: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_113, [1, 48, -1, 64]);  view_113 = None
        permute_47: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_114, [0, 2, 1, 3]);  view_114 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_43: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(permute_47, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_23: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_47, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_13: "f32[1, 3, 48, 32]" = torch.ops.aten.neg.default(slice_23);  slice_23 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_22: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_47, 3, 0, 32);  permute_47 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_10: "f32[1, 3, 48, 64]" = torch.ops.aten.cat.default([neg_13, slice_22], -1);  neg_13 = slice_22 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_44: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(cat_10, unsqueeze_13);  cat_10 = None
        add_33: "f32[1, 3, 48, 64]" = torch.ops.aten.add.Tensor(mul_43, mul_44);  mul_43 = mul_44 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_30: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(add_33, 2);  add_33 = None
        expand_15: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_30, [1, 3, 3, 48, 64]);  unsqueeze_30 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_10: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_15, memory_format = torch.contiguous_format);  expand_15 = None
        view_118: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_10, [1, 9, 48, 64]);  clone_10 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_116: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_244, [1, 48, 192]);  getitem_244 = None
        view_117: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_116, [1, 48, -1, 64]);  view_116 = None
        permute_49: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_117, [0, 2, 1, 3]);  view_117 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_31: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(permute_49, 2);  permute_49 = None
        expand_16: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_31, [1, 3, 3, 48, 64]);  unsqueeze_31 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_11: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_16, memory_format = torch.contiguous_format);  expand_16 = None
        view_119: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_11, [1, 9, 48, 64]);  clone_11 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_4 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_32, view_118, view_119, expand_5, False, scale = 0.125);  add_32 = view_118 = view_119 = None
        getitem_16: "f32[1, 9, 48, 64]" = _scaled_dot_product_efficient_attention_4[0];  _scaled_dot_product_efficient_attention_4 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        permute_51: "f32[576, 576]" = self._frozen_param304

        # No stacktrace found for following nodes
        cat_default_50: "f32[576, 3072]" = self._frozen_param493

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_124: "f32[48, 576]" = torch.ops.aten.reshape.default(view_108, [48, 576]);  view_108 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_50: "f32[1, 48, 9, 64]" = torch.ops.aten.permute.default(getitem_16, [0, 2, 1, 3]);  getitem_16 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:269 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_121: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(permute_50, [1, 48, -1]);  permute_50 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        view_122: "f32[48, 576]" = torch.ops.aten.reshape.default(view_121, [48, 576]);  view_121 = None

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_51: "f32[48, 576]" = torch.ops.aten.addmm.default(view_124, view_122, permute_51);  view_124 = view_122 = permute_51 = None
        view_126: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_51, [1, 48, 576]);  addmm_default_51 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_10: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_126, 2)
        mean_9: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_10, [-1], True);  pow_10 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_35: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_9, 1e-05);  mean_9 = None
        rsqrt_9: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_35);  add_35 = None
        mul_45: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_126, rsqrt_9);  rsqrt_9 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_46: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg42_1, mul_45);  arg42_1 = mul_45 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_127: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_46, [48, 576]);  mul_46 = None

        # No stacktrace found for following nodes
        mm_default_50: "f32[48, 3072]" = torch.ops.aten.mm.default(view_127, cat_default_50);  view_127 = cat_default_50 = None
        split_with_sizes_default_50 = torch.ops.aten.split_with_sizes.default(mm_default_50, [1536, 1536], 1);  mm_default_50 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        getitem_242: "f32[48, 1536]" = split_with_sizes_default_50[0]
        getitem_243: "f32[48, 1536]" = split_with_sizes_default_50[1];  split_with_sizes_default_50 = None
        permute_54: "f32[1536, 576]" = self._frozen_param307

        # No stacktrace found for following nodes
        cat_default_49: "f32[576, 960]" = self._frozen_param494

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_133: "f32[48, 576]" = torch.ops.aten.reshape.default(view_126, [48, 576]);  view_126 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_128: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_243, [1, 48, 1536]);  getitem_243 = None

        # File: /workspace/work/model/deps/transformers/activations.py:103 in forward, code: return nn.functional.silu(input)
        neg_14: "f32[1, 48, 1536]" = torch.ops.aten.neg.default(view_128)
        exp_4: "f32[1, 48, 1536]" = torch.ops.aten.exp.default(neg_14);  neg_14 = None
        add_36: "f32[1, 48, 1536]" = torch.ops.aten.add.Tensor(exp_4, 1);  exp_4 = None
        div_4: "f32[1, 48, 1536]" = torch.ops.aten.div.Tensor(view_128, add_36);  view_128 = add_36 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_130: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_242, [1, 48, 1536]);  getitem_242 = None
        mul_47: "f32[1, 48, 1536]" = torch.ops.aten.mul.Tensor(div_4, view_130);  div_4 = view_130 = None
        view_131: "f32[48, 1536]" = torch.ops.aten.reshape.default(mul_47, [48, 1536]);  mul_47 = None

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_50: "f32[48, 576]" = torch.ops.aten.addmm.default(view_133, view_131, permute_54);  view_133 = view_131 = permute_54 = None
        view_135: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_50, [1, 48, 576]);  addmm_default_50 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_11: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_135, 2)
        mean_10: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_11, [-1], True);  pow_11 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_38: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_10, 1e-05);  mean_10 = None
        rsqrt_10: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_38);  add_38 = None
        mul_48: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_135, rsqrt_10);  rsqrt_10 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_49: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg46_1, mul_48);  arg46_1 = mul_48 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_136: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_49, [48, 576]);  mul_49 = None

        # No stacktrace found for following nodes
        mm_default_49: "f32[48, 960]" = torch.ops.aten.mm.default(view_136, cat_default_49);  view_136 = cat_default_49 = None
        split_with_sizes_default_49 = torch.ops.aten.split_with_sizes.default(mm_default_49, [192, 576, 192], 1);  mm_default_49 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_239: "f32[48, 192]" = split_with_sizes_default_49[0]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_240: "f32[48, 576]" = split_with_sizes_default_49[1]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_241: "f32[48, 192]" = split_with_sizes_default_49[2];  split_with_sizes_default_49 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_137: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(getitem_240, [1, 48, 576]);  getitem_240 = None
        view_138: "f32[1, 48, 9, 64]" = torch.ops.aten.reshape.default(view_137, [1, 48, -1, 64]);  view_137 = None
        permute_56: "f32[1, 9, 48, 64]" = torch.ops.aten.permute.default(view_138, [0, 2, 1, 3]);  view_138 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_50: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(permute_56, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_25: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_56, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_15: "f32[1, 9, 48, 32]" = torch.ops.aten.neg.default(slice_25);  slice_25 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_24: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_56, 3, 0, 32);  permute_56 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_11: "f32[1, 9, 48, 64]" = torch.ops.aten.cat.default([neg_15, slice_24], -1);  neg_15 = slice_24 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_51: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(cat_11, unsqueeze_13);  cat_11 = None
        add_39: "f32[1, 9, 48, 64]" = torch.ops.aten.add.Tensor(mul_50, mul_51);  mul_50 = mul_51 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_140: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_241, [1, 48, 192]);  getitem_241 = None
        view_141: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_140, [1, 48, -1, 64]);  view_140 = None
        permute_58: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_141, [0, 2, 1, 3]);  view_141 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_52: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(permute_58, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_27: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_58, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_16: "f32[1, 3, 48, 32]" = torch.ops.aten.neg.default(slice_27);  slice_27 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_26: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_58, 3, 0, 32);  permute_58 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_12: "f32[1, 3, 48, 64]" = torch.ops.aten.cat.default([neg_16, slice_26], -1);  neg_16 = slice_26 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_53: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(cat_12, unsqueeze_13);  cat_12 = None
        add_40: "f32[1, 3, 48, 64]" = torch.ops.aten.add.Tensor(mul_52, mul_53);  mul_52 = mul_53 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_34: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(add_40, 2);  add_40 = None
        expand_18: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_34, [1, 3, 3, 48, 64]);  unsqueeze_34 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_12: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_18, memory_format = torch.contiguous_format);  expand_18 = None
        view_145: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_12, [1, 9, 48, 64]);  clone_12 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_143: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_239, [1, 48, 192]);  getitem_239 = None
        view_144: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_143, [1, 48, -1, 64]);  view_143 = None
        permute_60: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_144, [0, 2, 1, 3]);  view_144 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_35: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(permute_60, 2);  permute_60 = None
        expand_19: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_35, [1, 3, 3, 48, 64]);  unsqueeze_35 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_13: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_19, memory_format = torch.contiguous_format);  expand_19 = None
        view_146: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_13, [1, 9, 48, 64]);  clone_13 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_5 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_39, view_145, view_146, expand_5, False, scale = 0.125);  add_39 = view_145 = view_146 = None
        getitem_20: "f32[1, 9, 48, 64]" = _scaled_dot_product_efficient_attention_5[0];  _scaled_dot_product_efficient_attention_5 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        permute_62: "f32[576, 576]" = self._frozen_param311

        # No stacktrace found for following nodes
        cat_default_48: "f32[576, 3072]" = self._frozen_param495

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_151: "f32[48, 576]" = torch.ops.aten.reshape.default(view_135, [48, 576]);  view_135 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_61: "f32[1, 48, 9, 64]" = torch.ops.aten.permute.default(getitem_20, [0, 2, 1, 3]);  getitem_20 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:269 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_148: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(permute_61, [1, 48, -1]);  permute_61 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        view_149: "f32[48, 576]" = torch.ops.aten.reshape.default(view_148, [48, 576]);  view_148 = None

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_49: "f32[48, 576]" = torch.ops.aten.addmm.default(view_151, view_149, permute_62);  view_151 = view_149 = permute_62 = None
        view_153: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_49, [1, 48, 576]);  addmm_default_49 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_12: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_153, 2)
        mean_11: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_12, [-1], True);  pow_12 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_42: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_11, 1e-05);  mean_11 = None
        rsqrt_11: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_42);  add_42 = None
        mul_54: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_153, rsqrt_11);  rsqrt_11 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_55: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg51_1, mul_54);  arg51_1 = mul_54 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_154: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_55, [48, 576]);  mul_55 = None

        # No stacktrace found for following nodes
        mm_default_48: "f32[48, 3072]" = torch.ops.aten.mm.default(view_154, cat_default_48);  view_154 = cat_default_48 = None
        split_with_sizes_default_48 = torch.ops.aten.split_with_sizes.default(mm_default_48, [1536, 1536], 1);  mm_default_48 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        getitem_237: "f32[48, 1536]" = split_with_sizes_default_48[0]
        getitem_238: "f32[48, 1536]" = split_with_sizes_default_48[1];  split_with_sizes_default_48 = None
        permute_65: "f32[1536, 576]" = self._frozen_param314

        # No stacktrace found for following nodes
        cat_default_47: "f32[576, 960]" = self._frozen_param496

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_160: "f32[48, 576]" = torch.ops.aten.reshape.default(view_153, [48, 576]);  view_153 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_155: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_238, [1, 48, 1536]);  getitem_238 = None

        # File: /workspace/work/model/deps/transformers/activations.py:103 in forward, code: return nn.functional.silu(input)
        neg_17: "f32[1, 48, 1536]" = torch.ops.aten.neg.default(view_155)
        exp_5: "f32[1, 48, 1536]" = torch.ops.aten.exp.default(neg_17);  neg_17 = None
        add_43: "f32[1, 48, 1536]" = torch.ops.aten.add.Tensor(exp_5, 1);  exp_5 = None
        div_5: "f32[1, 48, 1536]" = torch.ops.aten.div.Tensor(view_155, add_43);  view_155 = add_43 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_157: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_237, [1, 48, 1536]);  getitem_237 = None
        mul_56: "f32[1, 48, 1536]" = torch.ops.aten.mul.Tensor(div_5, view_157);  div_5 = view_157 = None
        view_158: "f32[48, 1536]" = torch.ops.aten.reshape.default(mul_56, [48, 1536]);  mul_56 = None

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_48: "f32[48, 576]" = torch.ops.aten.addmm.default(view_160, view_158, permute_65);  view_160 = view_158 = permute_65 = None
        view_162: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_48, [1, 48, 576]);  addmm_default_48 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_13: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_162, 2)
        mean_12: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_13, [-1], True);  pow_13 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_45: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_12, 1e-05);  mean_12 = None
        rsqrt_12: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_45);  add_45 = None
        mul_57: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_162, rsqrt_12);  rsqrt_12 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_58: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg55_1, mul_57);  arg55_1 = mul_57 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_163: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_58, [48, 576]);  mul_58 = None

        # No stacktrace found for following nodes
        mm_default_47: "f32[48, 960]" = torch.ops.aten.mm.default(view_163, cat_default_47);  view_163 = cat_default_47 = None
        split_with_sizes_default_47 = torch.ops.aten.split_with_sizes.default(mm_default_47, [192, 576, 192], 1);  mm_default_47 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_234: "f32[48, 192]" = split_with_sizes_default_47[0]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_235: "f32[48, 576]" = split_with_sizes_default_47[1]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_236: "f32[48, 192]" = split_with_sizes_default_47[2];  split_with_sizes_default_47 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_164: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(getitem_235, [1, 48, 576]);  getitem_235 = None
        view_165: "f32[1, 48, 9, 64]" = torch.ops.aten.reshape.default(view_164, [1, 48, -1, 64]);  view_164 = None
        permute_67: "f32[1, 9, 48, 64]" = torch.ops.aten.permute.default(view_165, [0, 2, 1, 3]);  view_165 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_59: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(permute_67, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_29: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_67, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_18: "f32[1, 9, 48, 32]" = torch.ops.aten.neg.default(slice_29);  slice_29 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_28: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_67, 3, 0, 32);  permute_67 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_13: "f32[1, 9, 48, 64]" = torch.ops.aten.cat.default([neg_18, slice_28], -1);  neg_18 = slice_28 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_60: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(cat_13, unsqueeze_13);  cat_13 = None
        add_46: "f32[1, 9, 48, 64]" = torch.ops.aten.add.Tensor(mul_59, mul_60);  mul_59 = mul_60 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_167: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_236, [1, 48, 192]);  getitem_236 = None
        view_168: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_167, [1, 48, -1, 64]);  view_167 = None
        permute_69: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_168, [0, 2, 1, 3]);  view_168 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_61: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(permute_69, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_31: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_69, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_19: "f32[1, 3, 48, 32]" = torch.ops.aten.neg.default(slice_31);  slice_31 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_30: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_69, 3, 0, 32);  permute_69 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_14: "f32[1, 3, 48, 64]" = torch.ops.aten.cat.default([neg_19, slice_30], -1);  neg_19 = slice_30 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_62: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(cat_14, unsqueeze_13);  cat_14 = None
        add_47: "f32[1, 3, 48, 64]" = torch.ops.aten.add.Tensor(mul_61, mul_62);  mul_61 = mul_62 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_38: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(add_47, 2);  add_47 = None
        expand_21: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_38, [1, 3, 3, 48, 64]);  unsqueeze_38 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_14: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_21, memory_format = torch.contiguous_format);  expand_21 = None
        view_172: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_14, [1, 9, 48, 64]);  clone_14 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_170: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_234, [1, 48, 192]);  getitem_234 = None
        view_171: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_170, [1, 48, -1, 64]);  view_170 = None
        permute_71: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_171, [0, 2, 1, 3]);  view_171 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_39: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(permute_71, 2);  permute_71 = None
        expand_22: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_39, [1, 3, 3, 48, 64]);  unsqueeze_39 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_15: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_22, memory_format = torch.contiguous_format);  expand_22 = None
        view_173: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_15, [1, 9, 48, 64]);  clone_15 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_6 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_46, view_172, view_173, expand_5, False, scale = 0.125);  add_46 = view_172 = view_173 = None
        getitem_24: "f32[1, 9, 48, 64]" = _scaled_dot_product_efficient_attention_6[0];  _scaled_dot_product_efficient_attention_6 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        permute_73: "f32[576, 576]" = self._frozen_param318

        # No stacktrace found for following nodes
        cat_default_46: "f32[576, 3072]" = self._frozen_param497

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_178: "f32[48, 576]" = torch.ops.aten.reshape.default(view_162, [48, 576]);  view_162 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_72: "f32[1, 48, 9, 64]" = torch.ops.aten.permute.default(getitem_24, [0, 2, 1, 3]);  getitem_24 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:269 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_175: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(permute_72, [1, 48, -1]);  permute_72 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        view_176: "f32[48, 576]" = torch.ops.aten.reshape.default(view_175, [48, 576]);  view_175 = None

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_47: "f32[48, 576]" = torch.ops.aten.addmm.default(view_178, view_176, permute_73);  view_178 = view_176 = permute_73 = None
        view_180: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_47, [1, 48, 576]);  addmm_default_47 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_14: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_180, 2)
        mean_13: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_14, [-1], True);  pow_14 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_49: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_13, 1e-05);  mean_13 = None
        rsqrt_13: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_49);  add_49 = None
        mul_63: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_180, rsqrt_13);  rsqrt_13 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_64: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg60_1, mul_63);  arg60_1 = mul_63 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_181: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_64, [48, 576]);  mul_64 = None

        # No stacktrace found for following nodes
        mm_default_46: "f32[48, 3072]" = torch.ops.aten.mm.default(view_181, cat_default_46);  view_181 = cat_default_46 = None
        split_with_sizes_default_46 = torch.ops.aten.split_with_sizes.default(mm_default_46, [1536, 1536], 1);  mm_default_46 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        getitem_232: "f32[48, 1536]" = split_with_sizes_default_46[0]
        getitem_233: "f32[48, 1536]" = split_with_sizes_default_46[1];  split_with_sizes_default_46 = None
        permute_76: "f32[1536, 576]" = self._frozen_param321

        # No stacktrace found for following nodes
        cat_default_45: "f32[576, 960]" = self._frozen_param498

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_187: "f32[48, 576]" = torch.ops.aten.reshape.default(view_180, [48, 576]);  view_180 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_182: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_233, [1, 48, 1536]);  getitem_233 = None

        # File: /workspace/work/model/deps/transformers/activations.py:103 in forward, code: return nn.functional.silu(input)
        neg_20: "f32[1, 48, 1536]" = torch.ops.aten.neg.default(view_182)
        exp_6: "f32[1, 48, 1536]" = torch.ops.aten.exp.default(neg_20);  neg_20 = None
        add_50: "f32[1, 48, 1536]" = torch.ops.aten.add.Tensor(exp_6, 1);  exp_6 = None
        div_6: "f32[1, 48, 1536]" = torch.ops.aten.div.Tensor(view_182, add_50);  view_182 = add_50 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_184: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_232, [1, 48, 1536]);  getitem_232 = None
        mul_65: "f32[1, 48, 1536]" = torch.ops.aten.mul.Tensor(div_6, view_184);  div_6 = view_184 = None
        view_185: "f32[48, 1536]" = torch.ops.aten.reshape.default(mul_65, [48, 1536]);  mul_65 = None

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_46: "f32[48, 576]" = torch.ops.aten.addmm.default(view_187, view_185, permute_76);  view_187 = view_185 = permute_76 = None
        view_189: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_46, [1, 48, 576]);  addmm_default_46 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_15: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_189, 2)
        mean_14: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_15, [-1], True);  pow_15 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_52: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_14, 1e-05);  mean_14 = None
        rsqrt_14: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_52);  add_52 = None
        mul_66: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_189, rsqrt_14);  rsqrt_14 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_67: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg64_1, mul_66);  arg64_1 = mul_66 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_190: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_67, [48, 576]);  mul_67 = None

        # No stacktrace found for following nodes
        mm_default_45: "f32[48, 960]" = torch.ops.aten.mm.default(view_190, cat_default_45);  view_190 = cat_default_45 = None
        split_with_sizes_default_45 = torch.ops.aten.split_with_sizes.default(mm_default_45, [192, 576, 192], 1);  mm_default_45 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_229: "f32[48, 192]" = split_with_sizes_default_45[0]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_230: "f32[48, 576]" = split_with_sizes_default_45[1]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_231: "f32[48, 192]" = split_with_sizes_default_45[2];  split_with_sizes_default_45 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_191: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(getitem_230, [1, 48, 576]);  getitem_230 = None
        view_192: "f32[1, 48, 9, 64]" = torch.ops.aten.reshape.default(view_191, [1, 48, -1, 64]);  view_191 = None
        permute_78: "f32[1, 9, 48, 64]" = torch.ops.aten.permute.default(view_192, [0, 2, 1, 3]);  view_192 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_68: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(permute_78, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_33: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_78, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_21: "f32[1, 9, 48, 32]" = torch.ops.aten.neg.default(slice_33);  slice_33 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_32: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_78, 3, 0, 32);  permute_78 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_15: "f32[1, 9, 48, 64]" = torch.ops.aten.cat.default([neg_21, slice_32], -1);  neg_21 = slice_32 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_69: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(cat_15, unsqueeze_13);  cat_15 = None
        add_53: "f32[1, 9, 48, 64]" = torch.ops.aten.add.Tensor(mul_68, mul_69);  mul_68 = mul_69 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_194: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_231, [1, 48, 192]);  getitem_231 = None
        view_195: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_194, [1, 48, -1, 64]);  view_194 = None
        permute_80: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_195, [0, 2, 1, 3]);  view_195 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_70: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(permute_80, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_35: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_80, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_22: "f32[1, 3, 48, 32]" = torch.ops.aten.neg.default(slice_35);  slice_35 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_34: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_80, 3, 0, 32);  permute_80 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_16: "f32[1, 3, 48, 64]" = torch.ops.aten.cat.default([neg_22, slice_34], -1);  neg_22 = slice_34 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_71: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(cat_16, unsqueeze_13);  cat_16 = None
        add_54: "f32[1, 3, 48, 64]" = torch.ops.aten.add.Tensor(mul_70, mul_71);  mul_70 = mul_71 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_42: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(add_54, 2);  add_54 = None
        expand_24: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_42, [1, 3, 3, 48, 64]);  unsqueeze_42 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_16: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_24, memory_format = torch.contiguous_format);  expand_24 = None
        view_199: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_16, [1, 9, 48, 64]);  clone_16 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_197: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_229, [1, 48, 192]);  getitem_229 = None
        view_198: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_197, [1, 48, -1, 64]);  view_197 = None
        permute_82: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_198, [0, 2, 1, 3]);  view_198 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_43: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(permute_82, 2);  permute_82 = None
        expand_25: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_43, [1, 3, 3, 48, 64]);  unsqueeze_43 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_17: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_25, memory_format = torch.contiguous_format);  expand_25 = None
        view_200: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_17, [1, 9, 48, 64]);  clone_17 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_7 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_53, view_199, view_200, expand_5, False, scale = 0.125);  add_53 = view_199 = view_200 = None
        getitem_28: "f32[1, 9, 48, 64]" = _scaled_dot_product_efficient_attention_7[0];  _scaled_dot_product_efficient_attention_7 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        permute_84: "f32[576, 576]" = self._frozen_param325

        # No stacktrace found for following nodes
        cat_default_44: "f32[576, 3072]" = self._frozen_param499

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_205: "f32[48, 576]" = torch.ops.aten.reshape.default(view_189, [48, 576]);  view_189 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_83: "f32[1, 48, 9, 64]" = torch.ops.aten.permute.default(getitem_28, [0, 2, 1, 3]);  getitem_28 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:269 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_202: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(permute_83, [1, 48, -1]);  permute_83 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        view_203: "f32[48, 576]" = torch.ops.aten.reshape.default(view_202, [48, 576]);  view_202 = None

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_45: "f32[48, 576]" = torch.ops.aten.addmm.default(view_205, view_203, permute_84);  view_205 = view_203 = permute_84 = None
        view_207: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_45, [1, 48, 576]);  addmm_default_45 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_16: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_207, 2)
        mean_15: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_16, [-1], True);  pow_16 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_56: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_15, 1e-05);  mean_15 = None
        rsqrt_15: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_56);  add_56 = None
        mul_72: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_207, rsqrt_15);  rsqrt_15 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_73: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg69_1, mul_72);  arg69_1 = mul_72 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_208: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_73, [48, 576]);  mul_73 = None

        # No stacktrace found for following nodes
        mm_default_44: "f32[48, 3072]" = torch.ops.aten.mm.default(view_208, cat_default_44);  view_208 = cat_default_44 = None
        split_with_sizes_default_44 = torch.ops.aten.split_with_sizes.default(mm_default_44, [1536, 1536], 1);  mm_default_44 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        getitem_227: "f32[48, 1536]" = split_with_sizes_default_44[0]
        getitem_228: "f32[48, 1536]" = split_with_sizes_default_44[1];  split_with_sizes_default_44 = None
        permute_87: "f32[1536, 576]" = self._frozen_param328

        # No stacktrace found for following nodes
        cat_default_43: "f32[576, 960]" = self._frozen_param500

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_214: "f32[48, 576]" = torch.ops.aten.reshape.default(view_207, [48, 576]);  view_207 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_209: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_228, [1, 48, 1536]);  getitem_228 = None

        # File: /workspace/work/model/deps/transformers/activations.py:103 in forward, code: return nn.functional.silu(input)
        neg_23: "f32[1, 48, 1536]" = torch.ops.aten.neg.default(view_209)
        exp_7: "f32[1, 48, 1536]" = torch.ops.aten.exp.default(neg_23);  neg_23 = None
        add_57: "f32[1, 48, 1536]" = torch.ops.aten.add.Tensor(exp_7, 1);  exp_7 = None
        div_7: "f32[1, 48, 1536]" = torch.ops.aten.div.Tensor(view_209, add_57);  view_209 = add_57 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_211: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_227, [1, 48, 1536]);  getitem_227 = None
        mul_74: "f32[1, 48, 1536]" = torch.ops.aten.mul.Tensor(div_7, view_211);  div_7 = view_211 = None
        view_212: "f32[48, 1536]" = torch.ops.aten.reshape.default(mul_74, [48, 1536]);  mul_74 = None

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_44: "f32[48, 576]" = torch.ops.aten.addmm.default(view_214, view_212, permute_87);  view_214 = view_212 = permute_87 = None
        view_216: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_44, [1, 48, 576]);  addmm_default_44 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_17: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_216, 2)
        mean_16: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_17, [-1], True);  pow_17 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_59: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_16, 1e-05);  mean_16 = None
        rsqrt_16: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_59);  add_59 = None
        mul_75: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_216, rsqrt_16);  rsqrt_16 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_76: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg73_1, mul_75);  arg73_1 = mul_75 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_217: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_76, [48, 576]);  mul_76 = None

        # No stacktrace found for following nodes
        mm_default_43: "f32[48, 960]" = torch.ops.aten.mm.default(view_217, cat_default_43);  view_217 = cat_default_43 = None
        split_with_sizes_default_43 = torch.ops.aten.split_with_sizes.default(mm_default_43, [192, 576, 192], 1);  mm_default_43 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_224: "f32[48, 192]" = split_with_sizes_default_43[0]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_225: "f32[48, 576]" = split_with_sizes_default_43[1]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_226: "f32[48, 192]" = split_with_sizes_default_43[2];  split_with_sizes_default_43 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_218: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(getitem_225, [1, 48, 576]);  getitem_225 = None
        view_219: "f32[1, 48, 9, 64]" = torch.ops.aten.reshape.default(view_218, [1, 48, -1, 64]);  view_218 = None
        permute_89: "f32[1, 9, 48, 64]" = torch.ops.aten.permute.default(view_219, [0, 2, 1, 3]);  view_219 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_77: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(permute_89, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_37: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_89, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_24: "f32[1, 9, 48, 32]" = torch.ops.aten.neg.default(slice_37);  slice_37 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_36: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_89, 3, 0, 32);  permute_89 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_17: "f32[1, 9, 48, 64]" = torch.ops.aten.cat.default([neg_24, slice_36], -1);  neg_24 = slice_36 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_78: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(cat_17, unsqueeze_13);  cat_17 = None
        add_60: "f32[1, 9, 48, 64]" = torch.ops.aten.add.Tensor(mul_77, mul_78);  mul_77 = mul_78 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_221: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_226, [1, 48, 192]);  getitem_226 = None
        view_222: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_221, [1, 48, -1, 64]);  view_221 = None
        permute_91: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_222, [0, 2, 1, 3]);  view_222 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_79: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(permute_91, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_39: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_91, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_25: "f32[1, 3, 48, 32]" = torch.ops.aten.neg.default(slice_39);  slice_39 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_38: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_91, 3, 0, 32);  permute_91 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_18: "f32[1, 3, 48, 64]" = torch.ops.aten.cat.default([neg_25, slice_38], -1);  neg_25 = slice_38 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_80: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(cat_18, unsqueeze_13);  cat_18 = None
        add_61: "f32[1, 3, 48, 64]" = torch.ops.aten.add.Tensor(mul_79, mul_80);  mul_79 = mul_80 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_46: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(add_61, 2);  add_61 = None
        expand_27: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_46, [1, 3, 3, 48, 64]);  unsqueeze_46 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_18: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_27, memory_format = torch.contiguous_format);  expand_27 = None
        view_226: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_18, [1, 9, 48, 64]);  clone_18 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_224: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_224, [1, 48, 192]);  getitem_224 = None
        view_225: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_224, [1, 48, -1, 64]);  view_224 = None
        permute_93: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_225, [0, 2, 1, 3]);  view_225 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_47: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(permute_93, 2);  permute_93 = None
        expand_28: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_47, [1, 3, 3, 48, 64]);  unsqueeze_47 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_19: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_28, memory_format = torch.contiguous_format);  expand_28 = None
        view_227: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_19, [1, 9, 48, 64]);  clone_19 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_8 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_60, view_226, view_227, expand_5, False, scale = 0.125);  add_60 = view_226 = view_227 = None
        getitem_32: "f32[1, 9, 48, 64]" = _scaled_dot_product_efficient_attention_8[0];  _scaled_dot_product_efficient_attention_8 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        permute_95: "f32[576, 576]" = self._frozen_param332

        # No stacktrace found for following nodes
        cat_default_42: "f32[576, 3072]" = self._frozen_param501

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_232: "f32[48, 576]" = torch.ops.aten.reshape.default(view_216, [48, 576]);  view_216 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_94: "f32[1, 48, 9, 64]" = torch.ops.aten.permute.default(getitem_32, [0, 2, 1, 3]);  getitem_32 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:269 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_229: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(permute_94, [1, 48, -1]);  permute_94 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        view_230: "f32[48, 576]" = torch.ops.aten.reshape.default(view_229, [48, 576]);  view_229 = None

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_43: "f32[48, 576]" = torch.ops.aten.addmm.default(view_232, view_230, permute_95);  view_232 = view_230 = permute_95 = None
        view_234: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_43, [1, 48, 576]);  addmm_default_43 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_18: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_234, 2)
        mean_17: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_18, [-1], True);  pow_18 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_63: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_17, 1e-05);  mean_17 = None
        rsqrt_17: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_63);  add_63 = None
        mul_81: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_234, rsqrt_17);  rsqrt_17 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_82: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg78_1, mul_81);  arg78_1 = mul_81 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_235: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_82, [48, 576]);  mul_82 = None

        # No stacktrace found for following nodes
        mm_default_42: "f32[48, 3072]" = torch.ops.aten.mm.default(view_235, cat_default_42);  view_235 = cat_default_42 = None
        split_with_sizes_default_42 = torch.ops.aten.split_with_sizes.default(mm_default_42, [1536, 1536], 1);  mm_default_42 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        getitem_222: "f32[48, 1536]" = split_with_sizes_default_42[0]
        getitem_223: "f32[48, 1536]" = split_with_sizes_default_42[1];  split_with_sizes_default_42 = None
        permute_98: "f32[1536, 576]" = self._frozen_param335

        # No stacktrace found for following nodes
        cat_default_41: "f32[576, 960]" = self._frozen_param502

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_241: "f32[48, 576]" = torch.ops.aten.reshape.default(view_234, [48, 576]);  view_234 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_236: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_223, [1, 48, 1536]);  getitem_223 = None

        # File: /workspace/work/model/deps/transformers/activations.py:103 in forward, code: return nn.functional.silu(input)
        neg_26: "f32[1, 48, 1536]" = torch.ops.aten.neg.default(view_236)
        exp_8: "f32[1, 48, 1536]" = torch.ops.aten.exp.default(neg_26);  neg_26 = None
        add_64: "f32[1, 48, 1536]" = torch.ops.aten.add.Tensor(exp_8, 1);  exp_8 = None
        div_8: "f32[1, 48, 1536]" = torch.ops.aten.div.Tensor(view_236, add_64);  view_236 = add_64 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_238: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_222, [1, 48, 1536]);  getitem_222 = None
        mul_83: "f32[1, 48, 1536]" = torch.ops.aten.mul.Tensor(div_8, view_238);  div_8 = view_238 = None
        view_239: "f32[48, 1536]" = torch.ops.aten.reshape.default(mul_83, [48, 1536]);  mul_83 = None

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_42: "f32[48, 576]" = torch.ops.aten.addmm.default(view_241, view_239, permute_98);  view_241 = view_239 = permute_98 = None
        view_243: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_42, [1, 48, 576]);  addmm_default_42 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_19: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_243, 2)
        mean_18: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_19, [-1], True);  pow_19 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_66: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_18, 1e-05);  mean_18 = None
        rsqrt_18: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_66);  add_66 = None
        mul_84: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_243, rsqrt_18);  rsqrt_18 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_85: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg82_1, mul_84);  arg82_1 = mul_84 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_244: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_85, [48, 576]);  mul_85 = None

        # No stacktrace found for following nodes
        mm_default_41: "f32[48, 960]" = torch.ops.aten.mm.default(view_244, cat_default_41);  view_244 = cat_default_41 = None
        split_with_sizes_default_41 = torch.ops.aten.split_with_sizes.default(mm_default_41, [192, 576, 192], 1);  mm_default_41 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_219: "f32[48, 192]" = split_with_sizes_default_41[0]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_220: "f32[48, 576]" = split_with_sizes_default_41[1]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_221: "f32[48, 192]" = split_with_sizes_default_41[2];  split_with_sizes_default_41 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_245: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(getitem_220, [1, 48, 576]);  getitem_220 = None
        view_246: "f32[1, 48, 9, 64]" = torch.ops.aten.reshape.default(view_245, [1, 48, -1, 64]);  view_245 = None
        permute_100: "f32[1, 9, 48, 64]" = torch.ops.aten.permute.default(view_246, [0, 2, 1, 3]);  view_246 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_86: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(permute_100, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_41: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_100, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_27: "f32[1, 9, 48, 32]" = torch.ops.aten.neg.default(slice_41);  slice_41 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_40: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_100, 3, 0, 32);  permute_100 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_19: "f32[1, 9, 48, 64]" = torch.ops.aten.cat.default([neg_27, slice_40], -1);  neg_27 = slice_40 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_87: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(cat_19, unsqueeze_13);  cat_19 = None
        add_67: "f32[1, 9, 48, 64]" = torch.ops.aten.add.Tensor(mul_86, mul_87);  mul_86 = mul_87 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_248: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_221, [1, 48, 192]);  getitem_221 = None
        view_249: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_248, [1, 48, -1, 64]);  view_248 = None
        permute_102: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_249, [0, 2, 1, 3]);  view_249 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_88: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(permute_102, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_43: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_102, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_28: "f32[1, 3, 48, 32]" = torch.ops.aten.neg.default(slice_43);  slice_43 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_42: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_102, 3, 0, 32);  permute_102 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_20: "f32[1, 3, 48, 64]" = torch.ops.aten.cat.default([neg_28, slice_42], -1);  neg_28 = slice_42 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_89: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(cat_20, unsqueeze_13);  cat_20 = None
        add_68: "f32[1, 3, 48, 64]" = torch.ops.aten.add.Tensor(mul_88, mul_89);  mul_88 = mul_89 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_50: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(add_68, 2);  add_68 = None
        expand_30: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_50, [1, 3, 3, 48, 64]);  unsqueeze_50 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_20: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_30, memory_format = torch.contiguous_format);  expand_30 = None
        view_253: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_20, [1, 9, 48, 64]);  clone_20 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_251: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_219, [1, 48, 192]);  getitem_219 = None
        view_252: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_251, [1, 48, -1, 64]);  view_251 = None
        permute_104: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_252, [0, 2, 1, 3]);  view_252 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_51: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(permute_104, 2);  permute_104 = None
        expand_31: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_51, [1, 3, 3, 48, 64]);  unsqueeze_51 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_21: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_31, memory_format = torch.contiguous_format);  expand_31 = None
        view_254: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_21, [1, 9, 48, 64]);  clone_21 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_9 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_67, view_253, view_254, expand_5, False, scale = 0.125);  add_67 = view_253 = view_254 = None
        getitem_36: "f32[1, 9, 48, 64]" = _scaled_dot_product_efficient_attention_9[0];  _scaled_dot_product_efficient_attention_9 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        permute_106: "f32[576, 576]" = self._frozen_param339

        # No stacktrace found for following nodes
        cat_default_40: "f32[576, 3072]" = self._frozen_param503

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_259: "f32[48, 576]" = torch.ops.aten.reshape.default(view_243, [48, 576]);  view_243 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_105: "f32[1, 48, 9, 64]" = torch.ops.aten.permute.default(getitem_36, [0, 2, 1, 3]);  getitem_36 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:269 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_256: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(permute_105, [1, 48, -1]);  permute_105 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        view_257: "f32[48, 576]" = torch.ops.aten.reshape.default(view_256, [48, 576]);  view_256 = None

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_41: "f32[48, 576]" = torch.ops.aten.addmm.default(view_259, view_257, permute_106);  view_259 = view_257 = permute_106 = None
        view_261: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_41, [1, 48, 576]);  addmm_default_41 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_20: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_261, 2)
        mean_19: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_20, [-1], True);  pow_20 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_70: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_19, 1e-05);  mean_19 = None
        rsqrt_19: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_70);  add_70 = None
        mul_90: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_261, rsqrt_19);  rsqrt_19 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_91: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg87_1, mul_90);  arg87_1 = mul_90 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_262: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_91, [48, 576]);  mul_91 = None

        # No stacktrace found for following nodes
        mm_default_40: "f32[48, 3072]" = torch.ops.aten.mm.default(view_262, cat_default_40);  view_262 = cat_default_40 = None
        split_with_sizes_default_40 = torch.ops.aten.split_with_sizes.default(mm_default_40, [1536, 1536], 1);  mm_default_40 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        getitem_217: "f32[48, 1536]" = split_with_sizes_default_40[0]
        getitem_218: "f32[48, 1536]" = split_with_sizes_default_40[1];  split_with_sizes_default_40 = None
        permute_109: "f32[1536, 576]" = self._frozen_param342

        # No stacktrace found for following nodes
        cat_default_39: "f32[576, 960]" = self._frozen_param504

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_268: "f32[48, 576]" = torch.ops.aten.reshape.default(view_261, [48, 576]);  view_261 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_263: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_218, [1, 48, 1536]);  getitem_218 = None

        # File: /workspace/work/model/deps/transformers/activations.py:103 in forward, code: return nn.functional.silu(input)
        neg_29: "f32[1, 48, 1536]" = torch.ops.aten.neg.default(view_263)
        exp_9: "f32[1, 48, 1536]" = torch.ops.aten.exp.default(neg_29);  neg_29 = None
        add_71: "f32[1, 48, 1536]" = torch.ops.aten.add.Tensor(exp_9, 1);  exp_9 = None
        div_9: "f32[1, 48, 1536]" = torch.ops.aten.div.Tensor(view_263, add_71);  view_263 = add_71 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_265: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_217, [1, 48, 1536]);  getitem_217 = None
        mul_92: "f32[1, 48, 1536]" = torch.ops.aten.mul.Tensor(div_9, view_265);  div_9 = view_265 = None
        view_266: "f32[48, 1536]" = torch.ops.aten.reshape.default(mul_92, [48, 1536]);  mul_92 = None

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_40: "f32[48, 576]" = torch.ops.aten.addmm.default(view_268, view_266, permute_109);  view_268 = view_266 = permute_109 = None
        view_270: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_40, [1, 48, 576]);  addmm_default_40 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_21: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_270, 2)
        mean_20: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_21, [-1], True);  pow_21 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_73: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_20, 1e-05);  mean_20 = None
        rsqrt_20: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_73);  add_73 = None
        mul_93: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_270, rsqrt_20);  rsqrt_20 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_94: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg91_1, mul_93);  arg91_1 = mul_93 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_271: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_94, [48, 576]);  mul_94 = None

        # No stacktrace found for following nodes
        mm_default_39: "f32[48, 960]" = torch.ops.aten.mm.default(view_271, cat_default_39);  view_271 = cat_default_39 = None
        split_with_sizes_default_39 = torch.ops.aten.split_with_sizes.default(mm_default_39, [192, 576, 192], 1);  mm_default_39 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_214: "f32[48, 192]" = split_with_sizes_default_39[0]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_215: "f32[48, 576]" = split_with_sizes_default_39[1]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_216: "f32[48, 192]" = split_with_sizes_default_39[2];  split_with_sizes_default_39 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_272: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(getitem_215, [1, 48, 576]);  getitem_215 = None
        view_273: "f32[1, 48, 9, 64]" = torch.ops.aten.reshape.default(view_272, [1, 48, -1, 64]);  view_272 = None
        permute_111: "f32[1, 9, 48, 64]" = torch.ops.aten.permute.default(view_273, [0, 2, 1, 3]);  view_273 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_95: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(permute_111, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_45: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_111, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_30: "f32[1, 9, 48, 32]" = torch.ops.aten.neg.default(slice_45);  slice_45 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_44: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_111, 3, 0, 32);  permute_111 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_21: "f32[1, 9, 48, 64]" = torch.ops.aten.cat.default([neg_30, slice_44], -1);  neg_30 = slice_44 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_96: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(cat_21, unsqueeze_13);  cat_21 = None
        add_74: "f32[1, 9, 48, 64]" = torch.ops.aten.add.Tensor(mul_95, mul_96);  mul_95 = mul_96 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_275: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_216, [1, 48, 192]);  getitem_216 = None
        view_276: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_275, [1, 48, -1, 64]);  view_275 = None
        permute_113: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_276, [0, 2, 1, 3]);  view_276 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_97: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(permute_113, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_47: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_113, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_31: "f32[1, 3, 48, 32]" = torch.ops.aten.neg.default(slice_47);  slice_47 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_46: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_113, 3, 0, 32);  permute_113 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_22: "f32[1, 3, 48, 64]" = torch.ops.aten.cat.default([neg_31, slice_46], -1);  neg_31 = slice_46 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_98: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(cat_22, unsqueeze_13);  cat_22 = None
        add_75: "f32[1, 3, 48, 64]" = torch.ops.aten.add.Tensor(mul_97, mul_98);  mul_97 = mul_98 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_54: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(add_75, 2);  add_75 = None
        expand_33: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_54, [1, 3, 3, 48, 64]);  unsqueeze_54 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_22: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_33, memory_format = torch.contiguous_format);  expand_33 = None
        view_280: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_22, [1, 9, 48, 64]);  clone_22 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_278: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_214, [1, 48, 192]);  getitem_214 = None
        view_279: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_278, [1, 48, -1, 64]);  view_278 = None
        permute_115: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_279, [0, 2, 1, 3]);  view_279 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_55: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(permute_115, 2);  permute_115 = None
        expand_34: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_55, [1, 3, 3, 48, 64]);  unsqueeze_55 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_23: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_34, memory_format = torch.contiguous_format);  expand_34 = None
        view_281: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_23, [1, 9, 48, 64]);  clone_23 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_10 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_74, view_280, view_281, expand_5, False, scale = 0.125);  add_74 = view_280 = view_281 = None
        getitem_40: "f32[1, 9, 48, 64]" = _scaled_dot_product_efficient_attention_10[0];  _scaled_dot_product_efficient_attention_10 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        permute_117: "f32[576, 576]" = self._frozen_param346

        # No stacktrace found for following nodes
        cat_default_38: "f32[576, 3072]" = self._frozen_param505

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_286: "f32[48, 576]" = torch.ops.aten.reshape.default(view_270, [48, 576]);  view_270 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_116: "f32[1, 48, 9, 64]" = torch.ops.aten.permute.default(getitem_40, [0, 2, 1, 3]);  getitem_40 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:269 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_283: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(permute_116, [1, 48, -1]);  permute_116 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        view_284: "f32[48, 576]" = torch.ops.aten.reshape.default(view_283, [48, 576]);  view_283 = None

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_39: "f32[48, 576]" = torch.ops.aten.addmm.default(view_286, view_284, permute_117);  view_286 = view_284 = permute_117 = None
        view_288: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_39, [1, 48, 576]);  addmm_default_39 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_22: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_288, 2)
        mean_21: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_22, [-1], True);  pow_22 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_77: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_21, 1e-05);  mean_21 = None
        rsqrt_21: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_77);  add_77 = None
        mul_99: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_288, rsqrt_21);  rsqrt_21 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_100: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg96_1, mul_99);  arg96_1 = mul_99 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_289: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_100, [48, 576]);  mul_100 = None

        # No stacktrace found for following nodes
        mm_default_38: "f32[48, 3072]" = torch.ops.aten.mm.default(view_289, cat_default_38);  view_289 = cat_default_38 = None
        split_with_sizes_default_38 = torch.ops.aten.split_with_sizes.default(mm_default_38, [1536, 1536], 1);  mm_default_38 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        getitem_212: "f32[48, 1536]" = split_with_sizes_default_38[0]
        getitem_213: "f32[48, 1536]" = split_with_sizes_default_38[1];  split_with_sizes_default_38 = None
        permute_120: "f32[1536, 576]" = self._frozen_param349

        # No stacktrace found for following nodes
        cat_default_37: "f32[576, 960]" = self._frozen_param506

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_295: "f32[48, 576]" = torch.ops.aten.reshape.default(view_288, [48, 576]);  view_288 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_290: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_213, [1, 48, 1536]);  getitem_213 = None

        # File: /workspace/work/model/deps/transformers/activations.py:103 in forward, code: return nn.functional.silu(input)
        neg_32: "f32[1, 48, 1536]" = torch.ops.aten.neg.default(view_290)
        exp_10: "f32[1, 48, 1536]" = torch.ops.aten.exp.default(neg_32);  neg_32 = None
        add_78: "f32[1, 48, 1536]" = torch.ops.aten.add.Tensor(exp_10, 1);  exp_10 = None
        div_10: "f32[1, 48, 1536]" = torch.ops.aten.div.Tensor(view_290, add_78);  view_290 = add_78 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_292: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_212, [1, 48, 1536]);  getitem_212 = None
        mul_101: "f32[1, 48, 1536]" = torch.ops.aten.mul.Tensor(div_10, view_292);  div_10 = view_292 = None
        view_293: "f32[48, 1536]" = torch.ops.aten.reshape.default(mul_101, [48, 1536]);  mul_101 = None

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_38: "f32[48, 576]" = torch.ops.aten.addmm.default(view_295, view_293, permute_120);  view_295 = view_293 = permute_120 = None
        view_297: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_38, [1, 48, 576]);  addmm_default_38 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_23: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_297, 2)
        mean_22: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_23, [-1], True);  pow_23 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_80: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_22, 1e-05);  mean_22 = None
        rsqrt_22: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_80);  add_80 = None
        mul_102: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_297, rsqrt_22);  rsqrt_22 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_103: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg100_1, mul_102);  arg100_1 = mul_102 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_298: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_103, [48, 576]);  mul_103 = None

        # No stacktrace found for following nodes
        mm_default_37: "f32[48, 960]" = torch.ops.aten.mm.default(view_298, cat_default_37);  view_298 = cat_default_37 = None
        split_with_sizes_default_37 = torch.ops.aten.split_with_sizes.default(mm_default_37, [192, 576, 192], 1);  mm_default_37 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_209: "f32[48, 192]" = split_with_sizes_default_37[0]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_210: "f32[48, 576]" = split_with_sizes_default_37[1]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_211: "f32[48, 192]" = split_with_sizes_default_37[2];  split_with_sizes_default_37 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_299: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(getitem_210, [1, 48, 576]);  getitem_210 = None
        view_300: "f32[1, 48, 9, 64]" = torch.ops.aten.reshape.default(view_299, [1, 48, -1, 64]);  view_299 = None
        permute_122: "f32[1, 9, 48, 64]" = torch.ops.aten.permute.default(view_300, [0, 2, 1, 3]);  view_300 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_104: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(permute_122, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_49: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_122, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_33: "f32[1, 9, 48, 32]" = torch.ops.aten.neg.default(slice_49);  slice_49 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_48: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_122, 3, 0, 32);  permute_122 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_23: "f32[1, 9, 48, 64]" = torch.ops.aten.cat.default([neg_33, slice_48], -1);  neg_33 = slice_48 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_105: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(cat_23, unsqueeze_13);  cat_23 = None
        add_81: "f32[1, 9, 48, 64]" = torch.ops.aten.add.Tensor(mul_104, mul_105);  mul_104 = mul_105 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_302: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_211, [1, 48, 192]);  getitem_211 = None
        view_303: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_302, [1, 48, -1, 64]);  view_302 = None
        permute_124: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_303, [0, 2, 1, 3]);  view_303 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_106: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(permute_124, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_51: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_124, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_34: "f32[1, 3, 48, 32]" = torch.ops.aten.neg.default(slice_51);  slice_51 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_50: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_124, 3, 0, 32);  permute_124 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_24: "f32[1, 3, 48, 64]" = torch.ops.aten.cat.default([neg_34, slice_50], -1);  neg_34 = slice_50 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_107: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(cat_24, unsqueeze_13);  cat_24 = None
        add_82: "f32[1, 3, 48, 64]" = torch.ops.aten.add.Tensor(mul_106, mul_107);  mul_106 = mul_107 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_58: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(add_82, 2);  add_82 = None
        expand_36: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_58, [1, 3, 3, 48, 64]);  unsqueeze_58 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_24: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_36, memory_format = torch.contiguous_format);  expand_36 = None
        view_307: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_24, [1, 9, 48, 64]);  clone_24 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_305: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_209, [1, 48, 192]);  getitem_209 = None
        view_306: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_305, [1, 48, -1, 64]);  view_305 = None
        permute_126: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_306, [0, 2, 1, 3]);  view_306 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_59: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(permute_126, 2);  permute_126 = None
        expand_37: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_59, [1, 3, 3, 48, 64]);  unsqueeze_59 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_25: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_37, memory_format = torch.contiguous_format);  expand_37 = None
        view_308: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_25, [1, 9, 48, 64]);  clone_25 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_11 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_81, view_307, view_308, expand_5, False, scale = 0.125);  add_81 = view_307 = view_308 = None
        getitem_44: "f32[1, 9, 48, 64]" = _scaled_dot_product_efficient_attention_11[0];  _scaled_dot_product_efficient_attention_11 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        permute_128: "f32[576, 576]" = self._frozen_param353

        # No stacktrace found for following nodes
        cat_default_36: "f32[576, 3072]" = self._frozen_param507

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_313: "f32[48, 576]" = torch.ops.aten.reshape.default(view_297, [48, 576]);  view_297 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_127: "f32[1, 48, 9, 64]" = torch.ops.aten.permute.default(getitem_44, [0, 2, 1, 3]);  getitem_44 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:269 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_310: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(permute_127, [1, 48, -1]);  permute_127 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        view_311: "f32[48, 576]" = torch.ops.aten.reshape.default(view_310, [48, 576]);  view_310 = None

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_37: "f32[48, 576]" = torch.ops.aten.addmm.default(view_313, view_311, permute_128);  view_313 = view_311 = permute_128 = None
        view_315: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_37, [1, 48, 576]);  addmm_default_37 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_24: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_315, 2)
        mean_23: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_24, [-1], True);  pow_24 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_84: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_23, 1e-05);  mean_23 = None
        rsqrt_23: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_84);  add_84 = None
        mul_108: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_315, rsqrt_23);  rsqrt_23 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_109: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg105_1, mul_108);  arg105_1 = mul_108 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_316: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_109, [48, 576]);  mul_109 = None

        # No stacktrace found for following nodes
        mm_default_36: "f32[48, 3072]" = torch.ops.aten.mm.default(view_316, cat_default_36);  view_316 = cat_default_36 = None
        split_with_sizes_default_36 = torch.ops.aten.split_with_sizes.default(mm_default_36, [1536, 1536], 1);  mm_default_36 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        getitem_207: "f32[48, 1536]" = split_with_sizes_default_36[0]
        getitem_208: "f32[48, 1536]" = split_with_sizes_default_36[1];  split_with_sizes_default_36 = None
        permute_131: "f32[1536, 576]" = self._frozen_param356

        # No stacktrace found for following nodes
        cat_default_35: "f32[576, 960]" = self._frozen_param508

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_322: "f32[48, 576]" = torch.ops.aten.reshape.default(view_315, [48, 576]);  view_315 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_317: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_208, [1, 48, 1536]);  getitem_208 = None

        # File: /workspace/work/model/deps/transformers/activations.py:103 in forward, code: return nn.functional.silu(input)
        neg_35: "f32[1, 48, 1536]" = torch.ops.aten.neg.default(view_317)
        exp_11: "f32[1, 48, 1536]" = torch.ops.aten.exp.default(neg_35);  neg_35 = None
        add_85: "f32[1, 48, 1536]" = torch.ops.aten.add.Tensor(exp_11, 1);  exp_11 = None
        div_11: "f32[1, 48, 1536]" = torch.ops.aten.div.Tensor(view_317, add_85);  view_317 = add_85 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_319: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_207, [1, 48, 1536]);  getitem_207 = None
        mul_110: "f32[1, 48, 1536]" = torch.ops.aten.mul.Tensor(div_11, view_319);  div_11 = view_319 = None
        view_320: "f32[48, 1536]" = torch.ops.aten.reshape.default(mul_110, [48, 1536]);  mul_110 = None

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_36: "f32[48, 576]" = torch.ops.aten.addmm.default(view_322, view_320, permute_131);  view_322 = view_320 = permute_131 = None
        view_324: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_36, [1, 48, 576]);  addmm_default_36 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_25: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_324, 2)
        mean_24: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_25, [-1], True);  pow_25 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_87: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_24, 1e-05);  mean_24 = None
        rsqrt_24: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_87);  add_87 = None
        mul_111: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_324, rsqrt_24);  rsqrt_24 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_112: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg109_1, mul_111);  arg109_1 = mul_111 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_325: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_112, [48, 576]);  mul_112 = None

        # No stacktrace found for following nodes
        mm_default_35: "f32[48, 960]" = torch.ops.aten.mm.default(view_325, cat_default_35);  view_325 = cat_default_35 = None
        split_with_sizes_default_35 = torch.ops.aten.split_with_sizes.default(mm_default_35, [192, 576, 192], 1);  mm_default_35 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_204: "f32[48, 192]" = split_with_sizes_default_35[0]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_205: "f32[48, 576]" = split_with_sizes_default_35[1]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_206: "f32[48, 192]" = split_with_sizes_default_35[2];  split_with_sizes_default_35 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_326: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(getitem_205, [1, 48, 576]);  getitem_205 = None
        view_327: "f32[1, 48, 9, 64]" = torch.ops.aten.reshape.default(view_326, [1, 48, -1, 64]);  view_326 = None
        permute_133: "f32[1, 9, 48, 64]" = torch.ops.aten.permute.default(view_327, [0, 2, 1, 3]);  view_327 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_113: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(permute_133, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_53: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_133, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_36: "f32[1, 9, 48, 32]" = torch.ops.aten.neg.default(slice_53);  slice_53 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_52: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_133, 3, 0, 32);  permute_133 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_25: "f32[1, 9, 48, 64]" = torch.ops.aten.cat.default([neg_36, slice_52], -1);  neg_36 = slice_52 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_114: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(cat_25, unsqueeze_13);  cat_25 = None
        add_88: "f32[1, 9, 48, 64]" = torch.ops.aten.add.Tensor(mul_113, mul_114);  mul_113 = mul_114 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_329: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_206, [1, 48, 192]);  getitem_206 = None
        view_330: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_329, [1, 48, -1, 64]);  view_329 = None
        permute_135: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_330, [0, 2, 1, 3]);  view_330 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_115: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(permute_135, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_55: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_135, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_37: "f32[1, 3, 48, 32]" = torch.ops.aten.neg.default(slice_55);  slice_55 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_54: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_135, 3, 0, 32);  permute_135 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_26: "f32[1, 3, 48, 64]" = torch.ops.aten.cat.default([neg_37, slice_54], -1);  neg_37 = slice_54 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_116: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(cat_26, unsqueeze_13);  cat_26 = None
        add_89: "f32[1, 3, 48, 64]" = torch.ops.aten.add.Tensor(mul_115, mul_116);  mul_115 = mul_116 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_62: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(add_89, 2);  add_89 = None
        expand_39: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_62, [1, 3, 3, 48, 64]);  unsqueeze_62 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_26: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_39, memory_format = torch.contiguous_format);  expand_39 = None
        view_334: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_26, [1, 9, 48, 64]);  clone_26 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_332: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_204, [1, 48, 192]);  getitem_204 = None
        view_333: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_332, [1, 48, -1, 64]);  view_332 = None
        permute_137: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_333, [0, 2, 1, 3]);  view_333 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_63: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(permute_137, 2);  permute_137 = None
        expand_40: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_63, [1, 3, 3, 48, 64]);  unsqueeze_63 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_27: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_40, memory_format = torch.contiguous_format);  expand_40 = None
        view_335: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_27, [1, 9, 48, 64]);  clone_27 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_12 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_88, view_334, view_335, expand_5, False, scale = 0.125);  add_88 = view_334 = view_335 = None
        getitem_48: "f32[1, 9, 48, 64]" = _scaled_dot_product_efficient_attention_12[0];  _scaled_dot_product_efficient_attention_12 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        permute_139: "f32[576, 576]" = self._frozen_param360

        # No stacktrace found for following nodes
        cat_default_34: "f32[576, 3072]" = self._frozen_param509

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_340: "f32[48, 576]" = torch.ops.aten.reshape.default(view_324, [48, 576]);  view_324 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_138: "f32[1, 48, 9, 64]" = torch.ops.aten.permute.default(getitem_48, [0, 2, 1, 3]);  getitem_48 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:269 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_337: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(permute_138, [1, 48, -1]);  permute_138 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        view_338: "f32[48, 576]" = torch.ops.aten.reshape.default(view_337, [48, 576]);  view_337 = None

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_35: "f32[48, 576]" = torch.ops.aten.addmm.default(view_340, view_338, permute_139);  view_340 = view_338 = permute_139 = None
        view_342: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_35, [1, 48, 576]);  addmm_default_35 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_26: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_342, 2)
        mean_25: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_26, [-1], True);  pow_26 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_91: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_25, 1e-05);  mean_25 = None
        rsqrt_25: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_91);  add_91 = None
        mul_117: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_342, rsqrt_25);  rsqrt_25 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_118: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg114_1, mul_117);  arg114_1 = mul_117 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_343: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_118, [48, 576]);  mul_118 = None

        # No stacktrace found for following nodes
        mm_default_34: "f32[48, 3072]" = torch.ops.aten.mm.default(view_343, cat_default_34);  view_343 = cat_default_34 = None
        split_with_sizes_default_34 = torch.ops.aten.split_with_sizes.default(mm_default_34, [1536, 1536], 1);  mm_default_34 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        getitem_202: "f32[48, 1536]" = split_with_sizes_default_34[0]
        getitem_203: "f32[48, 1536]" = split_with_sizes_default_34[1];  split_with_sizes_default_34 = None
        permute_142: "f32[1536, 576]" = self._frozen_param363

        # No stacktrace found for following nodes
        cat_default_33: "f32[576, 960]" = self._frozen_param510

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_349: "f32[48, 576]" = torch.ops.aten.reshape.default(view_342, [48, 576]);  view_342 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_344: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_203, [1, 48, 1536]);  getitem_203 = None

        # File: /workspace/work/model/deps/transformers/activations.py:103 in forward, code: return nn.functional.silu(input)
        neg_38: "f32[1, 48, 1536]" = torch.ops.aten.neg.default(view_344)
        exp_12: "f32[1, 48, 1536]" = torch.ops.aten.exp.default(neg_38);  neg_38 = None
        add_92: "f32[1, 48, 1536]" = torch.ops.aten.add.Tensor(exp_12, 1);  exp_12 = None
        div_12: "f32[1, 48, 1536]" = torch.ops.aten.div.Tensor(view_344, add_92);  view_344 = add_92 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_346: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_202, [1, 48, 1536]);  getitem_202 = None
        mul_119: "f32[1, 48, 1536]" = torch.ops.aten.mul.Tensor(div_12, view_346);  div_12 = view_346 = None
        view_347: "f32[48, 1536]" = torch.ops.aten.reshape.default(mul_119, [48, 1536]);  mul_119 = None

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_34: "f32[48, 576]" = torch.ops.aten.addmm.default(view_349, view_347, permute_142);  view_349 = view_347 = permute_142 = None
        view_351: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_34, [1, 48, 576]);  addmm_default_34 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_27: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_351, 2)
        mean_26: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_27, [-1], True);  pow_27 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_94: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_26, 1e-05);  mean_26 = None
        rsqrt_26: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_94);  add_94 = None
        mul_120: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_351, rsqrt_26);  rsqrt_26 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_121: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg118_1, mul_120);  arg118_1 = mul_120 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_352: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_121, [48, 576]);  mul_121 = None

        # No stacktrace found for following nodes
        mm_default_33: "f32[48, 960]" = torch.ops.aten.mm.default(view_352, cat_default_33);  view_352 = cat_default_33 = None
        split_with_sizes_default_33 = torch.ops.aten.split_with_sizes.default(mm_default_33, [192, 576, 192], 1);  mm_default_33 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_199: "f32[48, 192]" = split_with_sizes_default_33[0]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_200: "f32[48, 576]" = split_with_sizes_default_33[1]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_201: "f32[48, 192]" = split_with_sizes_default_33[2];  split_with_sizes_default_33 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_353: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(getitem_200, [1, 48, 576]);  getitem_200 = None
        view_354: "f32[1, 48, 9, 64]" = torch.ops.aten.reshape.default(view_353, [1, 48, -1, 64]);  view_353 = None
        permute_144: "f32[1, 9, 48, 64]" = torch.ops.aten.permute.default(view_354, [0, 2, 1, 3]);  view_354 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_122: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(permute_144, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_57: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_144, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_39: "f32[1, 9, 48, 32]" = torch.ops.aten.neg.default(slice_57);  slice_57 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_56: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_144, 3, 0, 32);  permute_144 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_27: "f32[1, 9, 48, 64]" = torch.ops.aten.cat.default([neg_39, slice_56], -1);  neg_39 = slice_56 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_123: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(cat_27, unsqueeze_13);  cat_27 = None
        add_95: "f32[1, 9, 48, 64]" = torch.ops.aten.add.Tensor(mul_122, mul_123);  mul_122 = mul_123 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_356: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_201, [1, 48, 192]);  getitem_201 = None
        view_357: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_356, [1, 48, -1, 64]);  view_356 = None
        permute_146: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_357, [0, 2, 1, 3]);  view_357 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_124: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(permute_146, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_59: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_146, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_40: "f32[1, 3, 48, 32]" = torch.ops.aten.neg.default(slice_59);  slice_59 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_58: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_146, 3, 0, 32);  permute_146 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_28: "f32[1, 3, 48, 64]" = torch.ops.aten.cat.default([neg_40, slice_58], -1);  neg_40 = slice_58 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_125: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(cat_28, unsqueeze_13);  cat_28 = None
        add_96: "f32[1, 3, 48, 64]" = torch.ops.aten.add.Tensor(mul_124, mul_125);  mul_124 = mul_125 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_66: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(add_96, 2);  add_96 = None
        expand_42: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_66, [1, 3, 3, 48, 64]);  unsqueeze_66 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_28: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_42, memory_format = torch.contiguous_format);  expand_42 = None
        view_361: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_28, [1, 9, 48, 64]);  clone_28 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_359: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_199, [1, 48, 192]);  getitem_199 = None
        view_360: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_359, [1, 48, -1, 64]);  view_359 = None
        permute_148: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_360, [0, 2, 1, 3]);  view_360 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_67: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(permute_148, 2);  permute_148 = None
        expand_43: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_67, [1, 3, 3, 48, 64]);  unsqueeze_67 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_29: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_43, memory_format = torch.contiguous_format);  expand_43 = None
        view_362: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_29, [1, 9, 48, 64]);  clone_29 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_13 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_95, view_361, view_362, expand_5, False, scale = 0.125);  add_95 = view_361 = view_362 = None
        getitem_52: "f32[1, 9, 48, 64]" = _scaled_dot_product_efficient_attention_13[0];  _scaled_dot_product_efficient_attention_13 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        permute_150: "f32[576, 576]" = self._frozen_param367

        # No stacktrace found for following nodes
        cat_default_32: "f32[576, 3072]" = self._frozen_param511

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_367: "f32[48, 576]" = torch.ops.aten.reshape.default(view_351, [48, 576]);  view_351 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_149: "f32[1, 48, 9, 64]" = torch.ops.aten.permute.default(getitem_52, [0, 2, 1, 3]);  getitem_52 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:269 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_364: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(permute_149, [1, 48, -1]);  permute_149 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        view_365: "f32[48, 576]" = torch.ops.aten.reshape.default(view_364, [48, 576]);  view_364 = None

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_33: "f32[48, 576]" = torch.ops.aten.addmm.default(view_367, view_365, permute_150);  view_367 = view_365 = permute_150 = None
        view_369: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_33, [1, 48, 576]);  addmm_default_33 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_28: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_369, 2)
        mean_27: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_28, [-1], True);  pow_28 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_98: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_27, 1e-05);  mean_27 = None
        rsqrt_27: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_98);  add_98 = None
        mul_126: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_369, rsqrt_27);  rsqrt_27 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_127: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg123_1, mul_126);  arg123_1 = mul_126 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_370: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_127, [48, 576]);  mul_127 = None

        # No stacktrace found for following nodes
        mm_default_32: "f32[48, 3072]" = torch.ops.aten.mm.default(view_370, cat_default_32);  view_370 = cat_default_32 = None
        split_with_sizes_default_32 = torch.ops.aten.split_with_sizes.default(mm_default_32, [1536, 1536], 1);  mm_default_32 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        getitem_197: "f32[48, 1536]" = split_with_sizes_default_32[0]
        getitem_198: "f32[48, 1536]" = split_with_sizes_default_32[1];  split_with_sizes_default_32 = None
        permute_153: "f32[1536, 576]" = self._frozen_param370

        # No stacktrace found for following nodes
        cat_default_31: "f32[576, 960]" = self._frozen_param512

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_376: "f32[48, 576]" = torch.ops.aten.reshape.default(view_369, [48, 576]);  view_369 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_371: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_198, [1, 48, 1536]);  getitem_198 = None

        # File: /workspace/work/model/deps/transformers/activations.py:103 in forward, code: return nn.functional.silu(input)
        neg_41: "f32[1, 48, 1536]" = torch.ops.aten.neg.default(view_371)
        exp_13: "f32[1, 48, 1536]" = torch.ops.aten.exp.default(neg_41);  neg_41 = None
        add_99: "f32[1, 48, 1536]" = torch.ops.aten.add.Tensor(exp_13, 1);  exp_13 = None
        div_13: "f32[1, 48, 1536]" = torch.ops.aten.div.Tensor(view_371, add_99);  view_371 = add_99 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_373: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_197, [1, 48, 1536]);  getitem_197 = None
        mul_128: "f32[1, 48, 1536]" = torch.ops.aten.mul.Tensor(div_13, view_373);  div_13 = view_373 = None
        view_374: "f32[48, 1536]" = torch.ops.aten.reshape.default(mul_128, [48, 1536]);  mul_128 = None

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_32: "f32[48, 576]" = torch.ops.aten.addmm.default(view_376, view_374, permute_153);  view_376 = view_374 = permute_153 = None
        view_378: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_32, [1, 48, 576]);  addmm_default_32 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_29: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_378, 2)
        mean_28: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_29, [-1], True);  pow_29 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_101: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_28, 1e-05);  mean_28 = None
        rsqrt_28: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_101);  add_101 = None
        mul_129: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_378, rsqrt_28);  rsqrt_28 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_130: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg127_1, mul_129);  arg127_1 = mul_129 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_379: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_130, [48, 576]);  mul_130 = None

        # No stacktrace found for following nodes
        mm_default_31: "f32[48, 960]" = torch.ops.aten.mm.default(view_379, cat_default_31);  view_379 = cat_default_31 = None
        split_with_sizes_default_31 = torch.ops.aten.split_with_sizes.default(mm_default_31, [192, 576, 192], 1);  mm_default_31 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_194: "f32[48, 192]" = split_with_sizes_default_31[0]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_195: "f32[48, 576]" = split_with_sizes_default_31[1]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_196: "f32[48, 192]" = split_with_sizes_default_31[2];  split_with_sizes_default_31 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_380: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(getitem_195, [1, 48, 576]);  getitem_195 = None
        view_381: "f32[1, 48, 9, 64]" = torch.ops.aten.reshape.default(view_380, [1, 48, -1, 64]);  view_380 = None
        permute_155: "f32[1, 9, 48, 64]" = torch.ops.aten.permute.default(view_381, [0, 2, 1, 3]);  view_381 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_131: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(permute_155, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_61: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_155, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_42: "f32[1, 9, 48, 32]" = torch.ops.aten.neg.default(slice_61);  slice_61 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_60: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_155, 3, 0, 32);  permute_155 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_29: "f32[1, 9, 48, 64]" = torch.ops.aten.cat.default([neg_42, slice_60], -1);  neg_42 = slice_60 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_132: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(cat_29, unsqueeze_13);  cat_29 = None
        add_102: "f32[1, 9, 48, 64]" = torch.ops.aten.add.Tensor(mul_131, mul_132);  mul_131 = mul_132 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_383: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_196, [1, 48, 192]);  getitem_196 = None
        view_384: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_383, [1, 48, -1, 64]);  view_383 = None
        permute_157: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_384, [0, 2, 1, 3]);  view_384 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_133: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(permute_157, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_63: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_157, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_43: "f32[1, 3, 48, 32]" = torch.ops.aten.neg.default(slice_63);  slice_63 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_62: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_157, 3, 0, 32);  permute_157 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_30: "f32[1, 3, 48, 64]" = torch.ops.aten.cat.default([neg_43, slice_62], -1);  neg_43 = slice_62 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_134: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(cat_30, unsqueeze_13);  cat_30 = None
        add_103: "f32[1, 3, 48, 64]" = torch.ops.aten.add.Tensor(mul_133, mul_134);  mul_133 = mul_134 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_70: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(add_103, 2);  add_103 = None
        expand_45: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_70, [1, 3, 3, 48, 64]);  unsqueeze_70 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_30: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_45, memory_format = torch.contiguous_format);  expand_45 = None
        view_388: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_30, [1, 9, 48, 64]);  clone_30 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_386: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_194, [1, 48, 192]);  getitem_194 = None
        view_387: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_386, [1, 48, -1, 64]);  view_386 = None
        permute_159: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_387, [0, 2, 1, 3]);  view_387 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_71: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(permute_159, 2);  permute_159 = None
        expand_46: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_71, [1, 3, 3, 48, 64]);  unsqueeze_71 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_31: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_46, memory_format = torch.contiguous_format);  expand_46 = None
        view_389: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_31, [1, 9, 48, 64]);  clone_31 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_14 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_102, view_388, view_389, expand_5, False, scale = 0.125);  add_102 = view_388 = view_389 = None
        getitem_56: "f32[1, 9, 48, 64]" = _scaled_dot_product_efficient_attention_14[0];  _scaled_dot_product_efficient_attention_14 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        permute_161: "f32[576, 576]" = self._frozen_param374

        # No stacktrace found for following nodes
        cat_default_30: "f32[576, 3072]" = self._frozen_param513

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_394: "f32[48, 576]" = torch.ops.aten.reshape.default(view_378, [48, 576]);  view_378 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_160: "f32[1, 48, 9, 64]" = torch.ops.aten.permute.default(getitem_56, [0, 2, 1, 3]);  getitem_56 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:269 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_391: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(permute_160, [1, 48, -1]);  permute_160 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        view_392: "f32[48, 576]" = torch.ops.aten.reshape.default(view_391, [48, 576]);  view_391 = None

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_31: "f32[48, 576]" = torch.ops.aten.addmm.default(view_394, view_392, permute_161);  view_394 = view_392 = permute_161 = None
        view_396: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_31, [1, 48, 576]);  addmm_default_31 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_30: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_396, 2)
        mean_29: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_30, [-1], True);  pow_30 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_105: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_29, 1e-05);  mean_29 = None
        rsqrt_29: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_105);  add_105 = None
        mul_135: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_396, rsqrt_29);  rsqrt_29 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_136: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg132_1, mul_135);  arg132_1 = mul_135 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_397: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_136, [48, 576]);  mul_136 = None

        # No stacktrace found for following nodes
        mm_default_30: "f32[48, 3072]" = torch.ops.aten.mm.default(view_397, cat_default_30);  view_397 = cat_default_30 = None
        split_with_sizes_default_30 = torch.ops.aten.split_with_sizes.default(mm_default_30, [1536, 1536], 1);  mm_default_30 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        getitem_192: "f32[48, 1536]" = split_with_sizes_default_30[0]
        getitem_193: "f32[48, 1536]" = split_with_sizes_default_30[1];  split_with_sizes_default_30 = None
        permute_164: "f32[1536, 576]" = self._frozen_param377

        # No stacktrace found for following nodes
        cat_default_29: "f32[576, 960]" = self._frozen_param514

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_403: "f32[48, 576]" = torch.ops.aten.reshape.default(view_396, [48, 576]);  view_396 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_398: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_193, [1, 48, 1536]);  getitem_193 = None

        # File: /workspace/work/model/deps/transformers/activations.py:103 in forward, code: return nn.functional.silu(input)
        neg_44: "f32[1, 48, 1536]" = torch.ops.aten.neg.default(view_398)
        exp_14: "f32[1, 48, 1536]" = torch.ops.aten.exp.default(neg_44);  neg_44 = None
        add_106: "f32[1, 48, 1536]" = torch.ops.aten.add.Tensor(exp_14, 1);  exp_14 = None
        div_14: "f32[1, 48, 1536]" = torch.ops.aten.div.Tensor(view_398, add_106);  view_398 = add_106 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_400: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_192, [1, 48, 1536]);  getitem_192 = None
        mul_137: "f32[1, 48, 1536]" = torch.ops.aten.mul.Tensor(div_14, view_400);  div_14 = view_400 = None
        view_401: "f32[48, 1536]" = torch.ops.aten.reshape.default(mul_137, [48, 1536]);  mul_137 = None

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_30: "f32[48, 576]" = torch.ops.aten.addmm.default(view_403, view_401, permute_164);  view_403 = view_401 = permute_164 = None
        view_405: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_30, [1, 48, 576]);  addmm_default_30 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_31: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_405, 2)
        mean_30: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_31, [-1], True);  pow_31 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_108: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_30, 1e-05);  mean_30 = None
        rsqrt_30: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_108);  add_108 = None
        mul_138: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_405, rsqrt_30);  rsqrt_30 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_139: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg136_1, mul_138);  arg136_1 = mul_138 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_406: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_139, [48, 576]);  mul_139 = None

        # No stacktrace found for following nodes
        mm_default_29: "f32[48, 960]" = torch.ops.aten.mm.default(view_406, cat_default_29);  view_406 = cat_default_29 = None
        split_with_sizes_default_29 = torch.ops.aten.split_with_sizes.default(mm_default_29, [192, 576, 192], 1);  mm_default_29 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_189: "f32[48, 192]" = split_with_sizes_default_29[0]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_190: "f32[48, 576]" = split_with_sizes_default_29[1]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_191: "f32[48, 192]" = split_with_sizes_default_29[2];  split_with_sizes_default_29 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_407: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(getitem_190, [1, 48, 576]);  getitem_190 = None
        view_408: "f32[1, 48, 9, 64]" = torch.ops.aten.reshape.default(view_407, [1, 48, -1, 64]);  view_407 = None
        permute_166: "f32[1, 9, 48, 64]" = torch.ops.aten.permute.default(view_408, [0, 2, 1, 3]);  view_408 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_140: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(permute_166, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_65: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_166, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_45: "f32[1, 9, 48, 32]" = torch.ops.aten.neg.default(slice_65);  slice_65 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_64: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_166, 3, 0, 32);  permute_166 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_31: "f32[1, 9, 48, 64]" = torch.ops.aten.cat.default([neg_45, slice_64], -1);  neg_45 = slice_64 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_141: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(cat_31, unsqueeze_13);  cat_31 = None
        add_109: "f32[1, 9, 48, 64]" = torch.ops.aten.add.Tensor(mul_140, mul_141);  mul_140 = mul_141 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_410: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_191, [1, 48, 192]);  getitem_191 = None
        view_411: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_410, [1, 48, -1, 64]);  view_410 = None
        permute_168: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_411, [0, 2, 1, 3]);  view_411 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_142: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(permute_168, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_67: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_168, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_46: "f32[1, 3, 48, 32]" = torch.ops.aten.neg.default(slice_67);  slice_67 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_66: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_168, 3, 0, 32);  permute_168 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_32: "f32[1, 3, 48, 64]" = torch.ops.aten.cat.default([neg_46, slice_66], -1);  neg_46 = slice_66 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_143: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(cat_32, unsqueeze_13);  cat_32 = None
        add_110: "f32[1, 3, 48, 64]" = torch.ops.aten.add.Tensor(mul_142, mul_143);  mul_142 = mul_143 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_74: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(add_110, 2);  add_110 = None
        expand_48: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_74, [1, 3, 3, 48, 64]);  unsqueeze_74 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_32: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_48, memory_format = torch.contiguous_format);  expand_48 = None
        view_415: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_32, [1, 9, 48, 64]);  clone_32 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_413: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_189, [1, 48, 192]);  getitem_189 = None
        view_414: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_413, [1, 48, -1, 64]);  view_413 = None
        permute_170: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_414, [0, 2, 1, 3]);  view_414 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_75: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(permute_170, 2);  permute_170 = None
        expand_49: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_75, [1, 3, 3, 48, 64]);  unsqueeze_75 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_33: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_49, memory_format = torch.contiguous_format);  expand_49 = None
        view_416: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_33, [1, 9, 48, 64]);  clone_33 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_15 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_109, view_415, view_416, expand_5, False, scale = 0.125);  add_109 = view_415 = view_416 = None
        getitem_60: "f32[1, 9, 48, 64]" = _scaled_dot_product_efficient_attention_15[0];  _scaled_dot_product_efficient_attention_15 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        permute_172: "f32[576, 576]" = self._frozen_param381

        # No stacktrace found for following nodes
        cat_default_28: "f32[576, 3072]" = self._frozen_param515

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_421: "f32[48, 576]" = torch.ops.aten.reshape.default(view_405, [48, 576]);  view_405 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_171: "f32[1, 48, 9, 64]" = torch.ops.aten.permute.default(getitem_60, [0, 2, 1, 3]);  getitem_60 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:269 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_418: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(permute_171, [1, 48, -1]);  permute_171 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        view_419: "f32[48, 576]" = torch.ops.aten.reshape.default(view_418, [48, 576]);  view_418 = None

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_29: "f32[48, 576]" = torch.ops.aten.addmm.default(view_421, view_419, permute_172);  view_421 = view_419 = permute_172 = None
        view_423: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_29, [1, 48, 576]);  addmm_default_29 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_32: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_423, 2)
        mean_31: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_32, [-1], True);  pow_32 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_112: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_31, 1e-05);  mean_31 = None
        rsqrt_31: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_112);  add_112 = None
        mul_144: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_423, rsqrt_31);  rsqrt_31 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_145: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg141_1, mul_144);  arg141_1 = mul_144 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_424: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_145, [48, 576]);  mul_145 = None

        # No stacktrace found for following nodes
        mm_default_28: "f32[48, 3072]" = torch.ops.aten.mm.default(view_424, cat_default_28);  view_424 = cat_default_28 = None
        split_with_sizes_default_28 = torch.ops.aten.split_with_sizes.default(mm_default_28, [1536, 1536], 1);  mm_default_28 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        getitem_187: "f32[48, 1536]" = split_with_sizes_default_28[0]
        getitem_188: "f32[48, 1536]" = split_with_sizes_default_28[1];  split_with_sizes_default_28 = None
        permute_175: "f32[1536, 576]" = self._frozen_param384

        # No stacktrace found for following nodes
        cat_default_27: "f32[576, 960]" = self._frozen_param516

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_430: "f32[48, 576]" = torch.ops.aten.reshape.default(view_423, [48, 576]);  view_423 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_425: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_188, [1, 48, 1536]);  getitem_188 = None

        # File: /workspace/work/model/deps/transformers/activations.py:103 in forward, code: return nn.functional.silu(input)
        neg_47: "f32[1, 48, 1536]" = torch.ops.aten.neg.default(view_425)
        exp_15: "f32[1, 48, 1536]" = torch.ops.aten.exp.default(neg_47);  neg_47 = None
        add_113: "f32[1, 48, 1536]" = torch.ops.aten.add.Tensor(exp_15, 1);  exp_15 = None
        div_15: "f32[1, 48, 1536]" = torch.ops.aten.div.Tensor(view_425, add_113);  view_425 = add_113 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_427: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_187, [1, 48, 1536]);  getitem_187 = None
        mul_146: "f32[1, 48, 1536]" = torch.ops.aten.mul.Tensor(div_15, view_427);  div_15 = view_427 = None
        view_428: "f32[48, 1536]" = torch.ops.aten.reshape.default(mul_146, [48, 1536]);  mul_146 = None

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_28: "f32[48, 576]" = torch.ops.aten.addmm.default(view_430, view_428, permute_175);  view_430 = view_428 = permute_175 = None
        view_432: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_28, [1, 48, 576]);  addmm_default_28 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_33: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_432, 2)
        mean_32: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_33, [-1], True);  pow_33 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_115: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_32, 1e-05);  mean_32 = None
        rsqrt_32: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_115);  add_115 = None
        mul_147: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_432, rsqrt_32);  rsqrt_32 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_148: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg145_1, mul_147);  arg145_1 = mul_147 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_433: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_148, [48, 576]);  mul_148 = None

        # No stacktrace found for following nodes
        mm_default_27: "f32[48, 960]" = torch.ops.aten.mm.default(view_433, cat_default_27);  view_433 = cat_default_27 = None
        split_with_sizes_default_27 = torch.ops.aten.split_with_sizes.default(mm_default_27, [192, 576, 192], 1);  mm_default_27 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_184: "f32[48, 192]" = split_with_sizes_default_27[0]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_185: "f32[48, 576]" = split_with_sizes_default_27[1]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_186: "f32[48, 192]" = split_with_sizes_default_27[2];  split_with_sizes_default_27 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_434: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(getitem_185, [1, 48, 576]);  getitem_185 = None
        view_435: "f32[1, 48, 9, 64]" = torch.ops.aten.reshape.default(view_434, [1, 48, -1, 64]);  view_434 = None
        permute_177: "f32[1, 9, 48, 64]" = torch.ops.aten.permute.default(view_435, [0, 2, 1, 3]);  view_435 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_149: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(permute_177, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_69: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_177, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_48: "f32[1, 9, 48, 32]" = torch.ops.aten.neg.default(slice_69);  slice_69 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_68: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_177, 3, 0, 32);  permute_177 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_33: "f32[1, 9, 48, 64]" = torch.ops.aten.cat.default([neg_48, slice_68], -1);  neg_48 = slice_68 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_150: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(cat_33, unsqueeze_13);  cat_33 = None
        add_116: "f32[1, 9, 48, 64]" = torch.ops.aten.add.Tensor(mul_149, mul_150);  mul_149 = mul_150 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_437: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_186, [1, 48, 192]);  getitem_186 = None
        view_438: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_437, [1, 48, -1, 64]);  view_437 = None
        permute_179: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_438, [0, 2, 1, 3]);  view_438 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_151: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(permute_179, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_71: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_179, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_49: "f32[1, 3, 48, 32]" = torch.ops.aten.neg.default(slice_71);  slice_71 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_70: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_179, 3, 0, 32);  permute_179 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_34: "f32[1, 3, 48, 64]" = torch.ops.aten.cat.default([neg_49, slice_70], -1);  neg_49 = slice_70 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_152: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(cat_34, unsqueeze_13);  cat_34 = None
        add_117: "f32[1, 3, 48, 64]" = torch.ops.aten.add.Tensor(mul_151, mul_152);  mul_151 = mul_152 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_78: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(add_117, 2);  add_117 = None
        expand_51: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_78, [1, 3, 3, 48, 64]);  unsqueeze_78 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_34: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_51, memory_format = torch.contiguous_format);  expand_51 = None
        view_442: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_34, [1, 9, 48, 64]);  clone_34 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_440: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_184, [1, 48, 192]);  getitem_184 = None
        view_441: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_440, [1, 48, -1, 64]);  view_440 = None
        permute_181: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_441, [0, 2, 1, 3]);  view_441 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_79: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(permute_181, 2);  permute_181 = None
        expand_52: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_79, [1, 3, 3, 48, 64]);  unsqueeze_79 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_35: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_52, memory_format = torch.contiguous_format);  expand_52 = None
        view_443: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_35, [1, 9, 48, 64]);  clone_35 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_16 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_116, view_442, view_443, expand_5, False, scale = 0.125);  add_116 = view_442 = view_443 = None
        getitem_64: "f32[1, 9, 48, 64]" = _scaled_dot_product_efficient_attention_16[0];  _scaled_dot_product_efficient_attention_16 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        permute_183: "f32[576, 576]" = self._frozen_param388

        # No stacktrace found for following nodes
        cat_default_26: "f32[576, 3072]" = self._frozen_param517

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_448: "f32[48, 576]" = torch.ops.aten.reshape.default(view_432, [48, 576]);  view_432 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_182: "f32[1, 48, 9, 64]" = torch.ops.aten.permute.default(getitem_64, [0, 2, 1, 3]);  getitem_64 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:269 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_445: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(permute_182, [1, 48, -1]);  permute_182 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        view_446: "f32[48, 576]" = torch.ops.aten.reshape.default(view_445, [48, 576]);  view_445 = None

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_27: "f32[48, 576]" = torch.ops.aten.addmm.default(view_448, view_446, permute_183);  view_448 = view_446 = permute_183 = None
        view_450: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_27, [1, 48, 576]);  addmm_default_27 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_34: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_450, 2)
        mean_33: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_34, [-1], True);  pow_34 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_119: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_33, 1e-05);  mean_33 = None
        rsqrt_33: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_119);  add_119 = None
        mul_153: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_450, rsqrt_33);  rsqrt_33 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_154: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg150_1, mul_153);  arg150_1 = mul_153 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_451: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_154, [48, 576]);  mul_154 = None

        # No stacktrace found for following nodes
        mm_default_26: "f32[48, 3072]" = torch.ops.aten.mm.default(view_451, cat_default_26);  view_451 = cat_default_26 = None
        split_with_sizes_default_26 = torch.ops.aten.split_with_sizes.default(mm_default_26, [1536, 1536], 1);  mm_default_26 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        getitem_182: "f32[48, 1536]" = split_with_sizes_default_26[0]
        getitem_183: "f32[48, 1536]" = split_with_sizes_default_26[1];  split_with_sizes_default_26 = None
        permute_186: "f32[1536, 576]" = self._frozen_param391

        # No stacktrace found for following nodes
        cat_default_25: "f32[576, 960]" = self._frozen_param518

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_457: "f32[48, 576]" = torch.ops.aten.reshape.default(view_450, [48, 576]);  view_450 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_452: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_183, [1, 48, 1536]);  getitem_183 = None

        # File: /workspace/work/model/deps/transformers/activations.py:103 in forward, code: return nn.functional.silu(input)
        neg_50: "f32[1, 48, 1536]" = torch.ops.aten.neg.default(view_452)
        exp_16: "f32[1, 48, 1536]" = torch.ops.aten.exp.default(neg_50);  neg_50 = None
        add_120: "f32[1, 48, 1536]" = torch.ops.aten.add.Tensor(exp_16, 1);  exp_16 = None
        div_16: "f32[1, 48, 1536]" = torch.ops.aten.div.Tensor(view_452, add_120);  view_452 = add_120 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_454: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_182, [1, 48, 1536]);  getitem_182 = None
        mul_155: "f32[1, 48, 1536]" = torch.ops.aten.mul.Tensor(div_16, view_454);  div_16 = view_454 = None
        view_455: "f32[48, 1536]" = torch.ops.aten.reshape.default(mul_155, [48, 1536]);  mul_155 = None

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_26: "f32[48, 576]" = torch.ops.aten.addmm.default(view_457, view_455, permute_186);  view_457 = view_455 = permute_186 = None
        view_459: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_26, [1, 48, 576]);  addmm_default_26 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_35: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_459, 2)
        mean_34: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_35, [-1], True);  pow_35 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_122: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_34, 1e-05);  mean_34 = None
        rsqrt_34: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_122);  add_122 = None
        mul_156: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_459, rsqrt_34);  rsqrt_34 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_157: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg154_1, mul_156);  arg154_1 = mul_156 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_460: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_157, [48, 576]);  mul_157 = None

        # No stacktrace found for following nodes
        mm_default_25: "f32[48, 960]" = torch.ops.aten.mm.default(view_460, cat_default_25);  view_460 = cat_default_25 = None
        split_with_sizes_default_25 = torch.ops.aten.split_with_sizes.default(mm_default_25, [192, 576, 192], 1);  mm_default_25 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_179: "f32[48, 192]" = split_with_sizes_default_25[0]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_180: "f32[48, 576]" = split_with_sizes_default_25[1]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_181: "f32[48, 192]" = split_with_sizes_default_25[2];  split_with_sizes_default_25 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_461: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(getitem_180, [1, 48, 576]);  getitem_180 = None
        view_462: "f32[1, 48, 9, 64]" = torch.ops.aten.reshape.default(view_461, [1, 48, -1, 64]);  view_461 = None
        permute_188: "f32[1, 9, 48, 64]" = torch.ops.aten.permute.default(view_462, [0, 2, 1, 3]);  view_462 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_158: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(permute_188, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_73: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_188, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_51: "f32[1, 9, 48, 32]" = torch.ops.aten.neg.default(slice_73);  slice_73 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_72: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_188, 3, 0, 32);  permute_188 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_35: "f32[1, 9, 48, 64]" = torch.ops.aten.cat.default([neg_51, slice_72], -1);  neg_51 = slice_72 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_159: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(cat_35, unsqueeze_13);  cat_35 = None
        add_123: "f32[1, 9, 48, 64]" = torch.ops.aten.add.Tensor(mul_158, mul_159);  mul_158 = mul_159 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_464: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_181, [1, 48, 192]);  getitem_181 = None
        view_465: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_464, [1, 48, -1, 64]);  view_464 = None
        permute_190: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_465, [0, 2, 1, 3]);  view_465 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_160: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(permute_190, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_75: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_190, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_52: "f32[1, 3, 48, 32]" = torch.ops.aten.neg.default(slice_75);  slice_75 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_74: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_190, 3, 0, 32);  permute_190 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_36: "f32[1, 3, 48, 64]" = torch.ops.aten.cat.default([neg_52, slice_74], -1);  neg_52 = slice_74 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_161: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(cat_36, unsqueeze_13);  cat_36 = None
        add_124: "f32[1, 3, 48, 64]" = torch.ops.aten.add.Tensor(mul_160, mul_161);  mul_160 = mul_161 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_82: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(add_124, 2);  add_124 = None
        expand_54: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_82, [1, 3, 3, 48, 64]);  unsqueeze_82 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_36: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_54, memory_format = torch.contiguous_format);  expand_54 = None
        view_469: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_36, [1, 9, 48, 64]);  clone_36 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_467: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_179, [1, 48, 192]);  getitem_179 = None
        view_468: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_467, [1, 48, -1, 64]);  view_467 = None
        permute_192: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_468, [0, 2, 1, 3]);  view_468 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_83: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(permute_192, 2);  permute_192 = None
        expand_55: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_83, [1, 3, 3, 48, 64]);  unsqueeze_83 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_37: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_55, memory_format = torch.contiguous_format);  expand_55 = None
        view_470: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_37, [1, 9, 48, 64]);  clone_37 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_17 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_123, view_469, view_470, expand_5, False, scale = 0.125);  add_123 = view_469 = view_470 = None
        getitem_68: "f32[1, 9, 48, 64]" = _scaled_dot_product_efficient_attention_17[0];  _scaled_dot_product_efficient_attention_17 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        permute_194: "f32[576, 576]" = self._frozen_param395

        # No stacktrace found for following nodes
        cat_default_24: "f32[576, 3072]" = self._frozen_param519

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_475: "f32[48, 576]" = torch.ops.aten.reshape.default(view_459, [48, 576]);  view_459 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_193: "f32[1, 48, 9, 64]" = torch.ops.aten.permute.default(getitem_68, [0, 2, 1, 3]);  getitem_68 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:269 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_472: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(permute_193, [1, 48, -1]);  permute_193 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        view_473: "f32[48, 576]" = torch.ops.aten.reshape.default(view_472, [48, 576]);  view_472 = None

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_25: "f32[48, 576]" = torch.ops.aten.addmm.default(view_475, view_473, permute_194);  view_475 = view_473 = permute_194 = None
        view_477: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_25, [1, 48, 576]);  addmm_default_25 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_36: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_477, 2)
        mean_35: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_36, [-1], True);  pow_36 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_126: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_35, 1e-05);  mean_35 = None
        rsqrt_35: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_126);  add_126 = None
        mul_162: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_477, rsqrt_35);  rsqrt_35 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_163: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg159_1, mul_162);  arg159_1 = mul_162 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_478: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_163, [48, 576]);  mul_163 = None

        # No stacktrace found for following nodes
        mm_default_24: "f32[48, 3072]" = torch.ops.aten.mm.default(view_478, cat_default_24);  view_478 = cat_default_24 = None
        split_with_sizes_default_24 = torch.ops.aten.split_with_sizes.default(mm_default_24, [1536, 1536], 1);  mm_default_24 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        getitem_177: "f32[48, 1536]" = split_with_sizes_default_24[0]
        getitem_178: "f32[48, 1536]" = split_with_sizes_default_24[1];  split_with_sizes_default_24 = None
        permute_197: "f32[1536, 576]" = self._frozen_param398

        # No stacktrace found for following nodes
        cat_default_23: "f32[576, 960]" = self._frozen_param520

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_484: "f32[48, 576]" = torch.ops.aten.reshape.default(view_477, [48, 576]);  view_477 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_479: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_178, [1, 48, 1536]);  getitem_178 = None

        # File: /workspace/work/model/deps/transformers/activations.py:103 in forward, code: return nn.functional.silu(input)
        neg_53: "f32[1, 48, 1536]" = torch.ops.aten.neg.default(view_479)
        exp_17: "f32[1, 48, 1536]" = torch.ops.aten.exp.default(neg_53);  neg_53 = None
        add_127: "f32[1, 48, 1536]" = torch.ops.aten.add.Tensor(exp_17, 1);  exp_17 = None
        div_17: "f32[1, 48, 1536]" = torch.ops.aten.div.Tensor(view_479, add_127);  view_479 = add_127 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_481: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_177, [1, 48, 1536]);  getitem_177 = None
        mul_164: "f32[1, 48, 1536]" = torch.ops.aten.mul.Tensor(div_17, view_481);  div_17 = view_481 = None
        view_482: "f32[48, 1536]" = torch.ops.aten.reshape.default(mul_164, [48, 1536]);  mul_164 = None

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_24: "f32[48, 576]" = torch.ops.aten.addmm.default(view_484, view_482, permute_197);  view_484 = view_482 = permute_197 = None
        view_486: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_24, [1, 48, 576]);  addmm_default_24 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_37: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_486, 2)
        mean_36: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_37, [-1], True);  pow_37 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_129: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_36, 1e-05);  mean_36 = None
        rsqrt_36: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_129);  add_129 = None
        mul_165: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_486, rsqrt_36);  rsqrt_36 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_166: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg163_1, mul_165);  arg163_1 = mul_165 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_487: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_166, [48, 576]);  mul_166 = None

        # No stacktrace found for following nodes
        mm_default_23: "f32[48, 960]" = torch.ops.aten.mm.default(view_487, cat_default_23);  view_487 = cat_default_23 = None
        split_with_sizes_default_23 = torch.ops.aten.split_with_sizes.default(mm_default_23, [192, 576, 192], 1);  mm_default_23 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_174: "f32[48, 192]" = split_with_sizes_default_23[0]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_175: "f32[48, 576]" = split_with_sizes_default_23[1]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_176: "f32[48, 192]" = split_with_sizes_default_23[2];  split_with_sizes_default_23 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_488: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(getitem_175, [1, 48, 576]);  getitem_175 = None
        view_489: "f32[1, 48, 9, 64]" = torch.ops.aten.reshape.default(view_488, [1, 48, -1, 64]);  view_488 = None
        permute_199: "f32[1, 9, 48, 64]" = torch.ops.aten.permute.default(view_489, [0, 2, 1, 3]);  view_489 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_167: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(permute_199, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_77: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_199, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_54: "f32[1, 9, 48, 32]" = torch.ops.aten.neg.default(slice_77);  slice_77 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_76: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_199, 3, 0, 32);  permute_199 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_37: "f32[1, 9, 48, 64]" = torch.ops.aten.cat.default([neg_54, slice_76], -1);  neg_54 = slice_76 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_168: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(cat_37, unsqueeze_13);  cat_37 = None
        add_130: "f32[1, 9, 48, 64]" = torch.ops.aten.add.Tensor(mul_167, mul_168);  mul_167 = mul_168 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_491: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_176, [1, 48, 192]);  getitem_176 = None
        view_492: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_491, [1, 48, -1, 64]);  view_491 = None
        permute_201: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_492, [0, 2, 1, 3]);  view_492 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_169: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(permute_201, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_79: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_201, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_55: "f32[1, 3, 48, 32]" = torch.ops.aten.neg.default(slice_79);  slice_79 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_78: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_201, 3, 0, 32);  permute_201 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_38: "f32[1, 3, 48, 64]" = torch.ops.aten.cat.default([neg_55, slice_78], -1);  neg_55 = slice_78 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_170: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(cat_38, unsqueeze_13);  cat_38 = None
        add_131: "f32[1, 3, 48, 64]" = torch.ops.aten.add.Tensor(mul_169, mul_170);  mul_169 = mul_170 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_86: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(add_131, 2);  add_131 = None
        expand_57: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_86, [1, 3, 3, 48, 64]);  unsqueeze_86 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_38: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_57, memory_format = torch.contiguous_format);  expand_57 = None
        view_496: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_38, [1, 9, 48, 64]);  clone_38 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_494: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_174, [1, 48, 192]);  getitem_174 = None
        view_495: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_494, [1, 48, -1, 64]);  view_494 = None
        permute_203: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_495, [0, 2, 1, 3]);  view_495 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_87: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(permute_203, 2);  permute_203 = None
        expand_58: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_87, [1, 3, 3, 48, 64]);  unsqueeze_87 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_39: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_58, memory_format = torch.contiguous_format);  expand_58 = None
        view_497: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_39, [1, 9, 48, 64]);  clone_39 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_18 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_130, view_496, view_497, expand_5, False, scale = 0.125);  add_130 = view_496 = view_497 = None
        getitem_72: "f32[1, 9, 48, 64]" = _scaled_dot_product_efficient_attention_18[0];  _scaled_dot_product_efficient_attention_18 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        permute_205: "f32[576, 576]" = self._frozen_param402

        # No stacktrace found for following nodes
        cat_default_22: "f32[576, 3072]" = self._frozen_param521

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_502: "f32[48, 576]" = torch.ops.aten.reshape.default(view_486, [48, 576]);  view_486 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_204: "f32[1, 48, 9, 64]" = torch.ops.aten.permute.default(getitem_72, [0, 2, 1, 3]);  getitem_72 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:269 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_499: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(permute_204, [1, 48, -1]);  permute_204 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        view_500: "f32[48, 576]" = torch.ops.aten.reshape.default(view_499, [48, 576]);  view_499 = None

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_23: "f32[48, 576]" = torch.ops.aten.addmm.default(view_502, view_500, permute_205);  view_502 = view_500 = permute_205 = None
        view_504: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_23, [1, 48, 576]);  addmm_default_23 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_38: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_504, 2)
        mean_37: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_38, [-1], True);  pow_38 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_133: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_37, 1e-05);  mean_37 = None
        rsqrt_37: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_133);  add_133 = None
        mul_171: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_504, rsqrt_37);  rsqrt_37 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_172: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg168_1, mul_171);  arg168_1 = mul_171 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_505: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_172, [48, 576]);  mul_172 = None

        # No stacktrace found for following nodes
        mm_default_22: "f32[48, 3072]" = torch.ops.aten.mm.default(view_505, cat_default_22);  view_505 = cat_default_22 = None
        split_with_sizes_default_22 = torch.ops.aten.split_with_sizes.default(mm_default_22, [1536, 1536], 1);  mm_default_22 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        getitem_172: "f32[48, 1536]" = split_with_sizes_default_22[0]
        getitem_173: "f32[48, 1536]" = split_with_sizes_default_22[1];  split_with_sizes_default_22 = None
        permute_208: "f32[1536, 576]" = self._frozen_param405

        # No stacktrace found for following nodes
        cat_default_21: "f32[576, 960]" = self._frozen_param522

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_511: "f32[48, 576]" = torch.ops.aten.reshape.default(view_504, [48, 576]);  view_504 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_506: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_173, [1, 48, 1536]);  getitem_173 = None

        # File: /workspace/work/model/deps/transformers/activations.py:103 in forward, code: return nn.functional.silu(input)
        neg_56: "f32[1, 48, 1536]" = torch.ops.aten.neg.default(view_506)
        exp_18: "f32[1, 48, 1536]" = torch.ops.aten.exp.default(neg_56);  neg_56 = None
        add_134: "f32[1, 48, 1536]" = torch.ops.aten.add.Tensor(exp_18, 1);  exp_18 = None
        div_18: "f32[1, 48, 1536]" = torch.ops.aten.div.Tensor(view_506, add_134);  view_506 = add_134 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_508: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_172, [1, 48, 1536]);  getitem_172 = None
        mul_173: "f32[1, 48, 1536]" = torch.ops.aten.mul.Tensor(div_18, view_508);  div_18 = view_508 = None
        view_509: "f32[48, 1536]" = torch.ops.aten.reshape.default(mul_173, [48, 1536]);  mul_173 = None

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_22: "f32[48, 576]" = torch.ops.aten.addmm.default(view_511, view_509, permute_208);  view_511 = view_509 = permute_208 = None
        view_513: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_22, [1, 48, 576]);  addmm_default_22 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_39: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_513, 2)
        mean_38: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_39, [-1], True);  pow_39 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_136: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_38, 1e-05);  mean_38 = None
        rsqrt_38: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_136);  add_136 = None
        mul_174: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_513, rsqrt_38);  rsqrt_38 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_175: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg172_1, mul_174);  arg172_1 = mul_174 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_514: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_175, [48, 576]);  mul_175 = None

        # No stacktrace found for following nodes
        mm_default_21: "f32[48, 960]" = torch.ops.aten.mm.default(view_514, cat_default_21);  view_514 = cat_default_21 = None
        split_with_sizes_default_21 = torch.ops.aten.split_with_sizes.default(mm_default_21, [192, 576, 192], 1);  mm_default_21 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_169: "f32[48, 192]" = split_with_sizes_default_21[0]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_170: "f32[48, 576]" = split_with_sizes_default_21[1]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_171: "f32[48, 192]" = split_with_sizes_default_21[2];  split_with_sizes_default_21 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_515: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(getitem_170, [1, 48, 576]);  getitem_170 = None
        view_516: "f32[1, 48, 9, 64]" = torch.ops.aten.reshape.default(view_515, [1, 48, -1, 64]);  view_515 = None
        permute_210: "f32[1, 9, 48, 64]" = torch.ops.aten.permute.default(view_516, [0, 2, 1, 3]);  view_516 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_176: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(permute_210, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_81: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_210, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_57: "f32[1, 9, 48, 32]" = torch.ops.aten.neg.default(slice_81);  slice_81 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_80: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_210, 3, 0, 32);  permute_210 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_39: "f32[1, 9, 48, 64]" = torch.ops.aten.cat.default([neg_57, slice_80], -1);  neg_57 = slice_80 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_177: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(cat_39, unsqueeze_13);  cat_39 = None
        add_137: "f32[1, 9, 48, 64]" = torch.ops.aten.add.Tensor(mul_176, mul_177);  mul_176 = mul_177 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_518: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_171, [1, 48, 192]);  getitem_171 = None
        view_519: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_518, [1, 48, -1, 64]);  view_518 = None
        permute_212: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_519, [0, 2, 1, 3]);  view_519 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_178: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(permute_212, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_83: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_212, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_58: "f32[1, 3, 48, 32]" = torch.ops.aten.neg.default(slice_83);  slice_83 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_82: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_212, 3, 0, 32);  permute_212 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_40: "f32[1, 3, 48, 64]" = torch.ops.aten.cat.default([neg_58, slice_82], -1);  neg_58 = slice_82 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_179: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(cat_40, unsqueeze_13);  cat_40 = None
        add_138: "f32[1, 3, 48, 64]" = torch.ops.aten.add.Tensor(mul_178, mul_179);  mul_178 = mul_179 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_90: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(add_138, 2);  add_138 = None
        expand_60: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_90, [1, 3, 3, 48, 64]);  unsqueeze_90 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_40: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_60, memory_format = torch.contiguous_format);  expand_60 = None
        view_523: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_40, [1, 9, 48, 64]);  clone_40 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_521: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_169, [1, 48, 192]);  getitem_169 = None
        view_522: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_521, [1, 48, -1, 64]);  view_521 = None
        permute_214: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_522, [0, 2, 1, 3]);  view_522 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_91: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(permute_214, 2);  permute_214 = None
        expand_61: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_91, [1, 3, 3, 48, 64]);  unsqueeze_91 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_41: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_61, memory_format = torch.contiguous_format);  expand_61 = None
        view_524: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_41, [1, 9, 48, 64]);  clone_41 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_19 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_137, view_523, view_524, expand_5, False, scale = 0.125);  add_137 = view_523 = view_524 = None
        getitem_76: "f32[1, 9, 48, 64]" = _scaled_dot_product_efficient_attention_19[0];  _scaled_dot_product_efficient_attention_19 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        permute_216: "f32[576, 576]" = self._frozen_param409

        # No stacktrace found for following nodes
        cat_default_20: "f32[576, 3072]" = self._frozen_param523

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_529: "f32[48, 576]" = torch.ops.aten.reshape.default(view_513, [48, 576]);  view_513 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_215: "f32[1, 48, 9, 64]" = torch.ops.aten.permute.default(getitem_76, [0, 2, 1, 3]);  getitem_76 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:269 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_526: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(permute_215, [1, 48, -1]);  permute_215 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        view_527: "f32[48, 576]" = torch.ops.aten.reshape.default(view_526, [48, 576]);  view_526 = None

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_21: "f32[48, 576]" = torch.ops.aten.addmm.default(view_529, view_527, permute_216);  view_529 = view_527 = permute_216 = None
        view_531: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_21, [1, 48, 576]);  addmm_default_21 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_40: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_531, 2)
        mean_39: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_40, [-1], True);  pow_40 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_140: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_39, 1e-05);  mean_39 = None
        rsqrt_39: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_140);  add_140 = None
        mul_180: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_531, rsqrt_39);  rsqrt_39 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_181: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg177_1, mul_180);  arg177_1 = mul_180 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_532: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_181, [48, 576]);  mul_181 = None

        # No stacktrace found for following nodes
        mm_default_20: "f32[48, 3072]" = torch.ops.aten.mm.default(view_532, cat_default_20);  view_532 = cat_default_20 = None
        split_with_sizes_default_20 = torch.ops.aten.split_with_sizes.default(mm_default_20, [1536, 1536], 1);  mm_default_20 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        getitem_167: "f32[48, 1536]" = split_with_sizes_default_20[0]
        getitem_168: "f32[48, 1536]" = split_with_sizes_default_20[1];  split_with_sizes_default_20 = None
        permute_219: "f32[1536, 576]" = self._frozen_param412

        # No stacktrace found for following nodes
        cat_default_19: "f32[576, 960]" = self._frozen_param524

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_538: "f32[48, 576]" = torch.ops.aten.reshape.default(view_531, [48, 576]);  view_531 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_533: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_168, [1, 48, 1536]);  getitem_168 = None

        # File: /workspace/work/model/deps/transformers/activations.py:103 in forward, code: return nn.functional.silu(input)
        neg_59: "f32[1, 48, 1536]" = torch.ops.aten.neg.default(view_533)
        exp_19: "f32[1, 48, 1536]" = torch.ops.aten.exp.default(neg_59);  neg_59 = None
        add_141: "f32[1, 48, 1536]" = torch.ops.aten.add.Tensor(exp_19, 1);  exp_19 = None
        div_19: "f32[1, 48, 1536]" = torch.ops.aten.div.Tensor(view_533, add_141);  view_533 = add_141 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_535: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_167, [1, 48, 1536]);  getitem_167 = None
        mul_182: "f32[1, 48, 1536]" = torch.ops.aten.mul.Tensor(div_19, view_535);  div_19 = view_535 = None
        view_536: "f32[48, 1536]" = torch.ops.aten.reshape.default(mul_182, [48, 1536]);  mul_182 = None

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_20: "f32[48, 576]" = torch.ops.aten.addmm.default(view_538, view_536, permute_219);  view_538 = view_536 = permute_219 = None
        view_540: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_20, [1, 48, 576]);  addmm_default_20 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_41: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_540, 2)
        mean_40: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_41, [-1], True);  pow_41 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_143: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_40, 1e-05);  mean_40 = None
        rsqrt_40: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_143);  add_143 = None
        mul_183: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_540, rsqrt_40);  rsqrt_40 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_184: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg181_1, mul_183);  arg181_1 = mul_183 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_541: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_184, [48, 576]);  mul_184 = None

        # No stacktrace found for following nodes
        mm_default_19: "f32[48, 960]" = torch.ops.aten.mm.default(view_541, cat_default_19);  view_541 = cat_default_19 = None
        split_with_sizes_default_19 = torch.ops.aten.split_with_sizes.default(mm_default_19, [192, 576, 192], 1);  mm_default_19 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_164: "f32[48, 192]" = split_with_sizes_default_19[0]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_165: "f32[48, 576]" = split_with_sizes_default_19[1]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_166: "f32[48, 192]" = split_with_sizes_default_19[2];  split_with_sizes_default_19 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_542: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(getitem_165, [1, 48, 576]);  getitem_165 = None
        view_543: "f32[1, 48, 9, 64]" = torch.ops.aten.reshape.default(view_542, [1, 48, -1, 64]);  view_542 = None
        permute_221: "f32[1, 9, 48, 64]" = torch.ops.aten.permute.default(view_543, [0, 2, 1, 3]);  view_543 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_185: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(permute_221, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_85: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_221, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_60: "f32[1, 9, 48, 32]" = torch.ops.aten.neg.default(slice_85);  slice_85 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_84: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_221, 3, 0, 32);  permute_221 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_41: "f32[1, 9, 48, 64]" = torch.ops.aten.cat.default([neg_60, slice_84], -1);  neg_60 = slice_84 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_186: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(cat_41, unsqueeze_13);  cat_41 = None
        add_144: "f32[1, 9, 48, 64]" = torch.ops.aten.add.Tensor(mul_185, mul_186);  mul_185 = mul_186 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_545: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_166, [1, 48, 192]);  getitem_166 = None
        view_546: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_545, [1, 48, -1, 64]);  view_545 = None
        permute_223: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_546, [0, 2, 1, 3]);  view_546 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_187: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(permute_223, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_87: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_223, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_61: "f32[1, 3, 48, 32]" = torch.ops.aten.neg.default(slice_87);  slice_87 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_86: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_223, 3, 0, 32);  permute_223 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_42: "f32[1, 3, 48, 64]" = torch.ops.aten.cat.default([neg_61, slice_86], -1);  neg_61 = slice_86 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_188: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(cat_42, unsqueeze_13);  cat_42 = None
        add_145: "f32[1, 3, 48, 64]" = torch.ops.aten.add.Tensor(mul_187, mul_188);  mul_187 = mul_188 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_94: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(add_145, 2);  add_145 = None
        expand_63: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_94, [1, 3, 3, 48, 64]);  unsqueeze_94 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_42: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_63, memory_format = torch.contiguous_format);  expand_63 = None
        view_550: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_42, [1, 9, 48, 64]);  clone_42 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_548: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_164, [1, 48, 192]);  getitem_164 = None
        view_549: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_548, [1, 48, -1, 64]);  view_548 = None
        permute_225: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_549, [0, 2, 1, 3]);  view_549 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_95: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(permute_225, 2);  permute_225 = None
        expand_64: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_95, [1, 3, 3, 48, 64]);  unsqueeze_95 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_43: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_64, memory_format = torch.contiguous_format);  expand_64 = None
        view_551: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_43, [1, 9, 48, 64]);  clone_43 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_20 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_144, view_550, view_551, expand_5, False, scale = 0.125);  add_144 = view_550 = view_551 = None
        getitem_80: "f32[1, 9, 48, 64]" = _scaled_dot_product_efficient_attention_20[0];  _scaled_dot_product_efficient_attention_20 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        permute_227: "f32[576, 576]" = self._frozen_param416

        # No stacktrace found for following nodes
        cat_default_18: "f32[576, 3072]" = self._frozen_param525

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_556: "f32[48, 576]" = torch.ops.aten.reshape.default(view_540, [48, 576]);  view_540 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_226: "f32[1, 48, 9, 64]" = torch.ops.aten.permute.default(getitem_80, [0, 2, 1, 3]);  getitem_80 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:269 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_553: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(permute_226, [1, 48, -1]);  permute_226 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        view_554: "f32[48, 576]" = torch.ops.aten.reshape.default(view_553, [48, 576]);  view_553 = None

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_19: "f32[48, 576]" = torch.ops.aten.addmm.default(view_556, view_554, permute_227);  view_556 = view_554 = permute_227 = None
        view_558: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_19, [1, 48, 576]);  addmm_default_19 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_42: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_558, 2)
        mean_41: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_42, [-1], True);  pow_42 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_147: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_41, 1e-05);  mean_41 = None
        rsqrt_41: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_147);  add_147 = None
        mul_189: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_558, rsqrt_41);  rsqrt_41 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_190: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg186_1, mul_189);  arg186_1 = mul_189 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_559: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_190, [48, 576]);  mul_190 = None

        # No stacktrace found for following nodes
        mm_default_18: "f32[48, 3072]" = torch.ops.aten.mm.default(view_559, cat_default_18);  view_559 = cat_default_18 = None
        split_with_sizes_default_18 = torch.ops.aten.split_with_sizes.default(mm_default_18, [1536, 1536], 1);  mm_default_18 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        getitem_162: "f32[48, 1536]" = split_with_sizes_default_18[0]
        getitem_163: "f32[48, 1536]" = split_with_sizes_default_18[1];  split_with_sizes_default_18 = None
        permute_230: "f32[1536, 576]" = self._frozen_param419

        # No stacktrace found for following nodes
        cat_default_17: "f32[576, 960]" = self._frozen_param526

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_565: "f32[48, 576]" = torch.ops.aten.reshape.default(view_558, [48, 576]);  view_558 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_560: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_163, [1, 48, 1536]);  getitem_163 = None

        # File: /workspace/work/model/deps/transformers/activations.py:103 in forward, code: return nn.functional.silu(input)
        neg_62: "f32[1, 48, 1536]" = torch.ops.aten.neg.default(view_560)
        exp_20: "f32[1, 48, 1536]" = torch.ops.aten.exp.default(neg_62);  neg_62 = None
        add_148: "f32[1, 48, 1536]" = torch.ops.aten.add.Tensor(exp_20, 1);  exp_20 = None
        div_20: "f32[1, 48, 1536]" = torch.ops.aten.div.Tensor(view_560, add_148);  view_560 = add_148 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_562: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_162, [1, 48, 1536]);  getitem_162 = None
        mul_191: "f32[1, 48, 1536]" = torch.ops.aten.mul.Tensor(div_20, view_562);  div_20 = view_562 = None
        view_563: "f32[48, 1536]" = torch.ops.aten.reshape.default(mul_191, [48, 1536]);  mul_191 = None

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_18: "f32[48, 576]" = torch.ops.aten.addmm.default(view_565, view_563, permute_230);  view_565 = view_563 = permute_230 = None
        view_567: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_18, [1, 48, 576]);  addmm_default_18 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_43: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_567, 2)
        mean_42: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_43, [-1], True);  pow_43 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_150: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_42, 1e-05);  mean_42 = None
        rsqrt_42: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_150);  add_150 = None
        mul_192: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_567, rsqrt_42);  rsqrt_42 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_193: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg190_1, mul_192);  arg190_1 = mul_192 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_568: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_193, [48, 576]);  mul_193 = None

        # No stacktrace found for following nodes
        mm_default_17: "f32[48, 960]" = torch.ops.aten.mm.default(view_568, cat_default_17);  view_568 = cat_default_17 = None
        split_with_sizes_default_17 = torch.ops.aten.split_with_sizes.default(mm_default_17, [192, 576, 192], 1);  mm_default_17 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_159: "f32[48, 192]" = split_with_sizes_default_17[0]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_160: "f32[48, 576]" = split_with_sizes_default_17[1]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_161: "f32[48, 192]" = split_with_sizes_default_17[2];  split_with_sizes_default_17 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_569: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(getitem_160, [1, 48, 576]);  getitem_160 = None
        view_570: "f32[1, 48, 9, 64]" = torch.ops.aten.reshape.default(view_569, [1, 48, -1, 64]);  view_569 = None
        permute_232: "f32[1, 9, 48, 64]" = torch.ops.aten.permute.default(view_570, [0, 2, 1, 3]);  view_570 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_194: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(permute_232, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_89: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_232, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_63: "f32[1, 9, 48, 32]" = torch.ops.aten.neg.default(slice_89);  slice_89 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_88: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_232, 3, 0, 32);  permute_232 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_43: "f32[1, 9, 48, 64]" = torch.ops.aten.cat.default([neg_63, slice_88], -1);  neg_63 = slice_88 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_195: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(cat_43, unsqueeze_13);  cat_43 = None
        add_151: "f32[1, 9, 48, 64]" = torch.ops.aten.add.Tensor(mul_194, mul_195);  mul_194 = mul_195 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_572: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_161, [1, 48, 192]);  getitem_161 = None
        view_573: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_572, [1, 48, -1, 64]);  view_572 = None
        permute_234: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_573, [0, 2, 1, 3]);  view_573 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_196: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(permute_234, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_91: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_234, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_64: "f32[1, 3, 48, 32]" = torch.ops.aten.neg.default(slice_91);  slice_91 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_90: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_234, 3, 0, 32);  permute_234 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_44: "f32[1, 3, 48, 64]" = torch.ops.aten.cat.default([neg_64, slice_90], -1);  neg_64 = slice_90 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_197: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(cat_44, unsqueeze_13);  cat_44 = None
        add_152: "f32[1, 3, 48, 64]" = torch.ops.aten.add.Tensor(mul_196, mul_197);  mul_196 = mul_197 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_98: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(add_152, 2);  add_152 = None
        expand_66: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_98, [1, 3, 3, 48, 64]);  unsqueeze_98 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_44: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_66, memory_format = torch.contiguous_format);  expand_66 = None
        view_577: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_44, [1, 9, 48, 64]);  clone_44 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_575: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_159, [1, 48, 192]);  getitem_159 = None
        view_576: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_575, [1, 48, -1, 64]);  view_575 = None
        permute_236: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_576, [0, 2, 1, 3]);  view_576 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_99: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(permute_236, 2);  permute_236 = None
        expand_67: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_99, [1, 3, 3, 48, 64]);  unsqueeze_99 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_45: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_67, memory_format = torch.contiguous_format);  expand_67 = None
        view_578: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_45, [1, 9, 48, 64]);  clone_45 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_21 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_151, view_577, view_578, expand_5, False, scale = 0.125);  add_151 = view_577 = view_578 = None
        getitem_84: "f32[1, 9, 48, 64]" = _scaled_dot_product_efficient_attention_21[0];  _scaled_dot_product_efficient_attention_21 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        permute_238: "f32[576, 576]" = self._frozen_param423

        # No stacktrace found for following nodes
        cat_default_16: "f32[576, 3072]" = self._frozen_param527

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_583: "f32[48, 576]" = torch.ops.aten.reshape.default(view_567, [48, 576]);  view_567 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_237: "f32[1, 48, 9, 64]" = torch.ops.aten.permute.default(getitem_84, [0, 2, 1, 3]);  getitem_84 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:269 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_580: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(permute_237, [1, 48, -1]);  permute_237 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        view_581: "f32[48, 576]" = torch.ops.aten.reshape.default(view_580, [48, 576]);  view_580 = None

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_17: "f32[48, 576]" = torch.ops.aten.addmm.default(view_583, view_581, permute_238);  view_583 = view_581 = permute_238 = None
        view_585: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_17, [1, 48, 576]);  addmm_default_17 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_44: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_585, 2)
        mean_43: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_44, [-1], True);  pow_44 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_154: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_43, 1e-05);  mean_43 = None
        rsqrt_43: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_154);  add_154 = None
        mul_198: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_585, rsqrt_43);  rsqrt_43 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_199: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg195_1, mul_198);  arg195_1 = mul_198 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_586: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_199, [48, 576]);  mul_199 = None

        # No stacktrace found for following nodes
        mm_default_16: "f32[48, 3072]" = torch.ops.aten.mm.default(view_586, cat_default_16);  view_586 = cat_default_16 = None
        split_with_sizes_default_16 = torch.ops.aten.split_with_sizes.default(mm_default_16, [1536, 1536], 1);  mm_default_16 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        getitem_157: "f32[48, 1536]" = split_with_sizes_default_16[0]
        getitem_158: "f32[48, 1536]" = split_with_sizes_default_16[1];  split_with_sizes_default_16 = None
        permute_241: "f32[1536, 576]" = self._frozen_param426

        # No stacktrace found for following nodes
        cat_default_15: "f32[576, 960]" = self._frozen_param528

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_592: "f32[48, 576]" = torch.ops.aten.reshape.default(view_585, [48, 576]);  view_585 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_587: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_158, [1, 48, 1536]);  getitem_158 = None

        # File: /workspace/work/model/deps/transformers/activations.py:103 in forward, code: return nn.functional.silu(input)
        neg_65: "f32[1, 48, 1536]" = torch.ops.aten.neg.default(view_587)
        exp_21: "f32[1, 48, 1536]" = torch.ops.aten.exp.default(neg_65);  neg_65 = None
        add_155: "f32[1, 48, 1536]" = torch.ops.aten.add.Tensor(exp_21, 1);  exp_21 = None
        div_21: "f32[1, 48, 1536]" = torch.ops.aten.div.Tensor(view_587, add_155);  view_587 = add_155 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_589: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_157, [1, 48, 1536]);  getitem_157 = None
        mul_200: "f32[1, 48, 1536]" = torch.ops.aten.mul.Tensor(div_21, view_589);  div_21 = view_589 = None
        view_590: "f32[48, 1536]" = torch.ops.aten.reshape.default(mul_200, [48, 1536]);  mul_200 = None

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_16: "f32[48, 576]" = torch.ops.aten.addmm.default(view_592, view_590, permute_241);  view_592 = view_590 = permute_241 = None
        view_594: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_16, [1, 48, 576]);  addmm_default_16 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_45: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_594, 2)
        mean_44: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_45, [-1], True);  pow_45 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_157: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_44, 1e-05);  mean_44 = None
        rsqrt_44: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_157);  add_157 = None
        mul_201: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_594, rsqrt_44);  rsqrt_44 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_202: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg199_1, mul_201);  arg199_1 = mul_201 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_595: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_202, [48, 576]);  mul_202 = None

        # No stacktrace found for following nodes
        mm_default_15: "f32[48, 960]" = torch.ops.aten.mm.default(view_595, cat_default_15);  view_595 = cat_default_15 = None
        split_with_sizes_default_15 = torch.ops.aten.split_with_sizes.default(mm_default_15, [192, 576, 192], 1);  mm_default_15 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_154: "f32[48, 192]" = split_with_sizes_default_15[0]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_155: "f32[48, 576]" = split_with_sizes_default_15[1]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_156: "f32[48, 192]" = split_with_sizes_default_15[2];  split_with_sizes_default_15 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_596: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(getitem_155, [1, 48, 576]);  getitem_155 = None
        view_597: "f32[1, 48, 9, 64]" = torch.ops.aten.reshape.default(view_596, [1, 48, -1, 64]);  view_596 = None
        permute_243: "f32[1, 9, 48, 64]" = torch.ops.aten.permute.default(view_597, [0, 2, 1, 3]);  view_597 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_203: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(permute_243, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_93: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_243, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_66: "f32[1, 9, 48, 32]" = torch.ops.aten.neg.default(slice_93);  slice_93 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_92: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_243, 3, 0, 32);  permute_243 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_45: "f32[1, 9, 48, 64]" = torch.ops.aten.cat.default([neg_66, slice_92], -1);  neg_66 = slice_92 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_204: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(cat_45, unsqueeze_13);  cat_45 = None
        add_158: "f32[1, 9, 48, 64]" = torch.ops.aten.add.Tensor(mul_203, mul_204);  mul_203 = mul_204 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_599: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_156, [1, 48, 192]);  getitem_156 = None
        view_600: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_599, [1, 48, -1, 64]);  view_599 = None
        permute_245: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_600, [0, 2, 1, 3]);  view_600 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_205: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(permute_245, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_95: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_245, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_67: "f32[1, 3, 48, 32]" = torch.ops.aten.neg.default(slice_95);  slice_95 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_94: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_245, 3, 0, 32);  permute_245 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_46: "f32[1, 3, 48, 64]" = torch.ops.aten.cat.default([neg_67, slice_94], -1);  neg_67 = slice_94 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_206: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(cat_46, unsqueeze_13);  cat_46 = None
        add_159: "f32[1, 3, 48, 64]" = torch.ops.aten.add.Tensor(mul_205, mul_206);  mul_205 = mul_206 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_102: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(add_159, 2);  add_159 = None
        expand_69: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_102, [1, 3, 3, 48, 64]);  unsqueeze_102 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_46: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_69, memory_format = torch.contiguous_format);  expand_69 = None
        view_604: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_46, [1, 9, 48, 64]);  clone_46 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_602: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_154, [1, 48, 192]);  getitem_154 = None
        view_603: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_602, [1, 48, -1, 64]);  view_602 = None
        permute_247: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_603, [0, 2, 1, 3]);  view_603 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_103: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(permute_247, 2);  permute_247 = None
        expand_70: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_103, [1, 3, 3, 48, 64]);  unsqueeze_103 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_47: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_70, memory_format = torch.contiguous_format);  expand_70 = None
        view_605: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_47, [1, 9, 48, 64]);  clone_47 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_22 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_158, view_604, view_605, expand_5, False, scale = 0.125);  add_158 = view_604 = view_605 = None
        getitem_88: "f32[1, 9, 48, 64]" = _scaled_dot_product_efficient_attention_22[0];  _scaled_dot_product_efficient_attention_22 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        permute_249: "f32[576, 576]" = self._frozen_param430

        # No stacktrace found for following nodes
        cat_default_14: "f32[576, 3072]" = self._frozen_param529

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_610: "f32[48, 576]" = torch.ops.aten.reshape.default(view_594, [48, 576]);  view_594 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_248: "f32[1, 48, 9, 64]" = torch.ops.aten.permute.default(getitem_88, [0, 2, 1, 3]);  getitem_88 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:269 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_607: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(permute_248, [1, 48, -1]);  permute_248 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        view_608: "f32[48, 576]" = torch.ops.aten.reshape.default(view_607, [48, 576]);  view_607 = None

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_15: "f32[48, 576]" = torch.ops.aten.addmm.default(view_610, view_608, permute_249);  view_610 = view_608 = permute_249 = None
        view_612: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_15, [1, 48, 576]);  addmm_default_15 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_46: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_612, 2)
        mean_45: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_46, [-1], True);  pow_46 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_161: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_45, 1e-05);  mean_45 = None
        rsqrt_45: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_161);  add_161 = None
        mul_207: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_612, rsqrt_45);  rsqrt_45 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_208: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg204_1, mul_207);  arg204_1 = mul_207 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_613: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_208, [48, 576]);  mul_208 = None

        # No stacktrace found for following nodes
        mm_default_14: "f32[48, 3072]" = torch.ops.aten.mm.default(view_613, cat_default_14);  view_613 = cat_default_14 = None
        split_with_sizes_default_14 = torch.ops.aten.split_with_sizes.default(mm_default_14, [1536, 1536], 1);  mm_default_14 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        getitem_152: "f32[48, 1536]" = split_with_sizes_default_14[0]
        getitem_153: "f32[48, 1536]" = split_with_sizes_default_14[1];  split_with_sizes_default_14 = None
        permute_252: "f32[1536, 576]" = self._frozen_param433

        # No stacktrace found for following nodes
        cat_default_13: "f32[576, 960]" = self._frozen_param530

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_619: "f32[48, 576]" = torch.ops.aten.reshape.default(view_612, [48, 576]);  view_612 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_614: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_153, [1, 48, 1536]);  getitem_153 = None

        # File: /workspace/work/model/deps/transformers/activations.py:103 in forward, code: return nn.functional.silu(input)
        neg_68: "f32[1, 48, 1536]" = torch.ops.aten.neg.default(view_614)
        exp_22: "f32[1, 48, 1536]" = torch.ops.aten.exp.default(neg_68);  neg_68 = None
        add_162: "f32[1, 48, 1536]" = torch.ops.aten.add.Tensor(exp_22, 1);  exp_22 = None
        div_22: "f32[1, 48, 1536]" = torch.ops.aten.div.Tensor(view_614, add_162);  view_614 = add_162 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_616: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_152, [1, 48, 1536]);  getitem_152 = None
        mul_209: "f32[1, 48, 1536]" = torch.ops.aten.mul.Tensor(div_22, view_616);  div_22 = view_616 = None
        view_617: "f32[48, 1536]" = torch.ops.aten.reshape.default(mul_209, [48, 1536]);  mul_209 = None

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_14: "f32[48, 576]" = torch.ops.aten.addmm.default(view_619, view_617, permute_252);  view_619 = view_617 = permute_252 = None
        view_621: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_14, [1, 48, 576]);  addmm_default_14 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_47: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_621, 2)
        mean_46: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_47, [-1], True);  pow_47 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_164: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_46, 1e-05);  mean_46 = None
        rsqrt_46: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_164);  add_164 = None
        mul_210: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_621, rsqrt_46);  rsqrt_46 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_211: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg208_1, mul_210);  arg208_1 = mul_210 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_622: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_211, [48, 576]);  mul_211 = None

        # No stacktrace found for following nodes
        mm_default_13: "f32[48, 960]" = torch.ops.aten.mm.default(view_622, cat_default_13);  view_622 = cat_default_13 = None
        split_with_sizes_default_13 = torch.ops.aten.split_with_sizes.default(mm_default_13, [192, 576, 192], 1);  mm_default_13 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_149: "f32[48, 192]" = split_with_sizes_default_13[0]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_150: "f32[48, 576]" = split_with_sizes_default_13[1]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_151: "f32[48, 192]" = split_with_sizes_default_13[2];  split_with_sizes_default_13 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_623: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(getitem_150, [1, 48, 576]);  getitem_150 = None
        view_624: "f32[1, 48, 9, 64]" = torch.ops.aten.reshape.default(view_623, [1, 48, -1, 64]);  view_623 = None
        permute_254: "f32[1, 9, 48, 64]" = torch.ops.aten.permute.default(view_624, [0, 2, 1, 3]);  view_624 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_212: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(permute_254, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_97: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_254, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_69: "f32[1, 9, 48, 32]" = torch.ops.aten.neg.default(slice_97);  slice_97 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_96: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_254, 3, 0, 32);  permute_254 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_47: "f32[1, 9, 48, 64]" = torch.ops.aten.cat.default([neg_69, slice_96], -1);  neg_69 = slice_96 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_213: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(cat_47, unsqueeze_13);  cat_47 = None
        add_165: "f32[1, 9, 48, 64]" = torch.ops.aten.add.Tensor(mul_212, mul_213);  mul_212 = mul_213 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_626: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_151, [1, 48, 192]);  getitem_151 = None
        view_627: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_626, [1, 48, -1, 64]);  view_626 = None
        permute_256: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_627, [0, 2, 1, 3]);  view_627 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_214: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(permute_256, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_99: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_256, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_70: "f32[1, 3, 48, 32]" = torch.ops.aten.neg.default(slice_99);  slice_99 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_98: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_256, 3, 0, 32);  permute_256 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_48: "f32[1, 3, 48, 64]" = torch.ops.aten.cat.default([neg_70, slice_98], -1);  neg_70 = slice_98 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_215: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(cat_48, unsqueeze_13);  cat_48 = None
        add_166: "f32[1, 3, 48, 64]" = torch.ops.aten.add.Tensor(mul_214, mul_215);  mul_214 = mul_215 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_106: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(add_166, 2);  add_166 = None
        expand_72: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_106, [1, 3, 3, 48, 64]);  unsqueeze_106 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_48: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_72, memory_format = torch.contiguous_format);  expand_72 = None
        view_631: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_48, [1, 9, 48, 64]);  clone_48 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_629: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_149, [1, 48, 192]);  getitem_149 = None
        view_630: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_629, [1, 48, -1, 64]);  view_629 = None
        permute_258: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_630, [0, 2, 1, 3]);  view_630 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_107: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(permute_258, 2);  permute_258 = None
        expand_73: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_107, [1, 3, 3, 48, 64]);  unsqueeze_107 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_49: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_73, memory_format = torch.contiguous_format);  expand_73 = None
        view_632: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_49, [1, 9, 48, 64]);  clone_49 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_23 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_165, view_631, view_632, expand_5, False, scale = 0.125);  add_165 = view_631 = view_632 = None
        getitem_92: "f32[1, 9, 48, 64]" = _scaled_dot_product_efficient_attention_23[0];  _scaled_dot_product_efficient_attention_23 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        permute_260: "f32[576, 576]" = self._frozen_param437

        # No stacktrace found for following nodes
        cat_default_12: "f32[576, 3072]" = self._frozen_param531

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_637: "f32[48, 576]" = torch.ops.aten.reshape.default(view_621, [48, 576]);  view_621 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_259: "f32[1, 48, 9, 64]" = torch.ops.aten.permute.default(getitem_92, [0, 2, 1, 3]);  getitem_92 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:269 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_634: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(permute_259, [1, 48, -1]);  permute_259 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        view_635: "f32[48, 576]" = torch.ops.aten.reshape.default(view_634, [48, 576]);  view_634 = None

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_13: "f32[48, 576]" = torch.ops.aten.addmm.default(view_637, view_635, permute_260);  view_637 = view_635 = permute_260 = None
        view_639: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_13, [1, 48, 576]);  addmm_default_13 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_48: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_639, 2)
        mean_47: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_48, [-1], True);  pow_48 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_168: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_47, 1e-05);  mean_47 = None
        rsqrt_47: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_168);  add_168 = None
        mul_216: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_639, rsqrt_47);  rsqrt_47 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_217: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg213_1, mul_216);  arg213_1 = mul_216 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_640: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_217, [48, 576]);  mul_217 = None

        # No stacktrace found for following nodes
        mm_default_12: "f32[48, 3072]" = torch.ops.aten.mm.default(view_640, cat_default_12);  view_640 = cat_default_12 = None
        split_with_sizes_default_12 = torch.ops.aten.split_with_sizes.default(mm_default_12, [1536, 1536], 1);  mm_default_12 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        getitem_147: "f32[48, 1536]" = split_with_sizes_default_12[0]
        getitem_148: "f32[48, 1536]" = split_with_sizes_default_12[1];  split_with_sizes_default_12 = None
        permute_263: "f32[1536, 576]" = self._frozen_param440

        # No stacktrace found for following nodes
        cat_default_11: "f32[576, 960]" = self._frozen_param532

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_646: "f32[48, 576]" = torch.ops.aten.reshape.default(view_639, [48, 576]);  view_639 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_641: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_148, [1, 48, 1536]);  getitem_148 = None

        # File: /workspace/work/model/deps/transformers/activations.py:103 in forward, code: return nn.functional.silu(input)
        neg_71: "f32[1, 48, 1536]" = torch.ops.aten.neg.default(view_641)
        exp_23: "f32[1, 48, 1536]" = torch.ops.aten.exp.default(neg_71);  neg_71 = None
        add_169: "f32[1, 48, 1536]" = torch.ops.aten.add.Tensor(exp_23, 1);  exp_23 = None
        div_23: "f32[1, 48, 1536]" = torch.ops.aten.div.Tensor(view_641, add_169);  view_641 = add_169 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_643: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_147, [1, 48, 1536]);  getitem_147 = None
        mul_218: "f32[1, 48, 1536]" = torch.ops.aten.mul.Tensor(div_23, view_643);  div_23 = view_643 = None
        view_644: "f32[48, 1536]" = torch.ops.aten.reshape.default(mul_218, [48, 1536]);  mul_218 = None

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_12: "f32[48, 576]" = torch.ops.aten.addmm.default(view_646, view_644, permute_263);  view_646 = view_644 = permute_263 = None
        view_648: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_12, [1, 48, 576]);  addmm_default_12 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_49: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_648, 2)
        mean_48: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_49, [-1], True);  pow_49 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_171: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_48, 1e-05);  mean_48 = None
        rsqrt_48: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_171);  add_171 = None
        mul_219: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_648, rsqrt_48);  rsqrt_48 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_220: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg217_1, mul_219);  arg217_1 = mul_219 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_649: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_220, [48, 576]);  mul_220 = None

        # No stacktrace found for following nodes
        mm_default_11: "f32[48, 960]" = torch.ops.aten.mm.default(view_649, cat_default_11);  view_649 = cat_default_11 = None
        split_with_sizes_default_11 = torch.ops.aten.split_with_sizes.default(mm_default_11, [192, 576, 192], 1);  mm_default_11 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_144: "f32[48, 192]" = split_with_sizes_default_11[0]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_145: "f32[48, 576]" = split_with_sizes_default_11[1]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_146: "f32[48, 192]" = split_with_sizes_default_11[2];  split_with_sizes_default_11 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_650: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(getitem_145, [1, 48, 576]);  getitem_145 = None
        view_651: "f32[1, 48, 9, 64]" = torch.ops.aten.reshape.default(view_650, [1, 48, -1, 64]);  view_650 = None
        permute_265: "f32[1, 9, 48, 64]" = torch.ops.aten.permute.default(view_651, [0, 2, 1, 3]);  view_651 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_221: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(permute_265, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_101: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_265, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_72: "f32[1, 9, 48, 32]" = torch.ops.aten.neg.default(slice_101);  slice_101 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_100: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_265, 3, 0, 32);  permute_265 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_49: "f32[1, 9, 48, 64]" = torch.ops.aten.cat.default([neg_72, slice_100], -1);  neg_72 = slice_100 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_222: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(cat_49, unsqueeze_13);  cat_49 = None
        add_172: "f32[1, 9, 48, 64]" = torch.ops.aten.add.Tensor(mul_221, mul_222);  mul_221 = mul_222 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_653: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_146, [1, 48, 192]);  getitem_146 = None
        view_654: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_653, [1, 48, -1, 64]);  view_653 = None
        permute_267: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_654, [0, 2, 1, 3]);  view_654 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_223: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(permute_267, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_103: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_267, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_73: "f32[1, 3, 48, 32]" = torch.ops.aten.neg.default(slice_103);  slice_103 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_102: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_267, 3, 0, 32);  permute_267 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_50: "f32[1, 3, 48, 64]" = torch.ops.aten.cat.default([neg_73, slice_102], -1);  neg_73 = slice_102 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_224: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(cat_50, unsqueeze_13);  cat_50 = None
        add_173: "f32[1, 3, 48, 64]" = torch.ops.aten.add.Tensor(mul_223, mul_224);  mul_223 = mul_224 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_110: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(add_173, 2);  add_173 = None
        expand_75: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_110, [1, 3, 3, 48, 64]);  unsqueeze_110 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_50: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_75, memory_format = torch.contiguous_format);  expand_75 = None
        view_658: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_50, [1, 9, 48, 64]);  clone_50 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_656: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_144, [1, 48, 192]);  getitem_144 = None
        view_657: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_656, [1, 48, -1, 64]);  view_656 = None
        permute_269: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_657, [0, 2, 1, 3]);  view_657 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_111: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(permute_269, 2);  permute_269 = None
        expand_76: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_111, [1, 3, 3, 48, 64]);  unsqueeze_111 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_51: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_76, memory_format = torch.contiguous_format);  expand_76 = None
        view_659: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_51, [1, 9, 48, 64]);  clone_51 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_24 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_172, view_658, view_659, expand_5, False, scale = 0.125);  add_172 = view_658 = view_659 = None
        getitem_96: "f32[1, 9, 48, 64]" = _scaled_dot_product_efficient_attention_24[0];  _scaled_dot_product_efficient_attention_24 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        permute_271: "f32[576, 576]" = self._frozen_param444

        # No stacktrace found for following nodes
        cat_default_10: "f32[576, 3072]" = self._frozen_param533

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_664: "f32[48, 576]" = torch.ops.aten.reshape.default(view_648, [48, 576]);  view_648 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_270: "f32[1, 48, 9, 64]" = torch.ops.aten.permute.default(getitem_96, [0, 2, 1, 3]);  getitem_96 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:269 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_661: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(permute_270, [1, 48, -1]);  permute_270 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        view_662: "f32[48, 576]" = torch.ops.aten.reshape.default(view_661, [48, 576]);  view_661 = None

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_11: "f32[48, 576]" = torch.ops.aten.addmm.default(view_664, view_662, permute_271);  view_664 = view_662 = permute_271 = None
        view_666: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_11, [1, 48, 576]);  addmm_default_11 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_50: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_666, 2)
        mean_49: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_50, [-1], True);  pow_50 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_175: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_49, 1e-05);  mean_49 = None
        rsqrt_49: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_175);  add_175 = None
        mul_225: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_666, rsqrt_49);  rsqrt_49 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_226: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg222_1, mul_225);  arg222_1 = mul_225 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_667: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_226, [48, 576]);  mul_226 = None

        # No stacktrace found for following nodes
        mm_default_10: "f32[48, 3072]" = torch.ops.aten.mm.default(view_667, cat_default_10);  view_667 = cat_default_10 = None
        split_with_sizes_default_10 = torch.ops.aten.split_with_sizes.default(mm_default_10, [1536, 1536], 1);  mm_default_10 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        getitem_142: "f32[48, 1536]" = split_with_sizes_default_10[0]
        getitem_143: "f32[48, 1536]" = split_with_sizes_default_10[1];  split_with_sizes_default_10 = None
        permute_274: "f32[1536, 576]" = self._frozen_param447

        # No stacktrace found for following nodes
        cat_default_9: "f32[576, 960]" = self._frozen_param534

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_673: "f32[48, 576]" = torch.ops.aten.reshape.default(view_666, [48, 576]);  view_666 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_668: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_143, [1, 48, 1536]);  getitem_143 = None

        # File: /workspace/work/model/deps/transformers/activations.py:103 in forward, code: return nn.functional.silu(input)
        neg_74: "f32[1, 48, 1536]" = torch.ops.aten.neg.default(view_668)
        exp_24: "f32[1, 48, 1536]" = torch.ops.aten.exp.default(neg_74);  neg_74 = None
        add_176: "f32[1, 48, 1536]" = torch.ops.aten.add.Tensor(exp_24, 1);  exp_24 = None
        div_24: "f32[1, 48, 1536]" = torch.ops.aten.div.Tensor(view_668, add_176);  view_668 = add_176 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_670: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_142, [1, 48, 1536]);  getitem_142 = None
        mul_227: "f32[1, 48, 1536]" = torch.ops.aten.mul.Tensor(div_24, view_670);  div_24 = view_670 = None
        view_671: "f32[48, 1536]" = torch.ops.aten.reshape.default(mul_227, [48, 1536]);  mul_227 = None

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_10: "f32[48, 576]" = torch.ops.aten.addmm.default(view_673, view_671, permute_274);  view_673 = view_671 = permute_274 = None
        view_675: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_10, [1, 48, 576]);  addmm_default_10 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_51: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_675, 2)
        mean_50: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_51, [-1], True);  pow_51 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_178: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_50, 1e-05);  mean_50 = None
        rsqrt_50: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_178);  add_178 = None
        mul_228: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_675, rsqrt_50);  rsqrt_50 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_229: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg226_1, mul_228);  arg226_1 = mul_228 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_676: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_229, [48, 576]);  mul_229 = None

        # No stacktrace found for following nodes
        mm_default_9: "f32[48, 960]" = torch.ops.aten.mm.default(view_676, cat_default_9);  view_676 = cat_default_9 = None
        split_with_sizes_default_9 = torch.ops.aten.split_with_sizes.default(mm_default_9, [192, 576, 192], 1);  mm_default_9 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_139: "f32[48, 192]" = split_with_sizes_default_9[0]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_140: "f32[48, 576]" = split_with_sizes_default_9[1]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_141: "f32[48, 192]" = split_with_sizes_default_9[2];  split_with_sizes_default_9 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_677: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(getitem_140, [1, 48, 576]);  getitem_140 = None
        view_678: "f32[1, 48, 9, 64]" = torch.ops.aten.reshape.default(view_677, [1, 48, -1, 64]);  view_677 = None
        permute_276: "f32[1, 9, 48, 64]" = torch.ops.aten.permute.default(view_678, [0, 2, 1, 3]);  view_678 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_230: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(permute_276, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_105: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_276, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_75: "f32[1, 9, 48, 32]" = torch.ops.aten.neg.default(slice_105);  slice_105 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_104: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_276, 3, 0, 32);  permute_276 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_51: "f32[1, 9, 48, 64]" = torch.ops.aten.cat.default([neg_75, slice_104], -1);  neg_75 = slice_104 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_231: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(cat_51, unsqueeze_13);  cat_51 = None
        add_179: "f32[1, 9, 48, 64]" = torch.ops.aten.add.Tensor(mul_230, mul_231);  mul_230 = mul_231 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_680: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_141, [1, 48, 192]);  getitem_141 = None
        view_681: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_680, [1, 48, -1, 64]);  view_680 = None
        permute_278: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_681, [0, 2, 1, 3]);  view_681 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_232: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(permute_278, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_107: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_278, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_76: "f32[1, 3, 48, 32]" = torch.ops.aten.neg.default(slice_107);  slice_107 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_106: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_278, 3, 0, 32);  permute_278 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_52: "f32[1, 3, 48, 64]" = torch.ops.aten.cat.default([neg_76, slice_106], -1);  neg_76 = slice_106 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_233: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(cat_52, unsqueeze_13);  cat_52 = None
        add_180: "f32[1, 3, 48, 64]" = torch.ops.aten.add.Tensor(mul_232, mul_233);  mul_232 = mul_233 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_114: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(add_180, 2);  add_180 = None
        expand_78: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_114, [1, 3, 3, 48, 64]);  unsqueeze_114 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_52: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_78, memory_format = torch.contiguous_format);  expand_78 = None
        view_685: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_52, [1, 9, 48, 64]);  clone_52 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_683: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_139, [1, 48, 192]);  getitem_139 = None
        view_684: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_683, [1, 48, -1, 64]);  view_683 = None
        permute_280: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_684, [0, 2, 1, 3]);  view_684 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_115: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(permute_280, 2);  permute_280 = None
        expand_79: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_115, [1, 3, 3, 48, 64]);  unsqueeze_115 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_53: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_79, memory_format = torch.contiguous_format);  expand_79 = None
        view_686: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_53, [1, 9, 48, 64]);  clone_53 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_25 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_179, view_685, view_686, expand_5, False, scale = 0.125);  add_179 = view_685 = view_686 = None
        getitem_100: "f32[1, 9, 48, 64]" = _scaled_dot_product_efficient_attention_25[0];  _scaled_dot_product_efficient_attention_25 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        permute_282: "f32[576, 576]" = self._frozen_param451

        # No stacktrace found for following nodes
        cat_default_8: "f32[576, 3072]" = self._frozen_param535

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_691: "f32[48, 576]" = torch.ops.aten.reshape.default(view_675, [48, 576]);  view_675 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_281: "f32[1, 48, 9, 64]" = torch.ops.aten.permute.default(getitem_100, [0, 2, 1, 3]);  getitem_100 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:269 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_688: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(permute_281, [1, 48, -1]);  permute_281 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        view_689: "f32[48, 576]" = torch.ops.aten.reshape.default(view_688, [48, 576]);  view_688 = None

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_9: "f32[48, 576]" = torch.ops.aten.addmm.default(view_691, view_689, permute_282);  view_691 = view_689 = permute_282 = None
        view_693: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_9, [1, 48, 576]);  addmm_default_9 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_52: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_693, 2)
        mean_51: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_52, [-1], True);  pow_52 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_182: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_51, 1e-05);  mean_51 = None
        rsqrt_51: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_182);  add_182 = None
        mul_234: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_693, rsqrt_51);  rsqrt_51 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_235: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg231_1, mul_234);  arg231_1 = mul_234 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_694: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_235, [48, 576]);  mul_235 = None

        # No stacktrace found for following nodes
        mm_default_8: "f32[48, 3072]" = torch.ops.aten.mm.default(view_694, cat_default_8);  view_694 = cat_default_8 = None
        split_with_sizes_default_8 = torch.ops.aten.split_with_sizes.default(mm_default_8, [1536, 1536], 1);  mm_default_8 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        getitem_137: "f32[48, 1536]" = split_with_sizes_default_8[0]
        getitem_138: "f32[48, 1536]" = split_with_sizes_default_8[1];  split_with_sizes_default_8 = None
        permute_285: "f32[1536, 576]" = self._frozen_param454

        # No stacktrace found for following nodes
        cat_default_7: "f32[576, 960]" = self._frozen_param536

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_700: "f32[48, 576]" = torch.ops.aten.reshape.default(view_693, [48, 576]);  view_693 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_695: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_138, [1, 48, 1536]);  getitem_138 = None

        # File: /workspace/work/model/deps/transformers/activations.py:103 in forward, code: return nn.functional.silu(input)
        neg_77: "f32[1, 48, 1536]" = torch.ops.aten.neg.default(view_695)
        exp_25: "f32[1, 48, 1536]" = torch.ops.aten.exp.default(neg_77);  neg_77 = None
        add_183: "f32[1, 48, 1536]" = torch.ops.aten.add.Tensor(exp_25, 1);  exp_25 = None
        div_25: "f32[1, 48, 1536]" = torch.ops.aten.div.Tensor(view_695, add_183);  view_695 = add_183 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_697: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_137, [1, 48, 1536]);  getitem_137 = None
        mul_236: "f32[1, 48, 1536]" = torch.ops.aten.mul.Tensor(div_25, view_697);  div_25 = view_697 = None
        view_698: "f32[48, 1536]" = torch.ops.aten.reshape.default(mul_236, [48, 1536]);  mul_236 = None

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_8: "f32[48, 576]" = torch.ops.aten.addmm.default(view_700, view_698, permute_285);  view_700 = view_698 = permute_285 = None
        view_702: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_8, [1, 48, 576]);  addmm_default_8 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_53: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_702, 2)
        mean_52: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_53, [-1], True);  pow_53 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_185: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_52, 1e-05);  mean_52 = None
        rsqrt_52: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_185);  add_185 = None
        mul_237: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_702, rsqrt_52);  rsqrt_52 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_238: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg235_1, mul_237);  arg235_1 = mul_237 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_703: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_238, [48, 576]);  mul_238 = None

        # No stacktrace found for following nodes
        mm_default_7: "f32[48, 960]" = torch.ops.aten.mm.default(view_703, cat_default_7);  view_703 = cat_default_7 = None
        split_with_sizes_default_7 = torch.ops.aten.split_with_sizes.default(mm_default_7, [192, 576, 192], 1);  mm_default_7 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_134: "f32[48, 192]" = split_with_sizes_default_7[0]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_135: "f32[48, 576]" = split_with_sizes_default_7[1]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_136: "f32[48, 192]" = split_with_sizes_default_7[2];  split_with_sizes_default_7 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_704: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(getitem_135, [1, 48, 576]);  getitem_135 = None
        view_705: "f32[1, 48, 9, 64]" = torch.ops.aten.reshape.default(view_704, [1, 48, -1, 64]);  view_704 = None
        permute_287: "f32[1, 9, 48, 64]" = torch.ops.aten.permute.default(view_705, [0, 2, 1, 3]);  view_705 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_239: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(permute_287, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_109: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_287, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_78: "f32[1, 9, 48, 32]" = torch.ops.aten.neg.default(slice_109);  slice_109 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_108: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_287, 3, 0, 32);  permute_287 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_53: "f32[1, 9, 48, 64]" = torch.ops.aten.cat.default([neg_78, slice_108], -1);  neg_78 = slice_108 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_240: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(cat_53, unsqueeze_13);  cat_53 = None
        add_186: "f32[1, 9, 48, 64]" = torch.ops.aten.add.Tensor(mul_239, mul_240);  mul_239 = mul_240 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_707: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_136, [1, 48, 192]);  getitem_136 = None
        view_708: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_707, [1, 48, -1, 64]);  view_707 = None
        permute_289: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_708, [0, 2, 1, 3]);  view_708 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_241: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(permute_289, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_111: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_289, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_79: "f32[1, 3, 48, 32]" = torch.ops.aten.neg.default(slice_111);  slice_111 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_110: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_289, 3, 0, 32);  permute_289 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_54: "f32[1, 3, 48, 64]" = torch.ops.aten.cat.default([neg_79, slice_110], -1);  neg_79 = slice_110 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_242: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(cat_54, unsqueeze_13);  cat_54 = None
        add_187: "f32[1, 3, 48, 64]" = torch.ops.aten.add.Tensor(mul_241, mul_242);  mul_241 = mul_242 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_118: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(add_187, 2);  add_187 = None
        expand_81: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_118, [1, 3, 3, 48, 64]);  unsqueeze_118 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_54: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_81, memory_format = torch.contiguous_format);  expand_81 = None
        view_712: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_54, [1, 9, 48, 64]);  clone_54 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_710: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_134, [1, 48, 192]);  getitem_134 = None
        view_711: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_710, [1, 48, -1, 64]);  view_710 = None
        permute_291: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_711, [0, 2, 1, 3]);  view_711 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_119: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(permute_291, 2);  permute_291 = None
        expand_82: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_119, [1, 3, 3, 48, 64]);  unsqueeze_119 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_55: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_82, memory_format = torch.contiguous_format);  expand_82 = None
        view_713: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_55, [1, 9, 48, 64]);  clone_55 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_26 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_186, view_712, view_713, expand_5, False, scale = 0.125);  add_186 = view_712 = view_713 = None
        getitem_104: "f32[1, 9, 48, 64]" = _scaled_dot_product_efficient_attention_26[0];  _scaled_dot_product_efficient_attention_26 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        permute_293: "f32[576, 576]" = self._frozen_param458

        # No stacktrace found for following nodes
        cat_default_6: "f32[576, 3072]" = self._frozen_param537

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_718: "f32[48, 576]" = torch.ops.aten.reshape.default(view_702, [48, 576]);  view_702 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_292: "f32[1, 48, 9, 64]" = torch.ops.aten.permute.default(getitem_104, [0, 2, 1, 3]);  getitem_104 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:269 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_715: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(permute_292, [1, 48, -1]);  permute_292 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        view_716: "f32[48, 576]" = torch.ops.aten.reshape.default(view_715, [48, 576]);  view_715 = None

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_7: "f32[48, 576]" = torch.ops.aten.addmm.default(view_718, view_716, permute_293);  view_718 = view_716 = permute_293 = None
        view_720: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_7, [1, 48, 576]);  addmm_default_7 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_54: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_720, 2)
        mean_53: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_54, [-1], True);  pow_54 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_189: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_53, 1e-05);  mean_53 = None
        rsqrt_53: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_189);  add_189 = None
        mul_243: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_720, rsqrt_53);  rsqrt_53 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_244: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg240_1, mul_243);  arg240_1 = mul_243 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_721: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_244, [48, 576]);  mul_244 = None

        # No stacktrace found for following nodes
        mm_default_6: "f32[48, 3072]" = torch.ops.aten.mm.default(view_721, cat_default_6);  view_721 = cat_default_6 = None
        split_with_sizes_default_6 = torch.ops.aten.split_with_sizes.default(mm_default_6, [1536, 1536], 1);  mm_default_6 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        getitem_132: "f32[48, 1536]" = split_with_sizes_default_6[0]
        getitem_133: "f32[48, 1536]" = split_with_sizes_default_6[1];  split_with_sizes_default_6 = None
        permute_296: "f32[1536, 576]" = self._frozen_param461

        # No stacktrace found for following nodes
        cat_default_5: "f32[576, 960]" = self._frozen_param538

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_727: "f32[48, 576]" = torch.ops.aten.reshape.default(view_720, [48, 576]);  view_720 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_722: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_133, [1, 48, 1536]);  getitem_133 = None

        # File: /workspace/work/model/deps/transformers/activations.py:103 in forward, code: return nn.functional.silu(input)
        neg_80: "f32[1, 48, 1536]" = torch.ops.aten.neg.default(view_722)
        exp_26: "f32[1, 48, 1536]" = torch.ops.aten.exp.default(neg_80);  neg_80 = None
        add_190: "f32[1, 48, 1536]" = torch.ops.aten.add.Tensor(exp_26, 1);  exp_26 = None
        div_26: "f32[1, 48, 1536]" = torch.ops.aten.div.Tensor(view_722, add_190);  view_722 = add_190 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_724: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_132, [1, 48, 1536]);  getitem_132 = None
        mul_245: "f32[1, 48, 1536]" = torch.ops.aten.mul.Tensor(div_26, view_724);  div_26 = view_724 = None
        view_725: "f32[48, 1536]" = torch.ops.aten.reshape.default(mul_245, [48, 1536]);  mul_245 = None

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_6: "f32[48, 576]" = torch.ops.aten.addmm.default(view_727, view_725, permute_296);  view_727 = view_725 = permute_296 = None
        view_729: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_6, [1, 48, 576]);  addmm_default_6 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_55: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_729, 2)
        mean_54: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_55, [-1], True);  pow_55 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_192: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_54, 1e-05);  mean_54 = None
        rsqrt_54: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_192);  add_192 = None
        mul_246: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_729, rsqrt_54);  rsqrt_54 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_247: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg244_1, mul_246);  arg244_1 = mul_246 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_730: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_247, [48, 576]);  mul_247 = None

        # No stacktrace found for following nodes
        mm_default_5: "f32[48, 960]" = torch.ops.aten.mm.default(view_730, cat_default_5);  view_730 = cat_default_5 = None
        split_with_sizes_default_5 = torch.ops.aten.split_with_sizes.default(mm_default_5, [192, 576, 192], 1);  mm_default_5 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_129: "f32[48, 192]" = split_with_sizes_default_5[0]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_130: "f32[48, 576]" = split_with_sizes_default_5[1]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_131: "f32[48, 192]" = split_with_sizes_default_5[2];  split_with_sizes_default_5 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_731: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(getitem_130, [1, 48, 576]);  getitem_130 = None
        view_732: "f32[1, 48, 9, 64]" = torch.ops.aten.reshape.default(view_731, [1, 48, -1, 64]);  view_731 = None
        permute_298: "f32[1, 9, 48, 64]" = torch.ops.aten.permute.default(view_732, [0, 2, 1, 3]);  view_732 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_248: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(permute_298, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_113: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_298, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_81: "f32[1, 9, 48, 32]" = torch.ops.aten.neg.default(slice_113);  slice_113 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_112: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_298, 3, 0, 32);  permute_298 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_55: "f32[1, 9, 48, 64]" = torch.ops.aten.cat.default([neg_81, slice_112], -1);  neg_81 = slice_112 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_249: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(cat_55, unsqueeze_13);  cat_55 = None
        add_193: "f32[1, 9, 48, 64]" = torch.ops.aten.add.Tensor(mul_248, mul_249);  mul_248 = mul_249 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_734: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_131, [1, 48, 192]);  getitem_131 = None
        view_735: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_734, [1, 48, -1, 64]);  view_734 = None
        permute_300: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_735, [0, 2, 1, 3]);  view_735 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_250: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(permute_300, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_115: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_300, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_82: "f32[1, 3, 48, 32]" = torch.ops.aten.neg.default(slice_115);  slice_115 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_114: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_300, 3, 0, 32);  permute_300 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_56: "f32[1, 3, 48, 64]" = torch.ops.aten.cat.default([neg_82, slice_114], -1);  neg_82 = slice_114 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_251: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(cat_56, unsqueeze_13);  cat_56 = None
        add_194: "f32[1, 3, 48, 64]" = torch.ops.aten.add.Tensor(mul_250, mul_251);  mul_250 = mul_251 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_122: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(add_194, 2);  add_194 = None
        expand_84: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_122, [1, 3, 3, 48, 64]);  unsqueeze_122 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_56: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_84, memory_format = torch.contiguous_format);  expand_84 = None
        view_739: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_56, [1, 9, 48, 64]);  clone_56 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_737: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_129, [1, 48, 192]);  getitem_129 = None
        view_738: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_737, [1, 48, -1, 64]);  view_737 = None
        permute_302: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_738, [0, 2, 1, 3]);  view_738 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_123: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(permute_302, 2);  permute_302 = None
        expand_85: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_123, [1, 3, 3, 48, 64]);  unsqueeze_123 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_57: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_85, memory_format = torch.contiguous_format);  expand_85 = None
        view_740: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_57, [1, 9, 48, 64]);  clone_57 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_27 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_193, view_739, view_740, expand_5, False, scale = 0.125);  add_193 = view_739 = view_740 = None
        getitem_108: "f32[1, 9, 48, 64]" = _scaled_dot_product_efficient_attention_27[0];  _scaled_dot_product_efficient_attention_27 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        permute_304: "f32[576, 576]" = self._frozen_param465

        # No stacktrace found for following nodes
        cat_default_4: "f32[576, 3072]" = self._frozen_param539

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_745: "f32[48, 576]" = torch.ops.aten.reshape.default(view_729, [48, 576]);  view_729 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_303: "f32[1, 48, 9, 64]" = torch.ops.aten.permute.default(getitem_108, [0, 2, 1, 3]);  getitem_108 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:269 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_742: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(permute_303, [1, 48, -1]);  permute_303 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        view_743: "f32[48, 576]" = torch.ops.aten.reshape.default(view_742, [48, 576]);  view_742 = None

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_5: "f32[48, 576]" = torch.ops.aten.addmm.default(view_745, view_743, permute_304);  view_745 = view_743 = permute_304 = None
        view_747: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_5, [1, 48, 576]);  addmm_default_5 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_56: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_747, 2)
        mean_55: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_56, [-1], True);  pow_56 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_196: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_55, 1e-05);  mean_55 = None
        rsqrt_55: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_196);  add_196 = None
        mul_252: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_747, rsqrt_55);  rsqrt_55 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_253: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg249_1, mul_252);  arg249_1 = mul_252 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_748: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_253, [48, 576]);  mul_253 = None

        # No stacktrace found for following nodes
        mm_default_4: "f32[48, 3072]" = torch.ops.aten.mm.default(view_748, cat_default_4);  view_748 = cat_default_4 = None
        split_with_sizes_default_4 = torch.ops.aten.split_with_sizes.default(mm_default_4, [1536, 1536], 1);  mm_default_4 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        getitem_127: "f32[48, 1536]" = split_with_sizes_default_4[0]
        getitem_128: "f32[48, 1536]" = split_with_sizes_default_4[1];  split_with_sizes_default_4 = None
        permute_307: "f32[1536, 576]" = self._frozen_param468

        # No stacktrace found for following nodes
        cat_default_3: "f32[576, 960]" = self._frozen_param540

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_754: "f32[48, 576]" = torch.ops.aten.reshape.default(view_747, [48, 576]);  view_747 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_749: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_128, [1, 48, 1536]);  getitem_128 = None

        # File: /workspace/work/model/deps/transformers/activations.py:103 in forward, code: return nn.functional.silu(input)
        neg_83: "f32[1, 48, 1536]" = torch.ops.aten.neg.default(view_749)
        exp_27: "f32[1, 48, 1536]" = torch.ops.aten.exp.default(neg_83);  neg_83 = None
        add_197: "f32[1, 48, 1536]" = torch.ops.aten.add.Tensor(exp_27, 1);  exp_27 = None
        div_27: "f32[1, 48, 1536]" = torch.ops.aten.div.Tensor(view_749, add_197);  view_749 = add_197 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_751: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_127, [1, 48, 1536]);  getitem_127 = None
        mul_254: "f32[1, 48, 1536]" = torch.ops.aten.mul.Tensor(div_27, view_751);  div_27 = view_751 = None
        view_752: "f32[48, 1536]" = torch.ops.aten.reshape.default(mul_254, [48, 1536]);  mul_254 = None

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_4: "f32[48, 576]" = torch.ops.aten.addmm.default(view_754, view_752, permute_307);  view_754 = view_752 = permute_307 = None
        view_756: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_4, [1, 48, 576]);  addmm_default_4 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_57: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_756, 2)
        mean_56: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_57, [-1], True);  pow_57 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_199: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_56, 1e-05);  mean_56 = None
        rsqrt_56: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_199);  add_199 = None
        mul_255: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_756, rsqrt_56);  rsqrt_56 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_256: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg253_1, mul_255);  arg253_1 = mul_255 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_757: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_256, [48, 576]);  mul_256 = None

        # No stacktrace found for following nodes
        mm_default_3: "f32[48, 960]" = torch.ops.aten.mm.default(view_757, cat_default_3);  view_757 = cat_default_3 = None
        split_with_sizes_default_3 = torch.ops.aten.split_with_sizes.default(mm_default_3, [192, 576, 192], 1);  mm_default_3 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_124: "f32[48, 192]" = split_with_sizes_default_3[0]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_125: "f32[48, 576]" = split_with_sizes_default_3[1]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_126: "f32[48, 192]" = split_with_sizes_default_3[2];  split_with_sizes_default_3 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_758: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(getitem_125, [1, 48, 576]);  getitem_125 = None
        view_759: "f32[1, 48, 9, 64]" = torch.ops.aten.reshape.default(view_758, [1, 48, -1, 64]);  view_758 = None
        permute_309: "f32[1, 9, 48, 64]" = torch.ops.aten.permute.default(view_759, [0, 2, 1, 3]);  view_759 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_257: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(permute_309, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_117: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_309, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_84: "f32[1, 9, 48, 32]" = torch.ops.aten.neg.default(slice_117);  slice_117 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_116: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_309, 3, 0, 32);  permute_309 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_57: "f32[1, 9, 48, 64]" = torch.ops.aten.cat.default([neg_84, slice_116], -1);  neg_84 = slice_116 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_258: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(cat_57, unsqueeze_13);  cat_57 = None
        add_200: "f32[1, 9, 48, 64]" = torch.ops.aten.add.Tensor(mul_257, mul_258);  mul_257 = mul_258 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_761: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_126, [1, 48, 192]);  getitem_126 = None
        view_762: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_761, [1, 48, -1, 64]);  view_761 = None
        permute_311: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_762, [0, 2, 1, 3]);  view_762 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_259: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(permute_311, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_119: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_311, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_85: "f32[1, 3, 48, 32]" = torch.ops.aten.neg.default(slice_119);  slice_119 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_118: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_311, 3, 0, 32);  permute_311 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_58: "f32[1, 3, 48, 64]" = torch.ops.aten.cat.default([neg_85, slice_118], -1);  neg_85 = slice_118 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_260: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(cat_58, unsqueeze_13);  cat_58 = None
        add_201: "f32[1, 3, 48, 64]" = torch.ops.aten.add.Tensor(mul_259, mul_260);  mul_259 = mul_260 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_126: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(add_201, 2);  add_201 = None
        expand_87: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_126, [1, 3, 3, 48, 64]);  unsqueeze_126 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_58: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_87, memory_format = torch.contiguous_format);  expand_87 = None
        view_766: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_58, [1, 9, 48, 64]);  clone_58 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_764: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_124, [1, 48, 192]);  getitem_124 = None
        view_765: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_764, [1, 48, -1, 64]);  view_764 = None
        permute_313: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_765, [0, 2, 1, 3]);  view_765 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_127: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(permute_313, 2);  permute_313 = None
        expand_88: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_127, [1, 3, 3, 48, 64]);  unsqueeze_127 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_59: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_88, memory_format = torch.contiguous_format);  expand_88 = None
        view_767: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_59, [1, 9, 48, 64]);  clone_59 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_28 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_200, view_766, view_767, expand_5, False, scale = 0.125);  add_200 = view_766 = view_767 = None
        getitem_112: "f32[1, 9, 48, 64]" = _scaled_dot_product_efficient_attention_28[0];  _scaled_dot_product_efficient_attention_28 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        permute_315: "f32[576, 576]" = self._frozen_param472

        # No stacktrace found for following nodes
        cat_default_2: "f32[576, 3072]" = self._frozen_param541

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_772: "f32[48, 576]" = torch.ops.aten.reshape.default(view_756, [48, 576]);  view_756 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_314: "f32[1, 48, 9, 64]" = torch.ops.aten.permute.default(getitem_112, [0, 2, 1, 3]);  getitem_112 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:269 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_769: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(permute_314, [1, 48, -1]);  permute_314 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        view_770: "f32[48, 576]" = torch.ops.aten.reshape.default(view_769, [48, 576]);  view_769 = None

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_3: "f32[48, 576]" = torch.ops.aten.addmm.default(view_772, view_770, permute_315);  view_772 = view_770 = permute_315 = None
        view_774: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_3, [1, 48, 576]);  addmm_default_3 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_58: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_774, 2)
        mean_57: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_58, [-1], True);  pow_58 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_203: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_57, 1e-05);  mean_57 = None
        rsqrt_57: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_203);  add_203 = None
        mul_261: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_774, rsqrt_57);  rsqrt_57 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_262: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg258_1, mul_261);  arg258_1 = mul_261 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_775: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_262, [48, 576]);  mul_262 = None

        # No stacktrace found for following nodes
        mm_default_2: "f32[48, 3072]" = torch.ops.aten.mm.default(view_775, cat_default_2);  view_775 = cat_default_2 = None
        split_with_sizes_default_2 = torch.ops.aten.split_with_sizes.default(mm_default_2, [1536, 1536], 1);  mm_default_2 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        getitem_122: "f32[48, 1536]" = split_with_sizes_default_2[0]
        getitem_123: "f32[48, 1536]" = split_with_sizes_default_2[1];  split_with_sizes_default_2 = None
        permute_318: "f32[1536, 576]" = self._frozen_param475

        # No stacktrace found for following nodes
        cat_default_1: "f32[576, 960]" = self._frozen_param542

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_781: "f32[48, 576]" = torch.ops.aten.reshape.default(view_774, [48, 576]);  view_774 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_776: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_123, [1, 48, 1536]);  getitem_123 = None

        # File: /workspace/work/model/deps/transformers/activations.py:103 in forward, code: return nn.functional.silu(input)
        neg_86: "f32[1, 48, 1536]" = torch.ops.aten.neg.default(view_776)
        exp_28: "f32[1, 48, 1536]" = torch.ops.aten.exp.default(neg_86);  neg_86 = None
        add_204: "f32[1, 48, 1536]" = torch.ops.aten.add.Tensor(exp_28, 1);  exp_28 = None
        div_28: "f32[1, 48, 1536]" = torch.ops.aten.div.Tensor(view_776, add_204);  view_776 = add_204 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_778: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_122, [1, 48, 1536]);  getitem_122 = None
        mul_263: "f32[1, 48, 1536]" = torch.ops.aten.mul.Tensor(div_28, view_778);  div_28 = view_778 = None
        view_779: "f32[48, 1536]" = torch.ops.aten.reshape.default(mul_263, [48, 1536]);  mul_263 = None

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_2: "f32[48, 576]" = torch.ops.aten.addmm.default(view_781, view_779, permute_318);  view_781 = view_779 = permute_318 = None
        view_783: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_2, [1, 48, 576]);  addmm_default_2 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_59: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_783, 2)
        mean_58: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_59, [-1], True);  pow_59 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_206: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_58, 1e-05);  mean_58 = None
        rsqrt_58: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_206);  add_206 = None
        mul_264: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_783, rsqrt_58);  rsqrt_58 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_265: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg262_1, mul_264);  arg262_1 = mul_264 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_784: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_265, [48, 576]);  mul_265 = None

        # No stacktrace found for following nodes
        mm_default_1: "f32[48, 960]" = torch.ops.aten.mm.default(view_784, cat_default_1);  view_784 = cat_default_1 = None
        split_with_sizes_default_1 = torch.ops.aten.split_with_sizes.default(mm_default_1, [192, 576, 192], 1);  mm_default_1 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_119: "f32[48, 192]" = split_with_sizes_default_1[0]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_120: "f32[48, 576]" = split_with_sizes_default_1[1]

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        getitem_121: "f32[48, 192]" = split_with_sizes_default_1[2];  split_with_sizes_default_1 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:244 in forward, code: query_states = self.q_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_785: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(getitem_120, [1, 48, 576]);  getitem_120 = None
        view_786: "f32[1, 48, 9, 64]" = torch.ops.aten.reshape.default(view_785, [1, 48, -1, 64]);  view_785 = None
        permute_320: "f32[1, 9, 48, 64]" = torch.ops.aten.permute.default(view_786, [0, 2, 1, 3]);  view_786 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_266: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(permute_320, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_121: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_320, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_87: "f32[1, 9, 48, 32]" = torch.ops.aten.neg.default(slice_121);  slice_121 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_120: "f32[1, 9, 48, 32]" = torch.ops.aten.slice.Tensor(permute_320, 3, 0, 32);  permute_320 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_59: "f32[1, 9, 48, 64]" = torch.ops.aten.cat.default([neg_87, slice_120], -1);  neg_87 = slice_120 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:147 in apply_rotary_pos_emb, code: q_embed = (q * cos) + (rotate_half(q) * sin)
        mul_267: "f32[1, 9, 48, 64]" = torch.ops.aten.mul.Tensor(cat_59, unsqueeze_13);  cat_59 = None
        add_207: "f32[1, 9, 48, 64]" = torch.ops.aten.add.Tensor(mul_266, mul_267);  mul_266 = mul_267 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:245 in forward, code: key_states = self.k_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_788: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_121, [1, 48, 192]);  getitem_121 = None
        view_789: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_788, [1, 48, -1, 64]);  view_788 = None
        permute_322: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_789, [0, 2, 1, 3]);  view_789 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_268: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(permute_322, unsqueeze_12);  unsqueeze_12 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:122 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_123: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_322, 3, 32, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_88: "f32[1, 3, 48, 32]" = torch.ops.aten.neg.default(slice_123);  slice_123 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:121 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_122: "f32[1, 3, 48, 32]" = torch.ops.aten.slice.Tensor(permute_322, 3, 0, 32);  permute_322 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:123 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_60: "f32[1, 3, 48, 64]" = torch.ops.aten.cat.default([neg_88, slice_122], -1);  neg_88 = slice_122 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:148 in apply_rotary_pos_emb, code: k_embed = (k * cos) + (rotate_half(k) * sin)
        mul_269: "f32[1, 3, 48, 64]" = torch.ops.aten.mul.Tensor(cat_60, unsqueeze_13);  cat_60 = unsqueeze_13 = None
        add_208: "f32[1, 3, 48, 64]" = torch.ops.aten.add.Tensor(mul_268, mul_269);  mul_268 = mul_269 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_130: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(add_208, 2);  add_208 = None
        expand_90: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_130, [1, 3, 3, 48, 64]);  unsqueeze_130 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_60: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_90, memory_format = torch.contiguous_format);  expand_90 = None
        view_793: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_60, [1, 9, 48, 64]);  clone_60 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:246 in forward, code: value_states = self.v_proj(hidden_states).view(hidden_shape).transpose(1, 2)
        view_791: "f32[1, 48, 192]" = torch.ops.aten.reshape.default(getitem_119, [1, 48, 192]);  getitem_119 = None
        view_792: "f32[1, 48, 3, 64]" = torch.ops.aten.reshape.default(view_791, [1, 48, -1, 64]);  view_791 = None
        permute_324: "f32[1, 3, 48, 64]" = torch.ops.aten.permute.default(view_792, [0, 2, 1, 3]);  view_792 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:27 in repeat_kv, code: hidden_states = hidden_states[:, :, None, :, :].expand(batch, num_key_value_heads, n_rep, slen, head_dim)
        unsqueeze_131: "f32[1, 3, 1, 48, 64]" = torch.ops.aten.unsqueeze.default(permute_324, 2);  permute_324 = None
        expand_91: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.expand.default(unsqueeze_131, [1, 3, 3, 48, 64]);  unsqueeze_131 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:28 in repeat_kv, code: return hidden_states.reshape(batch, num_key_value_heads * n_rep, slen, head_dim)
        clone_61: "f32[1, 3, 3, 48, 64]" = torch.ops.aten.clone.default(expand_91, memory_format = torch.contiguous_format);  expand_91 = None
        view_794: "f32[1, 9, 48, 64]" = torch.ops.aten.reshape.default(clone_61, [1, 9, 48, 64]);  clone_61 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_29 = torch.ops.aten._scaled_dot_product_efficient_attention.default(add_207, view_793, view_794, expand_5, False, scale = 0.125);  add_207 = view_793 = view_794 = expand_5 = None
        getitem_116: "f32[1, 9, 48, 64]" = _scaled_dot_product_efficient_attention_29[0];  _scaled_dot_product_efficient_attention_29 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        permute_326: "f32[576, 576]" = self._frozen_param479

        # No stacktrace found for following nodes
        cat_default: "f32[576, 3072]" = self._frozen_param543

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_799: "f32[48, 576]" = torch.ops.aten.reshape.default(view_783, [48, 576]);  view_783 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_325: "f32[1, 48, 9, 64]" = torch.ops.aten.permute.default(getitem_116, [0, 2, 1, 3]);  getitem_116 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:269 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_796: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(permute_325, [1, 48, -1]);  permute_325 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:270 in forward, code: attn_output = self.o_proj(attn_output)
        view_797: "f32[48, 576]" = torch.ops.aten.reshape.default(view_796, [48, 576]);  view_796 = None

        # File: <residual_LlamaDecoderLayer>:24 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default_1: "f32[48, 576]" = torch.ops.aten.addmm.default(view_799, view_797, permute_326);  view_799 = view_797 = permute_326 = None
        view_801: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default_1, [1, 48, 576]);  addmm_default_1 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_60: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_801, 2)
        mean_59: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_60, [-1], True);  pow_60 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_210: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_59, 1e-05);  mean_59 = None
        rsqrt_59: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_210);  add_210 = None
        mul_270: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_801, rsqrt_59);  rsqrt_59 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_271: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg267_1, mul_270);  arg267_1 = mul_270 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_802: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_271, [48, 576]);  mul_271 = None

        # No stacktrace found for following nodes
        mm_default: "f32[48, 3072]" = torch.ops.aten.mm.default(view_802, cat_default);  view_802 = cat_default = None
        split_with_sizes_default = torch.ops.aten.split_with_sizes.default(mm_default, [1536, 1536], 1);  mm_default = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        getitem_117: "f32[48, 1536]" = split_with_sizes_default[0]
        getitem_118: "f32[48, 1536]" = split_with_sizes_default[1];  split_with_sizes_default = None
        permute_329: "f32[1536, 576]" = self._frozen_param482

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:471 in forward, code: logits = self.lm_head(hidden_states)
        permute_330: "f32[576, 49152]" = self._frozen_param483

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        view_808: "f32[48, 576]" = torch.ops.aten.reshape.default(view_801, [48, 576]);  view_801 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_803: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_118, [1, 48, 1536]);  getitem_118 = None

        # File: /workspace/work/model/deps/transformers/activations.py:103 in forward, code: return nn.functional.silu(input)
        neg_89: "f32[1, 48, 1536]" = torch.ops.aten.neg.default(view_803)
        exp_29: "f32[1, 48, 1536]" = torch.ops.aten.exp.default(neg_89);  neg_89 = None
        add_211: "f32[1, 48, 1536]" = torch.ops.aten.add.Tensor(exp_29, 1);  exp_29 = None
        div_29: "f32[1, 48, 1536]" = torch.ops.aten.div.Tensor(view_803, add_211);  view_803 = add_211 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:164 in forward, code: down_proj = self.down_proj(self.act_fn(self.gate_proj(x)) * self.up_proj(x))
        view_805: "f32[1, 48, 1536]" = torch.ops.aten.reshape.default(getitem_117, [1, 48, 1536]);  getitem_117 = None
        mul_272: "f32[1, 48, 1536]" = torch.ops.aten.mul.Tensor(div_29, view_805);  div_29 = view_805 = None
        view_806: "f32[48, 1536]" = torch.ops.aten.reshape.default(mul_272, [48, 1536]);  mul_272 = None

        # File: <residual_LlamaDecoderLayer>:30 in forward, code: hidden_states = (residual.flatten(0,1) + hidden_states.flatten(0,1)).reshape_as(residual)
        addmm_default: "f32[48, 576]" = torch.ops.aten.addmm.default(view_808, view_806, permute_329);  view_808 = view_806 = permute_329 = None
        view_810: "f32[1, 48, 576]" = torch.ops.aten.reshape.default(addmm_default, [1, 48, 576]);  addmm_default = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:65 in forward, code: variance = hidden_states.pow(2).mean(-1, keepdim=True)
        pow_61: "f32[1, 48, 576]" = torch.ops.aten.pow.Tensor_Scalar(view_810, 2)
        mean_60: "f32[1, 48, 1]" = torch.ops.aten.mean.dim(pow_61, [-1], True);  pow_61 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:66 in forward, code: hidden_states = hidden_states * torch.rsqrt(variance + self.variance_epsilon)
        add_213: "f32[1, 48, 1]" = torch.ops.aten.add.Tensor(mean_60, 1e-05);  mean_60 = None
        rsqrt_60: "f32[1, 48, 1]" = torch.ops.aten.rsqrt.default(add_213);  add_213 = None
        mul_273: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(view_810, rsqrt_60);  view_810 = rsqrt_60 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:67 in forward, code: return self.weight * hidden_states.to(input_dtype)
        mul_274: "f32[1, 48, 576]" = torch.ops.aten.mul.Tensor(arg271_1, mul_273);  arg271_1 = mul_273 = None

        # File: /workspace/work/model/deps/transformers/models/llama/modeling_llama.py:471 in forward, code: logits = self.lm_head(hidden_states)
        view_811: "f32[48, 576]" = torch.ops.aten.reshape.default(mul_274, [48, 576]);  mul_274 = None
        mm_210: "f32[48, 49152]" = torch.ops.aten.mm.default(view_811, permute_330);  view_811 = permute_330 = None
        view_812: "f32[1, 48, 49152]" = torch.ops.aten.reshape.default(mm_210, [1, 48, 49152]);  mm_210 = None
        return (view_812,)
