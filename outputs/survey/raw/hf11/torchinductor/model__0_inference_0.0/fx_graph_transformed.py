class <lambda>(torch.nn.Module):
    def forward(self, arg77_1: "i64[2, 32]"):
        # No stacktrace found for following nodes
        arg0_1: "f32[50304, 512]" = self._frozen_param0
        arg1_1: "f32[512]" = self._frozen_param1
        arg2_1: "f32[512]" = self._frozen_param2
        arg4_1: "f32[1536]" = self._frozen_param4
        arg6_1: "f32[512]" = self._frozen_param6
        arg7_1: "f32[512]" = self._frozen_param7
        arg8_1: "f32[512]" = self._frozen_param8
        arg10_1: "f32[2048]" = self._frozen_param10
        arg12_1: "f32[512]" = self._frozen_param12
        arg13_1: "f32[512]" = self._frozen_param13
        arg14_1: "f32[512]" = self._frozen_param14
        arg16_1: "f32[1536]" = self._frozen_param16
        arg18_1: "f32[512]" = self._frozen_param18
        arg19_1: "f32[512]" = self._frozen_param19
        arg20_1: "f32[512]" = self._frozen_param20
        arg22_1: "f32[2048]" = self._frozen_param22
        arg24_1: "f32[512]" = self._frozen_param24
        arg25_1: "f32[512]" = self._frozen_param25
        arg26_1: "f32[512]" = self._frozen_param26
        arg28_1: "f32[1536]" = self._frozen_param28
        arg30_1: "f32[512]" = self._frozen_param30
        arg31_1: "f32[512]" = self._frozen_param31
        arg32_1: "f32[512]" = self._frozen_param32
        arg34_1: "f32[2048]" = self._frozen_param34
        arg36_1: "f32[512]" = self._frozen_param36
        arg37_1: "f32[512]" = self._frozen_param37
        arg38_1: "f32[512]" = self._frozen_param38
        arg40_1: "f32[1536]" = self._frozen_param40
        arg42_1: "f32[512]" = self._frozen_param42
        arg43_1: "f32[512]" = self._frozen_param43
        arg44_1: "f32[512]" = self._frozen_param44
        arg46_1: "f32[2048]" = self._frozen_param46
        arg48_1: "f32[512]" = self._frozen_param48
        arg49_1: "f32[512]" = self._frozen_param49
        arg50_1: "f32[512]" = self._frozen_param50
        arg52_1: "f32[1536]" = self._frozen_param52
        arg54_1: "f32[512]" = self._frozen_param54
        arg55_1: "f32[512]" = self._frozen_param55
        arg56_1: "f32[512]" = self._frozen_param56
        arg58_1: "f32[2048]" = self._frozen_param58
        arg60_1: "f32[512]" = self._frozen_param60
        arg61_1: "f32[512]" = self._frozen_param61
        arg62_1: "f32[512]" = self._frozen_param62
        arg64_1: "f32[1536]" = self._frozen_param64
        arg66_1: "f32[512]" = self._frozen_param66
        arg67_1: "f32[512]" = self._frozen_param67
        arg68_1: "f32[512]" = self._frozen_param68
        arg70_1: "f32[2048]" = self._frozen_param70
        arg72_1: "f32[512]" = self._frozen_param72
        arg73_1: "f32[512]" = self._frozen_param73
        arg74_1: "f32[512]" = self._frozen_param74
        arg76_1: "f32[8]" = self._frozen_param76

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:326 in forward, code: inputs_embeds = self.embed_in(input_ids)
        embedding: "f32[2, 32, 512]" = torch.ops.aten.embedding.default(arg0_1, arg77_1);  arg0_1 = arg77_1 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:250 in forward, code: self.input_layernorm(hidden_states),
        var_mean = torch.ops.aten.var_mean.correction(embedding, [2], correction = 0, keepdim = True)
        getitem: "f32[2, 32, 1]" = var_mean[0]
        getitem_1: "f32[2, 32, 1]" = var_mean[1];  var_mean = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:195 in forward, code: qkv = self.query_key_value(hidden_states).view(hidden_shape).transpose(1, 2)
        permute: "f32[512, 1536]" = self._frozen_param77

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:250 in forward, code: self.input_layernorm(hidden_states),
        sub_2: "f32[2, 32, 512]" = torch.ops.aten.sub.Tensor(embedding, getitem_1);  getitem_1 = None
        add_3: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem, 1e-05);  getitem = None
        rsqrt: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_3);  add_3 = None
        mul_3: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(sub_2, rsqrt);  sub_2 = rsqrt = None
        mul_4: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_3, arg1_1);  arg1_1 = None
        add_4: "f32[2, 32, 512]" = torch.ops.aten.add.Tensor(mul_4, arg2_1);  mul_4 = arg2_1 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:195 in forward, code: qkv = self.query_key_value(hidden_states).view(hidden_shape).transpose(1, 2)
        view_1: "f32[64, 512]" = torch.ops.aten.reshape.default(add_4, [64, 512]);  add_4 = None
        addmm: "f32[64, 1536]" = torch.ops.aten.addmm.default(arg4_1, view_1, permute);  arg4_1 = view_1 = permute = None
        view_2: "f32[2, 32, 1536]" = torch.ops.aten.reshape.default(addmm, [2, 32, 1536]);  addmm = None
        view_3: "f32[2, 32, 8, 192]" = torch.ops.aten.reshape.default(view_2, [2, 32, -1, 192]);  view_2 = None
        permute_1: "f32[2, 8, 32, 192]" = torch.ops.aten.permute.default(view_3, [0, 2, 1, 3]);  view_3 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:196 in forward, code: query_states, key_states, value_states = qkv.chunk(3, dim=-1)
        split = torch.ops.aten.split.Tensor(permute_1, 64, -1);  permute_1 = None
        getitem_2: "f32[2, 8, 32, 64]" = split[0]
        getitem_3: "f32[2, 8, 32, 64]" = split[1]
        getitem_4: "f32[2, 8, 32, 64]" = split[2];  split = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:130 in apply_rotary_pos_emb, code: q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
        slice_4: "f32[2, 8, 32, 16]" = torch.ops.aten.slice.Tensor(getitem_2, 3, 0, 16)

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:333 in forward, code: position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
        iota: "i64[32]" = torch.ops.prims.iota.default(32, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:334 in forward, code: position_ids = position_ids.unsqueeze(0)
        unsqueeze: "i64[1, 32]" = torch.ops.aten.unsqueeze.default(iota, 0);  iota = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:92 in forward, code: freqs = position_ids[..., None].float() * self.inv_freq.to(device=x.device, dtype=torch.float)
        unsqueeze_10: "i64[1, 32, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze, 2)
        convert_element_type: "f32[1, 32, 1]" = torch.ops.prims.convert_element_type.default(unsqueeze_10, torch.float32);  unsqueeze_10 = None
        mul: "f32[1, 32, 8]" = torch.ops.aten.mul.Tensor(convert_element_type, arg76_1);  convert_element_type = arg76_1 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:93 in forward, code: emb = torch.cat((freqs, freqs), dim=-1)
        unsqueeze_11: "f32[1, 32, 1, 8]" = torch.ops.aten.unsqueeze.default(mul, 2);  mul = None
        expand_3: "f32[1, 32, 2, 8]" = torch.ops.aten.expand.default(unsqueeze_11, [1, 32, 2, 8]);  unsqueeze_11 = None
        clone: "f32[1, 32, 2, 8]" = torch.ops.aten.clone.default(expand_3, memory_format = torch.contiguous_format);  expand_3 = None
        view: "f32[1, 32, 16]" = torch.ops.aten.reshape.default(clone, [1, 32, 16]);  clone = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:94 in forward, code: cos = emb.cos() * self.attention_scaling
        cos: "f32[1, 32, 16]" = torch.ops.aten.cos.default(view)

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:125 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        unsqueeze_12: "f32[1, 1, 32, 16]" = torch.ops.aten.unsqueeze.default(cos, 1);  cos = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:134 in apply_rotary_pos_emb, code: q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
        mul_5: "f32[2, 8, 32, 16]" = torch.ops.aten.mul.Tensor(slice_4, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:103 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_9: "f32[2, 8, 32, 8]" = torch.ops.aten.slice.Tensor(slice_4, 3, 8, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:104 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg: "f32[2, 8, 32, 8]" = torch.ops.aten.neg.default(slice_9);  slice_9 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:102 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_8: "f32[2, 8, 32, 8]" = torch.ops.aten.slice.Tensor(slice_4, 3, 0, 8);  slice_4 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:104 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_1: "f32[2, 8, 32, 16]" = torch.ops.aten.cat.default([neg, slice_8], -1);  neg = slice_8 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:95 in forward, code: sin = emb.sin() * self.attention_scaling
        sin: "f32[1, 32, 16]" = torch.ops.aten.sin.default(view);  view = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:126 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        unsqueeze_13: "f32[1, 1, 32, 16]" = torch.ops.aten.unsqueeze.default(sin, 1);  sin = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:134 in apply_rotary_pos_emb, code: q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
        mul_6: "f32[2, 8, 32, 16]" = torch.ops.aten.mul.Tensor(cat_1, unsqueeze_13);  cat_1 = None
        add_5: "f32[2, 8, 32, 16]" = torch.ops.aten.add.Tensor(mul_5, mul_6);  mul_5 = mul_6 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:130 in apply_rotary_pos_emb, code: q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
        slice_5: "f32[2, 8, 32, 48]" = torch.ops.aten.slice.Tensor(getitem_2, 3, 16, 9223372036854775807);  getitem_2 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:138 in apply_rotary_pos_emb, code: q_embed = torch.cat([q_embed, q_pass], dim=-1)
        cat_3: "f32[2, 8, 32, 64]" = torch.ops.aten.cat.default([add_5, slice_5], -1);  add_5 = slice_5 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:131 in apply_rotary_pos_emb, code: k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
        slice_6: "f32[2, 8, 32, 16]" = torch.ops.aten.slice.Tensor(getitem_3, 3, 0, 16)

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:135 in apply_rotary_pos_emb, code: k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)
        mul_7: "f32[2, 8, 32, 16]" = torch.ops.aten.mul.Tensor(slice_6, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:103 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_11: "f32[2, 8, 32, 8]" = torch.ops.aten.slice.Tensor(slice_6, 3, 8, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:104 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_1: "f32[2, 8, 32, 8]" = torch.ops.aten.neg.default(slice_11);  slice_11 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:102 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_10: "f32[2, 8, 32, 8]" = torch.ops.aten.slice.Tensor(slice_6, 3, 0, 8);  slice_6 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:104 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_2: "f32[2, 8, 32, 16]" = torch.ops.aten.cat.default([neg_1, slice_10], -1);  neg_1 = slice_10 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:135 in apply_rotary_pos_emb, code: k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)
        mul_8: "f32[2, 8, 32, 16]" = torch.ops.aten.mul.Tensor(cat_2, unsqueeze_13);  cat_2 = None
        add_6: "f32[2, 8, 32, 16]" = torch.ops.aten.add.Tensor(mul_7, mul_8);  mul_7 = mul_8 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:131 in apply_rotary_pos_emb, code: k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
        slice_7: "f32[2, 8, 32, 48]" = torch.ops.aten.slice.Tensor(getitem_3, 3, 16, 9223372036854775807);  getitem_3 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:139 in apply_rotary_pos_emb, code: k_embed = torch.cat([k_embed, k_pass], dim=-1)
        cat_4: "f32[2, 8, 32, 64]" = torch.ops.aten.cat.default([add_6, slice_7], -1);  add_6 = slice_7 = None

        # File: /workspace/work/model/deps/transformers/masking_utils.py:52 in and_mask, code: result = q_idx.new_ones((), dtype=torch.bool)
        full_default: "b8[]" = torch.ops.aten.full.default([], True, dtype = torch.bool, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # File: /workspace/work/model/deps/transformers/masking_utils.py:869 in _preprocess_mask_arguments, code: position_ids = position_ids.expand(batch_size, -1)
        expand: "i64[2, 32]" = torch.ops.aten.expand.default(unsqueeze, [2, -1])

        # File: /workspace/work/model/deps/transformers/masking_utils.py:528 in sdpa_mask, code: batch_arange = torch.arange(batch_size, device=device)
        iota_1: "i64[2]" = torch.ops.prims.iota.default(2, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)

        # File: /workspace/work/model/deps/transformers/masking_utils.py:388 in _non_vmap_expansion_sdpa, code: batch_indices = batch_indices[:, None, None, None]
        unsqueeze_1: "i64[2, 1]" = torch.ops.aten.unsqueeze.default(iota_1, 1);  iota_1 = None
        unsqueeze_2: "i64[2, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_1, 2);  unsqueeze_1 = None
        unsqueeze_3: "i64[2, 1, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_2, 3);  unsqueeze_2 = None

        # File: /workspace/work/model/deps/transformers/masking_utils.py:390 in _non_vmap_expansion_sdpa, code: q_indices = q_indices[None, None, :, None]
        unsqueeze_5: "i64[1, 1, 32]" = torch.ops.aten.unsqueeze.default(unsqueeze, 1);  unsqueeze = None

        # File: /workspace/work/model/deps/transformers/masking_utils.py:391 in _non_vmap_expansion_sdpa, code: kv_indices = kv_indices[None, None, None, :]
        unsqueeze_9: "i64[1, 1, 1, 32]" = torch.ops.aten.unsqueeze.default(unsqueeze_5, 2)

        # File: /workspace/work/model/deps/transformers/masking_utils.py:205 in inner_mask, code: return mask_function(batch_idx, head_idx, position_ids[batch_idx, q_idx], position_ids[batch_idx, kv_idx])
        index_1: "i64[2, 1, 1, 32]" = torch.ops.aten.index.Tensor(expand, [unsqueeze_3, unsqueeze_9])

        # File: /workspace/work/model/deps/transformers/masking_utils.py:390 in _non_vmap_expansion_sdpa, code: q_indices = q_indices[None, None, :, None]
        unsqueeze_6: "i64[1, 1, 32, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_5, 3);  unsqueeze_5 = None

        # File: /workspace/work/model/deps/transformers/masking_utils.py:205 in inner_mask, code: return mask_function(batch_idx, head_idx, position_ids[batch_idx, q_idx], position_ids[batch_idx, kv_idx])
        index: "i64[2, 1, 32, 1]" = torch.ops.aten.index.Tensor(expand, [unsqueeze_3, unsqueeze_6])

        # File: /workspace/work/model/deps/transformers/masking_utils.py:78 in causal_mask_function, code: return kv_idx <= q_idx
        le: "b8[2, 1, 32, 32]" = torch.ops.aten.le.Tensor(index_1, index);  index_1 = index = None

        # File: /workspace/work/model/deps/transformers/masking_utils.py:54 in and_mask, code: result = result & mask(batch_idx, head_idx, q_idx, kv_idx).to(result.device)
        bitwise_and: "b8[2, 1, 32, 32]" = torch.ops.aten.bitwise_and.Tensor(full_default, le);  full_default = le = None

        # File: /workspace/work/model/deps/transformers/masking_utils.py:756 in find_packed_sequence_indices, code: first_dummy_value = position_ids[:, :1] - 1  # We just need the diff on this first value to be 1
        slice_1: "i64[2, 1]" = torch.ops.aten.slice.Tensor(expand, 1, 0, 1)
        sub: "i64[2, 1]" = torch.ops.aten.sub.Tensor(slice_1, 1);  slice_1 = None

        # File: /workspace/work/model/deps/transformers/masking_utils.py:757 in find_packed_sequence_indices, code: position_diff = torch.diff(position_ids, prepend=first_dummy_value, dim=-1)
        cat: "i64[2, 33]" = torch.ops.aten.cat.default([sub, expand], -1);  sub = expand = None
        slice_3: "i64[2, 32]" = torch.ops.aten.slice.Tensor(cat, -1, 1, 33)
        slice_2: "i64[2, 32]" = torch.ops.aten.slice.Tensor(cat, -1, 0, 32);  cat = None
        sub_1: "i64[2, 32]" = torch.ops.aten.sub.Tensor(slice_3, slice_2);  slice_3 = slice_2 = None

        # File: /workspace/work/model/deps/transformers/masking_utils.py:758 in find_packed_sequence_indices, code: packed_sequence_mask = (position_diff != 1).cumsum(-1)
        ne: "b8[2, 32]" = torch.ops.aten.ne.Scalar(sub_1, 1);  sub_1 = None
        cumsum: "i64[2, 32]" = torch.ops.aten.cumsum.default(ne, -1);  ne = None

        # File: /workspace/work/model/deps/transformers/masking_utils.py:190 in inner_mask, code: return packed_sequence_mask[batch_idx, q_idx] == packed_sequence_mask[batch_idx, kv_idx]
        index_2: "i64[2, 1, 32, 1]" = torch.ops.aten.index.Tensor(cumsum, [unsqueeze_3, unsqueeze_6]);  unsqueeze_6 = None
        index_3: "i64[2, 1, 1, 32]" = torch.ops.aten.index.Tensor(cumsum, [unsqueeze_3, unsqueeze_9]);  cumsum = unsqueeze_3 = unsqueeze_9 = None
        eq: "b8[2, 1, 32, 32]" = torch.ops.aten.eq.Tensor(index_2, index_3);  index_2 = index_3 = None

        # File: /workspace/work/model/deps/transformers/masking_utils.py:54 in and_mask, code: result = result & mask(batch_idx, head_idx, q_idx, kv_idx).to(result.device)
        bitwise_and_1: "b8[2, 1, 32, 32]" = torch.ops.aten.bitwise_and.Tensor(bitwise_and, eq);  bitwise_and = eq = None

        # File: /workspace/work/model/deps/transformers/masking_utils.py:539 in sdpa_mask, code: attention_mask = attention_mask.expand(batch_size, -1, q_length, kv_length)
        expand_2: "b8[2, 1, 32, 32]" = torch.ops.aten.expand.default(bitwise_and_1, [2, -1, 32, 32]);  bitwise_and_1 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        full_default_2: "f32[]" = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        full_default_1: "f32[]" = torch.ops.aten.full.default([], -inf, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where: "f32[2, 1, 32, 32]" = torch.ops.aten.where.self(expand_2, full_default_2, full_default_1);  expand_2 = full_default_2 = full_default_1 = None
        expand_4: "f32[2, 8, 32, 32]" = torch.ops.aten.expand.default(where, [2, 8, 32, 32]);  where = None
        _scaled_dot_product_efficient_attention = torch.ops.aten._scaled_dot_product_efficient_attention.default(cat_3, cat_4, getitem_4, expand_4, False, scale = 0.125);  cat_3 = cat_4 = getitem_4 = None
        getitem_5: "f32[2, 8, 32, 64]" = _scaled_dot_product_efficient_attention[0];  _scaled_dot_product_efficient_attention = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:223 in forward, code: attn_output = self.dense(attn_output)
        permute_3: "f32[512, 512]" = self._frozen_param78

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:46 in forward, code: hidden_states = self.dense_h_to_4h(hidden_states)
        permute_4: "f32[512, 2048]" = self._frozen_param79

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:48 in forward, code: hidden_states = self.dense_4h_to_h(hidden_states)
        permute_5: "f32[2048, 512]" = self._frozen_param80

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:261 in forward, code: mlp_output = self.mlp(self.post_attention_layernorm(hidden_states))
        mul_10: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_3, arg7_1);  mul_3 = arg7_1 = None
        add_8: "f32[2, 32, 512]" = torch.ops.aten.add.Tensor(mul_10, arg8_1);  mul_10 = arg8_1 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:46 in forward, code: hidden_states = self.dense_h_to_4h(hidden_states)
        view_8: "f32[64, 512]" = torch.ops.aten.reshape.default(add_8, [64, 512]);  add_8 = None
        mm_default_17: "f32[64, 2048]" = torch.ops.aten.mm.default(view_8, permute_4);  view_8 = permute_4 = None
        add_tensor_17: "f32[64, 2048]" = torch.ops.aten.add.Tensor(arg10_1, mm_default_17);  arg10_1 = mm_default_17 = None
        view_9: "f32[2, 32, 2048]" = torch.ops.aten.reshape.default(add_tensor_17, [2, 32, 2048]);  add_tensor_17 = None

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_11: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(view_9, 0.5)
        mul_12: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(view_9, 0.7071067811865476);  view_9 = None
        erf: "f32[2, 32, 2048]" = torch.ops.aten.erf.default(mul_12);  mul_12 = None
        add_9: "f32[2, 32, 2048]" = torch.ops.aten.add.Tensor(erf, 1);  erf = None
        mul_13: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(mul_11, add_9);  mul_11 = add_9 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:48 in forward, code: hidden_states = self.dense_4h_to_h(hidden_states)
        view_10: "f32[64, 2048]" = torch.ops.aten.reshape.default(mul_13, [64, 2048]);  mul_13 = None
        mm_default_16: "f32[64, 512]" = torch.ops.aten.mm.default(view_10, permute_5);  view_10 = permute_5 = None
        add_tensor_16: "f32[64, 512]" = torch.ops.aten.add.Tensor(arg12_1, mm_default_16);  arg12_1 = mm_default_16 = None
        view_11: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(add_tensor_16, [2, 32, 512]);  add_tensor_16 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_2: "f32[2, 32, 8, 64]" = torch.ops.aten.permute.default(getitem_5, [0, 2, 1, 3]);  getitem_5 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:222 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_5: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(permute_2, [2, 32, -1]);  permute_2 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:223 in forward, code: attn_output = self.dense(attn_output)
        view_6: "f32[64, 512]" = torch.ops.aten.reshape.default(view_5, [64, 512]);  view_5 = None
        mm_default_15: "f32[64, 512]" = torch.ops.aten.mm.default(view_6, permute_3);  view_6 = permute_3 = None
        add_tensor_15: "f32[64, 512]" = torch.ops.aten.add.Tensor(arg6_1, mm_default_15);  arg6_1 = mm_default_15 = None
        view_7: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(add_tensor_15, [2, 32, 512]);  add_tensor_15 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:263 in forward, code: hidden_states = mlp_output + attn_output + hidden_states
        add_10: "f32[2, 32, 512]" = torch.ops.aten.add.Tensor(view_11, view_7);  view_11 = view_7 = None
        add_11: "f32[2, 32, 512]" = torch.ops.aten.add.Tensor(add_10, embedding);  add_10 = embedding = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:250 in forward, code: self.input_layernorm(hidden_states),
        var_mean_2 = torch.ops.aten.var_mean.correction(add_11, [2], correction = 0, keepdim = True)
        getitem_11: "f32[2, 32, 1]" = var_mean_2[0]
        getitem_12: "f32[2, 32, 1]" = var_mean_2[1];  var_mean_2 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:195 in forward, code: qkv = self.query_key_value(hidden_states).view(hidden_shape).transpose(1, 2)
        permute_6: "f32[512, 1536]" = self._frozen_param81

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:250 in forward, code: self.input_layernorm(hidden_states),
        sub_4: "f32[2, 32, 512]" = torch.ops.aten.sub.Tensor(add_11, getitem_12);  getitem_12 = None
        add_12: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_11, 1e-05);  getitem_11 = None
        rsqrt_2: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_12);  add_12 = None
        mul_14: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(sub_4, rsqrt_2);  sub_4 = rsqrt_2 = None
        mul_15: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_14, arg13_1);  arg13_1 = None
        add_13: "f32[2, 32, 512]" = torch.ops.aten.add.Tensor(mul_15, arg14_1);  mul_15 = arg14_1 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:195 in forward, code: qkv = self.query_key_value(hidden_states).view(hidden_shape).transpose(1, 2)
        view_12: "f32[64, 512]" = torch.ops.aten.reshape.default(add_13, [64, 512]);  add_13 = None
        addmm_4: "f32[64, 1536]" = torch.ops.aten.addmm.default(arg16_1, view_12, permute_6);  arg16_1 = view_12 = permute_6 = None
        view_13: "f32[2, 32, 1536]" = torch.ops.aten.reshape.default(addmm_4, [2, 32, 1536]);  addmm_4 = None
        view_14: "f32[2, 32, 8, 192]" = torch.ops.aten.reshape.default(view_13, [2, 32, -1, 192]);  view_13 = None
        permute_7: "f32[2, 8, 32, 192]" = torch.ops.aten.permute.default(view_14, [0, 2, 1, 3]);  view_14 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:196 in forward, code: query_states, key_states, value_states = qkv.chunk(3, dim=-1)
        split_1 = torch.ops.aten.split.Tensor(permute_7, 64, -1);  permute_7 = None
        getitem_13: "f32[2, 8, 32, 64]" = split_1[0]
        getitem_14: "f32[2, 8, 32, 64]" = split_1[1]
        getitem_15: "f32[2, 8, 32, 64]" = split_1[2];  split_1 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:130 in apply_rotary_pos_emb, code: q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
        slice_12: "f32[2, 8, 32, 16]" = torch.ops.aten.slice.Tensor(getitem_13, 3, 0, 16)

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:134 in apply_rotary_pos_emb, code: q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
        mul_16: "f32[2, 8, 32, 16]" = torch.ops.aten.mul.Tensor(slice_12, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:103 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_17: "f32[2, 8, 32, 8]" = torch.ops.aten.slice.Tensor(slice_12, 3, 8, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:104 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_2: "f32[2, 8, 32, 8]" = torch.ops.aten.neg.default(slice_17);  slice_17 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:102 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_16: "f32[2, 8, 32, 8]" = torch.ops.aten.slice.Tensor(slice_12, 3, 0, 8);  slice_12 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:104 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_5: "f32[2, 8, 32, 16]" = torch.ops.aten.cat.default([neg_2, slice_16], -1);  neg_2 = slice_16 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:134 in apply_rotary_pos_emb, code: q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
        mul_17: "f32[2, 8, 32, 16]" = torch.ops.aten.mul.Tensor(cat_5, unsqueeze_13);  cat_5 = None
        add_14: "f32[2, 8, 32, 16]" = torch.ops.aten.add.Tensor(mul_16, mul_17);  mul_16 = mul_17 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:130 in apply_rotary_pos_emb, code: q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
        slice_13: "f32[2, 8, 32, 48]" = torch.ops.aten.slice.Tensor(getitem_13, 3, 16, 9223372036854775807);  getitem_13 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:138 in apply_rotary_pos_emb, code: q_embed = torch.cat([q_embed, q_pass], dim=-1)
        cat_7: "f32[2, 8, 32, 64]" = torch.ops.aten.cat.default([add_14, slice_13], -1);  add_14 = slice_13 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:131 in apply_rotary_pos_emb, code: k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
        slice_14: "f32[2, 8, 32, 16]" = torch.ops.aten.slice.Tensor(getitem_14, 3, 0, 16)

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:135 in apply_rotary_pos_emb, code: k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)
        mul_18: "f32[2, 8, 32, 16]" = torch.ops.aten.mul.Tensor(slice_14, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:103 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_19: "f32[2, 8, 32, 8]" = torch.ops.aten.slice.Tensor(slice_14, 3, 8, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:104 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_3: "f32[2, 8, 32, 8]" = torch.ops.aten.neg.default(slice_19);  slice_19 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:102 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_18: "f32[2, 8, 32, 8]" = torch.ops.aten.slice.Tensor(slice_14, 3, 0, 8);  slice_14 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:104 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_6: "f32[2, 8, 32, 16]" = torch.ops.aten.cat.default([neg_3, slice_18], -1);  neg_3 = slice_18 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:135 in apply_rotary_pos_emb, code: k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)
        mul_19: "f32[2, 8, 32, 16]" = torch.ops.aten.mul.Tensor(cat_6, unsqueeze_13);  cat_6 = None
        add_15: "f32[2, 8, 32, 16]" = torch.ops.aten.add.Tensor(mul_18, mul_19);  mul_18 = mul_19 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:131 in apply_rotary_pos_emb, code: k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
        slice_15: "f32[2, 8, 32, 48]" = torch.ops.aten.slice.Tensor(getitem_14, 3, 16, 9223372036854775807);  getitem_14 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:139 in apply_rotary_pos_emb, code: k_embed = torch.cat([k_embed, k_pass], dim=-1)
        cat_8: "f32[2, 8, 32, 64]" = torch.ops.aten.cat.default([add_15, slice_15], -1);  add_15 = slice_15 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_1 = torch.ops.aten._scaled_dot_product_efficient_attention.default(cat_7, cat_8, getitem_15, expand_4, False, scale = 0.125);  cat_7 = cat_8 = getitem_15 = None
        getitem_16: "f32[2, 8, 32, 64]" = _scaled_dot_product_efficient_attention_1[0];  _scaled_dot_product_efficient_attention_1 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:223 in forward, code: attn_output = self.dense(attn_output)
        permute_9: "f32[512, 512]" = self._frozen_param82

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:46 in forward, code: hidden_states = self.dense_h_to_4h(hidden_states)
        permute_10: "f32[512, 2048]" = self._frozen_param83

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:48 in forward, code: hidden_states = self.dense_4h_to_h(hidden_states)
        permute_11: "f32[2048, 512]" = self._frozen_param84

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:261 in forward, code: mlp_output = self.mlp(self.post_attention_layernorm(hidden_states))
        mul_21: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_14, arg19_1);  mul_14 = arg19_1 = None
        add_17: "f32[2, 32, 512]" = torch.ops.aten.add.Tensor(mul_21, arg20_1);  mul_21 = arg20_1 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:46 in forward, code: hidden_states = self.dense_h_to_4h(hidden_states)
        view_19: "f32[64, 512]" = torch.ops.aten.reshape.default(add_17, [64, 512]);  add_17 = None
        mm_default_14: "f32[64, 2048]" = torch.ops.aten.mm.default(view_19, permute_10);  view_19 = permute_10 = None
        add_tensor_14: "f32[64, 2048]" = torch.ops.aten.add.Tensor(arg22_1, mm_default_14);  arg22_1 = mm_default_14 = None
        view_20: "f32[2, 32, 2048]" = torch.ops.aten.reshape.default(add_tensor_14, [2, 32, 2048]);  add_tensor_14 = None

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_22: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(view_20, 0.5)
        mul_23: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(view_20, 0.7071067811865476);  view_20 = None
        erf_1: "f32[2, 32, 2048]" = torch.ops.aten.erf.default(mul_23);  mul_23 = None
        add_18: "f32[2, 32, 2048]" = torch.ops.aten.add.Tensor(erf_1, 1);  erf_1 = None
        mul_24: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(mul_22, add_18);  mul_22 = add_18 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:48 in forward, code: hidden_states = self.dense_4h_to_h(hidden_states)
        view_21: "f32[64, 2048]" = torch.ops.aten.reshape.default(mul_24, [64, 2048]);  mul_24 = None
        mm_default_13: "f32[64, 512]" = torch.ops.aten.mm.default(view_21, permute_11);  view_21 = permute_11 = None
        add_tensor_13: "f32[64, 512]" = torch.ops.aten.add.Tensor(arg24_1, mm_default_13);  arg24_1 = mm_default_13 = None
        view_22: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(add_tensor_13, [2, 32, 512]);  add_tensor_13 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_8: "f32[2, 32, 8, 64]" = torch.ops.aten.permute.default(getitem_16, [0, 2, 1, 3]);  getitem_16 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:222 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_16: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(permute_8, [2, 32, -1]);  permute_8 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:223 in forward, code: attn_output = self.dense(attn_output)
        view_17: "f32[64, 512]" = torch.ops.aten.reshape.default(view_16, [64, 512]);  view_16 = None
        mm_default_12: "f32[64, 512]" = torch.ops.aten.mm.default(view_17, permute_9);  view_17 = permute_9 = None
        add_tensor_12: "f32[64, 512]" = torch.ops.aten.add.Tensor(arg18_1, mm_default_12);  arg18_1 = mm_default_12 = None
        view_18: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(add_tensor_12, [2, 32, 512]);  add_tensor_12 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:263 in forward, code: hidden_states = mlp_output + attn_output + hidden_states
        add_19: "f32[2, 32, 512]" = torch.ops.aten.add.Tensor(view_22, view_18);  view_22 = view_18 = None
        add_20: "f32[2, 32, 512]" = torch.ops.aten.add.Tensor(add_19, add_11);  add_19 = add_11 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:250 in forward, code: self.input_layernorm(hidden_states),
        var_mean_4 = torch.ops.aten.var_mean.correction(add_20, [2], correction = 0, keepdim = True)
        getitem_22: "f32[2, 32, 1]" = var_mean_4[0]
        getitem_23: "f32[2, 32, 1]" = var_mean_4[1];  var_mean_4 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:195 in forward, code: qkv = self.query_key_value(hidden_states).view(hidden_shape).transpose(1, 2)
        permute_12: "f32[512, 1536]" = self._frozen_param85

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:250 in forward, code: self.input_layernorm(hidden_states),
        sub_6: "f32[2, 32, 512]" = torch.ops.aten.sub.Tensor(add_20, getitem_23);  getitem_23 = None
        add_21: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_22, 1e-05);  getitem_22 = None
        rsqrt_4: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_21);  add_21 = None
        mul_25: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(sub_6, rsqrt_4);  sub_6 = rsqrt_4 = None
        mul_26: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_25, arg25_1);  arg25_1 = None
        add_22: "f32[2, 32, 512]" = torch.ops.aten.add.Tensor(mul_26, arg26_1);  mul_26 = arg26_1 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:195 in forward, code: qkv = self.query_key_value(hidden_states).view(hidden_shape).transpose(1, 2)
        view_23: "f32[64, 512]" = torch.ops.aten.reshape.default(add_22, [64, 512]);  add_22 = None
        addmm_8: "f32[64, 1536]" = torch.ops.aten.addmm.default(arg28_1, view_23, permute_12);  arg28_1 = view_23 = permute_12 = None
        view_24: "f32[2, 32, 1536]" = torch.ops.aten.reshape.default(addmm_8, [2, 32, 1536]);  addmm_8 = None
        view_25: "f32[2, 32, 8, 192]" = torch.ops.aten.reshape.default(view_24, [2, 32, -1, 192]);  view_24 = None
        permute_13: "f32[2, 8, 32, 192]" = torch.ops.aten.permute.default(view_25, [0, 2, 1, 3]);  view_25 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:196 in forward, code: query_states, key_states, value_states = qkv.chunk(3, dim=-1)
        split_2 = torch.ops.aten.split.Tensor(permute_13, 64, -1);  permute_13 = None
        getitem_24: "f32[2, 8, 32, 64]" = split_2[0]
        getitem_25: "f32[2, 8, 32, 64]" = split_2[1]
        getitem_26: "f32[2, 8, 32, 64]" = split_2[2];  split_2 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:130 in apply_rotary_pos_emb, code: q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
        slice_20: "f32[2, 8, 32, 16]" = torch.ops.aten.slice.Tensor(getitem_24, 3, 0, 16)

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:134 in apply_rotary_pos_emb, code: q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
        mul_27: "f32[2, 8, 32, 16]" = torch.ops.aten.mul.Tensor(slice_20, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:103 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_25: "f32[2, 8, 32, 8]" = torch.ops.aten.slice.Tensor(slice_20, 3, 8, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:104 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_4: "f32[2, 8, 32, 8]" = torch.ops.aten.neg.default(slice_25);  slice_25 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:102 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_24: "f32[2, 8, 32, 8]" = torch.ops.aten.slice.Tensor(slice_20, 3, 0, 8);  slice_20 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:104 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_9: "f32[2, 8, 32, 16]" = torch.ops.aten.cat.default([neg_4, slice_24], -1);  neg_4 = slice_24 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:134 in apply_rotary_pos_emb, code: q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
        mul_28: "f32[2, 8, 32, 16]" = torch.ops.aten.mul.Tensor(cat_9, unsqueeze_13);  cat_9 = None
        add_23: "f32[2, 8, 32, 16]" = torch.ops.aten.add.Tensor(mul_27, mul_28);  mul_27 = mul_28 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:130 in apply_rotary_pos_emb, code: q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
        slice_21: "f32[2, 8, 32, 48]" = torch.ops.aten.slice.Tensor(getitem_24, 3, 16, 9223372036854775807);  getitem_24 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:138 in apply_rotary_pos_emb, code: q_embed = torch.cat([q_embed, q_pass], dim=-1)
        cat_11: "f32[2, 8, 32, 64]" = torch.ops.aten.cat.default([add_23, slice_21], -1);  add_23 = slice_21 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:131 in apply_rotary_pos_emb, code: k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
        slice_22: "f32[2, 8, 32, 16]" = torch.ops.aten.slice.Tensor(getitem_25, 3, 0, 16)

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:135 in apply_rotary_pos_emb, code: k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)
        mul_29: "f32[2, 8, 32, 16]" = torch.ops.aten.mul.Tensor(slice_22, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:103 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_27: "f32[2, 8, 32, 8]" = torch.ops.aten.slice.Tensor(slice_22, 3, 8, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:104 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_5: "f32[2, 8, 32, 8]" = torch.ops.aten.neg.default(slice_27);  slice_27 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:102 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_26: "f32[2, 8, 32, 8]" = torch.ops.aten.slice.Tensor(slice_22, 3, 0, 8);  slice_22 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:104 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_10: "f32[2, 8, 32, 16]" = torch.ops.aten.cat.default([neg_5, slice_26], -1);  neg_5 = slice_26 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:135 in apply_rotary_pos_emb, code: k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)
        mul_30: "f32[2, 8, 32, 16]" = torch.ops.aten.mul.Tensor(cat_10, unsqueeze_13);  cat_10 = None
        add_24: "f32[2, 8, 32, 16]" = torch.ops.aten.add.Tensor(mul_29, mul_30);  mul_29 = mul_30 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:131 in apply_rotary_pos_emb, code: k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
        slice_23: "f32[2, 8, 32, 48]" = torch.ops.aten.slice.Tensor(getitem_25, 3, 16, 9223372036854775807);  getitem_25 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:139 in apply_rotary_pos_emb, code: k_embed = torch.cat([k_embed, k_pass], dim=-1)
        cat_12: "f32[2, 8, 32, 64]" = torch.ops.aten.cat.default([add_24, slice_23], -1);  add_24 = slice_23 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_2 = torch.ops.aten._scaled_dot_product_efficient_attention.default(cat_11, cat_12, getitem_26, expand_4, False, scale = 0.125);  cat_11 = cat_12 = getitem_26 = None
        getitem_27: "f32[2, 8, 32, 64]" = _scaled_dot_product_efficient_attention_2[0];  _scaled_dot_product_efficient_attention_2 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:223 in forward, code: attn_output = self.dense(attn_output)
        permute_15: "f32[512, 512]" = self._frozen_param86

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:46 in forward, code: hidden_states = self.dense_h_to_4h(hidden_states)
        permute_16: "f32[512, 2048]" = self._frozen_param87

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:48 in forward, code: hidden_states = self.dense_4h_to_h(hidden_states)
        permute_17: "f32[2048, 512]" = self._frozen_param88

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:261 in forward, code: mlp_output = self.mlp(self.post_attention_layernorm(hidden_states))
        mul_32: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_25, arg31_1);  mul_25 = arg31_1 = None
        add_26: "f32[2, 32, 512]" = torch.ops.aten.add.Tensor(mul_32, arg32_1);  mul_32 = arg32_1 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:46 in forward, code: hidden_states = self.dense_h_to_4h(hidden_states)
        view_30: "f32[64, 512]" = torch.ops.aten.reshape.default(add_26, [64, 512]);  add_26 = None
        mm_default_11: "f32[64, 2048]" = torch.ops.aten.mm.default(view_30, permute_16);  view_30 = permute_16 = None
        add_tensor_11: "f32[64, 2048]" = torch.ops.aten.add.Tensor(arg34_1, mm_default_11);  arg34_1 = mm_default_11 = None
        view_31: "f32[2, 32, 2048]" = torch.ops.aten.reshape.default(add_tensor_11, [2, 32, 2048]);  add_tensor_11 = None

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_33: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(view_31, 0.5)
        mul_34: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(view_31, 0.7071067811865476);  view_31 = None
        erf_2: "f32[2, 32, 2048]" = torch.ops.aten.erf.default(mul_34);  mul_34 = None
        add_27: "f32[2, 32, 2048]" = torch.ops.aten.add.Tensor(erf_2, 1);  erf_2 = None
        mul_35: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(mul_33, add_27);  mul_33 = add_27 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:48 in forward, code: hidden_states = self.dense_4h_to_h(hidden_states)
        view_32: "f32[64, 2048]" = torch.ops.aten.reshape.default(mul_35, [64, 2048]);  mul_35 = None
        mm_default_10: "f32[64, 512]" = torch.ops.aten.mm.default(view_32, permute_17);  view_32 = permute_17 = None
        add_tensor_10: "f32[64, 512]" = torch.ops.aten.add.Tensor(arg36_1, mm_default_10);  arg36_1 = mm_default_10 = None
        view_33: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(add_tensor_10, [2, 32, 512]);  add_tensor_10 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_14: "f32[2, 32, 8, 64]" = torch.ops.aten.permute.default(getitem_27, [0, 2, 1, 3]);  getitem_27 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:222 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_27: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(permute_14, [2, 32, -1]);  permute_14 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:223 in forward, code: attn_output = self.dense(attn_output)
        view_28: "f32[64, 512]" = torch.ops.aten.reshape.default(view_27, [64, 512]);  view_27 = None
        mm_default_9: "f32[64, 512]" = torch.ops.aten.mm.default(view_28, permute_15);  view_28 = permute_15 = None
        add_tensor_9: "f32[64, 512]" = torch.ops.aten.add.Tensor(arg30_1, mm_default_9);  arg30_1 = mm_default_9 = None
        view_29: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(add_tensor_9, [2, 32, 512]);  add_tensor_9 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:263 in forward, code: hidden_states = mlp_output + attn_output + hidden_states
        add_28: "f32[2, 32, 512]" = torch.ops.aten.add.Tensor(view_33, view_29);  view_33 = view_29 = None
        add_29: "f32[2, 32, 512]" = torch.ops.aten.add.Tensor(add_28, add_20);  add_28 = add_20 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:250 in forward, code: self.input_layernorm(hidden_states),
        var_mean_6 = torch.ops.aten.var_mean.correction(add_29, [2], correction = 0, keepdim = True)
        getitem_33: "f32[2, 32, 1]" = var_mean_6[0]
        getitem_34: "f32[2, 32, 1]" = var_mean_6[1];  var_mean_6 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:195 in forward, code: qkv = self.query_key_value(hidden_states).view(hidden_shape).transpose(1, 2)
        permute_18: "f32[512, 1536]" = self._frozen_param89

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:250 in forward, code: self.input_layernorm(hidden_states),
        sub_8: "f32[2, 32, 512]" = torch.ops.aten.sub.Tensor(add_29, getitem_34);  getitem_34 = None
        add_30: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_33, 1e-05);  getitem_33 = None
        rsqrt_6: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_30);  add_30 = None
        mul_36: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(sub_8, rsqrt_6);  sub_8 = rsqrt_6 = None
        mul_37: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_36, arg37_1);  arg37_1 = None
        add_31: "f32[2, 32, 512]" = torch.ops.aten.add.Tensor(mul_37, arg38_1);  mul_37 = arg38_1 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:195 in forward, code: qkv = self.query_key_value(hidden_states).view(hidden_shape).transpose(1, 2)
        view_34: "f32[64, 512]" = torch.ops.aten.reshape.default(add_31, [64, 512]);  add_31 = None
        addmm_12: "f32[64, 1536]" = torch.ops.aten.addmm.default(arg40_1, view_34, permute_18);  arg40_1 = view_34 = permute_18 = None
        view_35: "f32[2, 32, 1536]" = torch.ops.aten.reshape.default(addmm_12, [2, 32, 1536]);  addmm_12 = None
        view_36: "f32[2, 32, 8, 192]" = torch.ops.aten.reshape.default(view_35, [2, 32, -1, 192]);  view_35 = None
        permute_19: "f32[2, 8, 32, 192]" = torch.ops.aten.permute.default(view_36, [0, 2, 1, 3]);  view_36 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:196 in forward, code: query_states, key_states, value_states = qkv.chunk(3, dim=-1)
        split_3 = torch.ops.aten.split.Tensor(permute_19, 64, -1);  permute_19 = None
        getitem_35: "f32[2, 8, 32, 64]" = split_3[0]
        getitem_36: "f32[2, 8, 32, 64]" = split_3[1]
        getitem_37: "f32[2, 8, 32, 64]" = split_3[2];  split_3 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:130 in apply_rotary_pos_emb, code: q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
        slice_28: "f32[2, 8, 32, 16]" = torch.ops.aten.slice.Tensor(getitem_35, 3, 0, 16)

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:134 in apply_rotary_pos_emb, code: q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
        mul_38: "f32[2, 8, 32, 16]" = torch.ops.aten.mul.Tensor(slice_28, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:103 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_33: "f32[2, 8, 32, 8]" = torch.ops.aten.slice.Tensor(slice_28, 3, 8, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:104 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_6: "f32[2, 8, 32, 8]" = torch.ops.aten.neg.default(slice_33);  slice_33 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:102 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_32: "f32[2, 8, 32, 8]" = torch.ops.aten.slice.Tensor(slice_28, 3, 0, 8);  slice_28 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:104 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_13: "f32[2, 8, 32, 16]" = torch.ops.aten.cat.default([neg_6, slice_32], -1);  neg_6 = slice_32 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:134 in apply_rotary_pos_emb, code: q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
        mul_39: "f32[2, 8, 32, 16]" = torch.ops.aten.mul.Tensor(cat_13, unsqueeze_13);  cat_13 = None
        add_32: "f32[2, 8, 32, 16]" = torch.ops.aten.add.Tensor(mul_38, mul_39);  mul_38 = mul_39 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:130 in apply_rotary_pos_emb, code: q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
        slice_29: "f32[2, 8, 32, 48]" = torch.ops.aten.slice.Tensor(getitem_35, 3, 16, 9223372036854775807);  getitem_35 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:138 in apply_rotary_pos_emb, code: q_embed = torch.cat([q_embed, q_pass], dim=-1)
        cat_15: "f32[2, 8, 32, 64]" = torch.ops.aten.cat.default([add_32, slice_29], -1);  add_32 = slice_29 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:131 in apply_rotary_pos_emb, code: k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
        slice_30: "f32[2, 8, 32, 16]" = torch.ops.aten.slice.Tensor(getitem_36, 3, 0, 16)

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:135 in apply_rotary_pos_emb, code: k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)
        mul_40: "f32[2, 8, 32, 16]" = torch.ops.aten.mul.Tensor(slice_30, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:103 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_35: "f32[2, 8, 32, 8]" = torch.ops.aten.slice.Tensor(slice_30, 3, 8, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:104 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_7: "f32[2, 8, 32, 8]" = torch.ops.aten.neg.default(slice_35);  slice_35 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:102 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_34: "f32[2, 8, 32, 8]" = torch.ops.aten.slice.Tensor(slice_30, 3, 0, 8);  slice_30 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:104 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_14: "f32[2, 8, 32, 16]" = torch.ops.aten.cat.default([neg_7, slice_34], -1);  neg_7 = slice_34 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:135 in apply_rotary_pos_emb, code: k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)
        mul_41: "f32[2, 8, 32, 16]" = torch.ops.aten.mul.Tensor(cat_14, unsqueeze_13);  cat_14 = None
        add_33: "f32[2, 8, 32, 16]" = torch.ops.aten.add.Tensor(mul_40, mul_41);  mul_40 = mul_41 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:131 in apply_rotary_pos_emb, code: k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
        slice_31: "f32[2, 8, 32, 48]" = torch.ops.aten.slice.Tensor(getitem_36, 3, 16, 9223372036854775807);  getitem_36 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:139 in apply_rotary_pos_emb, code: k_embed = torch.cat([k_embed, k_pass], dim=-1)
        cat_16: "f32[2, 8, 32, 64]" = torch.ops.aten.cat.default([add_33, slice_31], -1);  add_33 = slice_31 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_3 = torch.ops.aten._scaled_dot_product_efficient_attention.default(cat_15, cat_16, getitem_37, expand_4, False, scale = 0.125);  cat_15 = cat_16 = getitem_37 = None
        getitem_38: "f32[2, 8, 32, 64]" = _scaled_dot_product_efficient_attention_3[0];  _scaled_dot_product_efficient_attention_3 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:223 in forward, code: attn_output = self.dense(attn_output)
        permute_21: "f32[512, 512]" = self._frozen_param90

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:46 in forward, code: hidden_states = self.dense_h_to_4h(hidden_states)
        permute_22: "f32[512, 2048]" = self._frozen_param91

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:48 in forward, code: hidden_states = self.dense_4h_to_h(hidden_states)
        permute_23: "f32[2048, 512]" = self._frozen_param92

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:261 in forward, code: mlp_output = self.mlp(self.post_attention_layernorm(hidden_states))
        mul_43: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_36, arg43_1);  mul_36 = arg43_1 = None
        add_35: "f32[2, 32, 512]" = torch.ops.aten.add.Tensor(mul_43, arg44_1);  mul_43 = arg44_1 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:46 in forward, code: hidden_states = self.dense_h_to_4h(hidden_states)
        view_41: "f32[64, 512]" = torch.ops.aten.reshape.default(add_35, [64, 512]);  add_35 = None
        mm_default_8: "f32[64, 2048]" = torch.ops.aten.mm.default(view_41, permute_22);  view_41 = permute_22 = None
        add_tensor_8: "f32[64, 2048]" = torch.ops.aten.add.Tensor(arg46_1, mm_default_8);  arg46_1 = mm_default_8 = None
        view_42: "f32[2, 32, 2048]" = torch.ops.aten.reshape.default(add_tensor_8, [2, 32, 2048]);  add_tensor_8 = None

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_44: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(view_42, 0.5)
        mul_45: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(view_42, 0.7071067811865476);  view_42 = None
        erf_3: "f32[2, 32, 2048]" = torch.ops.aten.erf.default(mul_45);  mul_45 = None
        add_36: "f32[2, 32, 2048]" = torch.ops.aten.add.Tensor(erf_3, 1);  erf_3 = None
        mul_46: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(mul_44, add_36);  mul_44 = add_36 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:48 in forward, code: hidden_states = self.dense_4h_to_h(hidden_states)
        view_43: "f32[64, 2048]" = torch.ops.aten.reshape.default(mul_46, [64, 2048]);  mul_46 = None
        mm_default_7: "f32[64, 512]" = torch.ops.aten.mm.default(view_43, permute_23);  view_43 = permute_23 = None
        add_tensor_7: "f32[64, 512]" = torch.ops.aten.add.Tensor(arg48_1, mm_default_7);  arg48_1 = mm_default_7 = None
        view_44: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(add_tensor_7, [2, 32, 512]);  add_tensor_7 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_20: "f32[2, 32, 8, 64]" = torch.ops.aten.permute.default(getitem_38, [0, 2, 1, 3]);  getitem_38 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:222 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_38: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(permute_20, [2, 32, -1]);  permute_20 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:223 in forward, code: attn_output = self.dense(attn_output)
        view_39: "f32[64, 512]" = torch.ops.aten.reshape.default(view_38, [64, 512]);  view_38 = None
        mm_default_6: "f32[64, 512]" = torch.ops.aten.mm.default(view_39, permute_21);  view_39 = permute_21 = None
        add_tensor_6: "f32[64, 512]" = torch.ops.aten.add.Tensor(arg42_1, mm_default_6);  arg42_1 = mm_default_6 = None
        view_40: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(add_tensor_6, [2, 32, 512]);  add_tensor_6 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:263 in forward, code: hidden_states = mlp_output + attn_output + hidden_states
        add_37: "f32[2, 32, 512]" = torch.ops.aten.add.Tensor(view_44, view_40);  view_44 = view_40 = None
        add_38: "f32[2, 32, 512]" = torch.ops.aten.add.Tensor(add_37, add_29);  add_37 = add_29 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:250 in forward, code: self.input_layernorm(hidden_states),
        var_mean_8 = torch.ops.aten.var_mean.correction(add_38, [2], correction = 0, keepdim = True)
        getitem_44: "f32[2, 32, 1]" = var_mean_8[0]
        getitem_45: "f32[2, 32, 1]" = var_mean_8[1];  var_mean_8 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:195 in forward, code: qkv = self.query_key_value(hidden_states).view(hidden_shape).transpose(1, 2)
        permute_24: "f32[512, 1536]" = self._frozen_param93

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:250 in forward, code: self.input_layernorm(hidden_states),
        sub_10: "f32[2, 32, 512]" = torch.ops.aten.sub.Tensor(add_38, getitem_45);  getitem_45 = None
        add_39: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_44, 1e-05);  getitem_44 = None
        rsqrt_8: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_39);  add_39 = None
        mul_47: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(sub_10, rsqrt_8);  sub_10 = rsqrt_8 = None
        mul_48: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_47, arg49_1);  arg49_1 = None
        add_40: "f32[2, 32, 512]" = torch.ops.aten.add.Tensor(mul_48, arg50_1);  mul_48 = arg50_1 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:195 in forward, code: qkv = self.query_key_value(hidden_states).view(hidden_shape).transpose(1, 2)
        view_45: "f32[64, 512]" = torch.ops.aten.reshape.default(add_40, [64, 512]);  add_40 = None
        addmm_16: "f32[64, 1536]" = torch.ops.aten.addmm.default(arg52_1, view_45, permute_24);  arg52_1 = view_45 = permute_24 = None
        view_46: "f32[2, 32, 1536]" = torch.ops.aten.reshape.default(addmm_16, [2, 32, 1536]);  addmm_16 = None
        view_47: "f32[2, 32, 8, 192]" = torch.ops.aten.reshape.default(view_46, [2, 32, -1, 192]);  view_46 = None
        permute_25: "f32[2, 8, 32, 192]" = torch.ops.aten.permute.default(view_47, [0, 2, 1, 3]);  view_47 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:196 in forward, code: query_states, key_states, value_states = qkv.chunk(3, dim=-1)
        split_4 = torch.ops.aten.split.Tensor(permute_25, 64, -1);  permute_25 = None
        getitem_46: "f32[2, 8, 32, 64]" = split_4[0]
        getitem_47: "f32[2, 8, 32, 64]" = split_4[1]
        getitem_48: "f32[2, 8, 32, 64]" = split_4[2];  split_4 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:130 in apply_rotary_pos_emb, code: q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
        slice_36: "f32[2, 8, 32, 16]" = torch.ops.aten.slice.Tensor(getitem_46, 3, 0, 16)

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:134 in apply_rotary_pos_emb, code: q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
        mul_49: "f32[2, 8, 32, 16]" = torch.ops.aten.mul.Tensor(slice_36, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:103 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_41: "f32[2, 8, 32, 8]" = torch.ops.aten.slice.Tensor(slice_36, 3, 8, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:104 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_8: "f32[2, 8, 32, 8]" = torch.ops.aten.neg.default(slice_41);  slice_41 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:102 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_40: "f32[2, 8, 32, 8]" = torch.ops.aten.slice.Tensor(slice_36, 3, 0, 8);  slice_36 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:104 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_17: "f32[2, 8, 32, 16]" = torch.ops.aten.cat.default([neg_8, slice_40], -1);  neg_8 = slice_40 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:134 in apply_rotary_pos_emb, code: q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
        mul_50: "f32[2, 8, 32, 16]" = torch.ops.aten.mul.Tensor(cat_17, unsqueeze_13);  cat_17 = None
        add_41: "f32[2, 8, 32, 16]" = torch.ops.aten.add.Tensor(mul_49, mul_50);  mul_49 = mul_50 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:130 in apply_rotary_pos_emb, code: q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
        slice_37: "f32[2, 8, 32, 48]" = torch.ops.aten.slice.Tensor(getitem_46, 3, 16, 9223372036854775807);  getitem_46 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:138 in apply_rotary_pos_emb, code: q_embed = torch.cat([q_embed, q_pass], dim=-1)
        cat_19: "f32[2, 8, 32, 64]" = torch.ops.aten.cat.default([add_41, slice_37], -1);  add_41 = slice_37 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:131 in apply_rotary_pos_emb, code: k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
        slice_38: "f32[2, 8, 32, 16]" = torch.ops.aten.slice.Tensor(getitem_47, 3, 0, 16)

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:135 in apply_rotary_pos_emb, code: k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)
        mul_51: "f32[2, 8, 32, 16]" = torch.ops.aten.mul.Tensor(slice_38, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:103 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_43: "f32[2, 8, 32, 8]" = torch.ops.aten.slice.Tensor(slice_38, 3, 8, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:104 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_9: "f32[2, 8, 32, 8]" = torch.ops.aten.neg.default(slice_43);  slice_43 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:102 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_42: "f32[2, 8, 32, 8]" = torch.ops.aten.slice.Tensor(slice_38, 3, 0, 8);  slice_38 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:104 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_18: "f32[2, 8, 32, 16]" = torch.ops.aten.cat.default([neg_9, slice_42], -1);  neg_9 = slice_42 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:135 in apply_rotary_pos_emb, code: k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)
        mul_52: "f32[2, 8, 32, 16]" = torch.ops.aten.mul.Tensor(cat_18, unsqueeze_13);  cat_18 = None
        add_42: "f32[2, 8, 32, 16]" = torch.ops.aten.add.Tensor(mul_51, mul_52);  mul_51 = mul_52 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:131 in apply_rotary_pos_emb, code: k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
        slice_39: "f32[2, 8, 32, 48]" = torch.ops.aten.slice.Tensor(getitem_47, 3, 16, 9223372036854775807);  getitem_47 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:139 in apply_rotary_pos_emb, code: k_embed = torch.cat([k_embed, k_pass], dim=-1)
        cat_20: "f32[2, 8, 32, 64]" = torch.ops.aten.cat.default([add_42, slice_39], -1);  add_42 = slice_39 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_4 = torch.ops.aten._scaled_dot_product_efficient_attention.default(cat_19, cat_20, getitem_48, expand_4, False, scale = 0.125);  cat_19 = cat_20 = getitem_48 = None
        getitem_49: "f32[2, 8, 32, 64]" = _scaled_dot_product_efficient_attention_4[0];  _scaled_dot_product_efficient_attention_4 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:223 in forward, code: attn_output = self.dense(attn_output)
        permute_27: "f32[512, 512]" = self._frozen_param94

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:46 in forward, code: hidden_states = self.dense_h_to_4h(hidden_states)
        permute_28: "f32[512, 2048]" = self._frozen_param95

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:48 in forward, code: hidden_states = self.dense_4h_to_h(hidden_states)
        permute_29: "f32[2048, 512]" = self._frozen_param96

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:261 in forward, code: mlp_output = self.mlp(self.post_attention_layernorm(hidden_states))
        mul_54: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_47, arg55_1);  mul_47 = arg55_1 = None
        add_44: "f32[2, 32, 512]" = torch.ops.aten.add.Tensor(mul_54, arg56_1);  mul_54 = arg56_1 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:46 in forward, code: hidden_states = self.dense_h_to_4h(hidden_states)
        view_52: "f32[64, 512]" = torch.ops.aten.reshape.default(add_44, [64, 512]);  add_44 = None
        mm_default_5: "f32[64, 2048]" = torch.ops.aten.mm.default(view_52, permute_28);  view_52 = permute_28 = None
        add_tensor_5: "f32[64, 2048]" = torch.ops.aten.add.Tensor(arg58_1, mm_default_5);  arg58_1 = mm_default_5 = None
        view_53: "f32[2, 32, 2048]" = torch.ops.aten.reshape.default(add_tensor_5, [2, 32, 2048]);  add_tensor_5 = None

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_55: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(view_53, 0.5)
        mul_56: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(view_53, 0.7071067811865476);  view_53 = None
        erf_4: "f32[2, 32, 2048]" = torch.ops.aten.erf.default(mul_56);  mul_56 = None
        add_45: "f32[2, 32, 2048]" = torch.ops.aten.add.Tensor(erf_4, 1);  erf_4 = None
        mul_57: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(mul_55, add_45);  mul_55 = add_45 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:48 in forward, code: hidden_states = self.dense_4h_to_h(hidden_states)
        view_54: "f32[64, 2048]" = torch.ops.aten.reshape.default(mul_57, [64, 2048]);  mul_57 = None
        mm_default_4: "f32[64, 512]" = torch.ops.aten.mm.default(view_54, permute_29);  view_54 = permute_29 = None
        add_tensor_4: "f32[64, 512]" = torch.ops.aten.add.Tensor(arg60_1, mm_default_4);  arg60_1 = mm_default_4 = None
        view_55: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(add_tensor_4, [2, 32, 512]);  add_tensor_4 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_26: "f32[2, 32, 8, 64]" = torch.ops.aten.permute.default(getitem_49, [0, 2, 1, 3]);  getitem_49 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:222 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_49: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(permute_26, [2, 32, -1]);  permute_26 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:223 in forward, code: attn_output = self.dense(attn_output)
        view_50: "f32[64, 512]" = torch.ops.aten.reshape.default(view_49, [64, 512]);  view_49 = None
        mm_default_3: "f32[64, 512]" = torch.ops.aten.mm.default(view_50, permute_27);  view_50 = permute_27 = None
        add_tensor_3: "f32[64, 512]" = torch.ops.aten.add.Tensor(arg54_1, mm_default_3);  arg54_1 = mm_default_3 = None
        view_51: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(add_tensor_3, [2, 32, 512]);  add_tensor_3 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:263 in forward, code: hidden_states = mlp_output + attn_output + hidden_states
        add_46: "f32[2, 32, 512]" = torch.ops.aten.add.Tensor(view_55, view_51);  view_55 = view_51 = None
        add_47: "f32[2, 32, 512]" = torch.ops.aten.add.Tensor(add_46, add_38);  add_46 = add_38 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:250 in forward, code: self.input_layernorm(hidden_states),
        var_mean_10 = torch.ops.aten.var_mean.correction(add_47, [2], correction = 0, keepdim = True)
        getitem_55: "f32[2, 32, 1]" = var_mean_10[0]
        getitem_56: "f32[2, 32, 1]" = var_mean_10[1];  var_mean_10 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:195 in forward, code: qkv = self.query_key_value(hidden_states).view(hidden_shape).transpose(1, 2)
        permute_30: "f32[512, 1536]" = self._frozen_param97

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:250 in forward, code: self.input_layernorm(hidden_states),
        sub_12: "f32[2, 32, 512]" = torch.ops.aten.sub.Tensor(add_47, getitem_56);  getitem_56 = None
        add_48: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_55, 1e-05);  getitem_55 = None
        rsqrt_10: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_48);  add_48 = None
        mul_58: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(sub_12, rsqrt_10);  sub_12 = rsqrt_10 = None
        mul_59: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_58, arg61_1);  arg61_1 = None
        add_49: "f32[2, 32, 512]" = torch.ops.aten.add.Tensor(mul_59, arg62_1);  mul_59 = arg62_1 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:195 in forward, code: qkv = self.query_key_value(hidden_states).view(hidden_shape).transpose(1, 2)
        view_56: "f32[64, 512]" = torch.ops.aten.reshape.default(add_49, [64, 512]);  add_49 = None
        addmm_20: "f32[64, 1536]" = torch.ops.aten.addmm.default(arg64_1, view_56, permute_30);  arg64_1 = view_56 = permute_30 = None
        view_57: "f32[2, 32, 1536]" = torch.ops.aten.reshape.default(addmm_20, [2, 32, 1536]);  addmm_20 = None
        view_58: "f32[2, 32, 8, 192]" = torch.ops.aten.reshape.default(view_57, [2, 32, -1, 192]);  view_57 = None
        permute_31: "f32[2, 8, 32, 192]" = torch.ops.aten.permute.default(view_58, [0, 2, 1, 3]);  view_58 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:196 in forward, code: query_states, key_states, value_states = qkv.chunk(3, dim=-1)
        split_5 = torch.ops.aten.split.Tensor(permute_31, 64, -1);  permute_31 = None
        getitem_57: "f32[2, 8, 32, 64]" = split_5[0]
        getitem_58: "f32[2, 8, 32, 64]" = split_5[1]
        getitem_59: "f32[2, 8, 32, 64]" = split_5[2];  split_5 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:130 in apply_rotary_pos_emb, code: q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
        slice_44: "f32[2, 8, 32, 16]" = torch.ops.aten.slice.Tensor(getitem_57, 3, 0, 16)

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:134 in apply_rotary_pos_emb, code: q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
        mul_60: "f32[2, 8, 32, 16]" = torch.ops.aten.mul.Tensor(slice_44, unsqueeze_12)

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:103 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_49: "f32[2, 8, 32, 8]" = torch.ops.aten.slice.Tensor(slice_44, 3, 8, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:104 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_10: "f32[2, 8, 32, 8]" = torch.ops.aten.neg.default(slice_49);  slice_49 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:102 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_48: "f32[2, 8, 32, 8]" = torch.ops.aten.slice.Tensor(slice_44, 3, 0, 8);  slice_44 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:104 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_21: "f32[2, 8, 32, 16]" = torch.ops.aten.cat.default([neg_10, slice_48], -1);  neg_10 = slice_48 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:134 in apply_rotary_pos_emb, code: q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
        mul_61: "f32[2, 8, 32, 16]" = torch.ops.aten.mul.Tensor(cat_21, unsqueeze_13);  cat_21 = None
        add_50: "f32[2, 8, 32, 16]" = torch.ops.aten.add.Tensor(mul_60, mul_61);  mul_60 = mul_61 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:130 in apply_rotary_pos_emb, code: q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
        slice_45: "f32[2, 8, 32, 48]" = torch.ops.aten.slice.Tensor(getitem_57, 3, 16, 9223372036854775807);  getitem_57 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:138 in apply_rotary_pos_emb, code: q_embed = torch.cat([q_embed, q_pass], dim=-1)
        cat_23: "f32[2, 8, 32, 64]" = torch.ops.aten.cat.default([add_50, slice_45], -1);  add_50 = slice_45 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:131 in apply_rotary_pos_emb, code: k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
        slice_46: "f32[2, 8, 32, 16]" = torch.ops.aten.slice.Tensor(getitem_58, 3, 0, 16)

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:135 in apply_rotary_pos_emb, code: k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)
        mul_62: "f32[2, 8, 32, 16]" = torch.ops.aten.mul.Tensor(slice_46, unsqueeze_12);  unsqueeze_12 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:103 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        slice_51: "f32[2, 8, 32, 8]" = torch.ops.aten.slice.Tensor(slice_46, 3, 8, 9223372036854775807)

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:104 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        neg_11: "f32[2, 8, 32, 8]" = torch.ops.aten.neg.default(slice_51);  slice_51 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:102 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        slice_50: "f32[2, 8, 32, 8]" = torch.ops.aten.slice.Tensor(slice_46, 3, 0, 8);  slice_46 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:104 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        cat_22: "f32[2, 8, 32, 16]" = torch.ops.aten.cat.default([neg_11, slice_50], -1);  neg_11 = slice_50 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:135 in apply_rotary_pos_emb, code: k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)
        mul_63: "f32[2, 8, 32, 16]" = torch.ops.aten.mul.Tensor(cat_22, unsqueeze_13);  cat_22 = unsqueeze_13 = None
        add_51: "f32[2, 8, 32, 16]" = torch.ops.aten.add.Tensor(mul_62, mul_63);  mul_62 = mul_63 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:131 in apply_rotary_pos_emb, code: k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
        slice_47: "f32[2, 8, 32, 48]" = torch.ops.aten.slice.Tensor(getitem_58, 3, 16, 9223372036854775807);  getitem_58 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:139 in apply_rotary_pos_emb, code: k_embed = torch.cat([k_embed, k_pass], dim=-1)
        cat_24: "f32[2, 8, 32, 64]" = torch.ops.aten.cat.default([add_51, slice_47], -1);  add_51 = slice_47 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_5 = torch.ops.aten._scaled_dot_product_efficient_attention.default(cat_23, cat_24, getitem_59, expand_4, False, scale = 0.125);  cat_23 = cat_24 = getitem_59 = expand_4 = None
        getitem_60: "f32[2, 8, 32, 64]" = _scaled_dot_product_efficient_attention_5[0];  _scaled_dot_product_efficient_attention_5 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:223 in forward, code: attn_output = self.dense(attn_output)
        permute_33: "f32[512, 512]" = self._frozen_param98

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:46 in forward, code: hidden_states = self.dense_h_to_4h(hidden_states)
        permute_34: "f32[512, 2048]" = self._frozen_param99

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:48 in forward, code: hidden_states = self.dense_4h_to_h(hidden_states)
        permute_35: "f32[2048, 512]" = self._frozen_param100

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:261 in forward, code: mlp_output = self.mlp(self.post_attention_layernorm(hidden_states))
        mul_65: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_58, arg67_1);  mul_58 = arg67_1 = None
        add_53: "f32[2, 32, 512]" = torch.ops.aten.add.Tensor(mul_65, arg68_1);  mul_65 = arg68_1 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:46 in forward, code: hidden_states = self.dense_h_to_4h(hidden_states)
        view_63: "f32[64, 512]" = torch.ops.aten.reshape.default(add_53, [64, 512]);  add_53 = None
        mm_default_2: "f32[64, 2048]" = torch.ops.aten.mm.default(view_63, permute_34);  view_63 = permute_34 = None
        add_tensor_2: "f32[64, 2048]" = torch.ops.aten.add.Tensor(arg70_1, mm_default_2);  arg70_1 = mm_default_2 = None
        view_64: "f32[2, 32, 2048]" = torch.ops.aten.reshape.default(add_tensor_2, [2, 32, 2048]);  add_tensor_2 = None

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_66: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(view_64, 0.5)
        mul_67: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(view_64, 0.7071067811865476);  view_64 = None
        erf_5: "f32[2, 32, 2048]" = torch.ops.aten.erf.default(mul_67);  mul_67 = None
        add_54: "f32[2, 32, 2048]" = torch.ops.aten.add.Tensor(erf_5, 1);  erf_5 = None
        mul_68: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(mul_66, add_54);  mul_66 = add_54 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:48 in forward, code: hidden_states = self.dense_4h_to_h(hidden_states)
        view_65: "f32[64, 2048]" = torch.ops.aten.reshape.default(mul_68, [64, 2048]);  mul_68 = None
        mm_default_1: "f32[64, 512]" = torch.ops.aten.mm.default(view_65, permute_35);  view_65 = permute_35 = None
        add_tensor_1: "f32[64, 512]" = torch.ops.aten.add.Tensor(arg72_1, mm_default_1);  arg72_1 = mm_default_1 = None
        view_66: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(add_tensor_1, [2, 32, 512]);  add_tensor_1 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_32: "f32[2, 32, 8, 64]" = torch.ops.aten.permute.default(getitem_60, [0, 2, 1, 3]);  getitem_60 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:222 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_60: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(permute_32, [2, 32, -1]);  permute_32 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:223 in forward, code: attn_output = self.dense(attn_output)
        view_61: "f32[64, 512]" = torch.ops.aten.reshape.default(view_60, [64, 512]);  view_60 = None
        mm_default: "f32[64, 512]" = torch.ops.aten.mm.default(view_61, permute_33);  view_61 = permute_33 = None
        add_tensor: "f32[64, 512]" = torch.ops.aten.add.Tensor(arg66_1, mm_default);  arg66_1 = mm_default = None
        view_62: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(add_tensor, [2, 32, 512]);  add_tensor = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:263 in forward, code: hidden_states = mlp_output + attn_output + hidden_states
        add_55: "f32[2, 32, 512]" = torch.ops.aten.add.Tensor(view_66, view_62);  view_66 = view_62 = None
        add_56: "f32[2, 32, 512]" = torch.ops.aten.add.Tensor(add_55, add_47);  add_55 = add_47 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:357 in forward, code: hidden_states = self.final_layer_norm(hidden_states)
        var_mean_12 = torch.ops.aten.var_mean.correction(add_56, [2], correction = 0, keepdim = True)
        getitem_66: "f32[2, 32, 1]" = var_mean_12[0]
        getitem_67: "f32[2, 32, 1]" = var_mean_12[1];  var_mean_12 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:446 in forward, code: logits = self.lm_head(hidden_states)
        permute_36: "f32[512, 50304]" = self._frozen_param101

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:357 in forward, code: hidden_states = self.final_layer_norm(hidden_states)
        sub_14: "f32[2, 32, 512]" = torch.ops.aten.sub.Tensor(add_56, getitem_67);  add_56 = getitem_67 = None
        add_57: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_66, 1e-05);  getitem_66 = None
        rsqrt_12: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_57);  add_57 = None
        mul_69: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(sub_14, rsqrt_12);  sub_14 = rsqrt_12 = None
        mul_70: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_69, arg73_1);  mul_69 = arg73_1 = None
        add_58: "f32[2, 32, 512]" = torch.ops.aten.add.Tensor(mul_70, arg74_1);  mul_70 = arg74_1 = None

        # File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:446 in forward, code: logits = self.lm_head(hidden_states)
        view_67: "f32[64, 512]" = torch.ops.aten.reshape.default(add_58, [64, 512]);  add_58 = None
        mm: "f32[64, 50304]" = torch.ops.aten.mm.default(view_67, permute_36);  view_67 = permute_36 = None
        view_68: "f32[2, 32, 50304]" = torch.ops.aten.reshape.default(mm, [2, 32, 50304]);  mm = None
        return (view_68,)
