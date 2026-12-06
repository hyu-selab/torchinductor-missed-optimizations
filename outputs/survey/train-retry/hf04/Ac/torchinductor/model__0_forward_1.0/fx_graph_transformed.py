class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "i64[2, 32]", primals_2: "i64[1, 512]", primals_3: "i64[1, 512]", primals_4: "f32[30522, 128]", primals_5: "f32[2, 128]", primals_6: "f32[512, 128]", primals_7: "f32[128]", primals_8: "f32[128]", primals_9: "f32[128, 128]", primals_10: "f32[128]", primals_11: "f32[128, 128]", primals_12: "f32[128]", primals_13: "f32[128, 128]", primals_14: "f32[128]", primals_15: "f32[128, 128]", primals_16: "f32[128]", primals_17: "f32[128]", primals_18: "f32[128]", primals_19: "f32[512, 128]", primals_20: "f32[512]", primals_21: "f32[128, 512]", primals_22: "f32[128]", primals_23: "f32[128]", primals_24: "f32[128]", primals_25: "f32[128, 128]", primals_26: "f32[128]", primals_27: "f32[128, 128]", primals_28: "f32[128]", primals_29: "f32[128, 128]", primals_30: "f32[128]", primals_31: "f32[128, 128]", primals_32: "f32[128]", primals_33: "f32[128]", primals_34: "f32[128]", primals_35: "f32[512, 128]", primals_36: "f32[512]", primals_37: "f32[128, 512]", primals_38: "f32[128]", primals_39: "f32[128]", primals_40: "f32[128]", primals_41: "f32[128, 128]", primals_42: "f32[128]"):
        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:85 in forward, code: position_ids = self.position_ids[:, cache_length : seq_length + cache_length]
        slice_1: "i64[1, 32]" = torch.ops.aten.slice.Tensor(primals_2, 1, 0, 32)

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:93 in forward, code: buffered_token_type_ids = self.token_type_ids.expand(position_ids.shape[0], -1)
        expand: "i64[1, 512]" = torch.ops.aten.expand.default(primals_3, [1, -1]);  primals_3 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:94 in forward, code: buffered_token_type_ids = torch.gather(buffered_token_type_ids, dim=1, index=position_ids)
        gather: "i64[1, 32]" = torch.ops.aten.gather.default(expand, 1, slice_1);  expand = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:95 in forward, code: token_type_ids = buffered_token_type_ids.expand(batch_size, seq_length)
        expand_1: "i64[2, 32]" = torch.ops.aten.expand.default(gather, [2, 32]);  gather = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:100 in forward, code: inputs_embeds = self.word_embeddings(input_ids)
        embedding: "f32[2, 32, 128]" = torch.ops.aten.embedding.default(primals_4, primals_1, 0);  primals_4 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:101 in forward, code: token_type_embeddings = self.token_type_embeddings(token_type_ids)
        embedding_1: "f32[2, 32, 128]" = torch.ops.aten.embedding.default(primals_5, expand_1);  primals_5 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:102 in forward, code: embeddings = inputs_embeds + token_type_embeddings
        add: "f32[2, 32, 128]" = torch.ops.aten.add.Tensor(embedding, embedding_1);  embedding = embedding_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:104 in forward, code: position_embeddings = self.position_embeddings(position_ids)
        embedding_2: "f32[1, 32, 128]" = torch.ops.aten.embedding.default(primals_6, slice_1);  primals_6 = slice_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:105 in forward, code: embeddings = embeddings + position_embeddings
        add_1: "f32[2, 32, 128]" = torch.ops.aten.add.Tensor(add, embedding_2);  add = embedding_2 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:107 in forward, code: embeddings = self.LayerNorm(embeddings)
        var_mean = torch.ops.aten.var_mean.correction(add_1, [2], correction = 0, keepdim = True)
        getitem: "f32[2, 32, 1]" = var_mean[0]
        getitem_1: "f32[2, 32, 1]" = var_mean[1];  var_mean = None
        add_2: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem, 1e-12);  getitem = None
        rsqrt: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_2);  add_2 = None
        sub: "f32[2, 32, 128]" = torch.ops.aten.sub.Tensor(add_1, getitem_1);  add_1 = getitem_1 = None
        mul: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = None
        mul_1: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(mul, primals_7)
        add_3: "f32[2, 32, 128]" = torch.ops.aten.add.Tensor(mul_1, primals_8);  mul_1 = primals_8 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:108 in forward, code: embeddings = self.dropout(embeddings)
        inductor_seeds_default: "i64[5]" = torch.ops.prims.inductor_seeds.default(5, device(type='cuda', index=0))
        inductor_lookup_seed_default: "i64[]" = torch.ops.prims.inductor_lookup_seed.default(inductor_seeds_default, 0)
        inductor_random_default_4: "f32[2, 32, 128]" = torch.ops.prims.inductor_random.default([2, 32, 128], inductor_lookup_seed_default, 'rand');  inductor_lookup_seed_default = None
        gt: "b8[2, 32, 128]" = torch.ops.aten.gt.Scalar(inductor_random_default_4, 0.1);  inductor_random_default_4 = None
        mul_2: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(gt, add_3);  add_3 = None
        mul_3: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(mul_2, 1.1111111111111112);  mul_2 = None

        # File: /workspace/work/model/deps/transformers/masking_utils.py:835 in _preprocess_mask_arguments, code: attention_mask = attention_mask.to(device=inputs_embeds.device, dtype=torch.bool)
        full_default: "b8[2, 32]" = torch.ops.aten.full.default([2, 32], True, dtype = torch.bool, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # File: /workspace/work/model/deps/transformers/masking_utils.py:528 in sdpa_mask, code: batch_arange = torch.arange(batch_size, device=device)
        iota: "i64[2]" = torch.ops.prims.iota.default(2, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)

        # File: /workspace/work/model/deps/transformers/masking_utils.py:530 in sdpa_mask, code: q_arange = torch.arange(q_length, device=device) + q_offset
        iota_2: "i64[32]" = torch.ops.prims.iota.default(32, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)

        # File: /workspace/work/model/deps/transformers/masking_utils.py:388 in _non_vmap_expansion_sdpa, code: batch_indices = batch_indices[:, None, None, None]
        unsqueeze: "i64[2, 1]" = torch.ops.aten.unsqueeze.default(iota, 1);  iota = None
        unsqueeze_1: "i64[2, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze, 2);  unsqueeze = None
        unsqueeze_2: "i64[2, 1, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_1, 3);  unsqueeze_1 = None

        # File: /workspace/work/model/deps/transformers/masking_utils.py:390 in _non_vmap_expansion_sdpa, code: q_indices = q_indices[None, None, :, None]
        unsqueeze_3: "i64[1, 32]" = torch.ops.aten.unsqueeze.default(iota_2, 0);  iota_2 = None
        unsqueeze_4: "i64[1, 1, 32]" = torch.ops.aten.unsqueeze.default(unsqueeze_3, 1);  unsqueeze_3 = None
        unsqueeze_5: "i64[1, 1, 32, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_4, 3)

        # File: /workspace/work/model/deps/transformers/masking_utils.py:391 in _non_vmap_expansion_sdpa, code: kv_indices = kv_indices[None, None, None, :]
        unsqueeze_8: "i64[1, 1, 1, 32]" = torch.ops.aten.unsqueeze.default(unsqueeze_4, 2);  unsqueeze_4 = None

        # File: /workspace/work/model/deps/transformers/masking_utils.py:52 in and_mask, code: result = q_idx.new_ones((), dtype=torch.bool)
        full_default_1: "b8[]" = torch.ops.aten.full.default([], True, dtype = torch.bool, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # File: /workspace/work/model/deps/transformers/masking_utils.py:87 in bidirectional_mask_function, code: return q_idx >= 0
        ge: "b8[1, 1, 32, 1]" = torch.ops.aten.ge.Scalar(unsqueeze_5, 0);  unsqueeze_5 = None

        # File: /workspace/work/model/deps/transformers/masking_utils.py:54 in and_mask, code: result = result & mask(batch_idx, head_idx, q_idx, kv_idx).to(result.device)
        bitwise_and: "b8[1, 1, 32, 1]" = torch.ops.aten.bitwise_and.Tensor(full_default_1, ge);  full_default_1 = ge = None

        # File: /workspace/work/model/deps/transformers/masking_utils.py:175 in inner_mask, code: return padding_mask[batch_idx, kv_idx]
        index: "b8[2, 1, 1, 32]" = torch.ops.aten.index.Tensor(full_default, [unsqueeze_2, unsqueeze_8]);  full_default = unsqueeze_2 = unsqueeze_8 = None

        # File: /workspace/work/model/deps/transformers/masking_utils.py:54 in and_mask, code: result = result & mask(batch_idx, head_idx, q_idx, kv_idx).to(result.device)
        bitwise_and_1: "b8[2, 1, 32, 32]" = torch.ops.aten.bitwise_and.Tensor(bitwise_and, index);  bitwise_and = index = None

        # File: /workspace/work/model/deps/transformers/masking_utils.py:539 in sdpa_mask, code: attention_mask = attention_mask.expand(batch_size, -1, q_length, kv_length)
        expand_2: "b8[2, 1, 32, 32]" = torch.ops.aten.expand.default(bitwise_and_1, [2, -1, 32, 32]);  bitwise_and_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view: "f32[64, 128]" = torch.ops.aten.reshape.default(mul_3, [64, 128])
        permute: "f32[128, 128]" = torch.ops.aten.permute.default(primals_9, [1, 0])
        addmm: "f32[64, 128]" = torch.ops.aten.addmm.default(primals_10, view, permute);  primals_10 = permute = None
        view_1: "f32[2, 32, 128]" = torch.ops.aten.reshape.default(addmm, [2, 32, 128]);  addmm = None
        view_2: "f32[2, 32, 2, 64]" = torch.ops.aten.reshape.default(view_1, [2, 32, -1, 64]);  view_1 = None
        permute_1: "f32[2, 2, 32, 64]" = torch.ops.aten.permute.default(view_2, [0, 2, 1, 3]);  view_2 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:178 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        permute_2: "f32[128, 128]" = torch.ops.aten.permute.default(primals_11, [1, 0])
        addmm_1: "f32[64, 128]" = torch.ops.aten.addmm.default(primals_12, view, permute_2);  primals_12 = permute_2 = None
        view_4: "f32[2, 32, 128]" = torch.ops.aten.reshape.default(addmm_1, [2, 32, 128]);  addmm_1 = None
        view_5: "f32[2, 32, 2, 64]" = torch.ops.aten.reshape.default(view_4, [2, 32, -1, 64]);  view_4 = None
        permute_3: "f32[2, 2, 32, 64]" = torch.ops.aten.permute.default(view_5, [0, 2, 1, 3]);  view_5 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:179 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        permute_4: "f32[128, 128]" = torch.ops.aten.permute.default(primals_13, [1, 0])
        addmm_2: "f32[64, 128]" = torch.ops.aten.addmm.default(primals_14, view, permute_4);  primals_14 = permute_4 = None
        view_7: "f32[2, 32, 128]" = torch.ops.aten.reshape.default(addmm_2, [2, 32, 128]);  addmm_2 = None
        view_8: "f32[2, 32, 2, 64]" = torch.ops.aten.reshape.default(view_7, [2, 32, -1, 64]);  view_7 = None
        permute_5: "f32[2, 2, 32, 64]" = torch.ops.aten.permute.default(view_8, [0, 2, 1, 3]);  view_8 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        full_default_2: "f32[]" = torch.ops.aten.full.default([], -inf, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        full_default_3: "f32[]" = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where: "f32[2, 1, 32, 32]" = torch.ops.aten.where.self(expand_2, full_default_3, full_default_2);  expand_2 = full_default_3 = full_default_2 = None
        expand_3: "f32[2, 2, 32, 32]" = torch.ops.aten.expand.default(where, [2, 2, 32, 32]);  where = None
        _scaled_dot_product_efficient_attention = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_1, permute_3, permute_5, expand_3, True, 0.1, scale = 0.125)
        getitem_2: "f32[2, 2, 32, 64]" = _scaled_dot_product_efficient_attention[0]
        getitem_3: "f32[2, 2, 32]" = _scaled_dot_product_efficient_attention[1]
        getitem_4: "i64[]" = _scaled_dot_product_efficient_attention[2]
        getitem_5: "i64[]" = _scaled_dot_product_efficient_attention[3];  _scaled_dot_product_efficient_attention = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_6: "f32[2, 32, 2, 64]" = torch.ops.aten.permute.default(getitem_2, [0, 2, 1, 3])

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:204 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_10: "f32[2, 32, 128]" = torch.ops.aten.reshape.default(permute_6, [2, 32, -1]);  permute_6 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:291 in forward, code: hidden_states = self.dense(hidden_states)
        view_11: "f32[64, 128]" = torch.ops.aten.reshape.default(view_10, [64, 128]);  view_10 = None
        permute_7: "f32[128, 128]" = torch.ops.aten.permute.default(primals_15, [1, 0])
        mm_default_3: "f32[64, 128]" = torch.ops.aten.mm.default(view_11, permute_7);  view_11 = permute_7 = None
        add_tensor_3: "f32[64, 128]" = torch.ops.aten.add.Tensor(primals_16, mm_default_3);  primals_16 = mm_default_3 = None
        view_12: "f32[2, 32, 128]" = torch.ops.aten.reshape.default(add_tensor_3, [2, 32, 128]);  add_tensor_3 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:292 in forward, code: hidden_states = self.dropout(hidden_states)
        inductor_lookup_seed_default_1: "i64[]" = torch.ops.prims.inductor_lookup_seed.default(inductor_seeds_default, 1)
        inductor_random_default_3: "f32[2, 32, 128]" = torch.ops.prims.inductor_random.default([2, 32, 128], inductor_lookup_seed_default_1, 'rand');  inductor_lookup_seed_default_1 = None
        gt_1: "b8[2, 32, 128]" = torch.ops.aten.gt.Scalar(inductor_random_default_3, 0.1);  inductor_random_default_3 = None
        mul_4: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(gt_1, view_12);  view_12 = None
        mul_5: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(mul_4, 1.1111111111111112);  mul_4 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:293 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_6: "f32[2, 32, 128]" = torch.ops.aten.add.Tensor(mul_5, mul_3);  mul_5 = mul_3 = None
        var_mean_1 = torch.ops.aten.var_mean.correction(add_6, [2], correction = 0, keepdim = True)
        getitem_6: "f32[2, 32, 1]" = var_mean_1[0]
        getitem_7: "f32[2, 32, 1]" = var_mean_1[1];  var_mean_1 = None
        add_7: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_6, 1e-12);  getitem_6 = None
        rsqrt_1: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_7);  add_7 = None
        sub_1: "f32[2, 32, 128]" = torch.ops.aten.sub.Tensor(add_6, getitem_7);  add_6 = getitem_7 = None
        mul_6: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(sub_1, rsqrt_1);  sub_1 = None
        mul_7: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(mul_6, primals_17)
        add_8: "f32[2, 32, 128]" = torch.ops.aten.add.Tensor(mul_7, primals_18);  mul_7 = primals_18 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:337 in forward, code: hidden_states = self.dense(hidden_states)
        view_13: "f32[64, 128]" = torch.ops.aten.reshape.default(add_8, [64, 128])
        permute_8: "f32[128, 512]" = torch.ops.aten.permute.default(primals_19, [1, 0])
        addmm_4: "f32[64, 512]" = torch.ops.aten.addmm.default(primals_20, view_13, permute_8);  primals_20 = permute_8 = None
        view_14: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(addmm_4, [2, 32, 512])

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_8: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(view_14, 0.5)
        mul_9: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(view_14, 0.7071067811865476);  view_14 = None
        erf: "f32[2, 32, 512]" = torch.ops.aten.erf.default(mul_9);  mul_9 = None
        add_9: "f32[2, 32, 512]" = torch.ops.aten.add.Tensor(erf, 1);  erf = None
        mul_10: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_8, add_9);  mul_8 = add_9 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:350 in forward, code: hidden_states = self.dense(hidden_states)
        view_15: "f32[64, 512]" = torch.ops.aten.reshape.default(mul_10, [64, 512]);  mul_10 = None
        permute_9: "f32[512, 128]" = torch.ops.aten.permute.default(primals_21, [1, 0])
        mm_default_2: "f32[64, 128]" = torch.ops.aten.mm.default(view_15, permute_9);  permute_9 = None
        add_tensor_2: "f32[64, 128]" = torch.ops.aten.add.Tensor(primals_22, mm_default_2);  primals_22 = mm_default_2 = None
        view_16: "f32[2, 32, 128]" = torch.ops.aten.reshape.default(add_tensor_2, [2, 32, 128]);  add_tensor_2 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:351 in forward, code: hidden_states = self.dropout(hidden_states)
        inductor_lookup_seed_default_2: "i64[]" = torch.ops.prims.inductor_lookup_seed.default(inductor_seeds_default, 2)
        inductor_random_default_2: "f32[2, 32, 128]" = torch.ops.prims.inductor_random.default([2, 32, 128], inductor_lookup_seed_default_2, 'rand');  inductor_lookup_seed_default_2 = None
        gt_2: "b8[2, 32, 128]" = torch.ops.aten.gt.Scalar(inductor_random_default_2, 0.1);  inductor_random_default_2 = None
        mul_11: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(gt_2, view_16);  view_16 = None
        mul_12: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(mul_11, 1.1111111111111112);  mul_11 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:352 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_10: "f32[2, 32, 128]" = torch.ops.aten.add.Tensor(mul_12, add_8);  mul_12 = add_8 = None
        var_mean_2 = torch.ops.aten.var_mean.correction(add_10, [2], correction = 0, keepdim = True)
        getitem_8: "f32[2, 32, 1]" = var_mean_2[0]
        getitem_9: "f32[2, 32, 1]" = var_mean_2[1];  var_mean_2 = None
        add_11: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_8, 1e-12);  getitem_8 = None
        rsqrt_2: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_11);  add_11 = None
        sub_2: "f32[2, 32, 128]" = torch.ops.aten.sub.Tensor(add_10, getitem_9);  add_10 = getitem_9 = None
        mul_13: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(sub_2, rsqrt_2);  sub_2 = None
        mul_14: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(mul_13, primals_23)
        add_12: "f32[2, 32, 128]" = torch.ops.aten.add.Tensor(mul_14, primals_24);  mul_14 = primals_24 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_17: "f32[64, 128]" = torch.ops.aten.reshape.default(add_12, [64, 128])
        permute_10: "f32[128, 128]" = torch.ops.aten.permute.default(primals_25, [1, 0])
        addmm_6: "f32[64, 128]" = torch.ops.aten.addmm.default(primals_26, view_17, permute_10);  primals_26 = permute_10 = None
        view_18: "f32[2, 32, 128]" = torch.ops.aten.reshape.default(addmm_6, [2, 32, 128]);  addmm_6 = None
        view_19: "f32[2, 32, 2, 64]" = torch.ops.aten.reshape.default(view_18, [2, 32, -1, 64]);  view_18 = None
        permute_11: "f32[2, 2, 32, 64]" = torch.ops.aten.permute.default(view_19, [0, 2, 1, 3]);  view_19 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:178 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        permute_12: "f32[128, 128]" = torch.ops.aten.permute.default(primals_27, [1, 0])
        addmm_7: "f32[64, 128]" = torch.ops.aten.addmm.default(primals_28, view_17, permute_12);  primals_28 = permute_12 = None
        view_21: "f32[2, 32, 128]" = torch.ops.aten.reshape.default(addmm_7, [2, 32, 128]);  addmm_7 = None
        view_22: "f32[2, 32, 2, 64]" = torch.ops.aten.reshape.default(view_21, [2, 32, -1, 64]);  view_21 = None
        permute_13: "f32[2, 2, 32, 64]" = torch.ops.aten.permute.default(view_22, [0, 2, 1, 3]);  view_22 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:179 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        permute_14: "f32[128, 128]" = torch.ops.aten.permute.default(primals_29, [1, 0])
        addmm_8: "f32[64, 128]" = torch.ops.aten.addmm.default(primals_30, view_17, permute_14);  primals_30 = permute_14 = None
        view_24: "f32[2, 32, 128]" = torch.ops.aten.reshape.default(addmm_8, [2, 32, 128]);  addmm_8 = None
        view_25: "f32[2, 32, 2, 64]" = torch.ops.aten.reshape.default(view_24, [2, 32, -1, 64]);  view_24 = None
        permute_15: "f32[2, 2, 32, 64]" = torch.ops.aten.permute.default(view_25, [0, 2, 1, 3]);  view_25 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_1 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_11, permute_13, permute_15, expand_3, True, 0.1, scale = 0.125)
        getitem_10: "f32[2, 2, 32, 64]" = _scaled_dot_product_efficient_attention_1[0]
        getitem_11: "f32[2, 2, 32]" = _scaled_dot_product_efficient_attention_1[1]
        getitem_12: "i64[]" = _scaled_dot_product_efficient_attention_1[2]
        getitem_13: "i64[]" = _scaled_dot_product_efficient_attention_1[3];  _scaled_dot_product_efficient_attention_1 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_16: "f32[2, 32, 2, 64]" = torch.ops.aten.permute.default(getitem_10, [0, 2, 1, 3])

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:204 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_27: "f32[2, 32, 128]" = torch.ops.aten.reshape.default(permute_16, [2, 32, -1]);  permute_16 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:291 in forward, code: hidden_states = self.dense(hidden_states)
        view_28: "f32[64, 128]" = torch.ops.aten.reshape.default(view_27, [64, 128]);  view_27 = None
        permute_17: "f32[128, 128]" = torch.ops.aten.permute.default(primals_31, [1, 0])
        mm_default_1: "f32[64, 128]" = torch.ops.aten.mm.default(view_28, permute_17);  view_28 = permute_17 = None
        add_tensor_1: "f32[64, 128]" = torch.ops.aten.add.Tensor(primals_32, mm_default_1);  primals_32 = mm_default_1 = None
        view_29: "f32[2, 32, 128]" = torch.ops.aten.reshape.default(add_tensor_1, [2, 32, 128]);  add_tensor_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:292 in forward, code: hidden_states = self.dropout(hidden_states)
        inductor_lookup_seed_default_3: "i64[]" = torch.ops.prims.inductor_lookup_seed.default(inductor_seeds_default, 3)
        inductor_random_default_1: "f32[2, 32, 128]" = torch.ops.prims.inductor_random.default([2, 32, 128], inductor_lookup_seed_default_3, 'rand');  inductor_lookup_seed_default_3 = None
        gt_3: "b8[2, 32, 128]" = torch.ops.aten.gt.Scalar(inductor_random_default_1, 0.1);  inductor_random_default_1 = None
        mul_15: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(gt_3, view_29);  view_29 = None
        mul_16: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(mul_15, 1.1111111111111112);  mul_15 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:293 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_13: "f32[2, 32, 128]" = torch.ops.aten.add.Tensor(mul_16, add_12);  mul_16 = add_12 = None
        var_mean_3 = torch.ops.aten.var_mean.correction(add_13, [2], correction = 0, keepdim = True)
        getitem_14: "f32[2, 32, 1]" = var_mean_3[0]
        getitem_15: "f32[2, 32, 1]" = var_mean_3[1];  var_mean_3 = None
        add_14: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_14, 1e-12);  getitem_14 = None
        rsqrt_3: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_14);  add_14 = None
        sub_3: "f32[2, 32, 128]" = torch.ops.aten.sub.Tensor(add_13, getitem_15);  add_13 = getitem_15 = None
        mul_17: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(sub_3, rsqrt_3);  sub_3 = None
        mul_18: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(mul_17, primals_33)
        add_15: "f32[2, 32, 128]" = torch.ops.aten.add.Tensor(mul_18, primals_34);  mul_18 = primals_34 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:337 in forward, code: hidden_states = self.dense(hidden_states)
        view_30: "f32[64, 128]" = torch.ops.aten.reshape.default(add_15, [64, 128])
        permute_18: "f32[128, 512]" = torch.ops.aten.permute.default(primals_35, [1, 0])
        addmm_10: "f32[64, 512]" = torch.ops.aten.addmm.default(primals_36, view_30, permute_18);  primals_36 = permute_18 = None
        view_31: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(addmm_10, [2, 32, 512])

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_19: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(view_31, 0.5)
        mul_20: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(view_31, 0.7071067811865476);  view_31 = None
        erf_1: "f32[2, 32, 512]" = torch.ops.aten.erf.default(mul_20);  mul_20 = None
        add_16: "f32[2, 32, 512]" = torch.ops.aten.add.Tensor(erf_1, 1);  erf_1 = None
        mul_21: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_19, add_16);  mul_19 = add_16 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:350 in forward, code: hidden_states = self.dense(hidden_states)
        view_32: "f32[64, 512]" = torch.ops.aten.reshape.default(mul_21, [64, 512]);  mul_21 = None
        permute_19: "f32[512, 128]" = torch.ops.aten.permute.default(primals_37, [1, 0])
        mm_default: "f32[64, 128]" = torch.ops.aten.mm.default(view_32, permute_19);  permute_19 = None
        add_tensor: "f32[64, 128]" = torch.ops.aten.add.Tensor(primals_38, mm_default);  primals_38 = mm_default = None
        view_33: "f32[2, 32, 128]" = torch.ops.aten.reshape.default(add_tensor, [2, 32, 128]);  add_tensor = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:351 in forward, code: hidden_states = self.dropout(hidden_states)
        inductor_lookup_seed_default_4: "i64[]" = torch.ops.prims.inductor_lookup_seed.default(inductor_seeds_default, 4);  inductor_seeds_default = None
        inductor_random_default: "f32[2, 32, 128]" = torch.ops.prims.inductor_random.default([2, 32, 128], inductor_lookup_seed_default_4, 'rand');  inductor_lookup_seed_default_4 = None
        gt_4: "b8[2, 32, 128]" = torch.ops.aten.gt.Scalar(inductor_random_default, 0.1);  inductor_random_default = None
        mul_22: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(gt_4, view_33);  view_33 = None
        mul_23: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(mul_22, 1.1111111111111112);  mul_22 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:352 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_17: "f32[2, 32, 128]" = torch.ops.aten.add.Tensor(mul_23, add_15);  mul_23 = add_15 = None
        var_mean_4 = torch.ops.aten.var_mean.correction(add_17, [2], correction = 0, keepdim = True)
        getitem_16: "f32[2, 32, 1]" = var_mean_4[0]
        getitem_17: "f32[2, 32, 1]" = var_mean_4[1];  var_mean_4 = None
        add_18: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_16, 1e-12);  getitem_16 = None
        rsqrt_4: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_18);  add_18 = None
        sub_4: "f32[2, 32, 128]" = torch.ops.aten.sub.Tensor(add_17, getitem_17)
        mul_24: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(sub_4, rsqrt_4);  sub_4 = None
        mul_25: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(mul_24, primals_39);  mul_24 = None
        add_19: "f32[2, 32, 128]" = torch.ops.aten.add.Tensor(mul_25, primals_40);  mul_25 = primals_40 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:352 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_5: "f32[2, 32, 128]" = torch.ops.aten.sub.Tensor(add_17, getitem_17);  add_17 = getitem_17 = None
        mul_26: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(sub_5, rsqrt_4);  sub_5 = None
        div: "f32[2, 32, 1]" = torch.ops.aten.div.Tensor(rsqrt_4, 128);  rsqrt_4 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:350 in forward, code: hidden_states = self.dense(hidden_states)
        permute_22: "f32[512, 64]" = torch.ops.aten.permute.default(view_32, [1, 0]);  view_32 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:337 in forward, code: hidden_states = self.dense(hidden_states)
        permute_25: "f32[128, 64]" = torch.ops.aten.permute.default(view_30, [1, 0]);  view_30 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:293 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        div_1: "f32[2, 32, 1]" = torch.ops.aten.div.Tensor(rsqrt_3, 128);  rsqrt_3 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:179 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        permute_33: "f32[128, 64]" = torch.ops.aten.permute.default(view_17, [1, 0]);  view_17 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:352 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        div_2: "f32[2, 32, 1]" = torch.ops.aten.div.Tensor(rsqrt_2, 128);  rsqrt_2 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:350 in forward, code: hidden_states = self.dense(hidden_states)
        permute_44: "f32[512, 64]" = torch.ops.aten.permute.default(view_15, [1, 0]);  view_15 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:337 in forward, code: hidden_states = self.dense(hidden_states)
        permute_47: "f32[128, 64]" = torch.ops.aten.permute.default(view_13, [1, 0]);  view_13 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:293 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        div_3: "f32[2, 32, 1]" = torch.ops.aten.div.Tensor(rsqrt_1, 128);  rsqrt_1 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:179 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        permute_55: "f32[128, 64]" = torch.ops.aten.permute.default(view, [1, 0]);  view = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:107 in forward, code: embeddings = self.LayerNorm(embeddings)
        div_4: "f32[2, 32, 1]" = torch.ops.aten.div.Tensor(rsqrt, 128);  rsqrt = None
        return (add_19, primals_1, primals_2, primals_7, primals_9, primals_11, primals_13, primals_15, primals_17, primals_19, primals_21, primals_23, primals_25, primals_27, primals_29, primals_31, primals_33, primals_35, primals_37, primals_39, expand_1, mul, gt, permute_1, permute_3, permute_5, expand_3, getitem_2, getitem_3, getitem_4, getitem_5, gt_1, mul_6, addmm_4, gt_2, mul_13, permute_11, permute_13, permute_15, getitem_10, getitem_11, getitem_12, getitem_13, gt_3, mul_17, addmm_10, gt_4, mul_26, div, permute_22, permute_25, div_1, permute_33, div_2, permute_44, permute_47, div_3, permute_55, div_4)
