class <lambda>(torch.nn.Module):
    def forward(self, arg41_1: "i64[2, 32]"):
        # No stacktrace found for following nodes
        arg0_1: "f32[30522, 128]" = self._frozen_param0
        arg3_1: "f32[128]" = self._frozen_param3
        arg4_1: "f32[128]" = self._frozen_param4
        arg12_1: "f32[128]" = self._frozen_param12
        arg13_1: "f32[128]" = self._frozen_param13
        arg14_1: "f32[128]" = self._frozen_param14
        arg16_1: "f32[512]" = self._frozen_param16
        arg18_1: "f32[128]" = self._frozen_param18
        arg19_1: "f32[128]" = self._frozen_param19
        arg20_1: "f32[128]" = self._frozen_param20
        arg28_1: "f32[128]" = self._frozen_param28
        arg29_1: "f32[128]" = self._frozen_param29
        arg30_1: "f32[128]" = self._frozen_param30
        arg32_1: "f32[512]" = self._frozen_param32
        arg34_1: "f32[128]" = self._frozen_param34
        arg35_1: "f32[128]" = self._frozen_param35
        arg36_1: "f32[128]" = self._frozen_param36

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:101 in forward, code: token_type_embeddings = self.token_type_embeddings(token_type_ids)
        embedding_1: "f32[2, 32, 128]" = self._frozen_param41

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:104 in forward, code: position_embeddings = self.position_embeddings(position_ids)
        embedding_2: "f32[1, 32, 128]" = self._frozen_param42

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:100 in forward, code: inputs_embeds = self.word_embeddings(input_ids)
        embedding: "f32[2, 32, 128]" = torch.ops.aten.embedding.default(arg0_1, arg41_1, 0);  arg0_1 = arg41_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:102 in forward, code: embeddings = inputs_embeds + token_type_embeddings
        add: "f32[2, 32, 128]" = torch.ops.aten.add.Tensor(embedding, embedding_1);  embedding = embedding_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:105 in forward, code: embeddings = embeddings + position_embeddings
        add_1: "f32[2, 32, 128]" = torch.ops.aten.add.Tensor(add, embedding_2);  add = embedding_2 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:107 in forward, code: embeddings = self.LayerNorm(embeddings)
        var_mean = torch.ops.aten.var_mean.correction(add_1, [2], correction = 0, keepdim = True)
        getitem: "f32[2, 32, 1]" = var_mean[0]
        getitem_1: "f32[2, 32, 1]" = var_mean[1];  var_mean = None

        # No stacktrace found for following nodes
        cat_default_3: "f32[384]" = self._frozen_param55
        cat_default_2: "f32[128, 384]" = self._frozen_param56

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:107 in forward, code: embeddings = self.LayerNorm(embeddings)
        sub: "f32[2, 32, 128]" = torch.ops.aten.sub.Tensor(add_1, getitem_1);  add_1 = getitem_1 = None
        add_2: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem, 1e-12);  getitem = None
        rsqrt: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_2);  add_2 = None
        mul: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = rsqrt = None
        mul_1: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(mul, arg3_1);  mul = arg3_1 = None
        add_3: "f32[2, 32, 128]" = torch.ops.aten.add.Tensor(mul_1, arg4_1);  mul_1 = arg4_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view: "f32[64, 128]" = torch.ops.aten.reshape.default(add_3, [64, 128])

        # No stacktrace found for following nodes
        addmm_default_1: "f32[64, 384]" = torch.ops.aten.addmm.default(cat_default_3, view, cat_default_2);  cat_default_3 = view = cat_default_2 = None
        split_with_sizes_default_1 = torch.ops.aten.split_with_sizes.default(addmm_default_1, [128, 128, 128], 1);  addmm_default_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:179 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_21: "f32[64, 128]" = split_with_sizes_default_1[0]

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_22: "f32[64, 128]" = split_with_sizes_default_1[1]

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:178 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_23: "f32[64, 128]" = split_with_sizes_default_1[2];  split_with_sizes_default_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_1: "f32[2, 32, 128]" = torch.ops.aten.reshape.default(getitem_22, [2, 32, 128]);  getitem_22 = None
        view_2: "f32[2, 32, 2, 64]" = torch.ops.aten.reshape.default(view_1, [2, 32, -1, 64]);  view_1 = None
        permute_1: "f32[2, 2, 32, 64]" = torch.ops.aten.permute.default(view_2, [0, 2, 1, 3]);  view_2 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:178 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_4: "f32[2, 32, 128]" = torch.ops.aten.reshape.default(getitem_23, [2, 32, 128]);  getitem_23 = None
        view_5: "f32[2, 32, 2, 64]" = torch.ops.aten.reshape.default(view_4, [2, 32, -1, 64]);  view_4 = None
        permute_3: "f32[2, 2, 32, 64]" = torch.ops.aten.permute.default(view_5, [0, 2, 1, 3]);  view_5 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:179 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_7: "f32[2, 32, 128]" = torch.ops.aten.reshape.default(getitem_21, [2, 32, 128]);  getitem_21 = None
        view_8: "f32[2, 32, 2, 64]" = torch.ops.aten.reshape.default(view_7, [2, 32, -1, 64]);  view_7 = None
        permute_5: "f32[2, 2, 32, 64]" = torch.ops.aten.permute.default(view_8, [0, 2, 1, 3]);  view_8 = None

        # File: /workspace/work/model/deps/transformers/masking_utils.py:52 in and_mask, code: result = q_idx.new_ones((), dtype=torch.bool)
        full_default_1: "b8[]" = torch.ops.aten.full.default([], True, dtype = torch.bool, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # File: /workspace/work/model/deps/transformers/masking_utils.py:530 in sdpa_mask, code: q_arange = torch.arange(q_length, device=device) + q_offset
        iota_2: "i64[32]" = torch.ops.prims.iota.default(32, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)

        # File: /workspace/work/model/deps/transformers/masking_utils.py:390 in _non_vmap_expansion_sdpa, code: q_indices = q_indices[None, None, :, None]
        unsqueeze_3: "i64[1, 32]" = torch.ops.aten.unsqueeze.default(iota_2, 0);  iota_2 = None
        unsqueeze_4: "i64[1, 1, 32]" = torch.ops.aten.unsqueeze.default(unsqueeze_3, 1);  unsqueeze_3 = None
        unsqueeze_5: "i64[1, 1, 32, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_4, 3)

        # File: /workspace/work/model/deps/transformers/masking_utils.py:87 in bidirectional_mask_function, code: return q_idx >= 0
        ge: "b8[1, 1, 32, 1]" = torch.ops.aten.ge.Scalar(unsqueeze_5, 0);  unsqueeze_5 = None

        # File: /workspace/work/model/deps/transformers/masking_utils.py:54 in and_mask, code: result = result & mask(batch_idx, head_idx, q_idx, kv_idx).to(result.device)
        bitwise_and: "b8[1, 1, 32, 1]" = torch.ops.aten.bitwise_and.Tensor(full_default_1, ge);  full_default_1 = ge = None

        # File: /workspace/work/model/deps/transformers/masking_utils.py:835 in _preprocess_mask_arguments, code: attention_mask = attention_mask.to(device=inputs_embeds.device, dtype=torch.bool)
        full_default: "b8[2, 32]" = torch.ops.aten.full.default([2, 32], True, dtype = torch.bool, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # File: /workspace/work/model/deps/transformers/masking_utils.py:528 in sdpa_mask, code: batch_arange = torch.arange(batch_size, device=device)
        iota: "i64[2]" = torch.ops.prims.iota.default(2, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)

        # File: /workspace/work/model/deps/transformers/masking_utils.py:388 in _non_vmap_expansion_sdpa, code: batch_indices = batch_indices[:, None, None, None]
        unsqueeze: "i64[2, 1]" = torch.ops.aten.unsqueeze.default(iota, 1);  iota = None
        unsqueeze_1: "i64[2, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze, 2);  unsqueeze = None
        unsqueeze_2: "i64[2, 1, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_1, 3);  unsqueeze_1 = None

        # File: /workspace/work/model/deps/transformers/masking_utils.py:391 in _non_vmap_expansion_sdpa, code: kv_indices = kv_indices[None, None, None, :]
        unsqueeze_8: "i64[1, 1, 1, 32]" = torch.ops.aten.unsqueeze.default(unsqueeze_4, 2);  unsqueeze_4 = None

        # File: /workspace/work/model/deps/transformers/masking_utils.py:175 in inner_mask, code: return padding_mask[batch_idx, kv_idx]
        index: "b8[2, 1, 1, 32]" = torch.ops.aten.index.Tensor(full_default, [unsqueeze_2, unsqueeze_8]);  full_default = unsqueeze_2 = unsqueeze_8 = None

        # File: /workspace/work/model/deps/transformers/masking_utils.py:54 in and_mask, code: result = result & mask(batch_idx, head_idx, q_idx, kv_idx).to(result.device)
        bitwise_and_1: "b8[2, 1, 32, 32]" = torch.ops.aten.bitwise_and.Tensor(bitwise_and, index);  bitwise_and = index = None

        # File: /workspace/work/model/deps/transformers/masking_utils.py:539 in sdpa_mask, code: attention_mask = attention_mask.expand(batch_size, -1, q_length, kv_length)
        expand_2: "b8[2, 1, 32, 32]" = torch.ops.aten.expand.default(bitwise_and_1, [2, -1, 32, 32]);  bitwise_and_1 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        full_default_3: "f32[]" = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        full_default_2: "f32[]" = torch.ops.aten.full.default([], -inf, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where: "f32[2, 1, 32, 32]" = torch.ops.aten.where.self(expand_2, full_default_3, full_default_2);  expand_2 = full_default_3 = full_default_2 = None
        expand_3: "f32[2, 2, 32, 32]" = torch.ops.aten.expand.default(where, [2, 2, 32, 32]);  where = None
        _scaled_dot_product_efficient_attention = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_1, permute_3, permute_5, expand_3, False, scale = 0.125);  permute_1 = permute_3 = permute_5 = None
        getitem_2: "f32[2, 2, 32, 64]" = _scaled_dot_product_efficient_attention[0];  _scaled_dot_product_efficient_attention = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:291 in forward, code: hidden_states = self.dense(hidden_states)
        permute_7: "f32[128, 128]" = self._frozen_param46

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_6: "f32[2, 32, 2, 64]" = torch.ops.aten.permute.default(getitem_2, [0, 2, 1, 3]);  getitem_2 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:204 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_10: "f32[2, 32, 128]" = torch.ops.aten.reshape.default(permute_6, [2, 32, -1]);  permute_6 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:291 in forward, code: hidden_states = self.dense(hidden_states)
        view_11: "f32[64, 128]" = torch.ops.aten.reshape.default(view_10, [64, 128]);  view_10 = None
        mm_default_5: "f32[64, 128]" = torch.ops.aten.mm.default(view_11, permute_7);  view_11 = permute_7 = None
        add_tensor_5: "f32[64, 128]" = torch.ops.aten.add.Tensor(arg12_1, mm_default_5);  arg12_1 = mm_default_5 = None
        view_12: "f32[2, 32, 128]" = torch.ops.aten.reshape.default(add_tensor_5, [2, 32, 128]);  add_tensor_5 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:293 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_6: "f32[2, 32, 128]" = torch.ops.aten.add.Tensor(view_12, add_3);  view_12 = add_3 = None
        var_mean_1 = torch.ops.aten.var_mean.correction(add_6, [2], correction = 0, keepdim = True)
        getitem_6: "f32[2, 32, 1]" = var_mean_1[0]
        getitem_7: "f32[2, 32, 1]" = var_mean_1[1];  var_mean_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:337 in forward, code: hidden_states = self.dense(hidden_states)
        permute_8: "f32[128, 512]" = self._frozen_param47

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:350 in forward, code: hidden_states = self.dense(hidden_states)
        permute_9: "f32[512, 128]" = self._frozen_param48

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:293 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_1: "f32[2, 32, 128]" = torch.ops.aten.sub.Tensor(add_6, getitem_7);  add_6 = getitem_7 = None
        add_7: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_6, 1e-12);  getitem_6 = None
        rsqrt_1: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_7);  add_7 = None
        mul_2: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(sub_1, rsqrt_1);  sub_1 = rsqrt_1 = None
        mul_3: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(mul_2, arg13_1);  mul_2 = arg13_1 = None
        add_8: "f32[2, 32, 128]" = torch.ops.aten.add.Tensor(mul_3, arg14_1);  mul_3 = arg14_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:337 in forward, code: hidden_states = self.dense(hidden_states)
        view_13: "f32[64, 128]" = torch.ops.aten.reshape.default(add_8, [64, 128])
        mm_default_4: "f32[64, 512]" = torch.ops.aten.mm.default(view_13, permute_8);  view_13 = permute_8 = None
        add_tensor_4: "f32[64, 512]" = torch.ops.aten.add.Tensor(arg16_1, mm_default_4);  arg16_1 = mm_default_4 = None
        view_14: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(add_tensor_4, [2, 32, 512]);  add_tensor_4 = None

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_4: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(view_14, 0.5)
        mul_5: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(view_14, 0.7071067811865476);  view_14 = None
        erf: "f32[2, 32, 512]" = torch.ops.aten.erf.default(mul_5);  mul_5 = None
        add_9: "f32[2, 32, 512]" = torch.ops.aten.add.Tensor(erf, 1);  erf = None
        mul_6: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_4, add_9);  mul_4 = add_9 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:350 in forward, code: hidden_states = self.dense(hidden_states)
        view_15: "f32[64, 512]" = torch.ops.aten.reshape.default(mul_6, [64, 512]);  mul_6 = None
        mm_default_3: "f32[64, 128]" = torch.ops.aten.mm.default(view_15, permute_9);  view_15 = permute_9 = None
        add_tensor_3: "f32[64, 128]" = torch.ops.aten.add.Tensor(arg18_1, mm_default_3);  arg18_1 = mm_default_3 = None
        view_16: "f32[2, 32, 128]" = torch.ops.aten.reshape.default(add_tensor_3, [2, 32, 128]);  add_tensor_3 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:352 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_10: "f32[2, 32, 128]" = torch.ops.aten.add.Tensor(view_16, add_8);  view_16 = add_8 = None
        var_mean_2 = torch.ops.aten.var_mean.correction(add_10, [2], correction = 0, keepdim = True)
        getitem_8: "f32[2, 32, 1]" = var_mean_2[0]
        getitem_9: "f32[2, 32, 1]" = var_mean_2[1];  var_mean_2 = None

        # No stacktrace found for following nodes
        cat_default_1: "f32[384]" = self._frozen_param57
        cat_default: "f32[128, 384]" = self._frozen_param58

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:352 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_2: "f32[2, 32, 128]" = torch.ops.aten.sub.Tensor(add_10, getitem_9);  add_10 = getitem_9 = None
        add_11: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_8, 1e-12);  getitem_8 = None
        rsqrt_2: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_11);  add_11 = None
        mul_7: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(sub_2, rsqrt_2);  sub_2 = rsqrt_2 = None
        mul_8: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(mul_7, arg19_1);  mul_7 = arg19_1 = None
        add_12: "f32[2, 32, 128]" = torch.ops.aten.add.Tensor(mul_8, arg20_1);  mul_8 = arg20_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_17: "f32[64, 128]" = torch.ops.aten.reshape.default(add_12, [64, 128])

        # No stacktrace found for following nodes
        addmm_default: "f32[64, 384]" = torch.ops.aten.addmm.default(cat_default_1, view_17, cat_default);  cat_default_1 = view_17 = cat_default = None
        split_with_sizes_default = torch.ops.aten.split_with_sizes.default(addmm_default, [128, 128, 128], 1);  addmm_default = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:179 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_18: "f32[64, 128]" = split_with_sizes_default[0]

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_19: "f32[64, 128]" = split_with_sizes_default[1]

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:178 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_20: "f32[64, 128]" = split_with_sizes_default[2];  split_with_sizes_default = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_18: "f32[2, 32, 128]" = torch.ops.aten.reshape.default(getitem_19, [2, 32, 128]);  getitem_19 = None
        view_19: "f32[2, 32, 2, 64]" = torch.ops.aten.reshape.default(view_18, [2, 32, -1, 64]);  view_18 = None
        permute_11: "f32[2, 2, 32, 64]" = torch.ops.aten.permute.default(view_19, [0, 2, 1, 3]);  view_19 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:178 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_21: "f32[2, 32, 128]" = torch.ops.aten.reshape.default(getitem_20, [2, 32, 128]);  getitem_20 = None
        view_22: "f32[2, 32, 2, 64]" = torch.ops.aten.reshape.default(view_21, [2, 32, -1, 64]);  view_21 = None
        permute_13: "f32[2, 2, 32, 64]" = torch.ops.aten.permute.default(view_22, [0, 2, 1, 3]);  view_22 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:179 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_24: "f32[2, 32, 128]" = torch.ops.aten.reshape.default(getitem_18, [2, 32, 128]);  getitem_18 = None
        view_25: "f32[2, 32, 2, 64]" = torch.ops.aten.reshape.default(view_24, [2, 32, -1, 64]);  view_24 = None
        permute_15: "f32[2, 2, 32, 64]" = torch.ops.aten.permute.default(view_25, [0, 2, 1, 3]);  view_25 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_1 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_11, permute_13, permute_15, expand_3, False, scale = 0.125);  permute_11 = permute_13 = permute_15 = expand_3 = None
        getitem_10: "f32[2, 2, 32, 64]" = _scaled_dot_product_efficient_attention_1[0];  _scaled_dot_product_efficient_attention_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:291 in forward, code: hidden_states = self.dense(hidden_states)
        permute_17: "f32[128, 128]" = self._frozen_param52

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_16: "f32[2, 32, 2, 64]" = torch.ops.aten.permute.default(getitem_10, [0, 2, 1, 3]);  getitem_10 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:204 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_27: "f32[2, 32, 128]" = torch.ops.aten.reshape.default(permute_16, [2, 32, -1]);  permute_16 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:291 in forward, code: hidden_states = self.dense(hidden_states)
        view_28: "f32[64, 128]" = torch.ops.aten.reshape.default(view_27, [64, 128]);  view_27 = None
        mm_default_2: "f32[64, 128]" = torch.ops.aten.mm.default(view_28, permute_17);  view_28 = permute_17 = None
        add_tensor_2: "f32[64, 128]" = torch.ops.aten.add.Tensor(arg28_1, mm_default_2);  arg28_1 = mm_default_2 = None
        view_29: "f32[2, 32, 128]" = torch.ops.aten.reshape.default(add_tensor_2, [2, 32, 128]);  add_tensor_2 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:293 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_13: "f32[2, 32, 128]" = torch.ops.aten.add.Tensor(view_29, add_12);  view_29 = add_12 = None
        var_mean_3 = torch.ops.aten.var_mean.correction(add_13, [2], correction = 0, keepdim = True)
        getitem_14: "f32[2, 32, 1]" = var_mean_3[0]
        getitem_15: "f32[2, 32, 1]" = var_mean_3[1];  var_mean_3 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:337 in forward, code: hidden_states = self.dense(hidden_states)
        permute_18: "f32[128, 512]" = self._frozen_param53

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:350 in forward, code: hidden_states = self.dense(hidden_states)
        permute_19: "f32[512, 128]" = self._frozen_param54

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:293 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_3: "f32[2, 32, 128]" = torch.ops.aten.sub.Tensor(add_13, getitem_15);  add_13 = getitem_15 = None
        add_14: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_14, 1e-12);  getitem_14 = None
        rsqrt_3: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_14);  add_14 = None
        mul_9: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(sub_3, rsqrt_3);  sub_3 = rsqrt_3 = None
        mul_10: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(mul_9, arg29_1);  mul_9 = arg29_1 = None
        add_15: "f32[2, 32, 128]" = torch.ops.aten.add.Tensor(mul_10, arg30_1);  mul_10 = arg30_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:337 in forward, code: hidden_states = self.dense(hidden_states)
        view_30: "f32[64, 128]" = torch.ops.aten.reshape.default(add_15, [64, 128])
        mm_default_1: "f32[64, 512]" = torch.ops.aten.mm.default(view_30, permute_18);  view_30 = permute_18 = None
        add_tensor_1: "f32[64, 512]" = torch.ops.aten.add.Tensor(arg32_1, mm_default_1);  arg32_1 = mm_default_1 = None
        view_31: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(add_tensor_1, [2, 32, 512]);  add_tensor_1 = None

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_11: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(view_31, 0.5)
        mul_12: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(view_31, 0.7071067811865476);  view_31 = None
        erf_1: "f32[2, 32, 512]" = torch.ops.aten.erf.default(mul_12);  mul_12 = None
        add_16: "f32[2, 32, 512]" = torch.ops.aten.add.Tensor(erf_1, 1);  erf_1 = None
        mul_13: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_11, add_16);  mul_11 = add_16 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:350 in forward, code: hidden_states = self.dense(hidden_states)
        view_32: "f32[64, 512]" = torch.ops.aten.reshape.default(mul_13, [64, 512]);  mul_13 = None
        mm_default: "f32[64, 128]" = torch.ops.aten.mm.default(view_32, permute_19);  view_32 = permute_19 = None
        add_tensor: "f32[64, 128]" = torch.ops.aten.add.Tensor(arg34_1, mm_default);  arg34_1 = mm_default = None
        view_33: "f32[2, 32, 128]" = torch.ops.aten.reshape.default(add_tensor, [2, 32, 128]);  add_tensor = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:352 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_17: "f32[2, 32, 128]" = torch.ops.aten.add.Tensor(view_33, add_15);  view_33 = add_15 = None
        var_mean_4 = torch.ops.aten.var_mean.correction(add_17, [2], correction = 0, keepdim = True)
        getitem_16: "f32[2, 32, 1]" = var_mean_4[0]
        getitem_17: "f32[2, 32, 1]" = var_mean_4[1];  var_mean_4 = None
        sub_4: "f32[2, 32, 128]" = torch.ops.aten.sub.Tensor(add_17, getitem_17);  add_17 = getitem_17 = None
        add_18: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_16, 1e-12);  getitem_16 = None
        rsqrt_4: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_18);  add_18 = None
        mul_14: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(sub_4, rsqrt_4);  sub_4 = rsqrt_4 = None
        mul_15: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(mul_14, arg35_1);  mul_14 = arg35_1 = None
        add_19: "f32[2, 32, 128]" = torch.ops.aten.add.Tensor(mul_15, arg36_1);  mul_15 = arg36_1 = None
        return (add_19,)
