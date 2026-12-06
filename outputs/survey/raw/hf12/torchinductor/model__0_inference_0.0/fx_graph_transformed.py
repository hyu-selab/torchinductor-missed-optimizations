class <lambda>(torch.nn.Module):
    def forward(self, arg73_1: "i64[2, 32]"):
        # No stacktrace found for following nodes
        arg0_1: "f32[30522, 256]" = self._frozen_param0
        arg3_1: "f32[256]" = self._frozen_param3
        arg4_1: "f32[256]" = self._frozen_param4
        arg12_1: "f32[256]" = self._frozen_param12
        arg13_1: "f32[256]" = self._frozen_param13
        arg14_1: "f32[256]" = self._frozen_param14
        arg16_1: "f32[1024]" = self._frozen_param16
        arg18_1: "f32[256]" = self._frozen_param18
        arg19_1: "f32[256]" = self._frozen_param19
        arg20_1: "f32[256]" = self._frozen_param20
        arg28_1: "f32[256]" = self._frozen_param28
        arg29_1: "f32[256]" = self._frozen_param29
        arg30_1: "f32[256]" = self._frozen_param30
        arg32_1: "f32[1024]" = self._frozen_param32
        arg34_1: "f32[256]" = self._frozen_param34
        arg35_1: "f32[256]" = self._frozen_param35
        arg36_1: "f32[256]" = self._frozen_param36
        arg44_1: "f32[256]" = self._frozen_param44
        arg45_1: "f32[256]" = self._frozen_param45
        arg46_1: "f32[256]" = self._frozen_param46
        arg48_1: "f32[1024]" = self._frozen_param48
        arg50_1: "f32[256]" = self._frozen_param50
        arg51_1: "f32[256]" = self._frozen_param51
        arg52_1: "f32[256]" = self._frozen_param52
        arg60_1: "f32[256]" = self._frozen_param60
        arg61_1: "f32[256]" = self._frozen_param61
        arg62_1: "f32[256]" = self._frozen_param62
        arg64_1: "f32[1024]" = self._frozen_param64
        arg66_1: "f32[256]" = self._frozen_param66
        arg67_1: "f32[256]" = self._frozen_param67
        arg68_1: "f32[256]" = self._frozen_param68

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:101 in forward, code: token_type_embeddings = self.token_type_embeddings(token_type_ids)
        embedding_1: "f32[2, 32, 256]" = self._frozen_param73

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:104 in forward, code: position_embeddings = self.position_embeddings(position_ids)
        embedding_2: "f32[1, 32, 256]" = self._frozen_param74

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:100 in forward, code: inputs_embeds = self.word_embeddings(input_ids)
        embedding: "f32[2, 32, 256]" = torch.ops.aten.embedding.default(arg0_1, arg73_1, 0);  arg0_1 = arg73_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:102 in forward, code: embeddings = inputs_embeds + token_type_embeddings
        add: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(embedding, embedding_1);  embedding = embedding_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:105 in forward, code: embeddings = embeddings + position_embeddings
        add_1: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(add, embedding_2);  add = embedding_2 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:107 in forward, code: embeddings = self.LayerNorm(embeddings)
        var_mean = torch.ops.aten.var_mean.correction(add_1, [2], correction = 0, keepdim = True)
        getitem: "f32[2, 32, 1]" = var_mean[0]
        getitem_1: "f32[2, 32, 1]" = var_mean[1];  var_mean = None

        # No stacktrace found for following nodes
        cat_default_7: "f32[768]" = self._frozen_param99
        cat_default_6: "f32[256, 768]" = self._frozen_param100

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:107 in forward, code: embeddings = self.LayerNorm(embeddings)
        sub: "f32[2, 32, 256]" = torch.ops.aten.sub.Tensor(add_1, getitem_1);  add_1 = getitem_1 = None
        add_2: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem, 1e-12);  getitem = None
        rsqrt: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_2);  add_2 = None
        mul: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = rsqrt = None
        mul_1: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(mul, arg3_1);  mul = arg3_1 = None
        add_3: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(mul_1, arg4_1);  mul_1 = arg4_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view: "f32[64, 256]" = torch.ops.aten.reshape.default(add_3, [64, 256])

        # No stacktrace found for following nodes
        addmm_default_3: "f32[64, 768]" = torch.ops.aten.addmm.default(cat_default_7, view, cat_default_6);  cat_default_7 = view = cat_default_6 = None
        split_with_sizes_default_3 = torch.ops.aten.split_with_sizes.default(addmm_default_3, [256, 256, 256], 1);  addmm_default_3 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:179 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_43: "f32[64, 256]" = split_with_sizes_default_3[0]

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_44: "f32[64, 256]" = split_with_sizes_default_3[1]

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:178 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_45: "f32[64, 256]" = split_with_sizes_default_3[2];  split_with_sizes_default_3 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_1: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(getitem_44, [2, 32, 256]);  getitem_44 = None
        view_2: "f32[2, 32, 4, 64]" = torch.ops.aten.reshape.default(view_1, [2, 32, -1, 64]);  view_1 = None
        permute_1: "f32[2, 4, 32, 64]" = torch.ops.aten.permute.default(view_2, [0, 2, 1, 3]);  view_2 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:178 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_4: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(getitem_45, [2, 32, 256]);  getitem_45 = None
        view_5: "f32[2, 32, 4, 64]" = torch.ops.aten.reshape.default(view_4, [2, 32, -1, 64]);  view_4 = None
        permute_3: "f32[2, 4, 32, 64]" = torch.ops.aten.permute.default(view_5, [0, 2, 1, 3]);  view_5 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:179 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_7: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(getitem_43, [2, 32, 256]);  getitem_43 = None
        view_8: "f32[2, 32, 4, 64]" = torch.ops.aten.reshape.default(view_7, [2, 32, -1, 64]);  view_7 = None
        permute_5: "f32[2, 4, 32, 64]" = torch.ops.aten.permute.default(view_8, [0, 2, 1, 3]);  view_8 = None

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
        expand_3: "f32[2, 4, 32, 32]" = torch.ops.aten.expand.default(where, [2, 4, 32, 32]);  where = None
        _scaled_dot_product_efficient_attention = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_1, permute_3, permute_5, expand_3, False, scale = 0.125);  permute_1 = permute_3 = permute_5 = None
        getitem_2: "f32[2, 4, 32, 64]" = _scaled_dot_product_efficient_attention[0];  _scaled_dot_product_efficient_attention = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:291 in forward, code: hidden_states = self.dense(hidden_states)
        permute_7: "f32[256, 256]" = self._frozen_param78

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_6: "f32[2, 32, 4, 64]" = torch.ops.aten.permute.default(getitem_2, [0, 2, 1, 3]);  getitem_2 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:204 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_10: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(permute_6, [2, 32, -1]);  permute_6 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:291 in forward, code: hidden_states = self.dense(hidden_states)
        view_11: "f32[64, 256]" = torch.ops.aten.reshape.default(view_10, [64, 256]);  view_10 = None
        mm_default_11: "f32[64, 256]" = torch.ops.aten.mm.default(view_11, permute_7);  view_11 = permute_7 = None
        add_tensor_11: "f32[64, 256]" = torch.ops.aten.add.Tensor(arg12_1, mm_default_11);  arg12_1 = mm_default_11 = None
        view_12: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(add_tensor_11, [2, 32, 256]);  add_tensor_11 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:293 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_6: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(view_12, add_3);  view_12 = add_3 = None
        var_mean_1 = torch.ops.aten.var_mean.correction(add_6, [2], correction = 0, keepdim = True)
        getitem_6: "f32[2, 32, 1]" = var_mean_1[0]
        getitem_7: "f32[2, 32, 1]" = var_mean_1[1];  var_mean_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:337 in forward, code: hidden_states = self.dense(hidden_states)
        permute_8: "f32[256, 1024]" = self._frozen_param79

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:350 in forward, code: hidden_states = self.dense(hidden_states)
        permute_9: "f32[1024, 256]" = self._frozen_param80

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:293 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_1: "f32[2, 32, 256]" = torch.ops.aten.sub.Tensor(add_6, getitem_7);  add_6 = getitem_7 = None
        add_7: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_6, 1e-12);  getitem_6 = None
        rsqrt_1: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_7);  add_7 = None
        mul_2: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(sub_1, rsqrt_1);  sub_1 = rsqrt_1 = None
        mul_3: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(mul_2, arg13_1);  mul_2 = arg13_1 = None
        add_8: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(mul_3, arg14_1);  mul_3 = arg14_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:337 in forward, code: hidden_states = self.dense(hidden_states)
        view_13: "f32[64, 256]" = torch.ops.aten.reshape.default(add_8, [64, 256])
        mm_default_10: "f32[64, 1024]" = torch.ops.aten.mm.default(view_13, permute_8);  view_13 = permute_8 = None
        add_tensor_10: "f32[64, 1024]" = torch.ops.aten.add.Tensor(arg16_1, mm_default_10);  arg16_1 = mm_default_10 = None
        view_14: "f32[2, 32, 1024]" = torch.ops.aten.reshape.default(add_tensor_10, [2, 32, 1024]);  add_tensor_10 = None

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_4: "f32[2, 32, 1024]" = torch.ops.aten.mul.Tensor(view_14, 0.5)
        mul_5: "f32[2, 32, 1024]" = torch.ops.aten.mul.Tensor(view_14, 0.7071067811865476);  view_14 = None
        erf: "f32[2, 32, 1024]" = torch.ops.aten.erf.default(mul_5);  mul_5 = None
        add_9: "f32[2, 32, 1024]" = torch.ops.aten.add.Tensor(erf, 1);  erf = None
        mul_6: "f32[2, 32, 1024]" = torch.ops.aten.mul.Tensor(mul_4, add_9);  mul_4 = add_9 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:350 in forward, code: hidden_states = self.dense(hidden_states)
        view_15: "f32[64, 1024]" = torch.ops.aten.reshape.default(mul_6, [64, 1024]);  mul_6 = None
        mm_default_9: "f32[64, 256]" = torch.ops.aten.mm.default(view_15, permute_9);  view_15 = permute_9 = None
        add_tensor_9: "f32[64, 256]" = torch.ops.aten.add.Tensor(arg18_1, mm_default_9);  arg18_1 = mm_default_9 = None
        view_16: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(add_tensor_9, [2, 32, 256]);  add_tensor_9 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:352 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_10: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(view_16, add_8);  view_16 = add_8 = None
        var_mean_2 = torch.ops.aten.var_mean.correction(add_10, [2], correction = 0, keepdim = True)
        getitem_8: "f32[2, 32, 1]" = var_mean_2[0]
        getitem_9: "f32[2, 32, 1]" = var_mean_2[1];  var_mean_2 = None

        # No stacktrace found for following nodes
        cat_default_5: "f32[768]" = self._frozen_param101
        cat_default_4: "f32[256, 768]" = self._frozen_param102

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:352 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_2: "f32[2, 32, 256]" = torch.ops.aten.sub.Tensor(add_10, getitem_9);  add_10 = getitem_9 = None
        add_11: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_8, 1e-12);  getitem_8 = None
        rsqrt_2: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_11);  add_11 = None
        mul_7: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(sub_2, rsqrt_2);  sub_2 = rsqrt_2 = None
        mul_8: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(mul_7, arg19_1);  mul_7 = arg19_1 = None
        add_12: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(mul_8, arg20_1);  mul_8 = arg20_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_17: "f32[64, 256]" = torch.ops.aten.reshape.default(add_12, [64, 256])

        # No stacktrace found for following nodes
        addmm_default_2: "f32[64, 768]" = torch.ops.aten.addmm.default(cat_default_5, view_17, cat_default_4);  cat_default_5 = view_17 = cat_default_4 = None
        split_with_sizes_default_2 = torch.ops.aten.split_with_sizes.default(addmm_default_2, [256, 256, 256], 1);  addmm_default_2 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:179 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_40: "f32[64, 256]" = split_with_sizes_default_2[0]

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_41: "f32[64, 256]" = split_with_sizes_default_2[1]

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:178 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_42: "f32[64, 256]" = split_with_sizes_default_2[2];  split_with_sizes_default_2 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_18: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(getitem_41, [2, 32, 256]);  getitem_41 = None
        view_19: "f32[2, 32, 4, 64]" = torch.ops.aten.reshape.default(view_18, [2, 32, -1, 64]);  view_18 = None
        permute_11: "f32[2, 4, 32, 64]" = torch.ops.aten.permute.default(view_19, [0, 2, 1, 3]);  view_19 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:178 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_21: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(getitem_42, [2, 32, 256]);  getitem_42 = None
        view_22: "f32[2, 32, 4, 64]" = torch.ops.aten.reshape.default(view_21, [2, 32, -1, 64]);  view_21 = None
        permute_13: "f32[2, 4, 32, 64]" = torch.ops.aten.permute.default(view_22, [0, 2, 1, 3]);  view_22 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:179 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_24: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(getitem_40, [2, 32, 256]);  getitem_40 = None
        view_25: "f32[2, 32, 4, 64]" = torch.ops.aten.reshape.default(view_24, [2, 32, -1, 64]);  view_24 = None
        permute_15: "f32[2, 4, 32, 64]" = torch.ops.aten.permute.default(view_25, [0, 2, 1, 3]);  view_25 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_1 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_11, permute_13, permute_15, expand_3, False, scale = 0.125);  permute_11 = permute_13 = permute_15 = None
        getitem_10: "f32[2, 4, 32, 64]" = _scaled_dot_product_efficient_attention_1[0];  _scaled_dot_product_efficient_attention_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:291 in forward, code: hidden_states = self.dense(hidden_states)
        permute_17: "f32[256, 256]" = self._frozen_param84

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_16: "f32[2, 32, 4, 64]" = torch.ops.aten.permute.default(getitem_10, [0, 2, 1, 3]);  getitem_10 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:204 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_27: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(permute_16, [2, 32, -1]);  permute_16 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:291 in forward, code: hidden_states = self.dense(hidden_states)
        view_28: "f32[64, 256]" = torch.ops.aten.reshape.default(view_27, [64, 256]);  view_27 = None
        mm_default_8: "f32[64, 256]" = torch.ops.aten.mm.default(view_28, permute_17);  view_28 = permute_17 = None
        add_tensor_8: "f32[64, 256]" = torch.ops.aten.add.Tensor(arg28_1, mm_default_8);  arg28_1 = mm_default_8 = None
        view_29: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(add_tensor_8, [2, 32, 256]);  add_tensor_8 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:293 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_13: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(view_29, add_12);  view_29 = add_12 = None
        var_mean_3 = torch.ops.aten.var_mean.correction(add_13, [2], correction = 0, keepdim = True)
        getitem_14: "f32[2, 32, 1]" = var_mean_3[0]
        getitem_15: "f32[2, 32, 1]" = var_mean_3[1];  var_mean_3 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:337 in forward, code: hidden_states = self.dense(hidden_states)
        permute_18: "f32[256, 1024]" = self._frozen_param85

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:350 in forward, code: hidden_states = self.dense(hidden_states)
        permute_19: "f32[1024, 256]" = self._frozen_param86

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:293 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_3: "f32[2, 32, 256]" = torch.ops.aten.sub.Tensor(add_13, getitem_15);  add_13 = getitem_15 = None
        add_14: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_14, 1e-12);  getitem_14 = None
        rsqrt_3: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_14);  add_14 = None
        mul_9: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(sub_3, rsqrt_3);  sub_3 = rsqrt_3 = None
        mul_10: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(mul_9, arg29_1);  mul_9 = arg29_1 = None
        add_15: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(mul_10, arg30_1);  mul_10 = arg30_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:337 in forward, code: hidden_states = self.dense(hidden_states)
        view_30: "f32[64, 256]" = torch.ops.aten.reshape.default(add_15, [64, 256])
        mm_default_7: "f32[64, 1024]" = torch.ops.aten.mm.default(view_30, permute_18);  view_30 = permute_18 = None
        add_tensor_7: "f32[64, 1024]" = torch.ops.aten.add.Tensor(arg32_1, mm_default_7);  arg32_1 = mm_default_7 = None
        view_31: "f32[2, 32, 1024]" = torch.ops.aten.reshape.default(add_tensor_7, [2, 32, 1024]);  add_tensor_7 = None

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_11: "f32[2, 32, 1024]" = torch.ops.aten.mul.Tensor(view_31, 0.5)
        mul_12: "f32[2, 32, 1024]" = torch.ops.aten.mul.Tensor(view_31, 0.7071067811865476);  view_31 = None
        erf_1: "f32[2, 32, 1024]" = torch.ops.aten.erf.default(mul_12);  mul_12 = None
        add_16: "f32[2, 32, 1024]" = torch.ops.aten.add.Tensor(erf_1, 1);  erf_1 = None
        mul_13: "f32[2, 32, 1024]" = torch.ops.aten.mul.Tensor(mul_11, add_16);  mul_11 = add_16 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:350 in forward, code: hidden_states = self.dense(hidden_states)
        view_32: "f32[64, 1024]" = torch.ops.aten.reshape.default(mul_13, [64, 1024]);  mul_13 = None
        mm_default_6: "f32[64, 256]" = torch.ops.aten.mm.default(view_32, permute_19);  view_32 = permute_19 = None
        add_tensor_6: "f32[64, 256]" = torch.ops.aten.add.Tensor(arg34_1, mm_default_6);  arg34_1 = mm_default_6 = None
        view_33: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(add_tensor_6, [2, 32, 256]);  add_tensor_6 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:352 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_17: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(view_33, add_15);  view_33 = add_15 = None
        var_mean_4 = torch.ops.aten.var_mean.correction(add_17, [2], correction = 0, keepdim = True)
        getitem_16: "f32[2, 32, 1]" = var_mean_4[0]
        getitem_17: "f32[2, 32, 1]" = var_mean_4[1];  var_mean_4 = None

        # No stacktrace found for following nodes
        cat_default_3: "f32[768]" = self._frozen_param103
        cat_default_2: "f32[256, 768]" = self._frozen_param104

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:352 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_4: "f32[2, 32, 256]" = torch.ops.aten.sub.Tensor(add_17, getitem_17);  add_17 = getitem_17 = None
        add_18: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_16, 1e-12);  getitem_16 = None
        rsqrt_4: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_18);  add_18 = None
        mul_14: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(sub_4, rsqrt_4);  sub_4 = rsqrt_4 = None
        mul_15: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(mul_14, arg35_1);  mul_14 = arg35_1 = None
        add_19: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(mul_15, arg36_1);  mul_15 = arg36_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_34: "f32[64, 256]" = torch.ops.aten.reshape.default(add_19, [64, 256])

        # No stacktrace found for following nodes
        addmm_default_1: "f32[64, 768]" = torch.ops.aten.addmm.default(cat_default_3, view_34, cat_default_2);  cat_default_3 = view_34 = cat_default_2 = None
        split_with_sizes_default_1 = torch.ops.aten.split_with_sizes.default(addmm_default_1, [256, 256, 256], 1);  addmm_default_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:179 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_37: "f32[64, 256]" = split_with_sizes_default_1[0]

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_38: "f32[64, 256]" = split_with_sizes_default_1[1]

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:178 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_39: "f32[64, 256]" = split_with_sizes_default_1[2];  split_with_sizes_default_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_35: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(getitem_38, [2, 32, 256]);  getitem_38 = None
        view_36: "f32[2, 32, 4, 64]" = torch.ops.aten.reshape.default(view_35, [2, 32, -1, 64]);  view_35 = None
        permute_21: "f32[2, 4, 32, 64]" = torch.ops.aten.permute.default(view_36, [0, 2, 1, 3]);  view_36 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:178 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_38: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(getitem_39, [2, 32, 256]);  getitem_39 = None
        view_39: "f32[2, 32, 4, 64]" = torch.ops.aten.reshape.default(view_38, [2, 32, -1, 64]);  view_38 = None
        permute_23: "f32[2, 4, 32, 64]" = torch.ops.aten.permute.default(view_39, [0, 2, 1, 3]);  view_39 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:179 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_41: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(getitem_37, [2, 32, 256]);  getitem_37 = None
        view_42: "f32[2, 32, 4, 64]" = torch.ops.aten.reshape.default(view_41, [2, 32, -1, 64]);  view_41 = None
        permute_25: "f32[2, 4, 32, 64]" = torch.ops.aten.permute.default(view_42, [0, 2, 1, 3]);  view_42 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_2 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_21, permute_23, permute_25, expand_3, False, scale = 0.125);  permute_21 = permute_23 = permute_25 = None
        getitem_18: "f32[2, 4, 32, 64]" = _scaled_dot_product_efficient_attention_2[0];  _scaled_dot_product_efficient_attention_2 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:291 in forward, code: hidden_states = self.dense(hidden_states)
        permute_27: "f32[256, 256]" = self._frozen_param90

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_26: "f32[2, 32, 4, 64]" = torch.ops.aten.permute.default(getitem_18, [0, 2, 1, 3]);  getitem_18 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:204 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_44: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(permute_26, [2, 32, -1]);  permute_26 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:291 in forward, code: hidden_states = self.dense(hidden_states)
        view_45: "f32[64, 256]" = torch.ops.aten.reshape.default(view_44, [64, 256]);  view_44 = None
        mm_default_5: "f32[64, 256]" = torch.ops.aten.mm.default(view_45, permute_27);  view_45 = permute_27 = None
        add_tensor_5: "f32[64, 256]" = torch.ops.aten.add.Tensor(arg44_1, mm_default_5);  arg44_1 = mm_default_5 = None
        view_46: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(add_tensor_5, [2, 32, 256]);  add_tensor_5 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:293 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_20: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(view_46, add_19);  view_46 = add_19 = None
        var_mean_5 = torch.ops.aten.var_mean.correction(add_20, [2], correction = 0, keepdim = True)
        getitem_22: "f32[2, 32, 1]" = var_mean_5[0]
        getitem_23: "f32[2, 32, 1]" = var_mean_5[1];  var_mean_5 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:337 in forward, code: hidden_states = self.dense(hidden_states)
        permute_28: "f32[256, 1024]" = self._frozen_param91

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:350 in forward, code: hidden_states = self.dense(hidden_states)
        permute_29: "f32[1024, 256]" = self._frozen_param92

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:293 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_5: "f32[2, 32, 256]" = torch.ops.aten.sub.Tensor(add_20, getitem_23);  add_20 = getitem_23 = None
        add_21: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_22, 1e-12);  getitem_22 = None
        rsqrt_5: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_21);  add_21 = None
        mul_16: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(sub_5, rsqrt_5);  sub_5 = rsqrt_5 = None
        mul_17: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(mul_16, arg45_1);  mul_16 = arg45_1 = None
        add_22: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(mul_17, arg46_1);  mul_17 = arg46_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:337 in forward, code: hidden_states = self.dense(hidden_states)
        view_47: "f32[64, 256]" = torch.ops.aten.reshape.default(add_22, [64, 256])
        mm_default_4: "f32[64, 1024]" = torch.ops.aten.mm.default(view_47, permute_28);  view_47 = permute_28 = None
        add_tensor_4: "f32[64, 1024]" = torch.ops.aten.add.Tensor(arg48_1, mm_default_4);  arg48_1 = mm_default_4 = None
        view_48: "f32[2, 32, 1024]" = torch.ops.aten.reshape.default(add_tensor_4, [2, 32, 1024]);  add_tensor_4 = None

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_18: "f32[2, 32, 1024]" = torch.ops.aten.mul.Tensor(view_48, 0.5)
        mul_19: "f32[2, 32, 1024]" = torch.ops.aten.mul.Tensor(view_48, 0.7071067811865476);  view_48 = None
        erf_2: "f32[2, 32, 1024]" = torch.ops.aten.erf.default(mul_19);  mul_19 = None
        add_23: "f32[2, 32, 1024]" = torch.ops.aten.add.Tensor(erf_2, 1);  erf_2 = None
        mul_20: "f32[2, 32, 1024]" = torch.ops.aten.mul.Tensor(mul_18, add_23);  mul_18 = add_23 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:350 in forward, code: hidden_states = self.dense(hidden_states)
        view_49: "f32[64, 1024]" = torch.ops.aten.reshape.default(mul_20, [64, 1024]);  mul_20 = None
        mm_default_3: "f32[64, 256]" = torch.ops.aten.mm.default(view_49, permute_29);  view_49 = permute_29 = None
        add_tensor_3: "f32[64, 256]" = torch.ops.aten.add.Tensor(arg50_1, mm_default_3);  arg50_1 = mm_default_3 = None
        view_50: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(add_tensor_3, [2, 32, 256]);  add_tensor_3 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:352 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_24: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(view_50, add_22);  view_50 = add_22 = None
        var_mean_6 = torch.ops.aten.var_mean.correction(add_24, [2], correction = 0, keepdim = True)
        getitem_24: "f32[2, 32, 1]" = var_mean_6[0]
        getitem_25: "f32[2, 32, 1]" = var_mean_6[1];  var_mean_6 = None

        # No stacktrace found for following nodes
        cat_default_1: "f32[768]" = self._frozen_param105
        cat_default: "f32[256, 768]" = self._frozen_param106

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:352 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_6: "f32[2, 32, 256]" = torch.ops.aten.sub.Tensor(add_24, getitem_25);  add_24 = getitem_25 = None
        add_25: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_24, 1e-12);  getitem_24 = None
        rsqrt_6: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_25);  add_25 = None
        mul_21: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(sub_6, rsqrt_6);  sub_6 = rsqrt_6 = None
        mul_22: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(mul_21, arg51_1);  mul_21 = arg51_1 = None
        add_26: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(mul_22, arg52_1);  mul_22 = arg52_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_51: "f32[64, 256]" = torch.ops.aten.reshape.default(add_26, [64, 256])

        # No stacktrace found for following nodes
        addmm_default: "f32[64, 768]" = torch.ops.aten.addmm.default(cat_default_1, view_51, cat_default);  cat_default_1 = view_51 = cat_default = None
        split_with_sizes_default = torch.ops.aten.split_with_sizes.default(addmm_default, [256, 256, 256], 1);  addmm_default = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:179 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_34: "f32[64, 256]" = split_with_sizes_default[0]

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_35: "f32[64, 256]" = split_with_sizes_default[1]

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:178 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_36: "f32[64, 256]" = split_with_sizes_default[2];  split_with_sizes_default = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_52: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(getitem_35, [2, 32, 256]);  getitem_35 = None
        view_53: "f32[2, 32, 4, 64]" = torch.ops.aten.reshape.default(view_52, [2, 32, -1, 64]);  view_52 = None
        permute_31: "f32[2, 4, 32, 64]" = torch.ops.aten.permute.default(view_53, [0, 2, 1, 3]);  view_53 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:178 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_55: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(getitem_36, [2, 32, 256]);  getitem_36 = None
        view_56: "f32[2, 32, 4, 64]" = torch.ops.aten.reshape.default(view_55, [2, 32, -1, 64]);  view_55 = None
        permute_33: "f32[2, 4, 32, 64]" = torch.ops.aten.permute.default(view_56, [0, 2, 1, 3]);  view_56 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:179 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_58: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(getitem_34, [2, 32, 256]);  getitem_34 = None
        view_59: "f32[2, 32, 4, 64]" = torch.ops.aten.reshape.default(view_58, [2, 32, -1, 64]);  view_58 = None
        permute_35: "f32[2, 4, 32, 64]" = torch.ops.aten.permute.default(view_59, [0, 2, 1, 3]);  view_59 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_3 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_31, permute_33, permute_35, expand_3, False, scale = 0.125);  permute_31 = permute_33 = permute_35 = expand_3 = None
        getitem_26: "f32[2, 4, 32, 64]" = _scaled_dot_product_efficient_attention_3[0];  _scaled_dot_product_efficient_attention_3 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:291 in forward, code: hidden_states = self.dense(hidden_states)
        permute_37: "f32[256, 256]" = self._frozen_param96

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_36: "f32[2, 32, 4, 64]" = torch.ops.aten.permute.default(getitem_26, [0, 2, 1, 3]);  getitem_26 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:204 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_61: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(permute_36, [2, 32, -1]);  permute_36 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:291 in forward, code: hidden_states = self.dense(hidden_states)
        view_62: "f32[64, 256]" = torch.ops.aten.reshape.default(view_61, [64, 256]);  view_61 = None
        mm_default_2: "f32[64, 256]" = torch.ops.aten.mm.default(view_62, permute_37);  view_62 = permute_37 = None
        add_tensor_2: "f32[64, 256]" = torch.ops.aten.add.Tensor(arg60_1, mm_default_2);  arg60_1 = mm_default_2 = None
        view_63: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(add_tensor_2, [2, 32, 256]);  add_tensor_2 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:293 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_27: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(view_63, add_26);  view_63 = add_26 = None
        var_mean_7 = torch.ops.aten.var_mean.correction(add_27, [2], correction = 0, keepdim = True)
        getitem_30: "f32[2, 32, 1]" = var_mean_7[0]
        getitem_31: "f32[2, 32, 1]" = var_mean_7[1];  var_mean_7 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:337 in forward, code: hidden_states = self.dense(hidden_states)
        permute_38: "f32[256, 1024]" = self._frozen_param97

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:350 in forward, code: hidden_states = self.dense(hidden_states)
        permute_39: "f32[1024, 256]" = self._frozen_param98

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:293 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_7: "f32[2, 32, 256]" = torch.ops.aten.sub.Tensor(add_27, getitem_31);  add_27 = getitem_31 = None
        add_28: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_30, 1e-12);  getitem_30 = None
        rsqrt_7: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_28);  add_28 = None
        mul_23: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(sub_7, rsqrt_7);  sub_7 = rsqrt_7 = None
        mul_24: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(mul_23, arg61_1);  mul_23 = arg61_1 = None
        add_29: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(mul_24, arg62_1);  mul_24 = arg62_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:337 in forward, code: hidden_states = self.dense(hidden_states)
        view_64: "f32[64, 256]" = torch.ops.aten.reshape.default(add_29, [64, 256])
        mm_default_1: "f32[64, 1024]" = torch.ops.aten.mm.default(view_64, permute_38);  view_64 = permute_38 = None
        add_tensor_1: "f32[64, 1024]" = torch.ops.aten.add.Tensor(arg64_1, mm_default_1);  arg64_1 = mm_default_1 = None
        view_65: "f32[2, 32, 1024]" = torch.ops.aten.reshape.default(add_tensor_1, [2, 32, 1024]);  add_tensor_1 = None

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_25: "f32[2, 32, 1024]" = torch.ops.aten.mul.Tensor(view_65, 0.5)
        mul_26: "f32[2, 32, 1024]" = torch.ops.aten.mul.Tensor(view_65, 0.7071067811865476);  view_65 = None
        erf_3: "f32[2, 32, 1024]" = torch.ops.aten.erf.default(mul_26);  mul_26 = None
        add_30: "f32[2, 32, 1024]" = torch.ops.aten.add.Tensor(erf_3, 1);  erf_3 = None
        mul_27: "f32[2, 32, 1024]" = torch.ops.aten.mul.Tensor(mul_25, add_30);  mul_25 = add_30 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:350 in forward, code: hidden_states = self.dense(hidden_states)
        view_66: "f32[64, 1024]" = torch.ops.aten.reshape.default(mul_27, [64, 1024]);  mul_27 = None
        mm_default: "f32[64, 256]" = torch.ops.aten.mm.default(view_66, permute_39);  view_66 = permute_39 = None
        add_tensor: "f32[64, 256]" = torch.ops.aten.add.Tensor(arg66_1, mm_default);  arg66_1 = mm_default = None
        view_67: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(add_tensor, [2, 32, 256]);  add_tensor = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:352 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_31: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(view_67, add_29);  view_67 = add_29 = None
        var_mean_8 = torch.ops.aten.var_mean.correction(add_31, [2], correction = 0, keepdim = True)
        getitem_32: "f32[2, 32, 1]" = var_mean_8[0]
        getitem_33: "f32[2, 32, 1]" = var_mean_8[1];  var_mean_8 = None
        sub_8: "f32[2, 32, 256]" = torch.ops.aten.sub.Tensor(add_31, getitem_33);  add_31 = getitem_33 = None
        add_32: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_32, 1e-12);  getitem_32 = None
        rsqrt_8: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_32);  add_32 = None
        mul_28: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(sub_8, rsqrt_8);  sub_8 = rsqrt_8 = None
        mul_29: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(mul_28, arg67_1);  mul_28 = arg67_1 = None
        add_33: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(mul_29, arg68_1);  mul_29 = arg68_1 = None
        return (add_33,)
