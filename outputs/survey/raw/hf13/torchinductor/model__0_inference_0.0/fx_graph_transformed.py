class <lambda>(torch.nn.Module):
    def forward(self, arg201_1: "i64[2, 32]"):
        # No stacktrace found for following nodes
        arg0_1: "f32[250037, 384]" = self._frozen_param0
        arg3_1: "f32[384]" = self._frozen_param3
        arg4_1: "f32[384]" = self._frozen_param4
        arg12_1: "f32[384]" = self._frozen_param12
        arg13_1: "f32[384]" = self._frozen_param13
        arg14_1: "f32[384]" = self._frozen_param14
        arg16_1: "f32[1536]" = self._frozen_param16
        arg18_1: "f32[384]" = self._frozen_param18
        arg19_1: "f32[384]" = self._frozen_param19
        arg20_1: "f32[384]" = self._frozen_param20
        arg28_1: "f32[384]" = self._frozen_param28
        arg29_1: "f32[384]" = self._frozen_param29
        arg30_1: "f32[384]" = self._frozen_param30
        arg32_1: "f32[1536]" = self._frozen_param32
        arg34_1: "f32[384]" = self._frozen_param34
        arg35_1: "f32[384]" = self._frozen_param35
        arg36_1: "f32[384]" = self._frozen_param36
        arg44_1: "f32[384]" = self._frozen_param44
        arg45_1: "f32[384]" = self._frozen_param45
        arg46_1: "f32[384]" = self._frozen_param46
        arg48_1: "f32[1536]" = self._frozen_param48
        arg50_1: "f32[384]" = self._frozen_param50
        arg51_1: "f32[384]" = self._frozen_param51
        arg52_1: "f32[384]" = self._frozen_param52
        arg60_1: "f32[384]" = self._frozen_param60
        arg61_1: "f32[384]" = self._frozen_param61
        arg62_1: "f32[384]" = self._frozen_param62
        arg64_1: "f32[1536]" = self._frozen_param64
        arg66_1: "f32[384]" = self._frozen_param66
        arg67_1: "f32[384]" = self._frozen_param67
        arg68_1: "f32[384]" = self._frozen_param68
        arg76_1: "f32[384]" = self._frozen_param76
        arg77_1: "f32[384]" = self._frozen_param77
        arg78_1: "f32[384]" = self._frozen_param78
        arg80_1: "f32[1536]" = self._frozen_param80
        arg82_1: "f32[384]" = self._frozen_param82
        arg83_1: "f32[384]" = self._frozen_param83
        arg84_1: "f32[384]" = self._frozen_param84
        arg92_1: "f32[384]" = self._frozen_param92
        arg93_1: "f32[384]" = self._frozen_param93
        arg94_1: "f32[384]" = self._frozen_param94
        arg96_1: "f32[1536]" = self._frozen_param96
        arg98_1: "f32[384]" = self._frozen_param98
        arg99_1: "f32[384]" = self._frozen_param99
        arg100_1: "f32[384]" = self._frozen_param100
        arg108_1: "f32[384]" = self._frozen_param108
        arg109_1: "f32[384]" = self._frozen_param109
        arg110_1: "f32[384]" = self._frozen_param110
        arg112_1: "f32[1536]" = self._frozen_param112
        arg114_1: "f32[384]" = self._frozen_param114
        arg115_1: "f32[384]" = self._frozen_param115
        arg116_1: "f32[384]" = self._frozen_param116
        arg124_1: "f32[384]" = self._frozen_param124
        arg125_1: "f32[384]" = self._frozen_param125
        arg126_1: "f32[384]" = self._frozen_param126
        arg128_1: "f32[1536]" = self._frozen_param128
        arg130_1: "f32[384]" = self._frozen_param130
        arg131_1: "f32[384]" = self._frozen_param131
        arg132_1: "f32[384]" = self._frozen_param132
        arg140_1: "f32[384]" = self._frozen_param140
        arg141_1: "f32[384]" = self._frozen_param141
        arg142_1: "f32[384]" = self._frozen_param142
        arg144_1: "f32[1536]" = self._frozen_param144
        arg146_1: "f32[384]" = self._frozen_param146
        arg147_1: "f32[384]" = self._frozen_param147
        arg148_1: "f32[384]" = self._frozen_param148
        arg156_1: "f32[384]" = self._frozen_param156
        arg157_1: "f32[384]" = self._frozen_param157
        arg158_1: "f32[384]" = self._frozen_param158
        arg160_1: "f32[1536]" = self._frozen_param160
        arg162_1: "f32[384]" = self._frozen_param162
        arg163_1: "f32[384]" = self._frozen_param163
        arg164_1: "f32[384]" = self._frozen_param164
        arg172_1: "f32[384]" = self._frozen_param172
        arg173_1: "f32[384]" = self._frozen_param173
        arg174_1: "f32[384]" = self._frozen_param174
        arg176_1: "f32[1536]" = self._frozen_param176
        arg178_1: "f32[384]" = self._frozen_param178
        arg179_1: "f32[384]" = self._frozen_param179
        arg180_1: "f32[384]" = self._frozen_param180
        arg188_1: "f32[384]" = self._frozen_param188
        arg189_1: "f32[384]" = self._frozen_param189
        arg190_1: "f32[384]" = self._frozen_param190
        arg192_1: "f32[1536]" = self._frozen_param192
        arg194_1: "f32[384]" = self._frozen_param194
        arg195_1: "f32[384]" = self._frozen_param195
        arg196_1: "f32[384]" = self._frozen_param196

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:101 in forward, code: token_type_embeddings = self.token_type_embeddings(token_type_ids)
        embedding_1: "f32[2, 32, 384]" = self._frozen_param201

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:104 in forward, code: position_embeddings = self.position_embeddings(position_ids)
        embedding_2: "f32[1, 32, 384]" = self._frozen_param202

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:100 in forward, code: inputs_embeds = self.word_embeddings(input_ids)
        embedding: "f32[2, 32, 384]" = torch.ops.aten.embedding.default(arg0_1, arg201_1, 0);  arg0_1 = arg201_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:102 in forward, code: embeddings = inputs_embeds + token_type_embeddings
        add: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(embedding, embedding_1);  embedding = embedding_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:105 in forward, code: embeddings = embeddings + position_embeddings
        add_1: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(add, embedding_2);  add = embedding_2 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:107 in forward, code: embeddings = self.LayerNorm(embeddings)
        var_mean = torch.ops.aten.var_mean.correction(add_1, [2], correction = 0, keepdim = True)
        getitem: "f32[2, 32, 1]" = var_mean[0]
        getitem_1: "f32[2, 32, 1]" = var_mean[1];  var_mean = None

        # No stacktrace found for following nodes
        cat_default_23: "f32[1152]" = self._frozen_param275
        cat_default_22: "f32[384, 1152]" = self._frozen_param276

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:107 in forward, code: embeddings = self.LayerNorm(embeddings)
        sub: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_1, getitem_1);  add_1 = getitem_1 = None
        add_2: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem, 1e-12);  getitem = None
        rsqrt: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_2);  add_2 = None
        mul: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = rsqrt = None
        mul_1: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul, arg3_1);  mul = arg3_1 = None
        add_3: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_1, arg4_1);  mul_1 = arg4_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view: "f32[64, 384]" = torch.ops.aten.reshape.default(add_3, [64, 384])

        # No stacktrace found for following nodes
        addmm_default_11: "f32[64, 1152]" = torch.ops.aten.addmm.default(cat_default_23, view, cat_default_22);  cat_default_23 = view = cat_default_22 = None
        split_with_sizes_default_11 = torch.ops.aten.split_with_sizes.default(addmm_default_11, [384, 384, 384], 1);  addmm_default_11 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:179 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_131: "f32[64, 384]" = split_with_sizes_default_11[0]

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_132: "f32[64, 384]" = split_with_sizes_default_11[1]

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:178 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_133: "f32[64, 384]" = split_with_sizes_default_11[2];  split_with_sizes_default_11 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_1: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_132, [2, 32, 384]);  getitem_132 = None
        view_2: "f32[2, 32, 12, 32]" = torch.ops.aten.reshape.default(view_1, [2, 32, -1, 32]);  view_1 = None
        permute_1: "f32[2, 12, 32, 32]" = torch.ops.aten.permute.default(view_2, [0, 2, 1, 3]);  view_2 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:178 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_4: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_133, [2, 32, 384]);  getitem_133 = None
        view_5: "f32[2, 32, 12, 32]" = torch.ops.aten.reshape.default(view_4, [2, 32, -1, 32]);  view_4 = None
        permute_3: "f32[2, 12, 32, 32]" = torch.ops.aten.permute.default(view_5, [0, 2, 1, 3]);  view_5 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:179 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_7: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_131, [2, 32, 384]);  getitem_131 = None
        view_8: "f32[2, 32, 12, 32]" = torch.ops.aten.reshape.default(view_7, [2, 32, -1, 32]);  view_7 = None
        permute_5: "f32[2, 12, 32, 32]" = torch.ops.aten.permute.default(view_8, [0, 2, 1, 3]);  view_8 = None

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
        expand_3: "f32[2, 12, 32, 32]" = torch.ops.aten.expand.default(where, [2, 12, 32, 32]);  where = None
        _scaled_dot_product_efficient_attention = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_1, permute_3, permute_5, expand_3, False, scale = 0.1767766952966369);  permute_1 = permute_3 = permute_5 = None
        getitem_2: "f32[2, 12, 32, 32]" = _scaled_dot_product_efficient_attention[0];  _scaled_dot_product_efficient_attention = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:291 in forward, code: hidden_states = self.dense(hidden_states)
        permute_7: "f32[384, 384]" = self._frozen_param206

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_6: "f32[2, 32, 12, 32]" = torch.ops.aten.permute.default(getitem_2, [0, 2, 1, 3]);  getitem_2 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:204 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_10: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(permute_6, [2, 32, -1]);  permute_6 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:291 in forward, code: hidden_states = self.dense(hidden_states)
        view_11: "f32[64, 384]" = torch.ops.aten.reshape.default(view_10, [64, 384]);  view_10 = None
        mm_default_35: "f32[64, 384]" = torch.ops.aten.mm.default(view_11, permute_7);  view_11 = permute_7 = None
        add_tensor_35: "f32[64, 384]" = torch.ops.aten.add.Tensor(arg12_1, mm_default_35);  arg12_1 = mm_default_35 = None
        view_12: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(add_tensor_35, [2, 32, 384]);  add_tensor_35 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:293 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_6: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(view_12, add_3);  view_12 = add_3 = None
        var_mean_1 = torch.ops.aten.var_mean.correction(add_6, [2], correction = 0, keepdim = True)
        getitem_6: "f32[2, 32, 1]" = var_mean_1[0]
        getitem_7: "f32[2, 32, 1]" = var_mean_1[1];  var_mean_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:337 in forward, code: hidden_states = self.dense(hidden_states)
        permute_8: "f32[384, 1536]" = self._frozen_param207

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:350 in forward, code: hidden_states = self.dense(hidden_states)
        permute_9: "f32[1536, 384]" = self._frozen_param208

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:293 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_1: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_6, getitem_7);  add_6 = getitem_7 = None
        add_7: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_6, 1e-12);  getitem_6 = None
        rsqrt_1: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_7);  add_7 = None
        mul_2: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub_1, rsqrt_1);  sub_1 = rsqrt_1 = None
        mul_3: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul_2, arg13_1);  mul_2 = arg13_1 = None
        add_8: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_3, arg14_1);  mul_3 = arg14_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:337 in forward, code: hidden_states = self.dense(hidden_states)
        view_13: "f32[64, 384]" = torch.ops.aten.reshape.default(add_8, [64, 384])
        mm_default_34: "f32[64, 1536]" = torch.ops.aten.mm.default(view_13, permute_8);  view_13 = permute_8 = None
        add_tensor_34: "f32[64, 1536]" = torch.ops.aten.add.Tensor(arg16_1, mm_default_34);  arg16_1 = mm_default_34 = None
        view_14: "f32[2, 32, 1536]" = torch.ops.aten.reshape.default(add_tensor_34, [2, 32, 1536]);  add_tensor_34 = None

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_4: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(view_14, 0.5)
        mul_5: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(view_14, 0.7071067811865476);  view_14 = None
        erf: "f32[2, 32, 1536]" = torch.ops.aten.erf.default(mul_5);  mul_5 = None
        add_9: "f32[2, 32, 1536]" = torch.ops.aten.add.Tensor(erf, 1);  erf = None
        mul_6: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(mul_4, add_9);  mul_4 = add_9 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:350 in forward, code: hidden_states = self.dense(hidden_states)
        view_15: "f32[64, 1536]" = torch.ops.aten.reshape.default(mul_6, [64, 1536]);  mul_6 = None
        mm_default_33: "f32[64, 384]" = torch.ops.aten.mm.default(view_15, permute_9);  view_15 = permute_9 = None
        add_tensor_33: "f32[64, 384]" = torch.ops.aten.add.Tensor(arg18_1, mm_default_33);  arg18_1 = mm_default_33 = None
        view_16: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(add_tensor_33, [2, 32, 384]);  add_tensor_33 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:352 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_10: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(view_16, add_8);  view_16 = add_8 = None
        var_mean_2 = torch.ops.aten.var_mean.correction(add_10, [2], correction = 0, keepdim = True)
        getitem_8: "f32[2, 32, 1]" = var_mean_2[0]
        getitem_9: "f32[2, 32, 1]" = var_mean_2[1];  var_mean_2 = None

        # No stacktrace found for following nodes
        cat_default_21: "f32[1152]" = self._frozen_param277
        cat_default_20: "f32[384, 1152]" = self._frozen_param278

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:352 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_2: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_10, getitem_9);  add_10 = getitem_9 = None
        add_11: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_8, 1e-12);  getitem_8 = None
        rsqrt_2: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_11);  add_11 = None
        mul_7: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub_2, rsqrt_2);  sub_2 = rsqrt_2 = None
        mul_8: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul_7, arg19_1);  mul_7 = arg19_1 = None
        add_12: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_8, arg20_1);  mul_8 = arg20_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_17: "f32[64, 384]" = torch.ops.aten.reshape.default(add_12, [64, 384])

        # No stacktrace found for following nodes
        addmm_default_10: "f32[64, 1152]" = torch.ops.aten.addmm.default(cat_default_21, view_17, cat_default_20);  cat_default_21 = view_17 = cat_default_20 = None
        split_with_sizes_default_10 = torch.ops.aten.split_with_sizes.default(addmm_default_10, [384, 384, 384], 1);  addmm_default_10 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:179 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_128: "f32[64, 384]" = split_with_sizes_default_10[0]

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_129: "f32[64, 384]" = split_with_sizes_default_10[1]

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:178 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_130: "f32[64, 384]" = split_with_sizes_default_10[2];  split_with_sizes_default_10 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_18: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_129, [2, 32, 384]);  getitem_129 = None
        view_19: "f32[2, 32, 12, 32]" = torch.ops.aten.reshape.default(view_18, [2, 32, -1, 32]);  view_18 = None
        permute_11: "f32[2, 12, 32, 32]" = torch.ops.aten.permute.default(view_19, [0, 2, 1, 3]);  view_19 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:178 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_21: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_130, [2, 32, 384]);  getitem_130 = None
        view_22: "f32[2, 32, 12, 32]" = torch.ops.aten.reshape.default(view_21, [2, 32, -1, 32]);  view_21 = None
        permute_13: "f32[2, 12, 32, 32]" = torch.ops.aten.permute.default(view_22, [0, 2, 1, 3]);  view_22 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:179 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_24: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_128, [2, 32, 384]);  getitem_128 = None
        view_25: "f32[2, 32, 12, 32]" = torch.ops.aten.reshape.default(view_24, [2, 32, -1, 32]);  view_24 = None
        permute_15: "f32[2, 12, 32, 32]" = torch.ops.aten.permute.default(view_25, [0, 2, 1, 3]);  view_25 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_1 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_11, permute_13, permute_15, expand_3, False, scale = 0.1767766952966369);  permute_11 = permute_13 = permute_15 = None
        getitem_10: "f32[2, 12, 32, 32]" = _scaled_dot_product_efficient_attention_1[0];  _scaled_dot_product_efficient_attention_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:291 in forward, code: hidden_states = self.dense(hidden_states)
        permute_17: "f32[384, 384]" = self._frozen_param212

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_16: "f32[2, 32, 12, 32]" = torch.ops.aten.permute.default(getitem_10, [0, 2, 1, 3]);  getitem_10 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:204 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_27: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(permute_16, [2, 32, -1]);  permute_16 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:291 in forward, code: hidden_states = self.dense(hidden_states)
        view_28: "f32[64, 384]" = torch.ops.aten.reshape.default(view_27, [64, 384]);  view_27 = None
        mm_default_32: "f32[64, 384]" = torch.ops.aten.mm.default(view_28, permute_17);  view_28 = permute_17 = None
        add_tensor_32: "f32[64, 384]" = torch.ops.aten.add.Tensor(arg28_1, mm_default_32);  arg28_1 = mm_default_32 = None
        view_29: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(add_tensor_32, [2, 32, 384]);  add_tensor_32 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:293 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_13: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(view_29, add_12);  view_29 = add_12 = None
        var_mean_3 = torch.ops.aten.var_mean.correction(add_13, [2], correction = 0, keepdim = True)
        getitem_14: "f32[2, 32, 1]" = var_mean_3[0]
        getitem_15: "f32[2, 32, 1]" = var_mean_3[1];  var_mean_3 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:337 in forward, code: hidden_states = self.dense(hidden_states)
        permute_18: "f32[384, 1536]" = self._frozen_param213

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:350 in forward, code: hidden_states = self.dense(hidden_states)
        permute_19: "f32[1536, 384]" = self._frozen_param214

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:293 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_3: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_13, getitem_15);  add_13 = getitem_15 = None
        add_14: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_14, 1e-12);  getitem_14 = None
        rsqrt_3: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_14);  add_14 = None
        mul_9: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub_3, rsqrt_3);  sub_3 = rsqrt_3 = None
        mul_10: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul_9, arg29_1);  mul_9 = arg29_1 = None
        add_15: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_10, arg30_1);  mul_10 = arg30_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:337 in forward, code: hidden_states = self.dense(hidden_states)
        view_30: "f32[64, 384]" = torch.ops.aten.reshape.default(add_15, [64, 384])
        mm_default_31: "f32[64, 1536]" = torch.ops.aten.mm.default(view_30, permute_18);  view_30 = permute_18 = None
        add_tensor_31: "f32[64, 1536]" = torch.ops.aten.add.Tensor(arg32_1, mm_default_31);  arg32_1 = mm_default_31 = None
        view_31: "f32[2, 32, 1536]" = torch.ops.aten.reshape.default(add_tensor_31, [2, 32, 1536]);  add_tensor_31 = None

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_11: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(view_31, 0.5)
        mul_12: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(view_31, 0.7071067811865476);  view_31 = None
        erf_1: "f32[2, 32, 1536]" = torch.ops.aten.erf.default(mul_12);  mul_12 = None
        add_16: "f32[2, 32, 1536]" = torch.ops.aten.add.Tensor(erf_1, 1);  erf_1 = None
        mul_13: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(mul_11, add_16);  mul_11 = add_16 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:350 in forward, code: hidden_states = self.dense(hidden_states)
        view_32: "f32[64, 1536]" = torch.ops.aten.reshape.default(mul_13, [64, 1536]);  mul_13 = None
        mm_default_30: "f32[64, 384]" = torch.ops.aten.mm.default(view_32, permute_19);  view_32 = permute_19 = None
        add_tensor_30: "f32[64, 384]" = torch.ops.aten.add.Tensor(arg34_1, mm_default_30);  arg34_1 = mm_default_30 = None
        view_33: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(add_tensor_30, [2, 32, 384]);  add_tensor_30 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:352 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_17: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(view_33, add_15);  view_33 = add_15 = None
        var_mean_4 = torch.ops.aten.var_mean.correction(add_17, [2], correction = 0, keepdim = True)
        getitem_16: "f32[2, 32, 1]" = var_mean_4[0]
        getitem_17: "f32[2, 32, 1]" = var_mean_4[1];  var_mean_4 = None

        # No stacktrace found for following nodes
        cat_default_19: "f32[1152]" = self._frozen_param279
        cat_default_18: "f32[384, 1152]" = self._frozen_param280

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:352 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_4: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_17, getitem_17);  add_17 = getitem_17 = None
        add_18: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_16, 1e-12);  getitem_16 = None
        rsqrt_4: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_18);  add_18 = None
        mul_14: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub_4, rsqrt_4);  sub_4 = rsqrt_4 = None
        mul_15: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul_14, arg35_1);  mul_14 = arg35_1 = None
        add_19: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_15, arg36_1);  mul_15 = arg36_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_34: "f32[64, 384]" = torch.ops.aten.reshape.default(add_19, [64, 384])

        # No stacktrace found for following nodes
        addmm_default_9: "f32[64, 1152]" = torch.ops.aten.addmm.default(cat_default_19, view_34, cat_default_18);  cat_default_19 = view_34 = cat_default_18 = None
        split_with_sizes_default_9 = torch.ops.aten.split_with_sizes.default(addmm_default_9, [384, 384, 384], 1);  addmm_default_9 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:179 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_125: "f32[64, 384]" = split_with_sizes_default_9[0]

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_126: "f32[64, 384]" = split_with_sizes_default_9[1]

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:178 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_127: "f32[64, 384]" = split_with_sizes_default_9[2];  split_with_sizes_default_9 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_35: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_126, [2, 32, 384]);  getitem_126 = None
        view_36: "f32[2, 32, 12, 32]" = torch.ops.aten.reshape.default(view_35, [2, 32, -1, 32]);  view_35 = None
        permute_21: "f32[2, 12, 32, 32]" = torch.ops.aten.permute.default(view_36, [0, 2, 1, 3]);  view_36 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:178 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_38: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_127, [2, 32, 384]);  getitem_127 = None
        view_39: "f32[2, 32, 12, 32]" = torch.ops.aten.reshape.default(view_38, [2, 32, -1, 32]);  view_38 = None
        permute_23: "f32[2, 12, 32, 32]" = torch.ops.aten.permute.default(view_39, [0, 2, 1, 3]);  view_39 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:179 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_41: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_125, [2, 32, 384]);  getitem_125 = None
        view_42: "f32[2, 32, 12, 32]" = torch.ops.aten.reshape.default(view_41, [2, 32, -1, 32]);  view_41 = None
        permute_25: "f32[2, 12, 32, 32]" = torch.ops.aten.permute.default(view_42, [0, 2, 1, 3]);  view_42 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_2 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_21, permute_23, permute_25, expand_3, False, scale = 0.1767766952966369);  permute_21 = permute_23 = permute_25 = None
        getitem_18: "f32[2, 12, 32, 32]" = _scaled_dot_product_efficient_attention_2[0];  _scaled_dot_product_efficient_attention_2 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:291 in forward, code: hidden_states = self.dense(hidden_states)
        permute_27: "f32[384, 384]" = self._frozen_param218

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_26: "f32[2, 32, 12, 32]" = torch.ops.aten.permute.default(getitem_18, [0, 2, 1, 3]);  getitem_18 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:204 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_44: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(permute_26, [2, 32, -1]);  permute_26 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:291 in forward, code: hidden_states = self.dense(hidden_states)
        view_45: "f32[64, 384]" = torch.ops.aten.reshape.default(view_44, [64, 384]);  view_44 = None
        mm_default_29: "f32[64, 384]" = torch.ops.aten.mm.default(view_45, permute_27);  view_45 = permute_27 = None
        add_tensor_29: "f32[64, 384]" = torch.ops.aten.add.Tensor(arg44_1, mm_default_29);  arg44_1 = mm_default_29 = None
        view_46: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(add_tensor_29, [2, 32, 384]);  add_tensor_29 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:293 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_20: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(view_46, add_19);  view_46 = add_19 = None
        var_mean_5 = torch.ops.aten.var_mean.correction(add_20, [2], correction = 0, keepdim = True)
        getitem_22: "f32[2, 32, 1]" = var_mean_5[0]
        getitem_23: "f32[2, 32, 1]" = var_mean_5[1];  var_mean_5 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:337 in forward, code: hidden_states = self.dense(hidden_states)
        permute_28: "f32[384, 1536]" = self._frozen_param219

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:350 in forward, code: hidden_states = self.dense(hidden_states)
        permute_29: "f32[1536, 384]" = self._frozen_param220

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:293 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_5: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_20, getitem_23);  add_20 = getitem_23 = None
        add_21: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_22, 1e-12);  getitem_22 = None
        rsqrt_5: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_21);  add_21 = None
        mul_16: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub_5, rsqrt_5);  sub_5 = rsqrt_5 = None
        mul_17: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul_16, arg45_1);  mul_16 = arg45_1 = None
        add_22: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_17, arg46_1);  mul_17 = arg46_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:337 in forward, code: hidden_states = self.dense(hidden_states)
        view_47: "f32[64, 384]" = torch.ops.aten.reshape.default(add_22, [64, 384])
        mm_default_28: "f32[64, 1536]" = torch.ops.aten.mm.default(view_47, permute_28);  view_47 = permute_28 = None
        add_tensor_28: "f32[64, 1536]" = torch.ops.aten.add.Tensor(arg48_1, mm_default_28);  arg48_1 = mm_default_28 = None
        view_48: "f32[2, 32, 1536]" = torch.ops.aten.reshape.default(add_tensor_28, [2, 32, 1536]);  add_tensor_28 = None

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_18: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(view_48, 0.5)
        mul_19: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(view_48, 0.7071067811865476);  view_48 = None
        erf_2: "f32[2, 32, 1536]" = torch.ops.aten.erf.default(mul_19);  mul_19 = None
        add_23: "f32[2, 32, 1536]" = torch.ops.aten.add.Tensor(erf_2, 1);  erf_2 = None
        mul_20: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(mul_18, add_23);  mul_18 = add_23 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:350 in forward, code: hidden_states = self.dense(hidden_states)
        view_49: "f32[64, 1536]" = torch.ops.aten.reshape.default(mul_20, [64, 1536]);  mul_20 = None
        mm_default_27: "f32[64, 384]" = torch.ops.aten.mm.default(view_49, permute_29);  view_49 = permute_29 = None
        add_tensor_27: "f32[64, 384]" = torch.ops.aten.add.Tensor(arg50_1, mm_default_27);  arg50_1 = mm_default_27 = None
        view_50: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(add_tensor_27, [2, 32, 384]);  add_tensor_27 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:352 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_24: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(view_50, add_22);  view_50 = add_22 = None
        var_mean_6 = torch.ops.aten.var_mean.correction(add_24, [2], correction = 0, keepdim = True)
        getitem_24: "f32[2, 32, 1]" = var_mean_6[0]
        getitem_25: "f32[2, 32, 1]" = var_mean_6[1];  var_mean_6 = None

        # No stacktrace found for following nodes
        cat_default_17: "f32[1152]" = self._frozen_param281
        cat_default_16: "f32[384, 1152]" = self._frozen_param282

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:352 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_6: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_24, getitem_25);  add_24 = getitem_25 = None
        add_25: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_24, 1e-12);  getitem_24 = None
        rsqrt_6: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_25);  add_25 = None
        mul_21: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub_6, rsqrt_6);  sub_6 = rsqrt_6 = None
        mul_22: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul_21, arg51_1);  mul_21 = arg51_1 = None
        add_26: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_22, arg52_1);  mul_22 = arg52_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_51: "f32[64, 384]" = torch.ops.aten.reshape.default(add_26, [64, 384])

        # No stacktrace found for following nodes
        addmm_default_8: "f32[64, 1152]" = torch.ops.aten.addmm.default(cat_default_17, view_51, cat_default_16);  cat_default_17 = view_51 = cat_default_16 = None
        split_with_sizes_default_8 = torch.ops.aten.split_with_sizes.default(addmm_default_8, [384, 384, 384], 1);  addmm_default_8 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:179 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_122: "f32[64, 384]" = split_with_sizes_default_8[0]

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_123: "f32[64, 384]" = split_with_sizes_default_8[1]

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:178 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_124: "f32[64, 384]" = split_with_sizes_default_8[2];  split_with_sizes_default_8 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_52: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_123, [2, 32, 384]);  getitem_123 = None
        view_53: "f32[2, 32, 12, 32]" = torch.ops.aten.reshape.default(view_52, [2, 32, -1, 32]);  view_52 = None
        permute_31: "f32[2, 12, 32, 32]" = torch.ops.aten.permute.default(view_53, [0, 2, 1, 3]);  view_53 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:178 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_55: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_124, [2, 32, 384]);  getitem_124 = None
        view_56: "f32[2, 32, 12, 32]" = torch.ops.aten.reshape.default(view_55, [2, 32, -1, 32]);  view_55 = None
        permute_33: "f32[2, 12, 32, 32]" = torch.ops.aten.permute.default(view_56, [0, 2, 1, 3]);  view_56 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:179 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_58: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_122, [2, 32, 384]);  getitem_122 = None
        view_59: "f32[2, 32, 12, 32]" = torch.ops.aten.reshape.default(view_58, [2, 32, -1, 32]);  view_58 = None
        permute_35: "f32[2, 12, 32, 32]" = torch.ops.aten.permute.default(view_59, [0, 2, 1, 3]);  view_59 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_3 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_31, permute_33, permute_35, expand_3, False, scale = 0.1767766952966369);  permute_31 = permute_33 = permute_35 = None
        getitem_26: "f32[2, 12, 32, 32]" = _scaled_dot_product_efficient_attention_3[0];  _scaled_dot_product_efficient_attention_3 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:291 in forward, code: hidden_states = self.dense(hidden_states)
        permute_37: "f32[384, 384]" = self._frozen_param224

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_36: "f32[2, 32, 12, 32]" = torch.ops.aten.permute.default(getitem_26, [0, 2, 1, 3]);  getitem_26 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:204 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_61: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(permute_36, [2, 32, -1]);  permute_36 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:291 in forward, code: hidden_states = self.dense(hidden_states)
        view_62: "f32[64, 384]" = torch.ops.aten.reshape.default(view_61, [64, 384]);  view_61 = None
        mm_default_26: "f32[64, 384]" = torch.ops.aten.mm.default(view_62, permute_37);  view_62 = permute_37 = None
        add_tensor_26: "f32[64, 384]" = torch.ops.aten.add.Tensor(arg60_1, mm_default_26);  arg60_1 = mm_default_26 = None
        view_63: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(add_tensor_26, [2, 32, 384]);  add_tensor_26 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:293 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_27: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(view_63, add_26);  view_63 = add_26 = None
        var_mean_7 = torch.ops.aten.var_mean.correction(add_27, [2], correction = 0, keepdim = True)
        getitem_30: "f32[2, 32, 1]" = var_mean_7[0]
        getitem_31: "f32[2, 32, 1]" = var_mean_7[1];  var_mean_7 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:337 in forward, code: hidden_states = self.dense(hidden_states)
        permute_38: "f32[384, 1536]" = self._frozen_param225

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:350 in forward, code: hidden_states = self.dense(hidden_states)
        permute_39: "f32[1536, 384]" = self._frozen_param226

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:293 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_7: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_27, getitem_31);  add_27 = getitem_31 = None
        add_28: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_30, 1e-12);  getitem_30 = None
        rsqrt_7: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_28);  add_28 = None
        mul_23: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub_7, rsqrt_7);  sub_7 = rsqrt_7 = None
        mul_24: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul_23, arg61_1);  mul_23 = arg61_1 = None
        add_29: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_24, arg62_1);  mul_24 = arg62_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:337 in forward, code: hidden_states = self.dense(hidden_states)
        view_64: "f32[64, 384]" = torch.ops.aten.reshape.default(add_29, [64, 384])
        mm_default_25: "f32[64, 1536]" = torch.ops.aten.mm.default(view_64, permute_38);  view_64 = permute_38 = None
        add_tensor_25: "f32[64, 1536]" = torch.ops.aten.add.Tensor(arg64_1, mm_default_25);  arg64_1 = mm_default_25 = None
        view_65: "f32[2, 32, 1536]" = torch.ops.aten.reshape.default(add_tensor_25, [2, 32, 1536]);  add_tensor_25 = None

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_25: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(view_65, 0.5)
        mul_26: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(view_65, 0.7071067811865476);  view_65 = None
        erf_3: "f32[2, 32, 1536]" = torch.ops.aten.erf.default(mul_26);  mul_26 = None
        add_30: "f32[2, 32, 1536]" = torch.ops.aten.add.Tensor(erf_3, 1);  erf_3 = None
        mul_27: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(mul_25, add_30);  mul_25 = add_30 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:350 in forward, code: hidden_states = self.dense(hidden_states)
        view_66: "f32[64, 1536]" = torch.ops.aten.reshape.default(mul_27, [64, 1536]);  mul_27 = None
        mm_default_24: "f32[64, 384]" = torch.ops.aten.mm.default(view_66, permute_39);  view_66 = permute_39 = None
        add_tensor_24: "f32[64, 384]" = torch.ops.aten.add.Tensor(arg66_1, mm_default_24);  arg66_1 = mm_default_24 = None
        view_67: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(add_tensor_24, [2, 32, 384]);  add_tensor_24 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:352 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_31: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(view_67, add_29);  view_67 = add_29 = None
        var_mean_8 = torch.ops.aten.var_mean.correction(add_31, [2], correction = 0, keepdim = True)
        getitem_32: "f32[2, 32, 1]" = var_mean_8[0]
        getitem_33: "f32[2, 32, 1]" = var_mean_8[1];  var_mean_8 = None

        # No stacktrace found for following nodes
        cat_default_15: "f32[1152]" = self._frozen_param283
        cat_default_14: "f32[384, 1152]" = self._frozen_param284

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:352 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_8: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_31, getitem_33);  add_31 = getitem_33 = None
        add_32: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_32, 1e-12);  getitem_32 = None
        rsqrt_8: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_32);  add_32 = None
        mul_28: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub_8, rsqrt_8);  sub_8 = rsqrt_8 = None
        mul_29: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul_28, arg67_1);  mul_28 = arg67_1 = None
        add_33: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_29, arg68_1);  mul_29 = arg68_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_68: "f32[64, 384]" = torch.ops.aten.reshape.default(add_33, [64, 384])

        # No stacktrace found for following nodes
        addmm_default_7: "f32[64, 1152]" = torch.ops.aten.addmm.default(cat_default_15, view_68, cat_default_14);  cat_default_15 = view_68 = cat_default_14 = None
        split_with_sizes_default_7 = torch.ops.aten.split_with_sizes.default(addmm_default_7, [384, 384, 384], 1);  addmm_default_7 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:179 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_119: "f32[64, 384]" = split_with_sizes_default_7[0]

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_120: "f32[64, 384]" = split_with_sizes_default_7[1]

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:178 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_121: "f32[64, 384]" = split_with_sizes_default_7[2];  split_with_sizes_default_7 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_69: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_120, [2, 32, 384]);  getitem_120 = None
        view_70: "f32[2, 32, 12, 32]" = torch.ops.aten.reshape.default(view_69, [2, 32, -1, 32]);  view_69 = None
        permute_41: "f32[2, 12, 32, 32]" = torch.ops.aten.permute.default(view_70, [0, 2, 1, 3]);  view_70 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:178 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_72: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_121, [2, 32, 384]);  getitem_121 = None
        view_73: "f32[2, 32, 12, 32]" = torch.ops.aten.reshape.default(view_72, [2, 32, -1, 32]);  view_72 = None
        permute_43: "f32[2, 12, 32, 32]" = torch.ops.aten.permute.default(view_73, [0, 2, 1, 3]);  view_73 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:179 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_75: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_119, [2, 32, 384]);  getitem_119 = None
        view_76: "f32[2, 32, 12, 32]" = torch.ops.aten.reshape.default(view_75, [2, 32, -1, 32]);  view_75 = None
        permute_45: "f32[2, 12, 32, 32]" = torch.ops.aten.permute.default(view_76, [0, 2, 1, 3]);  view_76 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_4 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_41, permute_43, permute_45, expand_3, False, scale = 0.1767766952966369);  permute_41 = permute_43 = permute_45 = None
        getitem_34: "f32[2, 12, 32, 32]" = _scaled_dot_product_efficient_attention_4[0];  _scaled_dot_product_efficient_attention_4 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:291 in forward, code: hidden_states = self.dense(hidden_states)
        permute_47: "f32[384, 384]" = self._frozen_param230

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_46: "f32[2, 32, 12, 32]" = torch.ops.aten.permute.default(getitem_34, [0, 2, 1, 3]);  getitem_34 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:204 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_78: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(permute_46, [2, 32, -1]);  permute_46 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:291 in forward, code: hidden_states = self.dense(hidden_states)
        view_79: "f32[64, 384]" = torch.ops.aten.reshape.default(view_78, [64, 384]);  view_78 = None
        mm_default_23: "f32[64, 384]" = torch.ops.aten.mm.default(view_79, permute_47);  view_79 = permute_47 = None
        add_tensor_23: "f32[64, 384]" = torch.ops.aten.add.Tensor(arg76_1, mm_default_23);  arg76_1 = mm_default_23 = None
        view_80: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(add_tensor_23, [2, 32, 384]);  add_tensor_23 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:293 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_34: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(view_80, add_33);  view_80 = add_33 = None
        var_mean_9 = torch.ops.aten.var_mean.correction(add_34, [2], correction = 0, keepdim = True)
        getitem_38: "f32[2, 32, 1]" = var_mean_9[0]
        getitem_39: "f32[2, 32, 1]" = var_mean_9[1];  var_mean_9 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:337 in forward, code: hidden_states = self.dense(hidden_states)
        permute_48: "f32[384, 1536]" = self._frozen_param231

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:350 in forward, code: hidden_states = self.dense(hidden_states)
        permute_49: "f32[1536, 384]" = self._frozen_param232

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:293 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_9: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_34, getitem_39);  add_34 = getitem_39 = None
        add_35: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_38, 1e-12);  getitem_38 = None
        rsqrt_9: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_35);  add_35 = None
        mul_30: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub_9, rsqrt_9);  sub_9 = rsqrt_9 = None
        mul_31: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul_30, arg77_1);  mul_30 = arg77_1 = None
        add_36: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_31, arg78_1);  mul_31 = arg78_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:337 in forward, code: hidden_states = self.dense(hidden_states)
        view_81: "f32[64, 384]" = torch.ops.aten.reshape.default(add_36, [64, 384])
        mm_default_22: "f32[64, 1536]" = torch.ops.aten.mm.default(view_81, permute_48);  view_81 = permute_48 = None
        add_tensor_22: "f32[64, 1536]" = torch.ops.aten.add.Tensor(arg80_1, mm_default_22);  arg80_1 = mm_default_22 = None
        view_82: "f32[2, 32, 1536]" = torch.ops.aten.reshape.default(add_tensor_22, [2, 32, 1536]);  add_tensor_22 = None

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_32: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(view_82, 0.5)
        mul_33: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(view_82, 0.7071067811865476);  view_82 = None
        erf_4: "f32[2, 32, 1536]" = torch.ops.aten.erf.default(mul_33);  mul_33 = None
        add_37: "f32[2, 32, 1536]" = torch.ops.aten.add.Tensor(erf_4, 1);  erf_4 = None
        mul_34: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(mul_32, add_37);  mul_32 = add_37 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:350 in forward, code: hidden_states = self.dense(hidden_states)
        view_83: "f32[64, 1536]" = torch.ops.aten.reshape.default(mul_34, [64, 1536]);  mul_34 = None
        mm_default_21: "f32[64, 384]" = torch.ops.aten.mm.default(view_83, permute_49);  view_83 = permute_49 = None
        add_tensor_21: "f32[64, 384]" = torch.ops.aten.add.Tensor(arg82_1, mm_default_21);  arg82_1 = mm_default_21 = None
        view_84: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(add_tensor_21, [2, 32, 384]);  add_tensor_21 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:352 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_38: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(view_84, add_36);  view_84 = add_36 = None
        var_mean_10 = torch.ops.aten.var_mean.correction(add_38, [2], correction = 0, keepdim = True)
        getitem_40: "f32[2, 32, 1]" = var_mean_10[0]
        getitem_41: "f32[2, 32, 1]" = var_mean_10[1];  var_mean_10 = None

        # No stacktrace found for following nodes
        cat_default_13: "f32[1152]" = self._frozen_param285
        cat_default_12: "f32[384, 1152]" = self._frozen_param286

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:352 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_10: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_38, getitem_41);  add_38 = getitem_41 = None
        add_39: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_40, 1e-12);  getitem_40 = None
        rsqrt_10: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_39);  add_39 = None
        mul_35: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub_10, rsqrt_10);  sub_10 = rsqrt_10 = None
        mul_36: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul_35, arg83_1);  mul_35 = arg83_1 = None
        add_40: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_36, arg84_1);  mul_36 = arg84_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_85: "f32[64, 384]" = torch.ops.aten.reshape.default(add_40, [64, 384])

        # No stacktrace found for following nodes
        addmm_default_6: "f32[64, 1152]" = torch.ops.aten.addmm.default(cat_default_13, view_85, cat_default_12);  cat_default_13 = view_85 = cat_default_12 = None
        split_with_sizes_default_6 = torch.ops.aten.split_with_sizes.default(addmm_default_6, [384, 384, 384], 1);  addmm_default_6 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:179 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_116: "f32[64, 384]" = split_with_sizes_default_6[0]

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_117: "f32[64, 384]" = split_with_sizes_default_6[1]

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:178 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_118: "f32[64, 384]" = split_with_sizes_default_6[2];  split_with_sizes_default_6 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_86: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_117, [2, 32, 384]);  getitem_117 = None
        view_87: "f32[2, 32, 12, 32]" = torch.ops.aten.reshape.default(view_86, [2, 32, -1, 32]);  view_86 = None
        permute_51: "f32[2, 12, 32, 32]" = torch.ops.aten.permute.default(view_87, [0, 2, 1, 3]);  view_87 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:178 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_89: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_118, [2, 32, 384]);  getitem_118 = None
        view_90: "f32[2, 32, 12, 32]" = torch.ops.aten.reshape.default(view_89, [2, 32, -1, 32]);  view_89 = None
        permute_53: "f32[2, 12, 32, 32]" = torch.ops.aten.permute.default(view_90, [0, 2, 1, 3]);  view_90 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:179 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_92: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_116, [2, 32, 384]);  getitem_116 = None
        view_93: "f32[2, 32, 12, 32]" = torch.ops.aten.reshape.default(view_92, [2, 32, -1, 32]);  view_92 = None
        permute_55: "f32[2, 12, 32, 32]" = torch.ops.aten.permute.default(view_93, [0, 2, 1, 3]);  view_93 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_5 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_51, permute_53, permute_55, expand_3, False, scale = 0.1767766952966369);  permute_51 = permute_53 = permute_55 = None
        getitem_42: "f32[2, 12, 32, 32]" = _scaled_dot_product_efficient_attention_5[0];  _scaled_dot_product_efficient_attention_5 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:291 in forward, code: hidden_states = self.dense(hidden_states)
        permute_57: "f32[384, 384]" = self._frozen_param236

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_56: "f32[2, 32, 12, 32]" = torch.ops.aten.permute.default(getitem_42, [0, 2, 1, 3]);  getitem_42 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:204 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_95: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(permute_56, [2, 32, -1]);  permute_56 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:291 in forward, code: hidden_states = self.dense(hidden_states)
        view_96: "f32[64, 384]" = torch.ops.aten.reshape.default(view_95, [64, 384]);  view_95 = None
        mm_default_20: "f32[64, 384]" = torch.ops.aten.mm.default(view_96, permute_57);  view_96 = permute_57 = None
        add_tensor_20: "f32[64, 384]" = torch.ops.aten.add.Tensor(arg92_1, mm_default_20);  arg92_1 = mm_default_20 = None
        view_97: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(add_tensor_20, [2, 32, 384]);  add_tensor_20 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:293 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_41: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(view_97, add_40);  view_97 = add_40 = None
        var_mean_11 = torch.ops.aten.var_mean.correction(add_41, [2], correction = 0, keepdim = True)
        getitem_46: "f32[2, 32, 1]" = var_mean_11[0]
        getitem_47: "f32[2, 32, 1]" = var_mean_11[1];  var_mean_11 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:337 in forward, code: hidden_states = self.dense(hidden_states)
        permute_58: "f32[384, 1536]" = self._frozen_param237

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:350 in forward, code: hidden_states = self.dense(hidden_states)
        permute_59: "f32[1536, 384]" = self._frozen_param238

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:293 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_11: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_41, getitem_47);  add_41 = getitem_47 = None
        add_42: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_46, 1e-12);  getitem_46 = None
        rsqrt_11: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_42);  add_42 = None
        mul_37: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub_11, rsqrt_11);  sub_11 = rsqrt_11 = None
        mul_38: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul_37, arg93_1);  mul_37 = arg93_1 = None
        add_43: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_38, arg94_1);  mul_38 = arg94_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:337 in forward, code: hidden_states = self.dense(hidden_states)
        view_98: "f32[64, 384]" = torch.ops.aten.reshape.default(add_43, [64, 384])
        mm_default_19: "f32[64, 1536]" = torch.ops.aten.mm.default(view_98, permute_58);  view_98 = permute_58 = None
        add_tensor_19: "f32[64, 1536]" = torch.ops.aten.add.Tensor(arg96_1, mm_default_19);  arg96_1 = mm_default_19 = None
        view_99: "f32[2, 32, 1536]" = torch.ops.aten.reshape.default(add_tensor_19, [2, 32, 1536]);  add_tensor_19 = None

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_39: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(view_99, 0.5)
        mul_40: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(view_99, 0.7071067811865476);  view_99 = None
        erf_5: "f32[2, 32, 1536]" = torch.ops.aten.erf.default(mul_40);  mul_40 = None
        add_44: "f32[2, 32, 1536]" = torch.ops.aten.add.Tensor(erf_5, 1);  erf_5 = None
        mul_41: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(mul_39, add_44);  mul_39 = add_44 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:350 in forward, code: hidden_states = self.dense(hidden_states)
        view_100: "f32[64, 1536]" = torch.ops.aten.reshape.default(mul_41, [64, 1536]);  mul_41 = None
        mm_default_18: "f32[64, 384]" = torch.ops.aten.mm.default(view_100, permute_59);  view_100 = permute_59 = None
        add_tensor_18: "f32[64, 384]" = torch.ops.aten.add.Tensor(arg98_1, mm_default_18);  arg98_1 = mm_default_18 = None
        view_101: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(add_tensor_18, [2, 32, 384]);  add_tensor_18 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:352 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_45: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(view_101, add_43);  view_101 = add_43 = None
        var_mean_12 = torch.ops.aten.var_mean.correction(add_45, [2], correction = 0, keepdim = True)
        getitem_48: "f32[2, 32, 1]" = var_mean_12[0]
        getitem_49: "f32[2, 32, 1]" = var_mean_12[1];  var_mean_12 = None

        # No stacktrace found for following nodes
        cat_default_11: "f32[1152]" = self._frozen_param287
        cat_default_10: "f32[384, 1152]" = self._frozen_param288

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:352 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_12: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_45, getitem_49);  add_45 = getitem_49 = None
        add_46: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_48, 1e-12);  getitem_48 = None
        rsqrt_12: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_46);  add_46 = None
        mul_42: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub_12, rsqrt_12);  sub_12 = rsqrt_12 = None
        mul_43: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul_42, arg99_1);  mul_42 = arg99_1 = None
        add_47: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_43, arg100_1);  mul_43 = arg100_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_102: "f32[64, 384]" = torch.ops.aten.reshape.default(add_47, [64, 384])

        # No stacktrace found for following nodes
        addmm_default_5: "f32[64, 1152]" = torch.ops.aten.addmm.default(cat_default_11, view_102, cat_default_10);  cat_default_11 = view_102 = cat_default_10 = None
        split_with_sizes_default_5 = torch.ops.aten.split_with_sizes.default(addmm_default_5, [384, 384, 384], 1);  addmm_default_5 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:179 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_113: "f32[64, 384]" = split_with_sizes_default_5[0]

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_114: "f32[64, 384]" = split_with_sizes_default_5[1]

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:178 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_115: "f32[64, 384]" = split_with_sizes_default_5[2];  split_with_sizes_default_5 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_103: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_114, [2, 32, 384]);  getitem_114 = None
        view_104: "f32[2, 32, 12, 32]" = torch.ops.aten.reshape.default(view_103, [2, 32, -1, 32]);  view_103 = None
        permute_61: "f32[2, 12, 32, 32]" = torch.ops.aten.permute.default(view_104, [0, 2, 1, 3]);  view_104 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:178 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_106: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_115, [2, 32, 384]);  getitem_115 = None
        view_107: "f32[2, 32, 12, 32]" = torch.ops.aten.reshape.default(view_106, [2, 32, -1, 32]);  view_106 = None
        permute_63: "f32[2, 12, 32, 32]" = torch.ops.aten.permute.default(view_107, [0, 2, 1, 3]);  view_107 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:179 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_109: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_113, [2, 32, 384]);  getitem_113 = None
        view_110: "f32[2, 32, 12, 32]" = torch.ops.aten.reshape.default(view_109, [2, 32, -1, 32]);  view_109 = None
        permute_65: "f32[2, 12, 32, 32]" = torch.ops.aten.permute.default(view_110, [0, 2, 1, 3]);  view_110 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_6 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_61, permute_63, permute_65, expand_3, False, scale = 0.1767766952966369);  permute_61 = permute_63 = permute_65 = None
        getitem_50: "f32[2, 12, 32, 32]" = _scaled_dot_product_efficient_attention_6[0];  _scaled_dot_product_efficient_attention_6 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:291 in forward, code: hidden_states = self.dense(hidden_states)
        permute_67: "f32[384, 384]" = self._frozen_param242

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_66: "f32[2, 32, 12, 32]" = torch.ops.aten.permute.default(getitem_50, [0, 2, 1, 3]);  getitem_50 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:204 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_112: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(permute_66, [2, 32, -1]);  permute_66 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:291 in forward, code: hidden_states = self.dense(hidden_states)
        view_113: "f32[64, 384]" = torch.ops.aten.reshape.default(view_112, [64, 384]);  view_112 = None
        mm_default_17: "f32[64, 384]" = torch.ops.aten.mm.default(view_113, permute_67);  view_113 = permute_67 = None
        add_tensor_17: "f32[64, 384]" = torch.ops.aten.add.Tensor(arg108_1, mm_default_17);  arg108_1 = mm_default_17 = None
        view_114: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(add_tensor_17, [2, 32, 384]);  add_tensor_17 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:293 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_48: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(view_114, add_47);  view_114 = add_47 = None
        var_mean_13 = torch.ops.aten.var_mean.correction(add_48, [2], correction = 0, keepdim = True)
        getitem_54: "f32[2, 32, 1]" = var_mean_13[0]
        getitem_55: "f32[2, 32, 1]" = var_mean_13[1];  var_mean_13 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:337 in forward, code: hidden_states = self.dense(hidden_states)
        permute_68: "f32[384, 1536]" = self._frozen_param243

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:350 in forward, code: hidden_states = self.dense(hidden_states)
        permute_69: "f32[1536, 384]" = self._frozen_param244

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:293 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_13: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_48, getitem_55);  add_48 = getitem_55 = None
        add_49: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_54, 1e-12);  getitem_54 = None
        rsqrt_13: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_49);  add_49 = None
        mul_44: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub_13, rsqrt_13);  sub_13 = rsqrt_13 = None
        mul_45: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul_44, arg109_1);  mul_44 = arg109_1 = None
        add_50: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_45, arg110_1);  mul_45 = arg110_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:337 in forward, code: hidden_states = self.dense(hidden_states)
        view_115: "f32[64, 384]" = torch.ops.aten.reshape.default(add_50, [64, 384])
        mm_default_16: "f32[64, 1536]" = torch.ops.aten.mm.default(view_115, permute_68);  view_115 = permute_68 = None
        add_tensor_16: "f32[64, 1536]" = torch.ops.aten.add.Tensor(arg112_1, mm_default_16);  arg112_1 = mm_default_16 = None
        view_116: "f32[2, 32, 1536]" = torch.ops.aten.reshape.default(add_tensor_16, [2, 32, 1536]);  add_tensor_16 = None

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_46: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(view_116, 0.5)
        mul_47: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(view_116, 0.7071067811865476);  view_116 = None
        erf_6: "f32[2, 32, 1536]" = torch.ops.aten.erf.default(mul_47);  mul_47 = None
        add_51: "f32[2, 32, 1536]" = torch.ops.aten.add.Tensor(erf_6, 1);  erf_6 = None
        mul_48: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(mul_46, add_51);  mul_46 = add_51 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:350 in forward, code: hidden_states = self.dense(hidden_states)
        view_117: "f32[64, 1536]" = torch.ops.aten.reshape.default(mul_48, [64, 1536]);  mul_48 = None
        mm_default_15: "f32[64, 384]" = torch.ops.aten.mm.default(view_117, permute_69);  view_117 = permute_69 = None
        add_tensor_15: "f32[64, 384]" = torch.ops.aten.add.Tensor(arg114_1, mm_default_15);  arg114_1 = mm_default_15 = None
        view_118: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(add_tensor_15, [2, 32, 384]);  add_tensor_15 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:352 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_52: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(view_118, add_50);  view_118 = add_50 = None
        var_mean_14 = torch.ops.aten.var_mean.correction(add_52, [2], correction = 0, keepdim = True)
        getitem_56: "f32[2, 32, 1]" = var_mean_14[0]
        getitem_57: "f32[2, 32, 1]" = var_mean_14[1];  var_mean_14 = None

        # No stacktrace found for following nodes
        cat_default_9: "f32[1152]" = self._frozen_param289
        cat_default_8: "f32[384, 1152]" = self._frozen_param290

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:352 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_14: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_52, getitem_57);  add_52 = getitem_57 = None
        add_53: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_56, 1e-12);  getitem_56 = None
        rsqrt_14: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_53);  add_53 = None
        mul_49: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub_14, rsqrt_14);  sub_14 = rsqrt_14 = None
        mul_50: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul_49, arg115_1);  mul_49 = arg115_1 = None
        add_54: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_50, arg116_1);  mul_50 = arg116_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_119: "f32[64, 384]" = torch.ops.aten.reshape.default(add_54, [64, 384])

        # No stacktrace found for following nodes
        addmm_default_4: "f32[64, 1152]" = torch.ops.aten.addmm.default(cat_default_9, view_119, cat_default_8);  cat_default_9 = view_119 = cat_default_8 = None
        split_with_sizes_default_4 = torch.ops.aten.split_with_sizes.default(addmm_default_4, [384, 384, 384], 1);  addmm_default_4 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:179 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_110: "f32[64, 384]" = split_with_sizes_default_4[0]

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_111: "f32[64, 384]" = split_with_sizes_default_4[1]

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:178 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_112: "f32[64, 384]" = split_with_sizes_default_4[2];  split_with_sizes_default_4 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_120: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_111, [2, 32, 384]);  getitem_111 = None
        view_121: "f32[2, 32, 12, 32]" = torch.ops.aten.reshape.default(view_120, [2, 32, -1, 32]);  view_120 = None
        permute_71: "f32[2, 12, 32, 32]" = torch.ops.aten.permute.default(view_121, [0, 2, 1, 3]);  view_121 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:178 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_123: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_112, [2, 32, 384]);  getitem_112 = None
        view_124: "f32[2, 32, 12, 32]" = torch.ops.aten.reshape.default(view_123, [2, 32, -1, 32]);  view_123 = None
        permute_73: "f32[2, 12, 32, 32]" = torch.ops.aten.permute.default(view_124, [0, 2, 1, 3]);  view_124 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:179 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_126: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_110, [2, 32, 384]);  getitem_110 = None
        view_127: "f32[2, 32, 12, 32]" = torch.ops.aten.reshape.default(view_126, [2, 32, -1, 32]);  view_126 = None
        permute_75: "f32[2, 12, 32, 32]" = torch.ops.aten.permute.default(view_127, [0, 2, 1, 3]);  view_127 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_7 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_71, permute_73, permute_75, expand_3, False, scale = 0.1767766952966369);  permute_71 = permute_73 = permute_75 = None
        getitem_58: "f32[2, 12, 32, 32]" = _scaled_dot_product_efficient_attention_7[0];  _scaled_dot_product_efficient_attention_7 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:291 in forward, code: hidden_states = self.dense(hidden_states)
        permute_77: "f32[384, 384]" = self._frozen_param248

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_76: "f32[2, 32, 12, 32]" = torch.ops.aten.permute.default(getitem_58, [0, 2, 1, 3]);  getitem_58 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:204 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_129: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(permute_76, [2, 32, -1]);  permute_76 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:291 in forward, code: hidden_states = self.dense(hidden_states)
        view_130: "f32[64, 384]" = torch.ops.aten.reshape.default(view_129, [64, 384]);  view_129 = None
        mm_default_14: "f32[64, 384]" = torch.ops.aten.mm.default(view_130, permute_77);  view_130 = permute_77 = None
        add_tensor_14: "f32[64, 384]" = torch.ops.aten.add.Tensor(arg124_1, mm_default_14);  arg124_1 = mm_default_14 = None
        view_131: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(add_tensor_14, [2, 32, 384]);  add_tensor_14 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:293 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_55: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(view_131, add_54);  view_131 = add_54 = None
        var_mean_15 = torch.ops.aten.var_mean.correction(add_55, [2], correction = 0, keepdim = True)
        getitem_62: "f32[2, 32, 1]" = var_mean_15[0]
        getitem_63: "f32[2, 32, 1]" = var_mean_15[1];  var_mean_15 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:337 in forward, code: hidden_states = self.dense(hidden_states)
        permute_78: "f32[384, 1536]" = self._frozen_param249

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:350 in forward, code: hidden_states = self.dense(hidden_states)
        permute_79: "f32[1536, 384]" = self._frozen_param250

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:293 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_15: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_55, getitem_63);  add_55 = getitem_63 = None
        add_56: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_62, 1e-12);  getitem_62 = None
        rsqrt_15: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_56);  add_56 = None
        mul_51: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub_15, rsqrt_15);  sub_15 = rsqrt_15 = None
        mul_52: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul_51, arg125_1);  mul_51 = arg125_1 = None
        add_57: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_52, arg126_1);  mul_52 = arg126_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:337 in forward, code: hidden_states = self.dense(hidden_states)
        view_132: "f32[64, 384]" = torch.ops.aten.reshape.default(add_57, [64, 384])
        mm_default_13: "f32[64, 1536]" = torch.ops.aten.mm.default(view_132, permute_78);  view_132 = permute_78 = None
        add_tensor_13: "f32[64, 1536]" = torch.ops.aten.add.Tensor(arg128_1, mm_default_13);  arg128_1 = mm_default_13 = None
        view_133: "f32[2, 32, 1536]" = torch.ops.aten.reshape.default(add_tensor_13, [2, 32, 1536]);  add_tensor_13 = None

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_53: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(view_133, 0.5)
        mul_54: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(view_133, 0.7071067811865476);  view_133 = None
        erf_7: "f32[2, 32, 1536]" = torch.ops.aten.erf.default(mul_54);  mul_54 = None
        add_58: "f32[2, 32, 1536]" = torch.ops.aten.add.Tensor(erf_7, 1);  erf_7 = None
        mul_55: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(mul_53, add_58);  mul_53 = add_58 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:350 in forward, code: hidden_states = self.dense(hidden_states)
        view_134: "f32[64, 1536]" = torch.ops.aten.reshape.default(mul_55, [64, 1536]);  mul_55 = None
        mm_default_12: "f32[64, 384]" = torch.ops.aten.mm.default(view_134, permute_79);  view_134 = permute_79 = None
        add_tensor_12: "f32[64, 384]" = torch.ops.aten.add.Tensor(arg130_1, mm_default_12);  arg130_1 = mm_default_12 = None
        view_135: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(add_tensor_12, [2, 32, 384]);  add_tensor_12 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:352 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_59: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(view_135, add_57);  view_135 = add_57 = None
        var_mean_16 = torch.ops.aten.var_mean.correction(add_59, [2], correction = 0, keepdim = True)
        getitem_64: "f32[2, 32, 1]" = var_mean_16[0]
        getitem_65: "f32[2, 32, 1]" = var_mean_16[1];  var_mean_16 = None

        # No stacktrace found for following nodes
        cat_default_7: "f32[1152]" = self._frozen_param291
        cat_default_6: "f32[384, 1152]" = self._frozen_param292

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:352 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_16: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_59, getitem_65);  add_59 = getitem_65 = None
        add_60: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_64, 1e-12);  getitem_64 = None
        rsqrt_16: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_60);  add_60 = None
        mul_56: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub_16, rsqrt_16);  sub_16 = rsqrt_16 = None
        mul_57: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul_56, arg131_1);  mul_56 = arg131_1 = None
        add_61: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_57, arg132_1);  mul_57 = arg132_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_136: "f32[64, 384]" = torch.ops.aten.reshape.default(add_61, [64, 384])

        # No stacktrace found for following nodes
        addmm_default_3: "f32[64, 1152]" = torch.ops.aten.addmm.default(cat_default_7, view_136, cat_default_6);  cat_default_7 = view_136 = cat_default_6 = None
        split_with_sizes_default_3 = torch.ops.aten.split_with_sizes.default(addmm_default_3, [384, 384, 384], 1);  addmm_default_3 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:179 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_107: "f32[64, 384]" = split_with_sizes_default_3[0]

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_108: "f32[64, 384]" = split_with_sizes_default_3[1]

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:178 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_109: "f32[64, 384]" = split_with_sizes_default_3[2];  split_with_sizes_default_3 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_137: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_108, [2, 32, 384]);  getitem_108 = None
        view_138: "f32[2, 32, 12, 32]" = torch.ops.aten.reshape.default(view_137, [2, 32, -1, 32]);  view_137 = None
        permute_81: "f32[2, 12, 32, 32]" = torch.ops.aten.permute.default(view_138, [0, 2, 1, 3]);  view_138 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:178 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_140: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_109, [2, 32, 384]);  getitem_109 = None
        view_141: "f32[2, 32, 12, 32]" = torch.ops.aten.reshape.default(view_140, [2, 32, -1, 32]);  view_140 = None
        permute_83: "f32[2, 12, 32, 32]" = torch.ops.aten.permute.default(view_141, [0, 2, 1, 3]);  view_141 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:179 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_143: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_107, [2, 32, 384]);  getitem_107 = None
        view_144: "f32[2, 32, 12, 32]" = torch.ops.aten.reshape.default(view_143, [2, 32, -1, 32]);  view_143 = None
        permute_85: "f32[2, 12, 32, 32]" = torch.ops.aten.permute.default(view_144, [0, 2, 1, 3]);  view_144 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_8 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_81, permute_83, permute_85, expand_3, False, scale = 0.1767766952966369);  permute_81 = permute_83 = permute_85 = None
        getitem_66: "f32[2, 12, 32, 32]" = _scaled_dot_product_efficient_attention_8[0];  _scaled_dot_product_efficient_attention_8 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:291 in forward, code: hidden_states = self.dense(hidden_states)
        permute_87: "f32[384, 384]" = self._frozen_param254

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_86: "f32[2, 32, 12, 32]" = torch.ops.aten.permute.default(getitem_66, [0, 2, 1, 3]);  getitem_66 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:204 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_146: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(permute_86, [2, 32, -1]);  permute_86 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:291 in forward, code: hidden_states = self.dense(hidden_states)
        view_147: "f32[64, 384]" = torch.ops.aten.reshape.default(view_146, [64, 384]);  view_146 = None
        mm_default_11: "f32[64, 384]" = torch.ops.aten.mm.default(view_147, permute_87);  view_147 = permute_87 = None
        add_tensor_11: "f32[64, 384]" = torch.ops.aten.add.Tensor(arg140_1, mm_default_11);  arg140_1 = mm_default_11 = None
        view_148: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(add_tensor_11, [2, 32, 384]);  add_tensor_11 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:293 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_62: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(view_148, add_61);  view_148 = add_61 = None
        var_mean_17 = torch.ops.aten.var_mean.correction(add_62, [2], correction = 0, keepdim = True)
        getitem_70: "f32[2, 32, 1]" = var_mean_17[0]
        getitem_71: "f32[2, 32, 1]" = var_mean_17[1];  var_mean_17 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:337 in forward, code: hidden_states = self.dense(hidden_states)
        permute_88: "f32[384, 1536]" = self._frozen_param255

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:350 in forward, code: hidden_states = self.dense(hidden_states)
        permute_89: "f32[1536, 384]" = self._frozen_param256

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:293 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_17: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_62, getitem_71);  add_62 = getitem_71 = None
        add_63: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_70, 1e-12);  getitem_70 = None
        rsqrt_17: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_63);  add_63 = None
        mul_58: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub_17, rsqrt_17);  sub_17 = rsqrt_17 = None
        mul_59: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul_58, arg141_1);  mul_58 = arg141_1 = None
        add_64: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_59, arg142_1);  mul_59 = arg142_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:337 in forward, code: hidden_states = self.dense(hidden_states)
        view_149: "f32[64, 384]" = torch.ops.aten.reshape.default(add_64, [64, 384])
        mm_default_10: "f32[64, 1536]" = torch.ops.aten.mm.default(view_149, permute_88);  view_149 = permute_88 = None
        add_tensor_10: "f32[64, 1536]" = torch.ops.aten.add.Tensor(arg144_1, mm_default_10);  arg144_1 = mm_default_10 = None
        view_150: "f32[2, 32, 1536]" = torch.ops.aten.reshape.default(add_tensor_10, [2, 32, 1536]);  add_tensor_10 = None

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_60: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(view_150, 0.5)
        mul_61: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(view_150, 0.7071067811865476);  view_150 = None
        erf_8: "f32[2, 32, 1536]" = torch.ops.aten.erf.default(mul_61);  mul_61 = None
        add_65: "f32[2, 32, 1536]" = torch.ops.aten.add.Tensor(erf_8, 1);  erf_8 = None
        mul_62: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(mul_60, add_65);  mul_60 = add_65 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:350 in forward, code: hidden_states = self.dense(hidden_states)
        view_151: "f32[64, 1536]" = torch.ops.aten.reshape.default(mul_62, [64, 1536]);  mul_62 = None
        mm_default_9: "f32[64, 384]" = torch.ops.aten.mm.default(view_151, permute_89);  view_151 = permute_89 = None
        add_tensor_9: "f32[64, 384]" = torch.ops.aten.add.Tensor(arg146_1, mm_default_9);  arg146_1 = mm_default_9 = None
        view_152: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(add_tensor_9, [2, 32, 384]);  add_tensor_9 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:352 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_66: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(view_152, add_64);  view_152 = add_64 = None
        var_mean_18 = torch.ops.aten.var_mean.correction(add_66, [2], correction = 0, keepdim = True)
        getitem_72: "f32[2, 32, 1]" = var_mean_18[0]
        getitem_73: "f32[2, 32, 1]" = var_mean_18[1];  var_mean_18 = None

        # No stacktrace found for following nodes
        cat_default_5: "f32[1152]" = self._frozen_param293
        cat_default_4: "f32[384, 1152]" = self._frozen_param294

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:352 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_18: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_66, getitem_73);  add_66 = getitem_73 = None
        add_67: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_72, 1e-12);  getitem_72 = None
        rsqrt_18: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_67);  add_67 = None
        mul_63: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub_18, rsqrt_18);  sub_18 = rsqrt_18 = None
        mul_64: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul_63, arg147_1);  mul_63 = arg147_1 = None
        add_68: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_64, arg148_1);  mul_64 = arg148_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_153: "f32[64, 384]" = torch.ops.aten.reshape.default(add_68, [64, 384])

        # No stacktrace found for following nodes
        addmm_default_2: "f32[64, 1152]" = torch.ops.aten.addmm.default(cat_default_5, view_153, cat_default_4);  cat_default_5 = view_153 = cat_default_4 = None
        split_with_sizes_default_2 = torch.ops.aten.split_with_sizes.default(addmm_default_2, [384, 384, 384], 1);  addmm_default_2 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:179 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_104: "f32[64, 384]" = split_with_sizes_default_2[0]

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_105: "f32[64, 384]" = split_with_sizes_default_2[1]

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:178 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_106: "f32[64, 384]" = split_with_sizes_default_2[2];  split_with_sizes_default_2 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_154: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_105, [2, 32, 384]);  getitem_105 = None
        view_155: "f32[2, 32, 12, 32]" = torch.ops.aten.reshape.default(view_154, [2, 32, -1, 32]);  view_154 = None
        permute_91: "f32[2, 12, 32, 32]" = torch.ops.aten.permute.default(view_155, [0, 2, 1, 3]);  view_155 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:178 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_157: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_106, [2, 32, 384]);  getitem_106 = None
        view_158: "f32[2, 32, 12, 32]" = torch.ops.aten.reshape.default(view_157, [2, 32, -1, 32]);  view_157 = None
        permute_93: "f32[2, 12, 32, 32]" = torch.ops.aten.permute.default(view_158, [0, 2, 1, 3]);  view_158 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:179 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_160: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_104, [2, 32, 384]);  getitem_104 = None
        view_161: "f32[2, 32, 12, 32]" = torch.ops.aten.reshape.default(view_160, [2, 32, -1, 32]);  view_160 = None
        permute_95: "f32[2, 12, 32, 32]" = torch.ops.aten.permute.default(view_161, [0, 2, 1, 3]);  view_161 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_9 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_91, permute_93, permute_95, expand_3, False, scale = 0.1767766952966369);  permute_91 = permute_93 = permute_95 = None
        getitem_74: "f32[2, 12, 32, 32]" = _scaled_dot_product_efficient_attention_9[0];  _scaled_dot_product_efficient_attention_9 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:291 in forward, code: hidden_states = self.dense(hidden_states)
        permute_97: "f32[384, 384]" = self._frozen_param260

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_96: "f32[2, 32, 12, 32]" = torch.ops.aten.permute.default(getitem_74, [0, 2, 1, 3]);  getitem_74 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:204 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_163: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(permute_96, [2, 32, -1]);  permute_96 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:291 in forward, code: hidden_states = self.dense(hidden_states)
        view_164: "f32[64, 384]" = torch.ops.aten.reshape.default(view_163, [64, 384]);  view_163 = None
        mm_default_8: "f32[64, 384]" = torch.ops.aten.mm.default(view_164, permute_97);  view_164 = permute_97 = None
        add_tensor_8: "f32[64, 384]" = torch.ops.aten.add.Tensor(arg156_1, mm_default_8);  arg156_1 = mm_default_8 = None
        view_165: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(add_tensor_8, [2, 32, 384]);  add_tensor_8 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:293 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_69: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(view_165, add_68);  view_165 = add_68 = None
        var_mean_19 = torch.ops.aten.var_mean.correction(add_69, [2], correction = 0, keepdim = True)
        getitem_78: "f32[2, 32, 1]" = var_mean_19[0]
        getitem_79: "f32[2, 32, 1]" = var_mean_19[1];  var_mean_19 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:337 in forward, code: hidden_states = self.dense(hidden_states)
        permute_98: "f32[384, 1536]" = self._frozen_param261

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:350 in forward, code: hidden_states = self.dense(hidden_states)
        permute_99: "f32[1536, 384]" = self._frozen_param262

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:293 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_19: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_69, getitem_79);  add_69 = getitem_79 = None
        add_70: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_78, 1e-12);  getitem_78 = None
        rsqrt_19: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_70);  add_70 = None
        mul_65: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub_19, rsqrt_19);  sub_19 = rsqrt_19 = None
        mul_66: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul_65, arg157_1);  mul_65 = arg157_1 = None
        add_71: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_66, arg158_1);  mul_66 = arg158_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:337 in forward, code: hidden_states = self.dense(hidden_states)
        view_166: "f32[64, 384]" = torch.ops.aten.reshape.default(add_71, [64, 384])
        mm_default_7: "f32[64, 1536]" = torch.ops.aten.mm.default(view_166, permute_98);  view_166 = permute_98 = None
        add_tensor_7: "f32[64, 1536]" = torch.ops.aten.add.Tensor(arg160_1, mm_default_7);  arg160_1 = mm_default_7 = None
        view_167: "f32[2, 32, 1536]" = torch.ops.aten.reshape.default(add_tensor_7, [2, 32, 1536]);  add_tensor_7 = None

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_67: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(view_167, 0.5)
        mul_68: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(view_167, 0.7071067811865476);  view_167 = None
        erf_9: "f32[2, 32, 1536]" = torch.ops.aten.erf.default(mul_68);  mul_68 = None
        add_72: "f32[2, 32, 1536]" = torch.ops.aten.add.Tensor(erf_9, 1);  erf_9 = None
        mul_69: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(mul_67, add_72);  mul_67 = add_72 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:350 in forward, code: hidden_states = self.dense(hidden_states)
        view_168: "f32[64, 1536]" = torch.ops.aten.reshape.default(mul_69, [64, 1536]);  mul_69 = None
        mm_default_6: "f32[64, 384]" = torch.ops.aten.mm.default(view_168, permute_99);  view_168 = permute_99 = None
        add_tensor_6: "f32[64, 384]" = torch.ops.aten.add.Tensor(arg162_1, mm_default_6);  arg162_1 = mm_default_6 = None
        view_169: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(add_tensor_6, [2, 32, 384]);  add_tensor_6 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:352 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_73: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(view_169, add_71);  view_169 = add_71 = None
        var_mean_20 = torch.ops.aten.var_mean.correction(add_73, [2], correction = 0, keepdim = True)
        getitem_80: "f32[2, 32, 1]" = var_mean_20[0]
        getitem_81: "f32[2, 32, 1]" = var_mean_20[1];  var_mean_20 = None

        # No stacktrace found for following nodes
        cat_default_3: "f32[1152]" = self._frozen_param295
        cat_default_2: "f32[384, 1152]" = self._frozen_param296

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:352 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_20: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_73, getitem_81);  add_73 = getitem_81 = None
        add_74: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_80, 1e-12);  getitem_80 = None
        rsqrt_20: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_74);  add_74 = None
        mul_70: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub_20, rsqrt_20);  sub_20 = rsqrt_20 = None
        mul_71: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul_70, arg163_1);  mul_70 = arg163_1 = None
        add_75: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_71, arg164_1);  mul_71 = arg164_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_170: "f32[64, 384]" = torch.ops.aten.reshape.default(add_75, [64, 384])

        # No stacktrace found for following nodes
        addmm_default_1: "f32[64, 1152]" = torch.ops.aten.addmm.default(cat_default_3, view_170, cat_default_2);  cat_default_3 = view_170 = cat_default_2 = None
        split_with_sizes_default_1 = torch.ops.aten.split_with_sizes.default(addmm_default_1, [384, 384, 384], 1);  addmm_default_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:179 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_101: "f32[64, 384]" = split_with_sizes_default_1[0]

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_102: "f32[64, 384]" = split_with_sizes_default_1[1]

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:178 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_103: "f32[64, 384]" = split_with_sizes_default_1[2];  split_with_sizes_default_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_171: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_102, [2, 32, 384]);  getitem_102 = None
        view_172: "f32[2, 32, 12, 32]" = torch.ops.aten.reshape.default(view_171, [2, 32, -1, 32]);  view_171 = None
        permute_101: "f32[2, 12, 32, 32]" = torch.ops.aten.permute.default(view_172, [0, 2, 1, 3]);  view_172 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:178 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_174: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_103, [2, 32, 384]);  getitem_103 = None
        view_175: "f32[2, 32, 12, 32]" = torch.ops.aten.reshape.default(view_174, [2, 32, -1, 32]);  view_174 = None
        permute_103: "f32[2, 12, 32, 32]" = torch.ops.aten.permute.default(view_175, [0, 2, 1, 3]);  view_175 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:179 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_177: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_101, [2, 32, 384]);  getitem_101 = None
        view_178: "f32[2, 32, 12, 32]" = torch.ops.aten.reshape.default(view_177, [2, 32, -1, 32]);  view_177 = None
        permute_105: "f32[2, 12, 32, 32]" = torch.ops.aten.permute.default(view_178, [0, 2, 1, 3]);  view_178 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_10 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_101, permute_103, permute_105, expand_3, False, scale = 0.1767766952966369);  permute_101 = permute_103 = permute_105 = None
        getitem_82: "f32[2, 12, 32, 32]" = _scaled_dot_product_efficient_attention_10[0];  _scaled_dot_product_efficient_attention_10 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:291 in forward, code: hidden_states = self.dense(hidden_states)
        permute_107: "f32[384, 384]" = self._frozen_param266

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_106: "f32[2, 32, 12, 32]" = torch.ops.aten.permute.default(getitem_82, [0, 2, 1, 3]);  getitem_82 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:204 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_180: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(permute_106, [2, 32, -1]);  permute_106 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:291 in forward, code: hidden_states = self.dense(hidden_states)
        view_181: "f32[64, 384]" = torch.ops.aten.reshape.default(view_180, [64, 384]);  view_180 = None
        mm_default_5: "f32[64, 384]" = torch.ops.aten.mm.default(view_181, permute_107);  view_181 = permute_107 = None
        add_tensor_5: "f32[64, 384]" = torch.ops.aten.add.Tensor(arg172_1, mm_default_5);  arg172_1 = mm_default_5 = None
        view_182: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(add_tensor_5, [2, 32, 384]);  add_tensor_5 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:293 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_76: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(view_182, add_75);  view_182 = add_75 = None
        var_mean_21 = torch.ops.aten.var_mean.correction(add_76, [2], correction = 0, keepdim = True)
        getitem_86: "f32[2, 32, 1]" = var_mean_21[0]
        getitem_87: "f32[2, 32, 1]" = var_mean_21[1];  var_mean_21 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:337 in forward, code: hidden_states = self.dense(hidden_states)
        permute_108: "f32[384, 1536]" = self._frozen_param267

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:350 in forward, code: hidden_states = self.dense(hidden_states)
        permute_109: "f32[1536, 384]" = self._frozen_param268

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:293 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_21: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_76, getitem_87);  add_76 = getitem_87 = None
        add_77: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_86, 1e-12);  getitem_86 = None
        rsqrt_21: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_77);  add_77 = None
        mul_72: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub_21, rsqrt_21);  sub_21 = rsqrt_21 = None
        mul_73: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul_72, arg173_1);  mul_72 = arg173_1 = None
        add_78: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_73, arg174_1);  mul_73 = arg174_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:337 in forward, code: hidden_states = self.dense(hidden_states)
        view_183: "f32[64, 384]" = torch.ops.aten.reshape.default(add_78, [64, 384])
        mm_default_4: "f32[64, 1536]" = torch.ops.aten.mm.default(view_183, permute_108);  view_183 = permute_108 = None
        add_tensor_4: "f32[64, 1536]" = torch.ops.aten.add.Tensor(arg176_1, mm_default_4);  arg176_1 = mm_default_4 = None
        view_184: "f32[2, 32, 1536]" = torch.ops.aten.reshape.default(add_tensor_4, [2, 32, 1536]);  add_tensor_4 = None

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_74: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(view_184, 0.5)
        mul_75: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(view_184, 0.7071067811865476);  view_184 = None
        erf_10: "f32[2, 32, 1536]" = torch.ops.aten.erf.default(mul_75);  mul_75 = None
        add_79: "f32[2, 32, 1536]" = torch.ops.aten.add.Tensor(erf_10, 1);  erf_10 = None
        mul_76: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(mul_74, add_79);  mul_74 = add_79 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:350 in forward, code: hidden_states = self.dense(hidden_states)
        view_185: "f32[64, 1536]" = torch.ops.aten.reshape.default(mul_76, [64, 1536]);  mul_76 = None
        mm_default_3: "f32[64, 384]" = torch.ops.aten.mm.default(view_185, permute_109);  view_185 = permute_109 = None
        add_tensor_3: "f32[64, 384]" = torch.ops.aten.add.Tensor(arg178_1, mm_default_3);  arg178_1 = mm_default_3 = None
        view_186: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(add_tensor_3, [2, 32, 384]);  add_tensor_3 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:352 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_80: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(view_186, add_78);  view_186 = add_78 = None
        var_mean_22 = torch.ops.aten.var_mean.correction(add_80, [2], correction = 0, keepdim = True)
        getitem_88: "f32[2, 32, 1]" = var_mean_22[0]
        getitem_89: "f32[2, 32, 1]" = var_mean_22[1];  var_mean_22 = None

        # No stacktrace found for following nodes
        cat_default_1: "f32[1152]" = self._frozen_param297
        cat_default: "f32[384, 1152]" = self._frozen_param298

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:352 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_22: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_80, getitem_89);  add_80 = getitem_89 = None
        add_81: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_88, 1e-12);  getitem_88 = None
        rsqrt_22: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_81);  add_81 = None
        mul_77: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub_22, rsqrt_22);  sub_22 = rsqrt_22 = None
        mul_78: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul_77, arg179_1);  mul_77 = arg179_1 = None
        add_82: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_78, arg180_1);  mul_78 = arg180_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_187: "f32[64, 384]" = torch.ops.aten.reshape.default(add_82, [64, 384])

        # No stacktrace found for following nodes
        addmm_default: "f32[64, 1152]" = torch.ops.aten.addmm.default(cat_default_1, view_187, cat_default);  cat_default_1 = view_187 = cat_default = None
        split_with_sizes_default = torch.ops.aten.split_with_sizes.default(addmm_default, [384, 384, 384], 1);  addmm_default = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:179 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_98: "f32[64, 384]" = split_with_sizes_default[0]

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_99: "f32[64, 384]" = split_with_sizes_default[1]

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:178 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_100: "f32[64, 384]" = split_with_sizes_default[2];  split_with_sizes_default = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_188: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_99, [2, 32, 384]);  getitem_99 = None
        view_189: "f32[2, 32, 12, 32]" = torch.ops.aten.reshape.default(view_188, [2, 32, -1, 32]);  view_188 = None
        permute_111: "f32[2, 12, 32, 32]" = torch.ops.aten.permute.default(view_189, [0, 2, 1, 3]);  view_189 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:178 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_191: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_100, [2, 32, 384]);  getitem_100 = None
        view_192: "f32[2, 32, 12, 32]" = torch.ops.aten.reshape.default(view_191, [2, 32, -1, 32]);  view_191 = None
        permute_113: "f32[2, 12, 32, 32]" = torch.ops.aten.permute.default(view_192, [0, 2, 1, 3]);  view_192 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:179 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_194: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_98, [2, 32, 384]);  getitem_98 = None
        view_195: "f32[2, 32, 12, 32]" = torch.ops.aten.reshape.default(view_194, [2, 32, -1, 32]);  view_194 = None
        permute_115: "f32[2, 12, 32, 32]" = torch.ops.aten.permute.default(view_195, [0, 2, 1, 3]);  view_195 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_11 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_111, permute_113, permute_115, expand_3, False, scale = 0.1767766952966369);  permute_111 = permute_113 = permute_115 = expand_3 = None
        getitem_90: "f32[2, 12, 32, 32]" = _scaled_dot_product_efficient_attention_11[0];  _scaled_dot_product_efficient_attention_11 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:291 in forward, code: hidden_states = self.dense(hidden_states)
        permute_117: "f32[384, 384]" = self._frozen_param272

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_116: "f32[2, 32, 12, 32]" = torch.ops.aten.permute.default(getitem_90, [0, 2, 1, 3]);  getitem_90 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:204 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_197: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(permute_116, [2, 32, -1]);  permute_116 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:291 in forward, code: hidden_states = self.dense(hidden_states)
        view_198: "f32[64, 384]" = torch.ops.aten.reshape.default(view_197, [64, 384]);  view_197 = None
        mm_default_2: "f32[64, 384]" = torch.ops.aten.mm.default(view_198, permute_117);  view_198 = permute_117 = None
        add_tensor_2: "f32[64, 384]" = torch.ops.aten.add.Tensor(arg188_1, mm_default_2);  arg188_1 = mm_default_2 = None
        view_199: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(add_tensor_2, [2, 32, 384]);  add_tensor_2 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:293 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_83: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(view_199, add_82);  view_199 = add_82 = None
        var_mean_23 = torch.ops.aten.var_mean.correction(add_83, [2], correction = 0, keepdim = True)
        getitem_94: "f32[2, 32, 1]" = var_mean_23[0]
        getitem_95: "f32[2, 32, 1]" = var_mean_23[1];  var_mean_23 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:337 in forward, code: hidden_states = self.dense(hidden_states)
        permute_118: "f32[384, 1536]" = self._frozen_param273

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:350 in forward, code: hidden_states = self.dense(hidden_states)
        permute_119: "f32[1536, 384]" = self._frozen_param274

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:293 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_23: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_83, getitem_95);  add_83 = getitem_95 = None
        add_84: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_94, 1e-12);  getitem_94 = None
        rsqrt_23: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_84);  add_84 = None
        mul_79: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub_23, rsqrt_23);  sub_23 = rsqrt_23 = None
        mul_80: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul_79, arg189_1);  mul_79 = arg189_1 = None
        add_85: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_80, arg190_1);  mul_80 = arg190_1 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:337 in forward, code: hidden_states = self.dense(hidden_states)
        view_200: "f32[64, 384]" = torch.ops.aten.reshape.default(add_85, [64, 384])
        mm_default_1: "f32[64, 1536]" = torch.ops.aten.mm.default(view_200, permute_118);  view_200 = permute_118 = None
        add_tensor_1: "f32[64, 1536]" = torch.ops.aten.add.Tensor(arg192_1, mm_default_1);  arg192_1 = mm_default_1 = None
        view_201: "f32[2, 32, 1536]" = torch.ops.aten.reshape.default(add_tensor_1, [2, 32, 1536]);  add_tensor_1 = None

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_81: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(view_201, 0.5)
        mul_82: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(view_201, 0.7071067811865476);  view_201 = None
        erf_11: "f32[2, 32, 1536]" = torch.ops.aten.erf.default(mul_82);  mul_82 = None
        add_86: "f32[2, 32, 1536]" = torch.ops.aten.add.Tensor(erf_11, 1);  erf_11 = None
        mul_83: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(mul_81, add_86);  mul_81 = add_86 = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:350 in forward, code: hidden_states = self.dense(hidden_states)
        view_202: "f32[64, 1536]" = torch.ops.aten.reshape.default(mul_83, [64, 1536]);  mul_83 = None
        mm_default: "f32[64, 384]" = torch.ops.aten.mm.default(view_202, permute_119);  view_202 = permute_119 = None
        add_tensor: "f32[64, 384]" = torch.ops.aten.add.Tensor(arg194_1, mm_default);  arg194_1 = mm_default = None
        view_203: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(add_tensor, [2, 32, 384]);  add_tensor = None

        # File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:352 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_87: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(view_203, add_85);  view_203 = add_85 = None
        var_mean_24 = torch.ops.aten.var_mean.correction(add_87, [2], correction = 0, keepdim = True)
        getitem_96: "f32[2, 32, 1]" = var_mean_24[0]
        getitem_97: "f32[2, 32, 1]" = var_mean_24[1];  var_mean_24 = None
        sub_24: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_87, getitem_97);  add_87 = getitem_97 = None
        add_88: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_96, 1e-12);  getitem_96 = None
        rsqrt_24: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_88);  add_88 = None
        mul_84: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub_24, rsqrt_24);  sub_24 = rsqrt_24 = None
        mul_85: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul_84, arg195_1);  mul_84 = arg195_1 = None
        add_89: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_85, arg196_1);  mul_85 = arg196_1 = None
        return (add_89,)
