class <lambda>(torch.nn.Module):
    def forward(self, arg201_1: "i64[2, 32]"):
        # No stacktrace found for following nodes
        arg0_1: "f32[30522, 128]" = self._frozen_param0
        arg3_1: "f32[128]" = self._frozen_param3
        arg4_1: "f32[128]" = self._frozen_param4
        arg6_1: "f32[256]" = self._frozen_param6
        arg14_1: "f32[256]" = self._frozen_param14
        arg15_1: "f32[256]" = self._frozen_param15
        arg16_1: "f32[256]" = self._frozen_param16
        arg18_1: "f32[1024]" = self._frozen_param18
        arg20_1: "f32[256]" = self._frozen_param20
        arg21_1: "f32[256]" = self._frozen_param21
        arg22_1: "f32[256]" = self._frozen_param22
        arg30_1: "f32[256]" = self._frozen_param30
        arg31_1: "f32[256]" = self._frozen_param31
        arg32_1: "f32[256]" = self._frozen_param32
        arg34_1: "f32[1024]" = self._frozen_param34
        arg36_1: "f32[256]" = self._frozen_param36
        arg37_1: "f32[256]" = self._frozen_param37
        arg38_1: "f32[256]" = self._frozen_param38
        arg46_1: "f32[256]" = self._frozen_param46
        arg47_1: "f32[256]" = self._frozen_param47
        arg48_1: "f32[256]" = self._frozen_param48
        arg50_1: "f32[1024]" = self._frozen_param50
        arg52_1: "f32[256]" = self._frozen_param52
        arg53_1: "f32[256]" = self._frozen_param53
        arg54_1: "f32[256]" = self._frozen_param54
        arg62_1: "f32[256]" = self._frozen_param62
        arg63_1: "f32[256]" = self._frozen_param63
        arg64_1: "f32[256]" = self._frozen_param64
        arg66_1: "f32[1024]" = self._frozen_param66
        arg68_1: "f32[256]" = self._frozen_param68
        arg69_1: "f32[256]" = self._frozen_param69
        arg70_1: "f32[256]" = self._frozen_param70
        arg78_1: "f32[256]" = self._frozen_param78
        arg79_1: "f32[256]" = self._frozen_param79
        arg80_1: "f32[256]" = self._frozen_param80
        arg82_1: "f32[1024]" = self._frozen_param82
        arg84_1: "f32[256]" = self._frozen_param84
        arg85_1: "f32[256]" = self._frozen_param85
        arg86_1: "f32[256]" = self._frozen_param86
        arg94_1: "f32[256]" = self._frozen_param94
        arg95_1: "f32[256]" = self._frozen_param95
        arg96_1: "f32[256]" = self._frozen_param96
        arg98_1: "f32[1024]" = self._frozen_param98
        arg100_1: "f32[256]" = self._frozen_param100
        arg101_1: "f32[256]" = self._frozen_param101
        arg102_1: "f32[256]" = self._frozen_param102
        arg110_1: "f32[256]" = self._frozen_param110
        arg111_1: "f32[256]" = self._frozen_param111
        arg112_1: "f32[256]" = self._frozen_param112
        arg114_1: "f32[1024]" = self._frozen_param114
        arg116_1: "f32[256]" = self._frozen_param116
        arg117_1: "f32[256]" = self._frozen_param117
        arg118_1: "f32[256]" = self._frozen_param118
        arg126_1: "f32[256]" = self._frozen_param126
        arg127_1: "f32[256]" = self._frozen_param127
        arg128_1: "f32[256]" = self._frozen_param128
        arg130_1: "f32[1024]" = self._frozen_param130
        arg132_1: "f32[256]" = self._frozen_param132
        arg133_1: "f32[256]" = self._frozen_param133
        arg134_1: "f32[256]" = self._frozen_param134
        arg142_1: "f32[256]" = self._frozen_param142
        arg143_1: "f32[256]" = self._frozen_param143
        arg144_1: "f32[256]" = self._frozen_param144
        arg146_1: "f32[1024]" = self._frozen_param146
        arg148_1: "f32[256]" = self._frozen_param148
        arg149_1: "f32[256]" = self._frozen_param149
        arg150_1: "f32[256]" = self._frozen_param150
        arg158_1: "f32[256]" = self._frozen_param158
        arg159_1: "f32[256]" = self._frozen_param159
        arg160_1: "f32[256]" = self._frozen_param160
        arg162_1: "f32[1024]" = self._frozen_param162
        arg164_1: "f32[256]" = self._frozen_param164
        arg165_1: "f32[256]" = self._frozen_param165
        arg166_1: "f32[256]" = self._frozen_param166
        arg174_1: "f32[256]" = self._frozen_param174
        arg175_1: "f32[256]" = self._frozen_param175
        arg176_1: "f32[256]" = self._frozen_param176
        arg178_1: "f32[1024]" = self._frozen_param178
        arg180_1: "f32[256]" = self._frozen_param180
        arg181_1: "f32[256]" = self._frozen_param181
        arg182_1: "f32[256]" = self._frozen_param182
        arg190_1: "f32[256]" = self._frozen_param190
        arg191_1: "f32[256]" = self._frozen_param191
        arg192_1: "f32[256]" = self._frozen_param192
        arg194_1: "f32[1024]" = self._frozen_param194
        arg196_1: "f32[256]" = self._frozen_param196
        arg197_1: "f32[256]" = self._frozen_param197
        arg198_1: "f32[256]" = self._frozen_param198

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:106 in forward, code: token_type_embeddings = self.token_type_embeddings(token_type_ids)
        embedding_1: "f32[2, 32, 128]" = self._frozen_param201

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:109 in forward, code: position_embeddings = self.position_embeddings(position_ids)
        embedding_2: "f32[1, 32, 128]" = self._frozen_param202

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:105 in forward, code: inputs_embeds = self.word_embeddings(input_ids)
        embedding: "f32[2, 32, 128]" = torch.ops.aten.embedding.default(arg0_1, arg201_1, 0);  arg0_1 = arg201_1 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:107 in forward, code: embeddings = inputs_embeds + token_type_embeddings
        add: "f32[2, 32, 128]" = torch.ops.aten.add.Tensor(embedding, embedding_1);  embedding = embedding_1 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:110 in forward, code: embeddings = embeddings + position_embeddings
        add_1: "f32[2, 32, 128]" = torch.ops.aten.add.Tensor(add, embedding_2);  add = embedding_2 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:112 in forward, code: embeddings = self.LayerNorm(embeddings)
        var_mean = torch.ops.aten.var_mean.correction(add_1, [2], correction = 0, keepdim = True)
        getitem: "f32[2, 32, 1]" = var_mean[0]
        getitem_1: "f32[2, 32, 1]" = var_mean[1];  var_mean = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:611 in forward, code: embedding_output = self.embeddings_project(embedding_output)
        permute: "f32[128, 256]" = self._frozen_param203

        # No stacktrace found for following nodes
        cat_default_23: "f32[768]" = self._frozen_param276
        cat_default_22: "f32[256, 768]" = self._frozen_param277

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:112 in forward, code: embeddings = self.LayerNorm(embeddings)
        sub: "f32[2, 32, 128]" = torch.ops.aten.sub.Tensor(add_1, getitem_1);  add_1 = getitem_1 = None
        add_2: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem, 1e-12);  getitem = None
        rsqrt: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_2);  add_2 = None
        mul: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = rsqrt = None
        mul_1: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(mul, arg3_1);  mul = arg3_1 = None
        add_3: "f32[2, 32, 128]" = torch.ops.aten.add.Tensor(mul_1, arg4_1);  mul_1 = arg4_1 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:611 in forward, code: embedding_output = self.embeddings_project(embedding_output)
        view: "f32[64, 128]" = torch.ops.aten.reshape.default(add_3, [64, 128]);  add_3 = None
        addmm: "f32[64, 256]" = torch.ops.aten.addmm.default(arg6_1, view, permute);  arg6_1 = view = permute = None
        view_1: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(addmm, [2, 32, 256]);  addmm = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:184 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_2: "f32[64, 256]" = torch.ops.aten.reshape.default(view_1, [64, 256])

        # No stacktrace found for following nodes
        addmm_default_11: "f32[64, 768]" = torch.ops.aten.addmm.default(cat_default_23, view_2, cat_default_22);  cat_default_23 = view_2 = cat_default_22 = None
        split_with_sizes_default_11 = torch.ops.aten.split_with_sizes.default(addmm_default_11, [256, 256, 256], 1);  addmm_default_11 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:186 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_131: "f32[64, 256]" = split_with_sizes_default_11[0]

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:184 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_132: "f32[64, 256]" = split_with_sizes_default_11[1]

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:185 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_133: "f32[64, 256]" = split_with_sizes_default_11[2];  split_with_sizes_default_11 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:184 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_3: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(getitem_132, [2, 32, 256]);  getitem_132 = None
        view_4: "f32[2, 32, 4, 64]" = torch.ops.aten.reshape.default(view_3, [2, 32, -1, 64]);  view_3 = None
        permute_2: "f32[2, 4, 32, 64]" = torch.ops.aten.permute.default(view_4, [0, 2, 1, 3]);  view_4 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:185 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_6: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(getitem_133, [2, 32, 256]);  getitem_133 = None
        view_7: "f32[2, 32, 4, 64]" = torch.ops.aten.reshape.default(view_6, [2, 32, -1, 64]);  view_6 = None
        permute_4: "f32[2, 4, 32, 64]" = torch.ops.aten.permute.default(view_7, [0, 2, 1, 3]);  view_7 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:186 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_9: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(getitem_131, [2, 32, 256]);  getitem_131 = None
        view_10: "f32[2, 32, 4, 64]" = torch.ops.aten.reshape.default(view_9, [2, 32, -1, 64]);  view_9 = None
        permute_6: "f32[2, 4, 32, 64]" = torch.ops.aten.permute.default(view_10, [0, 2, 1, 3]);  view_10 = None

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
        _scaled_dot_product_efficient_attention = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_2, permute_4, permute_6, expand_3, False, scale = 0.125);  permute_2 = permute_4 = permute_6 = None
        getitem_2: "f32[2, 4, 32, 64]" = _scaled_dot_product_efficient_attention[0];  _scaled_dot_product_efficient_attention = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:300 in forward, code: hidden_states = self.dense(hidden_states)
        permute_8: "f32[256, 256]" = self._frozen_param207

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_7: "f32[2, 32, 4, 64]" = torch.ops.aten.permute.default(getitem_2, [0, 2, 1, 3]);  getitem_2 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:211 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_12: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(permute_7, [2, 32, -1]);  permute_7 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:300 in forward, code: hidden_states = self.dense(hidden_states)
        view_13: "f32[64, 256]" = torch.ops.aten.reshape.default(view_12, [64, 256]);  view_12 = None
        mm_default_35: "f32[64, 256]" = torch.ops.aten.mm.default(view_13, permute_8);  view_13 = permute_8 = None
        add_tensor_35: "f32[64, 256]" = torch.ops.aten.add.Tensor(arg14_1, mm_default_35);  arg14_1 = mm_default_35 = None
        view_14: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(add_tensor_35, [2, 32, 256]);  add_tensor_35 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:302 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_6: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(view_14, view_1);  view_14 = view_1 = None
        var_mean_1 = torch.ops.aten.var_mean.correction(add_6, [2], correction = 0, keepdim = True)
        getitem_6: "f32[2, 32, 1]" = var_mean_1[0]
        getitem_7: "f32[2, 32, 1]" = var_mean_1[1];  var_mean_1 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:348 in forward, code: hidden_states = self.dense(hidden_states)
        permute_9: "f32[256, 1024]" = self._frozen_param208

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:362 in forward, code: hidden_states = self.dense(hidden_states)
        permute_10: "f32[1024, 256]" = self._frozen_param209

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:302 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_1: "f32[2, 32, 256]" = torch.ops.aten.sub.Tensor(add_6, getitem_7);  add_6 = getitem_7 = None
        add_7: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_6, 1e-12);  getitem_6 = None
        rsqrt_1: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_7);  add_7 = None
        mul_2: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(sub_1, rsqrt_1);  sub_1 = rsqrt_1 = None
        mul_3: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(mul_2, arg15_1);  mul_2 = arg15_1 = None
        add_8: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(mul_3, arg16_1);  mul_3 = arg16_1 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:348 in forward, code: hidden_states = self.dense(hidden_states)
        view_15: "f32[64, 256]" = torch.ops.aten.reshape.default(add_8, [64, 256])
        mm_default_34: "f32[64, 1024]" = torch.ops.aten.mm.default(view_15, permute_9);  view_15 = permute_9 = None
        add_tensor_34: "f32[64, 1024]" = torch.ops.aten.add.Tensor(arg18_1, mm_default_34);  arg18_1 = mm_default_34 = None
        view_16: "f32[2, 32, 1024]" = torch.ops.aten.reshape.default(add_tensor_34, [2, 32, 1024]);  add_tensor_34 = None

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_4: "f32[2, 32, 1024]" = torch.ops.aten.mul.Tensor(view_16, 0.5)
        mul_5: "f32[2, 32, 1024]" = torch.ops.aten.mul.Tensor(view_16, 0.7071067811865476);  view_16 = None
        erf: "f32[2, 32, 1024]" = torch.ops.aten.erf.default(mul_5);  mul_5 = None
        add_9: "f32[2, 32, 1024]" = torch.ops.aten.add.Tensor(erf, 1);  erf = None
        mul_6: "f32[2, 32, 1024]" = torch.ops.aten.mul.Tensor(mul_4, add_9);  mul_4 = add_9 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:362 in forward, code: hidden_states = self.dense(hidden_states)
        view_17: "f32[64, 1024]" = torch.ops.aten.reshape.default(mul_6, [64, 1024]);  mul_6 = None
        mm_default_33: "f32[64, 256]" = torch.ops.aten.mm.default(view_17, permute_10);  view_17 = permute_10 = None
        add_tensor_33: "f32[64, 256]" = torch.ops.aten.add.Tensor(arg20_1, mm_default_33);  arg20_1 = mm_default_33 = None
        view_18: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(add_tensor_33, [2, 32, 256]);  add_tensor_33 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:364 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_10: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(view_18, add_8);  view_18 = add_8 = None
        var_mean_2 = torch.ops.aten.var_mean.correction(add_10, [2], correction = 0, keepdim = True)
        getitem_8: "f32[2, 32, 1]" = var_mean_2[0]
        getitem_9: "f32[2, 32, 1]" = var_mean_2[1];  var_mean_2 = None

        # No stacktrace found for following nodes
        cat_default_21: "f32[768]" = self._frozen_param278
        cat_default_20: "f32[256, 768]" = self._frozen_param279

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:364 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_2: "f32[2, 32, 256]" = torch.ops.aten.sub.Tensor(add_10, getitem_9);  add_10 = getitem_9 = None
        add_11: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_8, 1e-12);  getitem_8 = None
        rsqrt_2: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_11);  add_11 = None
        mul_7: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(sub_2, rsqrt_2);  sub_2 = rsqrt_2 = None
        mul_8: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(mul_7, arg21_1);  mul_7 = arg21_1 = None
        add_12: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(mul_8, arg22_1);  mul_8 = arg22_1 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:184 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_19: "f32[64, 256]" = torch.ops.aten.reshape.default(add_12, [64, 256])

        # No stacktrace found for following nodes
        addmm_default_10: "f32[64, 768]" = torch.ops.aten.addmm.default(cat_default_21, view_19, cat_default_20);  cat_default_21 = view_19 = cat_default_20 = None
        split_with_sizes_default_10 = torch.ops.aten.split_with_sizes.default(addmm_default_10, [256, 256, 256], 1);  addmm_default_10 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:186 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_128: "f32[64, 256]" = split_with_sizes_default_10[0]

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:184 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_129: "f32[64, 256]" = split_with_sizes_default_10[1]

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:185 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_130: "f32[64, 256]" = split_with_sizes_default_10[2];  split_with_sizes_default_10 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:184 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_20: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(getitem_129, [2, 32, 256]);  getitem_129 = None
        view_21: "f32[2, 32, 4, 64]" = torch.ops.aten.reshape.default(view_20, [2, 32, -1, 64]);  view_20 = None
        permute_12: "f32[2, 4, 32, 64]" = torch.ops.aten.permute.default(view_21, [0, 2, 1, 3]);  view_21 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:185 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_23: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(getitem_130, [2, 32, 256]);  getitem_130 = None
        view_24: "f32[2, 32, 4, 64]" = torch.ops.aten.reshape.default(view_23, [2, 32, -1, 64]);  view_23 = None
        permute_14: "f32[2, 4, 32, 64]" = torch.ops.aten.permute.default(view_24, [0, 2, 1, 3]);  view_24 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:186 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_26: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(getitem_128, [2, 32, 256]);  getitem_128 = None
        view_27: "f32[2, 32, 4, 64]" = torch.ops.aten.reshape.default(view_26, [2, 32, -1, 64]);  view_26 = None
        permute_16: "f32[2, 4, 32, 64]" = torch.ops.aten.permute.default(view_27, [0, 2, 1, 3]);  view_27 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_1 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_12, permute_14, permute_16, expand_3, False, scale = 0.125);  permute_12 = permute_14 = permute_16 = None
        getitem_10: "f32[2, 4, 32, 64]" = _scaled_dot_product_efficient_attention_1[0];  _scaled_dot_product_efficient_attention_1 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:300 in forward, code: hidden_states = self.dense(hidden_states)
        permute_18: "f32[256, 256]" = self._frozen_param213

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_17: "f32[2, 32, 4, 64]" = torch.ops.aten.permute.default(getitem_10, [0, 2, 1, 3]);  getitem_10 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:211 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_29: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(permute_17, [2, 32, -1]);  permute_17 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:300 in forward, code: hidden_states = self.dense(hidden_states)
        view_30: "f32[64, 256]" = torch.ops.aten.reshape.default(view_29, [64, 256]);  view_29 = None
        mm_default_32: "f32[64, 256]" = torch.ops.aten.mm.default(view_30, permute_18);  view_30 = permute_18 = None
        add_tensor_32: "f32[64, 256]" = torch.ops.aten.add.Tensor(arg30_1, mm_default_32);  arg30_1 = mm_default_32 = None
        view_31: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(add_tensor_32, [2, 32, 256]);  add_tensor_32 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:302 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_13: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(view_31, add_12);  view_31 = add_12 = None
        var_mean_3 = torch.ops.aten.var_mean.correction(add_13, [2], correction = 0, keepdim = True)
        getitem_14: "f32[2, 32, 1]" = var_mean_3[0]
        getitem_15: "f32[2, 32, 1]" = var_mean_3[1];  var_mean_3 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:348 in forward, code: hidden_states = self.dense(hidden_states)
        permute_19: "f32[256, 1024]" = self._frozen_param214

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:362 in forward, code: hidden_states = self.dense(hidden_states)
        permute_20: "f32[1024, 256]" = self._frozen_param215

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:302 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_3: "f32[2, 32, 256]" = torch.ops.aten.sub.Tensor(add_13, getitem_15);  add_13 = getitem_15 = None
        add_14: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_14, 1e-12);  getitem_14 = None
        rsqrt_3: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_14);  add_14 = None
        mul_9: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(sub_3, rsqrt_3);  sub_3 = rsqrt_3 = None
        mul_10: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(mul_9, arg31_1);  mul_9 = arg31_1 = None
        add_15: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(mul_10, arg32_1);  mul_10 = arg32_1 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:348 in forward, code: hidden_states = self.dense(hidden_states)
        view_32: "f32[64, 256]" = torch.ops.aten.reshape.default(add_15, [64, 256])
        mm_default_31: "f32[64, 1024]" = torch.ops.aten.mm.default(view_32, permute_19);  view_32 = permute_19 = None
        add_tensor_31: "f32[64, 1024]" = torch.ops.aten.add.Tensor(arg34_1, mm_default_31);  arg34_1 = mm_default_31 = None
        view_33: "f32[2, 32, 1024]" = torch.ops.aten.reshape.default(add_tensor_31, [2, 32, 1024]);  add_tensor_31 = None

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_11: "f32[2, 32, 1024]" = torch.ops.aten.mul.Tensor(view_33, 0.5)
        mul_12: "f32[2, 32, 1024]" = torch.ops.aten.mul.Tensor(view_33, 0.7071067811865476);  view_33 = None
        erf_1: "f32[2, 32, 1024]" = torch.ops.aten.erf.default(mul_12);  mul_12 = None
        add_16: "f32[2, 32, 1024]" = torch.ops.aten.add.Tensor(erf_1, 1);  erf_1 = None
        mul_13: "f32[2, 32, 1024]" = torch.ops.aten.mul.Tensor(mul_11, add_16);  mul_11 = add_16 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:362 in forward, code: hidden_states = self.dense(hidden_states)
        view_34: "f32[64, 1024]" = torch.ops.aten.reshape.default(mul_13, [64, 1024]);  mul_13 = None
        mm_default_30: "f32[64, 256]" = torch.ops.aten.mm.default(view_34, permute_20);  view_34 = permute_20 = None
        add_tensor_30: "f32[64, 256]" = torch.ops.aten.add.Tensor(arg36_1, mm_default_30);  arg36_1 = mm_default_30 = None
        view_35: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(add_tensor_30, [2, 32, 256]);  add_tensor_30 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:364 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_17: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(view_35, add_15);  view_35 = add_15 = None
        var_mean_4 = torch.ops.aten.var_mean.correction(add_17, [2], correction = 0, keepdim = True)
        getitem_16: "f32[2, 32, 1]" = var_mean_4[0]
        getitem_17: "f32[2, 32, 1]" = var_mean_4[1];  var_mean_4 = None

        # No stacktrace found for following nodes
        cat_default_19: "f32[768]" = self._frozen_param280
        cat_default_18: "f32[256, 768]" = self._frozen_param281

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:364 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_4: "f32[2, 32, 256]" = torch.ops.aten.sub.Tensor(add_17, getitem_17);  add_17 = getitem_17 = None
        add_18: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_16, 1e-12);  getitem_16 = None
        rsqrt_4: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_18);  add_18 = None
        mul_14: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(sub_4, rsqrt_4);  sub_4 = rsqrt_4 = None
        mul_15: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(mul_14, arg37_1);  mul_14 = arg37_1 = None
        add_19: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(mul_15, arg38_1);  mul_15 = arg38_1 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:184 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_36: "f32[64, 256]" = torch.ops.aten.reshape.default(add_19, [64, 256])

        # No stacktrace found for following nodes
        addmm_default_9: "f32[64, 768]" = torch.ops.aten.addmm.default(cat_default_19, view_36, cat_default_18);  cat_default_19 = view_36 = cat_default_18 = None
        split_with_sizes_default_9 = torch.ops.aten.split_with_sizes.default(addmm_default_9, [256, 256, 256], 1);  addmm_default_9 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:186 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_125: "f32[64, 256]" = split_with_sizes_default_9[0]

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:184 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_126: "f32[64, 256]" = split_with_sizes_default_9[1]

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:185 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_127: "f32[64, 256]" = split_with_sizes_default_9[2];  split_with_sizes_default_9 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:184 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_37: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(getitem_126, [2, 32, 256]);  getitem_126 = None
        view_38: "f32[2, 32, 4, 64]" = torch.ops.aten.reshape.default(view_37, [2, 32, -1, 64]);  view_37 = None
        permute_22: "f32[2, 4, 32, 64]" = torch.ops.aten.permute.default(view_38, [0, 2, 1, 3]);  view_38 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:185 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_40: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(getitem_127, [2, 32, 256]);  getitem_127 = None
        view_41: "f32[2, 32, 4, 64]" = torch.ops.aten.reshape.default(view_40, [2, 32, -1, 64]);  view_40 = None
        permute_24: "f32[2, 4, 32, 64]" = torch.ops.aten.permute.default(view_41, [0, 2, 1, 3]);  view_41 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:186 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_43: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(getitem_125, [2, 32, 256]);  getitem_125 = None
        view_44: "f32[2, 32, 4, 64]" = torch.ops.aten.reshape.default(view_43, [2, 32, -1, 64]);  view_43 = None
        permute_26: "f32[2, 4, 32, 64]" = torch.ops.aten.permute.default(view_44, [0, 2, 1, 3]);  view_44 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_2 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_22, permute_24, permute_26, expand_3, False, scale = 0.125);  permute_22 = permute_24 = permute_26 = None
        getitem_18: "f32[2, 4, 32, 64]" = _scaled_dot_product_efficient_attention_2[0];  _scaled_dot_product_efficient_attention_2 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:300 in forward, code: hidden_states = self.dense(hidden_states)
        permute_28: "f32[256, 256]" = self._frozen_param219

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_27: "f32[2, 32, 4, 64]" = torch.ops.aten.permute.default(getitem_18, [0, 2, 1, 3]);  getitem_18 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:211 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_46: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(permute_27, [2, 32, -1]);  permute_27 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:300 in forward, code: hidden_states = self.dense(hidden_states)
        view_47: "f32[64, 256]" = torch.ops.aten.reshape.default(view_46, [64, 256]);  view_46 = None
        mm_default_29: "f32[64, 256]" = torch.ops.aten.mm.default(view_47, permute_28);  view_47 = permute_28 = None
        add_tensor_29: "f32[64, 256]" = torch.ops.aten.add.Tensor(arg46_1, mm_default_29);  arg46_1 = mm_default_29 = None
        view_48: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(add_tensor_29, [2, 32, 256]);  add_tensor_29 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:302 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_20: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(view_48, add_19);  view_48 = add_19 = None
        var_mean_5 = torch.ops.aten.var_mean.correction(add_20, [2], correction = 0, keepdim = True)
        getitem_22: "f32[2, 32, 1]" = var_mean_5[0]
        getitem_23: "f32[2, 32, 1]" = var_mean_5[1];  var_mean_5 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:348 in forward, code: hidden_states = self.dense(hidden_states)
        permute_29: "f32[256, 1024]" = self._frozen_param220

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:362 in forward, code: hidden_states = self.dense(hidden_states)
        permute_30: "f32[1024, 256]" = self._frozen_param221

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:302 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_5: "f32[2, 32, 256]" = torch.ops.aten.sub.Tensor(add_20, getitem_23);  add_20 = getitem_23 = None
        add_21: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_22, 1e-12);  getitem_22 = None
        rsqrt_5: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_21);  add_21 = None
        mul_16: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(sub_5, rsqrt_5);  sub_5 = rsqrt_5 = None
        mul_17: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(mul_16, arg47_1);  mul_16 = arg47_1 = None
        add_22: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(mul_17, arg48_1);  mul_17 = arg48_1 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:348 in forward, code: hidden_states = self.dense(hidden_states)
        view_49: "f32[64, 256]" = torch.ops.aten.reshape.default(add_22, [64, 256])
        mm_default_28: "f32[64, 1024]" = torch.ops.aten.mm.default(view_49, permute_29);  view_49 = permute_29 = None
        add_tensor_28: "f32[64, 1024]" = torch.ops.aten.add.Tensor(arg50_1, mm_default_28);  arg50_1 = mm_default_28 = None
        view_50: "f32[2, 32, 1024]" = torch.ops.aten.reshape.default(add_tensor_28, [2, 32, 1024]);  add_tensor_28 = None

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_18: "f32[2, 32, 1024]" = torch.ops.aten.mul.Tensor(view_50, 0.5)
        mul_19: "f32[2, 32, 1024]" = torch.ops.aten.mul.Tensor(view_50, 0.7071067811865476);  view_50 = None
        erf_2: "f32[2, 32, 1024]" = torch.ops.aten.erf.default(mul_19);  mul_19 = None
        add_23: "f32[2, 32, 1024]" = torch.ops.aten.add.Tensor(erf_2, 1);  erf_2 = None
        mul_20: "f32[2, 32, 1024]" = torch.ops.aten.mul.Tensor(mul_18, add_23);  mul_18 = add_23 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:362 in forward, code: hidden_states = self.dense(hidden_states)
        view_51: "f32[64, 1024]" = torch.ops.aten.reshape.default(mul_20, [64, 1024]);  mul_20 = None
        mm_default_27: "f32[64, 256]" = torch.ops.aten.mm.default(view_51, permute_30);  view_51 = permute_30 = None
        add_tensor_27: "f32[64, 256]" = torch.ops.aten.add.Tensor(arg52_1, mm_default_27);  arg52_1 = mm_default_27 = None
        view_52: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(add_tensor_27, [2, 32, 256]);  add_tensor_27 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:364 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_24: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(view_52, add_22);  view_52 = add_22 = None
        var_mean_6 = torch.ops.aten.var_mean.correction(add_24, [2], correction = 0, keepdim = True)
        getitem_24: "f32[2, 32, 1]" = var_mean_6[0]
        getitem_25: "f32[2, 32, 1]" = var_mean_6[1];  var_mean_6 = None

        # No stacktrace found for following nodes
        cat_default_17: "f32[768]" = self._frozen_param282
        cat_default_16: "f32[256, 768]" = self._frozen_param283

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:364 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_6: "f32[2, 32, 256]" = torch.ops.aten.sub.Tensor(add_24, getitem_25);  add_24 = getitem_25 = None
        add_25: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_24, 1e-12);  getitem_24 = None
        rsqrt_6: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_25);  add_25 = None
        mul_21: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(sub_6, rsqrt_6);  sub_6 = rsqrt_6 = None
        mul_22: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(mul_21, arg53_1);  mul_21 = arg53_1 = None
        add_26: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(mul_22, arg54_1);  mul_22 = arg54_1 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:184 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_53: "f32[64, 256]" = torch.ops.aten.reshape.default(add_26, [64, 256])

        # No stacktrace found for following nodes
        addmm_default_8: "f32[64, 768]" = torch.ops.aten.addmm.default(cat_default_17, view_53, cat_default_16);  cat_default_17 = view_53 = cat_default_16 = None
        split_with_sizes_default_8 = torch.ops.aten.split_with_sizes.default(addmm_default_8, [256, 256, 256], 1);  addmm_default_8 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:186 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_122: "f32[64, 256]" = split_with_sizes_default_8[0]

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:184 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_123: "f32[64, 256]" = split_with_sizes_default_8[1]

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:185 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_124: "f32[64, 256]" = split_with_sizes_default_8[2];  split_with_sizes_default_8 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:184 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_54: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(getitem_123, [2, 32, 256]);  getitem_123 = None
        view_55: "f32[2, 32, 4, 64]" = torch.ops.aten.reshape.default(view_54, [2, 32, -1, 64]);  view_54 = None
        permute_32: "f32[2, 4, 32, 64]" = torch.ops.aten.permute.default(view_55, [0, 2, 1, 3]);  view_55 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:185 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_57: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(getitem_124, [2, 32, 256]);  getitem_124 = None
        view_58: "f32[2, 32, 4, 64]" = torch.ops.aten.reshape.default(view_57, [2, 32, -1, 64]);  view_57 = None
        permute_34: "f32[2, 4, 32, 64]" = torch.ops.aten.permute.default(view_58, [0, 2, 1, 3]);  view_58 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:186 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_60: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(getitem_122, [2, 32, 256]);  getitem_122 = None
        view_61: "f32[2, 32, 4, 64]" = torch.ops.aten.reshape.default(view_60, [2, 32, -1, 64]);  view_60 = None
        permute_36: "f32[2, 4, 32, 64]" = torch.ops.aten.permute.default(view_61, [0, 2, 1, 3]);  view_61 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_3 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_32, permute_34, permute_36, expand_3, False, scale = 0.125);  permute_32 = permute_34 = permute_36 = None
        getitem_26: "f32[2, 4, 32, 64]" = _scaled_dot_product_efficient_attention_3[0];  _scaled_dot_product_efficient_attention_3 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:300 in forward, code: hidden_states = self.dense(hidden_states)
        permute_38: "f32[256, 256]" = self._frozen_param225

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_37: "f32[2, 32, 4, 64]" = torch.ops.aten.permute.default(getitem_26, [0, 2, 1, 3]);  getitem_26 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:211 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_63: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(permute_37, [2, 32, -1]);  permute_37 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:300 in forward, code: hidden_states = self.dense(hidden_states)
        view_64: "f32[64, 256]" = torch.ops.aten.reshape.default(view_63, [64, 256]);  view_63 = None
        mm_default_26: "f32[64, 256]" = torch.ops.aten.mm.default(view_64, permute_38);  view_64 = permute_38 = None
        add_tensor_26: "f32[64, 256]" = torch.ops.aten.add.Tensor(arg62_1, mm_default_26);  arg62_1 = mm_default_26 = None
        view_65: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(add_tensor_26, [2, 32, 256]);  add_tensor_26 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:302 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_27: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(view_65, add_26);  view_65 = add_26 = None
        var_mean_7 = torch.ops.aten.var_mean.correction(add_27, [2], correction = 0, keepdim = True)
        getitem_30: "f32[2, 32, 1]" = var_mean_7[0]
        getitem_31: "f32[2, 32, 1]" = var_mean_7[1];  var_mean_7 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:348 in forward, code: hidden_states = self.dense(hidden_states)
        permute_39: "f32[256, 1024]" = self._frozen_param226

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:362 in forward, code: hidden_states = self.dense(hidden_states)
        permute_40: "f32[1024, 256]" = self._frozen_param227

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:302 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_7: "f32[2, 32, 256]" = torch.ops.aten.sub.Tensor(add_27, getitem_31);  add_27 = getitem_31 = None
        add_28: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_30, 1e-12);  getitem_30 = None
        rsqrt_7: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_28);  add_28 = None
        mul_23: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(sub_7, rsqrt_7);  sub_7 = rsqrt_7 = None
        mul_24: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(mul_23, arg63_1);  mul_23 = arg63_1 = None
        add_29: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(mul_24, arg64_1);  mul_24 = arg64_1 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:348 in forward, code: hidden_states = self.dense(hidden_states)
        view_66: "f32[64, 256]" = torch.ops.aten.reshape.default(add_29, [64, 256])
        mm_default_25: "f32[64, 1024]" = torch.ops.aten.mm.default(view_66, permute_39);  view_66 = permute_39 = None
        add_tensor_25: "f32[64, 1024]" = torch.ops.aten.add.Tensor(arg66_1, mm_default_25);  arg66_1 = mm_default_25 = None
        view_67: "f32[2, 32, 1024]" = torch.ops.aten.reshape.default(add_tensor_25, [2, 32, 1024]);  add_tensor_25 = None

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_25: "f32[2, 32, 1024]" = torch.ops.aten.mul.Tensor(view_67, 0.5)
        mul_26: "f32[2, 32, 1024]" = torch.ops.aten.mul.Tensor(view_67, 0.7071067811865476);  view_67 = None
        erf_3: "f32[2, 32, 1024]" = torch.ops.aten.erf.default(mul_26);  mul_26 = None
        add_30: "f32[2, 32, 1024]" = torch.ops.aten.add.Tensor(erf_3, 1);  erf_3 = None
        mul_27: "f32[2, 32, 1024]" = torch.ops.aten.mul.Tensor(mul_25, add_30);  mul_25 = add_30 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:362 in forward, code: hidden_states = self.dense(hidden_states)
        view_68: "f32[64, 1024]" = torch.ops.aten.reshape.default(mul_27, [64, 1024]);  mul_27 = None
        mm_default_24: "f32[64, 256]" = torch.ops.aten.mm.default(view_68, permute_40);  view_68 = permute_40 = None
        add_tensor_24: "f32[64, 256]" = torch.ops.aten.add.Tensor(arg68_1, mm_default_24);  arg68_1 = mm_default_24 = None
        view_69: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(add_tensor_24, [2, 32, 256]);  add_tensor_24 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:364 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_31: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(view_69, add_29);  view_69 = add_29 = None
        var_mean_8 = torch.ops.aten.var_mean.correction(add_31, [2], correction = 0, keepdim = True)
        getitem_32: "f32[2, 32, 1]" = var_mean_8[0]
        getitem_33: "f32[2, 32, 1]" = var_mean_8[1];  var_mean_8 = None

        # No stacktrace found for following nodes
        cat_default_15: "f32[768]" = self._frozen_param284
        cat_default_14: "f32[256, 768]" = self._frozen_param285

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:364 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_8: "f32[2, 32, 256]" = torch.ops.aten.sub.Tensor(add_31, getitem_33);  add_31 = getitem_33 = None
        add_32: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_32, 1e-12);  getitem_32 = None
        rsqrt_8: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_32);  add_32 = None
        mul_28: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(sub_8, rsqrt_8);  sub_8 = rsqrt_8 = None
        mul_29: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(mul_28, arg69_1);  mul_28 = arg69_1 = None
        add_33: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(mul_29, arg70_1);  mul_29 = arg70_1 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:184 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_70: "f32[64, 256]" = torch.ops.aten.reshape.default(add_33, [64, 256])

        # No stacktrace found for following nodes
        addmm_default_7: "f32[64, 768]" = torch.ops.aten.addmm.default(cat_default_15, view_70, cat_default_14);  cat_default_15 = view_70 = cat_default_14 = None
        split_with_sizes_default_7 = torch.ops.aten.split_with_sizes.default(addmm_default_7, [256, 256, 256], 1);  addmm_default_7 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:186 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_119: "f32[64, 256]" = split_with_sizes_default_7[0]

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:184 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_120: "f32[64, 256]" = split_with_sizes_default_7[1]

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:185 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_121: "f32[64, 256]" = split_with_sizes_default_7[2];  split_with_sizes_default_7 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:184 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_71: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(getitem_120, [2, 32, 256]);  getitem_120 = None
        view_72: "f32[2, 32, 4, 64]" = torch.ops.aten.reshape.default(view_71, [2, 32, -1, 64]);  view_71 = None
        permute_42: "f32[2, 4, 32, 64]" = torch.ops.aten.permute.default(view_72, [0, 2, 1, 3]);  view_72 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:185 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_74: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(getitem_121, [2, 32, 256]);  getitem_121 = None
        view_75: "f32[2, 32, 4, 64]" = torch.ops.aten.reshape.default(view_74, [2, 32, -1, 64]);  view_74 = None
        permute_44: "f32[2, 4, 32, 64]" = torch.ops.aten.permute.default(view_75, [0, 2, 1, 3]);  view_75 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:186 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_77: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(getitem_119, [2, 32, 256]);  getitem_119 = None
        view_78: "f32[2, 32, 4, 64]" = torch.ops.aten.reshape.default(view_77, [2, 32, -1, 64]);  view_77 = None
        permute_46: "f32[2, 4, 32, 64]" = torch.ops.aten.permute.default(view_78, [0, 2, 1, 3]);  view_78 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_4 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_42, permute_44, permute_46, expand_3, False, scale = 0.125);  permute_42 = permute_44 = permute_46 = None
        getitem_34: "f32[2, 4, 32, 64]" = _scaled_dot_product_efficient_attention_4[0];  _scaled_dot_product_efficient_attention_4 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:300 in forward, code: hidden_states = self.dense(hidden_states)
        permute_48: "f32[256, 256]" = self._frozen_param231

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_47: "f32[2, 32, 4, 64]" = torch.ops.aten.permute.default(getitem_34, [0, 2, 1, 3]);  getitem_34 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:211 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_80: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(permute_47, [2, 32, -1]);  permute_47 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:300 in forward, code: hidden_states = self.dense(hidden_states)
        view_81: "f32[64, 256]" = torch.ops.aten.reshape.default(view_80, [64, 256]);  view_80 = None
        mm_default_23: "f32[64, 256]" = torch.ops.aten.mm.default(view_81, permute_48);  view_81 = permute_48 = None
        add_tensor_23: "f32[64, 256]" = torch.ops.aten.add.Tensor(arg78_1, mm_default_23);  arg78_1 = mm_default_23 = None
        view_82: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(add_tensor_23, [2, 32, 256]);  add_tensor_23 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:302 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_34: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(view_82, add_33);  view_82 = add_33 = None
        var_mean_9 = torch.ops.aten.var_mean.correction(add_34, [2], correction = 0, keepdim = True)
        getitem_38: "f32[2, 32, 1]" = var_mean_9[0]
        getitem_39: "f32[2, 32, 1]" = var_mean_9[1];  var_mean_9 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:348 in forward, code: hidden_states = self.dense(hidden_states)
        permute_49: "f32[256, 1024]" = self._frozen_param232

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:362 in forward, code: hidden_states = self.dense(hidden_states)
        permute_50: "f32[1024, 256]" = self._frozen_param233

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:302 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_9: "f32[2, 32, 256]" = torch.ops.aten.sub.Tensor(add_34, getitem_39);  add_34 = getitem_39 = None
        add_35: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_38, 1e-12);  getitem_38 = None
        rsqrt_9: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_35);  add_35 = None
        mul_30: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(sub_9, rsqrt_9);  sub_9 = rsqrt_9 = None
        mul_31: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(mul_30, arg79_1);  mul_30 = arg79_1 = None
        add_36: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(mul_31, arg80_1);  mul_31 = arg80_1 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:348 in forward, code: hidden_states = self.dense(hidden_states)
        view_83: "f32[64, 256]" = torch.ops.aten.reshape.default(add_36, [64, 256])
        mm_default_22: "f32[64, 1024]" = torch.ops.aten.mm.default(view_83, permute_49);  view_83 = permute_49 = None
        add_tensor_22: "f32[64, 1024]" = torch.ops.aten.add.Tensor(arg82_1, mm_default_22);  arg82_1 = mm_default_22 = None
        view_84: "f32[2, 32, 1024]" = torch.ops.aten.reshape.default(add_tensor_22, [2, 32, 1024]);  add_tensor_22 = None

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_32: "f32[2, 32, 1024]" = torch.ops.aten.mul.Tensor(view_84, 0.5)
        mul_33: "f32[2, 32, 1024]" = torch.ops.aten.mul.Tensor(view_84, 0.7071067811865476);  view_84 = None
        erf_4: "f32[2, 32, 1024]" = torch.ops.aten.erf.default(mul_33);  mul_33 = None
        add_37: "f32[2, 32, 1024]" = torch.ops.aten.add.Tensor(erf_4, 1);  erf_4 = None
        mul_34: "f32[2, 32, 1024]" = torch.ops.aten.mul.Tensor(mul_32, add_37);  mul_32 = add_37 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:362 in forward, code: hidden_states = self.dense(hidden_states)
        view_85: "f32[64, 1024]" = torch.ops.aten.reshape.default(mul_34, [64, 1024]);  mul_34 = None
        mm_default_21: "f32[64, 256]" = torch.ops.aten.mm.default(view_85, permute_50);  view_85 = permute_50 = None
        add_tensor_21: "f32[64, 256]" = torch.ops.aten.add.Tensor(arg84_1, mm_default_21);  arg84_1 = mm_default_21 = None
        view_86: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(add_tensor_21, [2, 32, 256]);  add_tensor_21 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:364 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_38: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(view_86, add_36);  view_86 = add_36 = None
        var_mean_10 = torch.ops.aten.var_mean.correction(add_38, [2], correction = 0, keepdim = True)
        getitem_40: "f32[2, 32, 1]" = var_mean_10[0]
        getitem_41: "f32[2, 32, 1]" = var_mean_10[1];  var_mean_10 = None

        # No stacktrace found for following nodes
        cat_default_13: "f32[768]" = self._frozen_param286
        cat_default_12: "f32[256, 768]" = self._frozen_param287

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:364 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_10: "f32[2, 32, 256]" = torch.ops.aten.sub.Tensor(add_38, getitem_41);  add_38 = getitem_41 = None
        add_39: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_40, 1e-12);  getitem_40 = None
        rsqrt_10: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_39);  add_39 = None
        mul_35: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(sub_10, rsqrt_10);  sub_10 = rsqrt_10 = None
        mul_36: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(mul_35, arg85_1);  mul_35 = arg85_1 = None
        add_40: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(mul_36, arg86_1);  mul_36 = arg86_1 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:184 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_87: "f32[64, 256]" = torch.ops.aten.reshape.default(add_40, [64, 256])

        # No stacktrace found for following nodes
        addmm_default_6: "f32[64, 768]" = torch.ops.aten.addmm.default(cat_default_13, view_87, cat_default_12);  cat_default_13 = view_87 = cat_default_12 = None
        split_with_sizes_default_6 = torch.ops.aten.split_with_sizes.default(addmm_default_6, [256, 256, 256], 1);  addmm_default_6 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:186 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_116: "f32[64, 256]" = split_with_sizes_default_6[0]

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:184 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_117: "f32[64, 256]" = split_with_sizes_default_6[1]

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:185 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_118: "f32[64, 256]" = split_with_sizes_default_6[2];  split_with_sizes_default_6 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:184 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_88: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(getitem_117, [2, 32, 256]);  getitem_117 = None
        view_89: "f32[2, 32, 4, 64]" = torch.ops.aten.reshape.default(view_88, [2, 32, -1, 64]);  view_88 = None
        permute_52: "f32[2, 4, 32, 64]" = torch.ops.aten.permute.default(view_89, [0, 2, 1, 3]);  view_89 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:185 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_91: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(getitem_118, [2, 32, 256]);  getitem_118 = None
        view_92: "f32[2, 32, 4, 64]" = torch.ops.aten.reshape.default(view_91, [2, 32, -1, 64]);  view_91 = None
        permute_54: "f32[2, 4, 32, 64]" = torch.ops.aten.permute.default(view_92, [0, 2, 1, 3]);  view_92 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:186 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_94: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(getitem_116, [2, 32, 256]);  getitem_116 = None
        view_95: "f32[2, 32, 4, 64]" = torch.ops.aten.reshape.default(view_94, [2, 32, -1, 64]);  view_94 = None
        permute_56: "f32[2, 4, 32, 64]" = torch.ops.aten.permute.default(view_95, [0, 2, 1, 3]);  view_95 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_5 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_52, permute_54, permute_56, expand_3, False, scale = 0.125);  permute_52 = permute_54 = permute_56 = None
        getitem_42: "f32[2, 4, 32, 64]" = _scaled_dot_product_efficient_attention_5[0];  _scaled_dot_product_efficient_attention_5 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:300 in forward, code: hidden_states = self.dense(hidden_states)
        permute_58: "f32[256, 256]" = self._frozen_param237

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_57: "f32[2, 32, 4, 64]" = torch.ops.aten.permute.default(getitem_42, [0, 2, 1, 3]);  getitem_42 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:211 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_97: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(permute_57, [2, 32, -1]);  permute_57 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:300 in forward, code: hidden_states = self.dense(hidden_states)
        view_98: "f32[64, 256]" = torch.ops.aten.reshape.default(view_97, [64, 256]);  view_97 = None
        mm_default_20: "f32[64, 256]" = torch.ops.aten.mm.default(view_98, permute_58);  view_98 = permute_58 = None
        add_tensor_20: "f32[64, 256]" = torch.ops.aten.add.Tensor(arg94_1, mm_default_20);  arg94_1 = mm_default_20 = None
        view_99: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(add_tensor_20, [2, 32, 256]);  add_tensor_20 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:302 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_41: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(view_99, add_40);  view_99 = add_40 = None
        var_mean_11 = torch.ops.aten.var_mean.correction(add_41, [2], correction = 0, keepdim = True)
        getitem_46: "f32[2, 32, 1]" = var_mean_11[0]
        getitem_47: "f32[2, 32, 1]" = var_mean_11[1];  var_mean_11 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:348 in forward, code: hidden_states = self.dense(hidden_states)
        permute_59: "f32[256, 1024]" = self._frozen_param238

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:362 in forward, code: hidden_states = self.dense(hidden_states)
        permute_60: "f32[1024, 256]" = self._frozen_param239

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:302 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_11: "f32[2, 32, 256]" = torch.ops.aten.sub.Tensor(add_41, getitem_47);  add_41 = getitem_47 = None
        add_42: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_46, 1e-12);  getitem_46 = None
        rsqrt_11: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_42);  add_42 = None
        mul_37: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(sub_11, rsqrt_11);  sub_11 = rsqrt_11 = None
        mul_38: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(mul_37, arg95_1);  mul_37 = arg95_1 = None
        add_43: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(mul_38, arg96_1);  mul_38 = arg96_1 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:348 in forward, code: hidden_states = self.dense(hidden_states)
        view_100: "f32[64, 256]" = torch.ops.aten.reshape.default(add_43, [64, 256])
        mm_default_19: "f32[64, 1024]" = torch.ops.aten.mm.default(view_100, permute_59);  view_100 = permute_59 = None
        add_tensor_19: "f32[64, 1024]" = torch.ops.aten.add.Tensor(arg98_1, mm_default_19);  arg98_1 = mm_default_19 = None
        view_101: "f32[2, 32, 1024]" = torch.ops.aten.reshape.default(add_tensor_19, [2, 32, 1024]);  add_tensor_19 = None

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_39: "f32[2, 32, 1024]" = torch.ops.aten.mul.Tensor(view_101, 0.5)
        mul_40: "f32[2, 32, 1024]" = torch.ops.aten.mul.Tensor(view_101, 0.7071067811865476);  view_101 = None
        erf_5: "f32[2, 32, 1024]" = torch.ops.aten.erf.default(mul_40);  mul_40 = None
        add_44: "f32[2, 32, 1024]" = torch.ops.aten.add.Tensor(erf_5, 1);  erf_5 = None
        mul_41: "f32[2, 32, 1024]" = torch.ops.aten.mul.Tensor(mul_39, add_44);  mul_39 = add_44 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:362 in forward, code: hidden_states = self.dense(hidden_states)
        view_102: "f32[64, 1024]" = torch.ops.aten.reshape.default(mul_41, [64, 1024]);  mul_41 = None
        mm_default_18: "f32[64, 256]" = torch.ops.aten.mm.default(view_102, permute_60);  view_102 = permute_60 = None
        add_tensor_18: "f32[64, 256]" = torch.ops.aten.add.Tensor(arg100_1, mm_default_18);  arg100_1 = mm_default_18 = None
        view_103: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(add_tensor_18, [2, 32, 256]);  add_tensor_18 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:364 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_45: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(view_103, add_43);  view_103 = add_43 = None
        var_mean_12 = torch.ops.aten.var_mean.correction(add_45, [2], correction = 0, keepdim = True)
        getitem_48: "f32[2, 32, 1]" = var_mean_12[0]
        getitem_49: "f32[2, 32, 1]" = var_mean_12[1];  var_mean_12 = None

        # No stacktrace found for following nodes
        cat_default_11: "f32[768]" = self._frozen_param288
        cat_default_10: "f32[256, 768]" = self._frozen_param289

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:364 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_12: "f32[2, 32, 256]" = torch.ops.aten.sub.Tensor(add_45, getitem_49);  add_45 = getitem_49 = None
        add_46: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_48, 1e-12);  getitem_48 = None
        rsqrt_12: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_46);  add_46 = None
        mul_42: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(sub_12, rsqrt_12);  sub_12 = rsqrt_12 = None
        mul_43: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(mul_42, arg101_1);  mul_42 = arg101_1 = None
        add_47: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(mul_43, arg102_1);  mul_43 = arg102_1 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:184 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_104: "f32[64, 256]" = torch.ops.aten.reshape.default(add_47, [64, 256])

        # No stacktrace found for following nodes
        addmm_default_5: "f32[64, 768]" = torch.ops.aten.addmm.default(cat_default_11, view_104, cat_default_10);  cat_default_11 = view_104 = cat_default_10 = None
        split_with_sizes_default_5 = torch.ops.aten.split_with_sizes.default(addmm_default_5, [256, 256, 256], 1);  addmm_default_5 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:186 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_113: "f32[64, 256]" = split_with_sizes_default_5[0]

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:184 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_114: "f32[64, 256]" = split_with_sizes_default_5[1]

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:185 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_115: "f32[64, 256]" = split_with_sizes_default_5[2];  split_with_sizes_default_5 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:184 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_105: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(getitem_114, [2, 32, 256]);  getitem_114 = None
        view_106: "f32[2, 32, 4, 64]" = torch.ops.aten.reshape.default(view_105, [2, 32, -1, 64]);  view_105 = None
        permute_62: "f32[2, 4, 32, 64]" = torch.ops.aten.permute.default(view_106, [0, 2, 1, 3]);  view_106 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:185 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_108: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(getitem_115, [2, 32, 256]);  getitem_115 = None
        view_109: "f32[2, 32, 4, 64]" = torch.ops.aten.reshape.default(view_108, [2, 32, -1, 64]);  view_108 = None
        permute_64: "f32[2, 4, 32, 64]" = torch.ops.aten.permute.default(view_109, [0, 2, 1, 3]);  view_109 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:186 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_111: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(getitem_113, [2, 32, 256]);  getitem_113 = None
        view_112: "f32[2, 32, 4, 64]" = torch.ops.aten.reshape.default(view_111, [2, 32, -1, 64]);  view_111 = None
        permute_66: "f32[2, 4, 32, 64]" = torch.ops.aten.permute.default(view_112, [0, 2, 1, 3]);  view_112 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_6 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_62, permute_64, permute_66, expand_3, False, scale = 0.125);  permute_62 = permute_64 = permute_66 = None
        getitem_50: "f32[2, 4, 32, 64]" = _scaled_dot_product_efficient_attention_6[0];  _scaled_dot_product_efficient_attention_6 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:300 in forward, code: hidden_states = self.dense(hidden_states)
        permute_68: "f32[256, 256]" = self._frozen_param243

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_67: "f32[2, 32, 4, 64]" = torch.ops.aten.permute.default(getitem_50, [0, 2, 1, 3]);  getitem_50 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:211 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_114: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(permute_67, [2, 32, -1]);  permute_67 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:300 in forward, code: hidden_states = self.dense(hidden_states)
        view_115: "f32[64, 256]" = torch.ops.aten.reshape.default(view_114, [64, 256]);  view_114 = None
        mm_default_17: "f32[64, 256]" = torch.ops.aten.mm.default(view_115, permute_68);  view_115 = permute_68 = None
        add_tensor_17: "f32[64, 256]" = torch.ops.aten.add.Tensor(arg110_1, mm_default_17);  arg110_1 = mm_default_17 = None
        view_116: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(add_tensor_17, [2, 32, 256]);  add_tensor_17 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:302 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_48: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(view_116, add_47);  view_116 = add_47 = None
        var_mean_13 = torch.ops.aten.var_mean.correction(add_48, [2], correction = 0, keepdim = True)
        getitem_54: "f32[2, 32, 1]" = var_mean_13[0]
        getitem_55: "f32[2, 32, 1]" = var_mean_13[1];  var_mean_13 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:348 in forward, code: hidden_states = self.dense(hidden_states)
        permute_69: "f32[256, 1024]" = self._frozen_param244

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:362 in forward, code: hidden_states = self.dense(hidden_states)
        permute_70: "f32[1024, 256]" = self._frozen_param245

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:302 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_13: "f32[2, 32, 256]" = torch.ops.aten.sub.Tensor(add_48, getitem_55);  add_48 = getitem_55 = None
        add_49: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_54, 1e-12);  getitem_54 = None
        rsqrt_13: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_49);  add_49 = None
        mul_44: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(sub_13, rsqrt_13);  sub_13 = rsqrt_13 = None
        mul_45: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(mul_44, arg111_1);  mul_44 = arg111_1 = None
        add_50: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(mul_45, arg112_1);  mul_45 = arg112_1 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:348 in forward, code: hidden_states = self.dense(hidden_states)
        view_117: "f32[64, 256]" = torch.ops.aten.reshape.default(add_50, [64, 256])
        mm_default_16: "f32[64, 1024]" = torch.ops.aten.mm.default(view_117, permute_69);  view_117 = permute_69 = None
        add_tensor_16: "f32[64, 1024]" = torch.ops.aten.add.Tensor(arg114_1, mm_default_16);  arg114_1 = mm_default_16 = None
        view_118: "f32[2, 32, 1024]" = torch.ops.aten.reshape.default(add_tensor_16, [2, 32, 1024]);  add_tensor_16 = None

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_46: "f32[2, 32, 1024]" = torch.ops.aten.mul.Tensor(view_118, 0.5)
        mul_47: "f32[2, 32, 1024]" = torch.ops.aten.mul.Tensor(view_118, 0.7071067811865476);  view_118 = None
        erf_6: "f32[2, 32, 1024]" = torch.ops.aten.erf.default(mul_47);  mul_47 = None
        add_51: "f32[2, 32, 1024]" = torch.ops.aten.add.Tensor(erf_6, 1);  erf_6 = None
        mul_48: "f32[2, 32, 1024]" = torch.ops.aten.mul.Tensor(mul_46, add_51);  mul_46 = add_51 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:362 in forward, code: hidden_states = self.dense(hidden_states)
        view_119: "f32[64, 1024]" = torch.ops.aten.reshape.default(mul_48, [64, 1024]);  mul_48 = None
        mm_default_15: "f32[64, 256]" = torch.ops.aten.mm.default(view_119, permute_70);  view_119 = permute_70 = None
        add_tensor_15: "f32[64, 256]" = torch.ops.aten.add.Tensor(arg116_1, mm_default_15);  arg116_1 = mm_default_15 = None
        view_120: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(add_tensor_15, [2, 32, 256]);  add_tensor_15 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:364 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_52: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(view_120, add_50);  view_120 = add_50 = None
        var_mean_14 = torch.ops.aten.var_mean.correction(add_52, [2], correction = 0, keepdim = True)
        getitem_56: "f32[2, 32, 1]" = var_mean_14[0]
        getitem_57: "f32[2, 32, 1]" = var_mean_14[1];  var_mean_14 = None

        # No stacktrace found for following nodes
        cat_default_9: "f32[768]" = self._frozen_param290
        cat_default_8: "f32[256, 768]" = self._frozen_param291

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:364 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_14: "f32[2, 32, 256]" = torch.ops.aten.sub.Tensor(add_52, getitem_57);  add_52 = getitem_57 = None
        add_53: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_56, 1e-12);  getitem_56 = None
        rsqrt_14: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_53);  add_53 = None
        mul_49: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(sub_14, rsqrt_14);  sub_14 = rsqrt_14 = None
        mul_50: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(mul_49, arg117_1);  mul_49 = arg117_1 = None
        add_54: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(mul_50, arg118_1);  mul_50 = arg118_1 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:184 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_121: "f32[64, 256]" = torch.ops.aten.reshape.default(add_54, [64, 256])

        # No stacktrace found for following nodes
        addmm_default_4: "f32[64, 768]" = torch.ops.aten.addmm.default(cat_default_9, view_121, cat_default_8);  cat_default_9 = view_121 = cat_default_8 = None
        split_with_sizes_default_4 = torch.ops.aten.split_with_sizes.default(addmm_default_4, [256, 256, 256], 1);  addmm_default_4 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:186 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_110: "f32[64, 256]" = split_with_sizes_default_4[0]

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:184 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_111: "f32[64, 256]" = split_with_sizes_default_4[1]

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:185 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_112: "f32[64, 256]" = split_with_sizes_default_4[2];  split_with_sizes_default_4 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:184 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_122: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(getitem_111, [2, 32, 256]);  getitem_111 = None
        view_123: "f32[2, 32, 4, 64]" = torch.ops.aten.reshape.default(view_122, [2, 32, -1, 64]);  view_122 = None
        permute_72: "f32[2, 4, 32, 64]" = torch.ops.aten.permute.default(view_123, [0, 2, 1, 3]);  view_123 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:185 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_125: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(getitem_112, [2, 32, 256]);  getitem_112 = None
        view_126: "f32[2, 32, 4, 64]" = torch.ops.aten.reshape.default(view_125, [2, 32, -1, 64]);  view_125 = None
        permute_74: "f32[2, 4, 32, 64]" = torch.ops.aten.permute.default(view_126, [0, 2, 1, 3]);  view_126 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:186 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_128: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(getitem_110, [2, 32, 256]);  getitem_110 = None
        view_129: "f32[2, 32, 4, 64]" = torch.ops.aten.reshape.default(view_128, [2, 32, -1, 64]);  view_128 = None
        permute_76: "f32[2, 4, 32, 64]" = torch.ops.aten.permute.default(view_129, [0, 2, 1, 3]);  view_129 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_7 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_72, permute_74, permute_76, expand_3, False, scale = 0.125);  permute_72 = permute_74 = permute_76 = None
        getitem_58: "f32[2, 4, 32, 64]" = _scaled_dot_product_efficient_attention_7[0];  _scaled_dot_product_efficient_attention_7 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:300 in forward, code: hidden_states = self.dense(hidden_states)
        permute_78: "f32[256, 256]" = self._frozen_param249

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_77: "f32[2, 32, 4, 64]" = torch.ops.aten.permute.default(getitem_58, [0, 2, 1, 3]);  getitem_58 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:211 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_131: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(permute_77, [2, 32, -1]);  permute_77 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:300 in forward, code: hidden_states = self.dense(hidden_states)
        view_132: "f32[64, 256]" = torch.ops.aten.reshape.default(view_131, [64, 256]);  view_131 = None
        mm_default_14: "f32[64, 256]" = torch.ops.aten.mm.default(view_132, permute_78);  view_132 = permute_78 = None
        add_tensor_14: "f32[64, 256]" = torch.ops.aten.add.Tensor(arg126_1, mm_default_14);  arg126_1 = mm_default_14 = None
        view_133: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(add_tensor_14, [2, 32, 256]);  add_tensor_14 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:302 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_55: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(view_133, add_54);  view_133 = add_54 = None
        var_mean_15 = torch.ops.aten.var_mean.correction(add_55, [2], correction = 0, keepdim = True)
        getitem_62: "f32[2, 32, 1]" = var_mean_15[0]
        getitem_63: "f32[2, 32, 1]" = var_mean_15[1];  var_mean_15 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:348 in forward, code: hidden_states = self.dense(hidden_states)
        permute_79: "f32[256, 1024]" = self._frozen_param250

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:362 in forward, code: hidden_states = self.dense(hidden_states)
        permute_80: "f32[1024, 256]" = self._frozen_param251

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:302 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_15: "f32[2, 32, 256]" = torch.ops.aten.sub.Tensor(add_55, getitem_63);  add_55 = getitem_63 = None
        add_56: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_62, 1e-12);  getitem_62 = None
        rsqrt_15: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_56);  add_56 = None
        mul_51: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(sub_15, rsqrt_15);  sub_15 = rsqrt_15 = None
        mul_52: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(mul_51, arg127_1);  mul_51 = arg127_1 = None
        add_57: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(mul_52, arg128_1);  mul_52 = arg128_1 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:348 in forward, code: hidden_states = self.dense(hidden_states)
        view_134: "f32[64, 256]" = torch.ops.aten.reshape.default(add_57, [64, 256])
        mm_default_13: "f32[64, 1024]" = torch.ops.aten.mm.default(view_134, permute_79);  view_134 = permute_79 = None
        add_tensor_13: "f32[64, 1024]" = torch.ops.aten.add.Tensor(arg130_1, mm_default_13);  arg130_1 = mm_default_13 = None
        view_135: "f32[2, 32, 1024]" = torch.ops.aten.reshape.default(add_tensor_13, [2, 32, 1024]);  add_tensor_13 = None

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_53: "f32[2, 32, 1024]" = torch.ops.aten.mul.Tensor(view_135, 0.5)
        mul_54: "f32[2, 32, 1024]" = torch.ops.aten.mul.Tensor(view_135, 0.7071067811865476);  view_135 = None
        erf_7: "f32[2, 32, 1024]" = torch.ops.aten.erf.default(mul_54);  mul_54 = None
        add_58: "f32[2, 32, 1024]" = torch.ops.aten.add.Tensor(erf_7, 1);  erf_7 = None
        mul_55: "f32[2, 32, 1024]" = torch.ops.aten.mul.Tensor(mul_53, add_58);  mul_53 = add_58 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:362 in forward, code: hidden_states = self.dense(hidden_states)
        view_136: "f32[64, 1024]" = torch.ops.aten.reshape.default(mul_55, [64, 1024]);  mul_55 = None
        mm_default_12: "f32[64, 256]" = torch.ops.aten.mm.default(view_136, permute_80);  view_136 = permute_80 = None
        add_tensor_12: "f32[64, 256]" = torch.ops.aten.add.Tensor(arg132_1, mm_default_12);  arg132_1 = mm_default_12 = None
        view_137: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(add_tensor_12, [2, 32, 256]);  add_tensor_12 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:364 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_59: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(view_137, add_57);  view_137 = add_57 = None
        var_mean_16 = torch.ops.aten.var_mean.correction(add_59, [2], correction = 0, keepdim = True)
        getitem_64: "f32[2, 32, 1]" = var_mean_16[0]
        getitem_65: "f32[2, 32, 1]" = var_mean_16[1];  var_mean_16 = None

        # No stacktrace found for following nodes
        cat_default_7: "f32[768]" = self._frozen_param292
        cat_default_6: "f32[256, 768]" = self._frozen_param293

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:364 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_16: "f32[2, 32, 256]" = torch.ops.aten.sub.Tensor(add_59, getitem_65);  add_59 = getitem_65 = None
        add_60: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_64, 1e-12);  getitem_64 = None
        rsqrt_16: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_60);  add_60 = None
        mul_56: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(sub_16, rsqrt_16);  sub_16 = rsqrt_16 = None
        mul_57: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(mul_56, arg133_1);  mul_56 = arg133_1 = None
        add_61: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(mul_57, arg134_1);  mul_57 = arg134_1 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:184 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_138: "f32[64, 256]" = torch.ops.aten.reshape.default(add_61, [64, 256])

        # No stacktrace found for following nodes
        addmm_default_3: "f32[64, 768]" = torch.ops.aten.addmm.default(cat_default_7, view_138, cat_default_6);  cat_default_7 = view_138 = cat_default_6 = None
        split_with_sizes_default_3 = torch.ops.aten.split_with_sizes.default(addmm_default_3, [256, 256, 256], 1);  addmm_default_3 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:186 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_107: "f32[64, 256]" = split_with_sizes_default_3[0]

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:184 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_108: "f32[64, 256]" = split_with_sizes_default_3[1]

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:185 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_109: "f32[64, 256]" = split_with_sizes_default_3[2];  split_with_sizes_default_3 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:184 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_139: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(getitem_108, [2, 32, 256]);  getitem_108 = None
        view_140: "f32[2, 32, 4, 64]" = torch.ops.aten.reshape.default(view_139, [2, 32, -1, 64]);  view_139 = None
        permute_82: "f32[2, 4, 32, 64]" = torch.ops.aten.permute.default(view_140, [0, 2, 1, 3]);  view_140 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:185 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_142: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(getitem_109, [2, 32, 256]);  getitem_109 = None
        view_143: "f32[2, 32, 4, 64]" = torch.ops.aten.reshape.default(view_142, [2, 32, -1, 64]);  view_142 = None
        permute_84: "f32[2, 4, 32, 64]" = torch.ops.aten.permute.default(view_143, [0, 2, 1, 3]);  view_143 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:186 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_145: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(getitem_107, [2, 32, 256]);  getitem_107 = None
        view_146: "f32[2, 32, 4, 64]" = torch.ops.aten.reshape.default(view_145, [2, 32, -1, 64]);  view_145 = None
        permute_86: "f32[2, 4, 32, 64]" = torch.ops.aten.permute.default(view_146, [0, 2, 1, 3]);  view_146 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_8 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_82, permute_84, permute_86, expand_3, False, scale = 0.125);  permute_82 = permute_84 = permute_86 = None
        getitem_66: "f32[2, 4, 32, 64]" = _scaled_dot_product_efficient_attention_8[0];  _scaled_dot_product_efficient_attention_8 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:300 in forward, code: hidden_states = self.dense(hidden_states)
        permute_88: "f32[256, 256]" = self._frozen_param255

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_87: "f32[2, 32, 4, 64]" = torch.ops.aten.permute.default(getitem_66, [0, 2, 1, 3]);  getitem_66 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:211 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_148: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(permute_87, [2, 32, -1]);  permute_87 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:300 in forward, code: hidden_states = self.dense(hidden_states)
        view_149: "f32[64, 256]" = torch.ops.aten.reshape.default(view_148, [64, 256]);  view_148 = None
        mm_default_11: "f32[64, 256]" = torch.ops.aten.mm.default(view_149, permute_88);  view_149 = permute_88 = None
        add_tensor_11: "f32[64, 256]" = torch.ops.aten.add.Tensor(arg142_1, mm_default_11);  arg142_1 = mm_default_11 = None
        view_150: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(add_tensor_11, [2, 32, 256]);  add_tensor_11 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:302 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_62: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(view_150, add_61);  view_150 = add_61 = None
        var_mean_17 = torch.ops.aten.var_mean.correction(add_62, [2], correction = 0, keepdim = True)
        getitem_70: "f32[2, 32, 1]" = var_mean_17[0]
        getitem_71: "f32[2, 32, 1]" = var_mean_17[1];  var_mean_17 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:348 in forward, code: hidden_states = self.dense(hidden_states)
        permute_89: "f32[256, 1024]" = self._frozen_param256

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:362 in forward, code: hidden_states = self.dense(hidden_states)
        permute_90: "f32[1024, 256]" = self._frozen_param257

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:302 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_17: "f32[2, 32, 256]" = torch.ops.aten.sub.Tensor(add_62, getitem_71);  add_62 = getitem_71 = None
        add_63: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_70, 1e-12);  getitem_70 = None
        rsqrt_17: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_63);  add_63 = None
        mul_58: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(sub_17, rsqrt_17);  sub_17 = rsqrt_17 = None
        mul_59: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(mul_58, arg143_1);  mul_58 = arg143_1 = None
        add_64: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(mul_59, arg144_1);  mul_59 = arg144_1 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:348 in forward, code: hidden_states = self.dense(hidden_states)
        view_151: "f32[64, 256]" = torch.ops.aten.reshape.default(add_64, [64, 256])
        mm_default_10: "f32[64, 1024]" = torch.ops.aten.mm.default(view_151, permute_89);  view_151 = permute_89 = None
        add_tensor_10: "f32[64, 1024]" = torch.ops.aten.add.Tensor(arg146_1, mm_default_10);  arg146_1 = mm_default_10 = None
        view_152: "f32[2, 32, 1024]" = torch.ops.aten.reshape.default(add_tensor_10, [2, 32, 1024]);  add_tensor_10 = None

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_60: "f32[2, 32, 1024]" = torch.ops.aten.mul.Tensor(view_152, 0.5)
        mul_61: "f32[2, 32, 1024]" = torch.ops.aten.mul.Tensor(view_152, 0.7071067811865476);  view_152 = None
        erf_8: "f32[2, 32, 1024]" = torch.ops.aten.erf.default(mul_61);  mul_61 = None
        add_65: "f32[2, 32, 1024]" = torch.ops.aten.add.Tensor(erf_8, 1);  erf_8 = None
        mul_62: "f32[2, 32, 1024]" = torch.ops.aten.mul.Tensor(mul_60, add_65);  mul_60 = add_65 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:362 in forward, code: hidden_states = self.dense(hidden_states)
        view_153: "f32[64, 1024]" = torch.ops.aten.reshape.default(mul_62, [64, 1024]);  mul_62 = None
        mm_default_9: "f32[64, 256]" = torch.ops.aten.mm.default(view_153, permute_90);  view_153 = permute_90 = None
        add_tensor_9: "f32[64, 256]" = torch.ops.aten.add.Tensor(arg148_1, mm_default_9);  arg148_1 = mm_default_9 = None
        view_154: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(add_tensor_9, [2, 32, 256]);  add_tensor_9 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:364 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_66: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(view_154, add_64);  view_154 = add_64 = None
        var_mean_18 = torch.ops.aten.var_mean.correction(add_66, [2], correction = 0, keepdim = True)
        getitem_72: "f32[2, 32, 1]" = var_mean_18[0]
        getitem_73: "f32[2, 32, 1]" = var_mean_18[1];  var_mean_18 = None

        # No stacktrace found for following nodes
        cat_default_5: "f32[768]" = self._frozen_param294
        cat_default_4: "f32[256, 768]" = self._frozen_param295

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:364 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_18: "f32[2, 32, 256]" = torch.ops.aten.sub.Tensor(add_66, getitem_73);  add_66 = getitem_73 = None
        add_67: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_72, 1e-12);  getitem_72 = None
        rsqrt_18: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_67);  add_67 = None
        mul_63: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(sub_18, rsqrt_18);  sub_18 = rsqrt_18 = None
        mul_64: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(mul_63, arg149_1);  mul_63 = arg149_1 = None
        add_68: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(mul_64, arg150_1);  mul_64 = arg150_1 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:184 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_155: "f32[64, 256]" = torch.ops.aten.reshape.default(add_68, [64, 256])

        # No stacktrace found for following nodes
        addmm_default_2: "f32[64, 768]" = torch.ops.aten.addmm.default(cat_default_5, view_155, cat_default_4);  cat_default_5 = view_155 = cat_default_4 = None
        split_with_sizes_default_2 = torch.ops.aten.split_with_sizes.default(addmm_default_2, [256, 256, 256], 1);  addmm_default_2 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:186 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_104: "f32[64, 256]" = split_with_sizes_default_2[0]

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:184 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_105: "f32[64, 256]" = split_with_sizes_default_2[1]

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:185 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_106: "f32[64, 256]" = split_with_sizes_default_2[2];  split_with_sizes_default_2 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:184 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_156: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(getitem_105, [2, 32, 256]);  getitem_105 = None
        view_157: "f32[2, 32, 4, 64]" = torch.ops.aten.reshape.default(view_156, [2, 32, -1, 64]);  view_156 = None
        permute_92: "f32[2, 4, 32, 64]" = torch.ops.aten.permute.default(view_157, [0, 2, 1, 3]);  view_157 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:185 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_159: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(getitem_106, [2, 32, 256]);  getitem_106 = None
        view_160: "f32[2, 32, 4, 64]" = torch.ops.aten.reshape.default(view_159, [2, 32, -1, 64]);  view_159 = None
        permute_94: "f32[2, 4, 32, 64]" = torch.ops.aten.permute.default(view_160, [0, 2, 1, 3]);  view_160 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:186 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_162: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(getitem_104, [2, 32, 256]);  getitem_104 = None
        view_163: "f32[2, 32, 4, 64]" = torch.ops.aten.reshape.default(view_162, [2, 32, -1, 64]);  view_162 = None
        permute_96: "f32[2, 4, 32, 64]" = torch.ops.aten.permute.default(view_163, [0, 2, 1, 3]);  view_163 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_9 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_92, permute_94, permute_96, expand_3, False, scale = 0.125);  permute_92 = permute_94 = permute_96 = None
        getitem_74: "f32[2, 4, 32, 64]" = _scaled_dot_product_efficient_attention_9[0];  _scaled_dot_product_efficient_attention_9 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:300 in forward, code: hidden_states = self.dense(hidden_states)
        permute_98: "f32[256, 256]" = self._frozen_param261

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_97: "f32[2, 32, 4, 64]" = torch.ops.aten.permute.default(getitem_74, [0, 2, 1, 3]);  getitem_74 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:211 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_165: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(permute_97, [2, 32, -1]);  permute_97 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:300 in forward, code: hidden_states = self.dense(hidden_states)
        view_166: "f32[64, 256]" = torch.ops.aten.reshape.default(view_165, [64, 256]);  view_165 = None
        mm_default_8: "f32[64, 256]" = torch.ops.aten.mm.default(view_166, permute_98);  view_166 = permute_98 = None
        add_tensor_8: "f32[64, 256]" = torch.ops.aten.add.Tensor(arg158_1, mm_default_8);  arg158_1 = mm_default_8 = None
        view_167: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(add_tensor_8, [2, 32, 256]);  add_tensor_8 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:302 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_69: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(view_167, add_68);  view_167 = add_68 = None
        var_mean_19 = torch.ops.aten.var_mean.correction(add_69, [2], correction = 0, keepdim = True)
        getitem_78: "f32[2, 32, 1]" = var_mean_19[0]
        getitem_79: "f32[2, 32, 1]" = var_mean_19[1];  var_mean_19 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:348 in forward, code: hidden_states = self.dense(hidden_states)
        permute_99: "f32[256, 1024]" = self._frozen_param262

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:362 in forward, code: hidden_states = self.dense(hidden_states)
        permute_100: "f32[1024, 256]" = self._frozen_param263

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:302 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_19: "f32[2, 32, 256]" = torch.ops.aten.sub.Tensor(add_69, getitem_79);  add_69 = getitem_79 = None
        add_70: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_78, 1e-12);  getitem_78 = None
        rsqrt_19: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_70);  add_70 = None
        mul_65: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(sub_19, rsqrt_19);  sub_19 = rsqrt_19 = None
        mul_66: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(mul_65, arg159_1);  mul_65 = arg159_1 = None
        add_71: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(mul_66, arg160_1);  mul_66 = arg160_1 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:348 in forward, code: hidden_states = self.dense(hidden_states)
        view_168: "f32[64, 256]" = torch.ops.aten.reshape.default(add_71, [64, 256])
        mm_default_7: "f32[64, 1024]" = torch.ops.aten.mm.default(view_168, permute_99);  view_168 = permute_99 = None
        add_tensor_7: "f32[64, 1024]" = torch.ops.aten.add.Tensor(arg162_1, mm_default_7);  arg162_1 = mm_default_7 = None
        view_169: "f32[2, 32, 1024]" = torch.ops.aten.reshape.default(add_tensor_7, [2, 32, 1024]);  add_tensor_7 = None

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_67: "f32[2, 32, 1024]" = torch.ops.aten.mul.Tensor(view_169, 0.5)
        mul_68: "f32[2, 32, 1024]" = torch.ops.aten.mul.Tensor(view_169, 0.7071067811865476);  view_169 = None
        erf_9: "f32[2, 32, 1024]" = torch.ops.aten.erf.default(mul_68);  mul_68 = None
        add_72: "f32[2, 32, 1024]" = torch.ops.aten.add.Tensor(erf_9, 1);  erf_9 = None
        mul_69: "f32[2, 32, 1024]" = torch.ops.aten.mul.Tensor(mul_67, add_72);  mul_67 = add_72 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:362 in forward, code: hidden_states = self.dense(hidden_states)
        view_170: "f32[64, 1024]" = torch.ops.aten.reshape.default(mul_69, [64, 1024]);  mul_69 = None
        mm_default_6: "f32[64, 256]" = torch.ops.aten.mm.default(view_170, permute_100);  view_170 = permute_100 = None
        add_tensor_6: "f32[64, 256]" = torch.ops.aten.add.Tensor(arg164_1, mm_default_6);  arg164_1 = mm_default_6 = None
        view_171: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(add_tensor_6, [2, 32, 256]);  add_tensor_6 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:364 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_73: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(view_171, add_71);  view_171 = add_71 = None
        var_mean_20 = torch.ops.aten.var_mean.correction(add_73, [2], correction = 0, keepdim = True)
        getitem_80: "f32[2, 32, 1]" = var_mean_20[0]
        getitem_81: "f32[2, 32, 1]" = var_mean_20[1];  var_mean_20 = None

        # No stacktrace found for following nodes
        cat_default_3: "f32[768]" = self._frozen_param296
        cat_default_2: "f32[256, 768]" = self._frozen_param297

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:364 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_20: "f32[2, 32, 256]" = torch.ops.aten.sub.Tensor(add_73, getitem_81);  add_73 = getitem_81 = None
        add_74: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_80, 1e-12);  getitem_80 = None
        rsqrt_20: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_74);  add_74 = None
        mul_70: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(sub_20, rsqrt_20);  sub_20 = rsqrt_20 = None
        mul_71: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(mul_70, arg165_1);  mul_70 = arg165_1 = None
        add_75: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(mul_71, arg166_1);  mul_71 = arg166_1 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:184 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_172: "f32[64, 256]" = torch.ops.aten.reshape.default(add_75, [64, 256])

        # No stacktrace found for following nodes
        addmm_default_1: "f32[64, 768]" = torch.ops.aten.addmm.default(cat_default_3, view_172, cat_default_2);  cat_default_3 = view_172 = cat_default_2 = None
        split_with_sizes_default_1 = torch.ops.aten.split_with_sizes.default(addmm_default_1, [256, 256, 256], 1);  addmm_default_1 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:186 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_101: "f32[64, 256]" = split_with_sizes_default_1[0]

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:184 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_102: "f32[64, 256]" = split_with_sizes_default_1[1]

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:185 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_103: "f32[64, 256]" = split_with_sizes_default_1[2];  split_with_sizes_default_1 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:184 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_173: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(getitem_102, [2, 32, 256]);  getitem_102 = None
        view_174: "f32[2, 32, 4, 64]" = torch.ops.aten.reshape.default(view_173, [2, 32, -1, 64]);  view_173 = None
        permute_102: "f32[2, 4, 32, 64]" = torch.ops.aten.permute.default(view_174, [0, 2, 1, 3]);  view_174 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:185 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_176: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(getitem_103, [2, 32, 256]);  getitem_103 = None
        view_177: "f32[2, 32, 4, 64]" = torch.ops.aten.reshape.default(view_176, [2, 32, -1, 64]);  view_176 = None
        permute_104: "f32[2, 4, 32, 64]" = torch.ops.aten.permute.default(view_177, [0, 2, 1, 3]);  view_177 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:186 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_179: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(getitem_101, [2, 32, 256]);  getitem_101 = None
        view_180: "f32[2, 32, 4, 64]" = torch.ops.aten.reshape.default(view_179, [2, 32, -1, 64]);  view_179 = None
        permute_106: "f32[2, 4, 32, 64]" = torch.ops.aten.permute.default(view_180, [0, 2, 1, 3]);  view_180 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_10 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_102, permute_104, permute_106, expand_3, False, scale = 0.125);  permute_102 = permute_104 = permute_106 = None
        getitem_82: "f32[2, 4, 32, 64]" = _scaled_dot_product_efficient_attention_10[0];  _scaled_dot_product_efficient_attention_10 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:300 in forward, code: hidden_states = self.dense(hidden_states)
        permute_108: "f32[256, 256]" = self._frozen_param267

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_107: "f32[2, 32, 4, 64]" = torch.ops.aten.permute.default(getitem_82, [0, 2, 1, 3]);  getitem_82 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:211 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_182: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(permute_107, [2, 32, -1]);  permute_107 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:300 in forward, code: hidden_states = self.dense(hidden_states)
        view_183: "f32[64, 256]" = torch.ops.aten.reshape.default(view_182, [64, 256]);  view_182 = None
        mm_default_5: "f32[64, 256]" = torch.ops.aten.mm.default(view_183, permute_108);  view_183 = permute_108 = None
        add_tensor_5: "f32[64, 256]" = torch.ops.aten.add.Tensor(arg174_1, mm_default_5);  arg174_1 = mm_default_5 = None
        view_184: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(add_tensor_5, [2, 32, 256]);  add_tensor_5 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:302 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_76: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(view_184, add_75);  view_184 = add_75 = None
        var_mean_21 = torch.ops.aten.var_mean.correction(add_76, [2], correction = 0, keepdim = True)
        getitem_86: "f32[2, 32, 1]" = var_mean_21[0]
        getitem_87: "f32[2, 32, 1]" = var_mean_21[1];  var_mean_21 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:348 in forward, code: hidden_states = self.dense(hidden_states)
        permute_109: "f32[256, 1024]" = self._frozen_param268

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:362 in forward, code: hidden_states = self.dense(hidden_states)
        permute_110: "f32[1024, 256]" = self._frozen_param269

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:302 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_21: "f32[2, 32, 256]" = torch.ops.aten.sub.Tensor(add_76, getitem_87);  add_76 = getitem_87 = None
        add_77: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_86, 1e-12);  getitem_86 = None
        rsqrt_21: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_77);  add_77 = None
        mul_72: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(sub_21, rsqrt_21);  sub_21 = rsqrt_21 = None
        mul_73: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(mul_72, arg175_1);  mul_72 = arg175_1 = None
        add_78: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(mul_73, arg176_1);  mul_73 = arg176_1 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:348 in forward, code: hidden_states = self.dense(hidden_states)
        view_185: "f32[64, 256]" = torch.ops.aten.reshape.default(add_78, [64, 256])
        mm_default_4: "f32[64, 1024]" = torch.ops.aten.mm.default(view_185, permute_109);  view_185 = permute_109 = None
        add_tensor_4: "f32[64, 1024]" = torch.ops.aten.add.Tensor(arg178_1, mm_default_4);  arg178_1 = mm_default_4 = None
        view_186: "f32[2, 32, 1024]" = torch.ops.aten.reshape.default(add_tensor_4, [2, 32, 1024]);  add_tensor_4 = None

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_74: "f32[2, 32, 1024]" = torch.ops.aten.mul.Tensor(view_186, 0.5)
        mul_75: "f32[2, 32, 1024]" = torch.ops.aten.mul.Tensor(view_186, 0.7071067811865476);  view_186 = None
        erf_10: "f32[2, 32, 1024]" = torch.ops.aten.erf.default(mul_75);  mul_75 = None
        add_79: "f32[2, 32, 1024]" = torch.ops.aten.add.Tensor(erf_10, 1);  erf_10 = None
        mul_76: "f32[2, 32, 1024]" = torch.ops.aten.mul.Tensor(mul_74, add_79);  mul_74 = add_79 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:362 in forward, code: hidden_states = self.dense(hidden_states)
        view_187: "f32[64, 1024]" = torch.ops.aten.reshape.default(mul_76, [64, 1024]);  mul_76 = None
        mm_default_3: "f32[64, 256]" = torch.ops.aten.mm.default(view_187, permute_110);  view_187 = permute_110 = None
        add_tensor_3: "f32[64, 256]" = torch.ops.aten.add.Tensor(arg180_1, mm_default_3);  arg180_1 = mm_default_3 = None
        view_188: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(add_tensor_3, [2, 32, 256]);  add_tensor_3 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:364 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_80: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(view_188, add_78);  view_188 = add_78 = None
        var_mean_22 = torch.ops.aten.var_mean.correction(add_80, [2], correction = 0, keepdim = True)
        getitem_88: "f32[2, 32, 1]" = var_mean_22[0]
        getitem_89: "f32[2, 32, 1]" = var_mean_22[1];  var_mean_22 = None

        # No stacktrace found for following nodes
        cat_default_1: "f32[768]" = self._frozen_param298
        cat_default: "f32[256, 768]" = self._frozen_param299

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:364 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_22: "f32[2, 32, 256]" = torch.ops.aten.sub.Tensor(add_80, getitem_89);  add_80 = getitem_89 = None
        add_81: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_88, 1e-12);  getitem_88 = None
        rsqrt_22: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_81);  add_81 = None
        mul_77: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(sub_22, rsqrt_22);  sub_22 = rsqrt_22 = None
        mul_78: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(mul_77, arg181_1);  mul_77 = arg181_1 = None
        add_82: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(mul_78, arg182_1);  mul_78 = arg182_1 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:184 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_189: "f32[64, 256]" = torch.ops.aten.reshape.default(add_82, [64, 256])

        # No stacktrace found for following nodes
        addmm_default: "f32[64, 768]" = torch.ops.aten.addmm.default(cat_default_1, view_189, cat_default);  cat_default_1 = view_189 = cat_default = None
        split_with_sizes_default = torch.ops.aten.split_with_sizes.default(addmm_default, [256, 256, 256], 1);  addmm_default = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:186 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_98: "f32[64, 256]" = split_with_sizes_default[0]

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:184 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_99: "f32[64, 256]" = split_with_sizes_default[1]

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:185 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        getitem_100: "f32[64, 256]" = split_with_sizes_default[2];  split_with_sizes_default = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:184 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_190: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(getitem_99, [2, 32, 256]);  getitem_99 = None
        view_191: "f32[2, 32, 4, 64]" = torch.ops.aten.reshape.default(view_190, [2, 32, -1, 64]);  view_190 = None
        permute_112: "f32[2, 4, 32, 64]" = torch.ops.aten.permute.default(view_191, [0, 2, 1, 3]);  view_191 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:185 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_193: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(getitem_100, [2, 32, 256]);  getitem_100 = None
        view_194: "f32[2, 32, 4, 64]" = torch.ops.aten.reshape.default(view_193, [2, 32, -1, 64]);  view_193 = None
        permute_114: "f32[2, 4, 32, 64]" = torch.ops.aten.permute.default(view_194, [0, 2, 1, 3]);  view_194 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:186 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        view_196: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(getitem_98, [2, 32, 256]);  getitem_98 = None
        view_197: "f32[2, 32, 4, 64]" = torch.ops.aten.reshape.default(view_196, [2, 32, -1, 64]);  view_196 = None
        permute_116: "f32[2, 4, 32, 64]" = torch.ops.aten.permute.default(view_197, [0, 2, 1, 3]);  view_197 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_11 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_112, permute_114, permute_116, expand_3, False, scale = 0.125);  permute_112 = permute_114 = permute_116 = expand_3 = None
        getitem_90: "f32[2, 4, 32, 64]" = _scaled_dot_product_efficient_attention_11[0];  _scaled_dot_product_efficient_attention_11 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:300 in forward, code: hidden_states = self.dense(hidden_states)
        permute_118: "f32[256, 256]" = self._frozen_param273

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_117: "f32[2, 32, 4, 64]" = torch.ops.aten.permute.default(getitem_90, [0, 2, 1, 3]);  getitem_90 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:211 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_199: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(permute_117, [2, 32, -1]);  permute_117 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:300 in forward, code: hidden_states = self.dense(hidden_states)
        view_200: "f32[64, 256]" = torch.ops.aten.reshape.default(view_199, [64, 256]);  view_199 = None
        mm_default_2: "f32[64, 256]" = torch.ops.aten.mm.default(view_200, permute_118);  view_200 = permute_118 = None
        add_tensor_2: "f32[64, 256]" = torch.ops.aten.add.Tensor(arg190_1, mm_default_2);  arg190_1 = mm_default_2 = None
        view_201: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(add_tensor_2, [2, 32, 256]);  add_tensor_2 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:302 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_83: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(view_201, add_82);  view_201 = add_82 = None
        var_mean_23 = torch.ops.aten.var_mean.correction(add_83, [2], correction = 0, keepdim = True)
        getitem_94: "f32[2, 32, 1]" = var_mean_23[0]
        getitem_95: "f32[2, 32, 1]" = var_mean_23[1];  var_mean_23 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:348 in forward, code: hidden_states = self.dense(hidden_states)
        permute_119: "f32[256, 1024]" = self._frozen_param274

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:362 in forward, code: hidden_states = self.dense(hidden_states)
        permute_120: "f32[1024, 256]" = self._frozen_param275

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:302 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_23: "f32[2, 32, 256]" = torch.ops.aten.sub.Tensor(add_83, getitem_95);  add_83 = getitem_95 = None
        add_84: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_94, 1e-12);  getitem_94 = None
        rsqrt_23: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_84);  add_84 = None
        mul_79: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(sub_23, rsqrt_23);  sub_23 = rsqrt_23 = None
        mul_80: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(mul_79, arg191_1);  mul_79 = arg191_1 = None
        add_85: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(mul_80, arg192_1);  mul_80 = arg192_1 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:348 in forward, code: hidden_states = self.dense(hidden_states)
        view_202: "f32[64, 256]" = torch.ops.aten.reshape.default(add_85, [64, 256])
        mm_default_1: "f32[64, 1024]" = torch.ops.aten.mm.default(view_202, permute_119);  view_202 = permute_119 = None
        add_tensor_1: "f32[64, 1024]" = torch.ops.aten.add.Tensor(arg194_1, mm_default_1);  arg194_1 = mm_default_1 = None
        view_203: "f32[2, 32, 1024]" = torch.ops.aten.reshape.default(add_tensor_1, [2, 32, 1024]);  add_tensor_1 = None

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_81: "f32[2, 32, 1024]" = torch.ops.aten.mul.Tensor(view_203, 0.5)
        mul_82: "f32[2, 32, 1024]" = torch.ops.aten.mul.Tensor(view_203, 0.7071067811865476);  view_203 = None
        erf_11: "f32[2, 32, 1024]" = torch.ops.aten.erf.default(mul_82);  mul_82 = None
        add_86: "f32[2, 32, 1024]" = torch.ops.aten.add.Tensor(erf_11, 1);  erf_11 = None
        mul_83: "f32[2, 32, 1024]" = torch.ops.aten.mul.Tensor(mul_81, add_86);  mul_81 = add_86 = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:362 in forward, code: hidden_states = self.dense(hidden_states)
        view_204: "f32[64, 1024]" = torch.ops.aten.reshape.default(mul_83, [64, 1024]);  mul_83 = None
        mm_default: "f32[64, 256]" = torch.ops.aten.mm.default(view_204, permute_120);  view_204 = permute_120 = None
        add_tensor: "f32[64, 256]" = torch.ops.aten.add.Tensor(arg196_1, mm_default);  arg196_1 = mm_default = None
        view_205: "f32[2, 32, 256]" = torch.ops.aten.reshape.default(add_tensor, [2, 32, 256]);  add_tensor = None

        # File: /workspace/work/model/deps/transformers/models/electra/modeling_electra.py:364 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_87: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(view_205, add_85);  view_205 = add_85 = None
        var_mean_24 = torch.ops.aten.var_mean.correction(add_87, [2], correction = 0, keepdim = True)
        getitem_96: "f32[2, 32, 1]" = var_mean_24[0]
        getitem_97: "f32[2, 32, 1]" = var_mean_24[1];  var_mean_24 = None
        sub_24: "f32[2, 32, 256]" = torch.ops.aten.sub.Tensor(add_87, getitem_97);  add_87 = getitem_97 = None
        add_88: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_96, 1e-12);  getitem_96 = None
        rsqrt_24: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_88);  add_88 = None
        mul_84: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(sub_24, rsqrt_24);  sub_24 = rsqrt_24 = None
        mul_85: "f32[2, 32, 256]" = torch.ops.aten.mul.Tensor(mul_84, arg197_1);  mul_84 = arg197_1 = None
        add_89: "f32[2, 32, 256]" = torch.ops.aten.add.Tensor(mul_85, arg198_1);  mul_85 = arg198_1 = None
        return (add_89,)
