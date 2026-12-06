class <lambda>(torch.nn.Module):
    def forward(self, arg198_1: "i64[2, 32]"):
        # No stacktrace found for following nodes
        arg0_1: "f32[128100, 384]" = self._frozen_param0
        arg1_1: "f32[384]" = self._frozen_param1
        arg2_1: "f32[384]" = self._frozen_param2
        arg13_1: "f32[384]" = self._frozen_param13
        arg14_1: "f32[384]" = self._frozen_param14
        arg15_1: "f32[384]" = self._frozen_param15
        arg17_1: "f32[1536]" = self._frozen_param17
        arg19_1: "f32[384]" = self._frozen_param19
        arg20_1: "f32[384]" = self._frozen_param20
        arg21_1: "f32[384]" = self._frozen_param21
        arg29_1: "f32[384]" = self._frozen_param29
        arg30_1: "f32[384]" = self._frozen_param30
        arg31_1: "f32[384]" = self._frozen_param31
        arg33_1: "f32[1536]" = self._frozen_param33
        arg35_1: "f32[384]" = self._frozen_param35
        arg36_1: "f32[384]" = self._frozen_param36
        arg37_1: "f32[384]" = self._frozen_param37
        arg45_1: "f32[384]" = self._frozen_param45
        arg46_1: "f32[384]" = self._frozen_param46
        arg47_1: "f32[384]" = self._frozen_param47
        arg49_1: "f32[1536]" = self._frozen_param49
        arg51_1: "f32[384]" = self._frozen_param51
        arg52_1: "f32[384]" = self._frozen_param52
        arg53_1: "f32[384]" = self._frozen_param53
        arg61_1: "f32[384]" = self._frozen_param61
        arg62_1: "f32[384]" = self._frozen_param62
        arg63_1: "f32[384]" = self._frozen_param63
        arg65_1: "f32[1536]" = self._frozen_param65
        arg67_1: "f32[384]" = self._frozen_param67
        arg68_1: "f32[384]" = self._frozen_param68
        arg69_1: "f32[384]" = self._frozen_param69
        arg77_1: "f32[384]" = self._frozen_param77
        arg78_1: "f32[384]" = self._frozen_param78
        arg79_1: "f32[384]" = self._frozen_param79
        arg81_1: "f32[1536]" = self._frozen_param81
        arg83_1: "f32[384]" = self._frozen_param83
        arg84_1: "f32[384]" = self._frozen_param84
        arg85_1: "f32[384]" = self._frozen_param85
        arg93_1: "f32[384]" = self._frozen_param93
        arg94_1: "f32[384]" = self._frozen_param94
        arg95_1: "f32[384]" = self._frozen_param95
        arg97_1: "f32[1536]" = self._frozen_param97
        arg99_1: "f32[384]" = self._frozen_param99
        arg100_1: "f32[384]" = self._frozen_param100
        arg101_1: "f32[384]" = self._frozen_param101
        arg109_1: "f32[384]" = self._frozen_param109
        arg110_1: "f32[384]" = self._frozen_param110
        arg111_1: "f32[384]" = self._frozen_param111
        arg113_1: "f32[1536]" = self._frozen_param113
        arg115_1: "f32[384]" = self._frozen_param115
        arg116_1: "f32[384]" = self._frozen_param116
        arg117_1: "f32[384]" = self._frozen_param117
        arg125_1: "f32[384]" = self._frozen_param125
        arg126_1: "f32[384]" = self._frozen_param126
        arg127_1: "f32[384]" = self._frozen_param127
        arg129_1: "f32[1536]" = self._frozen_param129
        arg131_1: "f32[384]" = self._frozen_param131
        arg132_1: "f32[384]" = self._frozen_param132
        arg133_1: "f32[384]" = self._frozen_param133
        arg141_1: "f32[384]" = self._frozen_param141
        arg142_1: "f32[384]" = self._frozen_param142
        arg143_1: "f32[384]" = self._frozen_param143
        arg145_1: "f32[1536]" = self._frozen_param145
        arg147_1: "f32[384]" = self._frozen_param147
        arg148_1: "f32[384]" = self._frozen_param148
        arg149_1: "f32[384]" = self._frozen_param149
        arg157_1: "f32[384]" = self._frozen_param157
        arg158_1: "f32[384]" = self._frozen_param158
        arg159_1: "f32[384]" = self._frozen_param159
        arg161_1: "f32[1536]" = self._frozen_param161
        arg163_1: "f32[384]" = self._frozen_param163
        arg164_1: "f32[384]" = self._frozen_param164
        arg165_1: "f32[384]" = self._frozen_param165
        arg173_1: "f32[384]" = self._frozen_param173
        arg174_1: "f32[384]" = self._frozen_param174
        arg175_1: "f32[384]" = self._frozen_param175
        arg177_1: "f32[1536]" = self._frozen_param177
        arg179_1: "f32[384]" = self._frozen_param179
        arg180_1: "f32[384]" = self._frozen_param180
        arg181_1: "f32[384]" = self._frozen_param181
        arg189_1: "f32[384]" = self._frozen_param189
        arg190_1: "f32[384]" = self._frozen_param190
        arg191_1: "f32[384]" = self._frozen_param191
        arg193_1: "f32[1536]" = self._frozen_param193
        arg195_1: "f32[384]" = self._frozen_param195
        arg196_1: "f32[384]" = self._frozen_param196
        arg197_1: "f32[384]" = self._frozen_param197

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:527 in forward, code: inputs_embeds = self.word_embeddings(input_ids)
        embedding: "f32[2, 32, 384]" = torch.ops.aten.embedding.default(arg0_1, arg198_1, 0);  arg0_1 = arg198_1 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:544 in forward, code: embeddings = self.LayerNorm(embeddings)
        var_mean = torch.ops.aten.var_mean.correction(embedding, [2], correction = 0, keepdim = True)
        getitem: "f32[2, 32, 1]" = var_mean[0]
        getitem_1: "f32[2, 32, 1]" = var_mean[1];  var_mean = None

        # No stacktrace found for following nodes
        cat_default_23: "f32[1152]" = self._frozen_param332
        cat_default_22: "f32[384, 1152]" = self._frozen_param333

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:544 in forward, code: embeddings = self.LayerNorm(embeddings)
        sub: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(embedding, getitem_1);  embedding = getitem_1 = None
        add: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem, 1e-07);  getitem = None
        rsqrt: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add);  add = None
        mul: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = rsqrt = None
        mul_1: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul, arg1_1);  mul = arg1_1 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:553 in forward, code: embeddings = embeddings * mask
        add_1: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_1, arg2_1);  mul_1 = arg2_1 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:225 in forward, code: query_layer = self.transpose_for_scores(self.query_proj(query_states), self.num_attention_heads)
        view: "f32[64, 384]" = torch.ops.aten.reshape.default(add_1, [64, 384])

        # No stacktrace found for following nodes
        mm_default_47: "f32[64, 1152]" = torch.ops.aten.mm.default(view, cat_default_22);  view = cat_default_22 = None
        add_tensor_47: "f32[64, 1152]" = torch.ops.aten.add.Tensor(cat_default_23, mm_default_47);  cat_default_23 = mm_default_47 = None
        split_with_sizes_default_11 = torch.ops.aten.split_with_sizes.default(add_tensor_47, [384, 384, 384], 1);  add_tensor_47 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:227 in forward, code: value_layer = self.transpose_for_scores(self.value_proj(hidden_states), self.num_attention_heads)
        getitem_85: "f32[64, 384]" = split_with_sizes_default_11[0]

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:225 in forward, code: query_layer = self.transpose_for_scores(self.query_proj(query_states), self.num_attention_heads)
        getitem_86: "f32[64, 384]" = split_with_sizes_default_11[1]

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:226 in forward, code: key_layer = self.transpose_for_scores(self.key_proj(hidden_states), self.num_attention_heads)
        getitem_87: "f32[64, 384]" = split_with_sizes_default_11[2];  split_with_sizes_default_11 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:311 in disentangled_attention_bias, code: c2p_att = torch.bmm(query_layer, pos_key_layer.transpose(-1, -2))
        permute_11: "f32[12, 64, 512]" = self._frozen_param205

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:331 in disentangled_attention_bias, code: p2c_att = torch.bmm(key_layer, pos_query_layer.transpose(-1, -2))
        permute_12: "f32[12, 64, 512]" = self._frozen_param207

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:50 in forward, code: hidden_states = self.dense(hidden_states)
        permute_15: "f32[384, 384]" = self._frozen_param208

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:251 in forward, code: attention_scores = attention_scores.masked_fill(~(attention_mask), torch.finfo(query_layer.dtype).min)
        full_default_6: "b8[2, 1, 32, 32]" = torch.ops.aten.full.default([2, 1, 32, 32], False, dtype = torch.bool, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        full_default_7: "f32[]" = torch.ops.aten.full.default([], -3.4028234663852886e+38, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:225 in forward, code: query_layer = self.transpose_for_scores(self.query_proj(query_states), self.num_attention_heads)
        view_1: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_86, [2, 32, 384]);  getitem_86 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:182 in transpose_for_scores, code: x = x.view(new_x_shape)
        view_2: "f32[2, 32, 6, 64]" = torch.ops.aten.reshape.default(view_1, [2, 32, 6, -1]);  view_1 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:183 in transpose_for_scores, code: return x.permute(0, 2, 1, 3).contiguous().view(-1, x.size(1), x.size(-1))
        permute_1: "f32[2, 6, 32, 64]" = torch.ops.aten.permute.default(view_2, [0, 2, 1, 3]);  view_2 = None
        clone: "f32[2, 6, 32, 64]" = torch.ops.aten.clone.default(permute_1, memory_format = torch.contiguous_format);  permute_1 = None
        view_3: "f32[12, 32, 64]" = torch.ops.aten.reshape.default(clone, [-1, 32, 64]);  clone = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:226 in forward, code: key_layer = self.transpose_for_scores(self.key_proj(hidden_states), self.num_attention_heads)
        view_5: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_87, [2, 32, 384]);  getitem_87 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:182 in transpose_for_scores, code: x = x.view(new_x_shape)
        view_6: "f32[2, 32, 6, 64]" = torch.ops.aten.reshape.default(view_5, [2, 32, 6, -1]);  view_5 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:183 in transpose_for_scores, code: return x.permute(0, 2, 1, 3).contiguous().view(-1, x.size(1), x.size(-1))
        permute_3: "f32[2, 6, 32, 64]" = torch.ops.aten.permute.default(view_6, [0, 2, 1, 3]);  view_6 = None
        clone_1: "f32[2, 6, 32, 64]" = torch.ops.aten.clone.default(permute_3, memory_format = torch.contiguous_format);  permute_3 = None
        view_7: "f32[12, 32, 64]" = torch.ops.aten.reshape.default(clone_1, [-1, 32, 64]);  clone_1 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:237 in forward, code: attention_scores = torch.bmm(query_layer, key_layer.transpose(-1, -2) / scale.to(dtype=query_layer.dtype))
        permute_6: "f32[12, 64, 32]" = torch.ops.aten.permute.default(view_7, [0, 2, 1])

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:116 in scaled_size_sqrt, code: return torch.sqrt(torch.tensor(query_layer.size(-1), dtype=torch.float) * scale_factor)
        full_default_3: "f32[]" = torch.ops.aten.full.default([], 13.856406211853027, dtype = torch.float32, layout = torch.strided, device = device(type='cpu'), pin_memory = False)

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:237 in forward, code: attention_scores = torch.bmm(query_layer, key_layer.transpose(-1, -2) / scale.to(dtype=query_layer.dtype))
        div_2: "f32[12, 64, 32]" = torch.ops.aten.div.Tensor(permute_6, full_default_3);  permute_6 = None
        bmm: "f32[12, 32, 32]" = torch.ops.aten.bmm.default(view_3, div_2);  div_2 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:311 in disentangled_attention_bias, code: c2p_att = torch.bmm(query_layer, pos_key_layer.transpose(-1, -2))
        bmm_1: "f32[12, 32, 512]" = torch.ops.aten.bmm.default(view_3, permute_11);  view_3 = permute_11 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:92 in build_relative_position, code: q_ids = torch.arange(query_size, dtype=torch.long, device=query_layer.device)
        iota: "i64[32]" = torch.ops.prims.iota.default(32, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:94 in build_relative_position, code: rel_pos_ids = q_ids[:, None] - k_ids[None, :]
        unsqueeze_4: "i64[32, 1]" = torch.ops.aten.unsqueeze.default(iota, 1)
        unsqueeze_5: "i64[1, 32]" = torch.ops.aten.unsqueeze.default(iota, 0);  iota = None
        sub_1: "i64[32, 32]" = torch.ops.aten.sub.Tensor(unsqueeze_4, unsqueeze_5);  unsqueeze_4 = unsqueeze_5 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:60 in make_log_bucket_position, code: (relative_pos < mid) & (relative_pos > -mid),
        lt: "b8[32, 32]" = torch.ops.aten.lt.Scalar(sub_1, 128)
        gt: "b8[32, 32]" = torch.ops.aten.gt.Scalar(sub_1, -128)
        bitwise_and: "b8[32, 32]" = torch.ops.aten.bitwise_and.Tensor(lt, gt);  lt = gt = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:61 in make_log_bucket_position, code: torch.tensor(mid - 1).type_as(relative_pos),
        full_default_1: "i64[]" = torch.ops.aten.full.default([], 127, dtype = torch.int64, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:62 in make_log_bucket_position, code: torch.abs(relative_pos),
        abs_1: "i64[32, 32]" = torch.ops.aten.abs.default(sub_1)

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:59 in make_log_bucket_position, code: abs_pos = torch.where(
        where: "i64[32, 32]" = torch.ops.aten.where.self(bitwise_and, full_default_1, abs_1);  bitwise_and = full_default_1 = abs_1 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:67 in make_log_bucket_position, code: bucket_pos = torch.where(abs_pos <= mid, relative_pos.type_as(log_pos), log_pos * sign)
        le: "b8[32, 32]" = torch.ops.aten.le.Scalar(where, 128)
        convert_element_type_2: "f32[32, 32]" = torch.ops.prims.convert_element_type.default(sub_1, torch.float32)

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:65 in make_log_bucket_position, code: torch.ceil(torch.log(abs_pos / mid) / torch.log(torch.tensor((max_position - 1) / mid)) * (mid - 1)) + mid
        div: "f32[32, 32]" = torch.ops.aten.div.Tensor(where, 128);  where = None
        log: "f32[32, 32]" = torch.ops.aten.log.default(div);  div = None
        full_default_2: "f32[]" = torch.ops.aten.full.default([], 1.3843393325805664, dtype = torch.float32, layout = torch.strided, device = device(type='cpu'), pin_memory = False)
        div_1: "f32[32, 32]" = torch.ops.aten.div.Tensor(log, full_default_2);  log = full_default_2 = None
        mul_4: "f32[32, 32]" = torch.ops.aten.mul.Tensor(div_1, 127);  div_1 = None
        ceil: "f32[32, 32]" = torch.ops.aten.ceil.default(mul_4);  mul_4 = None
        add_2: "f32[32, 32]" = torch.ops.aten.add.Tensor(ceil, 128);  ceil = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:57 in make_log_bucket_position, code: sign = torch.sign(relative_pos)
        sign: "i64[32, 32]" = torch.ops.aten.sign.default(sub_1);  sub_1 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:67 in make_log_bucket_position, code: bucket_pos = torch.where(abs_pos <= mid, relative_pos.type_as(log_pos), log_pos * sign)
        mul_5: "f32[32, 32]" = torch.ops.aten.mul.Tensor(add_2, sign);  add_2 = sign = None
        where_1: "f32[32, 32]" = torch.ops.aten.where.self(le, convert_element_type_2, mul_5);  le = convert_element_type_2 = mul_5 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:97 in build_relative_position, code: rel_pos_ids = rel_pos_ids.to(torch.long)
        convert_element_type_3: "i64[32, 32]" = torch.ops.prims.convert_element_type.default(where_1, torch.int64);  where_1 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:99 in build_relative_position, code: rel_pos_ids = rel_pos_ids.unsqueeze(0)
        unsqueeze_6: "i64[1, 32, 32]" = torch.ops.aten.unsqueeze.default(convert_element_type_3, 0);  convert_element_type_3 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:281 in disentangled_attention_bias, code: relative_pos = relative_pos.unsqueeze(1)
        unsqueeze_7: "i64[1, 1, 32, 32]" = torch.ops.aten.unsqueeze.default(unsqueeze_6, 1);  unsqueeze_6 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:312 in disentangled_attention_bias, code: c2p_pos = torch.clamp(relative_pos + att_span, 0, att_span * 2 - 1)
        add_5: "i64[1, 1, 32, 32]" = torch.ops.aten.add.Tensor(unsqueeze_7, 256)
        clamp_min: "i64[1, 1, 32, 32]" = torch.ops.aten.clamp_min.default(add_5, 0);  add_5 = None
        clamp_max: "i64[1, 1, 32, 32]" = torch.ops.aten.clamp_max.default(clamp_min, 511);  clamp_min = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:316 in disentangled_attention_bias, code: index=c2p_pos.squeeze(0).expand([query_layer.size(0), query_layer.size(1), relative_pos.size(-1)]),
        squeeze_1: "i64[1, 32, 32]" = torch.ops.aten.squeeze.dim(clamp_max, 0);  clamp_max = None
        expand: "i64[12, 32, 32]" = torch.ops.aten.expand.default(squeeze_1, [12, 32, 32]);  squeeze_1 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:313 in disentangled_attention_bias, code: c2p_att = torch.gather(
        gather: "f32[12, 32, 32]" = torch.ops.aten.gather.default(bmm_1, -1, expand);  bmm_1 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:318 in disentangled_attention_bias, code: score += c2p_att / scale.to(dtype=c2p_att.dtype)
        div_3: "f32[12, 32, 32]" = torch.ops.aten.div.Tensor(gather, full_default_3);  gather = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:331 in disentangled_attention_bias, code: p2c_att = torch.bmm(key_layer, pos_query_layer.transpose(-1, -2))
        bmm_2: "f32[12, 32, 512]" = torch.ops.aten.bmm.default(view_7, permute_12);  view_7 = permute_12 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:330 in disentangled_attention_bias, code: p2c_pos = torch.clamp(-r_pos + att_span, 0, att_span * 2 - 1)
        neg: "i64[1, 1, 32, 32]" = torch.ops.aten.neg.default(unsqueeze_7);  unsqueeze_7 = None
        add_7: "i64[1, 1, 32, 32]" = torch.ops.aten.add.Tensor(neg, 256);  neg = None
        clamp_min_1: "i64[1, 1, 32, 32]" = torch.ops.aten.clamp_min.default(add_7, 0);  add_7 = None
        clamp_max_1: "i64[1, 1, 32, 32]" = torch.ops.aten.clamp_max.default(clamp_min_1, 511);  clamp_min_1 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:335 in disentangled_attention_bias, code: index=p2c_pos.squeeze(0).expand([query_layer.size(0), key_layer.size(-2), key_layer.size(-2)]),
        squeeze_2: "i64[1, 32, 32]" = torch.ops.aten.squeeze.dim(clamp_max_1, 0);  clamp_max_1 = None
        expand_1: "i64[12, 32, 32]" = torch.ops.aten.expand.default(squeeze_2, [12, 32, 32]);  squeeze_2 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:332 in disentangled_attention_bias, code: p2c_att = torch.gather(
        gather_1: "f32[12, 32, 32]" = torch.ops.aten.gather.default(bmm_2, -1, expand_1);  bmm_2 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:336 in disentangled_attention_bias, code: ).transpose(-1, -2)
        permute_13: "f32[12, 32, 32]" = torch.ops.aten.permute.default(gather_1, [0, 2, 1]);  gather_1 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:337 in disentangled_attention_bias, code: score += p2c_att / scale.to(dtype=p2c_att.dtype)
        div_4: "f32[12, 32, 32]" = torch.ops.aten.div.Tensor(permute_13, full_default_3);  permute_13 = None
        add_8: "f32[12, 32, 32]" = torch.ops.aten.add.Tensor(div_3, div_4);  div_3 = div_4 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:245 in forward, code: attention_scores = attention_scores + rel_att
        add_9: "f32[12, 32, 32]" = torch.ops.aten.add.Tensor(bmm, add_8);  bmm = add_8 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:246 in forward, code: attention_scores = attention_scores.view(
        view_20: "f32[2, 6, 32, 32]" = torch.ops.aten.reshape.default(add_9, [-1, 6, 32, 32]);  add_9 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:251 in forward, code: attention_scores = attention_scores.masked_fill(~(attention_mask), torch.finfo(query_layer.dtype).min)
        where_2: "f32[2, 6, 32, 32]" = torch.ops.aten.where.self(full_default_6, full_default_7, view_20);  view_20 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_11 = torch.ops.prims.prepare_softmax_online.default(where_2, -1)

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:253 in forward, code: attention_probs = nn.functional.softmax(attention_scores, dim=-1)
        getitem_110: "f32[2, 6, 32, 1]" = prepare_softmax_online_default_11[0]
        getitem_111: "f32[2, 6, 32, 1]" = prepare_softmax_online_default_11[1];  prepare_softmax_online_default_11 = None
        sub_tensor_11: "f32[2, 6, 32, 32]" = torch.ops.aten.sub.Tensor(where_2, getitem_110);  where_2 = getitem_110 = None
        exp_default_11: "f32[2, 6, 32, 32]" = torch.ops.aten.exp.default(sub_tensor_11);  sub_tensor_11 = None
        div_5: "f32[2, 6, 32, 32]" = torch.ops.aten.div.Tensor(exp_default_11, getitem_111);  exp_default_11 = getitem_111 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:257 in forward, code: attention_probs.view(-1, attention_probs.size(-2), attention_probs.size(-1)), value_layer
        view_21: "f32[12, 32, 32]" = torch.ops.aten.reshape.default(div_5, [-1, 32, 32]);  div_5 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:227 in forward, code: value_layer = self.transpose_for_scores(self.value_proj(hidden_states), self.num_attention_heads)
        view_9: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_85, [2, 32, 384]);  getitem_85 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:182 in transpose_for_scores, code: x = x.view(new_x_shape)
        view_10: "f32[2, 32, 6, 64]" = torch.ops.aten.reshape.default(view_9, [2, 32, 6, -1]);  view_9 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:183 in transpose_for_scores, code: return x.permute(0, 2, 1, 3).contiguous().view(-1, x.size(1), x.size(-1))
        permute_5: "f32[2, 6, 32, 64]" = torch.ops.aten.permute.default(view_10, [0, 2, 1, 3]);  view_10 = None
        clone_2: "f32[2, 6, 32, 64]" = torch.ops.aten.clone.default(permute_5, memory_format = torch.contiguous_format);  permute_5 = None
        view_11: "f32[12, 32, 64]" = torch.ops.aten.reshape.default(clone_2, [-1, 32, 64]);  clone_2 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:256 in forward, code: context_layer = torch.bmm(
        bmm_3: "f32[12, 32, 64]" = torch.ops.aten.bmm.default(view_21, view_11);  view_21 = view_11 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:260 in forward, code: context_layer.view(-1, self.num_attention_heads, context_layer.size(-2), context_layer.size(-1))
        view_22: "f32[2, 6, 32, 64]" = torch.ops.aten.reshape.default(bmm_3, [-1, 6, 32, 64]);  bmm_3 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:261 in forward, code: .permute(0, 2, 1, 3)
        permute_14: "f32[2, 32, 6, 64]" = torch.ops.aten.permute.default(view_22, [0, 2, 1, 3]);  view_22 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:262 in forward, code: .contiguous()
        clone_5: "f32[2, 32, 6, 64]" = torch.ops.aten.clone.default(permute_14, memory_format = torch.contiguous_format);  permute_14 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:265 in forward, code: context_layer = context_layer.view(new_context_layer_shape)
        view_23: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(clone_5, [2, 32, -1]);  clone_5 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:50 in forward, code: hidden_states = self.dense(hidden_states)
        view_24: "f32[64, 384]" = torch.ops.aten.reshape.default(view_23, [64, 384]);  view_23 = None
        mm_default_46: "f32[64, 384]" = torch.ops.aten.mm.default(view_24, permute_15);  view_24 = permute_15 = None
        add_tensor_46: "f32[64, 384]" = torch.ops.aten.add.Tensor(arg13_1, mm_default_46);  arg13_1 = mm_default_46 = None
        view_25: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(add_tensor_46, [2, 32, 384]);  add_tensor_46 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:52 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_10: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(view_25, add_1);  view_25 = add_1 = None
        var_mean_2 = torch.ops.aten.var_mean.correction(add_10, [2], correction = 0, keepdim = True)
        getitem_4: "f32[2, 32, 1]" = var_mean_2[0]
        getitem_5: "f32[2, 32, 1]" = var_mean_2[1];  var_mean_2 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:388 in forward, code: hidden_states = self.dense(hidden_states)
        permute_16: "f32[384, 1536]" = self._frozen_param209

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:403 in forward, code: hidden_states = self.dense(hidden_states)
        permute_17: "f32[1536, 384]" = self._frozen_param210

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:52 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_4: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_10, getitem_5);  add_10 = getitem_5 = None
        add_11: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_4, 1e-07);  getitem_4 = None
        rsqrt_2: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_11);  add_11 = None
        mul_11: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub_4, rsqrt_2);  sub_4 = rsqrt_2 = None
        mul_12: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul_11, arg14_1);  mul_11 = arg14_1 = None
        add_12: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_12, arg15_1);  mul_12 = arg15_1 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:388 in forward, code: hidden_states = self.dense(hidden_states)
        view_26: "f32[64, 384]" = torch.ops.aten.reshape.default(add_12, [64, 384])
        mm_default_45: "f32[64, 1536]" = torch.ops.aten.mm.default(view_26, permute_16);  view_26 = permute_16 = None
        add_tensor_45: "f32[64, 1536]" = torch.ops.aten.add.Tensor(arg17_1, mm_default_45);  arg17_1 = mm_default_45 = None
        view_27: "f32[2, 32, 1536]" = torch.ops.aten.reshape.default(add_tensor_45, [2, 32, 1536]);  add_tensor_45 = None

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_13: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(view_27, 0.5)
        mul_14: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(view_27, 0.7071067811865476);  view_27 = None
        erf: "f32[2, 32, 1536]" = torch.ops.aten.erf.default(mul_14);  mul_14 = None
        add_13: "f32[2, 32, 1536]" = torch.ops.aten.add.Tensor(erf, 1);  erf = None
        mul_15: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(mul_13, add_13);  mul_13 = add_13 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:403 in forward, code: hidden_states = self.dense(hidden_states)
        view_28: "f32[64, 1536]" = torch.ops.aten.reshape.default(mul_15, [64, 1536]);  mul_15 = None
        mm_default_44: "f32[64, 384]" = torch.ops.aten.mm.default(view_28, permute_17);  view_28 = permute_17 = None
        add_tensor_44: "f32[64, 384]" = torch.ops.aten.add.Tensor(arg19_1, mm_default_44);  arg19_1 = mm_default_44 = None
        view_29: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(add_tensor_44, [2, 32, 384]);  add_tensor_44 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:405 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_14: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(view_29, add_12);  view_29 = add_12 = None
        var_mean_3 = torch.ops.aten.var_mean.correction(add_14, [2], correction = 0, keepdim = True)
        getitem_6: "f32[2, 32, 1]" = var_mean_3[0]
        getitem_7: "f32[2, 32, 1]" = var_mean_3[1];  var_mean_3 = None

        # No stacktrace found for following nodes
        cat_default_21: "f32[1152]" = self._frozen_param334
        cat_default_20: "f32[384, 1152]" = self._frozen_param335

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:405 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_5: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_14, getitem_7);  add_14 = getitem_7 = None
        add_15: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_6, 1e-07);  getitem_6 = None
        rsqrt_3: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_15);  add_15 = None
        mul_16: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub_5, rsqrt_3);  sub_5 = rsqrt_3 = None
        mul_17: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul_16, arg20_1);  mul_16 = arg20_1 = None
        add_16: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_17, arg21_1);  mul_17 = arg21_1 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:225 in forward, code: query_layer = self.transpose_for_scores(self.query_proj(query_states), self.num_attention_heads)
        view_30: "f32[64, 384]" = torch.ops.aten.reshape.default(add_16, [64, 384])

        # No stacktrace found for following nodes
        mm_default_43: "f32[64, 1152]" = torch.ops.aten.mm.default(view_30, cat_default_20);  view_30 = cat_default_20 = None
        add_tensor_43: "f32[64, 1152]" = torch.ops.aten.add.Tensor(cat_default_21, mm_default_43);  cat_default_21 = mm_default_43 = None
        split_with_sizes_default_10 = torch.ops.aten.split_with_sizes.default(add_tensor_43, [384, 384, 384], 1);  add_tensor_43 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:227 in forward, code: value_layer = self.transpose_for_scores(self.value_proj(hidden_states), self.num_attention_heads)
        getitem_82: "f32[64, 384]" = split_with_sizes_default_10[0]

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:225 in forward, code: query_layer = self.transpose_for_scores(self.query_proj(query_states), self.num_attention_heads)
        getitem_83: "f32[64, 384]" = split_with_sizes_default_10[1]

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:226 in forward, code: key_layer = self.transpose_for_scores(self.key_proj(hidden_states), self.num_attention_heads)
        getitem_84: "f32[64, 384]" = split_with_sizes_default_10[2];  split_with_sizes_default_10 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:311 in disentangled_attention_bias, code: c2p_att = torch.bmm(query_layer, pos_key_layer.transpose(-1, -2))
        permute_29: "f32[12, 64, 512]" = self._frozen_param216

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:331 in disentangled_attention_bias, code: p2c_att = torch.bmm(key_layer, pos_query_layer.transpose(-1, -2))
        permute_30: "f32[12, 64, 512]" = self._frozen_param218

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:50 in forward, code: hidden_states = self.dense(hidden_states)
        permute_33: "f32[384, 384]" = self._frozen_param219

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:225 in forward, code: query_layer = self.transpose_for_scores(self.query_proj(query_states), self.num_attention_heads)
        view_31: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_83, [2, 32, 384]);  getitem_83 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:182 in transpose_for_scores, code: x = x.view(new_x_shape)
        view_32: "f32[2, 32, 6, 64]" = torch.ops.aten.reshape.default(view_31, [2, 32, 6, -1]);  view_31 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:183 in transpose_for_scores, code: return x.permute(0, 2, 1, 3).contiguous().view(-1, x.size(1), x.size(-1))
        permute_19: "f32[2, 6, 32, 64]" = torch.ops.aten.permute.default(view_32, [0, 2, 1, 3]);  view_32 = None
        clone_6: "f32[2, 6, 32, 64]" = torch.ops.aten.clone.default(permute_19, memory_format = torch.contiguous_format);  permute_19 = None
        view_33: "f32[12, 32, 64]" = torch.ops.aten.reshape.default(clone_6, [-1, 32, 64]);  clone_6 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:226 in forward, code: key_layer = self.transpose_for_scores(self.key_proj(hidden_states), self.num_attention_heads)
        view_35: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_84, [2, 32, 384]);  getitem_84 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:182 in transpose_for_scores, code: x = x.view(new_x_shape)
        view_36: "f32[2, 32, 6, 64]" = torch.ops.aten.reshape.default(view_35, [2, 32, 6, -1]);  view_35 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:183 in transpose_for_scores, code: return x.permute(0, 2, 1, 3).contiguous().view(-1, x.size(1), x.size(-1))
        permute_21: "f32[2, 6, 32, 64]" = torch.ops.aten.permute.default(view_36, [0, 2, 1, 3]);  view_36 = None
        clone_7: "f32[2, 6, 32, 64]" = torch.ops.aten.clone.default(permute_21, memory_format = torch.contiguous_format);  permute_21 = None
        view_37: "f32[12, 32, 64]" = torch.ops.aten.reshape.default(clone_7, [-1, 32, 64]);  clone_7 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:237 in forward, code: attention_scores = torch.bmm(query_layer, key_layer.transpose(-1, -2) / scale.to(dtype=query_layer.dtype))
        permute_24: "f32[12, 64, 32]" = torch.ops.aten.permute.default(view_37, [0, 2, 1])
        div_6: "f32[12, 64, 32]" = torch.ops.aten.div.Tensor(permute_24, full_default_3);  permute_24 = None
        bmm_4: "f32[12, 32, 32]" = torch.ops.aten.bmm.default(view_33, div_6);  div_6 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:311 in disentangled_attention_bias, code: c2p_att = torch.bmm(query_layer, pos_key_layer.transpose(-1, -2))
        bmm_5: "f32[12, 32, 512]" = torch.ops.aten.bmm.default(view_33, permute_29);  view_33 = permute_29 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:313 in disentangled_attention_bias, code: c2p_att = torch.gather(
        gather_2: "f32[12, 32, 32]" = torch.ops.aten.gather.default(bmm_5, -1, expand);  bmm_5 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:318 in disentangled_attention_bias, code: score += c2p_att / scale.to(dtype=c2p_att.dtype)
        div_7: "f32[12, 32, 32]" = torch.ops.aten.div.Tensor(gather_2, full_default_3);  gather_2 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:331 in disentangled_attention_bias, code: p2c_att = torch.bmm(key_layer, pos_query_layer.transpose(-1, -2))
        bmm_6: "f32[12, 32, 512]" = torch.ops.aten.bmm.default(view_37, permute_30);  view_37 = permute_30 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:332 in disentangled_attention_bias, code: p2c_att = torch.gather(
        gather_3: "f32[12, 32, 32]" = torch.ops.aten.gather.default(bmm_6, -1, expand_1);  bmm_6 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:336 in disentangled_attention_bias, code: ).transpose(-1, -2)
        permute_31: "f32[12, 32, 32]" = torch.ops.aten.permute.default(gather_3, [0, 2, 1]);  gather_3 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:337 in disentangled_attention_bias, code: score += p2c_att / scale.to(dtype=p2c_att.dtype)
        div_8: "f32[12, 32, 32]" = torch.ops.aten.div.Tensor(permute_31, full_default_3);  permute_31 = None
        add_20: "f32[12, 32, 32]" = torch.ops.aten.add.Tensor(div_7, div_8);  div_7 = div_8 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:245 in forward, code: attention_scores = attention_scores + rel_att
        add_21: "f32[12, 32, 32]" = torch.ops.aten.add.Tensor(bmm_4, add_20);  bmm_4 = add_20 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:246 in forward, code: attention_scores = attention_scores.view(
        view_50: "f32[2, 6, 32, 32]" = torch.ops.aten.reshape.default(add_21, [-1, 6, 32, 32]);  add_21 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:251 in forward, code: attention_scores = attention_scores.masked_fill(~(attention_mask), torch.finfo(query_layer.dtype).min)
        where_3: "f32[2, 6, 32, 32]" = torch.ops.aten.where.self(full_default_6, full_default_7, view_50);  view_50 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_10 = torch.ops.prims.prepare_softmax_online.default(where_3, -1)

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:253 in forward, code: attention_probs = nn.functional.softmax(attention_scores, dim=-1)
        getitem_108: "f32[2, 6, 32, 1]" = prepare_softmax_online_default_10[0]
        getitem_109: "f32[2, 6, 32, 1]" = prepare_softmax_online_default_10[1];  prepare_softmax_online_default_10 = None
        sub_tensor_10: "f32[2, 6, 32, 32]" = torch.ops.aten.sub.Tensor(where_3, getitem_108);  where_3 = getitem_108 = None
        exp_default_10: "f32[2, 6, 32, 32]" = torch.ops.aten.exp.default(sub_tensor_10);  sub_tensor_10 = None
        div_9: "f32[2, 6, 32, 32]" = torch.ops.aten.div.Tensor(exp_default_10, getitem_109);  exp_default_10 = getitem_109 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:257 in forward, code: attention_probs.view(-1, attention_probs.size(-2), attention_probs.size(-1)), value_layer
        view_51: "f32[12, 32, 32]" = torch.ops.aten.reshape.default(div_9, [-1, 32, 32]);  div_9 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:227 in forward, code: value_layer = self.transpose_for_scores(self.value_proj(hidden_states), self.num_attention_heads)
        view_39: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_82, [2, 32, 384]);  getitem_82 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:182 in transpose_for_scores, code: x = x.view(new_x_shape)
        view_40: "f32[2, 32, 6, 64]" = torch.ops.aten.reshape.default(view_39, [2, 32, 6, -1]);  view_39 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:183 in transpose_for_scores, code: return x.permute(0, 2, 1, 3).contiguous().view(-1, x.size(1), x.size(-1))
        permute_23: "f32[2, 6, 32, 64]" = torch.ops.aten.permute.default(view_40, [0, 2, 1, 3]);  view_40 = None
        clone_8: "f32[2, 6, 32, 64]" = torch.ops.aten.clone.default(permute_23, memory_format = torch.contiguous_format);  permute_23 = None
        view_41: "f32[12, 32, 64]" = torch.ops.aten.reshape.default(clone_8, [-1, 32, 64]);  clone_8 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:256 in forward, code: context_layer = torch.bmm(
        bmm_7: "f32[12, 32, 64]" = torch.ops.aten.bmm.default(view_51, view_41);  view_51 = view_41 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:260 in forward, code: context_layer.view(-1, self.num_attention_heads, context_layer.size(-2), context_layer.size(-1))
        view_52: "f32[2, 6, 32, 64]" = torch.ops.aten.reshape.default(bmm_7, [-1, 6, 32, 64]);  bmm_7 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:261 in forward, code: .permute(0, 2, 1, 3)
        permute_32: "f32[2, 32, 6, 64]" = torch.ops.aten.permute.default(view_52, [0, 2, 1, 3]);  view_52 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:262 in forward, code: .contiguous()
        clone_11: "f32[2, 32, 6, 64]" = torch.ops.aten.clone.default(permute_32, memory_format = torch.contiguous_format);  permute_32 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:265 in forward, code: context_layer = context_layer.view(new_context_layer_shape)
        view_53: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(clone_11, [2, 32, -1]);  clone_11 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:50 in forward, code: hidden_states = self.dense(hidden_states)
        view_54: "f32[64, 384]" = torch.ops.aten.reshape.default(view_53, [64, 384]);  view_53 = None
        mm_default_42: "f32[64, 384]" = torch.ops.aten.mm.default(view_54, permute_33);  view_54 = permute_33 = None
        add_tensor_42: "f32[64, 384]" = torch.ops.aten.add.Tensor(arg29_1, mm_default_42);  arg29_1 = mm_default_42 = None
        view_55: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(add_tensor_42, [2, 32, 384]);  add_tensor_42 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:52 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_22: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(view_55, add_16);  view_55 = add_16 = None
        var_mean_4 = torch.ops.aten.var_mean.correction(add_22, [2], correction = 0, keepdim = True)
        getitem_8: "f32[2, 32, 1]" = var_mean_4[0]
        getitem_9: "f32[2, 32, 1]" = var_mean_4[1];  var_mean_4 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:388 in forward, code: hidden_states = self.dense(hidden_states)
        permute_34: "f32[384, 1536]" = self._frozen_param220

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:403 in forward, code: hidden_states = self.dense(hidden_states)
        permute_35: "f32[1536, 384]" = self._frozen_param221

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:52 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_7: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_22, getitem_9);  add_22 = getitem_9 = None
        add_23: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_8, 1e-07);  getitem_8 = None
        rsqrt_4: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_23);  add_23 = None
        mul_21: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub_7, rsqrt_4);  sub_7 = rsqrt_4 = None
        mul_22: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul_21, arg30_1);  mul_21 = arg30_1 = None
        add_24: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_22, arg31_1);  mul_22 = arg31_1 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:388 in forward, code: hidden_states = self.dense(hidden_states)
        view_56: "f32[64, 384]" = torch.ops.aten.reshape.default(add_24, [64, 384])
        mm_default_41: "f32[64, 1536]" = torch.ops.aten.mm.default(view_56, permute_34);  view_56 = permute_34 = None
        add_tensor_41: "f32[64, 1536]" = torch.ops.aten.add.Tensor(arg33_1, mm_default_41);  arg33_1 = mm_default_41 = None
        view_57: "f32[2, 32, 1536]" = torch.ops.aten.reshape.default(add_tensor_41, [2, 32, 1536]);  add_tensor_41 = None

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_23: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(view_57, 0.5)
        mul_24: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(view_57, 0.7071067811865476);  view_57 = None
        erf_1: "f32[2, 32, 1536]" = torch.ops.aten.erf.default(mul_24);  mul_24 = None
        add_25: "f32[2, 32, 1536]" = torch.ops.aten.add.Tensor(erf_1, 1);  erf_1 = None
        mul_25: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(mul_23, add_25);  mul_23 = add_25 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:403 in forward, code: hidden_states = self.dense(hidden_states)
        view_58: "f32[64, 1536]" = torch.ops.aten.reshape.default(mul_25, [64, 1536]);  mul_25 = None
        mm_default_40: "f32[64, 384]" = torch.ops.aten.mm.default(view_58, permute_35);  view_58 = permute_35 = None
        add_tensor_40: "f32[64, 384]" = torch.ops.aten.add.Tensor(arg35_1, mm_default_40);  arg35_1 = mm_default_40 = None
        view_59: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(add_tensor_40, [2, 32, 384]);  add_tensor_40 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:405 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_26: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(view_59, add_24);  view_59 = add_24 = None
        var_mean_5 = torch.ops.aten.var_mean.correction(add_26, [2], correction = 0, keepdim = True)
        getitem_10: "f32[2, 32, 1]" = var_mean_5[0]
        getitem_11: "f32[2, 32, 1]" = var_mean_5[1];  var_mean_5 = None

        # No stacktrace found for following nodes
        cat_default_19: "f32[1152]" = self._frozen_param336
        cat_default_18: "f32[384, 1152]" = self._frozen_param337

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:405 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_8: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_26, getitem_11);  add_26 = getitem_11 = None
        add_27: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_10, 1e-07);  getitem_10 = None
        rsqrt_5: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_27);  add_27 = None
        mul_26: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub_8, rsqrt_5);  sub_8 = rsqrt_5 = None
        mul_27: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul_26, arg36_1);  mul_26 = arg36_1 = None
        add_28: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_27, arg37_1);  mul_27 = arg37_1 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:225 in forward, code: query_layer = self.transpose_for_scores(self.query_proj(query_states), self.num_attention_heads)
        view_60: "f32[64, 384]" = torch.ops.aten.reshape.default(add_28, [64, 384])

        # No stacktrace found for following nodes
        mm_default_39: "f32[64, 1152]" = torch.ops.aten.mm.default(view_60, cat_default_18);  view_60 = cat_default_18 = None
        add_tensor_39: "f32[64, 1152]" = torch.ops.aten.add.Tensor(cat_default_19, mm_default_39);  cat_default_19 = mm_default_39 = None
        split_with_sizes_default_9 = torch.ops.aten.split_with_sizes.default(add_tensor_39, [384, 384, 384], 1);  add_tensor_39 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:227 in forward, code: value_layer = self.transpose_for_scores(self.value_proj(hidden_states), self.num_attention_heads)
        getitem_79: "f32[64, 384]" = split_with_sizes_default_9[0]

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:225 in forward, code: query_layer = self.transpose_for_scores(self.query_proj(query_states), self.num_attention_heads)
        getitem_80: "f32[64, 384]" = split_with_sizes_default_9[1]

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:226 in forward, code: key_layer = self.transpose_for_scores(self.key_proj(hidden_states), self.num_attention_heads)
        getitem_81: "f32[64, 384]" = split_with_sizes_default_9[2];  split_with_sizes_default_9 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:311 in disentangled_attention_bias, code: c2p_att = torch.bmm(query_layer, pos_key_layer.transpose(-1, -2))
        permute_47: "f32[12, 64, 512]" = self._frozen_param227

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:331 in disentangled_attention_bias, code: p2c_att = torch.bmm(key_layer, pos_query_layer.transpose(-1, -2))
        permute_48: "f32[12, 64, 512]" = self._frozen_param229

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:50 in forward, code: hidden_states = self.dense(hidden_states)
        permute_51: "f32[384, 384]" = self._frozen_param230

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:225 in forward, code: query_layer = self.transpose_for_scores(self.query_proj(query_states), self.num_attention_heads)
        view_61: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_80, [2, 32, 384]);  getitem_80 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:182 in transpose_for_scores, code: x = x.view(new_x_shape)
        view_62: "f32[2, 32, 6, 64]" = torch.ops.aten.reshape.default(view_61, [2, 32, 6, -1]);  view_61 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:183 in transpose_for_scores, code: return x.permute(0, 2, 1, 3).contiguous().view(-1, x.size(1), x.size(-1))
        permute_37: "f32[2, 6, 32, 64]" = torch.ops.aten.permute.default(view_62, [0, 2, 1, 3]);  view_62 = None
        clone_12: "f32[2, 6, 32, 64]" = torch.ops.aten.clone.default(permute_37, memory_format = torch.contiguous_format);  permute_37 = None
        view_63: "f32[12, 32, 64]" = torch.ops.aten.reshape.default(clone_12, [-1, 32, 64]);  clone_12 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:226 in forward, code: key_layer = self.transpose_for_scores(self.key_proj(hidden_states), self.num_attention_heads)
        view_65: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_81, [2, 32, 384]);  getitem_81 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:182 in transpose_for_scores, code: x = x.view(new_x_shape)
        view_66: "f32[2, 32, 6, 64]" = torch.ops.aten.reshape.default(view_65, [2, 32, 6, -1]);  view_65 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:183 in transpose_for_scores, code: return x.permute(0, 2, 1, 3).contiguous().view(-1, x.size(1), x.size(-1))
        permute_39: "f32[2, 6, 32, 64]" = torch.ops.aten.permute.default(view_66, [0, 2, 1, 3]);  view_66 = None
        clone_13: "f32[2, 6, 32, 64]" = torch.ops.aten.clone.default(permute_39, memory_format = torch.contiguous_format);  permute_39 = None
        view_67: "f32[12, 32, 64]" = torch.ops.aten.reshape.default(clone_13, [-1, 32, 64]);  clone_13 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:237 in forward, code: attention_scores = torch.bmm(query_layer, key_layer.transpose(-1, -2) / scale.to(dtype=query_layer.dtype))
        permute_42: "f32[12, 64, 32]" = torch.ops.aten.permute.default(view_67, [0, 2, 1])
        div_10: "f32[12, 64, 32]" = torch.ops.aten.div.Tensor(permute_42, full_default_3);  permute_42 = None
        bmm_8: "f32[12, 32, 32]" = torch.ops.aten.bmm.default(view_63, div_10);  div_10 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:311 in disentangled_attention_bias, code: c2p_att = torch.bmm(query_layer, pos_key_layer.transpose(-1, -2))
        bmm_9: "f32[12, 32, 512]" = torch.ops.aten.bmm.default(view_63, permute_47);  view_63 = permute_47 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:313 in disentangled_attention_bias, code: c2p_att = torch.gather(
        gather_4: "f32[12, 32, 32]" = torch.ops.aten.gather.default(bmm_9, -1, expand);  bmm_9 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:318 in disentangled_attention_bias, code: score += c2p_att / scale.to(dtype=c2p_att.dtype)
        div_11: "f32[12, 32, 32]" = torch.ops.aten.div.Tensor(gather_4, full_default_3);  gather_4 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:331 in disentangled_attention_bias, code: p2c_att = torch.bmm(key_layer, pos_query_layer.transpose(-1, -2))
        bmm_10: "f32[12, 32, 512]" = torch.ops.aten.bmm.default(view_67, permute_48);  view_67 = permute_48 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:332 in disentangled_attention_bias, code: p2c_att = torch.gather(
        gather_5: "f32[12, 32, 32]" = torch.ops.aten.gather.default(bmm_10, -1, expand_1);  bmm_10 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:336 in disentangled_attention_bias, code: ).transpose(-1, -2)
        permute_49: "f32[12, 32, 32]" = torch.ops.aten.permute.default(gather_5, [0, 2, 1]);  gather_5 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:337 in disentangled_attention_bias, code: score += p2c_att / scale.to(dtype=p2c_att.dtype)
        div_12: "f32[12, 32, 32]" = torch.ops.aten.div.Tensor(permute_49, full_default_3);  permute_49 = None
        add_32: "f32[12, 32, 32]" = torch.ops.aten.add.Tensor(div_11, div_12);  div_11 = div_12 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:245 in forward, code: attention_scores = attention_scores + rel_att
        add_33: "f32[12, 32, 32]" = torch.ops.aten.add.Tensor(bmm_8, add_32);  bmm_8 = add_32 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:246 in forward, code: attention_scores = attention_scores.view(
        view_80: "f32[2, 6, 32, 32]" = torch.ops.aten.reshape.default(add_33, [-1, 6, 32, 32]);  add_33 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:251 in forward, code: attention_scores = attention_scores.masked_fill(~(attention_mask), torch.finfo(query_layer.dtype).min)
        where_4: "f32[2, 6, 32, 32]" = torch.ops.aten.where.self(full_default_6, full_default_7, view_80);  view_80 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_9 = torch.ops.prims.prepare_softmax_online.default(where_4, -1)

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:253 in forward, code: attention_probs = nn.functional.softmax(attention_scores, dim=-1)
        getitem_106: "f32[2, 6, 32, 1]" = prepare_softmax_online_default_9[0]
        getitem_107: "f32[2, 6, 32, 1]" = prepare_softmax_online_default_9[1];  prepare_softmax_online_default_9 = None
        sub_tensor_9: "f32[2, 6, 32, 32]" = torch.ops.aten.sub.Tensor(where_4, getitem_106);  where_4 = getitem_106 = None
        exp_default_9: "f32[2, 6, 32, 32]" = torch.ops.aten.exp.default(sub_tensor_9);  sub_tensor_9 = None
        div_13: "f32[2, 6, 32, 32]" = torch.ops.aten.div.Tensor(exp_default_9, getitem_107);  exp_default_9 = getitem_107 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:257 in forward, code: attention_probs.view(-1, attention_probs.size(-2), attention_probs.size(-1)), value_layer
        view_81: "f32[12, 32, 32]" = torch.ops.aten.reshape.default(div_13, [-1, 32, 32]);  div_13 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:227 in forward, code: value_layer = self.transpose_for_scores(self.value_proj(hidden_states), self.num_attention_heads)
        view_69: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_79, [2, 32, 384]);  getitem_79 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:182 in transpose_for_scores, code: x = x.view(new_x_shape)
        view_70: "f32[2, 32, 6, 64]" = torch.ops.aten.reshape.default(view_69, [2, 32, 6, -1]);  view_69 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:183 in transpose_for_scores, code: return x.permute(0, 2, 1, 3).contiguous().view(-1, x.size(1), x.size(-1))
        permute_41: "f32[2, 6, 32, 64]" = torch.ops.aten.permute.default(view_70, [0, 2, 1, 3]);  view_70 = None
        clone_14: "f32[2, 6, 32, 64]" = torch.ops.aten.clone.default(permute_41, memory_format = torch.contiguous_format);  permute_41 = None
        view_71: "f32[12, 32, 64]" = torch.ops.aten.reshape.default(clone_14, [-1, 32, 64]);  clone_14 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:256 in forward, code: context_layer = torch.bmm(
        bmm_11: "f32[12, 32, 64]" = torch.ops.aten.bmm.default(view_81, view_71);  view_81 = view_71 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:260 in forward, code: context_layer.view(-1, self.num_attention_heads, context_layer.size(-2), context_layer.size(-1))
        view_82: "f32[2, 6, 32, 64]" = torch.ops.aten.reshape.default(bmm_11, [-1, 6, 32, 64]);  bmm_11 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:261 in forward, code: .permute(0, 2, 1, 3)
        permute_50: "f32[2, 32, 6, 64]" = torch.ops.aten.permute.default(view_82, [0, 2, 1, 3]);  view_82 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:262 in forward, code: .contiguous()
        clone_17: "f32[2, 32, 6, 64]" = torch.ops.aten.clone.default(permute_50, memory_format = torch.contiguous_format);  permute_50 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:265 in forward, code: context_layer = context_layer.view(new_context_layer_shape)
        view_83: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(clone_17, [2, 32, -1]);  clone_17 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:50 in forward, code: hidden_states = self.dense(hidden_states)
        view_84: "f32[64, 384]" = torch.ops.aten.reshape.default(view_83, [64, 384]);  view_83 = None
        mm_default_38: "f32[64, 384]" = torch.ops.aten.mm.default(view_84, permute_51);  view_84 = permute_51 = None
        add_tensor_38: "f32[64, 384]" = torch.ops.aten.add.Tensor(arg45_1, mm_default_38);  arg45_1 = mm_default_38 = None
        view_85: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(add_tensor_38, [2, 32, 384]);  add_tensor_38 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:52 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_34: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(view_85, add_28);  view_85 = add_28 = None
        var_mean_6 = torch.ops.aten.var_mean.correction(add_34, [2], correction = 0, keepdim = True)
        getitem_12: "f32[2, 32, 1]" = var_mean_6[0]
        getitem_13: "f32[2, 32, 1]" = var_mean_6[1];  var_mean_6 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:388 in forward, code: hidden_states = self.dense(hidden_states)
        permute_52: "f32[384, 1536]" = self._frozen_param231

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:403 in forward, code: hidden_states = self.dense(hidden_states)
        permute_53: "f32[1536, 384]" = self._frozen_param232

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:52 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_10: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_34, getitem_13);  add_34 = getitem_13 = None
        add_35: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_12, 1e-07);  getitem_12 = None
        rsqrt_6: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_35);  add_35 = None
        mul_31: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub_10, rsqrt_6);  sub_10 = rsqrt_6 = None
        mul_32: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul_31, arg46_1);  mul_31 = arg46_1 = None
        add_36: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_32, arg47_1);  mul_32 = arg47_1 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:388 in forward, code: hidden_states = self.dense(hidden_states)
        view_86: "f32[64, 384]" = torch.ops.aten.reshape.default(add_36, [64, 384])
        mm_default_37: "f32[64, 1536]" = torch.ops.aten.mm.default(view_86, permute_52);  view_86 = permute_52 = None
        add_tensor_37: "f32[64, 1536]" = torch.ops.aten.add.Tensor(arg49_1, mm_default_37);  arg49_1 = mm_default_37 = None
        view_87: "f32[2, 32, 1536]" = torch.ops.aten.reshape.default(add_tensor_37, [2, 32, 1536]);  add_tensor_37 = None

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_33: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(view_87, 0.5)
        mul_34: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(view_87, 0.7071067811865476);  view_87 = None
        erf_2: "f32[2, 32, 1536]" = torch.ops.aten.erf.default(mul_34);  mul_34 = None
        add_37: "f32[2, 32, 1536]" = torch.ops.aten.add.Tensor(erf_2, 1);  erf_2 = None
        mul_35: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(mul_33, add_37);  mul_33 = add_37 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:403 in forward, code: hidden_states = self.dense(hidden_states)
        view_88: "f32[64, 1536]" = torch.ops.aten.reshape.default(mul_35, [64, 1536]);  mul_35 = None
        mm_default_36: "f32[64, 384]" = torch.ops.aten.mm.default(view_88, permute_53);  view_88 = permute_53 = None
        add_tensor_36: "f32[64, 384]" = torch.ops.aten.add.Tensor(arg51_1, mm_default_36);  arg51_1 = mm_default_36 = None
        view_89: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(add_tensor_36, [2, 32, 384]);  add_tensor_36 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:405 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_38: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(view_89, add_36);  view_89 = add_36 = None
        var_mean_7 = torch.ops.aten.var_mean.correction(add_38, [2], correction = 0, keepdim = True)
        getitem_14: "f32[2, 32, 1]" = var_mean_7[0]
        getitem_15: "f32[2, 32, 1]" = var_mean_7[1];  var_mean_7 = None

        # No stacktrace found for following nodes
        cat_default_17: "f32[1152]" = self._frozen_param338
        cat_default_16: "f32[384, 1152]" = self._frozen_param339

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:405 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_11: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_38, getitem_15);  add_38 = getitem_15 = None
        add_39: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_14, 1e-07);  getitem_14 = None
        rsqrt_7: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_39);  add_39 = None
        mul_36: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub_11, rsqrt_7);  sub_11 = rsqrt_7 = None
        mul_37: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul_36, arg52_1);  mul_36 = arg52_1 = None
        add_40: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_37, arg53_1);  mul_37 = arg53_1 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:225 in forward, code: query_layer = self.transpose_for_scores(self.query_proj(query_states), self.num_attention_heads)
        view_90: "f32[64, 384]" = torch.ops.aten.reshape.default(add_40, [64, 384])

        # No stacktrace found for following nodes
        mm_default_35: "f32[64, 1152]" = torch.ops.aten.mm.default(view_90, cat_default_16);  view_90 = cat_default_16 = None
        add_tensor_35: "f32[64, 1152]" = torch.ops.aten.add.Tensor(cat_default_17, mm_default_35);  cat_default_17 = mm_default_35 = None
        split_with_sizes_default_8 = torch.ops.aten.split_with_sizes.default(add_tensor_35, [384, 384, 384], 1);  add_tensor_35 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:227 in forward, code: value_layer = self.transpose_for_scores(self.value_proj(hidden_states), self.num_attention_heads)
        getitem_76: "f32[64, 384]" = split_with_sizes_default_8[0]

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:225 in forward, code: query_layer = self.transpose_for_scores(self.query_proj(query_states), self.num_attention_heads)
        getitem_77: "f32[64, 384]" = split_with_sizes_default_8[1]

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:226 in forward, code: key_layer = self.transpose_for_scores(self.key_proj(hidden_states), self.num_attention_heads)
        getitem_78: "f32[64, 384]" = split_with_sizes_default_8[2];  split_with_sizes_default_8 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:311 in disentangled_attention_bias, code: c2p_att = torch.bmm(query_layer, pos_key_layer.transpose(-1, -2))
        permute_65: "f32[12, 64, 512]" = self._frozen_param238

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:331 in disentangled_attention_bias, code: p2c_att = torch.bmm(key_layer, pos_query_layer.transpose(-1, -2))
        permute_66: "f32[12, 64, 512]" = self._frozen_param240

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:50 in forward, code: hidden_states = self.dense(hidden_states)
        permute_69: "f32[384, 384]" = self._frozen_param241

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:225 in forward, code: query_layer = self.transpose_for_scores(self.query_proj(query_states), self.num_attention_heads)
        view_91: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_77, [2, 32, 384]);  getitem_77 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:182 in transpose_for_scores, code: x = x.view(new_x_shape)
        view_92: "f32[2, 32, 6, 64]" = torch.ops.aten.reshape.default(view_91, [2, 32, 6, -1]);  view_91 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:183 in transpose_for_scores, code: return x.permute(0, 2, 1, 3).contiguous().view(-1, x.size(1), x.size(-1))
        permute_55: "f32[2, 6, 32, 64]" = torch.ops.aten.permute.default(view_92, [0, 2, 1, 3]);  view_92 = None
        clone_18: "f32[2, 6, 32, 64]" = torch.ops.aten.clone.default(permute_55, memory_format = torch.contiguous_format);  permute_55 = None
        view_93: "f32[12, 32, 64]" = torch.ops.aten.reshape.default(clone_18, [-1, 32, 64]);  clone_18 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:226 in forward, code: key_layer = self.transpose_for_scores(self.key_proj(hidden_states), self.num_attention_heads)
        view_95: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_78, [2, 32, 384]);  getitem_78 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:182 in transpose_for_scores, code: x = x.view(new_x_shape)
        view_96: "f32[2, 32, 6, 64]" = torch.ops.aten.reshape.default(view_95, [2, 32, 6, -1]);  view_95 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:183 in transpose_for_scores, code: return x.permute(0, 2, 1, 3).contiguous().view(-1, x.size(1), x.size(-1))
        permute_57: "f32[2, 6, 32, 64]" = torch.ops.aten.permute.default(view_96, [0, 2, 1, 3]);  view_96 = None
        clone_19: "f32[2, 6, 32, 64]" = torch.ops.aten.clone.default(permute_57, memory_format = torch.contiguous_format);  permute_57 = None
        view_97: "f32[12, 32, 64]" = torch.ops.aten.reshape.default(clone_19, [-1, 32, 64]);  clone_19 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:237 in forward, code: attention_scores = torch.bmm(query_layer, key_layer.transpose(-1, -2) / scale.to(dtype=query_layer.dtype))
        permute_60: "f32[12, 64, 32]" = torch.ops.aten.permute.default(view_97, [0, 2, 1])
        div_14: "f32[12, 64, 32]" = torch.ops.aten.div.Tensor(permute_60, full_default_3);  permute_60 = None
        bmm_12: "f32[12, 32, 32]" = torch.ops.aten.bmm.default(view_93, div_14);  div_14 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:311 in disentangled_attention_bias, code: c2p_att = torch.bmm(query_layer, pos_key_layer.transpose(-1, -2))
        bmm_13: "f32[12, 32, 512]" = torch.ops.aten.bmm.default(view_93, permute_65);  view_93 = permute_65 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:313 in disentangled_attention_bias, code: c2p_att = torch.gather(
        gather_6: "f32[12, 32, 32]" = torch.ops.aten.gather.default(bmm_13, -1, expand);  bmm_13 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:318 in disentangled_attention_bias, code: score += c2p_att / scale.to(dtype=c2p_att.dtype)
        div_15: "f32[12, 32, 32]" = torch.ops.aten.div.Tensor(gather_6, full_default_3);  gather_6 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:331 in disentangled_attention_bias, code: p2c_att = torch.bmm(key_layer, pos_query_layer.transpose(-1, -2))
        bmm_14: "f32[12, 32, 512]" = torch.ops.aten.bmm.default(view_97, permute_66);  view_97 = permute_66 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:332 in disentangled_attention_bias, code: p2c_att = torch.gather(
        gather_7: "f32[12, 32, 32]" = torch.ops.aten.gather.default(bmm_14, -1, expand_1);  bmm_14 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:336 in disentangled_attention_bias, code: ).transpose(-1, -2)
        permute_67: "f32[12, 32, 32]" = torch.ops.aten.permute.default(gather_7, [0, 2, 1]);  gather_7 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:337 in disentangled_attention_bias, code: score += p2c_att / scale.to(dtype=p2c_att.dtype)
        div_16: "f32[12, 32, 32]" = torch.ops.aten.div.Tensor(permute_67, full_default_3);  permute_67 = None
        add_44: "f32[12, 32, 32]" = torch.ops.aten.add.Tensor(div_15, div_16);  div_15 = div_16 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:245 in forward, code: attention_scores = attention_scores + rel_att
        add_45: "f32[12, 32, 32]" = torch.ops.aten.add.Tensor(bmm_12, add_44);  bmm_12 = add_44 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:246 in forward, code: attention_scores = attention_scores.view(
        view_110: "f32[2, 6, 32, 32]" = torch.ops.aten.reshape.default(add_45, [-1, 6, 32, 32]);  add_45 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:251 in forward, code: attention_scores = attention_scores.masked_fill(~(attention_mask), torch.finfo(query_layer.dtype).min)
        where_5: "f32[2, 6, 32, 32]" = torch.ops.aten.where.self(full_default_6, full_default_7, view_110);  view_110 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_8 = torch.ops.prims.prepare_softmax_online.default(where_5, -1)

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:253 in forward, code: attention_probs = nn.functional.softmax(attention_scores, dim=-1)
        getitem_104: "f32[2, 6, 32, 1]" = prepare_softmax_online_default_8[0]
        getitem_105: "f32[2, 6, 32, 1]" = prepare_softmax_online_default_8[1];  prepare_softmax_online_default_8 = None
        sub_tensor_8: "f32[2, 6, 32, 32]" = torch.ops.aten.sub.Tensor(where_5, getitem_104);  where_5 = getitem_104 = None
        exp_default_8: "f32[2, 6, 32, 32]" = torch.ops.aten.exp.default(sub_tensor_8);  sub_tensor_8 = None
        div_17: "f32[2, 6, 32, 32]" = torch.ops.aten.div.Tensor(exp_default_8, getitem_105);  exp_default_8 = getitem_105 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:257 in forward, code: attention_probs.view(-1, attention_probs.size(-2), attention_probs.size(-1)), value_layer
        view_111: "f32[12, 32, 32]" = torch.ops.aten.reshape.default(div_17, [-1, 32, 32]);  div_17 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:227 in forward, code: value_layer = self.transpose_for_scores(self.value_proj(hidden_states), self.num_attention_heads)
        view_99: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_76, [2, 32, 384]);  getitem_76 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:182 in transpose_for_scores, code: x = x.view(new_x_shape)
        view_100: "f32[2, 32, 6, 64]" = torch.ops.aten.reshape.default(view_99, [2, 32, 6, -1]);  view_99 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:183 in transpose_for_scores, code: return x.permute(0, 2, 1, 3).contiguous().view(-1, x.size(1), x.size(-1))
        permute_59: "f32[2, 6, 32, 64]" = torch.ops.aten.permute.default(view_100, [0, 2, 1, 3]);  view_100 = None
        clone_20: "f32[2, 6, 32, 64]" = torch.ops.aten.clone.default(permute_59, memory_format = torch.contiguous_format);  permute_59 = None
        view_101: "f32[12, 32, 64]" = torch.ops.aten.reshape.default(clone_20, [-1, 32, 64]);  clone_20 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:256 in forward, code: context_layer = torch.bmm(
        bmm_15: "f32[12, 32, 64]" = torch.ops.aten.bmm.default(view_111, view_101);  view_111 = view_101 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:260 in forward, code: context_layer.view(-1, self.num_attention_heads, context_layer.size(-2), context_layer.size(-1))
        view_112: "f32[2, 6, 32, 64]" = torch.ops.aten.reshape.default(bmm_15, [-1, 6, 32, 64]);  bmm_15 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:261 in forward, code: .permute(0, 2, 1, 3)
        permute_68: "f32[2, 32, 6, 64]" = torch.ops.aten.permute.default(view_112, [0, 2, 1, 3]);  view_112 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:262 in forward, code: .contiguous()
        clone_23: "f32[2, 32, 6, 64]" = torch.ops.aten.clone.default(permute_68, memory_format = torch.contiguous_format);  permute_68 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:265 in forward, code: context_layer = context_layer.view(new_context_layer_shape)
        view_113: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(clone_23, [2, 32, -1]);  clone_23 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:50 in forward, code: hidden_states = self.dense(hidden_states)
        view_114: "f32[64, 384]" = torch.ops.aten.reshape.default(view_113, [64, 384]);  view_113 = None
        mm_default_34: "f32[64, 384]" = torch.ops.aten.mm.default(view_114, permute_69);  view_114 = permute_69 = None
        add_tensor_34: "f32[64, 384]" = torch.ops.aten.add.Tensor(arg61_1, mm_default_34);  arg61_1 = mm_default_34 = None
        view_115: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(add_tensor_34, [2, 32, 384]);  add_tensor_34 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:52 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_46: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(view_115, add_40);  view_115 = add_40 = None
        var_mean_8 = torch.ops.aten.var_mean.correction(add_46, [2], correction = 0, keepdim = True)
        getitem_16: "f32[2, 32, 1]" = var_mean_8[0]
        getitem_17: "f32[2, 32, 1]" = var_mean_8[1];  var_mean_8 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:388 in forward, code: hidden_states = self.dense(hidden_states)
        permute_70: "f32[384, 1536]" = self._frozen_param242

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:403 in forward, code: hidden_states = self.dense(hidden_states)
        permute_71: "f32[1536, 384]" = self._frozen_param243

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:52 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_13: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_46, getitem_17);  add_46 = getitem_17 = None
        add_47: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_16, 1e-07);  getitem_16 = None
        rsqrt_8: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_47);  add_47 = None
        mul_41: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub_13, rsqrt_8);  sub_13 = rsqrt_8 = None
        mul_42: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul_41, arg62_1);  mul_41 = arg62_1 = None
        add_48: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_42, arg63_1);  mul_42 = arg63_1 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:388 in forward, code: hidden_states = self.dense(hidden_states)
        view_116: "f32[64, 384]" = torch.ops.aten.reshape.default(add_48, [64, 384])
        mm_default_33: "f32[64, 1536]" = torch.ops.aten.mm.default(view_116, permute_70);  view_116 = permute_70 = None
        add_tensor_33: "f32[64, 1536]" = torch.ops.aten.add.Tensor(arg65_1, mm_default_33);  arg65_1 = mm_default_33 = None
        view_117: "f32[2, 32, 1536]" = torch.ops.aten.reshape.default(add_tensor_33, [2, 32, 1536]);  add_tensor_33 = None

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_43: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(view_117, 0.5)
        mul_44: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(view_117, 0.7071067811865476);  view_117 = None
        erf_3: "f32[2, 32, 1536]" = torch.ops.aten.erf.default(mul_44);  mul_44 = None
        add_49: "f32[2, 32, 1536]" = torch.ops.aten.add.Tensor(erf_3, 1);  erf_3 = None
        mul_45: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(mul_43, add_49);  mul_43 = add_49 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:403 in forward, code: hidden_states = self.dense(hidden_states)
        view_118: "f32[64, 1536]" = torch.ops.aten.reshape.default(mul_45, [64, 1536]);  mul_45 = None
        mm_default_32: "f32[64, 384]" = torch.ops.aten.mm.default(view_118, permute_71);  view_118 = permute_71 = None
        add_tensor_32: "f32[64, 384]" = torch.ops.aten.add.Tensor(arg67_1, mm_default_32);  arg67_1 = mm_default_32 = None
        view_119: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(add_tensor_32, [2, 32, 384]);  add_tensor_32 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:405 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_50: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(view_119, add_48);  view_119 = add_48 = None
        var_mean_9 = torch.ops.aten.var_mean.correction(add_50, [2], correction = 0, keepdim = True)
        getitem_18: "f32[2, 32, 1]" = var_mean_9[0]
        getitem_19: "f32[2, 32, 1]" = var_mean_9[1];  var_mean_9 = None

        # No stacktrace found for following nodes
        cat_default_15: "f32[1152]" = self._frozen_param340
        cat_default_14: "f32[384, 1152]" = self._frozen_param341

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:405 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_14: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_50, getitem_19);  add_50 = getitem_19 = None
        add_51: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_18, 1e-07);  getitem_18 = None
        rsqrt_9: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_51);  add_51 = None
        mul_46: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub_14, rsqrt_9);  sub_14 = rsqrt_9 = None
        mul_47: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul_46, arg68_1);  mul_46 = arg68_1 = None
        add_52: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_47, arg69_1);  mul_47 = arg69_1 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:225 in forward, code: query_layer = self.transpose_for_scores(self.query_proj(query_states), self.num_attention_heads)
        view_120: "f32[64, 384]" = torch.ops.aten.reshape.default(add_52, [64, 384])

        # No stacktrace found for following nodes
        mm_default_31: "f32[64, 1152]" = torch.ops.aten.mm.default(view_120, cat_default_14);  view_120 = cat_default_14 = None
        add_tensor_31: "f32[64, 1152]" = torch.ops.aten.add.Tensor(cat_default_15, mm_default_31);  cat_default_15 = mm_default_31 = None
        split_with_sizes_default_7 = torch.ops.aten.split_with_sizes.default(add_tensor_31, [384, 384, 384], 1);  add_tensor_31 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:227 in forward, code: value_layer = self.transpose_for_scores(self.value_proj(hidden_states), self.num_attention_heads)
        getitem_73: "f32[64, 384]" = split_with_sizes_default_7[0]

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:225 in forward, code: query_layer = self.transpose_for_scores(self.query_proj(query_states), self.num_attention_heads)
        getitem_74: "f32[64, 384]" = split_with_sizes_default_7[1]

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:226 in forward, code: key_layer = self.transpose_for_scores(self.key_proj(hidden_states), self.num_attention_heads)
        getitem_75: "f32[64, 384]" = split_with_sizes_default_7[2];  split_with_sizes_default_7 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:311 in disentangled_attention_bias, code: c2p_att = torch.bmm(query_layer, pos_key_layer.transpose(-1, -2))
        permute_83: "f32[12, 64, 512]" = self._frozen_param249

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:331 in disentangled_attention_bias, code: p2c_att = torch.bmm(key_layer, pos_query_layer.transpose(-1, -2))
        permute_84: "f32[12, 64, 512]" = self._frozen_param251

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:50 in forward, code: hidden_states = self.dense(hidden_states)
        permute_87: "f32[384, 384]" = self._frozen_param252

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:225 in forward, code: query_layer = self.transpose_for_scores(self.query_proj(query_states), self.num_attention_heads)
        view_121: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_74, [2, 32, 384]);  getitem_74 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:182 in transpose_for_scores, code: x = x.view(new_x_shape)
        view_122: "f32[2, 32, 6, 64]" = torch.ops.aten.reshape.default(view_121, [2, 32, 6, -1]);  view_121 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:183 in transpose_for_scores, code: return x.permute(0, 2, 1, 3).contiguous().view(-1, x.size(1), x.size(-1))
        permute_73: "f32[2, 6, 32, 64]" = torch.ops.aten.permute.default(view_122, [0, 2, 1, 3]);  view_122 = None
        clone_24: "f32[2, 6, 32, 64]" = torch.ops.aten.clone.default(permute_73, memory_format = torch.contiguous_format);  permute_73 = None
        view_123: "f32[12, 32, 64]" = torch.ops.aten.reshape.default(clone_24, [-1, 32, 64]);  clone_24 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:226 in forward, code: key_layer = self.transpose_for_scores(self.key_proj(hidden_states), self.num_attention_heads)
        view_125: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_75, [2, 32, 384]);  getitem_75 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:182 in transpose_for_scores, code: x = x.view(new_x_shape)
        view_126: "f32[2, 32, 6, 64]" = torch.ops.aten.reshape.default(view_125, [2, 32, 6, -1]);  view_125 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:183 in transpose_for_scores, code: return x.permute(0, 2, 1, 3).contiguous().view(-1, x.size(1), x.size(-1))
        permute_75: "f32[2, 6, 32, 64]" = torch.ops.aten.permute.default(view_126, [0, 2, 1, 3]);  view_126 = None
        clone_25: "f32[2, 6, 32, 64]" = torch.ops.aten.clone.default(permute_75, memory_format = torch.contiguous_format);  permute_75 = None
        view_127: "f32[12, 32, 64]" = torch.ops.aten.reshape.default(clone_25, [-1, 32, 64]);  clone_25 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:237 in forward, code: attention_scores = torch.bmm(query_layer, key_layer.transpose(-1, -2) / scale.to(dtype=query_layer.dtype))
        permute_78: "f32[12, 64, 32]" = torch.ops.aten.permute.default(view_127, [0, 2, 1])
        div_18: "f32[12, 64, 32]" = torch.ops.aten.div.Tensor(permute_78, full_default_3);  permute_78 = None
        bmm_16: "f32[12, 32, 32]" = torch.ops.aten.bmm.default(view_123, div_18);  div_18 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:311 in disentangled_attention_bias, code: c2p_att = torch.bmm(query_layer, pos_key_layer.transpose(-1, -2))
        bmm_17: "f32[12, 32, 512]" = torch.ops.aten.bmm.default(view_123, permute_83);  view_123 = permute_83 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:313 in disentangled_attention_bias, code: c2p_att = torch.gather(
        gather_8: "f32[12, 32, 32]" = torch.ops.aten.gather.default(bmm_17, -1, expand);  bmm_17 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:318 in disentangled_attention_bias, code: score += c2p_att / scale.to(dtype=c2p_att.dtype)
        div_19: "f32[12, 32, 32]" = torch.ops.aten.div.Tensor(gather_8, full_default_3);  gather_8 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:331 in disentangled_attention_bias, code: p2c_att = torch.bmm(key_layer, pos_query_layer.transpose(-1, -2))
        bmm_18: "f32[12, 32, 512]" = torch.ops.aten.bmm.default(view_127, permute_84);  view_127 = permute_84 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:332 in disentangled_attention_bias, code: p2c_att = torch.gather(
        gather_9: "f32[12, 32, 32]" = torch.ops.aten.gather.default(bmm_18, -1, expand_1);  bmm_18 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:336 in disentangled_attention_bias, code: ).transpose(-1, -2)
        permute_85: "f32[12, 32, 32]" = torch.ops.aten.permute.default(gather_9, [0, 2, 1]);  gather_9 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:337 in disentangled_attention_bias, code: score += p2c_att / scale.to(dtype=p2c_att.dtype)
        div_20: "f32[12, 32, 32]" = torch.ops.aten.div.Tensor(permute_85, full_default_3);  permute_85 = None
        add_56: "f32[12, 32, 32]" = torch.ops.aten.add.Tensor(div_19, div_20);  div_19 = div_20 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:245 in forward, code: attention_scores = attention_scores + rel_att
        add_57: "f32[12, 32, 32]" = torch.ops.aten.add.Tensor(bmm_16, add_56);  bmm_16 = add_56 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:246 in forward, code: attention_scores = attention_scores.view(
        view_140: "f32[2, 6, 32, 32]" = torch.ops.aten.reshape.default(add_57, [-1, 6, 32, 32]);  add_57 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:251 in forward, code: attention_scores = attention_scores.masked_fill(~(attention_mask), torch.finfo(query_layer.dtype).min)
        where_6: "f32[2, 6, 32, 32]" = torch.ops.aten.where.self(full_default_6, full_default_7, view_140);  view_140 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_7 = torch.ops.prims.prepare_softmax_online.default(where_6, -1)

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:253 in forward, code: attention_probs = nn.functional.softmax(attention_scores, dim=-1)
        getitem_102: "f32[2, 6, 32, 1]" = prepare_softmax_online_default_7[0]
        getitem_103: "f32[2, 6, 32, 1]" = prepare_softmax_online_default_7[1];  prepare_softmax_online_default_7 = None
        sub_tensor_7: "f32[2, 6, 32, 32]" = torch.ops.aten.sub.Tensor(where_6, getitem_102);  where_6 = getitem_102 = None
        exp_default_7: "f32[2, 6, 32, 32]" = torch.ops.aten.exp.default(sub_tensor_7);  sub_tensor_7 = None
        div_21: "f32[2, 6, 32, 32]" = torch.ops.aten.div.Tensor(exp_default_7, getitem_103);  exp_default_7 = getitem_103 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:257 in forward, code: attention_probs.view(-1, attention_probs.size(-2), attention_probs.size(-1)), value_layer
        view_141: "f32[12, 32, 32]" = torch.ops.aten.reshape.default(div_21, [-1, 32, 32]);  div_21 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:227 in forward, code: value_layer = self.transpose_for_scores(self.value_proj(hidden_states), self.num_attention_heads)
        view_129: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_73, [2, 32, 384]);  getitem_73 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:182 in transpose_for_scores, code: x = x.view(new_x_shape)
        view_130: "f32[2, 32, 6, 64]" = torch.ops.aten.reshape.default(view_129, [2, 32, 6, -1]);  view_129 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:183 in transpose_for_scores, code: return x.permute(0, 2, 1, 3).contiguous().view(-1, x.size(1), x.size(-1))
        permute_77: "f32[2, 6, 32, 64]" = torch.ops.aten.permute.default(view_130, [0, 2, 1, 3]);  view_130 = None
        clone_26: "f32[2, 6, 32, 64]" = torch.ops.aten.clone.default(permute_77, memory_format = torch.contiguous_format);  permute_77 = None
        view_131: "f32[12, 32, 64]" = torch.ops.aten.reshape.default(clone_26, [-1, 32, 64]);  clone_26 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:256 in forward, code: context_layer = torch.bmm(
        bmm_19: "f32[12, 32, 64]" = torch.ops.aten.bmm.default(view_141, view_131);  view_141 = view_131 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:260 in forward, code: context_layer.view(-1, self.num_attention_heads, context_layer.size(-2), context_layer.size(-1))
        view_142: "f32[2, 6, 32, 64]" = torch.ops.aten.reshape.default(bmm_19, [-1, 6, 32, 64]);  bmm_19 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:261 in forward, code: .permute(0, 2, 1, 3)
        permute_86: "f32[2, 32, 6, 64]" = torch.ops.aten.permute.default(view_142, [0, 2, 1, 3]);  view_142 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:262 in forward, code: .contiguous()
        clone_29: "f32[2, 32, 6, 64]" = torch.ops.aten.clone.default(permute_86, memory_format = torch.contiguous_format);  permute_86 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:265 in forward, code: context_layer = context_layer.view(new_context_layer_shape)
        view_143: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(clone_29, [2, 32, -1]);  clone_29 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:50 in forward, code: hidden_states = self.dense(hidden_states)
        view_144: "f32[64, 384]" = torch.ops.aten.reshape.default(view_143, [64, 384]);  view_143 = None
        mm_default_30: "f32[64, 384]" = torch.ops.aten.mm.default(view_144, permute_87);  view_144 = permute_87 = None
        add_tensor_30: "f32[64, 384]" = torch.ops.aten.add.Tensor(arg77_1, mm_default_30);  arg77_1 = mm_default_30 = None
        view_145: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(add_tensor_30, [2, 32, 384]);  add_tensor_30 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:52 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_58: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(view_145, add_52);  view_145 = add_52 = None
        var_mean_10 = torch.ops.aten.var_mean.correction(add_58, [2], correction = 0, keepdim = True)
        getitem_20: "f32[2, 32, 1]" = var_mean_10[0]
        getitem_21: "f32[2, 32, 1]" = var_mean_10[1];  var_mean_10 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:388 in forward, code: hidden_states = self.dense(hidden_states)
        permute_88: "f32[384, 1536]" = self._frozen_param253

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:403 in forward, code: hidden_states = self.dense(hidden_states)
        permute_89: "f32[1536, 384]" = self._frozen_param254

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:52 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_16: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_58, getitem_21);  add_58 = getitem_21 = None
        add_59: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_20, 1e-07);  getitem_20 = None
        rsqrt_10: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_59);  add_59 = None
        mul_51: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub_16, rsqrt_10);  sub_16 = rsqrt_10 = None
        mul_52: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul_51, arg78_1);  mul_51 = arg78_1 = None
        add_60: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_52, arg79_1);  mul_52 = arg79_1 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:388 in forward, code: hidden_states = self.dense(hidden_states)
        view_146: "f32[64, 384]" = torch.ops.aten.reshape.default(add_60, [64, 384])
        mm_default_29: "f32[64, 1536]" = torch.ops.aten.mm.default(view_146, permute_88);  view_146 = permute_88 = None
        add_tensor_29: "f32[64, 1536]" = torch.ops.aten.add.Tensor(arg81_1, mm_default_29);  arg81_1 = mm_default_29 = None
        view_147: "f32[2, 32, 1536]" = torch.ops.aten.reshape.default(add_tensor_29, [2, 32, 1536]);  add_tensor_29 = None

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_53: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(view_147, 0.5)
        mul_54: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(view_147, 0.7071067811865476);  view_147 = None
        erf_4: "f32[2, 32, 1536]" = torch.ops.aten.erf.default(mul_54);  mul_54 = None
        add_61: "f32[2, 32, 1536]" = torch.ops.aten.add.Tensor(erf_4, 1);  erf_4 = None
        mul_55: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(mul_53, add_61);  mul_53 = add_61 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:403 in forward, code: hidden_states = self.dense(hidden_states)
        view_148: "f32[64, 1536]" = torch.ops.aten.reshape.default(mul_55, [64, 1536]);  mul_55 = None
        mm_default_28: "f32[64, 384]" = torch.ops.aten.mm.default(view_148, permute_89);  view_148 = permute_89 = None
        add_tensor_28: "f32[64, 384]" = torch.ops.aten.add.Tensor(arg83_1, mm_default_28);  arg83_1 = mm_default_28 = None
        view_149: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(add_tensor_28, [2, 32, 384]);  add_tensor_28 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:405 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_62: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(view_149, add_60);  view_149 = add_60 = None
        var_mean_11 = torch.ops.aten.var_mean.correction(add_62, [2], correction = 0, keepdim = True)
        getitem_22: "f32[2, 32, 1]" = var_mean_11[0]
        getitem_23: "f32[2, 32, 1]" = var_mean_11[1];  var_mean_11 = None

        # No stacktrace found for following nodes
        cat_default_13: "f32[1152]" = self._frozen_param342
        cat_default_12: "f32[384, 1152]" = self._frozen_param343

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:405 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_17: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_62, getitem_23);  add_62 = getitem_23 = None
        add_63: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_22, 1e-07);  getitem_22 = None
        rsqrt_11: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_63);  add_63 = None
        mul_56: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub_17, rsqrt_11);  sub_17 = rsqrt_11 = None
        mul_57: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul_56, arg84_1);  mul_56 = arg84_1 = None
        add_64: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_57, arg85_1);  mul_57 = arg85_1 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:225 in forward, code: query_layer = self.transpose_for_scores(self.query_proj(query_states), self.num_attention_heads)
        view_150: "f32[64, 384]" = torch.ops.aten.reshape.default(add_64, [64, 384])

        # No stacktrace found for following nodes
        mm_default_27: "f32[64, 1152]" = torch.ops.aten.mm.default(view_150, cat_default_12);  view_150 = cat_default_12 = None
        add_tensor_27: "f32[64, 1152]" = torch.ops.aten.add.Tensor(cat_default_13, mm_default_27);  cat_default_13 = mm_default_27 = None
        split_with_sizes_default_6 = torch.ops.aten.split_with_sizes.default(add_tensor_27, [384, 384, 384], 1);  add_tensor_27 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:227 in forward, code: value_layer = self.transpose_for_scores(self.value_proj(hidden_states), self.num_attention_heads)
        getitem_70: "f32[64, 384]" = split_with_sizes_default_6[0]

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:225 in forward, code: query_layer = self.transpose_for_scores(self.query_proj(query_states), self.num_attention_heads)
        getitem_71: "f32[64, 384]" = split_with_sizes_default_6[1]

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:226 in forward, code: key_layer = self.transpose_for_scores(self.key_proj(hidden_states), self.num_attention_heads)
        getitem_72: "f32[64, 384]" = split_with_sizes_default_6[2];  split_with_sizes_default_6 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:311 in disentangled_attention_bias, code: c2p_att = torch.bmm(query_layer, pos_key_layer.transpose(-1, -2))
        permute_101: "f32[12, 64, 512]" = self._frozen_param260

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:331 in disentangled_attention_bias, code: p2c_att = torch.bmm(key_layer, pos_query_layer.transpose(-1, -2))
        permute_102: "f32[12, 64, 512]" = self._frozen_param262

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:50 in forward, code: hidden_states = self.dense(hidden_states)
        permute_105: "f32[384, 384]" = self._frozen_param263

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:225 in forward, code: query_layer = self.transpose_for_scores(self.query_proj(query_states), self.num_attention_heads)
        view_151: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_71, [2, 32, 384]);  getitem_71 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:182 in transpose_for_scores, code: x = x.view(new_x_shape)
        view_152: "f32[2, 32, 6, 64]" = torch.ops.aten.reshape.default(view_151, [2, 32, 6, -1]);  view_151 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:183 in transpose_for_scores, code: return x.permute(0, 2, 1, 3).contiguous().view(-1, x.size(1), x.size(-1))
        permute_91: "f32[2, 6, 32, 64]" = torch.ops.aten.permute.default(view_152, [0, 2, 1, 3]);  view_152 = None
        clone_30: "f32[2, 6, 32, 64]" = torch.ops.aten.clone.default(permute_91, memory_format = torch.contiguous_format);  permute_91 = None
        view_153: "f32[12, 32, 64]" = torch.ops.aten.reshape.default(clone_30, [-1, 32, 64]);  clone_30 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:226 in forward, code: key_layer = self.transpose_for_scores(self.key_proj(hidden_states), self.num_attention_heads)
        view_155: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_72, [2, 32, 384]);  getitem_72 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:182 in transpose_for_scores, code: x = x.view(new_x_shape)
        view_156: "f32[2, 32, 6, 64]" = torch.ops.aten.reshape.default(view_155, [2, 32, 6, -1]);  view_155 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:183 in transpose_for_scores, code: return x.permute(0, 2, 1, 3).contiguous().view(-1, x.size(1), x.size(-1))
        permute_93: "f32[2, 6, 32, 64]" = torch.ops.aten.permute.default(view_156, [0, 2, 1, 3]);  view_156 = None
        clone_31: "f32[2, 6, 32, 64]" = torch.ops.aten.clone.default(permute_93, memory_format = torch.contiguous_format);  permute_93 = None
        view_157: "f32[12, 32, 64]" = torch.ops.aten.reshape.default(clone_31, [-1, 32, 64]);  clone_31 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:237 in forward, code: attention_scores = torch.bmm(query_layer, key_layer.transpose(-1, -2) / scale.to(dtype=query_layer.dtype))
        permute_96: "f32[12, 64, 32]" = torch.ops.aten.permute.default(view_157, [0, 2, 1])
        div_22: "f32[12, 64, 32]" = torch.ops.aten.div.Tensor(permute_96, full_default_3);  permute_96 = None
        bmm_20: "f32[12, 32, 32]" = torch.ops.aten.bmm.default(view_153, div_22);  div_22 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:311 in disentangled_attention_bias, code: c2p_att = torch.bmm(query_layer, pos_key_layer.transpose(-1, -2))
        bmm_21: "f32[12, 32, 512]" = torch.ops.aten.bmm.default(view_153, permute_101);  view_153 = permute_101 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:313 in disentangled_attention_bias, code: c2p_att = torch.gather(
        gather_10: "f32[12, 32, 32]" = torch.ops.aten.gather.default(bmm_21, -1, expand);  bmm_21 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:318 in disentangled_attention_bias, code: score += c2p_att / scale.to(dtype=c2p_att.dtype)
        div_23: "f32[12, 32, 32]" = torch.ops.aten.div.Tensor(gather_10, full_default_3);  gather_10 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:331 in disentangled_attention_bias, code: p2c_att = torch.bmm(key_layer, pos_query_layer.transpose(-1, -2))
        bmm_22: "f32[12, 32, 512]" = torch.ops.aten.bmm.default(view_157, permute_102);  view_157 = permute_102 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:332 in disentangled_attention_bias, code: p2c_att = torch.gather(
        gather_11: "f32[12, 32, 32]" = torch.ops.aten.gather.default(bmm_22, -1, expand_1);  bmm_22 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:336 in disentangled_attention_bias, code: ).transpose(-1, -2)
        permute_103: "f32[12, 32, 32]" = torch.ops.aten.permute.default(gather_11, [0, 2, 1]);  gather_11 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:337 in disentangled_attention_bias, code: score += p2c_att / scale.to(dtype=p2c_att.dtype)
        div_24: "f32[12, 32, 32]" = torch.ops.aten.div.Tensor(permute_103, full_default_3);  permute_103 = None
        add_68: "f32[12, 32, 32]" = torch.ops.aten.add.Tensor(div_23, div_24);  div_23 = div_24 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:245 in forward, code: attention_scores = attention_scores + rel_att
        add_69: "f32[12, 32, 32]" = torch.ops.aten.add.Tensor(bmm_20, add_68);  bmm_20 = add_68 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:246 in forward, code: attention_scores = attention_scores.view(
        view_170: "f32[2, 6, 32, 32]" = torch.ops.aten.reshape.default(add_69, [-1, 6, 32, 32]);  add_69 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:251 in forward, code: attention_scores = attention_scores.masked_fill(~(attention_mask), torch.finfo(query_layer.dtype).min)
        where_7: "f32[2, 6, 32, 32]" = torch.ops.aten.where.self(full_default_6, full_default_7, view_170);  view_170 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_6 = torch.ops.prims.prepare_softmax_online.default(where_7, -1)

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:253 in forward, code: attention_probs = nn.functional.softmax(attention_scores, dim=-1)
        getitem_100: "f32[2, 6, 32, 1]" = prepare_softmax_online_default_6[0]
        getitem_101: "f32[2, 6, 32, 1]" = prepare_softmax_online_default_6[1];  prepare_softmax_online_default_6 = None
        sub_tensor_6: "f32[2, 6, 32, 32]" = torch.ops.aten.sub.Tensor(where_7, getitem_100);  where_7 = getitem_100 = None
        exp_default_6: "f32[2, 6, 32, 32]" = torch.ops.aten.exp.default(sub_tensor_6);  sub_tensor_6 = None
        div_25: "f32[2, 6, 32, 32]" = torch.ops.aten.div.Tensor(exp_default_6, getitem_101);  exp_default_6 = getitem_101 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:257 in forward, code: attention_probs.view(-1, attention_probs.size(-2), attention_probs.size(-1)), value_layer
        view_171: "f32[12, 32, 32]" = torch.ops.aten.reshape.default(div_25, [-1, 32, 32]);  div_25 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:227 in forward, code: value_layer = self.transpose_for_scores(self.value_proj(hidden_states), self.num_attention_heads)
        view_159: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_70, [2, 32, 384]);  getitem_70 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:182 in transpose_for_scores, code: x = x.view(new_x_shape)
        view_160: "f32[2, 32, 6, 64]" = torch.ops.aten.reshape.default(view_159, [2, 32, 6, -1]);  view_159 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:183 in transpose_for_scores, code: return x.permute(0, 2, 1, 3).contiguous().view(-1, x.size(1), x.size(-1))
        permute_95: "f32[2, 6, 32, 64]" = torch.ops.aten.permute.default(view_160, [0, 2, 1, 3]);  view_160 = None
        clone_32: "f32[2, 6, 32, 64]" = torch.ops.aten.clone.default(permute_95, memory_format = torch.contiguous_format);  permute_95 = None
        view_161: "f32[12, 32, 64]" = torch.ops.aten.reshape.default(clone_32, [-1, 32, 64]);  clone_32 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:256 in forward, code: context_layer = torch.bmm(
        bmm_23: "f32[12, 32, 64]" = torch.ops.aten.bmm.default(view_171, view_161);  view_171 = view_161 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:260 in forward, code: context_layer.view(-1, self.num_attention_heads, context_layer.size(-2), context_layer.size(-1))
        view_172: "f32[2, 6, 32, 64]" = torch.ops.aten.reshape.default(bmm_23, [-1, 6, 32, 64]);  bmm_23 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:261 in forward, code: .permute(0, 2, 1, 3)
        permute_104: "f32[2, 32, 6, 64]" = torch.ops.aten.permute.default(view_172, [0, 2, 1, 3]);  view_172 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:262 in forward, code: .contiguous()
        clone_35: "f32[2, 32, 6, 64]" = torch.ops.aten.clone.default(permute_104, memory_format = torch.contiguous_format);  permute_104 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:265 in forward, code: context_layer = context_layer.view(new_context_layer_shape)
        view_173: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(clone_35, [2, 32, -1]);  clone_35 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:50 in forward, code: hidden_states = self.dense(hidden_states)
        view_174: "f32[64, 384]" = torch.ops.aten.reshape.default(view_173, [64, 384]);  view_173 = None
        mm_default_26: "f32[64, 384]" = torch.ops.aten.mm.default(view_174, permute_105);  view_174 = permute_105 = None
        add_tensor_26: "f32[64, 384]" = torch.ops.aten.add.Tensor(arg93_1, mm_default_26);  arg93_1 = mm_default_26 = None
        view_175: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(add_tensor_26, [2, 32, 384]);  add_tensor_26 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:52 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_70: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(view_175, add_64);  view_175 = add_64 = None
        var_mean_12 = torch.ops.aten.var_mean.correction(add_70, [2], correction = 0, keepdim = True)
        getitem_24: "f32[2, 32, 1]" = var_mean_12[0]
        getitem_25: "f32[2, 32, 1]" = var_mean_12[1];  var_mean_12 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:388 in forward, code: hidden_states = self.dense(hidden_states)
        permute_106: "f32[384, 1536]" = self._frozen_param264

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:403 in forward, code: hidden_states = self.dense(hidden_states)
        permute_107: "f32[1536, 384]" = self._frozen_param265

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:52 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_19: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_70, getitem_25);  add_70 = getitem_25 = None
        add_71: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_24, 1e-07);  getitem_24 = None
        rsqrt_12: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_71);  add_71 = None
        mul_61: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub_19, rsqrt_12);  sub_19 = rsqrt_12 = None
        mul_62: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul_61, arg94_1);  mul_61 = arg94_1 = None
        add_72: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_62, arg95_1);  mul_62 = arg95_1 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:388 in forward, code: hidden_states = self.dense(hidden_states)
        view_176: "f32[64, 384]" = torch.ops.aten.reshape.default(add_72, [64, 384])
        mm_default_25: "f32[64, 1536]" = torch.ops.aten.mm.default(view_176, permute_106);  view_176 = permute_106 = None
        add_tensor_25: "f32[64, 1536]" = torch.ops.aten.add.Tensor(arg97_1, mm_default_25);  arg97_1 = mm_default_25 = None
        view_177: "f32[2, 32, 1536]" = torch.ops.aten.reshape.default(add_tensor_25, [2, 32, 1536]);  add_tensor_25 = None

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_63: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(view_177, 0.5)
        mul_64: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(view_177, 0.7071067811865476);  view_177 = None
        erf_5: "f32[2, 32, 1536]" = torch.ops.aten.erf.default(mul_64);  mul_64 = None
        add_73: "f32[2, 32, 1536]" = torch.ops.aten.add.Tensor(erf_5, 1);  erf_5 = None
        mul_65: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(mul_63, add_73);  mul_63 = add_73 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:403 in forward, code: hidden_states = self.dense(hidden_states)
        view_178: "f32[64, 1536]" = torch.ops.aten.reshape.default(mul_65, [64, 1536]);  mul_65 = None
        mm_default_24: "f32[64, 384]" = torch.ops.aten.mm.default(view_178, permute_107);  view_178 = permute_107 = None
        add_tensor_24: "f32[64, 384]" = torch.ops.aten.add.Tensor(arg99_1, mm_default_24);  arg99_1 = mm_default_24 = None
        view_179: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(add_tensor_24, [2, 32, 384]);  add_tensor_24 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:405 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_74: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(view_179, add_72);  view_179 = add_72 = None
        var_mean_13 = torch.ops.aten.var_mean.correction(add_74, [2], correction = 0, keepdim = True)
        getitem_26: "f32[2, 32, 1]" = var_mean_13[0]
        getitem_27: "f32[2, 32, 1]" = var_mean_13[1];  var_mean_13 = None

        # No stacktrace found for following nodes
        cat_default_11: "f32[1152]" = self._frozen_param344
        cat_default_10: "f32[384, 1152]" = self._frozen_param345

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:405 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_20: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_74, getitem_27);  add_74 = getitem_27 = None
        add_75: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_26, 1e-07);  getitem_26 = None
        rsqrt_13: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_75);  add_75 = None
        mul_66: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub_20, rsqrt_13);  sub_20 = rsqrt_13 = None
        mul_67: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul_66, arg100_1);  mul_66 = arg100_1 = None
        add_76: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_67, arg101_1);  mul_67 = arg101_1 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:225 in forward, code: query_layer = self.transpose_for_scores(self.query_proj(query_states), self.num_attention_heads)
        view_180: "f32[64, 384]" = torch.ops.aten.reshape.default(add_76, [64, 384])

        # No stacktrace found for following nodes
        mm_default_23: "f32[64, 1152]" = torch.ops.aten.mm.default(view_180, cat_default_10);  view_180 = cat_default_10 = None
        add_tensor_23: "f32[64, 1152]" = torch.ops.aten.add.Tensor(cat_default_11, mm_default_23);  cat_default_11 = mm_default_23 = None
        split_with_sizes_default_5 = torch.ops.aten.split_with_sizes.default(add_tensor_23, [384, 384, 384], 1);  add_tensor_23 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:227 in forward, code: value_layer = self.transpose_for_scores(self.value_proj(hidden_states), self.num_attention_heads)
        getitem_67: "f32[64, 384]" = split_with_sizes_default_5[0]

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:225 in forward, code: query_layer = self.transpose_for_scores(self.query_proj(query_states), self.num_attention_heads)
        getitem_68: "f32[64, 384]" = split_with_sizes_default_5[1]

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:226 in forward, code: key_layer = self.transpose_for_scores(self.key_proj(hidden_states), self.num_attention_heads)
        getitem_69: "f32[64, 384]" = split_with_sizes_default_5[2];  split_with_sizes_default_5 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:311 in disentangled_attention_bias, code: c2p_att = torch.bmm(query_layer, pos_key_layer.transpose(-1, -2))
        permute_119: "f32[12, 64, 512]" = self._frozen_param271

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:331 in disentangled_attention_bias, code: p2c_att = torch.bmm(key_layer, pos_query_layer.transpose(-1, -2))
        permute_120: "f32[12, 64, 512]" = self._frozen_param273

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:50 in forward, code: hidden_states = self.dense(hidden_states)
        permute_123: "f32[384, 384]" = self._frozen_param274

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:225 in forward, code: query_layer = self.transpose_for_scores(self.query_proj(query_states), self.num_attention_heads)
        view_181: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_68, [2, 32, 384]);  getitem_68 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:182 in transpose_for_scores, code: x = x.view(new_x_shape)
        view_182: "f32[2, 32, 6, 64]" = torch.ops.aten.reshape.default(view_181, [2, 32, 6, -1]);  view_181 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:183 in transpose_for_scores, code: return x.permute(0, 2, 1, 3).contiguous().view(-1, x.size(1), x.size(-1))
        permute_109: "f32[2, 6, 32, 64]" = torch.ops.aten.permute.default(view_182, [0, 2, 1, 3]);  view_182 = None
        clone_36: "f32[2, 6, 32, 64]" = torch.ops.aten.clone.default(permute_109, memory_format = torch.contiguous_format);  permute_109 = None
        view_183: "f32[12, 32, 64]" = torch.ops.aten.reshape.default(clone_36, [-1, 32, 64]);  clone_36 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:226 in forward, code: key_layer = self.transpose_for_scores(self.key_proj(hidden_states), self.num_attention_heads)
        view_185: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_69, [2, 32, 384]);  getitem_69 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:182 in transpose_for_scores, code: x = x.view(new_x_shape)
        view_186: "f32[2, 32, 6, 64]" = torch.ops.aten.reshape.default(view_185, [2, 32, 6, -1]);  view_185 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:183 in transpose_for_scores, code: return x.permute(0, 2, 1, 3).contiguous().view(-1, x.size(1), x.size(-1))
        permute_111: "f32[2, 6, 32, 64]" = torch.ops.aten.permute.default(view_186, [0, 2, 1, 3]);  view_186 = None
        clone_37: "f32[2, 6, 32, 64]" = torch.ops.aten.clone.default(permute_111, memory_format = torch.contiguous_format);  permute_111 = None
        view_187: "f32[12, 32, 64]" = torch.ops.aten.reshape.default(clone_37, [-1, 32, 64]);  clone_37 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:237 in forward, code: attention_scores = torch.bmm(query_layer, key_layer.transpose(-1, -2) / scale.to(dtype=query_layer.dtype))
        permute_114: "f32[12, 64, 32]" = torch.ops.aten.permute.default(view_187, [0, 2, 1])
        div_26: "f32[12, 64, 32]" = torch.ops.aten.div.Tensor(permute_114, full_default_3);  permute_114 = None
        bmm_24: "f32[12, 32, 32]" = torch.ops.aten.bmm.default(view_183, div_26);  div_26 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:311 in disentangled_attention_bias, code: c2p_att = torch.bmm(query_layer, pos_key_layer.transpose(-1, -2))
        bmm_25: "f32[12, 32, 512]" = torch.ops.aten.bmm.default(view_183, permute_119);  view_183 = permute_119 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:313 in disentangled_attention_bias, code: c2p_att = torch.gather(
        gather_12: "f32[12, 32, 32]" = torch.ops.aten.gather.default(bmm_25, -1, expand);  bmm_25 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:318 in disentangled_attention_bias, code: score += c2p_att / scale.to(dtype=c2p_att.dtype)
        div_27: "f32[12, 32, 32]" = torch.ops.aten.div.Tensor(gather_12, full_default_3);  gather_12 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:331 in disentangled_attention_bias, code: p2c_att = torch.bmm(key_layer, pos_query_layer.transpose(-1, -2))
        bmm_26: "f32[12, 32, 512]" = torch.ops.aten.bmm.default(view_187, permute_120);  view_187 = permute_120 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:332 in disentangled_attention_bias, code: p2c_att = torch.gather(
        gather_13: "f32[12, 32, 32]" = torch.ops.aten.gather.default(bmm_26, -1, expand_1);  bmm_26 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:336 in disentangled_attention_bias, code: ).transpose(-1, -2)
        permute_121: "f32[12, 32, 32]" = torch.ops.aten.permute.default(gather_13, [0, 2, 1]);  gather_13 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:337 in disentangled_attention_bias, code: score += p2c_att / scale.to(dtype=p2c_att.dtype)
        div_28: "f32[12, 32, 32]" = torch.ops.aten.div.Tensor(permute_121, full_default_3);  permute_121 = None
        add_80: "f32[12, 32, 32]" = torch.ops.aten.add.Tensor(div_27, div_28);  div_27 = div_28 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:245 in forward, code: attention_scores = attention_scores + rel_att
        add_81: "f32[12, 32, 32]" = torch.ops.aten.add.Tensor(bmm_24, add_80);  bmm_24 = add_80 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:246 in forward, code: attention_scores = attention_scores.view(
        view_200: "f32[2, 6, 32, 32]" = torch.ops.aten.reshape.default(add_81, [-1, 6, 32, 32]);  add_81 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:251 in forward, code: attention_scores = attention_scores.masked_fill(~(attention_mask), torch.finfo(query_layer.dtype).min)
        where_8: "f32[2, 6, 32, 32]" = torch.ops.aten.where.self(full_default_6, full_default_7, view_200);  view_200 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_5 = torch.ops.prims.prepare_softmax_online.default(where_8, -1)

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:253 in forward, code: attention_probs = nn.functional.softmax(attention_scores, dim=-1)
        getitem_98: "f32[2, 6, 32, 1]" = prepare_softmax_online_default_5[0]
        getitem_99: "f32[2, 6, 32, 1]" = prepare_softmax_online_default_5[1];  prepare_softmax_online_default_5 = None
        sub_tensor_5: "f32[2, 6, 32, 32]" = torch.ops.aten.sub.Tensor(where_8, getitem_98);  where_8 = getitem_98 = None
        exp_default_5: "f32[2, 6, 32, 32]" = torch.ops.aten.exp.default(sub_tensor_5);  sub_tensor_5 = None
        div_29: "f32[2, 6, 32, 32]" = torch.ops.aten.div.Tensor(exp_default_5, getitem_99);  exp_default_5 = getitem_99 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:257 in forward, code: attention_probs.view(-1, attention_probs.size(-2), attention_probs.size(-1)), value_layer
        view_201: "f32[12, 32, 32]" = torch.ops.aten.reshape.default(div_29, [-1, 32, 32]);  div_29 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:227 in forward, code: value_layer = self.transpose_for_scores(self.value_proj(hidden_states), self.num_attention_heads)
        view_189: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_67, [2, 32, 384]);  getitem_67 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:182 in transpose_for_scores, code: x = x.view(new_x_shape)
        view_190: "f32[2, 32, 6, 64]" = torch.ops.aten.reshape.default(view_189, [2, 32, 6, -1]);  view_189 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:183 in transpose_for_scores, code: return x.permute(0, 2, 1, 3).contiguous().view(-1, x.size(1), x.size(-1))
        permute_113: "f32[2, 6, 32, 64]" = torch.ops.aten.permute.default(view_190, [0, 2, 1, 3]);  view_190 = None
        clone_38: "f32[2, 6, 32, 64]" = torch.ops.aten.clone.default(permute_113, memory_format = torch.contiguous_format);  permute_113 = None
        view_191: "f32[12, 32, 64]" = torch.ops.aten.reshape.default(clone_38, [-1, 32, 64]);  clone_38 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:256 in forward, code: context_layer = torch.bmm(
        bmm_27: "f32[12, 32, 64]" = torch.ops.aten.bmm.default(view_201, view_191);  view_201 = view_191 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:260 in forward, code: context_layer.view(-1, self.num_attention_heads, context_layer.size(-2), context_layer.size(-1))
        view_202: "f32[2, 6, 32, 64]" = torch.ops.aten.reshape.default(bmm_27, [-1, 6, 32, 64]);  bmm_27 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:261 in forward, code: .permute(0, 2, 1, 3)
        permute_122: "f32[2, 32, 6, 64]" = torch.ops.aten.permute.default(view_202, [0, 2, 1, 3]);  view_202 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:262 in forward, code: .contiguous()
        clone_41: "f32[2, 32, 6, 64]" = torch.ops.aten.clone.default(permute_122, memory_format = torch.contiguous_format);  permute_122 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:265 in forward, code: context_layer = context_layer.view(new_context_layer_shape)
        view_203: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(clone_41, [2, 32, -1]);  clone_41 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:50 in forward, code: hidden_states = self.dense(hidden_states)
        view_204: "f32[64, 384]" = torch.ops.aten.reshape.default(view_203, [64, 384]);  view_203 = None
        mm_default_22: "f32[64, 384]" = torch.ops.aten.mm.default(view_204, permute_123);  view_204 = permute_123 = None
        add_tensor_22: "f32[64, 384]" = torch.ops.aten.add.Tensor(arg109_1, mm_default_22);  arg109_1 = mm_default_22 = None
        view_205: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(add_tensor_22, [2, 32, 384]);  add_tensor_22 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:52 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_82: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(view_205, add_76);  view_205 = add_76 = None
        var_mean_14 = torch.ops.aten.var_mean.correction(add_82, [2], correction = 0, keepdim = True)
        getitem_28: "f32[2, 32, 1]" = var_mean_14[0]
        getitem_29: "f32[2, 32, 1]" = var_mean_14[1];  var_mean_14 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:388 in forward, code: hidden_states = self.dense(hidden_states)
        permute_124: "f32[384, 1536]" = self._frozen_param275

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:403 in forward, code: hidden_states = self.dense(hidden_states)
        permute_125: "f32[1536, 384]" = self._frozen_param276

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:52 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_22: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_82, getitem_29);  add_82 = getitem_29 = None
        add_83: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_28, 1e-07);  getitem_28 = None
        rsqrt_14: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_83);  add_83 = None
        mul_71: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub_22, rsqrt_14);  sub_22 = rsqrt_14 = None
        mul_72: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul_71, arg110_1);  mul_71 = arg110_1 = None
        add_84: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_72, arg111_1);  mul_72 = arg111_1 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:388 in forward, code: hidden_states = self.dense(hidden_states)
        view_206: "f32[64, 384]" = torch.ops.aten.reshape.default(add_84, [64, 384])
        mm_default_21: "f32[64, 1536]" = torch.ops.aten.mm.default(view_206, permute_124);  view_206 = permute_124 = None
        add_tensor_21: "f32[64, 1536]" = torch.ops.aten.add.Tensor(arg113_1, mm_default_21);  arg113_1 = mm_default_21 = None
        view_207: "f32[2, 32, 1536]" = torch.ops.aten.reshape.default(add_tensor_21, [2, 32, 1536]);  add_tensor_21 = None

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_73: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(view_207, 0.5)
        mul_74: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(view_207, 0.7071067811865476);  view_207 = None
        erf_6: "f32[2, 32, 1536]" = torch.ops.aten.erf.default(mul_74);  mul_74 = None
        add_85: "f32[2, 32, 1536]" = torch.ops.aten.add.Tensor(erf_6, 1);  erf_6 = None
        mul_75: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(mul_73, add_85);  mul_73 = add_85 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:403 in forward, code: hidden_states = self.dense(hidden_states)
        view_208: "f32[64, 1536]" = torch.ops.aten.reshape.default(mul_75, [64, 1536]);  mul_75 = None
        mm_default_20: "f32[64, 384]" = torch.ops.aten.mm.default(view_208, permute_125);  view_208 = permute_125 = None
        add_tensor_20: "f32[64, 384]" = torch.ops.aten.add.Tensor(arg115_1, mm_default_20);  arg115_1 = mm_default_20 = None
        view_209: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(add_tensor_20, [2, 32, 384]);  add_tensor_20 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:405 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_86: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(view_209, add_84);  view_209 = add_84 = None
        var_mean_15 = torch.ops.aten.var_mean.correction(add_86, [2], correction = 0, keepdim = True)
        getitem_30: "f32[2, 32, 1]" = var_mean_15[0]
        getitem_31: "f32[2, 32, 1]" = var_mean_15[1];  var_mean_15 = None

        # No stacktrace found for following nodes
        cat_default_9: "f32[1152]" = self._frozen_param346
        cat_default_8: "f32[384, 1152]" = self._frozen_param347

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:405 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_23: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_86, getitem_31);  add_86 = getitem_31 = None
        add_87: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_30, 1e-07);  getitem_30 = None
        rsqrt_15: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_87);  add_87 = None
        mul_76: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub_23, rsqrt_15);  sub_23 = rsqrt_15 = None
        mul_77: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul_76, arg116_1);  mul_76 = arg116_1 = None
        add_88: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_77, arg117_1);  mul_77 = arg117_1 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:225 in forward, code: query_layer = self.transpose_for_scores(self.query_proj(query_states), self.num_attention_heads)
        view_210: "f32[64, 384]" = torch.ops.aten.reshape.default(add_88, [64, 384])

        # No stacktrace found for following nodes
        mm_default_19: "f32[64, 1152]" = torch.ops.aten.mm.default(view_210, cat_default_8);  view_210 = cat_default_8 = None
        add_tensor_19: "f32[64, 1152]" = torch.ops.aten.add.Tensor(cat_default_9, mm_default_19);  cat_default_9 = mm_default_19 = None
        split_with_sizes_default_4 = torch.ops.aten.split_with_sizes.default(add_tensor_19, [384, 384, 384], 1);  add_tensor_19 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:227 in forward, code: value_layer = self.transpose_for_scores(self.value_proj(hidden_states), self.num_attention_heads)
        getitem_64: "f32[64, 384]" = split_with_sizes_default_4[0]

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:225 in forward, code: query_layer = self.transpose_for_scores(self.query_proj(query_states), self.num_attention_heads)
        getitem_65: "f32[64, 384]" = split_with_sizes_default_4[1]

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:226 in forward, code: key_layer = self.transpose_for_scores(self.key_proj(hidden_states), self.num_attention_heads)
        getitem_66: "f32[64, 384]" = split_with_sizes_default_4[2];  split_with_sizes_default_4 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:311 in disentangled_attention_bias, code: c2p_att = torch.bmm(query_layer, pos_key_layer.transpose(-1, -2))
        permute_137: "f32[12, 64, 512]" = self._frozen_param282

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:331 in disentangled_attention_bias, code: p2c_att = torch.bmm(key_layer, pos_query_layer.transpose(-1, -2))
        permute_138: "f32[12, 64, 512]" = self._frozen_param284

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:50 in forward, code: hidden_states = self.dense(hidden_states)
        permute_141: "f32[384, 384]" = self._frozen_param285

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:225 in forward, code: query_layer = self.transpose_for_scores(self.query_proj(query_states), self.num_attention_heads)
        view_211: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_65, [2, 32, 384]);  getitem_65 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:182 in transpose_for_scores, code: x = x.view(new_x_shape)
        view_212: "f32[2, 32, 6, 64]" = torch.ops.aten.reshape.default(view_211, [2, 32, 6, -1]);  view_211 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:183 in transpose_for_scores, code: return x.permute(0, 2, 1, 3).contiguous().view(-1, x.size(1), x.size(-1))
        permute_127: "f32[2, 6, 32, 64]" = torch.ops.aten.permute.default(view_212, [0, 2, 1, 3]);  view_212 = None
        clone_42: "f32[2, 6, 32, 64]" = torch.ops.aten.clone.default(permute_127, memory_format = torch.contiguous_format);  permute_127 = None
        view_213: "f32[12, 32, 64]" = torch.ops.aten.reshape.default(clone_42, [-1, 32, 64]);  clone_42 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:226 in forward, code: key_layer = self.transpose_for_scores(self.key_proj(hidden_states), self.num_attention_heads)
        view_215: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_66, [2, 32, 384]);  getitem_66 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:182 in transpose_for_scores, code: x = x.view(new_x_shape)
        view_216: "f32[2, 32, 6, 64]" = torch.ops.aten.reshape.default(view_215, [2, 32, 6, -1]);  view_215 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:183 in transpose_for_scores, code: return x.permute(0, 2, 1, 3).contiguous().view(-1, x.size(1), x.size(-1))
        permute_129: "f32[2, 6, 32, 64]" = torch.ops.aten.permute.default(view_216, [0, 2, 1, 3]);  view_216 = None
        clone_43: "f32[2, 6, 32, 64]" = torch.ops.aten.clone.default(permute_129, memory_format = torch.contiguous_format);  permute_129 = None
        view_217: "f32[12, 32, 64]" = torch.ops.aten.reshape.default(clone_43, [-1, 32, 64]);  clone_43 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:237 in forward, code: attention_scores = torch.bmm(query_layer, key_layer.transpose(-1, -2) / scale.to(dtype=query_layer.dtype))
        permute_132: "f32[12, 64, 32]" = torch.ops.aten.permute.default(view_217, [0, 2, 1])
        div_30: "f32[12, 64, 32]" = torch.ops.aten.div.Tensor(permute_132, full_default_3);  permute_132 = None
        bmm_28: "f32[12, 32, 32]" = torch.ops.aten.bmm.default(view_213, div_30);  div_30 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:311 in disentangled_attention_bias, code: c2p_att = torch.bmm(query_layer, pos_key_layer.transpose(-1, -2))
        bmm_29: "f32[12, 32, 512]" = torch.ops.aten.bmm.default(view_213, permute_137);  view_213 = permute_137 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:313 in disentangled_attention_bias, code: c2p_att = torch.gather(
        gather_14: "f32[12, 32, 32]" = torch.ops.aten.gather.default(bmm_29, -1, expand);  bmm_29 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:318 in disentangled_attention_bias, code: score += c2p_att / scale.to(dtype=c2p_att.dtype)
        div_31: "f32[12, 32, 32]" = torch.ops.aten.div.Tensor(gather_14, full_default_3);  gather_14 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:331 in disentangled_attention_bias, code: p2c_att = torch.bmm(key_layer, pos_query_layer.transpose(-1, -2))
        bmm_30: "f32[12, 32, 512]" = torch.ops.aten.bmm.default(view_217, permute_138);  view_217 = permute_138 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:332 in disentangled_attention_bias, code: p2c_att = torch.gather(
        gather_15: "f32[12, 32, 32]" = torch.ops.aten.gather.default(bmm_30, -1, expand_1);  bmm_30 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:336 in disentangled_attention_bias, code: ).transpose(-1, -2)
        permute_139: "f32[12, 32, 32]" = torch.ops.aten.permute.default(gather_15, [0, 2, 1]);  gather_15 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:337 in disentangled_attention_bias, code: score += p2c_att / scale.to(dtype=p2c_att.dtype)
        div_32: "f32[12, 32, 32]" = torch.ops.aten.div.Tensor(permute_139, full_default_3);  permute_139 = None
        add_92: "f32[12, 32, 32]" = torch.ops.aten.add.Tensor(div_31, div_32);  div_31 = div_32 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:245 in forward, code: attention_scores = attention_scores + rel_att
        add_93: "f32[12, 32, 32]" = torch.ops.aten.add.Tensor(bmm_28, add_92);  bmm_28 = add_92 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:246 in forward, code: attention_scores = attention_scores.view(
        view_230: "f32[2, 6, 32, 32]" = torch.ops.aten.reshape.default(add_93, [-1, 6, 32, 32]);  add_93 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:251 in forward, code: attention_scores = attention_scores.masked_fill(~(attention_mask), torch.finfo(query_layer.dtype).min)
        where_9: "f32[2, 6, 32, 32]" = torch.ops.aten.where.self(full_default_6, full_default_7, view_230);  view_230 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_4 = torch.ops.prims.prepare_softmax_online.default(where_9, -1)

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:253 in forward, code: attention_probs = nn.functional.softmax(attention_scores, dim=-1)
        getitem_96: "f32[2, 6, 32, 1]" = prepare_softmax_online_default_4[0]
        getitem_97: "f32[2, 6, 32, 1]" = prepare_softmax_online_default_4[1];  prepare_softmax_online_default_4 = None
        sub_tensor_4: "f32[2, 6, 32, 32]" = torch.ops.aten.sub.Tensor(where_9, getitem_96);  where_9 = getitem_96 = None
        exp_default_4: "f32[2, 6, 32, 32]" = torch.ops.aten.exp.default(sub_tensor_4);  sub_tensor_4 = None
        div_33: "f32[2, 6, 32, 32]" = torch.ops.aten.div.Tensor(exp_default_4, getitem_97);  exp_default_4 = getitem_97 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:257 in forward, code: attention_probs.view(-1, attention_probs.size(-2), attention_probs.size(-1)), value_layer
        view_231: "f32[12, 32, 32]" = torch.ops.aten.reshape.default(div_33, [-1, 32, 32]);  div_33 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:227 in forward, code: value_layer = self.transpose_for_scores(self.value_proj(hidden_states), self.num_attention_heads)
        view_219: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_64, [2, 32, 384]);  getitem_64 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:182 in transpose_for_scores, code: x = x.view(new_x_shape)
        view_220: "f32[2, 32, 6, 64]" = torch.ops.aten.reshape.default(view_219, [2, 32, 6, -1]);  view_219 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:183 in transpose_for_scores, code: return x.permute(0, 2, 1, 3).contiguous().view(-1, x.size(1), x.size(-1))
        permute_131: "f32[2, 6, 32, 64]" = torch.ops.aten.permute.default(view_220, [0, 2, 1, 3]);  view_220 = None
        clone_44: "f32[2, 6, 32, 64]" = torch.ops.aten.clone.default(permute_131, memory_format = torch.contiguous_format);  permute_131 = None
        view_221: "f32[12, 32, 64]" = torch.ops.aten.reshape.default(clone_44, [-1, 32, 64]);  clone_44 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:256 in forward, code: context_layer = torch.bmm(
        bmm_31: "f32[12, 32, 64]" = torch.ops.aten.bmm.default(view_231, view_221);  view_231 = view_221 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:260 in forward, code: context_layer.view(-1, self.num_attention_heads, context_layer.size(-2), context_layer.size(-1))
        view_232: "f32[2, 6, 32, 64]" = torch.ops.aten.reshape.default(bmm_31, [-1, 6, 32, 64]);  bmm_31 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:261 in forward, code: .permute(0, 2, 1, 3)
        permute_140: "f32[2, 32, 6, 64]" = torch.ops.aten.permute.default(view_232, [0, 2, 1, 3]);  view_232 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:262 in forward, code: .contiguous()
        clone_47: "f32[2, 32, 6, 64]" = torch.ops.aten.clone.default(permute_140, memory_format = torch.contiguous_format);  permute_140 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:265 in forward, code: context_layer = context_layer.view(new_context_layer_shape)
        view_233: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(clone_47, [2, 32, -1]);  clone_47 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:50 in forward, code: hidden_states = self.dense(hidden_states)
        view_234: "f32[64, 384]" = torch.ops.aten.reshape.default(view_233, [64, 384]);  view_233 = None
        mm_default_18: "f32[64, 384]" = torch.ops.aten.mm.default(view_234, permute_141);  view_234 = permute_141 = None
        add_tensor_18: "f32[64, 384]" = torch.ops.aten.add.Tensor(arg125_1, mm_default_18);  arg125_1 = mm_default_18 = None
        view_235: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(add_tensor_18, [2, 32, 384]);  add_tensor_18 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:52 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_94: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(view_235, add_88);  view_235 = add_88 = None
        var_mean_16 = torch.ops.aten.var_mean.correction(add_94, [2], correction = 0, keepdim = True)
        getitem_32: "f32[2, 32, 1]" = var_mean_16[0]
        getitem_33: "f32[2, 32, 1]" = var_mean_16[1];  var_mean_16 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:388 in forward, code: hidden_states = self.dense(hidden_states)
        permute_142: "f32[384, 1536]" = self._frozen_param286

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:403 in forward, code: hidden_states = self.dense(hidden_states)
        permute_143: "f32[1536, 384]" = self._frozen_param287

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:52 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_25: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_94, getitem_33);  add_94 = getitem_33 = None
        add_95: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_32, 1e-07);  getitem_32 = None
        rsqrt_16: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_95);  add_95 = None
        mul_81: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub_25, rsqrt_16);  sub_25 = rsqrt_16 = None
        mul_82: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul_81, arg126_1);  mul_81 = arg126_1 = None
        add_96: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_82, arg127_1);  mul_82 = arg127_1 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:388 in forward, code: hidden_states = self.dense(hidden_states)
        view_236: "f32[64, 384]" = torch.ops.aten.reshape.default(add_96, [64, 384])
        mm_default_17: "f32[64, 1536]" = torch.ops.aten.mm.default(view_236, permute_142);  view_236 = permute_142 = None
        add_tensor_17: "f32[64, 1536]" = torch.ops.aten.add.Tensor(arg129_1, mm_default_17);  arg129_1 = mm_default_17 = None
        view_237: "f32[2, 32, 1536]" = torch.ops.aten.reshape.default(add_tensor_17, [2, 32, 1536]);  add_tensor_17 = None

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_83: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(view_237, 0.5)
        mul_84: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(view_237, 0.7071067811865476);  view_237 = None
        erf_7: "f32[2, 32, 1536]" = torch.ops.aten.erf.default(mul_84);  mul_84 = None
        add_97: "f32[2, 32, 1536]" = torch.ops.aten.add.Tensor(erf_7, 1);  erf_7 = None
        mul_85: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(mul_83, add_97);  mul_83 = add_97 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:403 in forward, code: hidden_states = self.dense(hidden_states)
        view_238: "f32[64, 1536]" = torch.ops.aten.reshape.default(mul_85, [64, 1536]);  mul_85 = None
        mm_default_16: "f32[64, 384]" = torch.ops.aten.mm.default(view_238, permute_143);  view_238 = permute_143 = None
        add_tensor_16: "f32[64, 384]" = torch.ops.aten.add.Tensor(arg131_1, mm_default_16);  arg131_1 = mm_default_16 = None
        view_239: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(add_tensor_16, [2, 32, 384]);  add_tensor_16 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:405 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_98: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(view_239, add_96);  view_239 = add_96 = None
        var_mean_17 = torch.ops.aten.var_mean.correction(add_98, [2], correction = 0, keepdim = True)
        getitem_34: "f32[2, 32, 1]" = var_mean_17[0]
        getitem_35: "f32[2, 32, 1]" = var_mean_17[1];  var_mean_17 = None

        # No stacktrace found for following nodes
        cat_default_7: "f32[1152]" = self._frozen_param348
        cat_default_6: "f32[384, 1152]" = self._frozen_param349

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:405 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_26: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_98, getitem_35);  add_98 = getitem_35 = None
        add_99: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_34, 1e-07);  getitem_34 = None
        rsqrt_17: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_99);  add_99 = None
        mul_86: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub_26, rsqrt_17);  sub_26 = rsqrt_17 = None
        mul_87: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul_86, arg132_1);  mul_86 = arg132_1 = None
        add_100: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_87, arg133_1);  mul_87 = arg133_1 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:225 in forward, code: query_layer = self.transpose_for_scores(self.query_proj(query_states), self.num_attention_heads)
        view_240: "f32[64, 384]" = torch.ops.aten.reshape.default(add_100, [64, 384])

        # No stacktrace found for following nodes
        mm_default_15: "f32[64, 1152]" = torch.ops.aten.mm.default(view_240, cat_default_6);  view_240 = cat_default_6 = None
        add_tensor_15: "f32[64, 1152]" = torch.ops.aten.add.Tensor(cat_default_7, mm_default_15);  cat_default_7 = mm_default_15 = None
        split_with_sizes_default_3 = torch.ops.aten.split_with_sizes.default(add_tensor_15, [384, 384, 384], 1);  add_tensor_15 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:227 in forward, code: value_layer = self.transpose_for_scores(self.value_proj(hidden_states), self.num_attention_heads)
        getitem_61: "f32[64, 384]" = split_with_sizes_default_3[0]

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:225 in forward, code: query_layer = self.transpose_for_scores(self.query_proj(query_states), self.num_attention_heads)
        getitem_62: "f32[64, 384]" = split_with_sizes_default_3[1]

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:226 in forward, code: key_layer = self.transpose_for_scores(self.key_proj(hidden_states), self.num_attention_heads)
        getitem_63: "f32[64, 384]" = split_with_sizes_default_3[2];  split_with_sizes_default_3 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:311 in disentangled_attention_bias, code: c2p_att = torch.bmm(query_layer, pos_key_layer.transpose(-1, -2))
        permute_155: "f32[12, 64, 512]" = self._frozen_param293

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:331 in disentangled_attention_bias, code: p2c_att = torch.bmm(key_layer, pos_query_layer.transpose(-1, -2))
        permute_156: "f32[12, 64, 512]" = self._frozen_param295

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:50 in forward, code: hidden_states = self.dense(hidden_states)
        permute_159: "f32[384, 384]" = self._frozen_param296

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:225 in forward, code: query_layer = self.transpose_for_scores(self.query_proj(query_states), self.num_attention_heads)
        view_241: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_62, [2, 32, 384]);  getitem_62 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:182 in transpose_for_scores, code: x = x.view(new_x_shape)
        view_242: "f32[2, 32, 6, 64]" = torch.ops.aten.reshape.default(view_241, [2, 32, 6, -1]);  view_241 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:183 in transpose_for_scores, code: return x.permute(0, 2, 1, 3).contiguous().view(-1, x.size(1), x.size(-1))
        permute_145: "f32[2, 6, 32, 64]" = torch.ops.aten.permute.default(view_242, [0, 2, 1, 3]);  view_242 = None
        clone_48: "f32[2, 6, 32, 64]" = torch.ops.aten.clone.default(permute_145, memory_format = torch.contiguous_format);  permute_145 = None
        view_243: "f32[12, 32, 64]" = torch.ops.aten.reshape.default(clone_48, [-1, 32, 64]);  clone_48 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:226 in forward, code: key_layer = self.transpose_for_scores(self.key_proj(hidden_states), self.num_attention_heads)
        view_245: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_63, [2, 32, 384]);  getitem_63 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:182 in transpose_for_scores, code: x = x.view(new_x_shape)
        view_246: "f32[2, 32, 6, 64]" = torch.ops.aten.reshape.default(view_245, [2, 32, 6, -1]);  view_245 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:183 in transpose_for_scores, code: return x.permute(0, 2, 1, 3).contiguous().view(-1, x.size(1), x.size(-1))
        permute_147: "f32[2, 6, 32, 64]" = torch.ops.aten.permute.default(view_246, [0, 2, 1, 3]);  view_246 = None
        clone_49: "f32[2, 6, 32, 64]" = torch.ops.aten.clone.default(permute_147, memory_format = torch.contiguous_format);  permute_147 = None
        view_247: "f32[12, 32, 64]" = torch.ops.aten.reshape.default(clone_49, [-1, 32, 64]);  clone_49 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:237 in forward, code: attention_scores = torch.bmm(query_layer, key_layer.transpose(-1, -2) / scale.to(dtype=query_layer.dtype))
        permute_150: "f32[12, 64, 32]" = torch.ops.aten.permute.default(view_247, [0, 2, 1])
        div_34: "f32[12, 64, 32]" = torch.ops.aten.div.Tensor(permute_150, full_default_3);  permute_150 = None
        bmm_32: "f32[12, 32, 32]" = torch.ops.aten.bmm.default(view_243, div_34);  div_34 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:311 in disentangled_attention_bias, code: c2p_att = torch.bmm(query_layer, pos_key_layer.transpose(-1, -2))
        bmm_33: "f32[12, 32, 512]" = torch.ops.aten.bmm.default(view_243, permute_155);  view_243 = permute_155 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:313 in disentangled_attention_bias, code: c2p_att = torch.gather(
        gather_16: "f32[12, 32, 32]" = torch.ops.aten.gather.default(bmm_33, -1, expand);  bmm_33 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:318 in disentangled_attention_bias, code: score += c2p_att / scale.to(dtype=c2p_att.dtype)
        div_35: "f32[12, 32, 32]" = torch.ops.aten.div.Tensor(gather_16, full_default_3);  gather_16 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:331 in disentangled_attention_bias, code: p2c_att = torch.bmm(key_layer, pos_query_layer.transpose(-1, -2))
        bmm_34: "f32[12, 32, 512]" = torch.ops.aten.bmm.default(view_247, permute_156);  view_247 = permute_156 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:332 in disentangled_attention_bias, code: p2c_att = torch.gather(
        gather_17: "f32[12, 32, 32]" = torch.ops.aten.gather.default(bmm_34, -1, expand_1);  bmm_34 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:336 in disentangled_attention_bias, code: ).transpose(-1, -2)
        permute_157: "f32[12, 32, 32]" = torch.ops.aten.permute.default(gather_17, [0, 2, 1]);  gather_17 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:337 in disentangled_attention_bias, code: score += p2c_att / scale.to(dtype=p2c_att.dtype)
        div_36: "f32[12, 32, 32]" = torch.ops.aten.div.Tensor(permute_157, full_default_3);  permute_157 = None
        add_104: "f32[12, 32, 32]" = torch.ops.aten.add.Tensor(div_35, div_36);  div_35 = div_36 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:245 in forward, code: attention_scores = attention_scores + rel_att
        add_105: "f32[12, 32, 32]" = torch.ops.aten.add.Tensor(bmm_32, add_104);  bmm_32 = add_104 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:246 in forward, code: attention_scores = attention_scores.view(
        view_260: "f32[2, 6, 32, 32]" = torch.ops.aten.reshape.default(add_105, [-1, 6, 32, 32]);  add_105 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:251 in forward, code: attention_scores = attention_scores.masked_fill(~(attention_mask), torch.finfo(query_layer.dtype).min)
        where_10: "f32[2, 6, 32, 32]" = torch.ops.aten.where.self(full_default_6, full_default_7, view_260);  view_260 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_3 = torch.ops.prims.prepare_softmax_online.default(where_10, -1)

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:253 in forward, code: attention_probs = nn.functional.softmax(attention_scores, dim=-1)
        getitem_94: "f32[2, 6, 32, 1]" = prepare_softmax_online_default_3[0]
        getitem_95: "f32[2, 6, 32, 1]" = prepare_softmax_online_default_3[1];  prepare_softmax_online_default_3 = None
        sub_tensor_3: "f32[2, 6, 32, 32]" = torch.ops.aten.sub.Tensor(where_10, getitem_94);  where_10 = getitem_94 = None
        exp_default_3: "f32[2, 6, 32, 32]" = torch.ops.aten.exp.default(sub_tensor_3);  sub_tensor_3 = None
        div_37: "f32[2, 6, 32, 32]" = torch.ops.aten.div.Tensor(exp_default_3, getitem_95);  exp_default_3 = getitem_95 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:257 in forward, code: attention_probs.view(-1, attention_probs.size(-2), attention_probs.size(-1)), value_layer
        view_261: "f32[12, 32, 32]" = torch.ops.aten.reshape.default(div_37, [-1, 32, 32]);  div_37 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:227 in forward, code: value_layer = self.transpose_for_scores(self.value_proj(hidden_states), self.num_attention_heads)
        view_249: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_61, [2, 32, 384]);  getitem_61 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:182 in transpose_for_scores, code: x = x.view(new_x_shape)
        view_250: "f32[2, 32, 6, 64]" = torch.ops.aten.reshape.default(view_249, [2, 32, 6, -1]);  view_249 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:183 in transpose_for_scores, code: return x.permute(0, 2, 1, 3).contiguous().view(-1, x.size(1), x.size(-1))
        permute_149: "f32[2, 6, 32, 64]" = torch.ops.aten.permute.default(view_250, [0, 2, 1, 3]);  view_250 = None
        clone_50: "f32[2, 6, 32, 64]" = torch.ops.aten.clone.default(permute_149, memory_format = torch.contiguous_format);  permute_149 = None
        view_251: "f32[12, 32, 64]" = torch.ops.aten.reshape.default(clone_50, [-1, 32, 64]);  clone_50 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:256 in forward, code: context_layer = torch.bmm(
        bmm_35: "f32[12, 32, 64]" = torch.ops.aten.bmm.default(view_261, view_251);  view_261 = view_251 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:260 in forward, code: context_layer.view(-1, self.num_attention_heads, context_layer.size(-2), context_layer.size(-1))
        view_262: "f32[2, 6, 32, 64]" = torch.ops.aten.reshape.default(bmm_35, [-1, 6, 32, 64]);  bmm_35 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:261 in forward, code: .permute(0, 2, 1, 3)
        permute_158: "f32[2, 32, 6, 64]" = torch.ops.aten.permute.default(view_262, [0, 2, 1, 3]);  view_262 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:262 in forward, code: .contiguous()
        clone_53: "f32[2, 32, 6, 64]" = torch.ops.aten.clone.default(permute_158, memory_format = torch.contiguous_format);  permute_158 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:265 in forward, code: context_layer = context_layer.view(new_context_layer_shape)
        view_263: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(clone_53, [2, 32, -1]);  clone_53 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:50 in forward, code: hidden_states = self.dense(hidden_states)
        view_264: "f32[64, 384]" = torch.ops.aten.reshape.default(view_263, [64, 384]);  view_263 = None
        mm_default_14: "f32[64, 384]" = torch.ops.aten.mm.default(view_264, permute_159);  view_264 = permute_159 = None
        add_tensor_14: "f32[64, 384]" = torch.ops.aten.add.Tensor(arg141_1, mm_default_14);  arg141_1 = mm_default_14 = None
        view_265: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(add_tensor_14, [2, 32, 384]);  add_tensor_14 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:52 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_106: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(view_265, add_100);  view_265 = add_100 = None
        var_mean_18 = torch.ops.aten.var_mean.correction(add_106, [2], correction = 0, keepdim = True)
        getitem_36: "f32[2, 32, 1]" = var_mean_18[0]
        getitem_37: "f32[2, 32, 1]" = var_mean_18[1];  var_mean_18 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:388 in forward, code: hidden_states = self.dense(hidden_states)
        permute_160: "f32[384, 1536]" = self._frozen_param297

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:403 in forward, code: hidden_states = self.dense(hidden_states)
        permute_161: "f32[1536, 384]" = self._frozen_param298

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:52 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_28: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_106, getitem_37);  add_106 = getitem_37 = None
        add_107: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_36, 1e-07);  getitem_36 = None
        rsqrt_18: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_107);  add_107 = None
        mul_91: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub_28, rsqrt_18);  sub_28 = rsqrt_18 = None
        mul_92: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul_91, arg142_1);  mul_91 = arg142_1 = None
        add_108: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_92, arg143_1);  mul_92 = arg143_1 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:388 in forward, code: hidden_states = self.dense(hidden_states)
        view_266: "f32[64, 384]" = torch.ops.aten.reshape.default(add_108, [64, 384])
        mm_default_13: "f32[64, 1536]" = torch.ops.aten.mm.default(view_266, permute_160);  view_266 = permute_160 = None
        add_tensor_13: "f32[64, 1536]" = torch.ops.aten.add.Tensor(arg145_1, mm_default_13);  arg145_1 = mm_default_13 = None
        view_267: "f32[2, 32, 1536]" = torch.ops.aten.reshape.default(add_tensor_13, [2, 32, 1536]);  add_tensor_13 = None

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_93: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(view_267, 0.5)
        mul_94: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(view_267, 0.7071067811865476);  view_267 = None
        erf_8: "f32[2, 32, 1536]" = torch.ops.aten.erf.default(mul_94);  mul_94 = None
        add_109: "f32[2, 32, 1536]" = torch.ops.aten.add.Tensor(erf_8, 1);  erf_8 = None
        mul_95: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(mul_93, add_109);  mul_93 = add_109 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:403 in forward, code: hidden_states = self.dense(hidden_states)
        view_268: "f32[64, 1536]" = torch.ops.aten.reshape.default(mul_95, [64, 1536]);  mul_95 = None
        mm_default_12: "f32[64, 384]" = torch.ops.aten.mm.default(view_268, permute_161);  view_268 = permute_161 = None
        add_tensor_12: "f32[64, 384]" = torch.ops.aten.add.Tensor(arg147_1, mm_default_12);  arg147_1 = mm_default_12 = None
        view_269: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(add_tensor_12, [2, 32, 384]);  add_tensor_12 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:405 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_110: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(view_269, add_108);  view_269 = add_108 = None
        var_mean_19 = torch.ops.aten.var_mean.correction(add_110, [2], correction = 0, keepdim = True)
        getitem_38: "f32[2, 32, 1]" = var_mean_19[0]
        getitem_39: "f32[2, 32, 1]" = var_mean_19[1];  var_mean_19 = None

        # No stacktrace found for following nodes
        cat_default_5: "f32[1152]" = self._frozen_param350
        cat_default_4: "f32[384, 1152]" = self._frozen_param351

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:405 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_29: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_110, getitem_39);  add_110 = getitem_39 = None
        add_111: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_38, 1e-07);  getitem_38 = None
        rsqrt_19: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_111);  add_111 = None
        mul_96: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub_29, rsqrt_19);  sub_29 = rsqrt_19 = None
        mul_97: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul_96, arg148_1);  mul_96 = arg148_1 = None
        add_112: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_97, arg149_1);  mul_97 = arg149_1 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:225 in forward, code: query_layer = self.transpose_for_scores(self.query_proj(query_states), self.num_attention_heads)
        view_270: "f32[64, 384]" = torch.ops.aten.reshape.default(add_112, [64, 384])

        # No stacktrace found for following nodes
        mm_default_11: "f32[64, 1152]" = torch.ops.aten.mm.default(view_270, cat_default_4);  view_270 = cat_default_4 = None
        add_tensor_11: "f32[64, 1152]" = torch.ops.aten.add.Tensor(cat_default_5, mm_default_11);  cat_default_5 = mm_default_11 = None
        split_with_sizes_default_2 = torch.ops.aten.split_with_sizes.default(add_tensor_11, [384, 384, 384], 1);  add_tensor_11 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:227 in forward, code: value_layer = self.transpose_for_scores(self.value_proj(hidden_states), self.num_attention_heads)
        getitem_58: "f32[64, 384]" = split_with_sizes_default_2[0]

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:225 in forward, code: query_layer = self.transpose_for_scores(self.query_proj(query_states), self.num_attention_heads)
        getitem_59: "f32[64, 384]" = split_with_sizes_default_2[1]

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:226 in forward, code: key_layer = self.transpose_for_scores(self.key_proj(hidden_states), self.num_attention_heads)
        getitem_60: "f32[64, 384]" = split_with_sizes_default_2[2];  split_with_sizes_default_2 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:311 in disentangled_attention_bias, code: c2p_att = torch.bmm(query_layer, pos_key_layer.transpose(-1, -2))
        permute_173: "f32[12, 64, 512]" = self._frozen_param304

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:331 in disentangled_attention_bias, code: p2c_att = torch.bmm(key_layer, pos_query_layer.transpose(-1, -2))
        permute_174: "f32[12, 64, 512]" = self._frozen_param306

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:50 in forward, code: hidden_states = self.dense(hidden_states)
        permute_177: "f32[384, 384]" = self._frozen_param307

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:225 in forward, code: query_layer = self.transpose_for_scores(self.query_proj(query_states), self.num_attention_heads)
        view_271: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_59, [2, 32, 384]);  getitem_59 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:182 in transpose_for_scores, code: x = x.view(new_x_shape)
        view_272: "f32[2, 32, 6, 64]" = torch.ops.aten.reshape.default(view_271, [2, 32, 6, -1]);  view_271 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:183 in transpose_for_scores, code: return x.permute(0, 2, 1, 3).contiguous().view(-1, x.size(1), x.size(-1))
        permute_163: "f32[2, 6, 32, 64]" = torch.ops.aten.permute.default(view_272, [0, 2, 1, 3]);  view_272 = None
        clone_54: "f32[2, 6, 32, 64]" = torch.ops.aten.clone.default(permute_163, memory_format = torch.contiguous_format);  permute_163 = None
        view_273: "f32[12, 32, 64]" = torch.ops.aten.reshape.default(clone_54, [-1, 32, 64]);  clone_54 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:226 in forward, code: key_layer = self.transpose_for_scores(self.key_proj(hidden_states), self.num_attention_heads)
        view_275: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_60, [2, 32, 384]);  getitem_60 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:182 in transpose_for_scores, code: x = x.view(new_x_shape)
        view_276: "f32[2, 32, 6, 64]" = torch.ops.aten.reshape.default(view_275, [2, 32, 6, -1]);  view_275 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:183 in transpose_for_scores, code: return x.permute(0, 2, 1, 3).contiguous().view(-1, x.size(1), x.size(-1))
        permute_165: "f32[2, 6, 32, 64]" = torch.ops.aten.permute.default(view_276, [0, 2, 1, 3]);  view_276 = None
        clone_55: "f32[2, 6, 32, 64]" = torch.ops.aten.clone.default(permute_165, memory_format = torch.contiguous_format);  permute_165 = None
        view_277: "f32[12, 32, 64]" = torch.ops.aten.reshape.default(clone_55, [-1, 32, 64]);  clone_55 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:237 in forward, code: attention_scores = torch.bmm(query_layer, key_layer.transpose(-1, -2) / scale.to(dtype=query_layer.dtype))
        permute_168: "f32[12, 64, 32]" = torch.ops.aten.permute.default(view_277, [0, 2, 1])
        div_38: "f32[12, 64, 32]" = torch.ops.aten.div.Tensor(permute_168, full_default_3);  permute_168 = None
        bmm_36: "f32[12, 32, 32]" = torch.ops.aten.bmm.default(view_273, div_38);  div_38 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:311 in disentangled_attention_bias, code: c2p_att = torch.bmm(query_layer, pos_key_layer.transpose(-1, -2))
        bmm_37: "f32[12, 32, 512]" = torch.ops.aten.bmm.default(view_273, permute_173);  view_273 = permute_173 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:313 in disentangled_attention_bias, code: c2p_att = torch.gather(
        gather_18: "f32[12, 32, 32]" = torch.ops.aten.gather.default(bmm_37, -1, expand);  bmm_37 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:318 in disentangled_attention_bias, code: score += c2p_att / scale.to(dtype=c2p_att.dtype)
        div_39: "f32[12, 32, 32]" = torch.ops.aten.div.Tensor(gather_18, full_default_3);  gather_18 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:331 in disentangled_attention_bias, code: p2c_att = torch.bmm(key_layer, pos_query_layer.transpose(-1, -2))
        bmm_38: "f32[12, 32, 512]" = torch.ops.aten.bmm.default(view_277, permute_174);  view_277 = permute_174 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:332 in disentangled_attention_bias, code: p2c_att = torch.gather(
        gather_19: "f32[12, 32, 32]" = torch.ops.aten.gather.default(bmm_38, -1, expand_1);  bmm_38 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:336 in disentangled_attention_bias, code: ).transpose(-1, -2)
        permute_175: "f32[12, 32, 32]" = torch.ops.aten.permute.default(gather_19, [0, 2, 1]);  gather_19 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:337 in disentangled_attention_bias, code: score += p2c_att / scale.to(dtype=p2c_att.dtype)
        div_40: "f32[12, 32, 32]" = torch.ops.aten.div.Tensor(permute_175, full_default_3);  permute_175 = None
        add_116: "f32[12, 32, 32]" = torch.ops.aten.add.Tensor(div_39, div_40);  div_39 = div_40 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:245 in forward, code: attention_scores = attention_scores + rel_att
        add_117: "f32[12, 32, 32]" = torch.ops.aten.add.Tensor(bmm_36, add_116);  bmm_36 = add_116 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:246 in forward, code: attention_scores = attention_scores.view(
        view_290: "f32[2, 6, 32, 32]" = torch.ops.aten.reshape.default(add_117, [-1, 6, 32, 32]);  add_117 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:251 in forward, code: attention_scores = attention_scores.masked_fill(~(attention_mask), torch.finfo(query_layer.dtype).min)
        where_11: "f32[2, 6, 32, 32]" = torch.ops.aten.where.self(full_default_6, full_default_7, view_290);  view_290 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_2 = torch.ops.prims.prepare_softmax_online.default(where_11, -1)

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:253 in forward, code: attention_probs = nn.functional.softmax(attention_scores, dim=-1)
        getitem_92: "f32[2, 6, 32, 1]" = prepare_softmax_online_default_2[0]
        getitem_93: "f32[2, 6, 32, 1]" = prepare_softmax_online_default_2[1];  prepare_softmax_online_default_2 = None
        sub_tensor_2: "f32[2, 6, 32, 32]" = torch.ops.aten.sub.Tensor(where_11, getitem_92);  where_11 = getitem_92 = None
        exp_default_2: "f32[2, 6, 32, 32]" = torch.ops.aten.exp.default(sub_tensor_2);  sub_tensor_2 = None
        div_41: "f32[2, 6, 32, 32]" = torch.ops.aten.div.Tensor(exp_default_2, getitem_93);  exp_default_2 = getitem_93 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:257 in forward, code: attention_probs.view(-1, attention_probs.size(-2), attention_probs.size(-1)), value_layer
        view_291: "f32[12, 32, 32]" = torch.ops.aten.reshape.default(div_41, [-1, 32, 32]);  div_41 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:227 in forward, code: value_layer = self.transpose_for_scores(self.value_proj(hidden_states), self.num_attention_heads)
        view_279: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_58, [2, 32, 384]);  getitem_58 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:182 in transpose_for_scores, code: x = x.view(new_x_shape)
        view_280: "f32[2, 32, 6, 64]" = torch.ops.aten.reshape.default(view_279, [2, 32, 6, -1]);  view_279 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:183 in transpose_for_scores, code: return x.permute(0, 2, 1, 3).contiguous().view(-1, x.size(1), x.size(-1))
        permute_167: "f32[2, 6, 32, 64]" = torch.ops.aten.permute.default(view_280, [0, 2, 1, 3]);  view_280 = None
        clone_56: "f32[2, 6, 32, 64]" = torch.ops.aten.clone.default(permute_167, memory_format = torch.contiguous_format);  permute_167 = None
        view_281: "f32[12, 32, 64]" = torch.ops.aten.reshape.default(clone_56, [-1, 32, 64]);  clone_56 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:256 in forward, code: context_layer = torch.bmm(
        bmm_39: "f32[12, 32, 64]" = torch.ops.aten.bmm.default(view_291, view_281);  view_291 = view_281 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:260 in forward, code: context_layer.view(-1, self.num_attention_heads, context_layer.size(-2), context_layer.size(-1))
        view_292: "f32[2, 6, 32, 64]" = torch.ops.aten.reshape.default(bmm_39, [-1, 6, 32, 64]);  bmm_39 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:261 in forward, code: .permute(0, 2, 1, 3)
        permute_176: "f32[2, 32, 6, 64]" = torch.ops.aten.permute.default(view_292, [0, 2, 1, 3]);  view_292 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:262 in forward, code: .contiguous()
        clone_59: "f32[2, 32, 6, 64]" = torch.ops.aten.clone.default(permute_176, memory_format = torch.contiguous_format);  permute_176 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:265 in forward, code: context_layer = context_layer.view(new_context_layer_shape)
        view_293: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(clone_59, [2, 32, -1]);  clone_59 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:50 in forward, code: hidden_states = self.dense(hidden_states)
        view_294: "f32[64, 384]" = torch.ops.aten.reshape.default(view_293, [64, 384]);  view_293 = None
        mm_default_10: "f32[64, 384]" = torch.ops.aten.mm.default(view_294, permute_177);  view_294 = permute_177 = None
        add_tensor_10: "f32[64, 384]" = torch.ops.aten.add.Tensor(arg157_1, mm_default_10);  arg157_1 = mm_default_10 = None
        view_295: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(add_tensor_10, [2, 32, 384]);  add_tensor_10 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:52 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_118: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(view_295, add_112);  view_295 = add_112 = None
        var_mean_20 = torch.ops.aten.var_mean.correction(add_118, [2], correction = 0, keepdim = True)
        getitem_40: "f32[2, 32, 1]" = var_mean_20[0]
        getitem_41: "f32[2, 32, 1]" = var_mean_20[1];  var_mean_20 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:388 in forward, code: hidden_states = self.dense(hidden_states)
        permute_178: "f32[384, 1536]" = self._frozen_param308

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:403 in forward, code: hidden_states = self.dense(hidden_states)
        permute_179: "f32[1536, 384]" = self._frozen_param309

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:52 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_31: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_118, getitem_41);  add_118 = getitem_41 = None
        add_119: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_40, 1e-07);  getitem_40 = None
        rsqrt_20: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_119);  add_119 = None
        mul_101: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub_31, rsqrt_20);  sub_31 = rsqrt_20 = None
        mul_102: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul_101, arg158_1);  mul_101 = arg158_1 = None
        add_120: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_102, arg159_1);  mul_102 = arg159_1 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:388 in forward, code: hidden_states = self.dense(hidden_states)
        view_296: "f32[64, 384]" = torch.ops.aten.reshape.default(add_120, [64, 384])
        mm_default_9: "f32[64, 1536]" = torch.ops.aten.mm.default(view_296, permute_178);  view_296 = permute_178 = None
        add_tensor_9: "f32[64, 1536]" = torch.ops.aten.add.Tensor(arg161_1, mm_default_9);  arg161_1 = mm_default_9 = None
        view_297: "f32[2, 32, 1536]" = torch.ops.aten.reshape.default(add_tensor_9, [2, 32, 1536]);  add_tensor_9 = None

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_103: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(view_297, 0.5)
        mul_104: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(view_297, 0.7071067811865476);  view_297 = None
        erf_9: "f32[2, 32, 1536]" = torch.ops.aten.erf.default(mul_104);  mul_104 = None
        add_121: "f32[2, 32, 1536]" = torch.ops.aten.add.Tensor(erf_9, 1);  erf_9 = None
        mul_105: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(mul_103, add_121);  mul_103 = add_121 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:403 in forward, code: hidden_states = self.dense(hidden_states)
        view_298: "f32[64, 1536]" = torch.ops.aten.reshape.default(mul_105, [64, 1536]);  mul_105 = None
        mm_default_8: "f32[64, 384]" = torch.ops.aten.mm.default(view_298, permute_179);  view_298 = permute_179 = None
        add_tensor_8: "f32[64, 384]" = torch.ops.aten.add.Tensor(arg163_1, mm_default_8);  arg163_1 = mm_default_8 = None
        view_299: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(add_tensor_8, [2, 32, 384]);  add_tensor_8 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:405 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_122: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(view_299, add_120);  view_299 = add_120 = None
        var_mean_21 = torch.ops.aten.var_mean.correction(add_122, [2], correction = 0, keepdim = True)
        getitem_42: "f32[2, 32, 1]" = var_mean_21[0]
        getitem_43: "f32[2, 32, 1]" = var_mean_21[1];  var_mean_21 = None

        # No stacktrace found for following nodes
        cat_default_3: "f32[1152]" = self._frozen_param352
        cat_default_2: "f32[384, 1152]" = self._frozen_param353

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:405 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_32: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_122, getitem_43);  add_122 = getitem_43 = None
        add_123: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_42, 1e-07);  getitem_42 = None
        rsqrt_21: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_123);  add_123 = None
        mul_106: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub_32, rsqrt_21);  sub_32 = rsqrt_21 = None
        mul_107: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul_106, arg164_1);  mul_106 = arg164_1 = None
        add_124: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_107, arg165_1);  mul_107 = arg165_1 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:225 in forward, code: query_layer = self.transpose_for_scores(self.query_proj(query_states), self.num_attention_heads)
        view_300: "f32[64, 384]" = torch.ops.aten.reshape.default(add_124, [64, 384])

        # No stacktrace found for following nodes
        mm_default_7: "f32[64, 1152]" = torch.ops.aten.mm.default(view_300, cat_default_2);  view_300 = cat_default_2 = None
        add_tensor_7: "f32[64, 1152]" = torch.ops.aten.add.Tensor(cat_default_3, mm_default_7);  cat_default_3 = mm_default_7 = None
        split_with_sizes_default_1 = torch.ops.aten.split_with_sizes.default(add_tensor_7, [384, 384, 384], 1);  add_tensor_7 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:227 in forward, code: value_layer = self.transpose_for_scores(self.value_proj(hidden_states), self.num_attention_heads)
        getitem_55: "f32[64, 384]" = split_with_sizes_default_1[0]

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:225 in forward, code: query_layer = self.transpose_for_scores(self.query_proj(query_states), self.num_attention_heads)
        getitem_56: "f32[64, 384]" = split_with_sizes_default_1[1]

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:226 in forward, code: key_layer = self.transpose_for_scores(self.key_proj(hidden_states), self.num_attention_heads)
        getitem_57: "f32[64, 384]" = split_with_sizes_default_1[2];  split_with_sizes_default_1 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:311 in disentangled_attention_bias, code: c2p_att = torch.bmm(query_layer, pos_key_layer.transpose(-1, -2))
        permute_191: "f32[12, 64, 512]" = self._frozen_param315

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:331 in disentangled_attention_bias, code: p2c_att = torch.bmm(key_layer, pos_query_layer.transpose(-1, -2))
        permute_192: "f32[12, 64, 512]" = self._frozen_param317

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:50 in forward, code: hidden_states = self.dense(hidden_states)
        permute_195: "f32[384, 384]" = self._frozen_param318

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:225 in forward, code: query_layer = self.transpose_for_scores(self.query_proj(query_states), self.num_attention_heads)
        view_301: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_56, [2, 32, 384]);  getitem_56 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:182 in transpose_for_scores, code: x = x.view(new_x_shape)
        view_302: "f32[2, 32, 6, 64]" = torch.ops.aten.reshape.default(view_301, [2, 32, 6, -1]);  view_301 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:183 in transpose_for_scores, code: return x.permute(0, 2, 1, 3).contiguous().view(-1, x.size(1), x.size(-1))
        permute_181: "f32[2, 6, 32, 64]" = torch.ops.aten.permute.default(view_302, [0, 2, 1, 3]);  view_302 = None
        clone_60: "f32[2, 6, 32, 64]" = torch.ops.aten.clone.default(permute_181, memory_format = torch.contiguous_format);  permute_181 = None
        view_303: "f32[12, 32, 64]" = torch.ops.aten.reshape.default(clone_60, [-1, 32, 64]);  clone_60 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:226 in forward, code: key_layer = self.transpose_for_scores(self.key_proj(hidden_states), self.num_attention_heads)
        view_305: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_57, [2, 32, 384]);  getitem_57 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:182 in transpose_for_scores, code: x = x.view(new_x_shape)
        view_306: "f32[2, 32, 6, 64]" = torch.ops.aten.reshape.default(view_305, [2, 32, 6, -1]);  view_305 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:183 in transpose_for_scores, code: return x.permute(0, 2, 1, 3).contiguous().view(-1, x.size(1), x.size(-1))
        permute_183: "f32[2, 6, 32, 64]" = torch.ops.aten.permute.default(view_306, [0, 2, 1, 3]);  view_306 = None
        clone_61: "f32[2, 6, 32, 64]" = torch.ops.aten.clone.default(permute_183, memory_format = torch.contiguous_format);  permute_183 = None
        view_307: "f32[12, 32, 64]" = torch.ops.aten.reshape.default(clone_61, [-1, 32, 64]);  clone_61 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:237 in forward, code: attention_scores = torch.bmm(query_layer, key_layer.transpose(-1, -2) / scale.to(dtype=query_layer.dtype))
        permute_186: "f32[12, 64, 32]" = torch.ops.aten.permute.default(view_307, [0, 2, 1])
        div_42: "f32[12, 64, 32]" = torch.ops.aten.div.Tensor(permute_186, full_default_3);  permute_186 = None
        bmm_40: "f32[12, 32, 32]" = torch.ops.aten.bmm.default(view_303, div_42);  div_42 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:311 in disentangled_attention_bias, code: c2p_att = torch.bmm(query_layer, pos_key_layer.transpose(-1, -2))
        bmm_41: "f32[12, 32, 512]" = torch.ops.aten.bmm.default(view_303, permute_191);  view_303 = permute_191 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:313 in disentangled_attention_bias, code: c2p_att = torch.gather(
        gather_20: "f32[12, 32, 32]" = torch.ops.aten.gather.default(bmm_41, -1, expand);  bmm_41 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:318 in disentangled_attention_bias, code: score += c2p_att / scale.to(dtype=c2p_att.dtype)
        div_43: "f32[12, 32, 32]" = torch.ops.aten.div.Tensor(gather_20, full_default_3);  gather_20 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:331 in disentangled_attention_bias, code: p2c_att = torch.bmm(key_layer, pos_query_layer.transpose(-1, -2))
        bmm_42: "f32[12, 32, 512]" = torch.ops.aten.bmm.default(view_307, permute_192);  view_307 = permute_192 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:332 in disentangled_attention_bias, code: p2c_att = torch.gather(
        gather_21: "f32[12, 32, 32]" = torch.ops.aten.gather.default(bmm_42, -1, expand_1);  bmm_42 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:336 in disentangled_attention_bias, code: ).transpose(-1, -2)
        permute_193: "f32[12, 32, 32]" = torch.ops.aten.permute.default(gather_21, [0, 2, 1]);  gather_21 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:337 in disentangled_attention_bias, code: score += p2c_att / scale.to(dtype=p2c_att.dtype)
        div_44: "f32[12, 32, 32]" = torch.ops.aten.div.Tensor(permute_193, full_default_3);  permute_193 = None
        add_128: "f32[12, 32, 32]" = torch.ops.aten.add.Tensor(div_43, div_44);  div_43 = div_44 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:245 in forward, code: attention_scores = attention_scores + rel_att
        add_129: "f32[12, 32, 32]" = torch.ops.aten.add.Tensor(bmm_40, add_128);  bmm_40 = add_128 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:246 in forward, code: attention_scores = attention_scores.view(
        view_320: "f32[2, 6, 32, 32]" = torch.ops.aten.reshape.default(add_129, [-1, 6, 32, 32]);  add_129 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:251 in forward, code: attention_scores = attention_scores.masked_fill(~(attention_mask), torch.finfo(query_layer.dtype).min)
        where_12: "f32[2, 6, 32, 32]" = torch.ops.aten.where.self(full_default_6, full_default_7, view_320);  view_320 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_1 = torch.ops.prims.prepare_softmax_online.default(where_12, -1)

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:253 in forward, code: attention_probs = nn.functional.softmax(attention_scores, dim=-1)
        getitem_90: "f32[2, 6, 32, 1]" = prepare_softmax_online_default_1[0]
        getitem_91: "f32[2, 6, 32, 1]" = prepare_softmax_online_default_1[1];  prepare_softmax_online_default_1 = None
        sub_tensor_1: "f32[2, 6, 32, 32]" = torch.ops.aten.sub.Tensor(where_12, getitem_90);  where_12 = getitem_90 = None
        exp_default_1: "f32[2, 6, 32, 32]" = torch.ops.aten.exp.default(sub_tensor_1);  sub_tensor_1 = None
        div_45: "f32[2, 6, 32, 32]" = torch.ops.aten.div.Tensor(exp_default_1, getitem_91);  exp_default_1 = getitem_91 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:257 in forward, code: attention_probs.view(-1, attention_probs.size(-2), attention_probs.size(-1)), value_layer
        view_321: "f32[12, 32, 32]" = torch.ops.aten.reshape.default(div_45, [-1, 32, 32]);  div_45 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:227 in forward, code: value_layer = self.transpose_for_scores(self.value_proj(hidden_states), self.num_attention_heads)
        view_309: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_55, [2, 32, 384]);  getitem_55 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:182 in transpose_for_scores, code: x = x.view(new_x_shape)
        view_310: "f32[2, 32, 6, 64]" = torch.ops.aten.reshape.default(view_309, [2, 32, 6, -1]);  view_309 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:183 in transpose_for_scores, code: return x.permute(0, 2, 1, 3).contiguous().view(-1, x.size(1), x.size(-1))
        permute_185: "f32[2, 6, 32, 64]" = torch.ops.aten.permute.default(view_310, [0, 2, 1, 3]);  view_310 = None
        clone_62: "f32[2, 6, 32, 64]" = torch.ops.aten.clone.default(permute_185, memory_format = torch.contiguous_format);  permute_185 = None
        view_311: "f32[12, 32, 64]" = torch.ops.aten.reshape.default(clone_62, [-1, 32, 64]);  clone_62 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:256 in forward, code: context_layer = torch.bmm(
        bmm_43: "f32[12, 32, 64]" = torch.ops.aten.bmm.default(view_321, view_311);  view_321 = view_311 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:260 in forward, code: context_layer.view(-1, self.num_attention_heads, context_layer.size(-2), context_layer.size(-1))
        view_322: "f32[2, 6, 32, 64]" = torch.ops.aten.reshape.default(bmm_43, [-1, 6, 32, 64]);  bmm_43 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:261 in forward, code: .permute(0, 2, 1, 3)
        permute_194: "f32[2, 32, 6, 64]" = torch.ops.aten.permute.default(view_322, [0, 2, 1, 3]);  view_322 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:262 in forward, code: .contiguous()
        clone_65: "f32[2, 32, 6, 64]" = torch.ops.aten.clone.default(permute_194, memory_format = torch.contiguous_format);  permute_194 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:265 in forward, code: context_layer = context_layer.view(new_context_layer_shape)
        view_323: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(clone_65, [2, 32, -1]);  clone_65 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:50 in forward, code: hidden_states = self.dense(hidden_states)
        view_324: "f32[64, 384]" = torch.ops.aten.reshape.default(view_323, [64, 384]);  view_323 = None
        mm_default_6: "f32[64, 384]" = torch.ops.aten.mm.default(view_324, permute_195);  view_324 = permute_195 = None
        add_tensor_6: "f32[64, 384]" = torch.ops.aten.add.Tensor(arg173_1, mm_default_6);  arg173_1 = mm_default_6 = None
        view_325: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(add_tensor_6, [2, 32, 384]);  add_tensor_6 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:52 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_130: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(view_325, add_124);  view_325 = add_124 = None
        var_mean_22 = torch.ops.aten.var_mean.correction(add_130, [2], correction = 0, keepdim = True)
        getitem_44: "f32[2, 32, 1]" = var_mean_22[0]
        getitem_45: "f32[2, 32, 1]" = var_mean_22[1];  var_mean_22 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:388 in forward, code: hidden_states = self.dense(hidden_states)
        permute_196: "f32[384, 1536]" = self._frozen_param319

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:403 in forward, code: hidden_states = self.dense(hidden_states)
        permute_197: "f32[1536, 384]" = self._frozen_param320

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:52 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_34: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_130, getitem_45);  add_130 = getitem_45 = None
        add_131: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_44, 1e-07);  getitem_44 = None
        rsqrt_22: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_131);  add_131 = None
        mul_111: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub_34, rsqrt_22);  sub_34 = rsqrt_22 = None
        mul_112: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul_111, arg174_1);  mul_111 = arg174_1 = None
        add_132: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_112, arg175_1);  mul_112 = arg175_1 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:388 in forward, code: hidden_states = self.dense(hidden_states)
        view_326: "f32[64, 384]" = torch.ops.aten.reshape.default(add_132, [64, 384])
        mm_default_5: "f32[64, 1536]" = torch.ops.aten.mm.default(view_326, permute_196);  view_326 = permute_196 = None
        add_tensor_5: "f32[64, 1536]" = torch.ops.aten.add.Tensor(arg177_1, mm_default_5);  arg177_1 = mm_default_5 = None
        view_327: "f32[2, 32, 1536]" = torch.ops.aten.reshape.default(add_tensor_5, [2, 32, 1536]);  add_tensor_5 = None

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_113: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(view_327, 0.5)
        mul_114: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(view_327, 0.7071067811865476);  view_327 = None
        erf_10: "f32[2, 32, 1536]" = torch.ops.aten.erf.default(mul_114);  mul_114 = None
        add_133: "f32[2, 32, 1536]" = torch.ops.aten.add.Tensor(erf_10, 1);  erf_10 = None
        mul_115: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(mul_113, add_133);  mul_113 = add_133 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:403 in forward, code: hidden_states = self.dense(hidden_states)
        view_328: "f32[64, 1536]" = torch.ops.aten.reshape.default(mul_115, [64, 1536]);  mul_115 = None
        mm_default_4: "f32[64, 384]" = torch.ops.aten.mm.default(view_328, permute_197);  view_328 = permute_197 = None
        add_tensor_4: "f32[64, 384]" = torch.ops.aten.add.Tensor(arg179_1, mm_default_4);  arg179_1 = mm_default_4 = None
        view_329: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(add_tensor_4, [2, 32, 384]);  add_tensor_4 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:405 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_134: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(view_329, add_132);  view_329 = add_132 = None
        var_mean_23 = torch.ops.aten.var_mean.correction(add_134, [2], correction = 0, keepdim = True)
        getitem_46: "f32[2, 32, 1]" = var_mean_23[0]
        getitem_47: "f32[2, 32, 1]" = var_mean_23[1];  var_mean_23 = None

        # No stacktrace found for following nodes
        cat_default_1: "f32[1152]" = self._frozen_param354
        cat_default: "f32[384, 1152]" = self._frozen_param355

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:405 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_35: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_134, getitem_47);  add_134 = getitem_47 = None
        add_135: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_46, 1e-07);  getitem_46 = None
        rsqrt_23: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_135);  add_135 = None
        mul_116: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub_35, rsqrt_23);  sub_35 = rsqrt_23 = None
        mul_117: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul_116, arg180_1);  mul_116 = arg180_1 = None
        add_136: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_117, arg181_1);  mul_117 = arg181_1 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:225 in forward, code: query_layer = self.transpose_for_scores(self.query_proj(query_states), self.num_attention_heads)
        view_330: "f32[64, 384]" = torch.ops.aten.reshape.default(add_136, [64, 384])

        # No stacktrace found for following nodes
        mm_default_3: "f32[64, 1152]" = torch.ops.aten.mm.default(view_330, cat_default);  view_330 = cat_default = None
        add_tensor_3: "f32[64, 1152]" = torch.ops.aten.add.Tensor(cat_default_1, mm_default_3);  cat_default_1 = mm_default_3 = None
        split_with_sizes_default = torch.ops.aten.split_with_sizes.default(add_tensor_3, [384, 384, 384], 1);  add_tensor_3 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:227 in forward, code: value_layer = self.transpose_for_scores(self.value_proj(hidden_states), self.num_attention_heads)
        getitem_52: "f32[64, 384]" = split_with_sizes_default[0]

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:225 in forward, code: query_layer = self.transpose_for_scores(self.query_proj(query_states), self.num_attention_heads)
        getitem_53: "f32[64, 384]" = split_with_sizes_default[1]

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:226 in forward, code: key_layer = self.transpose_for_scores(self.key_proj(hidden_states), self.num_attention_heads)
        getitem_54: "f32[64, 384]" = split_with_sizes_default[2];  split_with_sizes_default = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:311 in disentangled_attention_bias, code: c2p_att = torch.bmm(query_layer, pos_key_layer.transpose(-1, -2))
        permute_209: "f32[12, 64, 512]" = self._frozen_param326

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:331 in disentangled_attention_bias, code: p2c_att = torch.bmm(key_layer, pos_query_layer.transpose(-1, -2))
        permute_210: "f32[12, 64, 512]" = self._frozen_param328

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:50 in forward, code: hidden_states = self.dense(hidden_states)
        permute_213: "f32[384, 384]" = self._frozen_param329

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:225 in forward, code: query_layer = self.transpose_for_scores(self.query_proj(query_states), self.num_attention_heads)
        view_331: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_53, [2, 32, 384]);  getitem_53 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:182 in transpose_for_scores, code: x = x.view(new_x_shape)
        view_332: "f32[2, 32, 6, 64]" = torch.ops.aten.reshape.default(view_331, [2, 32, 6, -1]);  view_331 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:183 in transpose_for_scores, code: return x.permute(0, 2, 1, 3).contiguous().view(-1, x.size(1), x.size(-1))
        permute_199: "f32[2, 6, 32, 64]" = torch.ops.aten.permute.default(view_332, [0, 2, 1, 3]);  view_332 = None
        clone_66: "f32[2, 6, 32, 64]" = torch.ops.aten.clone.default(permute_199, memory_format = torch.contiguous_format);  permute_199 = None
        view_333: "f32[12, 32, 64]" = torch.ops.aten.reshape.default(clone_66, [-1, 32, 64]);  clone_66 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:226 in forward, code: key_layer = self.transpose_for_scores(self.key_proj(hidden_states), self.num_attention_heads)
        view_335: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_54, [2, 32, 384]);  getitem_54 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:182 in transpose_for_scores, code: x = x.view(new_x_shape)
        view_336: "f32[2, 32, 6, 64]" = torch.ops.aten.reshape.default(view_335, [2, 32, 6, -1]);  view_335 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:183 in transpose_for_scores, code: return x.permute(0, 2, 1, 3).contiguous().view(-1, x.size(1), x.size(-1))
        permute_201: "f32[2, 6, 32, 64]" = torch.ops.aten.permute.default(view_336, [0, 2, 1, 3]);  view_336 = None
        clone_67: "f32[2, 6, 32, 64]" = torch.ops.aten.clone.default(permute_201, memory_format = torch.contiguous_format);  permute_201 = None
        view_337: "f32[12, 32, 64]" = torch.ops.aten.reshape.default(clone_67, [-1, 32, 64]);  clone_67 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:237 in forward, code: attention_scores = torch.bmm(query_layer, key_layer.transpose(-1, -2) / scale.to(dtype=query_layer.dtype))
        permute_204: "f32[12, 64, 32]" = torch.ops.aten.permute.default(view_337, [0, 2, 1])
        div_46: "f32[12, 64, 32]" = torch.ops.aten.div.Tensor(permute_204, full_default_3);  permute_204 = None
        bmm_44: "f32[12, 32, 32]" = torch.ops.aten.bmm.default(view_333, div_46);  div_46 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:311 in disentangled_attention_bias, code: c2p_att = torch.bmm(query_layer, pos_key_layer.transpose(-1, -2))
        bmm_45: "f32[12, 32, 512]" = torch.ops.aten.bmm.default(view_333, permute_209);  view_333 = permute_209 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:313 in disentangled_attention_bias, code: c2p_att = torch.gather(
        gather_22: "f32[12, 32, 32]" = torch.ops.aten.gather.default(bmm_45, -1, expand);  bmm_45 = expand = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:318 in disentangled_attention_bias, code: score += c2p_att / scale.to(dtype=c2p_att.dtype)
        div_47: "f32[12, 32, 32]" = torch.ops.aten.div.Tensor(gather_22, full_default_3);  gather_22 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:331 in disentangled_attention_bias, code: p2c_att = torch.bmm(key_layer, pos_query_layer.transpose(-1, -2))
        bmm_46: "f32[12, 32, 512]" = torch.ops.aten.bmm.default(view_337, permute_210);  view_337 = permute_210 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:332 in disentangled_attention_bias, code: p2c_att = torch.gather(
        gather_23: "f32[12, 32, 32]" = torch.ops.aten.gather.default(bmm_46, -1, expand_1);  bmm_46 = expand_1 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:336 in disentangled_attention_bias, code: ).transpose(-1, -2)
        permute_211: "f32[12, 32, 32]" = torch.ops.aten.permute.default(gather_23, [0, 2, 1]);  gather_23 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:337 in disentangled_attention_bias, code: score += p2c_att / scale.to(dtype=p2c_att.dtype)
        div_48: "f32[12, 32, 32]" = torch.ops.aten.div.Tensor(permute_211, full_default_3);  permute_211 = full_default_3 = None
        add_140: "f32[12, 32, 32]" = torch.ops.aten.add.Tensor(div_47, div_48);  div_47 = div_48 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:245 in forward, code: attention_scores = attention_scores + rel_att
        add_141: "f32[12, 32, 32]" = torch.ops.aten.add.Tensor(bmm_44, add_140);  bmm_44 = add_140 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:246 in forward, code: attention_scores = attention_scores.view(
        view_350: "f32[2, 6, 32, 32]" = torch.ops.aten.reshape.default(add_141, [-1, 6, 32, 32]);  add_141 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:251 in forward, code: attention_scores = attention_scores.masked_fill(~(attention_mask), torch.finfo(query_layer.dtype).min)
        where_13: "f32[2, 6, 32, 32]" = torch.ops.aten.where.self(full_default_6, full_default_7, view_350);  full_default_6 = full_default_7 = view_350 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default = torch.ops.prims.prepare_softmax_online.default(where_13, -1)

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:253 in forward, code: attention_probs = nn.functional.softmax(attention_scores, dim=-1)
        getitem_88: "f32[2, 6, 32, 1]" = prepare_softmax_online_default[0]
        getitem_89: "f32[2, 6, 32, 1]" = prepare_softmax_online_default[1];  prepare_softmax_online_default = None
        sub_tensor: "f32[2, 6, 32, 32]" = torch.ops.aten.sub.Tensor(where_13, getitem_88);  where_13 = getitem_88 = None
        exp_default: "f32[2, 6, 32, 32]" = torch.ops.aten.exp.default(sub_tensor);  sub_tensor = None
        div_49: "f32[2, 6, 32, 32]" = torch.ops.aten.div.Tensor(exp_default, getitem_89);  exp_default = getitem_89 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:257 in forward, code: attention_probs.view(-1, attention_probs.size(-2), attention_probs.size(-1)), value_layer
        view_351: "f32[12, 32, 32]" = torch.ops.aten.reshape.default(div_49, [-1, 32, 32]);  div_49 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:227 in forward, code: value_layer = self.transpose_for_scores(self.value_proj(hidden_states), self.num_attention_heads)
        view_339: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(getitem_52, [2, 32, 384]);  getitem_52 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:182 in transpose_for_scores, code: x = x.view(new_x_shape)
        view_340: "f32[2, 32, 6, 64]" = torch.ops.aten.reshape.default(view_339, [2, 32, 6, -1]);  view_339 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:183 in transpose_for_scores, code: return x.permute(0, 2, 1, 3).contiguous().view(-1, x.size(1), x.size(-1))
        permute_203: "f32[2, 6, 32, 64]" = torch.ops.aten.permute.default(view_340, [0, 2, 1, 3]);  view_340 = None
        clone_68: "f32[2, 6, 32, 64]" = torch.ops.aten.clone.default(permute_203, memory_format = torch.contiguous_format);  permute_203 = None
        view_341: "f32[12, 32, 64]" = torch.ops.aten.reshape.default(clone_68, [-1, 32, 64]);  clone_68 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:256 in forward, code: context_layer = torch.bmm(
        bmm_47: "f32[12, 32, 64]" = torch.ops.aten.bmm.default(view_351, view_341);  view_351 = view_341 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:260 in forward, code: context_layer.view(-1, self.num_attention_heads, context_layer.size(-2), context_layer.size(-1))
        view_352: "f32[2, 6, 32, 64]" = torch.ops.aten.reshape.default(bmm_47, [-1, 6, 32, 64]);  bmm_47 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:261 in forward, code: .permute(0, 2, 1, 3)
        permute_212: "f32[2, 32, 6, 64]" = torch.ops.aten.permute.default(view_352, [0, 2, 1, 3]);  view_352 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:262 in forward, code: .contiguous()
        clone_71: "f32[2, 32, 6, 64]" = torch.ops.aten.clone.default(permute_212, memory_format = torch.contiguous_format);  permute_212 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:265 in forward, code: context_layer = context_layer.view(new_context_layer_shape)
        view_353: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(clone_71, [2, 32, -1]);  clone_71 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:50 in forward, code: hidden_states = self.dense(hidden_states)
        view_354: "f32[64, 384]" = torch.ops.aten.reshape.default(view_353, [64, 384]);  view_353 = None
        mm_default_2: "f32[64, 384]" = torch.ops.aten.mm.default(view_354, permute_213);  view_354 = permute_213 = None
        add_tensor_2: "f32[64, 384]" = torch.ops.aten.add.Tensor(arg189_1, mm_default_2);  arg189_1 = mm_default_2 = None
        view_355: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(add_tensor_2, [2, 32, 384]);  add_tensor_2 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:52 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_142: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(view_355, add_136);  view_355 = add_136 = None
        var_mean_24 = torch.ops.aten.var_mean.correction(add_142, [2], correction = 0, keepdim = True)
        getitem_48: "f32[2, 32, 1]" = var_mean_24[0]
        getitem_49: "f32[2, 32, 1]" = var_mean_24[1];  var_mean_24 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:388 in forward, code: hidden_states = self.dense(hidden_states)
        permute_214: "f32[384, 1536]" = self._frozen_param330

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:403 in forward, code: hidden_states = self.dense(hidden_states)
        permute_215: "f32[1536, 384]" = self._frozen_param331

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:52 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        sub_37: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_142, getitem_49);  add_142 = getitem_49 = None
        add_143: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_48, 1e-07);  getitem_48 = None
        rsqrt_24: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_143);  add_143 = None
        mul_121: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub_37, rsqrt_24);  sub_37 = rsqrt_24 = None
        mul_122: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul_121, arg190_1);  mul_121 = arg190_1 = None
        add_144: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_122, arg191_1);  mul_122 = arg191_1 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:388 in forward, code: hidden_states = self.dense(hidden_states)
        view_356: "f32[64, 384]" = torch.ops.aten.reshape.default(add_144, [64, 384])
        mm_default_1: "f32[64, 1536]" = torch.ops.aten.mm.default(view_356, permute_214);  view_356 = permute_214 = None
        add_tensor_1: "f32[64, 1536]" = torch.ops.aten.add.Tensor(arg193_1, mm_default_1);  arg193_1 = mm_default_1 = None
        view_357: "f32[2, 32, 1536]" = torch.ops.aten.reshape.default(add_tensor_1, [2, 32, 1536]);  add_tensor_1 = None

        # File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_123: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(view_357, 0.5)
        mul_124: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(view_357, 0.7071067811865476);  view_357 = None
        erf_11: "f32[2, 32, 1536]" = torch.ops.aten.erf.default(mul_124);  mul_124 = None
        add_145: "f32[2, 32, 1536]" = torch.ops.aten.add.Tensor(erf_11, 1);  erf_11 = None
        mul_125: "f32[2, 32, 1536]" = torch.ops.aten.mul.Tensor(mul_123, add_145);  mul_123 = add_145 = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:403 in forward, code: hidden_states = self.dense(hidden_states)
        view_358: "f32[64, 1536]" = torch.ops.aten.reshape.default(mul_125, [64, 1536]);  mul_125 = None
        mm_default: "f32[64, 384]" = torch.ops.aten.mm.default(view_358, permute_215);  view_358 = permute_215 = None
        add_tensor: "f32[64, 384]" = torch.ops.aten.add.Tensor(arg195_1, mm_default);  arg195_1 = mm_default = None
        view_359: "f32[2, 32, 384]" = torch.ops.aten.reshape.default(add_tensor, [2, 32, 384]);  add_tensor = None

        # File: /workspace/work/model/deps/transformers/models/deberta_v2/modeling_deberta_v2.py:405 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        add_146: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(view_359, add_144);  view_359 = add_144 = None
        var_mean_25 = torch.ops.aten.var_mean.correction(add_146, [2], correction = 0, keepdim = True)
        getitem_50: "f32[2, 32, 1]" = var_mean_25[0]
        getitem_51: "f32[2, 32, 1]" = var_mean_25[1];  var_mean_25 = None
        sub_38: "f32[2, 32, 384]" = torch.ops.aten.sub.Tensor(add_146, getitem_51);  add_146 = getitem_51 = None
        add_147: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_50, 1e-07);  getitem_50 = None
        rsqrt_25: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_147);  add_147 = None
        mul_126: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(sub_38, rsqrt_25);  sub_38 = rsqrt_25 = None
        mul_127: "f32[2, 32, 384]" = torch.ops.aten.mul.Tensor(mul_126, arg196_1);  mul_126 = arg196_1 = None
        add_148: "f32[2, 32, 384]" = torch.ops.aten.add.Tensor(mul_127, arg197_1);  mul_127 = arg197_1 = None
        return (add_148,)
