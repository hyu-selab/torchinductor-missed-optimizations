class <lambda>(torch.nn.Module):
    def forward(self, arg76_1: "i64[2, 32]"):
        # No stacktrace found for following nodes
        arg0_1: "f32[50257, 768]" = self._frozen_param0
        arg1_1: "f32[1024, 768]" = self._frozen_param1
        arg2_1: "f32[768]" = self._frozen_param2
        arg3_1: "f32[768]" = self._frozen_param3
        arg4_1: "f32[2304]" = self._frozen_param4
        arg5_1: "f32[768, 2304]" = self._frozen_param5
        arg6_1: "f32[768]" = self._frozen_param6
        arg7_1: "f32[768, 768]" = self._frozen_param7
        arg8_1: "f32[768]" = self._frozen_param8
        arg9_1: "f32[768]" = self._frozen_param9
        arg10_1: "f32[3072]" = self._frozen_param10
        arg11_1: "f32[768, 3072]" = self._frozen_param11
        arg12_1: "f32[768]" = self._frozen_param12
        arg13_1: "f32[3072, 768]" = self._frozen_param13
        arg14_1: "f32[768]" = self._frozen_param14
        arg15_1: "f32[768]" = self._frozen_param15
        arg16_1: "f32[2304]" = self._frozen_param16
        arg17_1: "f32[768, 2304]" = self._frozen_param17
        arg18_1: "f32[768]" = self._frozen_param18
        arg19_1: "f32[768, 768]" = self._frozen_param19
        arg20_1: "f32[768]" = self._frozen_param20
        arg21_1: "f32[768]" = self._frozen_param21
        arg22_1: "f32[3072]" = self._frozen_param22
        arg23_1: "f32[768, 3072]" = self._frozen_param23
        arg24_1: "f32[768]" = self._frozen_param24
        arg25_1: "f32[3072, 768]" = self._frozen_param25
        arg26_1: "f32[768]" = self._frozen_param26
        arg27_1: "f32[768]" = self._frozen_param27
        arg28_1: "f32[2304]" = self._frozen_param28
        arg29_1: "f32[768, 2304]" = self._frozen_param29
        arg30_1: "f32[768]" = self._frozen_param30
        arg31_1: "f32[768, 768]" = self._frozen_param31
        arg32_1: "f32[768]" = self._frozen_param32
        arg33_1: "f32[768]" = self._frozen_param33
        arg34_1: "f32[3072]" = self._frozen_param34
        arg35_1: "f32[768, 3072]" = self._frozen_param35
        arg36_1: "f32[768]" = self._frozen_param36
        arg37_1: "f32[3072, 768]" = self._frozen_param37
        arg38_1: "f32[768]" = self._frozen_param38
        arg39_1: "f32[768]" = self._frozen_param39
        arg40_1: "f32[2304]" = self._frozen_param40
        arg41_1: "f32[768, 2304]" = self._frozen_param41
        arg42_1: "f32[768]" = self._frozen_param42
        arg43_1: "f32[768, 768]" = self._frozen_param43
        arg44_1: "f32[768]" = self._frozen_param44
        arg45_1: "f32[768]" = self._frozen_param45
        arg46_1: "f32[3072]" = self._frozen_param46
        arg47_1: "f32[768, 3072]" = self._frozen_param47
        arg48_1: "f32[768]" = self._frozen_param48
        arg49_1: "f32[3072, 768]" = self._frozen_param49
        arg50_1: "f32[768]" = self._frozen_param50
        arg51_1: "f32[768]" = self._frozen_param51
        arg52_1: "f32[2304]" = self._frozen_param52
        arg53_1: "f32[768, 2304]" = self._frozen_param53
        arg54_1: "f32[768]" = self._frozen_param54
        arg55_1: "f32[768, 768]" = self._frozen_param55
        arg56_1: "f32[768]" = self._frozen_param56
        arg57_1: "f32[768]" = self._frozen_param57
        arg58_1: "f32[3072]" = self._frozen_param58
        arg59_1: "f32[768, 3072]" = self._frozen_param59
        arg60_1: "f32[768]" = self._frozen_param60
        arg61_1: "f32[3072, 768]" = self._frozen_param61
        arg62_1: "f32[768]" = self._frozen_param62
        arg63_1: "f32[768]" = self._frozen_param63
        arg64_1: "f32[2304]" = self._frozen_param64
        arg65_1: "f32[768, 2304]" = self._frozen_param65
        arg66_1: "f32[768]" = self._frozen_param66
        arg67_1: "f32[768, 768]" = self._frozen_param67
        arg68_1: "f32[768]" = self._frozen_param68
        arg69_1: "f32[768]" = self._frozen_param69
        arg70_1: "f32[3072]" = self._frozen_param70
        arg71_1: "f32[768, 3072]" = self._frozen_param71
        arg72_1: "f32[768]" = self._frozen_param72
        arg73_1: "f32[3072, 768]" = self._frozen_param73
        arg74_1: "f32[768]" = self._frozen_param74
        arg75_1: "f32[768]" = self._frozen_param75

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:569 in forward, code: inputs_embeds = self.wte(input_ids)
        embedding: "f32[2, 32, 768]" = torch.ops.aten.embedding.default(arg0_1, arg76_1);  arg0_1 = arg76_1 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:573 in forward, code: position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
        iota: "i64[32]" = torch.ops.prims.iota.default(32, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:574 in forward, code: position_ids = position_ids.unsqueeze(0)
        unsqueeze: "i64[1, 32]" = torch.ops.aten.unsqueeze.default(iota, 0);  iota = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:576 in forward, code: position_embeds = self.wpe(position_ids)
        embedding_1: "f32[1, 32, 768]" = torch.ops.aten.embedding.default(arg1_1, unsqueeze);  arg1_1 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:577 in forward, code: hidden_states = inputs_embeds + position_embeds.to(inputs_embeds.device)
        add_1: "f32[2, 32, 768]" = torch.ops.aten.add.Tensor(embedding, embedding_1);  embedding = embedding_1 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:276 in forward, code: hidden_states = self.ln_1(hidden_states)
        var_mean = torch.ops.aten.var_mean.correction(add_1, [2], correction = 0, keepdim = True)
        getitem: "f32[2, 32, 1]" = var_mean[0]
        getitem_1: "f32[2, 32, 1]" = var_mean[1];  var_mean = None
        sub_2: "f32[2, 32, 768]" = torch.ops.aten.sub.Tensor(add_1, getitem_1);  getitem_1 = None
        add_4: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem, 1e-05);  getitem = None
        rsqrt: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_4);  add_4 = None
        mul: "f32[2, 32, 768]" = torch.ops.aten.mul.Tensor(sub_2, rsqrt);  sub_2 = rsqrt = None
        mul_1: "f32[2, 32, 768]" = torch.ops.aten.mul.Tensor(mul, arg2_1);  mul = arg2_1 = None
        add_5: "f32[2, 32, 768]" = torch.ops.aten.add.Tensor(mul_1, arg3_1);  mul_1 = arg3_1 = None

        # File: /workspace/work/model/deps/transformers/pytorch_utils.py:119 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_1: "f32[64, 768]" = torch.ops.aten.reshape.default(add_5, [-1, 768]);  add_5 = None
        addmm: "f32[64, 2304]" = torch.ops.aten.addmm.default(arg4_1, view_1, arg5_1);  arg4_1 = view_1 = arg5_1 = None

        # File: /workspace/work/model/deps/transformers/pytorch_utils.py:120 in forward, code: x = x.view(size_out)
        view_2: "f32[2, 32, 2304]" = torch.ops.aten.reshape.default(addmm, [2, 32, 2304]);  addmm = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:187 in forward, code: query_states, key_states, value_states = self.c_attn(hidden_states).split(self.split_size, dim=2)
        split = torch.ops.aten.split.Tensor(view_2, 768, 2);  view_2 = None
        getitem_2: "f32[2, 32, 768]" = split[0]
        getitem_3: "f32[2, 32, 768]" = split[1]
        getitem_4: "f32[2, 32, 768]" = split[2];  split = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:193 in forward, code: query_states = query_states.view(shape_q).transpose(1, 2)
        view_5: "f32[2, 32, 12, 64]" = torch.ops.aten.reshape.default(getitem_2, [2, 32, -1, 64]);  getitem_2 = None
        permute_2: "f32[2, 12, 32, 64]" = torch.ops.aten.permute.default(view_5, [0, 2, 1, 3]);  view_5 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:189 in forward, code: key_states = key_states.view(shape_kv).transpose(1, 2)
        view_3: "f32[2, 32, 12, 64]" = torch.ops.aten.reshape.default(getitem_3, [2, 32, -1, 64]);  getitem_3 = None
        permute: "f32[2, 12, 32, 64]" = torch.ops.aten.permute.default(view_3, [0, 2, 1, 3]);  view_3 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:190 in forward, code: value_states = value_states.view(shape_kv).transpose(1, 2)
        view_4: "f32[2, 32, 12, 64]" = torch.ops.aten.reshape.default(getitem_4, [2, 32, -1, 64]);  getitem_4 = None
        permute_1: "f32[2, 12, 32, 64]" = torch.ops.aten.permute.default(view_4, [0, 2, 1, 3]);  view_4 = None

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
        expand_3: "f32[2, 12, 32, 32]" = torch.ops.aten.expand.default(where, [2, 12, 32, 32]);  where = None
        _scaled_dot_product_efficient_attention = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_2, permute, permute_1, expand_3, False, scale = 0.125);  permute_2 = permute = permute_1 = None
        getitem_5: "f32[2, 12, 32, 64]" = _scaled_dot_product_efficient_attention[0];  _scaled_dot_product_efficient_attention = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_3: "f32[2, 32, 12, 64]" = torch.ops.aten.permute.default(getitem_5, [0, 2, 1, 3]);  getitem_5 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:224 in forward, code: attn_output = attn_output.reshape(*attn_output.shape[:-2], -1).contiguous()
        view_7: "f32[2, 32, 768]" = torch.ops.aten.reshape.default(permute_3, [2, 32, -1]);  permute_3 = None

        # File: /workspace/work/model/deps/transformers/pytorch_utils.py:119 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_8: "f32[64, 768]" = torch.ops.aten.reshape.default(view_7, [-1, 768]);  view_7 = None
        mm_default_17: "f32[64, 768]" = torch.ops.aten.mm.default(view_8, arg7_1);  view_8 = arg7_1 = None
        add_tensor_17: "f32[64, 768]" = torch.ops.aten.add.Tensor(arg6_1, mm_default_17);  arg6_1 = mm_default_17 = None

        # File: /workspace/work/model/deps/transformers/pytorch_utils.py:120 in forward, code: x = x.view(size_out)
        view_9: "f32[2, 32, 768]" = torch.ops.aten.reshape.default(add_tensor_17, [2, 32, 768]);  add_tensor_17 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:285 in forward, code: hidden_states = attn_output + residual
        add_6: "f32[2, 32, 768]" = torch.ops.aten.add.Tensor(view_9, add_1);  view_9 = add_1 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:307 in forward, code: hidden_states = self.ln_2(hidden_states)
        var_mean_1 = torch.ops.aten.var_mean.correction(add_6, [2], correction = 0, keepdim = True)
        getitem_9: "f32[2, 32, 1]" = var_mean_1[0]
        getitem_10: "f32[2, 32, 1]" = var_mean_1[1];  var_mean_1 = None
        sub_3: "f32[2, 32, 768]" = torch.ops.aten.sub.Tensor(add_6, getitem_10);  getitem_10 = None
        add_7: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_9, 1e-05);  getitem_9 = None
        rsqrt_1: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_7);  add_7 = None
        mul_2: "f32[2, 32, 768]" = torch.ops.aten.mul.Tensor(sub_3, rsqrt_1);  sub_3 = rsqrt_1 = None
        mul_3: "f32[2, 32, 768]" = torch.ops.aten.mul.Tensor(mul_2, arg8_1);  mul_2 = arg8_1 = None
        add_8: "f32[2, 32, 768]" = torch.ops.aten.add.Tensor(mul_3, arg9_1);  mul_3 = arg9_1 = None

        # File: /workspace/work/model/deps/transformers/pytorch_utils.py:119 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_10: "f32[64, 768]" = torch.ops.aten.reshape.default(add_8, [-1, 768]);  add_8 = None
        mm_default_16: "f32[64, 3072]" = torch.ops.aten.mm.default(view_10, arg11_1);  view_10 = arg11_1 = None
        add_tensor_16: "f32[64, 3072]" = torch.ops.aten.add.Tensor(arg10_1, mm_default_16);  arg10_1 = mm_default_16 = None

        # File: /workspace/work/model/deps/transformers/pytorch_utils.py:120 in forward, code: x = x.view(size_out)
        view_11: "f32[2, 32, 3072]" = torch.ops.aten.reshape.default(add_tensor_16, [2, 32, 3072]);  add_tensor_16 = None

        # File: /workspace/work/model/deps/transformers/activations.py:66 in forward, code: return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))
        mul_4: "f32[2, 32, 3072]" = torch.ops.aten.mul.Tensor(view_11, 0.5)
        pow_1: "f32[2, 32, 3072]" = torch.ops.aten.pow.Tensor_Scalar(view_11, 3.0)
        mul_5: "f32[2, 32, 3072]" = torch.ops.aten.mul.Tensor(pow_1, 0.044715);  pow_1 = None
        add_9: "f32[2, 32, 3072]" = torch.ops.aten.add.Tensor(view_11, mul_5);  view_11 = mul_5 = None
        mul_6: "f32[2, 32, 3072]" = torch.ops.aten.mul.Tensor(add_9, 0.7978845608028654);  add_9 = None
        tanh: "f32[2, 32, 3072]" = torch.ops.aten.tanh.default(mul_6);  mul_6 = None
        add_10: "f32[2, 32, 3072]" = torch.ops.aten.add.Tensor(tanh, 1.0);  tanh = None
        mul_7: "f32[2, 32, 3072]" = torch.ops.aten.mul.Tensor(mul_4, add_10);  mul_4 = add_10 = None

        # File: /workspace/work/model/deps/transformers/pytorch_utils.py:119 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_12: "f32[64, 3072]" = torch.ops.aten.reshape.default(mul_7, [-1, 3072]);  mul_7 = None
        mm_default_15: "f32[64, 768]" = torch.ops.aten.mm.default(view_12, arg13_1);  view_12 = arg13_1 = None
        add_tensor_15: "f32[64, 768]" = torch.ops.aten.add.Tensor(arg12_1, mm_default_15);  arg12_1 = mm_default_15 = None

        # File: /workspace/work/model/deps/transformers/pytorch_utils.py:120 in forward, code: x = x.view(size_out)
        view_13: "f32[2, 32, 768]" = torch.ops.aten.reshape.default(add_tensor_15, [2, 32, 768]);  add_tensor_15 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:310 in forward, code: hidden_states = residual + feed_forward_hidden_states
        add_11: "f32[2, 32, 768]" = torch.ops.aten.add.Tensor(add_6, view_13);  add_6 = view_13 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:276 in forward, code: hidden_states = self.ln_1(hidden_states)
        var_mean_2 = torch.ops.aten.var_mean.correction(add_11, [2], correction = 0, keepdim = True)
        getitem_11: "f32[2, 32, 1]" = var_mean_2[0]
        getitem_12: "f32[2, 32, 1]" = var_mean_2[1];  var_mean_2 = None
        sub_4: "f32[2, 32, 768]" = torch.ops.aten.sub.Tensor(add_11, getitem_12);  getitem_12 = None
        add_12: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_11, 1e-05);  getitem_11 = None
        rsqrt_2: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_12);  add_12 = None
        mul_8: "f32[2, 32, 768]" = torch.ops.aten.mul.Tensor(sub_4, rsqrt_2);  sub_4 = rsqrt_2 = None
        mul_9: "f32[2, 32, 768]" = torch.ops.aten.mul.Tensor(mul_8, arg14_1);  mul_8 = arg14_1 = None
        add_13: "f32[2, 32, 768]" = torch.ops.aten.add.Tensor(mul_9, arg15_1);  mul_9 = arg15_1 = None

        # File: /workspace/work/model/deps/transformers/pytorch_utils.py:119 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_14: "f32[64, 768]" = torch.ops.aten.reshape.default(add_13, [-1, 768]);  add_13 = None
        addmm_4: "f32[64, 2304]" = torch.ops.aten.addmm.default(arg16_1, view_14, arg17_1);  arg16_1 = view_14 = arg17_1 = None

        # File: /workspace/work/model/deps/transformers/pytorch_utils.py:120 in forward, code: x = x.view(size_out)
        view_15: "f32[2, 32, 2304]" = torch.ops.aten.reshape.default(addmm_4, [2, 32, 2304]);  addmm_4 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:187 in forward, code: query_states, key_states, value_states = self.c_attn(hidden_states).split(self.split_size, dim=2)
        split_1 = torch.ops.aten.split.Tensor(view_15, 768, 2);  view_15 = None
        getitem_13: "f32[2, 32, 768]" = split_1[0]
        getitem_14: "f32[2, 32, 768]" = split_1[1]
        getitem_15: "f32[2, 32, 768]" = split_1[2];  split_1 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:193 in forward, code: query_states = query_states.view(shape_q).transpose(1, 2)
        view_18: "f32[2, 32, 12, 64]" = torch.ops.aten.reshape.default(getitem_13, [2, 32, -1, 64]);  getitem_13 = None
        permute_6: "f32[2, 12, 32, 64]" = torch.ops.aten.permute.default(view_18, [0, 2, 1, 3]);  view_18 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:189 in forward, code: key_states = key_states.view(shape_kv).transpose(1, 2)
        view_16: "f32[2, 32, 12, 64]" = torch.ops.aten.reshape.default(getitem_14, [2, 32, -1, 64]);  getitem_14 = None
        permute_4: "f32[2, 12, 32, 64]" = torch.ops.aten.permute.default(view_16, [0, 2, 1, 3]);  view_16 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:190 in forward, code: value_states = value_states.view(shape_kv).transpose(1, 2)
        view_17: "f32[2, 32, 12, 64]" = torch.ops.aten.reshape.default(getitem_15, [2, 32, -1, 64]);  getitem_15 = None
        permute_5: "f32[2, 12, 32, 64]" = torch.ops.aten.permute.default(view_17, [0, 2, 1, 3]);  view_17 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_1 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_6, permute_4, permute_5, expand_3, False, scale = 0.125);  permute_6 = permute_4 = permute_5 = None
        getitem_16: "f32[2, 12, 32, 64]" = _scaled_dot_product_efficient_attention_1[0];  _scaled_dot_product_efficient_attention_1 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_7: "f32[2, 32, 12, 64]" = torch.ops.aten.permute.default(getitem_16, [0, 2, 1, 3]);  getitem_16 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:224 in forward, code: attn_output = attn_output.reshape(*attn_output.shape[:-2], -1).contiguous()
        view_20: "f32[2, 32, 768]" = torch.ops.aten.reshape.default(permute_7, [2, 32, -1]);  permute_7 = None

        # File: /workspace/work/model/deps/transformers/pytorch_utils.py:119 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_21: "f32[64, 768]" = torch.ops.aten.reshape.default(view_20, [-1, 768]);  view_20 = None
        mm_default_14: "f32[64, 768]" = torch.ops.aten.mm.default(view_21, arg19_1);  view_21 = arg19_1 = None
        add_tensor_14: "f32[64, 768]" = torch.ops.aten.add.Tensor(arg18_1, mm_default_14);  arg18_1 = mm_default_14 = None

        # File: /workspace/work/model/deps/transformers/pytorch_utils.py:120 in forward, code: x = x.view(size_out)
        view_22: "f32[2, 32, 768]" = torch.ops.aten.reshape.default(add_tensor_14, [2, 32, 768]);  add_tensor_14 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:285 in forward, code: hidden_states = attn_output + residual
        add_14: "f32[2, 32, 768]" = torch.ops.aten.add.Tensor(view_22, add_11);  view_22 = add_11 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:307 in forward, code: hidden_states = self.ln_2(hidden_states)
        var_mean_3 = torch.ops.aten.var_mean.correction(add_14, [2], correction = 0, keepdim = True)
        getitem_20: "f32[2, 32, 1]" = var_mean_3[0]
        getitem_21: "f32[2, 32, 1]" = var_mean_3[1];  var_mean_3 = None
        sub_5: "f32[2, 32, 768]" = torch.ops.aten.sub.Tensor(add_14, getitem_21);  getitem_21 = None
        add_15: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_20, 1e-05);  getitem_20 = None
        rsqrt_3: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_15);  add_15 = None
        mul_10: "f32[2, 32, 768]" = torch.ops.aten.mul.Tensor(sub_5, rsqrt_3);  sub_5 = rsqrt_3 = None
        mul_11: "f32[2, 32, 768]" = torch.ops.aten.mul.Tensor(mul_10, arg20_1);  mul_10 = arg20_1 = None
        add_16: "f32[2, 32, 768]" = torch.ops.aten.add.Tensor(mul_11, arg21_1);  mul_11 = arg21_1 = None

        # File: /workspace/work/model/deps/transformers/pytorch_utils.py:119 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_23: "f32[64, 768]" = torch.ops.aten.reshape.default(add_16, [-1, 768]);  add_16 = None
        mm_default_13: "f32[64, 3072]" = torch.ops.aten.mm.default(view_23, arg23_1);  view_23 = arg23_1 = None
        add_tensor_13: "f32[64, 3072]" = torch.ops.aten.add.Tensor(arg22_1, mm_default_13);  arg22_1 = mm_default_13 = None

        # File: /workspace/work/model/deps/transformers/pytorch_utils.py:120 in forward, code: x = x.view(size_out)
        view_24: "f32[2, 32, 3072]" = torch.ops.aten.reshape.default(add_tensor_13, [2, 32, 3072]);  add_tensor_13 = None

        # File: /workspace/work/model/deps/transformers/activations.py:66 in forward, code: return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))
        mul_12: "f32[2, 32, 3072]" = torch.ops.aten.mul.Tensor(view_24, 0.5)
        pow_2: "f32[2, 32, 3072]" = torch.ops.aten.pow.Tensor_Scalar(view_24, 3.0)
        mul_13: "f32[2, 32, 3072]" = torch.ops.aten.mul.Tensor(pow_2, 0.044715);  pow_2 = None
        add_17: "f32[2, 32, 3072]" = torch.ops.aten.add.Tensor(view_24, mul_13);  view_24 = mul_13 = None
        mul_14: "f32[2, 32, 3072]" = torch.ops.aten.mul.Tensor(add_17, 0.7978845608028654);  add_17 = None
        tanh_1: "f32[2, 32, 3072]" = torch.ops.aten.tanh.default(mul_14);  mul_14 = None
        add_18: "f32[2, 32, 3072]" = torch.ops.aten.add.Tensor(tanh_1, 1.0);  tanh_1 = None
        mul_15: "f32[2, 32, 3072]" = torch.ops.aten.mul.Tensor(mul_12, add_18);  mul_12 = add_18 = None

        # File: /workspace/work/model/deps/transformers/pytorch_utils.py:119 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_25: "f32[64, 3072]" = torch.ops.aten.reshape.default(mul_15, [-1, 3072]);  mul_15 = None
        mm_default_12: "f32[64, 768]" = torch.ops.aten.mm.default(view_25, arg25_1);  view_25 = arg25_1 = None
        add_tensor_12: "f32[64, 768]" = torch.ops.aten.add.Tensor(arg24_1, mm_default_12);  arg24_1 = mm_default_12 = None

        # File: /workspace/work/model/deps/transformers/pytorch_utils.py:120 in forward, code: x = x.view(size_out)
        view_26: "f32[2, 32, 768]" = torch.ops.aten.reshape.default(add_tensor_12, [2, 32, 768]);  add_tensor_12 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:310 in forward, code: hidden_states = residual + feed_forward_hidden_states
        add_19: "f32[2, 32, 768]" = torch.ops.aten.add.Tensor(add_14, view_26);  add_14 = view_26 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:276 in forward, code: hidden_states = self.ln_1(hidden_states)
        var_mean_4 = torch.ops.aten.var_mean.correction(add_19, [2], correction = 0, keepdim = True)
        getitem_22: "f32[2, 32, 1]" = var_mean_4[0]
        getitem_23: "f32[2, 32, 1]" = var_mean_4[1];  var_mean_4 = None
        sub_6: "f32[2, 32, 768]" = torch.ops.aten.sub.Tensor(add_19, getitem_23);  getitem_23 = None
        add_20: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_22, 1e-05);  getitem_22 = None
        rsqrt_4: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_20);  add_20 = None
        mul_16: "f32[2, 32, 768]" = torch.ops.aten.mul.Tensor(sub_6, rsqrt_4);  sub_6 = rsqrt_4 = None
        mul_17: "f32[2, 32, 768]" = torch.ops.aten.mul.Tensor(mul_16, arg26_1);  mul_16 = arg26_1 = None
        add_21: "f32[2, 32, 768]" = torch.ops.aten.add.Tensor(mul_17, arg27_1);  mul_17 = arg27_1 = None

        # File: /workspace/work/model/deps/transformers/pytorch_utils.py:119 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_27: "f32[64, 768]" = torch.ops.aten.reshape.default(add_21, [-1, 768]);  add_21 = None
        addmm_8: "f32[64, 2304]" = torch.ops.aten.addmm.default(arg28_1, view_27, arg29_1);  arg28_1 = view_27 = arg29_1 = None

        # File: /workspace/work/model/deps/transformers/pytorch_utils.py:120 in forward, code: x = x.view(size_out)
        view_28: "f32[2, 32, 2304]" = torch.ops.aten.reshape.default(addmm_8, [2, 32, 2304]);  addmm_8 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:187 in forward, code: query_states, key_states, value_states = self.c_attn(hidden_states).split(self.split_size, dim=2)
        split_2 = torch.ops.aten.split.Tensor(view_28, 768, 2);  view_28 = None
        getitem_24: "f32[2, 32, 768]" = split_2[0]
        getitem_25: "f32[2, 32, 768]" = split_2[1]
        getitem_26: "f32[2, 32, 768]" = split_2[2];  split_2 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:193 in forward, code: query_states = query_states.view(shape_q).transpose(1, 2)
        view_31: "f32[2, 32, 12, 64]" = torch.ops.aten.reshape.default(getitem_24, [2, 32, -1, 64]);  getitem_24 = None
        permute_10: "f32[2, 12, 32, 64]" = torch.ops.aten.permute.default(view_31, [0, 2, 1, 3]);  view_31 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:189 in forward, code: key_states = key_states.view(shape_kv).transpose(1, 2)
        view_29: "f32[2, 32, 12, 64]" = torch.ops.aten.reshape.default(getitem_25, [2, 32, -1, 64]);  getitem_25 = None
        permute_8: "f32[2, 12, 32, 64]" = torch.ops.aten.permute.default(view_29, [0, 2, 1, 3]);  view_29 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:190 in forward, code: value_states = value_states.view(shape_kv).transpose(1, 2)
        view_30: "f32[2, 32, 12, 64]" = torch.ops.aten.reshape.default(getitem_26, [2, 32, -1, 64]);  getitem_26 = None
        permute_9: "f32[2, 12, 32, 64]" = torch.ops.aten.permute.default(view_30, [0, 2, 1, 3]);  view_30 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_2 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_10, permute_8, permute_9, expand_3, False, scale = 0.125);  permute_10 = permute_8 = permute_9 = None
        getitem_27: "f32[2, 12, 32, 64]" = _scaled_dot_product_efficient_attention_2[0];  _scaled_dot_product_efficient_attention_2 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_11: "f32[2, 32, 12, 64]" = torch.ops.aten.permute.default(getitem_27, [0, 2, 1, 3]);  getitem_27 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:224 in forward, code: attn_output = attn_output.reshape(*attn_output.shape[:-2], -1).contiguous()
        view_33: "f32[2, 32, 768]" = torch.ops.aten.reshape.default(permute_11, [2, 32, -1]);  permute_11 = None

        # File: /workspace/work/model/deps/transformers/pytorch_utils.py:119 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_34: "f32[64, 768]" = torch.ops.aten.reshape.default(view_33, [-1, 768]);  view_33 = None
        mm_default_11: "f32[64, 768]" = torch.ops.aten.mm.default(view_34, arg31_1);  view_34 = arg31_1 = None
        add_tensor_11: "f32[64, 768]" = torch.ops.aten.add.Tensor(arg30_1, mm_default_11);  arg30_1 = mm_default_11 = None

        # File: /workspace/work/model/deps/transformers/pytorch_utils.py:120 in forward, code: x = x.view(size_out)
        view_35: "f32[2, 32, 768]" = torch.ops.aten.reshape.default(add_tensor_11, [2, 32, 768]);  add_tensor_11 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:285 in forward, code: hidden_states = attn_output + residual
        add_22: "f32[2, 32, 768]" = torch.ops.aten.add.Tensor(view_35, add_19);  view_35 = add_19 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:307 in forward, code: hidden_states = self.ln_2(hidden_states)
        var_mean_5 = torch.ops.aten.var_mean.correction(add_22, [2], correction = 0, keepdim = True)
        getitem_31: "f32[2, 32, 1]" = var_mean_5[0]
        getitem_32: "f32[2, 32, 1]" = var_mean_5[1];  var_mean_5 = None
        sub_7: "f32[2, 32, 768]" = torch.ops.aten.sub.Tensor(add_22, getitem_32);  getitem_32 = None
        add_23: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_31, 1e-05);  getitem_31 = None
        rsqrt_5: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_23);  add_23 = None
        mul_18: "f32[2, 32, 768]" = torch.ops.aten.mul.Tensor(sub_7, rsqrt_5);  sub_7 = rsqrt_5 = None
        mul_19: "f32[2, 32, 768]" = torch.ops.aten.mul.Tensor(mul_18, arg32_1);  mul_18 = arg32_1 = None
        add_24: "f32[2, 32, 768]" = torch.ops.aten.add.Tensor(mul_19, arg33_1);  mul_19 = arg33_1 = None

        # File: /workspace/work/model/deps/transformers/pytorch_utils.py:119 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_36: "f32[64, 768]" = torch.ops.aten.reshape.default(add_24, [-1, 768]);  add_24 = None
        mm_default_10: "f32[64, 3072]" = torch.ops.aten.mm.default(view_36, arg35_1);  view_36 = arg35_1 = None
        add_tensor_10: "f32[64, 3072]" = torch.ops.aten.add.Tensor(arg34_1, mm_default_10);  arg34_1 = mm_default_10 = None

        # File: /workspace/work/model/deps/transformers/pytorch_utils.py:120 in forward, code: x = x.view(size_out)
        view_37: "f32[2, 32, 3072]" = torch.ops.aten.reshape.default(add_tensor_10, [2, 32, 3072]);  add_tensor_10 = None

        # File: /workspace/work/model/deps/transformers/activations.py:66 in forward, code: return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))
        mul_20: "f32[2, 32, 3072]" = torch.ops.aten.mul.Tensor(view_37, 0.5)
        pow_3: "f32[2, 32, 3072]" = torch.ops.aten.pow.Tensor_Scalar(view_37, 3.0)
        mul_21: "f32[2, 32, 3072]" = torch.ops.aten.mul.Tensor(pow_3, 0.044715);  pow_3 = None
        add_25: "f32[2, 32, 3072]" = torch.ops.aten.add.Tensor(view_37, mul_21);  view_37 = mul_21 = None
        mul_22: "f32[2, 32, 3072]" = torch.ops.aten.mul.Tensor(add_25, 0.7978845608028654);  add_25 = None
        tanh_2: "f32[2, 32, 3072]" = torch.ops.aten.tanh.default(mul_22);  mul_22 = None
        add_26: "f32[2, 32, 3072]" = torch.ops.aten.add.Tensor(tanh_2, 1.0);  tanh_2 = None
        mul_23: "f32[2, 32, 3072]" = torch.ops.aten.mul.Tensor(mul_20, add_26);  mul_20 = add_26 = None

        # File: /workspace/work/model/deps/transformers/pytorch_utils.py:119 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_38: "f32[64, 3072]" = torch.ops.aten.reshape.default(mul_23, [-1, 3072]);  mul_23 = None
        mm_default_9: "f32[64, 768]" = torch.ops.aten.mm.default(view_38, arg37_1);  view_38 = arg37_1 = None
        add_tensor_9: "f32[64, 768]" = torch.ops.aten.add.Tensor(arg36_1, mm_default_9);  arg36_1 = mm_default_9 = None

        # File: /workspace/work/model/deps/transformers/pytorch_utils.py:120 in forward, code: x = x.view(size_out)
        view_39: "f32[2, 32, 768]" = torch.ops.aten.reshape.default(add_tensor_9, [2, 32, 768]);  add_tensor_9 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:310 in forward, code: hidden_states = residual + feed_forward_hidden_states
        add_27: "f32[2, 32, 768]" = torch.ops.aten.add.Tensor(add_22, view_39);  add_22 = view_39 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:276 in forward, code: hidden_states = self.ln_1(hidden_states)
        var_mean_6 = torch.ops.aten.var_mean.correction(add_27, [2], correction = 0, keepdim = True)
        getitem_33: "f32[2, 32, 1]" = var_mean_6[0]
        getitem_34: "f32[2, 32, 1]" = var_mean_6[1];  var_mean_6 = None
        sub_8: "f32[2, 32, 768]" = torch.ops.aten.sub.Tensor(add_27, getitem_34);  getitem_34 = None
        add_28: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_33, 1e-05);  getitem_33 = None
        rsqrt_6: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_28);  add_28 = None
        mul_24: "f32[2, 32, 768]" = torch.ops.aten.mul.Tensor(sub_8, rsqrt_6);  sub_8 = rsqrt_6 = None
        mul_25: "f32[2, 32, 768]" = torch.ops.aten.mul.Tensor(mul_24, arg38_1);  mul_24 = arg38_1 = None
        add_29: "f32[2, 32, 768]" = torch.ops.aten.add.Tensor(mul_25, arg39_1);  mul_25 = arg39_1 = None

        # File: /workspace/work/model/deps/transformers/pytorch_utils.py:119 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_40: "f32[64, 768]" = torch.ops.aten.reshape.default(add_29, [-1, 768]);  add_29 = None
        addmm_12: "f32[64, 2304]" = torch.ops.aten.addmm.default(arg40_1, view_40, arg41_1);  arg40_1 = view_40 = arg41_1 = None

        # File: /workspace/work/model/deps/transformers/pytorch_utils.py:120 in forward, code: x = x.view(size_out)
        view_41: "f32[2, 32, 2304]" = torch.ops.aten.reshape.default(addmm_12, [2, 32, 2304]);  addmm_12 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:187 in forward, code: query_states, key_states, value_states = self.c_attn(hidden_states).split(self.split_size, dim=2)
        split_3 = torch.ops.aten.split.Tensor(view_41, 768, 2);  view_41 = None
        getitem_35: "f32[2, 32, 768]" = split_3[0]
        getitem_36: "f32[2, 32, 768]" = split_3[1]
        getitem_37: "f32[2, 32, 768]" = split_3[2];  split_3 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:193 in forward, code: query_states = query_states.view(shape_q).transpose(1, 2)
        view_44: "f32[2, 32, 12, 64]" = torch.ops.aten.reshape.default(getitem_35, [2, 32, -1, 64]);  getitem_35 = None
        permute_14: "f32[2, 12, 32, 64]" = torch.ops.aten.permute.default(view_44, [0, 2, 1, 3]);  view_44 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:189 in forward, code: key_states = key_states.view(shape_kv).transpose(1, 2)
        view_42: "f32[2, 32, 12, 64]" = torch.ops.aten.reshape.default(getitem_36, [2, 32, -1, 64]);  getitem_36 = None
        permute_12: "f32[2, 12, 32, 64]" = torch.ops.aten.permute.default(view_42, [0, 2, 1, 3]);  view_42 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:190 in forward, code: value_states = value_states.view(shape_kv).transpose(1, 2)
        view_43: "f32[2, 32, 12, 64]" = torch.ops.aten.reshape.default(getitem_37, [2, 32, -1, 64]);  getitem_37 = None
        permute_13: "f32[2, 12, 32, 64]" = torch.ops.aten.permute.default(view_43, [0, 2, 1, 3]);  view_43 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_3 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_14, permute_12, permute_13, expand_3, False, scale = 0.125);  permute_14 = permute_12 = permute_13 = None
        getitem_38: "f32[2, 12, 32, 64]" = _scaled_dot_product_efficient_attention_3[0];  _scaled_dot_product_efficient_attention_3 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_15: "f32[2, 32, 12, 64]" = torch.ops.aten.permute.default(getitem_38, [0, 2, 1, 3]);  getitem_38 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:224 in forward, code: attn_output = attn_output.reshape(*attn_output.shape[:-2], -1).contiguous()
        view_46: "f32[2, 32, 768]" = torch.ops.aten.reshape.default(permute_15, [2, 32, -1]);  permute_15 = None

        # File: /workspace/work/model/deps/transformers/pytorch_utils.py:119 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_47: "f32[64, 768]" = torch.ops.aten.reshape.default(view_46, [-1, 768]);  view_46 = None
        mm_default_8: "f32[64, 768]" = torch.ops.aten.mm.default(view_47, arg43_1);  view_47 = arg43_1 = None
        add_tensor_8: "f32[64, 768]" = torch.ops.aten.add.Tensor(arg42_1, mm_default_8);  arg42_1 = mm_default_8 = None

        # File: /workspace/work/model/deps/transformers/pytorch_utils.py:120 in forward, code: x = x.view(size_out)
        view_48: "f32[2, 32, 768]" = torch.ops.aten.reshape.default(add_tensor_8, [2, 32, 768]);  add_tensor_8 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:285 in forward, code: hidden_states = attn_output + residual
        add_30: "f32[2, 32, 768]" = torch.ops.aten.add.Tensor(view_48, add_27);  view_48 = add_27 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:307 in forward, code: hidden_states = self.ln_2(hidden_states)
        var_mean_7 = torch.ops.aten.var_mean.correction(add_30, [2], correction = 0, keepdim = True)
        getitem_42: "f32[2, 32, 1]" = var_mean_7[0]
        getitem_43: "f32[2, 32, 1]" = var_mean_7[1];  var_mean_7 = None
        sub_9: "f32[2, 32, 768]" = torch.ops.aten.sub.Tensor(add_30, getitem_43);  getitem_43 = None
        add_31: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_42, 1e-05);  getitem_42 = None
        rsqrt_7: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_31);  add_31 = None
        mul_26: "f32[2, 32, 768]" = torch.ops.aten.mul.Tensor(sub_9, rsqrt_7);  sub_9 = rsqrt_7 = None
        mul_27: "f32[2, 32, 768]" = torch.ops.aten.mul.Tensor(mul_26, arg44_1);  mul_26 = arg44_1 = None
        add_32: "f32[2, 32, 768]" = torch.ops.aten.add.Tensor(mul_27, arg45_1);  mul_27 = arg45_1 = None

        # File: /workspace/work/model/deps/transformers/pytorch_utils.py:119 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_49: "f32[64, 768]" = torch.ops.aten.reshape.default(add_32, [-1, 768]);  add_32 = None
        mm_default_7: "f32[64, 3072]" = torch.ops.aten.mm.default(view_49, arg47_1);  view_49 = arg47_1 = None
        add_tensor_7: "f32[64, 3072]" = torch.ops.aten.add.Tensor(arg46_1, mm_default_7);  arg46_1 = mm_default_7 = None

        # File: /workspace/work/model/deps/transformers/pytorch_utils.py:120 in forward, code: x = x.view(size_out)
        view_50: "f32[2, 32, 3072]" = torch.ops.aten.reshape.default(add_tensor_7, [2, 32, 3072]);  add_tensor_7 = None

        # File: /workspace/work/model/deps/transformers/activations.py:66 in forward, code: return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))
        mul_28: "f32[2, 32, 3072]" = torch.ops.aten.mul.Tensor(view_50, 0.5)
        pow_4: "f32[2, 32, 3072]" = torch.ops.aten.pow.Tensor_Scalar(view_50, 3.0)
        mul_29: "f32[2, 32, 3072]" = torch.ops.aten.mul.Tensor(pow_4, 0.044715);  pow_4 = None
        add_33: "f32[2, 32, 3072]" = torch.ops.aten.add.Tensor(view_50, mul_29);  view_50 = mul_29 = None
        mul_30: "f32[2, 32, 3072]" = torch.ops.aten.mul.Tensor(add_33, 0.7978845608028654);  add_33 = None
        tanh_3: "f32[2, 32, 3072]" = torch.ops.aten.tanh.default(mul_30);  mul_30 = None
        add_34: "f32[2, 32, 3072]" = torch.ops.aten.add.Tensor(tanh_3, 1.0);  tanh_3 = None
        mul_31: "f32[2, 32, 3072]" = torch.ops.aten.mul.Tensor(mul_28, add_34);  mul_28 = add_34 = None

        # File: /workspace/work/model/deps/transformers/pytorch_utils.py:119 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_51: "f32[64, 3072]" = torch.ops.aten.reshape.default(mul_31, [-1, 3072]);  mul_31 = None
        mm_default_6: "f32[64, 768]" = torch.ops.aten.mm.default(view_51, arg49_1);  view_51 = arg49_1 = None
        add_tensor_6: "f32[64, 768]" = torch.ops.aten.add.Tensor(arg48_1, mm_default_6);  arg48_1 = mm_default_6 = None

        # File: /workspace/work/model/deps/transformers/pytorch_utils.py:120 in forward, code: x = x.view(size_out)
        view_52: "f32[2, 32, 768]" = torch.ops.aten.reshape.default(add_tensor_6, [2, 32, 768]);  add_tensor_6 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:310 in forward, code: hidden_states = residual + feed_forward_hidden_states
        add_35: "f32[2, 32, 768]" = torch.ops.aten.add.Tensor(add_30, view_52);  add_30 = view_52 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:276 in forward, code: hidden_states = self.ln_1(hidden_states)
        var_mean_8 = torch.ops.aten.var_mean.correction(add_35, [2], correction = 0, keepdim = True)
        getitem_44: "f32[2, 32, 1]" = var_mean_8[0]
        getitem_45: "f32[2, 32, 1]" = var_mean_8[1];  var_mean_8 = None
        sub_10: "f32[2, 32, 768]" = torch.ops.aten.sub.Tensor(add_35, getitem_45);  getitem_45 = None
        add_36: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_44, 1e-05);  getitem_44 = None
        rsqrt_8: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_36);  add_36 = None
        mul_32: "f32[2, 32, 768]" = torch.ops.aten.mul.Tensor(sub_10, rsqrt_8);  sub_10 = rsqrt_8 = None
        mul_33: "f32[2, 32, 768]" = torch.ops.aten.mul.Tensor(mul_32, arg50_1);  mul_32 = arg50_1 = None
        add_37: "f32[2, 32, 768]" = torch.ops.aten.add.Tensor(mul_33, arg51_1);  mul_33 = arg51_1 = None

        # File: /workspace/work/model/deps/transformers/pytorch_utils.py:119 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_53: "f32[64, 768]" = torch.ops.aten.reshape.default(add_37, [-1, 768]);  add_37 = None
        addmm_16: "f32[64, 2304]" = torch.ops.aten.addmm.default(arg52_1, view_53, arg53_1);  arg52_1 = view_53 = arg53_1 = None

        # File: /workspace/work/model/deps/transformers/pytorch_utils.py:120 in forward, code: x = x.view(size_out)
        view_54: "f32[2, 32, 2304]" = torch.ops.aten.reshape.default(addmm_16, [2, 32, 2304]);  addmm_16 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:187 in forward, code: query_states, key_states, value_states = self.c_attn(hidden_states).split(self.split_size, dim=2)
        split_4 = torch.ops.aten.split.Tensor(view_54, 768, 2);  view_54 = None
        getitem_46: "f32[2, 32, 768]" = split_4[0]
        getitem_47: "f32[2, 32, 768]" = split_4[1]
        getitem_48: "f32[2, 32, 768]" = split_4[2];  split_4 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:193 in forward, code: query_states = query_states.view(shape_q).transpose(1, 2)
        view_57: "f32[2, 32, 12, 64]" = torch.ops.aten.reshape.default(getitem_46, [2, 32, -1, 64]);  getitem_46 = None
        permute_18: "f32[2, 12, 32, 64]" = torch.ops.aten.permute.default(view_57, [0, 2, 1, 3]);  view_57 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:189 in forward, code: key_states = key_states.view(shape_kv).transpose(1, 2)
        view_55: "f32[2, 32, 12, 64]" = torch.ops.aten.reshape.default(getitem_47, [2, 32, -1, 64]);  getitem_47 = None
        permute_16: "f32[2, 12, 32, 64]" = torch.ops.aten.permute.default(view_55, [0, 2, 1, 3]);  view_55 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:190 in forward, code: value_states = value_states.view(shape_kv).transpose(1, 2)
        view_56: "f32[2, 32, 12, 64]" = torch.ops.aten.reshape.default(getitem_48, [2, 32, -1, 64]);  getitem_48 = None
        permute_17: "f32[2, 12, 32, 64]" = torch.ops.aten.permute.default(view_56, [0, 2, 1, 3]);  view_56 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_4 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_18, permute_16, permute_17, expand_3, False, scale = 0.125);  permute_18 = permute_16 = permute_17 = None
        getitem_49: "f32[2, 12, 32, 64]" = _scaled_dot_product_efficient_attention_4[0];  _scaled_dot_product_efficient_attention_4 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_19: "f32[2, 32, 12, 64]" = torch.ops.aten.permute.default(getitem_49, [0, 2, 1, 3]);  getitem_49 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:224 in forward, code: attn_output = attn_output.reshape(*attn_output.shape[:-2], -1).contiguous()
        view_59: "f32[2, 32, 768]" = torch.ops.aten.reshape.default(permute_19, [2, 32, -1]);  permute_19 = None

        # File: /workspace/work/model/deps/transformers/pytorch_utils.py:119 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_60: "f32[64, 768]" = torch.ops.aten.reshape.default(view_59, [-1, 768]);  view_59 = None
        mm_default_5: "f32[64, 768]" = torch.ops.aten.mm.default(view_60, arg55_1);  view_60 = arg55_1 = None
        add_tensor_5: "f32[64, 768]" = torch.ops.aten.add.Tensor(arg54_1, mm_default_5);  arg54_1 = mm_default_5 = None

        # File: /workspace/work/model/deps/transformers/pytorch_utils.py:120 in forward, code: x = x.view(size_out)
        view_61: "f32[2, 32, 768]" = torch.ops.aten.reshape.default(add_tensor_5, [2, 32, 768]);  add_tensor_5 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:285 in forward, code: hidden_states = attn_output + residual
        add_38: "f32[2, 32, 768]" = torch.ops.aten.add.Tensor(view_61, add_35);  view_61 = add_35 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:307 in forward, code: hidden_states = self.ln_2(hidden_states)
        var_mean_9 = torch.ops.aten.var_mean.correction(add_38, [2], correction = 0, keepdim = True)
        getitem_53: "f32[2, 32, 1]" = var_mean_9[0]
        getitem_54: "f32[2, 32, 1]" = var_mean_9[1];  var_mean_9 = None
        sub_11: "f32[2, 32, 768]" = torch.ops.aten.sub.Tensor(add_38, getitem_54);  getitem_54 = None
        add_39: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_53, 1e-05);  getitem_53 = None
        rsqrt_9: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_39);  add_39 = None
        mul_34: "f32[2, 32, 768]" = torch.ops.aten.mul.Tensor(sub_11, rsqrt_9);  sub_11 = rsqrt_9 = None
        mul_35: "f32[2, 32, 768]" = torch.ops.aten.mul.Tensor(mul_34, arg56_1);  mul_34 = arg56_1 = None
        add_40: "f32[2, 32, 768]" = torch.ops.aten.add.Tensor(mul_35, arg57_1);  mul_35 = arg57_1 = None

        # File: /workspace/work/model/deps/transformers/pytorch_utils.py:119 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_62: "f32[64, 768]" = torch.ops.aten.reshape.default(add_40, [-1, 768]);  add_40 = None
        mm_default_4: "f32[64, 3072]" = torch.ops.aten.mm.default(view_62, arg59_1);  view_62 = arg59_1 = None
        add_tensor_4: "f32[64, 3072]" = torch.ops.aten.add.Tensor(arg58_1, mm_default_4);  arg58_1 = mm_default_4 = None

        # File: /workspace/work/model/deps/transformers/pytorch_utils.py:120 in forward, code: x = x.view(size_out)
        view_63: "f32[2, 32, 3072]" = torch.ops.aten.reshape.default(add_tensor_4, [2, 32, 3072]);  add_tensor_4 = None

        # File: /workspace/work/model/deps/transformers/activations.py:66 in forward, code: return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))
        mul_36: "f32[2, 32, 3072]" = torch.ops.aten.mul.Tensor(view_63, 0.5)
        pow_5: "f32[2, 32, 3072]" = torch.ops.aten.pow.Tensor_Scalar(view_63, 3.0)
        mul_37: "f32[2, 32, 3072]" = torch.ops.aten.mul.Tensor(pow_5, 0.044715);  pow_5 = None
        add_41: "f32[2, 32, 3072]" = torch.ops.aten.add.Tensor(view_63, mul_37);  view_63 = mul_37 = None
        mul_38: "f32[2, 32, 3072]" = torch.ops.aten.mul.Tensor(add_41, 0.7978845608028654);  add_41 = None
        tanh_4: "f32[2, 32, 3072]" = torch.ops.aten.tanh.default(mul_38);  mul_38 = None
        add_42: "f32[2, 32, 3072]" = torch.ops.aten.add.Tensor(tanh_4, 1.0);  tanh_4 = None
        mul_39: "f32[2, 32, 3072]" = torch.ops.aten.mul.Tensor(mul_36, add_42);  mul_36 = add_42 = None

        # File: /workspace/work/model/deps/transformers/pytorch_utils.py:119 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_64: "f32[64, 3072]" = torch.ops.aten.reshape.default(mul_39, [-1, 3072]);  mul_39 = None
        mm_default_3: "f32[64, 768]" = torch.ops.aten.mm.default(view_64, arg61_1);  view_64 = arg61_1 = None
        add_tensor_3: "f32[64, 768]" = torch.ops.aten.add.Tensor(arg60_1, mm_default_3);  arg60_1 = mm_default_3 = None

        # File: /workspace/work/model/deps/transformers/pytorch_utils.py:120 in forward, code: x = x.view(size_out)
        view_65: "f32[2, 32, 768]" = torch.ops.aten.reshape.default(add_tensor_3, [2, 32, 768]);  add_tensor_3 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:310 in forward, code: hidden_states = residual + feed_forward_hidden_states
        add_43: "f32[2, 32, 768]" = torch.ops.aten.add.Tensor(add_38, view_65);  add_38 = view_65 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:276 in forward, code: hidden_states = self.ln_1(hidden_states)
        var_mean_10 = torch.ops.aten.var_mean.correction(add_43, [2], correction = 0, keepdim = True)
        getitem_55: "f32[2, 32, 1]" = var_mean_10[0]
        getitem_56: "f32[2, 32, 1]" = var_mean_10[1];  var_mean_10 = None
        sub_12: "f32[2, 32, 768]" = torch.ops.aten.sub.Tensor(add_43, getitem_56);  getitem_56 = None
        add_44: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_55, 1e-05);  getitem_55 = None
        rsqrt_10: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_44);  add_44 = None
        mul_40: "f32[2, 32, 768]" = torch.ops.aten.mul.Tensor(sub_12, rsqrt_10);  sub_12 = rsqrt_10 = None
        mul_41: "f32[2, 32, 768]" = torch.ops.aten.mul.Tensor(mul_40, arg62_1);  mul_40 = arg62_1 = None
        add_45: "f32[2, 32, 768]" = torch.ops.aten.add.Tensor(mul_41, arg63_1);  mul_41 = arg63_1 = None

        # File: /workspace/work/model/deps/transformers/pytorch_utils.py:119 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_66: "f32[64, 768]" = torch.ops.aten.reshape.default(add_45, [-1, 768]);  add_45 = None
        addmm_20: "f32[64, 2304]" = torch.ops.aten.addmm.default(arg64_1, view_66, arg65_1);  arg64_1 = view_66 = arg65_1 = None

        # File: /workspace/work/model/deps/transformers/pytorch_utils.py:120 in forward, code: x = x.view(size_out)
        view_67: "f32[2, 32, 2304]" = torch.ops.aten.reshape.default(addmm_20, [2, 32, 2304]);  addmm_20 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:187 in forward, code: query_states, key_states, value_states = self.c_attn(hidden_states).split(self.split_size, dim=2)
        split_5 = torch.ops.aten.split.Tensor(view_67, 768, 2);  view_67 = None
        getitem_57: "f32[2, 32, 768]" = split_5[0]
        getitem_58: "f32[2, 32, 768]" = split_5[1]
        getitem_59: "f32[2, 32, 768]" = split_5[2];  split_5 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:193 in forward, code: query_states = query_states.view(shape_q).transpose(1, 2)
        view_70: "f32[2, 32, 12, 64]" = torch.ops.aten.reshape.default(getitem_57, [2, 32, -1, 64]);  getitem_57 = None
        permute_22: "f32[2, 12, 32, 64]" = torch.ops.aten.permute.default(view_70, [0, 2, 1, 3]);  view_70 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:189 in forward, code: key_states = key_states.view(shape_kv).transpose(1, 2)
        view_68: "f32[2, 32, 12, 64]" = torch.ops.aten.reshape.default(getitem_58, [2, 32, -1, 64]);  getitem_58 = None
        permute_20: "f32[2, 12, 32, 64]" = torch.ops.aten.permute.default(view_68, [0, 2, 1, 3]);  view_68 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:190 in forward, code: value_states = value_states.view(shape_kv).transpose(1, 2)
        view_69: "f32[2, 32, 12, 64]" = torch.ops.aten.reshape.default(getitem_59, [2, 32, -1, 64]);  getitem_59 = None
        permute_21: "f32[2, 12, 32, 64]" = torch.ops.aten.permute.default(view_69, [0, 2, 1, 3]);  view_69 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_5 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_22, permute_20, permute_21, expand_3, False, scale = 0.125);  permute_22 = permute_20 = permute_21 = expand_3 = None
        getitem_60: "f32[2, 12, 32, 64]" = _scaled_dot_product_efficient_attention_5[0];  _scaled_dot_product_efficient_attention_5 = None

        # File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_23: "f32[2, 32, 12, 64]" = torch.ops.aten.permute.default(getitem_60, [0, 2, 1, 3]);  getitem_60 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:224 in forward, code: attn_output = attn_output.reshape(*attn_output.shape[:-2], -1).contiguous()
        view_72: "f32[2, 32, 768]" = torch.ops.aten.reshape.default(permute_23, [2, 32, -1]);  permute_23 = None

        # File: /workspace/work/model/deps/transformers/pytorch_utils.py:119 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_73: "f32[64, 768]" = torch.ops.aten.reshape.default(view_72, [-1, 768]);  view_72 = None
        mm_default_2: "f32[64, 768]" = torch.ops.aten.mm.default(view_73, arg67_1);  view_73 = arg67_1 = None
        add_tensor_2: "f32[64, 768]" = torch.ops.aten.add.Tensor(arg66_1, mm_default_2);  arg66_1 = mm_default_2 = None

        # File: /workspace/work/model/deps/transformers/pytorch_utils.py:120 in forward, code: x = x.view(size_out)
        view_74: "f32[2, 32, 768]" = torch.ops.aten.reshape.default(add_tensor_2, [2, 32, 768]);  add_tensor_2 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:285 in forward, code: hidden_states = attn_output + residual
        add_46: "f32[2, 32, 768]" = torch.ops.aten.add.Tensor(view_74, add_43);  view_74 = add_43 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:307 in forward, code: hidden_states = self.ln_2(hidden_states)
        var_mean_11 = torch.ops.aten.var_mean.correction(add_46, [2], correction = 0, keepdim = True)
        getitem_64: "f32[2, 32, 1]" = var_mean_11[0]
        getitem_65: "f32[2, 32, 1]" = var_mean_11[1];  var_mean_11 = None
        sub_13: "f32[2, 32, 768]" = torch.ops.aten.sub.Tensor(add_46, getitem_65);  getitem_65 = None
        add_47: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_64, 1e-05);  getitem_64 = None
        rsqrt_11: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_47);  add_47 = None
        mul_42: "f32[2, 32, 768]" = torch.ops.aten.mul.Tensor(sub_13, rsqrt_11);  sub_13 = rsqrt_11 = None
        mul_43: "f32[2, 32, 768]" = torch.ops.aten.mul.Tensor(mul_42, arg68_1);  mul_42 = arg68_1 = None
        add_48: "f32[2, 32, 768]" = torch.ops.aten.add.Tensor(mul_43, arg69_1);  mul_43 = arg69_1 = None

        # File: /workspace/work/model/deps/transformers/pytorch_utils.py:119 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_75: "f32[64, 768]" = torch.ops.aten.reshape.default(add_48, [-1, 768]);  add_48 = None
        mm_default_1: "f32[64, 3072]" = torch.ops.aten.mm.default(view_75, arg71_1);  view_75 = arg71_1 = None
        add_tensor_1: "f32[64, 3072]" = torch.ops.aten.add.Tensor(arg70_1, mm_default_1);  arg70_1 = mm_default_1 = None

        # File: /workspace/work/model/deps/transformers/pytorch_utils.py:120 in forward, code: x = x.view(size_out)
        view_76: "f32[2, 32, 3072]" = torch.ops.aten.reshape.default(add_tensor_1, [2, 32, 3072]);  add_tensor_1 = None

        # File: /workspace/work/model/deps/transformers/activations.py:66 in forward, code: return 0.5 * input * (1.0 + torch.tanh(math.sqrt(2.0 / math.pi) * (input + 0.044715 * torch.pow(input, 3.0))))
        mul_44: "f32[2, 32, 3072]" = torch.ops.aten.mul.Tensor(view_76, 0.5)
        pow_6: "f32[2, 32, 3072]" = torch.ops.aten.pow.Tensor_Scalar(view_76, 3.0)
        mul_45: "f32[2, 32, 3072]" = torch.ops.aten.mul.Tensor(pow_6, 0.044715);  pow_6 = None
        add_49: "f32[2, 32, 3072]" = torch.ops.aten.add.Tensor(view_76, mul_45);  view_76 = mul_45 = None
        mul_46: "f32[2, 32, 3072]" = torch.ops.aten.mul.Tensor(add_49, 0.7978845608028654);  add_49 = None
        tanh_5: "f32[2, 32, 3072]" = torch.ops.aten.tanh.default(mul_46);  mul_46 = None
        add_50: "f32[2, 32, 3072]" = torch.ops.aten.add.Tensor(tanh_5, 1.0);  tanh_5 = None
        mul_47: "f32[2, 32, 3072]" = torch.ops.aten.mul.Tensor(mul_44, add_50);  mul_44 = add_50 = None

        # File: /workspace/work/model/deps/transformers/pytorch_utils.py:119 in forward, code: x = torch.addmm(self.bias, x.view(-1, x.size(-1)), self.weight)
        view_77: "f32[64, 3072]" = torch.ops.aten.reshape.default(mul_47, [-1, 3072]);  mul_47 = None
        mm_default: "f32[64, 768]" = torch.ops.aten.mm.default(view_77, arg73_1);  view_77 = arg73_1 = None
        add_tensor: "f32[64, 768]" = torch.ops.aten.add.Tensor(arg72_1, mm_default);  arg72_1 = mm_default = None

        # File: /workspace/work/model/deps/transformers/pytorch_utils.py:120 in forward, code: x = x.view(size_out)
        view_78: "f32[2, 32, 768]" = torch.ops.aten.reshape.default(add_tensor, [2, 32, 768]);  add_tensor = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:310 in forward, code: hidden_states = residual + feed_forward_hidden_states
        add_51: "f32[2, 32, 768]" = torch.ops.aten.add.Tensor(add_46, view_78);  add_46 = view_78 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:619 in forward, code: hidden_states = self.ln_f(hidden_states)
        var_mean_12 = torch.ops.aten.var_mean.correction(add_51, [2], correction = 0, keepdim = True)
        getitem_66: "f32[2, 32, 1]" = var_mean_12[0]
        getitem_67: "f32[2, 32, 1]" = var_mean_12[1];  var_mean_12 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:698 in forward, code: logits = self.lm_head(hidden_states)
        permute_24: "f32[768, 50257]" = self._frozen_param76

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:619 in forward, code: hidden_states = self.ln_f(hidden_states)
        sub_14: "f32[2, 32, 768]" = torch.ops.aten.sub.Tensor(add_51, getitem_67);  add_51 = getitem_67 = None
        add_52: "f32[2, 32, 1]" = torch.ops.aten.add.Tensor(getitem_66, 1e-05);  getitem_66 = None
        rsqrt_12: "f32[2, 32, 1]" = torch.ops.aten.rsqrt.default(add_52);  add_52 = None
        mul_48: "f32[2, 32, 768]" = torch.ops.aten.mul.Tensor(sub_14, rsqrt_12);  sub_14 = rsqrt_12 = None
        mul_49: "f32[2, 32, 768]" = torch.ops.aten.mul.Tensor(mul_48, arg74_1);  mul_48 = arg74_1 = None
        add_53: "f32[2, 32, 768]" = torch.ops.aten.add.Tensor(mul_49, arg75_1);  mul_49 = arg75_1 = None

        # File: /workspace/work/model/deps/transformers/models/gpt2/modeling_gpt2.py:698 in forward, code: logits = self.lm_head(hidden_states)
        view_80: "f32[64, 768]" = torch.ops.aten.reshape.default(add_53, [64, 768]);  add_53 = None
        mm: "f32[64, 50257]" = torch.ops.aten.mm.default(view_80, permute_24);  view_80 = permute_24 = None
        view_81: "f32[2, 32, 50257]" = torch.ops.aten.reshape.default(mm, [2, 32, 50257]);  mm = None
        return (view_81,)
