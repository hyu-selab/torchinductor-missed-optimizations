class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "i64[2, 32]", primals_3: "f32[8]", primals_4: "f32[512]", primals_6: "f32[1536, 512]", primals_8: "f32[512, 512]", primals_10: "f32[512]", primals_12: "f32[2048, 512]", primals_14: "f32[512, 2048]", primals_16: "f32[512]", primals_18: "f32[1536, 512]", primals_20: "f32[512, 512]", primals_22: "f32[512]", primals_24: "f32[2048, 512]", primals_26: "f32[512, 2048]", primals_28: "f32[512]", primals_30: "f32[1536, 512]", primals_32: "f32[512, 512]", primals_34: "f32[512]", primals_36: "f32[2048, 512]", primals_38: "f32[512, 2048]", primals_40: "f32[512]", primals_42: "f32[1536, 512]", primals_44: "f32[512, 512]", primals_46: "f32[512]", primals_48: "f32[2048, 512]", primals_50: "f32[512, 2048]", primals_52: "f32[512]", primals_54: "f32[1536, 512]", primals_56: "f32[512, 512]", primals_58: "f32[512]", primals_60: "f32[2048, 512]", primals_62: "f32[512, 2048]", primals_64: "f32[512]", primals_66: "f32[1536, 512]", primals_68: "f32[512, 512]", primals_70: "f32[512]", primals_72: "f32[2048, 512]", primals_74: "f32[512, 2048]", primals_76: "f32[512]", primals_78: "f32[50304, 512]", embedding: "f32[2, 32, 512]", getitem_1: "f32[2, 32, 1]", rsqrt: "f32[2, 32, 1]", view_1: "f32[64, 512]", getitem_4: "f32[2, 8, 32, 64]", cat_3: "f32[2, 8, 32, 64]", cat_4: "f32[2, 8, 32, 64]", where: "f32[2, 1, 32, 32]", getitem_5: "f32[2, 8, 32, 64]", getitem_6: "f32[2, 8, 32]", getitem_7: "i64[]", getitem_8: "i64[]", view_8: "f32[64, 512]", addmm_2: "f32[64, 2048]", view_10: "f32[64, 2048]", mul_14: "f32[2, 32, 512]", view_12: "f32[64, 512]", getitem_15: "f32[2, 8, 32, 64]", cat_7: "f32[2, 8, 32, 64]", cat_8: "f32[2, 8, 32, 64]", getitem_16: "f32[2, 8, 32, 64]", getitem_17: "f32[2, 8, 32]", getitem_18: "i64[]", getitem_19: "i64[]", view_19: "f32[64, 512]", addmm_6: "f32[64, 2048]", view_21: "f32[64, 2048]", mul_25: "f32[2, 32, 512]", view_23: "f32[64, 512]", getitem_26: "f32[2, 8, 32, 64]", cat_11: "f32[2, 8, 32, 64]", cat_12: "f32[2, 8, 32, 64]", getitem_27: "f32[2, 8, 32, 64]", getitem_28: "f32[2, 8, 32]", getitem_29: "i64[]", getitem_30: "i64[]", view_30: "f32[64, 512]", addmm_10: "f32[64, 2048]", view_32: "f32[64, 2048]", mul_36: "f32[2, 32, 512]", view_34: "f32[64, 512]", getitem_37: "f32[2, 8, 32, 64]", cat_15: "f32[2, 8, 32, 64]", cat_16: "f32[2, 8, 32, 64]", getitem_38: "f32[2, 8, 32, 64]", getitem_39: "f32[2, 8, 32]", getitem_40: "i64[]", getitem_41: "i64[]", view_41: "f32[64, 512]", addmm_14: "f32[64, 2048]", view_43: "f32[64, 2048]", mul_47: "f32[2, 32, 512]", view_45: "f32[64, 512]", getitem_48: "f32[2, 8, 32, 64]", cat_19: "f32[2, 8, 32, 64]", cat_20: "f32[2, 8, 32, 64]", getitem_49: "f32[2, 8, 32, 64]", getitem_50: "f32[2, 8, 32]", getitem_51: "i64[]", getitem_52: "i64[]", view_52: "f32[64, 512]", addmm_18: "f32[64, 2048]", view_54: "f32[64, 2048]", mul_58: "f32[2, 32, 512]", view_56: "f32[64, 512]", getitem_59: "f32[2, 8, 32, 64]", cat_23: "f32[2, 8, 32, 64]", cat_24: "f32[2, 8, 32, 64]", getitem_60: "f32[2, 8, 32, 64]", getitem_61: "f32[2, 8, 32]", getitem_62: "i64[]", getitem_63: "i64[]", view_63: "f32[64, 512]", addmm_22: "f32[64, 2048]", view_65: "f32[64, 2048]", mul_69: "f32[2, 32, 512]", view_67: "f32[64, 512]", div: "f32[2, 32, 1]", div_1: "f32[2, 32, 1]", div_3: "f32[2, 32, 1]", div_5: "f32[2, 32, 1]", div_7: "f32[2, 32, 1]", div_9: "f32[2, 32, 1]", tangents_1: "f32[2, 32, 50304]"):
        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:446 in forward, code: logits = self.lm_head(hidden_states)
        view_69: "f32[64, 50304]" = torch.ops.aten.reshape.default(tangents_1, [64, 50304]);  tangents_1 = None
        permute_37: "f32[50304, 64]" = torch.ops.aten.permute.default(view_69, [1, 0])
        mm_1: "f32[50304, 512]" = torch.ops.aten.mm.default(permute_37, view_67);  permute_37 = view_67 = None
        permute_36: "f32[512, 50304]" = torch.ops.aten.permute.default(primals_78, [1, 0]);  primals_78 = None
        permute_39: "f32[50304, 512]" = torch.ops.aten.permute.default(permute_36, [1, 0]);  permute_36 = None
        mm_2: "f32[64, 512]" = torch.ops.aten.mm.default(view_69, permute_39);  view_69 = permute_39 = None
        view_70: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(mm_2, [2, 32, 512]);  mm_2 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:357 in forward, code: hidden_states = self.final_layer_norm(hidden_states)
        mul_72: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(view_70, primals_76);  primals_76 = None
        mul_73: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_72, 512)
        sum_1: "f32[2, 32, 1]" = torch.ops.aten.sum.dim_IntList(mul_72, [2], True)
        mul_74: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_72, mul_69);  mul_72 = None
        sum_2: "f32[2, 32, 1]" = torch.ops.aten.sum.dim_IntList(mul_74, [2], True);  mul_74 = None
        mul_75: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_69, sum_2);  sum_2 = None
        sub_16: "f32[2, 32, 512]" = torch.ops.aten.sub.Tensor(mul_73, sum_1);  mul_73 = sum_1 = None
        sub_17: "f32[2, 32, 512]" = torch.ops.aten.sub.Tensor(sub_16, mul_75);  sub_16 = mul_75 = None
        mul_76: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(div, sub_17);  div = sub_17 = None
        mul_77: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(view_70, mul_69);  mul_69 = None
        sum_3: "f32[512]" = torch.ops.aten.sum.dim_IntList(mul_77, [0, 1]);  mul_77 = None
        sum_4: "f32[512]" = torch.ops.aten.sum.dim_IntList(view_70, [0, 1]);  view_70 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:48 in forward, code: hidden_states = self.dense_4h_to_h(hidden_states)
        view_71: "f32[64, 512]" = torch.ops.aten.reshape.default(mul_76, [64, 512])
        permute_35: "f32[2048, 512]" = torch.ops.aten.permute.default(primals_74, [1, 0]);  primals_74 = None
        permute_41: "f32[512, 2048]" = torch.ops.aten.permute.default(permute_35, [1, 0]);  permute_35 = None
        mm_3: "f32[64, 2048]" = torch.ops.aten.mm.default(view_71, permute_41);  permute_41 = None
        permute_42: "f32[512, 64]" = torch.ops.aten.permute.default(view_71, [1, 0])
        mm_4: "f32[512, 2048]" = torch.ops.aten.mm.default(permute_42, view_65);  view_65 = None
        sum_5: "f32[1, 512]" = torch.ops.aten.sum.dim_IntList(view_71, [0], True)
        view_72: "f32[512]" = torch.ops.aten.reshape.default(sum_5, [512]);  sum_5 = None
        view_73: "f32[2, 32, 2048]" = torch.ops.aten.reshape.default(mm_3, [2, 32, 2048]);  mm_3 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:46 in forward, code: hidden_states = self.dense_h_to_4h(hidden_states)
        view_64: "f32[2, 32, 2048]" = torch.ops.aten.reshape.default(addmm_22, [2, 32, 2048]);  addmm_22 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_67: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(view_64, 0.7071067811865476)
        erf_5: "f32[2, 32, 2048]" = torch.ops.aten.erf.default(mul_67);  mul_67 = None
        add_54: "f32[2, 32, 2048]" = torch.ops.aten.add.Tensor(erf_5, 1);  erf_5 = None
        mul_79: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(add_54, 0.5);  add_54 = None
        mul_80: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(view_64, view_64)
        mul_81: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(mul_80, -0.5);  mul_80 = None
        exp: "f32[2, 32, 2048]" = torch.ops.aten.exp.default(mul_81);  mul_81 = None
        mul_82: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(exp, 0.3989422804014327);  exp = None
        mul_83: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(view_64, mul_82);  view_64 = mul_82 = None
        add_60: "f32[2, 32, 2048]" = torch.ops.aten.add.Tensor(mul_79, mul_83);  mul_79 = mul_83 = None
        mul_84: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(view_73, add_60);  view_73 = add_60 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:46 in forward, code: hidden_states = self.dense_h_to_4h(hidden_states)
        view_74: "f32[64, 2048]" = torch.ops.aten.reshape.default(mul_84, [64, 2048]);  mul_84 = None
        permute_34: "f32[512, 2048]" = torch.ops.aten.permute.default(primals_72, [1, 0]);  primals_72 = None
        permute_45: "f32[2048, 512]" = torch.ops.aten.permute.default(permute_34, [1, 0]);  permute_34 = None
        mm_5: "f32[64, 512]" = torch.ops.aten.mm.default(view_74, permute_45);  permute_45 = None
        permute_46: "f32[2048, 64]" = torch.ops.aten.permute.default(view_74, [1, 0])
        mm_6: "f32[2048, 512]" = torch.ops.aten.mm.default(permute_46, view_63);  permute_46 = view_63 = None
        sum_6: "f32[1, 2048]" = torch.ops.aten.sum.dim_IntList(view_74, [0], True);  view_74 = None
        view_75: "f32[2048]" = torch.ops.aten.reshape.default(sum_6, [2048]);  sum_6 = None
        view_76: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(mm_5, [2, 32, 512]);  mm_5 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:261 in forward, code: mlp_output = self.mlp(self.post_attention_layernorm(hidden_states))
        mul_86: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(view_76, primals_70);  primals_70 = None
        mul_87: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_86, 512)
        sum_7: "f32[2, 32, 1]" = torch.ops.aten.sum.dim_IntList(mul_86, [2], True)
        mul_88: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_86, mul_58);  mul_86 = None
        sum_8: "f32[2, 32, 1]" = torch.ops.aten.sum.dim_IntList(mul_88, [2], True);  mul_88 = None
        mul_89: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_58, sum_8);  sum_8 = None
        sub_19: "f32[2, 32, 512]" = torch.ops.aten.sub.Tensor(mul_87, sum_7);  mul_87 = sum_7 = None
        sub_20: "f32[2, 32, 512]" = torch.ops.aten.sub.Tensor(sub_19, mul_89);  sub_19 = mul_89 = None
        mul_90: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(div_1, sub_20);  sub_20 = None
        mul_91: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(view_76, mul_58)
        sum_9: "f32[512]" = torch.ops.aten.sum.dim_IntList(mul_91, [0, 1]);  mul_91 = None
        sum_10: "f32[512]" = torch.ops.aten.sum.dim_IntList(view_76, [0, 1]);  view_76 = None
        add_61: "f32[2, 32, 512]" = torch.ops.aten.add.Tensor(mul_76, mul_90);  mul_76 = mul_90 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:223 in forward, code: attn_output = self.dense(attn_output)
        permute_33: "f32[512, 512]" = torch.ops.aten.permute.default(primals_68, [1, 0]);  primals_68 = None
        permute_49: "f32[512, 512]" = torch.ops.aten.permute.default(permute_33, [1, 0]);  permute_33 = None
        mm_7: "f32[64, 512]" = torch.ops.aten.mm.default(view_71, permute_49);  permute_49 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_32: "f32[2, 32, 8, 64]" = torch.ops.aten.permute.default(getitem_60, [0, 2, 1, 3])

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:222 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_60: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(permute_32, [2, 32, -1]);  permute_32 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:223 in forward, code: attn_output = self.dense(attn_output)
        view_61: "f32[64, 512]" = torch.ops.aten.reshape.default(view_60, [64, 512]);  view_60 = None
        mm_8: "f32[512, 512]" = torch.ops.aten.mm.default(permute_42, view_61);  permute_42 = view_61 = None
        sum_11: "f32[1, 512]" = torch.ops.aten.sum.dim_IntList(view_71, [0], True);  view_71 = None
        view_78: "f32[512]" = torch.ops.aten.reshape.default(sum_11, [512]);  sum_11 = None
        view_79: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(mm_7, [2, 32, 512]);  mm_7 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:222 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_80: "f32[2, 32, 8, 64]" = torch.ops.aten.reshape.default(view_79, [2, 32, 8, 64]);  view_79 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_53: "f32[2, 8, 32, 64]" = torch.ops.aten.permute.default(view_80, [0, 2, 1, 3]);  view_80 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        expand_4: "f32[2, 8, 32, 32]" = torch.ops.aten.expand.default(where, [2, 8, 32, 32]);  where = None
        _scaled_dot_product_efficient_attention_backward = torch.ops.aten._scaled_dot_product_efficient_attention_backward.default(permute_53, cat_23, cat_24, getitem_59, expand_4, getitem_60, getitem_61, getitem_62, getitem_63, 0.0, [True, True, True, False], scale = 0.125);  permute_53 = cat_23 = cat_24 = getitem_59 = getitem_60 = getitem_61 = getitem_62 = getitem_63 = None
        getitem_68: "f32[2, 8, 32, 64]" = _scaled_dot_product_efficient_attention_backward[0]
        getitem_69: "f32[2, 8, 32, 64]" = _scaled_dot_product_efficient_attention_backward[1]
        getitem_70: "f32[2, 8, 32, 64]" = _scaled_dot_product_efficient_attention_backward[2];  _scaled_dot_product_efficient_attention_backward = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:139 in apply_rotary_pos_emb, code: k_embed = torch.cat([k_embed, k_pass], dim=-1)
        slice_52: "f32[2, 8, 32, 16]" = torch.ops.aten.slice.Tensor(getitem_69, 3, 0, 16)
        slice_53: "f32[2, 8, 32, 48]" = torch.ops.aten.slice.Tensor(getitem_69, 3, 16, 64);  getitem_69 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:138 in apply_rotary_pos_emb, code: q_embed = torch.cat([q_embed, q_pass], dim=-1)
        slice_54: "f32[2, 8, 32, 16]" = torch.ops.aten.slice.Tensor(getitem_68, 3, 0, 16)
        slice_55: "f32[2, 8, 32, 48]" = torch.ops.aten.slice.Tensor(getitem_68, 3, 16, 64);  getitem_68 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:333 in forward, code: position_ids = torch.arange(inputs_embeds.shape[1], device=inputs_embeds.device) + past_seen_tokens
        iota: "i64[32]" = torch.ops.prims.iota.default(32, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:334 in forward, code: position_ids = position_ids.unsqueeze(0)
        unsqueeze: "i64[1, 32]" = torch.ops.aten.unsqueeze.default(iota, 0);  iota = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:92 in forward, code: freqs = position_ids[..., None].float() * self.inv_freq.to(device=x.device, dtype=torch.float)
        unsqueeze_10: "i64[1, 32, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze, 2);  unsqueeze = None
        convert_element_type: "f32[1, 32, 1]" = torch.ops.prims.convert_element_type.default(unsqueeze_10, torch.float32);  unsqueeze_10 = None
        mul: "f32[1, 32, 8]" = torch.ops.aten.mul.Tensor(convert_element_type, primals_3);  convert_element_type = primals_3 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:93 in forward, code: emb = torch.cat((freqs, freqs), dim=-1)
        unsqueeze_11: "f32[1, 32, 1, 8]" = torch.ops.aten.unsqueeze.default(mul, 2);  mul = None
        expand_3: "f32[1, 32, 2, 8]" = torch.ops.aten.expand.default(unsqueeze_11, [1, 32, 2, 8]);  unsqueeze_11 = None
        clone: "f32[1, 32, 2, 8]" = torch.ops.aten.clone.default(expand_3, memory_format = torch.contiguous_format);  expand_3 = None
        view: "f32[1, 32, 16]" = torch.ops.aten.reshape.default(clone, [1, 32, 16]);  clone = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:95 in forward, code: sin = emb.sin() * self.attention_scaling
        sin: "f32[1, 32, 16]" = torch.ops.aten.sin.default(view)

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:126 in apply_rotary_pos_emb, code: sin = sin.unsqueeze(unsqueeze_dim)
        unsqueeze_13: "f32[1, 1, 32, 16]" = torch.ops.aten.unsqueeze.default(sin, 1);  sin = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:135 in apply_rotary_pos_emb, code: k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)
        mul_92: "f32[2, 8, 32, 16]" = torch.ops.aten.mul.Tensor(slice_52, unsqueeze_13)

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:104 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        slice_56: "f32[2, 8, 32, 8]" = torch.ops.aten.slice.Tensor(mul_92, 3, 0, 8)
        slice_57: "f32[2, 8, 32, 8]" = torch.ops.aten.slice.Tensor(mul_92, 3, 8, 16);  mul_92 = None
        neg_12: "f32[2, 8, 32, 8]" = torch.ops.aten.neg.default(slice_56);  slice_56 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:103 in rotate_half, code: x2 = x[..., x.shape[-1] // 2 :]
        full_default_13: "f32[2, 8, 32, 16]" = torch.ops.aten.full.default([2, 8, 32, 16], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # No stacktrace found for following nodes
        slice_scatter_default: "f32[2, 8, 32, 16]" = torch.ops.aten.slice_scatter.default(full_default_13, neg_12, 3, 8, 9223372036854775807);  neg_12 = None
        slice_scatter_default_1: "f32[2, 8, 32, 16]" = torch.ops.aten.slice_scatter.default(full_default_13, slice_57, 3, 0, 8);  slice_57 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:102 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        add_62: "f32[2, 8, 32, 16]" = torch.ops.aten.add.Tensor(slice_scatter_default, slice_scatter_default_1);  slice_scatter_default = slice_scatter_default_1 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:94 in forward, code: cos = emb.cos() * self.attention_scaling
        cos: "f32[1, 32, 16]" = torch.ops.aten.cos.default(view);  view = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:125 in apply_rotary_pos_emb, code: cos = cos.unsqueeze(unsqueeze_dim)
        unsqueeze_12: "f32[1, 1, 32, 16]" = torch.ops.aten.unsqueeze.default(cos, 1);  cos = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:135 in apply_rotary_pos_emb, code: k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)
        mul_93: "f32[2, 8, 32, 16]" = torch.ops.aten.mul.Tensor(slice_52, unsqueeze_12);  slice_52 = None
        add_63: "f32[2, 8, 32, 16]" = torch.ops.aten.add.Tensor(add_62, mul_93);  add_62 = mul_93 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:134 in apply_rotary_pos_emb, code: q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
        mul_94: "f32[2, 8, 32, 16]" = torch.ops.aten.mul.Tensor(slice_54, unsqueeze_13)

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:104 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        slice_58: "f32[2, 8, 32, 8]" = torch.ops.aten.slice.Tensor(mul_94, 3, 0, 8)
        slice_59: "f32[2, 8, 32, 8]" = torch.ops.aten.slice.Tensor(mul_94, 3, 8, 16);  mul_94 = None
        neg_13: "f32[2, 8, 32, 8]" = torch.ops.aten.neg.default(slice_58);  slice_58 = None

        # No stacktrace found for following nodes
        slice_scatter_default_2: "f32[2, 8, 32, 16]" = torch.ops.aten.slice_scatter.default(full_default_13, neg_13, 3, 8, 9223372036854775807);  neg_13 = None
        slice_scatter_default_3: "f32[2, 8, 32, 16]" = torch.ops.aten.slice_scatter.default(full_default_13, slice_59, 3, 0, 8);  slice_59 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:102 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        add_64: "f32[2, 8, 32, 16]" = torch.ops.aten.add.Tensor(slice_scatter_default_2, slice_scatter_default_3);  slice_scatter_default_2 = slice_scatter_default_3 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:134 in apply_rotary_pos_emb, code: q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
        mul_95: "f32[2, 8, 32, 16]" = torch.ops.aten.mul.Tensor(slice_54, unsqueeze_12);  slice_54 = None
        add_65: "f32[2, 8, 32, 16]" = torch.ops.aten.add.Tensor(add_64, mul_95);  add_64 = mul_95 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:131 in apply_rotary_pos_emb, code: k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
        full_default_17: "f32[2, 8, 32, 64]" = torch.ops.aten.full.default([2, 8, 32, 64], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # No stacktrace found for following nodes
        slice_scatter_default_4: "f32[2, 8, 32, 64]" = torch.ops.aten.slice_scatter.default(full_default_17, slice_53, 3, 16, 9223372036854775807);  slice_53 = None
        slice_scatter_default_5: "f32[2, 8, 32, 64]" = torch.ops.aten.slice_scatter.default(full_default_17, add_63, 3, 0, 16);  add_63 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:131 in apply_rotary_pos_emb, code: k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
        add_66: "f32[2, 8, 32, 64]" = torch.ops.aten.add.Tensor(slice_scatter_default_4, slice_scatter_default_5);  slice_scatter_default_4 = slice_scatter_default_5 = None

        # No stacktrace found for following nodes
        slice_scatter_default_6: "f32[2, 8, 32, 64]" = torch.ops.aten.slice_scatter.default(full_default_17, slice_55, 3, 16, 9223372036854775807);  slice_55 = None
        slice_scatter_default_7: "f32[2, 8, 32, 64]" = torch.ops.aten.slice_scatter.default(full_default_17, add_65, 3, 0, 16);  add_65 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:130 in apply_rotary_pos_emb, code: q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
        add_67: "f32[2, 8, 32, 64]" = torch.ops.aten.add.Tensor(slice_scatter_default_6, slice_scatter_default_7);  slice_scatter_default_6 = slice_scatter_default_7 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:196 in forward, code: query_states, key_states, value_states = qkv.chunk(3, dim=-1)
        cat_25: "f32[2, 8, 32, 192]" = torch.ops.aten.cat.default([add_67, add_66, getitem_70], 3);  add_67 = add_66 = getitem_70 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:195 in forward, code: qkv = self.query_key_value(hidden_states).view(hidden_shape).transpose(1, 2)
        permute_54: "f32[2, 32, 8, 192]" = torch.ops.aten.permute.default(cat_25, [0, 2, 1, 3]);  cat_25 = None
        clone_2: "f32[2, 32, 8, 192]" = torch.ops.aten.clone.default(permute_54, memory_format = torch.contiguous_format);  permute_54 = None
        view_82: "f32[2, 32, 1536]" = torch.ops.aten.reshape.default(clone_2, [2, 32, 1536]);  clone_2 = None
        view_83: "f32[64, 1536]" = torch.ops.aten.reshape.default(view_82, [64, 1536]);  view_82 = None
        permute_30: "f32[512, 1536]" = torch.ops.aten.permute.default(primals_66, [1, 0]);  primals_66 = None
        permute_55: "f32[1536, 512]" = torch.ops.aten.permute.default(permute_30, [1, 0]);  permute_30 = None
        mm_9: "f32[64, 512]" = torch.ops.aten.mm.default(view_83, permute_55);  permute_55 = None
        permute_56: "f32[1536, 64]" = torch.ops.aten.permute.default(view_83, [1, 0])
        mm_10: "f32[1536, 512]" = torch.ops.aten.mm.default(permute_56, view_56);  permute_56 = view_56 = None
        sum_12: "f32[1, 1536]" = torch.ops.aten.sum.dim_IntList(view_83, [0], True);  view_83 = None
        view_84: "f32[1536]" = torch.ops.aten.reshape.default(sum_12, [1536]);  sum_12 = None
        view_85: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(mm_9, [2, 32, 512]);  mm_9 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:250 in forward, code: self.input_layernorm(hidden_states),
        mul_97: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(view_85, primals_64);  primals_64 = None
        mul_98: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_97, 512)
        sum_13: "f32[2, 32, 1]" = torch.ops.aten.sum.dim_IntList(mul_97, [2], True)
        mul_99: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_97, mul_58);  mul_97 = None
        sum_14: "f32[2, 32, 1]" = torch.ops.aten.sum.dim_IntList(mul_99, [2], True);  mul_99 = None
        mul_100: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_58, sum_14);  sum_14 = None
        sub_22: "f32[2, 32, 512]" = torch.ops.aten.sub.Tensor(mul_98, sum_13);  mul_98 = sum_13 = None
        sub_23: "f32[2, 32, 512]" = torch.ops.aten.sub.Tensor(sub_22, mul_100);  sub_22 = mul_100 = None
        mul_101: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(div_1, sub_23);  div_1 = sub_23 = None
        mul_102: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(view_85, mul_58);  mul_58 = None
        sum_15: "f32[512]" = torch.ops.aten.sum.dim_IntList(mul_102, [0, 1]);  mul_102 = None
        sum_16: "f32[512]" = torch.ops.aten.sum.dim_IntList(view_85, [0, 1]);  view_85 = None
        add_68: "f32[2, 32, 512]" = torch.ops.aten.add.Tensor(add_61, mul_101);  add_61 = mul_101 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:48 in forward, code: hidden_states = self.dense_4h_to_h(hidden_states)
        view_86: "f32[64, 512]" = torch.ops.aten.reshape.default(add_68, [64, 512])
        permute_29: "f32[2048, 512]" = torch.ops.aten.permute.default(primals_62, [1, 0]);  primals_62 = None
        permute_59: "f32[512, 2048]" = torch.ops.aten.permute.default(permute_29, [1, 0]);  permute_29 = None
        mm_11: "f32[64, 2048]" = torch.ops.aten.mm.default(view_86, permute_59);  permute_59 = None
        permute_60: "f32[512, 64]" = torch.ops.aten.permute.default(view_86, [1, 0])
        mm_12: "f32[512, 2048]" = torch.ops.aten.mm.default(permute_60, view_54);  view_54 = None
        sum_17: "f32[1, 512]" = torch.ops.aten.sum.dim_IntList(view_86, [0], True)
        view_87: "f32[512]" = torch.ops.aten.reshape.default(sum_17, [512]);  sum_17 = None
        view_88: "f32[2, 32, 2048]" = torch.ops.aten.reshape.default(mm_11, [2, 32, 2048]);  mm_11 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:46 in forward, code: hidden_states = self.dense_h_to_4h(hidden_states)
        view_53: "f32[2, 32, 2048]" = torch.ops.aten.reshape.default(addmm_18, [2, 32, 2048]);  addmm_18 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_56: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(view_53, 0.7071067811865476)
        erf_4: "f32[2, 32, 2048]" = torch.ops.aten.erf.default(mul_56);  mul_56 = None
        add_45: "f32[2, 32, 2048]" = torch.ops.aten.add.Tensor(erf_4, 1);  erf_4 = None
        mul_104: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(add_45, 0.5);  add_45 = None
        mul_105: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(view_53, view_53)
        mul_106: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(mul_105, -0.5);  mul_105 = None
        exp_1: "f32[2, 32, 2048]" = torch.ops.aten.exp.default(mul_106);  mul_106 = None
        mul_107: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(exp_1, 0.3989422804014327);  exp_1 = None
        mul_108: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(view_53, mul_107);  view_53 = mul_107 = None
        add_70: "f32[2, 32, 2048]" = torch.ops.aten.add.Tensor(mul_104, mul_108);  mul_104 = mul_108 = None
        mul_109: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(view_88, add_70);  view_88 = add_70 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:46 in forward, code: hidden_states = self.dense_h_to_4h(hidden_states)
        view_89: "f32[64, 2048]" = torch.ops.aten.reshape.default(mul_109, [64, 2048]);  mul_109 = None
        permute_28: "f32[512, 2048]" = torch.ops.aten.permute.default(primals_60, [1, 0]);  primals_60 = None
        permute_63: "f32[2048, 512]" = torch.ops.aten.permute.default(permute_28, [1, 0]);  permute_28 = None
        mm_13: "f32[64, 512]" = torch.ops.aten.mm.default(view_89, permute_63);  permute_63 = None
        permute_64: "f32[2048, 64]" = torch.ops.aten.permute.default(view_89, [1, 0])
        mm_14: "f32[2048, 512]" = torch.ops.aten.mm.default(permute_64, view_52);  permute_64 = view_52 = None
        sum_18: "f32[1, 2048]" = torch.ops.aten.sum.dim_IntList(view_89, [0], True);  view_89 = None
        view_90: "f32[2048]" = torch.ops.aten.reshape.default(sum_18, [2048]);  sum_18 = None
        view_91: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(mm_13, [2, 32, 512]);  mm_13 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:261 in forward, code: mlp_output = self.mlp(self.post_attention_layernorm(hidden_states))
        mul_111: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(view_91, primals_58);  primals_58 = None
        mul_112: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_111, 512)
        sum_19: "f32[2, 32, 1]" = torch.ops.aten.sum.dim_IntList(mul_111, [2], True)
        mul_113: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_111, mul_47);  mul_111 = None
        sum_20: "f32[2, 32, 1]" = torch.ops.aten.sum.dim_IntList(mul_113, [2], True);  mul_113 = None
        mul_114: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_47, sum_20);  sum_20 = None
        sub_25: "f32[2, 32, 512]" = torch.ops.aten.sub.Tensor(mul_112, sum_19);  mul_112 = sum_19 = None
        sub_26: "f32[2, 32, 512]" = torch.ops.aten.sub.Tensor(sub_25, mul_114);  sub_25 = mul_114 = None
        mul_115: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(div_3, sub_26);  sub_26 = None
        mul_116: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(view_91, mul_47)
        sum_21: "f32[512]" = torch.ops.aten.sum.dim_IntList(mul_116, [0, 1]);  mul_116 = None
        sum_22: "f32[512]" = torch.ops.aten.sum.dim_IntList(view_91, [0, 1]);  view_91 = None
        add_71: "f32[2, 32, 512]" = torch.ops.aten.add.Tensor(add_68, mul_115);  add_68 = mul_115 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:223 in forward, code: attn_output = self.dense(attn_output)
        permute_27: "f32[512, 512]" = torch.ops.aten.permute.default(primals_56, [1, 0]);  primals_56 = None
        permute_67: "f32[512, 512]" = torch.ops.aten.permute.default(permute_27, [1, 0]);  permute_27 = None
        mm_15: "f32[64, 512]" = torch.ops.aten.mm.default(view_86, permute_67);  permute_67 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_26: "f32[2, 32, 8, 64]" = torch.ops.aten.permute.default(getitem_49, [0, 2, 1, 3])

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:222 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_49: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(permute_26, [2, 32, -1]);  permute_26 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:223 in forward, code: attn_output = self.dense(attn_output)
        view_50: "f32[64, 512]" = torch.ops.aten.reshape.default(view_49, [64, 512]);  view_49 = None
        mm_16: "f32[512, 512]" = torch.ops.aten.mm.default(permute_60, view_50);  permute_60 = view_50 = None
        sum_23: "f32[1, 512]" = torch.ops.aten.sum.dim_IntList(view_86, [0], True);  view_86 = None
        view_93: "f32[512]" = torch.ops.aten.reshape.default(sum_23, [512]);  sum_23 = None
        view_94: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(mm_15, [2, 32, 512]);  mm_15 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:222 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_95: "f32[2, 32, 8, 64]" = torch.ops.aten.reshape.default(view_94, [2, 32, 8, 64]);  view_94 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_71: "f32[2, 8, 32, 64]" = torch.ops.aten.permute.default(view_95, [0, 2, 1, 3]);  view_95 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_backward_1 = torch.ops.aten._scaled_dot_product_efficient_attention_backward.default(permute_71, cat_19, cat_20, getitem_48, expand_4, getitem_49, getitem_50, getitem_51, getitem_52, 0.0, [True, True, True, False], scale = 0.125);  permute_71 = cat_19 = cat_20 = getitem_48 = getitem_49 = getitem_50 = getitem_51 = getitem_52 = None
        getitem_72: "f32[2, 8, 32, 64]" = _scaled_dot_product_efficient_attention_backward_1[0]
        getitem_73: "f32[2, 8, 32, 64]" = _scaled_dot_product_efficient_attention_backward_1[1]
        getitem_74: "f32[2, 8, 32, 64]" = _scaled_dot_product_efficient_attention_backward_1[2];  _scaled_dot_product_efficient_attention_backward_1 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:139 in apply_rotary_pos_emb, code: k_embed = torch.cat([k_embed, k_pass], dim=-1)
        slice_60: "f32[2, 8, 32, 16]" = torch.ops.aten.slice.Tensor(getitem_73, 3, 0, 16)
        slice_61: "f32[2, 8, 32, 48]" = torch.ops.aten.slice.Tensor(getitem_73, 3, 16, 64);  getitem_73 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:138 in apply_rotary_pos_emb, code: q_embed = torch.cat([q_embed, q_pass], dim=-1)
        slice_62: "f32[2, 8, 32, 16]" = torch.ops.aten.slice.Tensor(getitem_72, 3, 0, 16)
        slice_63: "f32[2, 8, 32, 48]" = torch.ops.aten.slice.Tensor(getitem_72, 3, 16, 64);  getitem_72 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:135 in apply_rotary_pos_emb, code: k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)
        mul_117: "f32[2, 8, 32, 16]" = torch.ops.aten.mul.Tensor(slice_60, unsqueeze_13)

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:104 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        slice_64: "f32[2, 8, 32, 8]" = torch.ops.aten.slice.Tensor(mul_117, 3, 0, 8)
        slice_65: "f32[2, 8, 32, 8]" = torch.ops.aten.slice.Tensor(mul_117, 3, 8, 16);  mul_117 = None
        neg_14: "f32[2, 8, 32, 8]" = torch.ops.aten.neg.default(slice_64);  slice_64 = None

        # No stacktrace found for following nodes
        slice_scatter_default_8: "f32[2, 8, 32, 16]" = torch.ops.aten.slice_scatter.default(full_default_13, neg_14, 3, 8, 9223372036854775807);  neg_14 = None
        slice_scatter_default_9: "f32[2, 8, 32, 16]" = torch.ops.aten.slice_scatter.default(full_default_13, slice_65, 3, 0, 8);  slice_65 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:102 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        add_72: "f32[2, 8, 32, 16]" = torch.ops.aten.add.Tensor(slice_scatter_default_8, slice_scatter_default_9);  slice_scatter_default_8 = slice_scatter_default_9 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:135 in apply_rotary_pos_emb, code: k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)
        mul_118: "f32[2, 8, 32, 16]" = torch.ops.aten.mul.Tensor(slice_60, unsqueeze_12);  slice_60 = None
        add_73: "f32[2, 8, 32, 16]" = torch.ops.aten.add.Tensor(add_72, mul_118);  add_72 = mul_118 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:134 in apply_rotary_pos_emb, code: q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
        mul_119: "f32[2, 8, 32, 16]" = torch.ops.aten.mul.Tensor(slice_62, unsqueeze_13)

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:104 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        slice_66: "f32[2, 8, 32, 8]" = torch.ops.aten.slice.Tensor(mul_119, 3, 0, 8)
        slice_67: "f32[2, 8, 32, 8]" = torch.ops.aten.slice.Tensor(mul_119, 3, 8, 16);  mul_119 = None
        neg_15: "f32[2, 8, 32, 8]" = torch.ops.aten.neg.default(slice_66);  slice_66 = None

        # No stacktrace found for following nodes
        slice_scatter_default_10: "f32[2, 8, 32, 16]" = torch.ops.aten.slice_scatter.default(full_default_13, neg_15, 3, 8, 9223372036854775807);  neg_15 = None
        slice_scatter_default_11: "f32[2, 8, 32, 16]" = torch.ops.aten.slice_scatter.default(full_default_13, slice_67, 3, 0, 8);  slice_67 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:102 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        add_74: "f32[2, 8, 32, 16]" = torch.ops.aten.add.Tensor(slice_scatter_default_10, slice_scatter_default_11);  slice_scatter_default_10 = slice_scatter_default_11 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:134 in apply_rotary_pos_emb, code: q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
        mul_120: "f32[2, 8, 32, 16]" = torch.ops.aten.mul.Tensor(slice_62, unsqueeze_12);  slice_62 = None
        add_75: "f32[2, 8, 32, 16]" = torch.ops.aten.add.Tensor(add_74, mul_120);  add_74 = mul_120 = None

        # No stacktrace found for following nodes
        slice_scatter_default_12: "f32[2, 8, 32, 64]" = torch.ops.aten.slice_scatter.default(full_default_17, slice_61, 3, 16, 9223372036854775807);  slice_61 = None
        slice_scatter_default_13: "f32[2, 8, 32, 64]" = torch.ops.aten.slice_scatter.default(full_default_17, add_73, 3, 0, 16);  add_73 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:131 in apply_rotary_pos_emb, code: k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
        add_76: "f32[2, 8, 32, 64]" = torch.ops.aten.add.Tensor(slice_scatter_default_12, slice_scatter_default_13);  slice_scatter_default_12 = slice_scatter_default_13 = None

        # No stacktrace found for following nodes
        slice_scatter_default_14: "f32[2, 8, 32, 64]" = torch.ops.aten.slice_scatter.default(full_default_17, slice_63, 3, 16, 9223372036854775807);  slice_63 = None
        slice_scatter_default_15: "f32[2, 8, 32, 64]" = torch.ops.aten.slice_scatter.default(full_default_17, add_75, 3, 0, 16);  add_75 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:130 in apply_rotary_pos_emb, code: q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
        add_77: "f32[2, 8, 32, 64]" = torch.ops.aten.add.Tensor(slice_scatter_default_14, slice_scatter_default_15);  slice_scatter_default_14 = slice_scatter_default_15 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:196 in forward, code: query_states, key_states, value_states = qkv.chunk(3, dim=-1)
        cat_26: "f32[2, 8, 32, 192]" = torch.ops.aten.cat.default([add_77, add_76, getitem_74], 3);  add_77 = add_76 = getitem_74 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:195 in forward, code: qkv = self.query_key_value(hidden_states).view(hidden_shape).transpose(1, 2)
        permute_72: "f32[2, 32, 8, 192]" = torch.ops.aten.permute.default(cat_26, [0, 2, 1, 3]);  cat_26 = None
        clone_3: "f32[2, 32, 8, 192]" = torch.ops.aten.clone.default(permute_72, memory_format = torch.contiguous_format);  permute_72 = None
        view_97: "f32[2, 32, 1536]" = torch.ops.aten.reshape.default(clone_3, [2, 32, 1536]);  clone_3 = None
        view_98: "f32[64, 1536]" = torch.ops.aten.reshape.default(view_97, [64, 1536]);  view_97 = None
        permute_24: "f32[512, 1536]" = torch.ops.aten.permute.default(primals_54, [1, 0]);  primals_54 = None
        permute_73: "f32[1536, 512]" = torch.ops.aten.permute.default(permute_24, [1, 0]);  permute_24 = None
        mm_17: "f32[64, 512]" = torch.ops.aten.mm.default(view_98, permute_73);  permute_73 = None
        permute_74: "f32[1536, 64]" = torch.ops.aten.permute.default(view_98, [1, 0])
        mm_18: "f32[1536, 512]" = torch.ops.aten.mm.default(permute_74, view_45);  permute_74 = view_45 = None
        sum_24: "f32[1, 1536]" = torch.ops.aten.sum.dim_IntList(view_98, [0], True);  view_98 = None
        view_99: "f32[1536]" = torch.ops.aten.reshape.default(sum_24, [1536]);  sum_24 = None
        view_100: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(mm_17, [2, 32, 512]);  mm_17 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:250 in forward, code: self.input_layernorm(hidden_states),
        mul_122: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(view_100, primals_52);  primals_52 = None
        mul_123: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_122, 512)
        sum_25: "f32[2, 32, 1]" = torch.ops.aten.sum.dim_IntList(mul_122, [2], True)
        mul_124: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_122, mul_47);  mul_122 = None
        sum_26: "f32[2, 32, 1]" = torch.ops.aten.sum.dim_IntList(mul_124, [2], True);  mul_124 = None
        mul_125: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_47, sum_26);  sum_26 = None
        sub_28: "f32[2, 32, 512]" = torch.ops.aten.sub.Tensor(mul_123, sum_25);  mul_123 = sum_25 = None
        sub_29: "f32[2, 32, 512]" = torch.ops.aten.sub.Tensor(sub_28, mul_125);  sub_28 = mul_125 = None
        mul_126: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(div_3, sub_29);  div_3 = sub_29 = None
        mul_127: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(view_100, mul_47);  mul_47 = None
        sum_27: "f32[512]" = torch.ops.aten.sum.dim_IntList(mul_127, [0, 1]);  mul_127 = None
        sum_28: "f32[512]" = torch.ops.aten.sum.dim_IntList(view_100, [0, 1]);  view_100 = None
        add_78: "f32[2, 32, 512]" = torch.ops.aten.add.Tensor(add_71, mul_126);  add_71 = mul_126 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:48 in forward, code: hidden_states = self.dense_4h_to_h(hidden_states)
        view_101: "f32[64, 512]" = torch.ops.aten.reshape.default(add_78, [64, 512])
        permute_23: "f32[2048, 512]" = torch.ops.aten.permute.default(primals_50, [1, 0]);  primals_50 = None
        permute_77: "f32[512, 2048]" = torch.ops.aten.permute.default(permute_23, [1, 0]);  permute_23 = None
        mm_19: "f32[64, 2048]" = torch.ops.aten.mm.default(view_101, permute_77);  permute_77 = None
        permute_78: "f32[512, 64]" = torch.ops.aten.permute.default(view_101, [1, 0])
        mm_20: "f32[512, 2048]" = torch.ops.aten.mm.default(permute_78, view_43);  view_43 = None
        sum_29: "f32[1, 512]" = torch.ops.aten.sum.dim_IntList(view_101, [0], True)
        view_102: "f32[512]" = torch.ops.aten.reshape.default(sum_29, [512]);  sum_29 = None
        view_103: "f32[2, 32, 2048]" = torch.ops.aten.reshape.default(mm_19, [2, 32, 2048]);  mm_19 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:46 in forward, code: hidden_states = self.dense_h_to_4h(hidden_states)
        view_42: "f32[2, 32, 2048]" = torch.ops.aten.reshape.default(addmm_14, [2, 32, 2048]);  addmm_14 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_45: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(view_42, 0.7071067811865476)
        erf_3: "f32[2, 32, 2048]" = torch.ops.aten.erf.default(mul_45);  mul_45 = None
        add_36: "f32[2, 32, 2048]" = torch.ops.aten.add.Tensor(erf_3, 1);  erf_3 = None
        mul_129: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(add_36, 0.5);  add_36 = None
        mul_130: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(view_42, view_42)
        mul_131: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(mul_130, -0.5);  mul_130 = None
        exp_2: "f32[2, 32, 2048]" = torch.ops.aten.exp.default(mul_131);  mul_131 = None
        mul_132: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(exp_2, 0.3989422804014327);  exp_2 = None
        mul_133: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(view_42, mul_132);  view_42 = mul_132 = None
        add_80: "f32[2, 32, 2048]" = torch.ops.aten.add.Tensor(mul_129, mul_133);  mul_129 = mul_133 = None
        mul_134: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(view_103, add_80);  view_103 = add_80 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:46 in forward, code: hidden_states = self.dense_h_to_4h(hidden_states)
        view_104: "f32[64, 2048]" = torch.ops.aten.reshape.default(mul_134, [64, 2048]);  mul_134 = None
        permute_22: "f32[512, 2048]" = torch.ops.aten.permute.default(primals_48, [1, 0]);  primals_48 = None
        permute_81: "f32[2048, 512]" = torch.ops.aten.permute.default(permute_22, [1, 0]);  permute_22 = None
        mm_21: "f32[64, 512]" = torch.ops.aten.mm.default(view_104, permute_81);  permute_81 = None
        permute_82: "f32[2048, 64]" = torch.ops.aten.permute.default(view_104, [1, 0])
        mm_22: "f32[2048, 512]" = torch.ops.aten.mm.default(permute_82, view_41);  permute_82 = view_41 = None
        sum_30: "f32[1, 2048]" = torch.ops.aten.sum.dim_IntList(view_104, [0], True);  view_104 = None
        view_105: "f32[2048]" = torch.ops.aten.reshape.default(sum_30, [2048]);  sum_30 = None
        view_106: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(mm_21, [2, 32, 512]);  mm_21 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:261 in forward, code: mlp_output = self.mlp(self.post_attention_layernorm(hidden_states))
        mul_136: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(view_106, primals_46);  primals_46 = None
        mul_137: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_136, 512)
        sum_31: "f32[2, 32, 1]" = torch.ops.aten.sum.dim_IntList(mul_136, [2], True)
        mul_138: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_136, mul_36);  mul_136 = None
        sum_32: "f32[2, 32, 1]" = torch.ops.aten.sum.dim_IntList(mul_138, [2], True);  mul_138 = None
        mul_139: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_36, sum_32);  sum_32 = None
        sub_31: "f32[2, 32, 512]" = torch.ops.aten.sub.Tensor(mul_137, sum_31);  mul_137 = sum_31 = None
        sub_32: "f32[2, 32, 512]" = torch.ops.aten.sub.Tensor(sub_31, mul_139);  sub_31 = mul_139 = None
        mul_140: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(div_5, sub_32);  sub_32 = None
        mul_141: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(view_106, mul_36)
        sum_33: "f32[512]" = torch.ops.aten.sum.dim_IntList(mul_141, [0, 1]);  mul_141 = None
        sum_34: "f32[512]" = torch.ops.aten.sum.dim_IntList(view_106, [0, 1]);  view_106 = None
        add_81: "f32[2, 32, 512]" = torch.ops.aten.add.Tensor(add_78, mul_140);  add_78 = mul_140 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:223 in forward, code: attn_output = self.dense(attn_output)
        permute_21: "f32[512, 512]" = torch.ops.aten.permute.default(primals_44, [1, 0]);  primals_44 = None
        permute_85: "f32[512, 512]" = torch.ops.aten.permute.default(permute_21, [1, 0]);  permute_21 = None
        mm_23: "f32[64, 512]" = torch.ops.aten.mm.default(view_101, permute_85);  permute_85 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_20: "f32[2, 32, 8, 64]" = torch.ops.aten.permute.default(getitem_38, [0, 2, 1, 3])

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:222 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_38: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(permute_20, [2, 32, -1]);  permute_20 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:223 in forward, code: attn_output = self.dense(attn_output)
        view_39: "f32[64, 512]" = torch.ops.aten.reshape.default(view_38, [64, 512]);  view_38 = None
        mm_24: "f32[512, 512]" = torch.ops.aten.mm.default(permute_78, view_39);  permute_78 = view_39 = None
        sum_35: "f32[1, 512]" = torch.ops.aten.sum.dim_IntList(view_101, [0], True);  view_101 = None
        view_108: "f32[512]" = torch.ops.aten.reshape.default(sum_35, [512]);  sum_35 = None
        view_109: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(mm_23, [2, 32, 512]);  mm_23 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:222 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_110: "f32[2, 32, 8, 64]" = torch.ops.aten.reshape.default(view_109, [2, 32, 8, 64]);  view_109 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_89: "f32[2, 8, 32, 64]" = torch.ops.aten.permute.default(view_110, [0, 2, 1, 3]);  view_110 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_backward_2 = torch.ops.aten._scaled_dot_product_efficient_attention_backward.default(permute_89, cat_15, cat_16, getitem_37, expand_4, getitem_38, getitem_39, getitem_40, getitem_41, 0.0, [True, True, True, False], scale = 0.125);  permute_89 = cat_15 = cat_16 = getitem_37 = getitem_38 = getitem_39 = getitem_40 = getitem_41 = None
        getitem_76: "f32[2, 8, 32, 64]" = _scaled_dot_product_efficient_attention_backward_2[0]
        getitem_77: "f32[2, 8, 32, 64]" = _scaled_dot_product_efficient_attention_backward_2[1]
        getitem_78: "f32[2, 8, 32, 64]" = _scaled_dot_product_efficient_attention_backward_2[2];  _scaled_dot_product_efficient_attention_backward_2 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:139 in apply_rotary_pos_emb, code: k_embed = torch.cat([k_embed, k_pass], dim=-1)
        slice_68: "f32[2, 8, 32, 16]" = torch.ops.aten.slice.Tensor(getitem_77, 3, 0, 16)
        slice_69: "f32[2, 8, 32, 48]" = torch.ops.aten.slice.Tensor(getitem_77, 3, 16, 64);  getitem_77 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:138 in apply_rotary_pos_emb, code: q_embed = torch.cat([q_embed, q_pass], dim=-1)
        slice_70: "f32[2, 8, 32, 16]" = torch.ops.aten.slice.Tensor(getitem_76, 3, 0, 16)
        slice_71: "f32[2, 8, 32, 48]" = torch.ops.aten.slice.Tensor(getitem_76, 3, 16, 64);  getitem_76 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:135 in apply_rotary_pos_emb, code: k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)
        mul_142: "f32[2, 8, 32, 16]" = torch.ops.aten.mul.Tensor(slice_68, unsqueeze_13)

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:104 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        slice_72: "f32[2, 8, 32, 8]" = torch.ops.aten.slice.Tensor(mul_142, 3, 0, 8)
        slice_73: "f32[2, 8, 32, 8]" = torch.ops.aten.slice.Tensor(mul_142, 3, 8, 16);  mul_142 = None
        neg_16: "f32[2, 8, 32, 8]" = torch.ops.aten.neg.default(slice_72);  slice_72 = None

        # No stacktrace found for following nodes
        slice_scatter_default_16: "f32[2, 8, 32, 16]" = torch.ops.aten.slice_scatter.default(full_default_13, neg_16, 3, 8, 9223372036854775807);  neg_16 = None
        slice_scatter_default_17: "f32[2, 8, 32, 16]" = torch.ops.aten.slice_scatter.default(full_default_13, slice_73, 3, 0, 8);  slice_73 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:102 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        add_82: "f32[2, 8, 32, 16]" = torch.ops.aten.add.Tensor(slice_scatter_default_16, slice_scatter_default_17);  slice_scatter_default_16 = slice_scatter_default_17 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:135 in apply_rotary_pos_emb, code: k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)
        mul_143: "f32[2, 8, 32, 16]" = torch.ops.aten.mul.Tensor(slice_68, unsqueeze_12);  slice_68 = None
        add_83: "f32[2, 8, 32, 16]" = torch.ops.aten.add.Tensor(add_82, mul_143);  add_82 = mul_143 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:134 in apply_rotary_pos_emb, code: q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
        mul_144: "f32[2, 8, 32, 16]" = torch.ops.aten.mul.Tensor(slice_70, unsqueeze_13)

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:104 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        slice_74: "f32[2, 8, 32, 8]" = torch.ops.aten.slice.Tensor(mul_144, 3, 0, 8)
        slice_75: "f32[2, 8, 32, 8]" = torch.ops.aten.slice.Tensor(mul_144, 3, 8, 16);  mul_144 = None
        neg_17: "f32[2, 8, 32, 8]" = torch.ops.aten.neg.default(slice_74);  slice_74 = None

        # No stacktrace found for following nodes
        slice_scatter_default_18: "f32[2, 8, 32, 16]" = torch.ops.aten.slice_scatter.default(full_default_13, neg_17, 3, 8, 9223372036854775807);  neg_17 = None
        slice_scatter_default_19: "f32[2, 8, 32, 16]" = torch.ops.aten.slice_scatter.default(full_default_13, slice_75, 3, 0, 8);  slice_75 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:102 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        add_84: "f32[2, 8, 32, 16]" = torch.ops.aten.add.Tensor(slice_scatter_default_18, slice_scatter_default_19);  slice_scatter_default_18 = slice_scatter_default_19 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:134 in apply_rotary_pos_emb, code: q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
        mul_145: "f32[2, 8, 32, 16]" = torch.ops.aten.mul.Tensor(slice_70, unsqueeze_12);  slice_70 = None
        add_85: "f32[2, 8, 32, 16]" = torch.ops.aten.add.Tensor(add_84, mul_145);  add_84 = mul_145 = None

        # No stacktrace found for following nodes
        slice_scatter_default_20: "f32[2, 8, 32, 64]" = torch.ops.aten.slice_scatter.default(full_default_17, slice_69, 3, 16, 9223372036854775807);  slice_69 = None
        slice_scatter_default_21: "f32[2, 8, 32, 64]" = torch.ops.aten.slice_scatter.default(full_default_17, add_83, 3, 0, 16);  add_83 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:131 in apply_rotary_pos_emb, code: k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
        add_86: "f32[2, 8, 32, 64]" = torch.ops.aten.add.Tensor(slice_scatter_default_20, slice_scatter_default_21);  slice_scatter_default_20 = slice_scatter_default_21 = None

        # No stacktrace found for following nodes
        slice_scatter_default_22: "f32[2, 8, 32, 64]" = torch.ops.aten.slice_scatter.default(full_default_17, slice_71, 3, 16, 9223372036854775807);  slice_71 = None
        slice_scatter_default_23: "f32[2, 8, 32, 64]" = torch.ops.aten.slice_scatter.default(full_default_17, add_85, 3, 0, 16);  add_85 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:130 in apply_rotary_pos_emb, code: q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
        add_87: "f32[2, 8, 32, 64]" = torch.ops.aten.add.Tensor(slice_scatter_default_22, slice_scatter_default_23);  slice_scatter_default_22 = slice_scatter_default_23 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:196 in forward, code: query_states, key_states, value_states = qkv.chunk(3, dim=-1)
        cat_27: "f32[2, 8, 32, 192]" = torch.ops.aten.cat.default([add_87, add_86, getitem_78], 3);  add_87 = add_86 = getitem_78 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:195 in forward, code: qkv = self.query_key_value(hidden_states).view(hidden_shape).transpose(1, 2)
        permute_90: "f32[2, 32, 8, 192]" = torch.ops.aten.permute.default(cat_27, [0, 2, 1, 3]);  cat_27 = None
        clone_4: "f32[2, 32, 8, 192]" = torch.ops.aten.clone.default(permute_90, memory_format = torch.contiguous_format);  permute_90 = None
        view_112: "f32[2, 32, 1536]" = torch.ops.aten.reshape.default(clone_4, [2, 32, 1536]);  clone_4 = None
        view_113: "f32[64, 1536]" = torch.ops.aten.reshape.default(view_112, [64, 1536]);  view_112 = None
        permute_18: "f32[512, 1536]" = torch.ops.aten.permute.default(primals_42, [1, 0]);  primals_42 = None
        permute_91: "f32[1536, 512]" = torch.ops.aten.permute.default(permute_18, [1, 0]);  permute_18 = None
        mm_25: "f32[64, 512]" = torch.ops.aten.mm.default(view_113, permute_91);  permute_91 = None
        permute_92: "f32[1536, 64]" = torch.ops.aten.permute.default(view_113, [1, 0])
        mm_26: "f32[1536, 512]" = torch.ops.aten.mm.default(permute_92, view_34);  permute_92 = view_34 = None
        sum_36: "f32[1, 1536]" = torch.ops.aten.sum.dim_IntList(view_113, [0], True);  view_113 = None
        view_114: "f32[1536]" = torch.ops.aten.reshape.default(sum_36, [1536]);  sum_36 = None
        view_115: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(mm_25, [2, 32, 512]);  mm_25 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:250 in forward, code: self.input_layernorm(hidden_states),
        mul_147: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(view_115, primals_40);  primals_40 = None
        mul_148: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_147, 512)
        sum_37: "f32[2, 32, 1]" = torch.ops.aten.sum.dim_IntList(mul_147, [2], True)
        mul_149: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_147, mul_36);  mul_147 = None
        sum_38: "f32[2, 32, 1]" = torch.ops.aten.sum.dim_IntList(mul_149, [2], True);  mul_149 = None
        mul_150: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_36, sum_38);  sum_38 = None
        sub_34: "f32[2, 32, 512]" = torch.ops.aten.sub.Tensor(mul_148, sum_37);  mul_148 = sum_37 = None
        sub_35: "f32[2, 32, 512]" = torch.ops.aten.sub.Tensor(sub_34, mul_150);  sub_34 = mul_150 = None
        mul_151: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(div_5, sub_35);  div_5 = sub_35 = None
        mul_152: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(view_115, mul_36);  mul_36 = None
        sum_39: "f32[512]" = torch.ops.aten.sum.dim_IntList(mul_152, [0, 1]);  mul_152 = None
        sum_40: "f32[512]" = torch.ops.aten.sum.dim_IntList(view_115, [0, 1]);  view_115 = None
        add_88: "f32[2, 32, 512]" = torch.ops.aten.add.Tensor(add_81, mul_151);  add_81 = mul_151 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:48 in forward, code: hidden_states = self.dense_4h_to_h(hidden_states)
        view_116: "f32[64, 512]" = torch.ops.aten.reshape.default(add_88, [64, 512])
        permute_17: "f32[2048, 512]" = torch.ops.aten.permute.default(primals_38, [1, 0]);  primals_38 = None
        permute_95: "f32[512, 2048]" = torch.ops.aten.permute.default(permute_17, [1, 0]);  permute_17 = None
        mm_27: "f32[64, 2048]" = torch.ops.aten.mm.default(view_116, permute_95);  permute_95 = None
        permute_96: "f32[512, 64]" = torch.ops.aten.permute.default(view_116, [1, 0])
        mm_28: "f32[512, 2048]" = torch.ops.aten.mm.default(permute_96, view_32);  view_32 = None
        sum_41: "f32[1, 512]" = torch.ops.aten.sum.dim_IntList(view_116, [0], True)
        view_117: "f32[512]" = torch.ops.aten.reshape.default(sum_41, [512]);  sum_41 = None
        view_118: "f32[2, 32, 2048]" = torch.ops.aten.reshape.default(mm_27, [2, 32, 2048]);  mm_27 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:46 in forward, code: hidden_states = self.dense_h_to_4h(hidden_states)
        view_31: "f32[2, 32, 2048]" = torch.ops.aten.reshape.default(addmm_10, [2, 32, 2048]);  addmm_10 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_34: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(view_31, 0.7071067811865476)
        erf_2: "f32[2, 32, 2048]" = torch.ops.aten.erf.default(mul_34);  mul_34 = None
        add_27: "f32[2, 32, 2048]" = torch.ops.aten.add.Tensor(erf_2, 1);  erf_2 = None
        mul_154: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(add_27, 0.5);  add_27 = None
        mul_155: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(view_31, view_31)
        mul_156: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(mul_155, -0.5);  mul_155 = None
        exp_3: "f32[2, 32, 2048]" = torch.ops.aten.exp.default(mul_156);  mul_156 = None
        mul_157: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(exp_3, 0.3989422804014327);  exp_3 = None
        mul_158: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(view_31, mul_157);  view_31 = mul_157 = None
        add_90: "f32[2, 32, 2048]" = torch.ops.aten.add.Tensor(mul_154, mul_158);  mul_154 = mul_158 = None
        mul_159: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(view_118, add_90);  view_118 = add_90 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:46 in forward, code: hidden_states = self.dense_h_to_4h(hidden_states)
        view_119: "f32[64, 2048]" = torch.ops.aten.reshape.default(mul_159, [64, 2048]);  mul_159 = None
        permute_16: "f32[512, 2048]" = torch.ops.aten.permute.default(primals_36, [1, 0]);  primals_36 = None
        permute_99: "f32[2048, 512]" = torch.ops.aten.permute.default(permute_16, [1, 0]);  permute_16 = None
        mm_29: "f32[64, 512]" = torch.ops.aten.mm.default(view_119, permute_99);  permute_99 = None
        permute_100: "f32[2048, 64]" = torch.ops.aten.permute.default(view_119, [1, 0])
        mm_30: "f32[2048, 512]" = torch.ops.aten.mm.default(permute_100, view_30);  permute_100 = view_30 = None
        sum_42: "f32[1, 2048]" = torch.ops.aten.sum.dim_IntList(view_119, [0], True);  view_119 = None
        view_120: "f32[2048]" = torch.ops.aten.reshape.default(sum_42, [2048]);  sum_42 = None
        view_121: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(mm_29, [2, 32, 512]);  mm_29 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:261 in forward, code: mlp_output = self.mlp(self.post_attention_layernorm(hidden_states))
        mul_161: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(view_121, primals_34);  primals_34 = None
        mul_162: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_161, 512)
        sum_43: "f32[2, 32, 1]" = torch.ops.aten.sum.dim_IntList(mul_161, [2], True)
        mul_163: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_161, mul_25);  mul_161 = None
        sum_44: "f32[2, 32, 1]" = torch.ops.aten.sum.dim_IntList(mul_163, [2], True);  mul_163 = None
        mul_164: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_25, sum_44);  sum_44 = None
        sub_37: "f32[2, 32, 512]" = torch.ops.aten.sub.Tensor(mul_162, sum_43);  mul_162 = sum_43 = None
        sub_38: "f32[2, 32, 512]" = torch.ops.aten.sub.Tensor(sub_37, mul_164);  sub_37 = mul_164 = None
        mul_165: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(div_7, sub_38);  sub_38 = None
        mul_166: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(view_121, mul_25)
        sum_45: "f32[512]" = torch.ops.aten.sum.dim_IntList(mul_166, [0, 1]);  mul_166 = None
        sum_46: "f32[512]" = torch.ops.aten.sum.dim_IntList(view_121, [0, 1]);  view_121 = None
        add_91: "f32[2, 32, 512]" = torch.ops.aten.add.Tensor(add_88, mul_165);  add_88 = mul_165 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:223 in forward, code: attn_output = self.dense(attn_output)
        permute_15: "f32[512, 512]" = torch.ops.aten.permute.default(primals_32, [1, 0]);  primals_32 = None
        permute_103: "f32[512, 512]" = torch.ops.aten.permute.default(permute_15, [1, 0]);  permute_15 = None
        mm_31: "f32[64, 512]" = torch.ops.aten.mm.default(view_116, permute_103);  permute_103 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_14: "f32[2, 32, 8, 64]" = torch.ops.aten.permute.default(getitem_27, [0, 2, 1, 3])

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:222 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_27: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(permute_14, [2, 32, -1]);  permute_14 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:223 in forward, code: attn_output = self.dense(attn_output)
        view_28: "f32[64, 512]" = torch.ops.aten.reshape.default(view_27, [64, 512]);  view_27 = None
        mm_32: "f32[512, 512]" = torch.ops.aten.mm.default(permute_96, view_28);  permute_96 = view_28 = None
        sum_47: "f32[1, 512]" = torch.ops.aten.sum.dim_IntList(view_116, [0], True);  view_116 = None
        view_123: "f32[512]" = torch.ops.aten.reshape.default(sum_47, [512]);  sum_47 = None
        view_124: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(mm_31, [2, 32, 512]);  mm_31 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:222 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_125: "f32[2, 32, 8, 64]" = torch.ops.aten.reshape.default(view_124, [2, 32, 8, 64]);  view_124 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_107: "f32[2, 8, 32, 64]" = torch.ops.aten.permute.default(view_125, [0, 2, 1, 3]);  view_125 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_backward_3 = torch.ops.aten._scaled_dot_product_efficient_attention_backward.default(permute_107, cat_11, cat_12, getitem_26, expand_4, getitem_27, getitem_28, getitem_29, getitem_30, 0.0, [True, True, True, False], scale = 0.125);  permute_107 = cat_11 = cat_12 = getitem_26 = getitem_27 = getitem_28 = getitem_29 = getitem_30 = None
        getitem_80: "f32[2, 8, 32, 64]" = _scaled_dot_product_efficient_attention_backward_3[0]
        getitem_81: "f32[2, 8, 32, 64]" = _scaled_dot_product_efficient_attention_backward_3[1]
        getitem_82: "f32[2, 8, 32, 64]" = _scaled_dot_product_efficient_attention_backward_3[2];  _scaled_dot_product_efficient_attention_backward_3 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:139 in apply_rotary_pos_emb, code: k_embed = torch.cat([k_embed, k_pass], dim=-1)
        slice_76: "f32[2, 8, 32, 16]" = torch.ops.aten.slice.Tensor(getitem_81, 3, 0, 16)
        slice_77: "f32[2, 8, 32, 48]" = torch.ops.aten.slice.Tensor(getitem_81, 3, 16, 64);  getitem_81 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:138 in apply_rotary_pos_emb, code: q_embed = torch.cat([q_embed, q_pass], dim=-1)
        slice_78: "f32[2, 8, 32, 16]" = torch.ops.aten.slice.Tensor(getitem_80, 3, 0, 16)
        slice_79: "f32[2, 8, 32, 48]" = torch.ops.aten.slice.Tensor(getitem_80, 3, 16, 64);  getitem_80 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:135 in apply_rotary_pos_emb, code: k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)
        mul_167: "f32[2, 8, 32, 16]" = torch.ops.aten.mul.Tensor(slice_76, unsqueeze_13)

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:104 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        slice_80: "f32[2, 8, 32, 8]" = torch.ops.aten.slice.Tensor(mul_167, 3, 0, 8)
        slice_81: "f32[2, 8, 32, 8]" = torch.ops.aten.slice.Tensor(mul_167, 3, 8, 16);  mul_167 = None
        neg_18: "f32[2, 8, 32, 8]" = torch.ops.aten.neg.default(slice_80);  slice_80 = None

        # No stacktrace found for following nodes
        slice_scatter_default_24: "f32[2, 8, 32, 16]" = torch.ops.aten.slice_scatter.default(full_default_13, neg_18, 3, 8, 9223372036854775807);  neg_18 = None
        slice_scatter_default_25: "f32[2, 8, 32, 16]" = torch.ops.aten.slice_scatter.default(full_default_13, slice_81, 3, 0, 8);  slice_81 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:102 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        add_92: "f32[2, 8, 32, 16]" = torch.ops.aten.add.Tensor(slice_scatter_default_24, slice_scatter_default_25);  slice_scatter_default_24 = slice_scatter_default_25 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:135 in apply_rotary_pos_emb, code: k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)
        mul_168: "f32[2, 8, 32, 16]" = torch.ops.aten.mul.Tensor(slice_76, unsqueeze_12);  slice_76 = None
        add_93: "f32[2, 8, 32, 16]" = torch.ops.aten.add.Tensor(add_92, mul_168);  add_92 = mul_168 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:134 in apply_rotary_pos_emb, code: q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
        mul_169: "f32[2, 8, 32, 16]" = torch.ops.aten.mul.Tensor(slice_78, unsqueeze_13)

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:104 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        slice_82: "f32[2, 8, 32, 8]" = torch.ops.aten.slice.Tensor(mul_169, 3, 0, 8)
        slice_83: "f32[2, 8, 32, 8]" = torch.ops.aten.slice.Tensor(mul_169, 3, 8, 16);  mul_169 = None
        neg_19: "f32[2, 8, 32, 8]" = torch.ops.aten.neg.default(slice_82);  slice_82 = None

        # No stacktrace found for following nodes
        slice_scatter_default_26: "f32[2, 8, 32, 16]" = torch.ops.aten.slice_scatter.default(full_default_13, neg_19, 3, 8, 9223372036854775807);  neg_19 = None
        slice_scatter_default_27: "f32[2, 8, 32, 16]" = torch.ops.aten.slice_scatter.default(full_default_13, slice_83, 3, 0, 8);  slice_83 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:102 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        add_94: "f32[2, 8, 32, 16]" = torch.ops.aten.add.Tensor(slice_scatter_default_26, slice_scatter_default_27);  slice_scatter_default_26 = slice_scatter_default_27 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:134 in apply_rotary_pos_emb, code: q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
        mul_170: "f32[2, 8, 32, 16]" = torch.ops.aten.mul.Tensor(slice_78, unsqueeze_12);  slice_78 = None
        add_95: "f32[2, 8, 32, 16]" = torch.ops.aten.add.Tensor(add_94, mul_170);  add_94 = mul_170 = None

        # No stacktrace found for following nodes
        slice_scatter_default_28: "f32[2, 8, 32, 64]" = torch.ops.aten.slice_scatter.default(full_default_17, slice_77, 3, 16, 9223372036854775807);  slice_77 = None
        slice_scatter_default_29: "f32[2, 8, 32, 64]" = torch.ops.aten.slice_scatter.default(full_default_17, add_93, 3, 0, 16);  add_93 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:131 in apply_rotary_pos_emb, code: k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
        add_96: "f32[2, 8, 32, 64]" = torch.ops.aten.add.Tensor(slice_scatter_default_28, slice_scatter_default_29);  slice_scatter_default_28 = slice_scatter_default_29 = None

        # No stacktrace found for following nodes
        slice_scatter_default_30: "f32[2, 8, 32, 64]" = torch.ops.aten.slice_scatter.default(full_default_17, slice_79, 3, 16, 9223372036854775807);  slice_79 = None
        slice_scatter_default_31: "f32[2, 8, 32, 64]" = torch.ops.aten.slice_scatter.default(full_default_17, add_95, 3, 0, 16);  add_95 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:130 in apply_rotary_pos_emb, code: q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
        add_97: "f32[2, 8, 32, 64]" = torch.ops.aten.add.Tensor(slice_scatter_default_30, slice_scatter_default_31);  slice_scatter_default_30 = slice_scatter_default_31 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:196 in forward, code: query_states, key_states, value_states = qkv.chunk(3, dim=-1)
        cat_28: "f32[2, 8, 32, 192]" = torch.ops.aten.cat.default([add_97, add_96, getitem_82], 3);  add_97 = add_96 = getitem_82 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:195 in forward, code: qkv = self.query_key_value(hidden_states).view(hidden_shape).transpose(1, 2)
        permute_108: "f32[2, 32, 8, 192]" = torch.ops.aten.permute.default(cat_28, [0, 2, 1, 3]);  cat_28 = None
        clone_5: "f32[2, 32, 8, 192]" = torch.ops.aten.clone.default(permute_108, memory_format = torch.contiguous_format);  permute_108 = None
        view_127: "f32[2, 32, 1536]" = torch.ops.aten.reshape.default(clone_5, [2, 32, 1536]);  clone_5 = None
        view_128: "f32[64, 1536]" = torch.ops.aten.reshape.default(view_127, [64, 1536]);  view_127 = None
        permute_12: "f32[512, 1536]" = torch.ops.aten.permute.default(primals_30, [1, 0]);  primals_30 = None
        permute_109: "f32[1536, 512]" = torch.ops.aten.permute.default(permute_12, [1, 0]);  permute_12 = None
        mm_33: "f32[64, 512]" = torch.ops.aten.mm.default(view_128, permute_109);  permute_109 = None
        permute_110: "f32[1536, 64]" = torch.ops.aten.permute.default(view_128, [1, 0])
        mm_34: "f32[1536, 512]" = torch.ops.aten.mm.default(permute_110, view_23);  permute_110 = view_23 = None
        sum_48: "f32[1, 1536]" = torch.ops.aten.sum.dim_IntList(view_128, [0], True);  view_128 = None
        view_129: "f32[1536]" = torch.ops.aten.reshape.default(sum_48, [1536]);  sum_48 = None
        view_130: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(mm_33, [2, 32, 512]);  mm_33 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:250 in forward, code: self.input_layernorm(hidden_states),
        mul_172: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(view_130, primals_28);  primals_28 = None
        mul_173: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_172, 512)
        sum_49: "f32[2, 32, 1]" = torch.ops.aten.sum.dim_IntList(mul_172, [2], True)
        mul_174: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_172, mul_25);  mul_172 = None
        sum_50: "f32[2, 32, 1]" = torch.ops.aten.sum.dim_IntList(mul_174, [2], True);  mul_174 = None
        mul_175: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_25, sum_50);  sum_50 = None
        sub_40: "f32[2, 32, 512]" = torch.ops.aten.sub.Tensor(mul_173, sum_49);  mul_173 = sum_49 = None
        sub_41: "f32[2, 32, 512]" = torch.ops.aten.sub.Tensor(sub_40, mul_175);  sub_40 = mul_175 = None
        mul_176: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(div_7, sub_41);  div_7 = sub_41 = None
        mul_177: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(view_130, mul_25);  mul_25 = None
        sum_51: "f32[512]" = torch.ops.aten.sum.dim_IntList(mul_177, [0, 1]);  mul_177 = None
        sum_52: "f32[512]" = torch.ops.aten.sum.dim_IntList(view_130, [0, 1]);  view_130 = None
        add_98: "f32[2, 32, 512]" = torch.ops.aten.add.Tensor(add_91, mul_176);  add_91 = mul_176 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:48 in forward, code: hidden_states = self.dense_4h_to_h(hidden_states)
        view_131: "f32[64, 512]" = torch.ops.aten.reshape.default(add_98, [64, 512])
        permute_11: "f32[2048, 512]" = torch.ops.aten.permute.default(primals_26, [1, 0]);  primals_26 = None
        permute_113: "f32[512, 2048]" = torch.ops.aten.permute.default(permute_11, [1, 0]);  permute_11 = None
        mm_35: "f32[64, 2048]" = torch.ops.aten.mm.default(view_131, permute_113);  permute_113 = None
        permute_114: "f32[512, 64]" = torch.ops.aten.permute.default(view_131, [1, 0])
        mm_36: "f32[512, 2048]" = torch.ops.aten.mm.default(permute_114, view_21);  view_21 = None
        sum_53: "f32[1, 512]" = torch.ops.aten.sum.dim_IntList(view_131, [0], True)
        view_132: "f32[512]" = torch.ops.aten.reshape.default(sum_53, [512]);  sum_53 = None
        view_133: "f32[2, 32, 2048]" = torch.ops.aten.reshape.default(mm_35, [2, 32, 2048]);  mm_35 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:46 in forward, code: hidden_states = self.dense_h_to_4h(hidden_states)
        view_20: "f32[2, 32, 2048]" = torch.ops.aten.reshape.default(addmm_6, [2, 32, 2048]);  addmm_6 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_23: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(view_20, 0.7071067811865476)
        erf_1: "f32[2, 32, 2048]" = torch.ops.aten.erf.default(mul_23);  mul_23 = None
        add_18: "f32[2, 32, 2048]" = torch.ops.aten.add.Tensor(erf_1, 1);  erf_1 = None
        mul_179: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(add_18, 0.5);  add_18 = None
        mul_180: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(view_20, view_20)
        mul_181: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(mul_180, -0.5);  mul_180 = None
        exp_4: "f32[2, 32, 2048]" = torch.ops.aten.exp.default(mul_181);  mul_181 = None
        mul_182: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(exp_4, 0.3989422804014327);  exp_4 = None
        mul_183: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(view_20, mul_182);  view_20 = mul_182 = None
        add_100: "f32[2, 32, 2048]" = torch.ops.aten.add.Tensor(mul_179, mul_183);  mul_179 = mul_183 = None
        mul_184: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(view_133, add_100);  view_133 = add_100 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:46 in forward, code: hidden_states = self.dense_h_to_4h(hidden_states)
        view_134: "f32[64, 2048]" = torch.ops.aten.reshape.default(mul_184, [64, 2048]);  mul_184 = None
        permute_10: "f32[512, 2048]" = torch.ops.aten.permute.default(primals_24, [1, 0]);  primals_24 = None
        permute_117: "f32[2048, 512]" = torch.ops.aten.permute.default(permute_10, [1, 0]);  permute_10 = None
        mm_37: "f32[64, 512]" = torch.ops.aten.mm.default(view_134, permute_117);  permute_117 = None
        permute_118: "f32[2048, 64]" = torch.ops.aten.permute.default(view_134, [1, 0])
        mm_38: "f32[2048, 512]" = torch.ops.aten.mm.default(permute_118, view_19);  permute_118 = view_19 = None
        sum_54: "f32[1, 2048]" = torch.ops.aten.sum.dim_IntList(view_134, [0], True);  view_134 = None
        view_135: "f32[2048]" = torch.ops.aten.reshape.default(sum_54, [2048]);  sum_54 = None
        view_136: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(mm_37, [2, 32, 512]);  mm_37 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:261 in forward, code: mlp_output = self.mlp(self.post_attention_layernorm(hidden_states))
        mul_186: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(view_136, primals_22);  primals_22 = None
        mul_187: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_186, 512)
        sum_55: "f32[2, 32, 1]" = torch.ops.aten.sum.dim_IntList(mul_186, [2], True)
        mul_188: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_186, mul_14);  mul_186 = None
        sum_56: "f32[2, 32, 1]" = torch.ops.aten.sum.dim_IntList(mul_188, [2], True);  mul_188 = None
        mul_189: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_14, sum_56);  sum_56 = None
        sub_43: "f32[2, 32, 512]" = torch.ops.aten.sub.Tensor(mul_187, sum_55);  mul_187 = sum_55 = None
        sub_44: "f32[2, 32, 512]" = torch.ops.aten.sub.Tensor(sub_43, mul_189);  sub_43 = mul_189 = None
        mul_190: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(div_9, sub_44);  sub_44 = None
        mul_191: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(view_136, mul_14)
        sum_57: "f32[512]" = torch.ops.aten.sum.dim_IntList(mul_191, [0, 1]);  mul_191 = None
        sum_58: "f32[512]" = torch.ops.aten.sum.dim_IntList(view_136, [0, 1]);  view_136 = None
        add_101: "f32[2, 32, 512]" = torch.ops.aten.add.Tensor(add_98, mul_190);  add_98 = mul_190 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:223 in forward, code: attn_output = self.dense(attn_output)
        permute_9: "f32[512, 512]" = torch.ops.aten.permute.default(primals_20, [1, 0]);  primals_20 = None
        permute_121: "f32[512, 512]" = torch.ops.aten.permute.default(permute_9, [1, 0]);  permute_9 = None
        mm_39: "f32[64, 512]" = torch.ops.aten.mm.default(view_131, permute_121);  permute_121 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_8: "f32[2, 32, 8, 64]" = torch.ops.aten.permute.default(getitem_16, [0, 2, 1, 3])

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:222 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_16: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(permute_8, [2, 32, -1]);  permute_8 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:223 in forward, code: attn_output = self.dense(attn_output)
        view_17: "f32[64, 512]" = torch.ops.aten.reshape.default(view_16, [64, 512]);  view_16 = None
        mm_40: "f32[512, 512]" = torch.ops.aten.mm.default(permute_114, view_17);  permute_114 = view_17 = None
        sum_59: "f32[1, 512]" = torch.ops.aten.sum.dim_IntList(view_131, [0], True);  view_131 = None
        view_138: "f32[512]" = torch.ops.aten.reshape.default(sum_59, [512]);  sum_59 = None
        view_139: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(mm_39, [2, 32, 512]);  mm_39 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:222 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_140: "f32[2, 32, 8, 64]" = torch.ops.aten.reshape.default(view_139, [2, 32, 8, 64]);  view_139 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_125: "f32[2, 8, 32, 64]" = torch.ops.aten.permute.default(view_140, [0, 2, 1, 3]);  view_140 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_backward_4 = torch.ops.aten._scaled_dot_product_efficient_attention_backward.default(permute_125, cat_7, cat_8, getitem_15, expand_4, getitem_16, getitem_17, getitem_18, getitem_19, 0.0, [True, True, True, False], scale = 0.125);  permute_125 = cat_7 = cat_8 = getitem_15 = getitem_16 = getitem_17 = getitem_18 = getitem_19 = None
        getitem_84: "f32[2, 8, 32, 64]" = _scaled_dot_product_efficient_attention_backward_4[0]
        getitem_85: "f32[2, 8, 32, 64]" = _scaled_dot_product_efficient_attention_backward_4[1]
        getitem_86: "f32[2, 8, 32, 64]" = _scaled_dot_product_efficient_attention_backward_4[2];  _scaled_dot_product_efficient_attention_backward_4 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:139 in apply_rotary_pos_emb, code: k_embed = torch.cat([k_embed, k_pass], dim=-1)
        slice_84: "f32[2, 8, 32, 16]" = torch.ops.aten.slice.Tensor(getitem_85, 3, 0, 16)
        slice_85: "f32[2, 8, 32, 48]" = torch.ops.aten.slice.Tensor(getitem_85, 3, 16, 64);  getitem_85 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:138 in apply_rotary_pos_emb, code: q_embed = torch.cat([q_embed, q_pass], dim=-1)
        slice_86: "f32[2, 8, 32, 16]" = torch.ops.aten.slice.Tensor(getitem_84, 3, 0, 16)
        slice_87: "f32[2, 8, 32, 48]" = torch.ops.aten.slice.Tensor(getitem_84, 3, 16, 64);  getitem_84 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:135 in apply_rotary_pos_emb, code: k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)
        mul_192: "f32[2, 8, 32, 16]" = torch.ops.aten.mul.Tensor(slice_84, unsqueeze_13)

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:104 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        slice_88: "f32[2, 8, 32, 8]" = torch.ops.aten.slice.Tensor(mul_192, 3, 0, 8)
        slice_89: "f32[2, 8, 32, 8]" = torch.ops.aten.slice.Tensor(mul_192, 3, 8, 16);  mul_192 = None
        neg_20: "f32[2, 8, 32, 8]" = torch.ops.aten.neg.default(slice_88);  slice_88 = None

        # No stacktrace found for following nodes
        slice_scatter_default_32: "f32[2, 8, 32, 16]" = torch.ops.aten.slice_scatter.default(full_default_13, neg_20, 3, 8, 9223372036854775807);  neg_20 = None
        slice_scatter_default_33: "f32[2, 8, 32, 16]" = torch.ops.aten.slice_scatter.default(full_default_13, slice_89, 3, 0, 8);  slice_89 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:102 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        add_102: "f32[2, 8, 32, 16]" = torch.ops.aten.add.Tensor(slice_scatter_default_32, slice_scatter_default_33);  slice_scatter_default_32 = slice_scatter_default_33 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:135 in apply_rotary_pos_emb, code: k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)
        mul_193: "f32[2, 8, 32, 16]" = torch.ops.aten.mul.Tensor(slice_84, unsqueeze_12);  slice_84 = None
        add_103: "f32[2, 8, 32, 16]" = torch.ops.aten.add.Tensor(add_102, mul_193);  add_102 = mul_193 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:134 in apply_rotary_pos_emb, code: q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
        mul_194: "f32[2, 8, 32, 16]" = torch.ops.aten.mul.Tensor(slice_86, unsqueeze_13)

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:104 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        slice_90: "f32[2, 8, 32, 8]" = torch.ops.aten.slice.Tensor(mul_194, 3, 0, 8)
        slice_91: "f32[2, 8, 32, 8]" = torch.ops.aten.slice.Tensor(mul_194, 3, 8, 16);  mul_194 = None
        neg_21: "f32[2, 8, 32, 8]" = torch.ops.aten.neg.default(slice_90);  slice_90 = None

        # No stacktrace found for following nodes
        slice_scatter_default_34: "f32[2, 8, 32, 16]" = torch.ops.aten.slice_scatter.default(full_default_13, neg_21, 3, 8, 9223372036854775807);  neg_21 = None
        slice_scatter_default_35: "f32[2, 8, 32, 16]" = torch.ops.aten.slice_scatter.default(full_default_13, slice_91, 3, 0, 8);  slice_91 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:102 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        add_104: "f32[2, 8, 32, 16]" = torch.ops.aten.add.Tensor(slice_scatter_default_34, slice_scatter_default_35);  slice_scatter_default_34 = slice_scatter_default_35 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:134 in apply_rotary_pos_emb, code: q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
        mul_195: "f32[2, 8, 32, 16]" = torch.ops.aten.mul.Tensor(slice_86, unsqueeze_12);  slice_86 = None
        add_105: "f32[2, 8, 32, 16]" = torch.ops.aten.add.Tensor(add_104, mul_195);  add_104 = mul_195 = None

        # No stacktrace found for following nodes
        slice_scatter_default_36: "f32[2, 8, 32, 64]" = torch.ops.aten.slice_scatter.default(full_default_17, slice_85, 3, 16, 9223372036854775807);  slice_85 = None
        slice_scatter_default_37: "f32[2, 8, 32, 64]" = torch.ops.aten.slice_scatter.default(full_default_17, add_103, 3, 0, 16);  add_103 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:131 in apply_rotary_pos_emb, code: k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
        add_106: "f32[2, 8, 32, 64]" = torch.ops.aten.add.Tensor(slice_scatter_default_36, slice_scatter_default_37);  slice_scatter_default_36 = slice_scatter_default_37 = None

        # No stacktrace found for following nodes
        slice_scatter_default_38: "f32[2, 8, 32, 64]" = torch.ops.aten.slice_scatter.default(full_default_17, slice_87, 3, 16, 9223372036854775807);  slice_87 = None
        slice_scatter_default_39: "f32[2, 8, 32, 64]" = torch.ops.aten.slice_scatter.default(full_default_17, add_105, 3, 0, 16);  add_105 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:130 in apply_rotary_pos_emb, code: q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
        add_107: "f32[2, 8, 32, 64]" = torch.ops.aten.add.Tensor(slice_scatter_default_38, slice_scatter_default_39);  slice_scatter_default_38 = slice_scatter_default_39 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:196 in forward, code: query_states, key_states, value_states = qkv.chunk(3, dim=-1)
        cat_29: "f32[2, 8, 32, 192]" = torch.ops.aten.cat.default([add_107, add_106, getitem_86], 3);  add_107 = add_106 = getitem_86 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:195 in forward, code: qkv = self.query_key_value(hidden_states).view(hidden_shape).transpose(1, 2)
        permute_126: "f32[2, 32, 8, 192]" = torch.ops.aten.permute.default(cat_29, [0, 2, 1, 3]);  cat_29 = None
        clone_6: "f32[2, 32, 8, 192]" = torch.ops.aten.clone.default(permute_126, memory_format = torch.contiguous_format);  permute_126 = None
        view_142: "f32[2, 32, 1536]" = torch.ops.aten.reshape.default(clone_6, [2, 32, 1536]);  clone_6 = None
        view_143: "f32[64, 1536]" = torch.ops.aten.reshape.default(view_142, [64, 1536]);  view_142 = None
        permute_6: "f32[512, 1536]" = torch.ops.aten.permute.default(primals_18, [1, 0]);  primals_18 = None
        permute_127: "f32[1536, 512]" = torch.ops.aten.permute.default(permute_6, [1, 0]);  permute_6 = None
        mm_41: "f32[64, 512]" = torch.ops.aten.mm.default(view_143, permute_127);  permute_127 = None
        permute_128: "f32[1536, 64]" = torch.ops.aten.permute.default(view_143, [1, 0])
        mm_42: "f32[1536, 512]" = torch.ops.aten.mm.default(permute_128, view_12);  permute_128 = view_12 = None
        sum_60: "f32[1, 1536]" = torch.ops.aten.sum.dim_IntList(view_143, [0], True);  view_143 = None
        view_144: "f32[1536]" = torch.ops.aten.reshape.default(sum_60, [1536]);  sum_60 = None
        view_145: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(mm_41, [2, 32, 512]);  mm_41 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:250 in forward, code: self.input_layernorm(hidden_states),
        mul_197: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(view_145, primals_16);  primals_16 = None
        mul_198: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_197, 512)
        sum_61: "f32[2, 32, 1]" = torch.ops.aten.sum.dim_IntList(mul_197, [2], True)
        mul_199: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_197, mul_14);  mul_197 = None
        sum_62: "f32[2, 32, 1]" = torch.ops.aten.sum.dim_IntList(mul_199, [2], True);  mul_199 = None
        mul_200: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_14, sum_62);  sum_62 = None
        sub_46: "f32[2, 32, 512]" = torch.ops.aten.sub.Tensor(mul_198, sum_61);  mul_198 = sum_61 = None
        sub_47: "f32[2, 32, 512]" = torch.ops.aten.sub.Tensor(sub_46, mul_200);  sub_46 = mul_200 = None
        mul_201: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(div_9, sub_47);  div_9 = sub_47 = None
        mul_202: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(view_145, mul_14);  mul_14 = None
        sum_63: "f32[512]" = torch.ops.aten.sum.dim_IntList(mul_202, [0, 1]);  mul_202 = None
        sum_64: "f32[512]" = torch.ops.aten.sum.dim_IntList(view_145, [0, 1]);  view_145 = None
        add_108: "f32[2, 32, 512]" = torch.ops.aten.add.Tensor(add_101, mul_201);  add_101 = mul_201 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:48 in forward, code: hidden_states = self.dense_4h_to_h(hidden_states)
        view_146: "f32[64, 512]" = torch.ops.aten.reshape.default(add_108, [64, 512])
        permute_5: "f32[2048, 512]" = torch.ops.aten.permute.default(primals_14, [1, 0]);  primals_14 = None
        permute_131: "f32[512, 2048]" = torch.ops.aten.permute.default(permute_5, [1, 0]);  permute_5 = None
        mm_43: "f32[64, 2048]" = torch.ops.aten.mm.default(view_146, permute_131);  permute_131 = None
        permute_132: "f32[512, 64]" = torch.ops.aten.permute.default(view_146, [1, 0])
        mm_44: "f32[512, 2048]" = torch.ops.aten.mm.default(permute_132, view_10);  view_10 = None
        sum_65: "f32[1, 512]" = torch.ops.aten.sum.dim_IntList(view_146, [0], True)
        view_147: "f32[512]" = torch.ops.aten.reshape.default(sum_65, [512]);  sum_65 = None
        view_148: "f32[2, 32, 2048]" = torch.ops.aten.reshape.default(mm_43, [2, 32, 2048]);  mm_43 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:46 in forward, code: hidden_states = self.dense_h_to_4h(hidden_states)
        view_9: "f32[2, 32, 2048]" = torch.ops.aten.reshape.default(addmm_2, [2, 32, 2048]);  addmm_2 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_12: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(view_9, 0.7071067811865476)
        erf: "f32[2, 32, 2048]" = torch.ops.aten.erf.default(mul_12);  mul_12 = None
        add_9: "f32[2, 32, 2048]" = torch.ops.aten.add.Tensor(erf, 1);  erf = None
        mul_204: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(add_9, 0.5);  add_9 = None
        mul_205: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(view_9, view_9)
        mul_206: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(mul_205, -0.5);  mul_205 = None
        exp_5: "f32[2, 32, 2048]" = torch.ops.aten.exp.default(mul_206);  mul_206 = None
        mul_207: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(exp_5, 0.3989422804014327);  exp_5 = None
        mul_208: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(view_9, mul_207);  view_9 = mul_207 = None
        add_110: "f32[2, 32, 2048]" = torch.ops.aten.add.Tensor(mul_204, mul_208);  mul_204 = mul_208 = None
        mul_209: "f32[2, 32, 2048]" = torch.ops.aten.mul.Tensor(view_148, add_110);  view_148 = add_110 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:46 in forward, code: hidden_states = self.dense_h_to_4h(hidden_states)
        view_149: "f32[64, 2048]" = torch.ops.aten.reshape.default(mul_209, [64, 2048]);  mul_209 = None
        permute_4: "f32[512, 2048]" = torch.ops.aten.permute.default(primals_12, [1, 0]);  primals_12 = None
        permute_135: "f32[2048, 512]" = torch.ops.aten.permute.default(permute_4, [1, 0]);  permute_4 = None
        mm_45: "f32[64, 512]" = torch.ops.aten.mm.default(view_149, permute_135);  permute_135 = None
        permute_136: "f32[2048, 64]" = torch.ops.aten.permute.default(view_149, [1, 0])
        mm_46: "f32[2048, 512]" = torch.ops.aten.mm.default(permute_136, view_8);  permute_136 = view_8 = None
        sum_66: "f32[1, 2048]" = torch.ops.aten.sum.dim_IntList(view_149, [0], True);  view_149 = None
        view_150: "f32[2048]" = torch.ops.aten.reshape.default(sum_66, [2048]);  sum_66 = None
        view_151: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(mm_45, [2, 32, 512]);  mm_45 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:261 in forward, code: mlp_output = self.mlp(self.post_attention_layernorm(hidden_states))
        mul_211: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(view_151, primals_10);  primals_10 = None
        mul_212: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_211, 512)
        sum_67: "f32[2, 32, 1]" = torch.ops.aten.sum.dim_IntList(mul_211, [2], True)

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:250 in forward, code: self.input_layernorm(hidden_states),
        sub_2: "f32[2, 32, 512]" = torch.ops.aten.sub.Tensor(embedding, getitem_1);  embedding = getitem_1 = None
        mul_3: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(sub_2, rsqrt);  sub_2 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:261 in forward, code: mlp_output = self.mlp(self.post_attention_layernorm(hidden_states))
        mul_213: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_211, mul_3);  mul_211 = None
        sum_68: "f32[2, 32, 1]" = torch.ops.aten.sum.dim_IntList(mul_213, [2], True);  mul_213 = None
        mul_214: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_3, sum_68);  sum_68 = None
        sub_49: "f32[2, 32, 512]" = torch.ops.aten.sub.Tensor(mul_212, sum_67);  mul_212 = sum_67 = None
        sub_50: "f32[2, 32, 512]" = torch.ops.aten.sub.Tensor(sub_49, mul_214);  sub_49 = mul_214 = None
        div_11: "f32[2, 32, 1]" = torch.ops.aten.div.Tensor(rsqrt, 512);  rsqrt = None
        mul_215: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(div_11, sub_50);  sub_50 = None
        mul_216: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(view_151, mul_3)
        sum_69: "f32[512]" = torch.ops.aten.sum.dim_IntList(mul_216, [0, 1]);  mul_216 = None
        sum_70: "f32[512]" = torch.ops.aten.sum.dim_IntList(view_151, [0, 1]);  view_151 = None
        add_111: "f32[2, 32, 512]" = torch.ops.aten.add.Tensor(add_108, mul_215);  add_108 = mul_215 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:223 in forward, code: attn_output = self.dense(attn_output)
        permute_3: "f32[512, 512]" = torch.ops.aten.permute.default(primals_8, [1, 0]);  primals_8 = None
        permute_139: "f32[512, 512]" = torch.ops.aten.permute.default(permute_3, [1, 0]);  permute_3 = None
        mm_47: "f32[64, 512]" = torch.ops.aten.mm.default(view_146, permute_139);  permute_139 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_2: "f32[2, 32, 8, 64]" = torch.ops.aten.permute.default(getitem_5, [0, 2, 1, 3])

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:222 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_5: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(permute_2, [2, 32, -1]);  permute_2 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:223 in forward, code: attn_output = self.dense(attn_output)
        view_6: "f32[64, 512]" = torch.ops.aten.reshape.default(view_5, [64, 512]);  view_5 = None
        mm_48: "f32[512, 512]" = torch.ops.aten.mm.default(permute_132, view_6);  permute_132 = view_6 = None
        sum_71: "f32[1, 512]" = torch.ops.aten.sum.dim_IntList(view_146, [0], True);  view_146 = None
        view_153: "f32[512]" = torch.ops.aten.reshape.default(sum_71, [512]);  sum_71 = None
        view_154: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(mm_47, [2, 32, 512]);  mm_47 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:222 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_155: "f32[2, 32, 8, 64]" = torch.ops.aten.reshape.default(view_154, [2, 32, 8, 64]);  view_154 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_143: "f32[2, 8, 32, 64]" = torch.ops.aten.permute.default(view_155, [0, 2, 1, 3]);  view_155 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_backward_5 = torch.ops.aten._scaled_dot_product_efficient_attention_backward.default(permute_143, cat_3, cat_4, getitem_4, expand_4, getitem_5, getitem_6, getitem_7, getitem_8, 0.0, [True, True, True, False], scale = 0.125);  permute_143 = cat_3 = cat_4 = getitem_4 = expand_4 = getitem_5 = getitem_6 = getitem_7 = getitem_8 = None
        getitem_88: "f32[2, 8, 32, 64]" = _scaled_dot_product_efficient_attention_backward_5[0]
        getitem_89: "f32[2, 8, 32, 64]" = _scaled_dot_product_efficient_attention_backward_5[1]
        getitem_90: "f32[2, 8, 32, 64]" = _scaled_dot_product_efficient_attention_backward_5[2];  _scaled_dot_product_efficient_attention_backward_5 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:139 in apply_rotary_pos_emb, code: k_embed = torch.cat([k_embed, k_pass], dim=-1)
        slice_92: "f32[2, 8, 32, 16]" = torch.ops.aten.slice.Tensor(getitem_89, 3, 0, 16)
        slice_93: "f32[2, 8, 32, 48]" = torch.ops.aten.slice.Tensor(getitem_89, 3, 16, 64);  getitem_89 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:138 in apply_rotary_pos_emb, code: q_embed = torch.cat([q_embed, q_pass], dim=-1)
        slice_94: "f32[2, 8, 32, 16]" = torch.ops.aten.slice.Tensor(getitem_88, 3, 0, 16)
        slice_95: "f32[2, 8, 32, 48]" = torch.ops.aten.slice.Tensor(getitem_88, 3, 16, 64);  getitem_88 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:135 in apply_rotary_pos_emb, code: k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)
        mul_217: "f32[2, 8, 32, 16]" = torch.ops.aten.mul.Tensor(slice_92, unsqueeze_13)

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:104 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        slice_96: "f32[2, 8, 32, 8]" = torch.ops.aten.slice.Tensor(mul_217, 3, 0, 8)
        slice_97: "f32[2, 8, 32, 8]" = torch.ops.aten.slice.Tensor(mul_217, 3, 8, 16);  mul_217 = None
        neg_22: "f32[2, 8, 32, 8]" = torch.ops.aten.neg.default(slice_96);  slice_96 = None

        # No stacktrace found for following nodes
        slice_scatter_default_40: "f32[2, 8, 32, 16]" = torch.ops.aten.slice_scatter.default(full_default_13, neg_22, 3, 8, 9223372036854775807);  neg_22 = None
        slice_scatter_default_41: "f32[2, 8, 32, 16]" = torch.ops.aten.slice_scatter.default(full_default_13, slice_97, 3, 0, 8);  slice_97 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:102 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        add_112: "f32[2, 8, 32, 16]" = torch.ops.aten.add.Tensor(slice_scatter_default_40, slice_scatter_default_41);  slice_scatter_default_40 = slice_scatter_default_41 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:135 in apply_rotary_pos_emb, code: k_embed = (k_rot * cos) + (rotate_half(k_rot) * sin)
        mul_218: "f32[2, 8, 32, 16]" = torch.ops.aten.mul.Tensor(slice_92, unsqueeze_12);  slice_92 = None
        add_113: "f32[2, 8, 32, 16]" = torch.ops.aten.add.Tensor(add_112, mul_218);  add_112 = mul_218 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:134 in apply_rotary_pos_emb, code: q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
        mul_219: "f32[2, 8, 32, 16]" = torch.ops.aten.mul.Tensor(slice_94, unsqueeze_13);  unsqueeze_13 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:104 in rotate_half, code: return torch.cat((-x2, x1), dim=-1)
        slice_98: "f32[2, 8, 32, 8]" = torch.ops.aten.slice.Tensor(mul_219, 3, 0, 8)
        slice_99: "f32[2, 8, 32, 8]" = torch.ops.aten.slice.Tensor(mul_219, 3, 8, 16);  mul_219 = None
        neg_23: "f32[2, 8, 32, 8]" = torch.ops.aten.neg.default(slice_98);  slice_98 = None

        # No stacktrace found for following nodes
        slice_scatter_default_42: "f32[2, 8, 32, 16]" = torch.ops.aten.slice_scatter.default(full_default_13, neg_23, 3, 8, 9223372036854775807);  neg_23 = None
        slice_scatter_default_43: "f32[2, 8, 32, 16]" = torch.ops.aten.slice_scatter.default(full_default_13, slice_99, 3, 0, 8);  full_default_13 = slice_99 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:102 in rotate_half, code: x1 = x[..., : x.shape[-1] // 2]
        add_114: "f32[2, 8, 32, 16]" = torch.ops.aten.add.Tensor(slice_scatter_default_42, slice_scatter_default_43);  slice_scatter_default_42 = slice_scatter_default_43 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:134 in apply_rotary_pos_emb, code: q_embed = (q_rot * cos) + (rotate_half(q_rot) * sin)
        mul_220: "f32[2, 8, 32, 16]" = torch.ops.aten.mul.Tensor(slice_94, unsqueeze_12);  slice_94 = unsqueeze_12 = None
        add_115: "f32[2, 8, 32, 16]" = torch.ops.aten.add.Tensor(add_114, mul_220);  add_114 = mul_220 = None

        # No stacktrace found for following nodes
        slice_scatter_default_44: "f32[2, 8, 32, 64]" = torch.ops.aten.slice_scatter.default(full_default_17, slice_93, 3, 16, 9223372036854775807);  slice_93 = None
        slice_scatter_default_45: "f32[2, 8, 32, 64]" = torch.ops.aten.slice_scatter.default(full_default_17, add_113, 3, 0, 16);  add_113 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:131 in apply_rotary_pos_emb, code: k_rot, k_pass = k[..., :rotary_dim], k[..., rotary_dim:]
        add_116: "f32[2, 8, 32, 64]" = torch.ops.aten.add.Tensor(slice_scatter_default_44, slice_scatter_default_45);  slice_scatter_default_44 = slice_scatter_default_45 = None

        # No stacktrace found for following nodes
        slice_scatter_default_46: "f32[2, 8, 32, 64]" = torch.ops.aten.slice_scatter.default(full_default_17, slice_95, 3, 16, 9223372036854775807);  slice_95 = None
        slice_scatter_default_47: "f32[2, 8, 32, 64]" = torch.ops.aten.slice_scatter.default(full_default_17, add_115, 3, 0, 16);  full_default_17 = add_115 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:130 in apply_rotary_pos_emb, code: q_rot, q_pass = q[..., :rotary_dim], q[..., rotary_dim:]
        add_117: "f32[2, 8, 32, 64]" = torch.ops.aten.add.Tensor(slice_scatter_default_46, slice_scatter_default_47);  slice_scatter_default_46 = slice_scatter_default_47 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:196 in forward, code: query_states, key_states, value_states = qkv.chunk(3, dim=-1)
        cat_30: "f32[2, 8, 32, 192]" = torch.ops.aten.cat.default([add_117, add_116, getitem_90], 3);  add_117 = add_116 = getitem_90 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:195 in forward, code: qkv = self.query_key_value(hidden_states).view(hidden_shape).transpose(1, 2)
        permute_144: "f32[2, 32, 8, 192]" = torch.ops.aten.permute.default(cat_30, [0, 2, 1, 3]);  cat_30 = None
        clone_7: "f32[2, 32, 8, 192]" = torch.ops.aten.clone.default(permute_144, memory_format = torch.contiguous_format);  permute_144 = None
        view_157: "f32[2, 32, 1536]" = torch.ops.aten.reshape.default(clone_7, [2, 32, 1536]);  clone_7 = None
        view_158: "f32[64, 1536]" = torch.ops.aten.reshape.default(view_157, [64, 1536]);  view_157 = None
        permute: "f32[512, 1536]" = torch.ops.aten.permute.default(primals_6, [1, 0]);  primals_6 = None
        permute_145: "f32[1536, 512]" = torch.ops.aten.permute.default(permute, [1, 0]);  permute = None
        mm_49: "f32[64, 512]" = torch.ops.aten.mm.default(view_158, permute_145);  permute_145 = None
        permute_146: "f32[1536, 64]" = torch.ops.aten.permute.default(view_158, [1, 0])
        mm_50: "f32[1536, 512]" = torch.ops.aten.mm.default(permute_146, view_1);  permute_146 = view_1 = None
        sum_72: "f32[1, 1536]" = torch.ops.aten.sum.dim_IntList(view_158, [0], True);  view_158 = None
        view_159: "f32[1536]" = torch.ops.aten.reshape.default(sum_72, [1536]);  sum_72 = None
        view_160: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(mm_49, [2, 32, 512]);  mm_49 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:250 in forward, code: self.input_layernorm(hidden_states),
        mul_222: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(view_160, primals_4);  primals_4 = None
        mul_223: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_222, 512)
        sum_73: "f32[2, 32, 1]" = torch.ops.aten.sum.dim_IntList(mul_222, [2], True)
        mul_224: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_222, mul_3);  mul_222 = None
        sum_74: "f32[2, 32, 1]" = torch.ops.aten.sum.dim_IntList(mul_224, [2], True);  mul_224 = None
        mul_225: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_3, sum_74);  sum_74 = None
        sub_52: "f32[2, 32, 512]" = torch.ops.aten.sub.Tensor(mul_223, sum_73);  mul_223 = sum_73 = None
        sub_53: "f32[2, 32, 512]" = torch.ops.aten.sub.Tensor(sub_52, mul_225);  sub_52 = mul_225 = None
        mul_226: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(div_11, sub_53);  div_11 = sub_53 = None
        mul_227: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(view_160, mul_3);  mul_3 = None
        sum_75: "f32[512]" = torch.ops.aten.sum.dim_IntList(mul_227, [0, 1]);  mul_227 = None
        sum_76: "f32[512]" = torch.ops.aten.sum.dim_IntList(view_160, [0, 1]);  view_160 = None
        add_118: "f32[2, 32, 512]" = torch.ops.aten.add.Tensor(add_111, mul_226);  add_111 = mul_226 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/gpt_neox/modeling_gpt_neox.py:326 in forward, code: inputs_embeds = self.embed_in(input_ids)
        ge: "b8[2, 32]" = torch.ops.aten.ge.Scalar(primals_1, 0)
        lt: "b8[2, 32]" = torch.ops.aten.lt.Scalar(primals_1, 50304)
        bitwise_and_2: "b8[2, 32]" = torch.ops.aten.bitwise_and.Tensor(ge, lt);  ge = lt = None
        ne_1: "b8[2, 32]" = torch.ops.aten.ne.Scalar(primals_1, -1)
        bitwise_and_3: "b8[2, 32]" = torch.ops.aten.bitwise_and.Tensor(bitwise_and_2, ne_1);  bitwise_and_2 = ne_1 = None
        unsqueeze_24: "b8[2, 32, 1]" = torch.ops.aten.unsqueeze.default(bitwise_and_3, -1);  bitwise_and_3 = None
        full_default_61: "f32[50304, 512]" = torch.ops.aten.full.default([50304, 512], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        _unsafe_masked_index_put_accumulate: "f32[50304, 512]" = torch.ops.aten._unsafe_masked_index_put_accumulate.default(full_default_61, unsqueeze_24, [primals_1], add_118);  full_default_61 = unsqueeze_24 = primals_1 = add_118 = None
        return (None, _unsafe_masked_index_put_accumulate, None, sum_75, sum_76, mm_50, view_159, mm_48, view_153, sum_69, sum_70, mm_46, view_150, mm_44, view_147, sum_63, sum_64, mm_42, view_144, mm_40, view_138, sum_57, sum_58, mm_38, view_135, mm_36, view_132, sum_51, sum_52, mm_34, view_129, mm_32, view_123, sum_45, sum_46, mm_30, view_120, mm_28, view_117, sum_39, sum_40, mm_26, view_114, mm_24, view_108, sum_33, sum_34, mm_22, view_105, mm_20, view_102, sum_27, sum_28, mm_18, view_99, mm_16, view_93, sum_21, sum_22, mm_14, view_90, mm_12, view_87, sum_15, sum_16, mm_10, view_84, mm_8, view_78, sum_9, sum_10, mm_6, view_75, mm_4, view_72, sum_3, sum_4, mm_1)
