class GraphModule(torch.nn.Module):
    def forward(self, primals_1: "i64[2, 32]", primals_2: "i64[1, 512]", primals_7: "f32[128]", primals_9: "f32[128, 128]", primals_11: "f32[128, 128]", primals_13: "f32[128, 128]", primals_15: "f32[128, 128]", primals_17: "f32[128]", primals_19: "f32[512, 128]", primals_21: "f32[128, 512]", primals_23: "f32[128]", primals_25: "f32[128, 128]", primals_27: "f32[128, 128]", primals_29: "f32[128, 128]", primals_31: "f32[128, 128]", primals_33: "f32[128]", primals_35: "f32[512, 128]", primals_37: "f32[128, 512]", primals_39: "f32[128]", expand_1: "i64[2, 32]", mul: "f32[2, 32, 128]", gt: "b8[2, 32, 128]", permute_1: "f32[2, 2, 32, 64]", permute_3: "f32[2, 2, 32, 64]", permute_5: "f32[2, 2, 32, 64]", expand_3: "f32[2, 2, 32, 32]", getitem_2: "f32[2, 2, 32, 64]", getitem_3: "f32[2, 2, 32]", getitem_4: "i64[]", getitem_5: "i64[]", gt_1: "b8[2, 32, 128]", mul_6: "f32[2, 32, 128]", addmm_4: "f32[64, 512]", gt_2: "b8[2, 32, 128]", mul_13: "f32[2, 32, 128]", permute_11: "f32[2, 2, 32, 64]", permute_13: "f32[2, 2, 32, 64]", permute_15: "f32[2, 2, 32, 64]", getitem_10: "f32[2, 2, 32, 64]", getitem_11: "f32[2, 2, 32]", getitem_12: "i64[]", getitem_13: "i64[]", gt_3: "b8[2, 32, 128]", mul_17: "f32[2, 32, 128]", addmm_10: "f32[64, 512]", gt_4: "b8[2, 32, 128]", mul_26: "f32[2, 32, 128]", div: "f32[2, 32, 1]", permute_22: "f32[512, 64]", permute_25: "f32[128, 64]", div_1: "f32[2, 32, 1]", permute_33: "f32[128, 64]", div_2: "f32[2, 32, 1]", permute_44: "f32[512, 64]", permute_47: "f32[128, 64]", div_3: "f32[2, 32, 1]", permute_55: "f32[128, 64]", div_4: "f32[2, 32, 1]", tangents_1: "f32[2, 32, 128]"):
        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:352 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        mul_27: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(tangents_1, primals_39);  primals_39 = None
        mul_28: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(mul_27, 128)
        sum_1: "f32[2, 32, 1]" = torch.ops.aten.sum.dim_IntList(mul_27, [2], True)
        mul_29: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(mul_27, mul_26);  mul_27 = None
        sum_2: "f32[2, 32, 1]" = torch.ops.aten.sum.dim_IntList(mul_29, [2], True);  mul_29 = None
        mul_30: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(mul_26, sum_2);  sum_2 = None
        sub_6: "f32[2, 32, 128]" = torch.ops.aten.sub.Tensor(mul_28, sum_1);  mul_28 = sum_1 = None
        sub_7: "f32[2, 32, 128]" = torch.ops.aten.sub.Tensor(sub_6, mul_30);  sub_6 = mul_30 = None
        mul_31: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(div, sub_7);  div = sub_7 = None
        mul_32: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(tangents_1, mul_26);  mul_26 = None
        sum_3: "f32[128]" = torch.ops.aten.sum.dim_IntList(mul_32, [0, 1]);  mul_32 = None
        sum_4: "f32[128]" = torch.ops.aten.sum.dim_IntList(tangents_1, [0, 1]);  tangents_1 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:351 in forward, code: hidden_states = self.dropout(hidden_states)
        convert_element_type_1: "f32[2, 32, 128]" = torch.ops.prims.convert_element_type.default(gt_4, torch.float32);  gt_4 = None
        mul_33: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(convert_element_type_1, 1.1111111111111112);  convert_element_type_1 = None
        mul_34: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(mul_31, mul_33);  mul_33 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:350 in forward, code: hidden_states = self.dense(hidden_states)
        view_34: "f32[64, 128]" = torch.ops.aten.reshape.default(mul_34, [64, 128]);  mul_34 = None
        permute_19: "f32[512, 128]" = torch.ops.aten.permute.default(primals_37, [1, 0]);  primals_37 = None
        permute_21: "f32[128, 512]" = torch.ops.aten.permute.default(permute_19, [1, 0]);  permute_19 = None
        mm: "f32[64, 512]" = torch.ops.aten.mm.default(view_34, permute_21);  permute_21 = None
        mm_1: "f32[512, 128]" = torch.ops.aten.mm.default(permute_22, view_34);  permute_22 = None
        sum_5: "f32[1, 128]" = torch.ops.aten.sum.dim_IntList(view_34, [0], True);  view_34 = None
        view_35: "f32[128]" = torch.ops.aten.reshape.default(sum_5, [128]);  sum_5 = None
        permute_23: "f32[128, 512]" = torch.ops.aten.permute.default(mm_1, [1, 0]);  mm_1 = None
        view_36: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(mm, [2, 32, 512]);  mm = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:337 in forward, code: hidden_states = self.dense(hidden_states)
        view_31: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(addmm_10, [2, 32, 512]);  addmm_10 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_20: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(view_31, 0.7071067811865476)
        erf_1: "f32[2, 32, 512]" = torch.ops.aten.erf.default(mul_20);  mul_20 = None
        add_16: "f32[2, 32, 512]" = torch.ops.aten.add.Tensor(erf_1, 1);  erf_1 = None
        mul_36: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(add_16, 0.5);  add_16 = None
        mul_37: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(view_31, view_31)
        mul_38: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_37, -0.5);  mul_37 = None
        exp: "f32[2, 32, 512]" = torch.ops.aten.exp.default(mul_38);  mul_38 = None
        mul_39: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(exp, 0.3989422804014327);  exp = None
        mul_40: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(view_31, mul_39);  view_31 = mul_39 = None
        add_21: "f32[2, 32, 512]" = torch.ops.aten.add.Tensor(mul_36, mul_40);  mul_36 = mul_40 = None
        mul_41: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(view_36, add_21);  view_36 = add_21 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:337 in forward, code: hidden_states = self.dense(hidden_states)
        view_37: "f32[64, 512]" = torch.ops.aten.reshape.default(mul_41, [64, 512]);  mul_41 = None
        permute_18: "f32[128, 512]" = torch.ops.aten.permute.default(primals_35, [1, 0]);  primals_35 = None
        permute_24: "f32[512, 128]" = torch.ops.aten.permute.default(permute_18, [1, 0]);  permute_18 = None
        mm_2: "f32[64, 128]" = torch.ops.aten.mm.default(view_37, permute_24);  permute_24 = None
        mm_3: "f32[128, 512]" = torch.ops.aten.mm.default(permute_25, view_37);  permute_25 = None
        sum_6: "f32[1, 512]" = torch.ops.aten.sum.dim_IntList(view_37, [0], True);  view_37 = None
        view_38: "f32[512]" = torch.ops.aten.reshape.default(sum_6, [512]);  sum_6 = None
        permute_26: "f32[512, 128]" = torch.ops.aten.permute.default(mm_3, [1, 0]);  mm_3 = None
        view_39: "f32[2, 32, 128]" = torch.ops.aten.reshape.default(mm_2, [2, 32, 128]);  mm_2 = None
        add_22: "f32[2, 32, 128]" = torch.ops.aten.add.Tensor(mul_31, view_39);  mul_31 = view_39 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:293 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        mul_43: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(add_22, primals_33);  primals_33 = None
        mul_44: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(mul_43, 128)
        sum_7: "f32[2, 32, 1]" = torch.ops.aten.sum.dim_IntList(mul_43, [2], True)
        mul_45: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(mul_43, mul_17);  mul_43 = None
        sum_8: "f32[2, 32, 1]" = torch.ops.aten.sum.dim_IntList(mul_45, [2], True);  mul_45 = None
        mul_46: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(mul_17, sum_8);  sum_8 = None
        sub_9: "f32[2, 32, 128]" = torch.ops.aten.sub.Tensor(mul_44, sum_7);  mul_44 = sum_7 = None
        sub_10: "f32[2, 32, 128]" = torch.ops.aten.sub.Tensor(sub_9, mul_46);  sub_9 = mul_46 = None
        mul_47: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(div_1, sub_10);  div_1 = sub_10 = None
        mul_48: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(add_22, mul_17);  mul_17 = None
        sum_9: "f32[128]" = torch.ops.aten.sum.dim_IntList(mul_48, [0, 1]);  mul_48 = None
        sum_10: "f32[128]" = torch.ops.aten.sum.dim_IntList(add_22, [0, 1]);  add_22 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:292 in forward, code: hidden_states = self.dropout(hidden_states)
        convert_element_type_2: "f32[2, 32, 128]" = torch.ops.prims.convert_element_type.default(gt_3, torch.float32);  gt_3 = None
        mul_49: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(convert_element_type_2, 1.1111111111111112);  convert_element_type_2 = None
        mul_50: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(mul_47, mul_49);  mul_49 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:291 in forward, code: hidden_states = self.dense(hidden_states)
        view_40: "f32[64, 128]" = torch.ops.aten.reshape.default(mul_50, [64, 128]);  mul_50 = None
        permute_17: "f32[128, 128]" = torch.ops.aten.permute.default(primals_31, [1, 0]);  primals_31 = None
        permute_27: "f32[128, 128]" = torch.ops.aten.permute.default(permute_17, [1, 0]);  permute_17 = None
        mm_4: "f32[64, 128]" = torch.ops.aten.mm.default(view_40, permute_27);  permute_27 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_16: "f32[2, 32, 2, 64]" = torch.ops.aten.permute.default(getitem_10, [0, 2, 1, 3])

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:204 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_27: "f32[2, 32, 128]" = torch.ops.aten.reshape.default(permute_16, [2, 32, -1]);  permute_16 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:291 in forward, code: hidden_states = self.dense(hidden_states)
        view_28: "f32[64, 128]" = torch.ops.aten.reshape.default(view_27, [64, 128]);  view_27 = None
        permute_28: "f32[128, 64]" = torch.ops.aten.permute.default(view_28, [1, 0]);  view_28 = None
        mm_5: "f32[128, 128]" = torch.ops.aten.mm.default(permute_28, view_40);  permute_28 = None
        sum_11: "f32[1, 128]" = torch.ops.aten.sum.dim_IntList(view_40, [0], True);  view_40 = None
        view_41: "f32[128]" = torch.ops.aten.reshape.default(sum_11, [128]);  sum_11 = None
        permute_29: "f32[128, 128]" = torch.ops.aten.permute.default(mm_5, [1, 0]);  mm_5 = None
        view_42: "f32[2, 32, 128]" = torch.ops.aten.reshape.default(mm_4, [2, 32, 128]);  mm_4 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:204 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_43: "f32[2, 32, 2, 64]" = torch.ops.aten.reshape.default(view_42, [2, 32, 2, 64]);  view_42 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_30: "f32[2, 2, 32, 64]" = torch.ops.aten.permute.default(view_43, [0, 2, 1, 3]);  view_43 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_backward = torch.ops.aten._scaled_dot_product_efficient_attention_backward.default(permute_30, permute_11, permute_13, permute_15, expand_3, getitem_10, getitem_11, getitem_12, getitem_13, 0.1, [True, True, True, False], scale = 0.125);  permute_30 = permute_11 = permute_13 = permute_15 = getitem_10 = getitem_11 = getitem_12 = getitem_13 = None
        getitem_18: "f32[2, 2, 32, 64]" = _scaled_dot_product_efficient_attention_backward[0]
        getitem_19: "f32[2, 2, 32, 64]" = _scaled_dot_product_efficient_attention_backward[1]
        getitem_20: "f32[2, 2, 32, 64]" = _scaled_dot_product_efficient_attention_backward[2];  _scaled_dot_product_efficient_attention_backward = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:179 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        permute_31: "f32[2, 32, 2, 64]" = torch.ops.aten.permute.default(getitem_20, [0, 2, 1, 3]);  getitem_20 = None
        view_45: "f32[2, 32, 128]" = torch.ops.aten.reshape.default(permute_31, [2, 32, 128]);  permute_31 = None
        view_46: "f32[64, 128]" = torch.ops.aten.reshape.default(view_45, [64, 128]);  view_45 = None
        permute_14: "f32[128, 128]" = torch.ops.aten.permute.default(primals_29, [1, 0]);  primals_29 = None
        permute_32: "f32[128, 128]" = torch.ops.aten.permute.default(permute_14, [1, 0]);  permute_14 = None
        mm_6: "f32[64, 128]" = torch.ops.aten.mm.default(view_46, permute_32);  permute_32 = None
        mm_7: "f32[128, 128]" = torch.ops.aten.mm.default(permute_33, view_46)
        sum_12: "f32[1, 128]" = torch.ops.aten.sum.dim_IntList(view_46, [0], True);  view_46 = None
        view_47: "f32[128]" = torch.ops.aten.reshape.default(sum_12, [128]);  sum_12 = None
        permute_34: "f32[128, 128]" = torch.ops.aten.permute.default(mm_7, [1, 0]);  mm_7 = None
        view_48: "f32[2, 32, 128]" = torch.ops.aten.reshape.default(mm_6, [2, 32, 128]);  mm_6 = None
        add_23: "f32[2, 32, 128]" = torch.ops.aten.add.Tensor(mul_47, view_48);  mul_47 = view_48 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:178 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        permute_35: "f32[2, 32, 2, 64]" = torch.ops.aten.permute.default(getitem_19, [0, 2, 1, 3]);  getitem_19 = None
        view_49: "f32[2, 32, 128]" = torch.ops.aten.reshape.default(permute_35, [2, 32, 128]);  permute_35 = None
        view_50: "f32[64, 128]" = torch.ops.aten.reshape.default(view_49, [64, 128]);  view_49 = None
        permute_12: "f32[128, 128]" = torch.ops.aten.permute.default(primals_27, [1, 0]);  primals_27 = None
        permute_36: "f32[128, 128]" = torch.ops.aten.permute.default(permute_12, [1, 0]);  permute_12 = None
        mm_8: "f32[64, 128]" = torch.ops.aten.mm.default(view_50, permute_36);  permute_36 = None
        mm_9: "f32[128, 128]" = torch.ops.aten.mm.default(permute_33, view_50)
        sum_13: "f32[1, 128]" = torch.ops.aten.sum.dim_IntList(view_50, [0], True);  view_50 = None
        view_51: "f32[128]" = torch.ops.aten.reshape.default(sum_13, [128]);  sum_13 = None
        permute_38: "f32[128, 128]" = torch.ops.aten.permute.default(mm_9, [1, 0]);  mm_9 = None
        view_52: "f32[2, 32, 128]" = torch.ops.aten.reshape.default(mm_8, [2, 32, 128]);  mm_8 = None
        add_24: "f32[2, 32, 128]" = torch.ops.aten.add.Tensor(add_23, view_52);  add_23 = view_52 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        permute_39: "f32[2, 32, 2, 64]" = torch.ops.aten.permute.default(getitem_18, [0, 2, 1, 3]);  getitem_18 = None
        view_53: "f32[2, 32, 128]" = torch.ops.aten.reshape.default(permute_39, [2, 32, 128]);  permute_39 = None
        view_54: "f32[64, 128]" = torch.ops.aten.reshape.default(view_53, [64, 128]);  view_53 = None
        permute_10: "f32[128, 128]" = torch.ops.aten.permute.default(primals_25, [1, 0]);  primals_25 = None
        permute_40: "f32[128, 128]" = torch.ops.aten.permute.default(permute_10, [1, 0]);  permute_10 = None
        mm_10: "f32[64, 128]" = torch.ops.aten.mm.default(view_54, permute_40);  permute_40 = None
        mm_11: "f32[128, 128]" = torch.ops.aten.mm.default(permute_33, view_54);  permute_33 = None
        sum_14: "f32[1, 128]" = torch.ops.aten.sum.dim_IntList(view_54, [0], True);  view_54 = None
        view_55: "f32[128]" = torch.ops.aten.reshape.default(sum_14, [128]);  sum_14 = None
        permute_42: "f32[128, 128]" = torch.ops.aten.permute.default(mm_11, [1, 0]);  mm_11 = None
        view_56: "f32[2, 32, 128]" = torch.ops.aten.reshape.default(mm_10, [2, 32, 128]);  mm_10 = None
        add_25: "f32[2, 32, 128]" = torch.ops.aten.add.Tensor(add_24, view_56);  add_24 = view_56 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:352 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        mul_52: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(add_25, primals_23);  primals_23 = None
        mul_53: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(mul_52, 128)
        sum_15: "f32[2, 32, 1]" = torch.ops.aten.sum.dim_IntList(mul_52, [2], True)
        mul_54: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(mul_52, mul_13);  mul_52 = None
        sum_16: "f32[2, 32, 1]" = torch.ops.aten.sum.dim_IntList(mul_54, [2], True);  mul_54 = None
        mul_55: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(mul_13, sum_16);  sum_16 = None
        sub_12: "f32[2, 32, 128]" = torch.ops.aten.sub.Tensor(mul_53, sum_15);  mul_53 = sum_15 = None
        sub_13: "f32[2, 32, 128]" = torch.ops.aten.sub.Tensor(sub_12, mul_55);  sub_12 = mul_55 = None
        mul_56: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(div_2, sub_13);  div_2 = sub_13 = None
        mul_57: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(add_25, mul_13);  mul_13 = None
        sum_17: "f32[128]" = torch.ops.aten.sum.dim_IntList(mul_57, [0, 1]);  mul_57 = None
        sum_18: "f32[128]" = torch.ops.aten.sum.dim_IntList(add_25, [0, 1]);  add_25 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:351 in forward, code: hidden_states = self.dropout(hidden_states)
        convert_element_type_3: "f32[2, 32, 128]" = torch.ops.prims.convert_element_type.default(gt_2, torch.float32);  gt_2 = None
        mul_58: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(convert_element_type_3, 1.1111111111111112);  convert_element_type_3 = None
        mul_59: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(mul_56, mul_58);  mul_58 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:350 in forward, code: hidden_states = self.dense(hidden_states)
        view_57: "f32[64, 128]" = torch.ops.aten.reshape.default(mul_59, [64, 128]);  mul_59 = None
        permute_9: "f32[512, 128]" = torch.ops.aten.permute.default(primals_21, [1, 0]);  primals_21 = None
        permute_43: "f32[128, 512]" = torch.ops.aten.permute.default(permute_9, [1, 0]);  permute_9 = None
        mm_12: "f32[64, 512]" = torch.ops.aten.mm.default(view_57, permute_43);  permute_43 = None
        mm_13: "f32[512, 128]" = torch.ops.aten.mm.default(permute_44, view_57);  permute_44 = None
        sum_19: "f32[1, 128]" = torch.ops.aten.sum.dim_IntList(view_57, [0], True);  view_57 = None
        view_58: "f32[128]" = torch.ops.aten.reshape.default(sum_19, [128]);  sum_19 = None
        permute_45: "f32[128, 512]" = torch.ops.aten.permute.default(mm_13, [1, 0]);  mm_13 = None
        view_59: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(mm_12, [2, 32, 512]);  mm_12 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:337 in forward, code: hidden_states = self.dense(hidden_states)
        view_14: "f32[2, 32, 512]" = torch.ops.aten.reshape.default(addmm_4, [2, 32, 512]);  addmm_4 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/activations.py:89 in forward, code: return self.act(input)
        mul_9: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(view_14, 0.7071067811865476)
        erf: "f32[2, 32, 512]" = torch.ops.aten.erf.default(mul_9);  mul_9 = None
        add_9: "f32[2, 32, 512]" = torch.ops.aten.add.Tensor(erf, 1);  erf = None
        mul_61: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(add_9, 0.5);  add_9 = None
        mul_62: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(view_14, view_14)
        mul_63: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(mul_62, -0.5);  mul_62 = None
        exp_1: "f32[2, 32, 512]" = torch.ops.aten.exp.default(mul_63);  mul_63 = None
        mul_64: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(exp_1, 0.3989422804014327);  exp_1 = None
        mul_65: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(view_14, mul_64);  view_14 = mul_64 = None
        add_27: "f32[2, 32, 512]" = torch.ops.aten.add.Tensor(mul_61, mul_65);  mul_61 = mul_65 = None
        mul_66: "f32[2, 32, 512]" = torch.ops.aten.mul.Tensor(view_59, add_27);  view_59 = add_27 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:337 in forward, code: hidden_states = self.dense(hidden_states)
        view_60: "f32[64, 512]" = torch.ops.aten.reshape.default(mul_66, [64, 512]);  mul_66 = None
        permute_8: "f32[128, 512]" = torch.ops.aten.permute.default(primals_19, [1, 0]);  primals_19 = None
        permute_46: "f32[512, 128]" = torch.ops.aten.permute.default(permute_8, [1, 0]);  permute_8 = None
        mm_14: "f32[64, 128]" = torch.ops.aten.mm.default(view_60, permute_46);  permute_46 = None
        mm_15: "f32[128, 512]" = torch.ops.aten.mm.default(permute_47, view_60);  permute_47 = None
        sum_20: "f32[1, 512]" = torch.ops.aten.sum.dim_IntList(view_60, [0], True);  view_60 = None
        view_61: "f32[512]" = torch.ops.aten.reshape.default(sum_20, [512]);  sum_20 = None
        permute_48: "f32[512, 128]" = torch.ops.aten.permute.default(mm_15, [1, 0]);  mm_15 = None
        view_62: "f32[2, 32, 128]" = torch.ops.aten.reshape.default(mm_14, [2, 32, 128]);  mm_14 = None
        add_28: "f32[2, 32, 128]" = torch.ops.aten.add.Tensor(mul_56, view_62);  mul_56 = view_62 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:293 in forward, code: hidden_states = self.LayerNorm(hidden_states + input_tensor)
        mul_68: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(add_28, primals_17);  primals_17 = None
        mul_69: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(mul_68, 128)
        sum_21: "f32[2, 32, 1]" = torch.ops.aten.sum.dim_IntList(mul_68, [2], True)
        mul_70: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(mul_68, mul_6);  mul_68 = None
        sum_22: "f32[2, 32, 1]" = torch.ops.aten.sum.dim_IntList(mul_70, [2], True);  mul_70 = None
        mul_71: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(mul_6, sum_22);  sum_22 = None
        sub_15: "f32[2, 32, 128]" = torch.ops.aten.sub.Tensor(mul_69, sum_21);  mul_69 = sum_21 = None
        sub_16: "f32[2, 32, 128]" = torch.ops.aten.sub.Tensor(sub_15, mul_71);  sub_15 = mul_71 = None
        mul_72: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(div_3, sub_16);  div_3 = sub_16 = None
        mul_73: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(add_28, mul_6);  mul_6 = None
        sum_23: "f32[128]" = torch.ops.aten.sum.dim_IntList(mul_73, [0, 1]);  mul_73 = None
        sum_24: "f32[128]" = torch.ops.aten.sum.dim_IntList(add_28, [0, 1]);  add_28 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:292 in forward, code: hidden_states = self.dropout(hidden_states)
        convert_element_type_4: "f32[2, 32, 128]" = torch.ops.prims.convert_element_type.default(gt_1, torch.float32);  gt_1 = None
        mul_74: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(convert_element_type_4, 1.1111111111111112);  convert_element_type_4 = None
        mul_75: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(mul_72, mul_74);  mul_74 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:291 in forward, code: hidden_states = self.dense(hidden_states)
        view_63: "f32[64, 128]" = torch.ops.aten.reshape.default(mul_75, [64, 128]);  mul_75 = None
        permute_7: "f32[128, 128]" = torch.ops.aten.permute.default(primals_15, [1, 0]);  primals_15 = None
        permute_49: "f32[128, 128]" = torch.ops.aten.permute.default(permute_7, [1, 0]);  permute_7 = None
        mm_16: "f32[64, 128]" = torch.ops.aten.mm.default(view_63, permute_49);  permute_49 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_6: "f32[2, 32, 2, 64]" = torch.ops.aten.permute.default(getitem_2, [0, 2, 1, 3])

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:204 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_10: "f32[2, 32, 128]" = torch.ops.aten.reshape.default(permute_6, [2, 32, -1]);  permute_6 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:291 in forward, code: hidden_states = self.dense(hidden_states)
        view_11: "f32[64, 128]" = torch.ops.aten.reshape.default(view_10, [64, 128]);  view_10 = None
        permute_50: "f32[128, 64]" = torch.ops.aten.permute.default(view_11, [1, 0]);  view_11 = None
        mm_17: "f32[128, 128]" = torch.ops.aten.mm.default(permute_50, view_63);  permute_50 = None
        sum_25: "f32[1, 128]" = torch.ops.aten.sum.dim_IntList(view_63, [0], True);  view_63 = None
        view_64: "f32[128]" = torch.ops.aten.reshape.default(sum_25, [128]);  sum_25 = None
        permute_51: "f32[128, 128]" = torch.ops.aten.permute.default(mm_17, [1, 0]);  mm_17 = None
        view_65: "f32[2, 32, 128]" = torch.ops.aten.reshape.default(mm_16, [2, 32, 128]);  mm_16 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:204 in forward, code: attn_output = attn_output.reshape(*input_shape, -1).contiguous()
        view_66: "f32[2, 32, 2, 64]" = torch.ops.aten.reshape.default(view_65, [2, 32, 2, 64]);  view_65 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:196 in sdpa_attention_forward, code: attn_output = attn_output.transpose(1, 2).contiguous()
        permute_52: "f32[2, 2, 32, 64]" = torch.ops.aten.permute.default(view_66, [0, 2, 1, 3]);  view_66 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/integrations/sdpa_attention.py:183 in sdpa_attention_forward, code: attn_output = torch.nn.functional.scaled_dot_product_attention(
        _scaled_dot_product_efficient_attention_backward_1 = torch.ops.aten._scaled_dot_product_efficient_attention_backward.default(permute_52, permute_1, permute_3, permute_5, expand_3, getitem_2, getitem_3, getitem_4, getitem_5, 0.1, [True, True, True, False], scale = 0.125);  permute_52 = permute_1 = permute_3 = permute_5 = expand_3 = getitem_2 = getitem_3 = getitem_4 = getitem_5 = None
        getitem_22: "f32[2, 2, 32, 64]" = _scaled_dot_product_efficient_attention_backward_1[0]
        getitem_23: "f32[2, 2, 32, 64]" = _scaled_dot_product_efficient_attention_backward_1[1]
        getitem_24: "f32[2, 2, 32, 64]" = _scaled_dot_product_efficient_attention_backward_1[2];  _scaled_dot_product_efficient_attention_backward_1 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:179 in forward, code: value_layer = self.value(hidden_states).view(*hidden_shape).transpose(1, 2)
        permute_53: "f32[2, 32, 2, 64]" = torch.ops.aten.permute.default(getitem_24, [0, 2, 1, 3]);  getitem_24 = None
        view_68: "f32[2, 32, 128]" = torch.ops.aten.reshape.default(permute_53, [2, 32, 128]);  permute_53 = None
        view_69: "f32[64, 128]" = torch.ops.aten.reshape.default(view_68, [64, 128]);  view_68 = None
        permute_4: "f32[128, 128]" = torch.ops.aten.permute.default(primals_13, [1, 0]);  primals_13 = None
        permute_54: "f32[128, 128]" = torch.ops.aten.permute.default(permute_4, [1, 0]);  permute_4 = None
        mm_18: "f32[64, 128]" = torch.ops.aten.mm.default(view_69, permute_54);  permute_54 = None
        mm_19: "f32[128, 128]" = torch.ops.aten.mm.default(permute_55, view_69)
        sum_26: "f32[1, 128]" = torch.ops.aten.sum.dim_IntList(view_69, [0], True);  view_69 = None
        view_70: "f32[128]" = torch.ops.aten.reshape.default(sum_26, [128]);  sum_26 = None
        permute_56: "f32[128, 128]" = torch.ops.aten.permute.default(mm_19, [1, 0]);  mm_19 = None
        view_71: "f32[2, 32, 128]" = torch.ops.aten.reshape.default(mm_18, [2, 32, 128]);  mm_18 = None
        add_29: "f32[2, 32, 128]" = torch.ops.aten.add.Tensor(mul_72, view_71);  mul_72 = view_71 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:178 in forward, code: key_layer = self.key(hidden_states).view(*hidden_shape).transpose(1, 2)
        permute_57: "f32[2, 32, 2, 64]" = torch.ops.aten.permute.default(getitem_23, [0, 2, 1, 3]);  getitem_23 = None
        view_72: "f32[2, 32, 128]" = torch.ops.aten.reshape.default(permute_57, [2, 32, 128]);  permute_57 = None
        view_73: "f32[64, 128]" = torch.ops.aten.reshape.default(view_72, [64, 128]);  view_72 = None
        permute_2: "f32[128, 128]" = torch.ops.aten.permute.default(primals_11, [1, 0]);  primals_11 = None
        permute_58: "f32[128, 128]" = torch.ops.aten.permute.default(permute_2, [1, 0]);  permute_2 = None
        mm_20: "f32[64, 128]" = torch.ops.aten.mm.default(view_73, permute_58);  permute_58 = None
        mm_21: "f32[128, 128]" = torch.ops.aten.mm.default(permute_55, view_73)
        sum_27: "f32[1, 128]" = torch.ops.aten.sum.dim_IntList(view_73, [0], True);  view_73 = None
        view_74: "f32[128]" = torch.ops.aten.reshape.default(sum_27, [128]);  sum_27 = None
        permute_60: "f32[128, 128]" = torch.ops.aten.permute.default(mm_21, [1, 0]);  mm_21 = None
        view_75: "f32[2, 32, 128]" = torch.ops.aten.reshape.default(mm_20, [2, 32, 128]);  mm_20 = None
        add_30: "f32[2, 32, 128]" = torch.ops.aten.add.Tensor(add_29, view_75);  add_29 = view_75 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:177 in forward, code: query_layer = self.query(hidden_states).view(*hidden_shape).transpose(1, 2)
        permute_61: "f32[2, 32, 2, 64]" = torch.ops.aten.permute.default(getitem_22, [0, 2, 1, 3]);  getitem_22 = None
        view_76: "f32[2, 32, 128]" = torch.ops.aten.reshape.default(permute_61, [2, 32, 128]);  permute_61 = None
        view_77: "f32[64, 128]" = torch.ops.aten.reshape.default(view_76, [64, 128]);  view_76 = None
        permute: "f32[128, 128]" = torch.ops.aten.permute.default(primals_9, [1, 0]);  primals_9 = None
        permute_62: "f32[128, 128]" = torch.ops.aten.permute.default(permute, [1, 0]);  permute = None
        mm_22: "f32[64, 128]" = torch.ops.aten.mm.default(view_77, permute_62);  permute_62 = None
        mm_23: "f32[128, 128]" = torch.ops.aten.mm.default(permute_55, view_77);  permute_55 = None
        sum_28: "f32[1, 128]" = torch.ops.aten.sum.dim_IntList(view_77, [0], True);  view_77 = None
        view_78: "f32[128]" = torch.ops.aten.reshape.default(sum_28, [128]);  sum_28 = None
        permute_64: "f32[128, 128]" = torch.ops.aten.permute.default(mm_23, [1, 0]);  mm_23 = None
        view_79: "f32[2, 32, 128]" = torch.ops.aten.reshape.default(mm_22, [2, 32, 128]);  mm_22 = None
        add_31: "f32[2, 32, 128]" = torch.ops.aten.add.Tensor(add_30, view_79);  add_30 = view_79 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:108 in forward, code: embeddings = self.dropout(embeddings)
        convert_element_type_5: "f32[2, 32, 128]" = torch.ops.prims.convert_element_type.default(gt, torch.float32);  gt = None
        mul_76: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(convert_element_type_5, 1.1111111111111112);  convert_element_type_5 = None
        mul_77: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(add_31, mul_76);  add_31 = mul_76 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:107 in forward, code: embeddings = self.LayerNorm(embeddings)
        mul_79: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(mul_77, primals_7);  primals_7 = None
        mul_80: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(mul_79, 128)
        sum_29: "f32[2, 32, 1]" = torch.ops.aten.sum.dim_IntList(mul_79, [2], True)
        mul_81: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(mul_79, mul);  mul_79 = None
        sum_30: "f32[2, 32, 1]" = torch.ops.aten.sum.dim_IntList(mul_81, [2], True);  mul_81 = None
        mul_82: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(mul, sum_30);  sum_30 = None
        sub_18: "f32[2, 32, 128]" = torch.ops.aten.sub.Tensor(mul_80, sum_29);  mul_80 = sum_29 = None
        sub_19: "f32[2, 32, 128]" = torch.ops.aten.sub.Tensor(sub_18, mul_82);  sub_18 = mul_82 = None
        mul_83: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(div_4, sub_19);  div_4 = sub_19 = None
        mul_84: "f32[2, 32, 128]" = torch.ops.aten.mul.Tensor(mul_77, mul);  mul = None
        sum_31: "f32[128]" = torch.ops.aten.sum.dim_IntList(mul_84, [0, 1]);  mul_84 = None
        sum_32: "f32[128]" = torch.ops.aten.sum.dim_IntList(mul_77, [0, 1]);  mul_77 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:105 in forward, code: embeddings = embeddings + position_embeddings
        sum_33: "f32[1, 32, 128]" = torch.ops.aten.sum.dim_IntList(mul_83, [0], True)

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:85 in forward, code: position_ids = self.position_ids[:, cache_length : seq_length + cache_length]
        slice_1: "i64[1, 32]" = torch.ops.aten.slice.Tensor(primals_2, 1, 0, 32);  primals_2 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:104 in forward, code: position_embeddings = self.position_embeddings(position_ids)
        ge_1: "b8[1, 32]" = torch.ops.aten.ge.Scalar(slice_1, 0)
        lt: "b8[1, 32]" = torch.ops.aten.lt.Scalar(slice_1, 512)
        bitwise_and_2: "b8[1, 32]" = torch.ops.aten.bitwise_and.Tensor(ge_1, lt);  ge_1 = lt = None
        ne: "b8[1, 32]" = torch.ops.aten.ne.Scalar(slice_1, -1)
        bitwise_and_3: "b8[1, 32]" = torch.ops.aten.bitwise_and.Tensor(bitwise_and_2, ne);  bitwise_and_2 = ne = None
        unsqueeze_9: "b8[1, 32, 1]" = torch.ops.aten.unsqueeze.default(bitwise_and_3, -1);  bitwise_and_3 = None
        full_default_6: "f32[512, 128]" = torch.ops.aten.full.default([512, 128], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        _unsafe_masked_index_put_accumulate: "f32[512, 128]" = torch.ops.aten._unsafe_masked_index_put_accumulate.default(full_default_6, unsqueeze_9, [slice_1], sum_33);  full_default_6 = unsqueeze_9 = slice_1 = sum_33 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:101 in forward, code: token_type_embeddings = self.token_type_embeddings(token_type_ids)
        ge_2: "b8[2, 32]" = torch.ops.aten.ge.Scalar(expand_1, 0)
        lt_1: "b8[2, 32]" = torch.ops.aten.lt.Scalar(expand_1, 2)
        bitwise_and_4: "b8[2, 32]" = torch.ops.aten.bitwise_and.Tensor(ge_2, lt_1);  ge_2 = lt_1 = None
        ne_1: "b8[2, 32]" = torch.ops.aten.ne.Scalar(expand_1, -1)
        bitwise_and_5: "b8[2, 32]" = torch.ops.aten.bitwise_and.Tensor(bitwise_and_4, ne_1);  bitwise_and_4 = ne_1 = None
        unsqueeze_10: "b8[2, 32, 1]" = torch.ops.aten.unsqueeze.default(bitwise_and_5, -1);  bitwise_and_5 = None
        full_default_7: "f32[2, 128]" = torch.ops.aten.full.default([2, 128], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        _unsafe_masked_index_put_accumulate_1: "f32[2, 128]" = torch.ops.aten._unsafe_masked_index_put_accumulate.default(full_default_7, unsqueeze_10, [expand_1], mul_83);  full_default_7 = unsqueeze_10 = expand_1 = None

        # Backward of forward node: File: /workspace/work/model/deps/transformers/models/bert/modeling_bert.py:100 in forward, code: inputs_embeds = self.word_embeddings(input_ids)
        ge_3: "b8[2, 32]" = torch.ops.aten.ge.Scalar(primals_1, 0)
        lt_2: "b8[2, 32]" = torch.ops.aten.lt.Scalar(primals_1, 30522)
        bitwise_and_6: "b8[2, 32]" = torch.ops.aten.bitwise_and.Tensor(ge_3, lt_2);  ge_3 = lt_2 = None
        ne_2: "b8[2, 32]" = torch.ops.aten.ne.Scalar(primals_1, 0)
        bitwise_and_7: "b8[2, 32]" = torch.ops.aten.bitwise_and.Tensor(bitwise_and_6, ne_2);  bitwise_and_6 = ne_2 = None
        unsqueeze_11: "b8[2, 32, 1]" = torch.ops.aten.unsqueeze.default(bitwise_and_7, -1);  bitwise_and_7 = None
        full_default_8: "f32[30522, 128]" = torch.ops.aten.full.default([30522, 128], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        _unsafe_masked_index_put_accumulate_2: "f32[30522, 128]" = torch.ops.aten._unsafe_masked_index_put_accumulate.default(full_default_8, unsqueeze_11, [primals_1], mul_83);  full_default_8 = unsqueeze_11 = primals_1 = mul_83 = None
        return (None, None, None, _unsafe_masked_index_put_accumulate_2, _unsafe_masked_index_put_accumulate_1, _unsafe_masked_index_put_accumulate, sum_31, sum_32, permute_64, view_78, permute_60, view_74, permute_56, view_70, permute_51, view_64, sum_23, sum_24, permute_48, view_61, permute_45, view_58, sum_17, sum_18, permute_42, view_55, permute_38, view_51, permute_34, view_47, permute_29, view_41, sum_9, sum_10, permute_26, view_38, permute_23, view_35, sum_3, sum_4, None, None)
