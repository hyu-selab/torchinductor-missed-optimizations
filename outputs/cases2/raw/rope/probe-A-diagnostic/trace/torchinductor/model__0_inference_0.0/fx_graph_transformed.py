class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[2, 128, 512]", arg1_1: "f32[32]", arg2_1: "f32[512, 512]", arg3_1: "f32[256, 512]", arg4_1: "f32[256, 512]", arg5_1: "f32[512, 512]"):
        # File: /artifact/outputs/cases2/blocks.py:37 in forward, code: q = self.q(x).view(b, t, 8, 64).transpose(1, 2)
        view_4: "f32[256, 512]" = torch.ops.aten.reshape.default(arg0_1, [256, 512])
        permute_1: "f32[512, 512]" = torch.ops.aten.permute.default(arg2_1, [1, 0]);  arg2_1 = None
        mm: "f32[256, 512]" = torch.ops.aten.mm.default(view_4, permute_1);  view_4 = permute_1 = None
        view_5: "f32[2, 128, 512]" = torch.ops.aten.reshape.default(mm, [2, 128, 512]);  mm = None
        view_6: "f32[2, 128, 8, 64]" = torch.ops.aten.reshape.default(view_5, [2, 128, 8, 64]);  view_5 = None
        permute_2: "f32[2, 8, 128, 64]" = torch.ops.aten.permute.default(view_6, [0, 2, 1, 3]);  view_6 = None

        # File: /artifact/outputs/cases2/blocks.py:42 in rope, code: a, d = z.chunk(2, -1)
        split = torch.ops.aten.split.Tensor(permute_2, 32, -1);  permute_2 = None
        getitem: "f32[2, 8, 128, 32]" = split[0]
        getitem_1: "f32[2, 8, 128, 32]" = split[1];  split = None

        # File: /artifact/outputs/cases2/blocks.py:34 in forward, code: freqs = (self.inv_freq[None, :, None].float() @ pos[:, None, :].float()).transpose(1, 2)
        unsqueeze_1: "f32[1, 32]" = torch.ops.aten.unsqueeze.default(arg1_1, 0);  arg1_1 = None
        unsqueeze_2: "f32[1, 32, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_1, 2);  unsqueeze_1 = None
        expand: "f32[1, 32, 1]" = torch.ops.aten.expand.default(unsqueeze_2, [1, 32, 1]);  unsqueeze_2 = None

        # File: /artifact/outputs/cases2/blocks.py:33 in forward, code: pos = torch.arange(t, device=x.device)[None]
        iota: "i64[128]" = torch.ops.prims.iota.default(128, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze: "i64[1, 128]" = torch.ops.aten.unsqueeze.default(iota, 0);  iota = None

        # File: /artifact/outputs/cases2/blocks.py:34 in forward, code: freqs = (self.inv_freq[None, :, None].float() @ pos[:, None, :].float()).transpose(1, 2)
        unsqueeze_3: "i64[1, 1, 128]" = torch.ops.aten.unsqueeze.default(unsqueeze, 1);  unsqueeze = None
        convert_element_type: "f32[1, 1, 128]" = torch.ops.prims.convert_element_type.default(unsqueeze_3, torch.float32);  unsqueeze_3 = None
        expand_1: "f32[1, 1, 128]" = torch.ops.aten.expand.default(convert_element_type, [1, 1, 128]);  convert_element_type = None
        mul: "f32[1, 32, 128]" = torch.ops.aten.mul.Tensor(expand, expand_1);  expand = expand_1 = None
        permute: "f32[1, 128, 32]" = torch.ops.aten.permute.default(mul, [0, 2, 1]);  mul = None

        # File: /artifact/outputs/cases2/blocks.py:35 in forward, code: emb = torch.cat((freqs, freqs), -1)
        unsqueeze_4: "f32[1, 128, 1, 32]" = torch.ops.aten.unsqueeze.default(permute, 2);  permute = None
        expand_2: "f32[1, 128, 2, 32]" = torch.ops.aten.expand.default(unsqueeze_4, [1, 128, 2, 32]);  unsqueeze_4 = None
        clone: "f32[1, 128, 2, 32]" = torch.ops.aten.clone.default(expand_2, memory_format = torch.contiguous_format);  expand_2 = None
        view_3: "f32[1, 128, 64]" = torch.ops.aten.reshape.default(clone, [1, 128, 64]);  clone = None

        # File: /artifact/outputs/cases2/blocks.py:36 in forward, code: c, s = (emb.cos() * 1.0).unsqueeze(1), (emb.sin() * 1.0).unsqueeze(1)
        cos: "f32[1, 128, 64]" = torch.ops.aten.cos.default(view_3)
        unsqueeze_5: "f32[1, 1, 128, 64]" = torch.ops.aten.unsqueeze.default(cos, 1);  cos = None

        # File: /artifact/outputs/cases2/blocks.py:45 in rope, code: cc, _ = c.chunk(2, -1)
        split_1 = torch.ops.aten.split.Tensor(unsqueeze_5, 32, -1)
        getitem_2: "f32[1, 1, 128, 32]" = split_1[0];  split_1 = None

        # File: /artifact/outputs/cases2/blocks.py:36 in forward, code: c, s = (emb.cos() * 1.0).unsqueeze(1), (emb.sin() * 1.0).unsqueeze(1)
        sin: "f32[1, 128, 64]" = torch.ops.aten.sin.default(view_3);  view_3 = None
        unsqueeze_6: "f32[1, 1, 128, 64]" = torch.ops.aten.unsqueeze.default(sin, 1);  sin = None

        # File: /artifact/outputs/cases2/blocks.py:46 in rope, code: ss, _ = s.chunk(2, -1)
        split_2 = torch.ops.aten.split.Tensor(unsqueeze_6, 32, -1)
        getitem_4: "f32[1, 1, 128, 32]" = split_2[0];  split_2 = None

        # File: /artifact/outputs/cases2/blocks.py:38 in forward, code: k = self.k(x).view(b, t, 4, 64).transpose(1, 2)
        view_7: "f32[256, 512]" = torch.ops.aten.reshape.default(arg0_1, [256, 512])
        permute_3: "f32[512, 256]" = torch.ops.aten.permute.default(arg3_1, [1, 0]);  arg3_1 = None
        mm_1: "f32[256, 256]" = torch.ops.aten.mm.default(view_7, permute_3);  view_7 = permute_3 = None
        view_8: "f32[2, 128, 256]" = torch.ops.aten.reshape.default(mm_1, [2, 128, 256]);  mm_1 = None
        view_9: "f32[2, 128, 4, 64]" = torch.ops.aten.reshape.default(view_8, [2, 128, 4, 64]);  view_8 = None
        permute_4: "f32[2, 4, 128, 64]" = torch.ops.aten.permute.default(view_9, [0, 2, 1, 3]);  view_9 = None

        # File: /artifact/outputs/cases2/blocks.py:42 in rope, code: a, d = z.chunk(2, -1)
        split_3 = torch.ops.aten.split.Tensor(permute_4, 32, -1);  permute_4 = None
        getitem_6: "f32[2, 4, 128, 32]" = split_3[0]
        getitem_7: "f32[2, 4, 128, 32]" = split_3[1];  split_3 = None

        # File: /artifact/outputs/cases2/blocks.py:45 in rope, code: cc, _ = c.chunk(2, -1)
        split_4 = torch.ops.aten.split.Tensor(unsqueeze_5, 32, -1);  unsqueeze_5 = None
        getitem_8: "f32[1, 1, 128, 32]" = split_4[0];  split_4 = None

        # File: /artifact/outputs/cases2/blocks.py:46 in rope, code: ss, _ = s.chunk(2, -1)
        split_5 = torch.ops.aten.split.Tensor(unsqueeze_6, 32, -1);  unsqueeze_6 = None
        getitem_10: "f32[1, 1, 128, 32]" = split_5[0];  split_5 = None

        # File: /artifact/outputs/cases2/blocks.py:47 in rope, code: return torch.cat((a * cc - d * ss, d * cc + a * ss), -1)
        mul_3: "f32[2, 8, 128, 32]" = torch.ops.aten.mul.Tensor(getitem, getitem_2)
        mul_4: "f32[2, 8, 128, 32]" = torch.ops.aten.mul.Tensor(getitem_1, getitem_4)
        sub: "f32[2, 8, 128, 32]" = torch.ops.aten.sub.Tensor(mul_3, mul_4);  mul_3 = mul_4 = None
        mul_5: "f32[2, 8, 128, 32]" = torch.ops.aten.mul.Tensor(getitem_1, getitem_2);  getitem_1 = getitem_2 = None
        mul_6: "f32[2, 8, 128, 32]" = torch.ops.aten.mul.Tensor(getitem, getitem_4);  getitem = getitem_4 = None
        add: "f32[2, 8, 128, 32]" = torch.ops.aten.add.Tensor(mul_5, mul_6);  mul_5 = mul_6 = None
        cat: "f32[2, 8, 128, 64]" = torch.ops.aten.cat.default([sub, add], -1);  sub = add = None

        # File: /artifact/outputs/cases2/blocks.py:52 in forward, code: a = torch.softmax((q @ k.transpose(-1, -2)) * (64 ** -0.5), -1)
        expand_5: "f32[2, 8, 128, 64]" = torch.ops.aten.expand.default(cat, [2, 8, 128, 64]);  cat = None
        view_15: "f32[16, 128, 64]" = torch.ops.aten.reshape.default(expand_5, [16, 128, 64]);  expand_5 = None

        # File: /artifact/outputs/cases2/blocks.py:47 in rope, code: return torch.cat((a * cc - d * ss, d * cc + a * ss), -1)
        mul_7: "f32[2, 4, 128, 32]" = torch.ops.aten.mul.Tensor(getitem_6, getitem_8)
        mul_8: "f32[2, 4, 128, 32]" = torch.ops.aten.mul.Tensor(getitem_7, getitem_10)
        sub_1: "f32[2, 4, 128, 32]" = torch.ops.aten.sub.Tensor(mul_7, mul_8);  mul_7 = mul_8 = None
        mul_9: "f32[2, 4, 128, 32]" = torch.ops.aten.mul.Tensor(getitem_7, getitem_8);  getitem_7 = getitem_8 = None
        mul_10: "f32[2, 4, 128, 32]" = torch.ops.aten.mul.Tensor(getitem_6, getitem_10);  getitem_6 = getitem_10 = None
        add_1: "f32[2, 4, 128, 32]" = torch.ops.aten.add.Tensor(mul_9, mul_10);  mul_9 = mul_10 = None
        cat_1: "f32[2, 4, 128, 64]" = torch.ops.aten.cat.default([sub_1, add_1], -1);  sub_1 = add_1 = None

        # File: /artifact/outputs/cases2/blocks.py:50 in forward, code: k = k[:, :, None].expand(b, 4, 2, t, 64).reshape(b, 8, t, 64)
        unsqueeze_7: "f32[2, 4, 1, 128, 64]" = torch.ops.aten.unsqueeze.default(cat_1, 2);  cat_1 = None
        expand_3: "f32[2, 4, 2, 128, 64]" = torch.ops.aten.expand.default(unsqueeze_7, [2, 4, 2, 128, 64]);  unsqueeze_7 = None
        clone_2: "f32[2, 4, 2, 128, 64]" = torch.ops.aten.clone.default(expand_3, memory_format = torch.contiguous_format);  expand_3 = None
        view_13: "f32[2, 8, 128, 64]" = torch.ops.aten.reshape.default(clone_2, [2, 8, 128, 64]);  clone_2 = None

        # File: /artifact/outputs/cases2/blocks.py:52 in forward, code: a = torch.softmax((q @ k.transpose(-1, -2)) * (64 ** -0.5), -1)
        permute_7: "f32[2, 8, 64, 128]" = torch.ops.aten.permute.default(view_13, [0, 1, 3, 2]);  view_13 = None
        expand_6: "f32[2, 8, 64, 128]" = torch.ops.aten.expand.default(permute_7, [2, 8, 64, 128]);  permute_7 = None
        view_16: "f32[16, 64, 128]" = torch.ops.aten.reshape.default(expand_6, [16, 64, 128]);  expand_6 = None
        bmm: "f32[16, 128, 128]" = torch.ops.aten.bmm.default(view_15, view_16);  view_15 = view_16 = None
        view_17: "f32[2, 8, 128, 128]" = torch.ops.aten.reshape.default(bmm, [2, 8, 128, 128]);  bmm = None

        # No stacktrace found for following nodes
        mul_tensor: "f32[2, 8, 128, 128]" = torch.ops.aten.mul.Tensor(view_17, 0.125)
        eq_tensor: "b8[2, 8, 128, 128]" = torch.ops.aten.eq.Tensor(mul_tensor, mul_tensor)
        abs_default: "f32[2, 8, 128, 128]" = torch.ops.aten.abs.default(mul_tensor)
        ne_scalar: "b8[2, 8, 128, 128]" = torch.ops.aten.ne.Scalar(abs_default, inf);  abs_default = None
        mul_tensor_3: "b8[2, 8, 128, 128]" = torch.ops.aten.mul.Tensor(eq_tensor, ne_scalar);  eq_tensor = ne_scalar = None
        logical_not_default: "b8[2, 8, 128, 128]" = torch.ops.aten.logical_not.default(mul_tensor_3);  mul_tensor_3 = None
        any_dims: "b8[2, 8, 128, 1]" = torch.ops.aten.any.dims(logical_not_default, [-1], True);  logical_not_default = None
        logical_not_default_1: "b8[2, 8, 128, 1]" = torch.ops.aten.logical_not.default(any_dims);  any_dims = None
        mul_tensor_1: "f32[2, 8, 128, 128]" = torch.ops.aten.mul.Tensor(view_17, 1);  view_17 = None
        amax_default: "f32[2, 8, 128, 1]" = torch.ops.aten.amax.default(mul_tensor_1, [-1], True)
        sub_tensor: "f32[2, 8, 128, 128]" = torch.ops.aten.sub.Tensor(mul_tensor_1, amax_default);  mul_tensor_1 = amax_default = None
        mul_tensor_2: "f32[2, 8, 128, 128]" = torch.ops.aten.mul.Tensor(sub_tensor, 0.125);  sub_tensor = None
        amax_default_1: "f32[2, 8, 128, 1]" = torch.ops.aten.amax.default(mul_tensor, [-1], True)
        sub_tensor_1: "f32[2, 8, 128, 128]" = torch.ops.aten.sub.Tensor(mul_tensor, amax_default_1);  mul_tensor = amax_default_1 = None

        # File: /artifact/outputs/cases2/blocks.py:52 in forward, code: a = torch.softmax((q @ k.transpose(-1, -2)) * (64 ** -0.5), -1)
        where_self: "f32[2, 8, 128, 128]" = torch.ops.aten.where.self(logical_not_default_1, mul_tensor_2, sub_tensor_1);  logical_not_default_1 = mul_tensor_2 = sub_tensor_1 = None
        exp: "f32[2, 8, 128, 128]" = torch.ops.aten.exp.default(where_self);  where_self = None
        sum_1: "f32[2, 8, 128, 1]" = torch.ops.aten.sum.dim_IntList(exp, [-1], True)
        div: "f32[2, 8, 128, 128]" = torch.ops.aten.div.Tensor(exp, sum_1);  exp = sum_1 = None

        # File: /artifact/outputs/cases2/blocks.py:53 in forward, code: return self.o((a @ v).transpose(1, 2).reshape(b, t, 512))
        expand_7: "f32[2, 8, 128, 128]" = torch.ops.aten.expand.default(div, [2, 8, 128, 128]);  div = None
        view_18: "f32[16, 128, 128]" = torch.ops.aten.reshape.default(expand_7, [16, 128, 128]);  expand_7 = None

        # File: /artifact/outputs/cases2/blocks.py:39 in forward, code: v = self.v(x).view(b, t, 4, 64).transpose(1, 2)
        view_10: "f32[256, 512]" = torch.ops.aten.reshape.default(arg0_1, [256, 512]);  arg0_1 = None
        permute_5: "f32[512, 256]" = torch.ops.aten.permute.default(arg4_1, [1, 0]);  arg4_1 = None
        mm_2: "f32[256, 256]" = torch.ops.aten.mm.default(view_10, permute_5);  view_10 = permute_5 = None
        view_11: "f32[2, 128, 256]" = torch.ops.aten.reshape.default(mm_2, [2, 128, 256]);  mm_2 = None
        view_12: "f32[2, 128, 4, 64]" = torch.ops.aten.reshape.default(view_11, [2, 128, 4, 64]);  view_11 = None
        permute_6: "f32[2, 4, 128, 64]" = torch.ops.aten.permute.default(view_12, [0, 2, 1, 3]);  view_12 = None

        # File: /artifact/outputs/cases2/blocks.py:51 in forward, code: v = v[:, :, None].expand(b, 4, 2, t, 64).reshape(b, 8, t, 64)
        unsqueeze_8: "f32[2, 4, 1, 128, 64]" = torch.ops.aten.unsqueeze.default(permute_6, 2);  permute_6 = None
        expand_4: "f32[2, 4, 2, 128, 64]" = torch.ops.aten.expand.default(unsqueeze_8, [2, 4, 2, 128, 64]);  unsqueeze_8 = None
        clone_3: "f32[2, 4, 2, 128, 64]" = torch.ops.aten.clone.default(expand_4, memory_format = torch.contiguous_format);  expand_4 = None
        view_14: "f32[2, 8, 128, 64]" = torch.ops.aten.reshape.default(clone_3, [2, 8, 128, 64]);  clone_3 = None

        # File: /artifact/outputs/cases2/blocks.py:53 in forward, code: return self.o((a @ v).transpose(1, 2).reshape(b, t, 512))
        expand_8: "f32[2, 8, 128, 64]" = torch.ops.aten.expand.default(view_14, [2, 8, 128, 64]);  view_14 = None
        view_19: "f32[16, 128, 64]" = torch.ops.aten.reshape.default(expand_8, [16, 128, 64]);  expand_8 = None
        bmm_1: "f32[16, 128, 64]" = torch.ops.aten.bmm.default(view_18, view_19);  view_18 = view_19 = None
        view_20: "f32[2, 8, 128, 64]" = torch.ops.aten.reshape.default(bmm_1, [2, 8, 128, 64]);  bmm_1 = None
        permute_8: "f32[2, 128, 8, 64]" = torch.ops.aten.permute.default(view_20, [0, 2, 1, 3]);  view_20 = None
        clone_4: "f32[2, 128, 8, 64]" = torch.ops.aten.clone.default(permute_8, memory_format = torch.contiguous_format);  permute_8 = None
        view_21: "f32[2, 128, 512]" = torch.ops.aten.reshape.default(clone_4, [2, 128, 512]);  clone_4 = None
        view_22: "f32[256, 512]" = torch.ops.aten.reshape.default(view_21, [256, 512]);  view_21 = None
        permute_9: "f32[512, 512]" = torch.ops.aten.permute.default(arg5_1, [1, 0]);  arg5_1 = None
        mm_3: "f32[256, 512]" = torch.ops.aten.mm.default(view_22, permute_9);  view_22 = permute_9 = None
        view_23: "f32[2, 128, 512]" = torch.ops.aten.reshape.default(mm_3, [2, 128, 512]);  mm_3 = None
        return (view_23,)
