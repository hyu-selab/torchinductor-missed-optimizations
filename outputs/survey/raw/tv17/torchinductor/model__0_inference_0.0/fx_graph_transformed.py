class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[96, 3, 4, 4]", arg1_1: "f32[96]", arg2_1: "f32[1, 3, 224, 224]", arg3_1: "f32[96]", arg4_1: "f32[96]", arg5_1: "f32[96]", arg6_1: "f32[96]", arg7_1: "f32[169, 3]", arg8_1: "i64[2401]", arg9_1: "f32[288, 96]", arg10_1: "f32[96, 96]", arg11_1: "f32[288]", arg12_1: "f32[96]", arg13_1: "f32[96]", arg14_1: "f32[96]", arg15_1: "f32[384, 96]", arg16_1: "f32[384]", arg17_1: "f32[96, 384]", arg18_1: "f32[96]", arg19_1: "f32[96]", arg20_1: "f32[96]", arg21_1: "f32[169, 3]", arg22_1: "i64[2401]", arg23_1: "f32[288, 96]", arg24_1: "f32[96, 96]", arg25_1: "f32[288]", arg26_1: "f32[96]", arg27_1: "f32[96]", arg28_1: "f32[96]", arg29_1: "f32[384, 96]", arg30_1: "f32[384]", arg31_1: "f32[96, 384]", arg32_1: "f32[96]", arg33_1: "f32[384]", arg34_1: "f32[384]", arg35_1: "f32[192, 384]", arg36_1: "f32[192]", arg37_1: "f32[192]", arg38_1: "f32[169, 6]", arg39_1: "i64[2401]", arg40_1: "f32[576, 192]", arg41_1: "f32[192, 192]", arg42_1: "f32[576]", arg43_1: "f32[192]", arg44_1: "f32[192]", arg45_1: "f32[192]", arg46_1: "f32[768, 192]", arg47_1: "f32[768]", arg48_1: "f32[192, 768]", arg49_1: "f32[192]", arg50_1: "f32[192]", arg51_1: "f32[192]", arg52_1: "f32[169, 6]", arg53_1: "i64[2401]", arg54_1: "f32[576, 192]", arg55_1: "f32[192, 192]", arg56_1: "f32[576]", arg57_1: "f32[192]", arg58_1: "f32[192]", arg59_1: "f32[192]", arg60_1: "f32[768, 192]", arg61_1: "f32[768]", arg62_1: "f32[192, 768]", arg63_1: "f32[192]", arg64_1: "f32[768]", arg65_1: "f32[768]", arg66_1: "f32[384, 768]", arg67_1: "f32[384]", arg68_1: "f32[384]", arg69_1: "f32[169, 12]", arg70_1: "i64[2401]", arg71_1: "f32[1152, 384]", arg72_1: "f32[384, 384]", arg73_1: "f32[1152]", arg74_1: "f32[384]", arg75_1: "f32[384]", arg76_1: "f32[384]", arg77_1: "f32[1536, 384]", arg78_1: "f32[1536]", arg79_1: "f32[384, 1536]", arg80_1: "f32[384]", arg81_1: "f32[384]", arg82_1: "f32[384]", arg83_1: "f32[169, 12]", arg84_1: "i64[2401]", arg85_1: "f32[1152, 384]", arg86_1: "f32[384, 384]", arg87_1: "f32[1152]", arg88_1: "f32[384]", arg89_1: "f32[384]", arg90_1: "f32[384]", arg91_1: "f32[1536, 384]", arg92_1: "f32[1536]", arg93_1: "f32[384, 1536]", arg94_1: "f32[384]", arg95_1: "f32[384]", arg96_1: "f32[384]", arg97_1: "f32[169, 12]", arg98_1: "i64[2401]", arg99_1: "f32[1152, 384]", arg100_1: "f32[384, 384]", arg101_1: "f32[1152]", arg102_1: "f32[384]", arg103_1: "f32[384]", arg104_1: "f32[384]", arg105_1: "f32[1536, 384]", arg106_1: "f32[1536]", arg107_1: "f32[384, 1536]", arg108_1: "f32[384]", arg109_1: "f32[384]", arg110_1: "f32[384]", arg111_1: "f32[169, 12]", arg112_1: "i64[2401]", arg113_1: "f32[1152, 384]", arg114_1: "f32[384, 384]", arg115_1: "f32[1152]", arg116_1: "f32[384]", arg117_1: "f32[384]", arg118_1: "f32[384]", arg119_1: "f32[1536, 384]", arg120_1: "f32[1536]", arg121_1: "f32[384, 1536]", arg122_1: "f32[384]", arg123_1: "f32[384]", arg124_1: "f32[384]", arg125_1: "f32[169, 12]", arg126_1: "i64[2401]", arg127_1: "f32[1152, 384]", arg128_1: "f32[384, 384]", arg129_1: "f32[1152]", arg130_1: "f32[384]", arg131_1: "f32[384]", arg132_1: "f32[384]", arg133_1: "f32[1536, 384]", arg134_1: "f32[1536]", arg135_1: "f32[384, 1536]", arg136_1: "f32[384]", arg137_1: "f32[384]", arg138_1: "f32[384]", arg139_1: "f32[169, 12]", arg140_1: "i64[2401]", arg141_1: "f32[1152, 384]", arg142_1: "f32[384, 384]", arg143_1: "f32[1152]", arg144_1: "f32[384]", arg145_1: "f32[384]", arg146_1: "f32[384]", arg147_1: "f32[1536, 384]", arg148_1: "f32[1536]", arg149_1: "f32[384, 1536]", arg150_1: "f32[384]", arg151_1: "f32[1536]", arg152_1: "f32[1536]", arg153_1: "f32[768, 1536]", arg154_1: "f32[768]", arg155_1: "f32[768]", arg156_1: "f32[169, 24]", arg157_1: "i64[2401]", arg158_1: "f32[2304, 768]", arg159_1: "f32[768, 768]", arg160_1: "f32[2304]", arg161_1: "f32[768]", arg162_1: "f32[768]", arg163_1: "f32[768]", arg164_1: "f32[3072, 768]", arg165_1: "f32[3072]", arg166_1: "f32[768, 3072]", arg167_1: "f32[768]", arg168_1: "f32[768]", arg169_1: "f32[768]", arg170_1: "f32[169, 24]", arg171_1: "i64[2401]", arg172_1: "f32[2304, 768]", arg173_1: "f32[768, 768]", arg174_1: "f32[2304]", arg175_1: "f32[768]", arg176_1: "f32[768]", arg177_1: "f32[768]", arg178_1: "f32[3072, 768]", arg179_1: "f32[3072]", arg180_1: "f32[768, 3072]", arg181_1: "f32[768]", arg182_1: "f32[768]", arg183_1: "f32[768]", arg184_1: "f32[1000, 768]", arg185_1: "f32[1000]"):
        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:608 in forward, code: x = self.features(x)
        convolution: "f32[1, 96, 56, 56]" = torch.ops.aten.convolution.default(arg2_1, arg0_1, arg1_1, [4, 4], [0, 0], [1, 1], False, [0, 0], 1);  arg2_1 = arg0_1 = arg1_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:321 in forward, code: return torch.permute(x, self.dims)
        permute: "f32[1, 56, 56, 96]" = torch.ops.aten.permute.default(convolution, [0, 2, 3, 1]);  convolution = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:608 in forward, code: x = self.features(x)
        clone: "f32[1, 56, 56, 96]" = torch.ops.aten.clone.default(permute, memory_format = torch.contiguous_format);  permute = None
        var_mean = torch.ops.aten.var_mean.correction(clone, [3], correction = 0, keepdim = True)
        getitem: "f32[1, 56, 56, 1]" = var_mean[0]
        getitem_1: "f32[1, 56, 56, 1]" = var_mean[1];  var_mean = None
        sub: "f32[1, 56, 56, 96]" = torch.ops.aten.sub.Tensor(clone, getitem_1);  clone = getitem_1 = None
        add: "f32[1, 56, 56, 1]" = torch.ops.aten.add.Tensor(getitem, 1e-05);  getitem = None
        rsqrt: "f32[1, 56, 56, 1]" = torch.ops.aten.rsqrt.default(add);  add = None
        mul: "f32[1, 56, 56, 96]" = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = rsqrt = None
        mul_1: "f32[1, 56, 56, 96]" = torch.ops.aten.mul.Tensor(mul, arg3_1);  mul = arg3_1 = None
        add_1: "f32[1, 56, 56, 96]" = torch.ops.aten.add.Tensor(mul_1, arg4_1);  mul_1 = arg4_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:453 in forward, code: x = x + self.stochastic_depth(self.attn(self.norm1(x)))
        var_mean_1 = torch.ops.aten.var_mean.correction(add_1, [3], correction = 0, keepdim = True)
        getitem_2: "f32[1, 56, 56, 1]" = var_mean_1[0]
        getitem_3: "f32[1, 56, 56, 1]" = var_mean_1[1];  var_mean_1 = None
        sub_1: "f32[1, 56, 56, 96]" = torch.ops.aten.sub.Tensor(add_1, getitem_3);  getitem_3 = None
        add_2: "f32[1, 56, 56, 1]" = torch.ops.aten.add.Tensor(getitem_2, 1e-05);  getitem_2 = None
        rsqrt_1: "f32[1, 56, 56, 1]" = torch.ops.aten.rsqrt.default(add_2);  add_2 = None
        mul_2: "f32[1, 56, 56, 96]" = torch.ops.aten.mul.Tensor(sub_1, rsqrt_1);  sub_1 = rsqrt_1 = None
        mul_3: "f32[1, 56, 56, 96]" = torch.ops.aten.mul.Tensor(mul_2, arg5_1);  mul_2 = arg5_1 = None
        add_3: "f32[1, 56, 56, 96]" = torch.ops.aten.add.Tensor(mul_3, arg6_1);  mul_3 = arg6_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:171 in shifted_window_attention, code: x = x.view(B, pad_H // window_size[0], window_size[0], pad_W // window_size[1], window_size[1], C)
        view_1: "f32[1, 8, 7, 8, 7, 96]" = torch.ops.aten.reshape.default(add_3, [1, 8, 7, 8, 7, 96]);  add_3 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:172 in shifted_window_attention, code: x = x.permute(0, 1, 3, 2, 4, 5).reshape(B * num_windows, window_size[0] * window_size[1], C)  # B*nW, Ws*Ws, C
        permute_2: "f32[1, 8, 8, 7, 7, 96]" = torch.ops.aten.permute.default(view_1, [0, 1, 3, 2, 4, 5]);  view_1 = None
        clone_2: "f32[1, 8, 8, 7, 7, 96]" = torch.ops.aten.clone.default(permute_2, memory_format = torch.contiguous_format);  permute_2 = None
        view_2: "f32[64, 49, 96]" = torch.ops.aten.reshape.default(clone_2, [64, 49, 96]);  clone_2 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:179 in shifted_window_attention, code: qkv = F.linear(x, qkv_weight, qkv_bias)
        view_3: "f32[3136, 96]" = torch.ops.aten.reshape.default(view_2, [3136, 96]);  view_2 = None
        permute_3: "f32[96, 288]" = torch.ops.aten.permute.default(arg9_1, [1, 0]);  arg9_1 = None
        mm_default_45: "f32[3136, 288]" = torch.ops.aten.mm.default(view_3, permute_3);  view_3 = permute_3 = None
        add_tensor_45: "f32[3136, 288]" = torch.ops.aten.add.Tensor(arg11_1, mm_default_45);  arg11_1 = mm_default_45 = None
        view_4: "f32[64, 49, 288]" = torch.ops.aten.reshape.default(add_tensor_45, [64, 49, 288]);  add_tensor_45 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:180 in shifted_window_attention, code: qkv = qkv.reshape(x.size(0), x.size(1), 3, num_heads, C // num_heads).permute(2, 0, 3, 1, 4)
        view_5: "f32[64, 49, 3, 3, 32]" = torch.ops.aten.reshape.default(view_4, [64, 49, 3, 3, 32]);  view_4 = None
        permute_4: "f32[3, 64, 3, 49, 32]" = torch.ops.aten.permute.default(view_5, [2, 0, 3, 1, 4]);  view_5 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:181 in shifted_window_attention, code: q, k, v = qkv[0], qkv[1], qkv[2]
        select: "f32[64, 3, 49, 32]" = torch.ops.aten.select.int(permute_4, 0, 0)

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:188 in shifted_window_attention, code: q = q * (C // num_heads) ** -0.5
        mul_4: "f32[64, 3, 49, 32]" = torch.ops.aten.mul.Tensor(select, 0.1767766952966369);  select = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:189 in shifted_window_attention, code: attn = q.matmul(k.transpose(-2, -1))
        expand: "f32[64, 3, 49, 32]" = torch.ops.aten.expand.default(mul_4, [64, 3, 49, 32]);  mul_4 = None
        clone_3: "f32[64, 3, 49, 32]" = torch.ops.aten.clone.default(expand, memory_format = torch.contiguous_format);  expand = None
        view_6: "f32[192, 49, 32]" = torch.ops.aten.reshape.default(clone_3, [192, 49, 32]);  clone_3 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:181 in shifted_window_attention, code: q, k, v = qkv[0], qkv[1], qkv[2]
        select_1: "f32[64, 3, 49, 32]" = torch.ops.aten.select.int(permute_4, 0, 1)

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:189 in shifted_window_attention, code: attn = q.matmul(k.transpose(-2, -1))
        permute_5: "f32[64, 3, 32, 49]" = torch.ops.aten.permute.default(select_1, [0, 1, 3, 2]);  select_1 = None
        expand_1: "f32[64, 3, 32, 49]" = torch.ops.aten.expand.default(permute_5, [64, 3, 32, 49]);  permute_5 = None
        clone_4: "f32[64, 3, 32, 49]" = torch.ops.aten.clone.default(expand_1, memory_format = torch.contiguous_format);  expand_1 = None
        view_7: "f32[192, 32, 49]" = torch.ops.aten.reshape.default(clone_4, [192, 32, 49]);  clone_4 = None
        bmm: "f32[192, 49, 49]" = torch.ops.aten.bmm.default(view_6, view_7);  view_6 = view_7 = None
        view_8: "f32[64, 3, 49, 49]" = torch.ops.aten.reshape.default(bmm, [64, 3, 49, 49]);  bmm = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:53 in _get_relative_position_bias, code: relative_position_bias = relative_position_bias_table[relative_position_index]  # type: ignore[index]
        index: "f32[2401, 3]" = torch.ops.aten.index.Tensor(arg7_1, [arg8_1]);  arg7_1 = arg8_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:54 in _get_relative_position_bias, code: relative_position_bias = relative_position_bias.view(N, N, -1)
        view: "f32[49, 49, 3]" = torch.ops.aten.reshape.default(index, [49, 49, -1]);  index = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:55 in _get_relative_position_bias, code: relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous().unsqueeze(0)
        permute_1: "f32[3, 49, 49]" = torch.ops.aten.permute.default(view, [2, 0, 1]);  view = None
        clone_1: "f32[3, 49, 49]" = torch.ops.aten.clone.default(permute_1, memory_format = torch.contiguous_format);  permute_1 = None
        unsqueeze: "f32[1, 3, 49, 49]" = torch.ops.aten.unsqueeze.default(clone_1, 0);  clone_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:191 in shifted_window_attention, code: attn = attn + relative_position_bias
        add_4: "f32[64, 3, 49, 49]" = torch.ops.aten.add.Tensor(view_8, unsqueeze);  view_8 = unsqueeze = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_11 = torch.ops.prims.prepare_softmax_online.default(add_4, -1)

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:211 in shifted_window_attention, code: attn = F.softmax(attn, dim=-1)
        getitem_80: "f32[64, 3, 49, 1]" = prepare_softmax_online_default_11[0]
        getitem_81: "f32[64, 3, 49, 1]" = prepare_softmax_online_default_11[1];  prepare_softmax_online_default_11 = None
        sub_tensor_11: "f32[64, 3, 49, 49]" = torch.ops.aten.sub.Tensor(add_4, getitem_80);  add_4 = getitem_80 = None
        exp_default_11: "f32[64, 3, 49, 49]" = torch.ops.aten.exp.default(sub_tensor_11);  sub_tensor_11 = None
        div: "f32[64, 3, 49, 49]" = torch.ops.aten.div.Tensor(exp_default_11, getitem_81);  exp_default_11 = getitem_81 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:214 in shifted_window_attention, code: x = attn.matmul(v).transpose(1, 2).reshape(x.size(0), x.size(1), C)
        expand_2: "f32[64, 3, 49, 49]" = torch.ops.aten.expand.default(div, [64, 3, 49, 49]);  div = None
        view_9: "f32[192, 49, 49]" = torch.ops.aten.reshape.default(expand_2, [192, 49, 49]);  expand_2 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:181 in shifted_window_attention, code: q, k, v = qkv[0], qkv[1], qkv[2]
        select_2: "f32[64, 3, 49, 32]" = torch.ops.aten.select.int(permute_4, 0, 2);  permute_4 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:214 in shifted_window_attention, code: x = attn.matmul(v).transpose(1, 2).reshape(x.size(0), x.size(1), C)
        expand_3: "f32[64, 3, 49, 32]" = torch.ops.aten.expand.default(select_2, [64, 3, 49, 32]);  select_2 = None
        clone_5: "f32[64, 3, 49, 32]" = torch.ops.aten.clone.default(expand_3, memory_format = torch.contiguous_format);  expand_3 = None
        view_10: "f32[192, 49, 32]" = torch.ops.aten.reshape.default(clone_5, [192, 49, 32]);  clone_5 = None
        bmm_1: "f32[192, 49, 32]" = torch.ops.aten.bmm.default(view_9, view_10);  view_9 = view_10 = None
        view_11: "f32[64, 3, 49, 32]" = torch.ops.aten.reshape.default(bmm_1, [64, 3, 49, 32]);  bmm_1 = None
        permute_6: "f32[64, 49, 3, 32]" = torch.ops.aten.permute.default(view_11, [0, 2, 1, 3]);  view_11 = None
        clone_6: "f32[64, 49, 3, 32]" = torch.ops.aten.clone.default(permute_6, memory_format = torch.contiguous_format);  permute_6 = None
        view_12: "f32[64, 49, 96]" = torch.ops.aten.reshape.default(clone_6, [64, 49, 96]);  clone_6 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:215 in shifted_window_attention, code: x = F.linear(x, proj_weight, proj_bias)
        view_13: "f32[3136, 96]" = torch.ops.aten.reshape.default(view_12, [3136, 96]);  view_12 = None
        permute_7: "f32[96, 96]" = torch.ops.aten.permute.default(arg10_1, [1, 0]);  arg10_1 = None
        mm_default_44: "f32[3136, 96]" = torch.ops.aten.mm.default(view_13, permute_7);  view_13 = permute_7 = None
        add_tensor_44: "f32[3136, 96]" = torch.ops.aten.add.Tensor(arg12_1, mm_default_44);  arg12_1 = mm_default_44 = None
        view_14: "f32[64, 49, 96]" = torch.ops.aten.reshape.default(add_tensor_44, [64, 49, 96]);  add_tensor_44 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:219 in shifted_window_attention, code: x = x.view(B, pad_H // window_size[0], pad_W // window_size[1], window_size[0], window_size[1], C)
        view_15: "f32[1, 8, 8, 7, 7, 96]" = torch.ops.aten.reshape.default(view_14, [1, 8, 8, 7, 7, 96]);  view_14 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:220 in shifted_window_attention, code: x = x.permute(0, 1, 3, 2, 4, 5).reshape(B, pad_H, pad_W, C)
        permute_8: "f32[1, 8, 7, 8, 7, 96]" = torch.ops.aten.permute.default(view_15, [0, 1, 3, 2, 4, 5]);  view_15 = None
        clone_7: "f32[1, 8, 7, 8, 7, 96]" = torch.ops.aten.clone.default(permute_8, memory_format = torch.contiguous_format);  permute_8 = None
        view_16: "f32[1, 56, 56, 96]" = torch.ops.aten.reshape.default(clone_7, [1, 56, 56, 96]);  clone_7 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:453 in forward, code: x = x + self.stochastic_depth(self.attn(self.norm1(x)))
        add_5: "f32[1, 56, 56, 96]" = torch.ops.aten.add.Tensor(add_1, view_16);  add_1 = view_16 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:454 in forward, code: x = x + self.stochastic_depth(self.mlp(self.norm2(x)))
        var_mean_2 = torch.ops.aten.var_mean.correction(add_5, [3], correction = 0, keepdim = True)
        getitem_4: "f32[1, 56, 56, 1]" = var_mean_2[0]
        getitem_5: "f32[1, 56, 56, 1]" = var_mean_2[1];  var_mean_2 = None
        sub_3: "f32[1, 56, 56, 96]" = torch.ops.aten.sub.Tensor(add_5, getitem_5);  getitem_5 = None
        add_6: "f32[1, 56, 56, 1]" = torch.ops.aten.add.Tensor(getitem_4, 1e-05);  getitem_4 = None
        rsqrt_2: "f32[1, 56, 56, 1]" = torch.ops.aten.rsqrt.default(add_6);  add_6 = None
        mul_5: "f32[1, 56, 56, 96]" = torch.ops.aten.mul.Tensor(sub_3, rsqrt_2);  sub_3 = rsqrt_2 = None
        mul_6: "f32[1, 56, 56, 96]" = torch.ops.aten.mul.Tensor(mul_5, arg13_1);  mul_5 = arg13_1 = None
        add_7: "f32[1, 56, 56, 96]" = torch.ops.aten.add.Tensor(mul_6, arg14_1);  mul_6 = arg14_1 = None
        view_17: "f32[3136, 96]" = torch.ops.aten.reshape.default(add_7, [3136, 96]);  add_7 = None
        permute_9: "f32[96, 384]" = torch.ops.aten.permute.default(arg15_1, [1, 0]);  arg15_1 = None
        mm_default_43: "f32[3136, 384]" = torch.ops.aten.mm.default(view_17, permute_9);  view_17 = permute_9 = None
        add_tensor_43: "f32[3136, 384]" = torch.ops.aten.add.Tensor(arg16_1, mm_default_43);  arg16_1 = mm_default_43 = None
        view_18: "f32[1, 56, 56, 384]" = torch.ops.aten.reshape.default(add_tensor_43, [1, 56, 56, 384]);  add_tensor_43 = None
        mul_7: "f32[1, 56, 56, 384]" = torch.ops.aten.mul.Tensor(view_18, 0.5)
        mul_8: "f32[1, 56, 56, 384]" = torch.ops.aten.mul.Tensor(view_18, 0.7071067811865476);  view_18 = None
        erf: "f32[1, 56, 56, 384]" = torch.ops.aten.erf.default(mul_8);  mul_8 = None
        add_8: "f32[1, 56, 56, 384]" = torch.ops.aten.add.Tensor(erf, 1);  erf = None
        mul_9: "f32[1, 56, 56, 384]" = torch.ops.aten.mul.Tensor(mul_7, add_8);  mul_7 = add_8 = None
        view_19: "f32[3136, 384]" = torch.ops.aten.reshape.default(mul_9, [3136, 384]);  mul_9 = None
        permute_10: "f32[384, 96]" = torch.ops.aten.permute.default(arg17_1, [1, 0]);  arg17_1 = None
        mm_default_42: "f32[3136, 96]" = torch.ops.aten.mm.default(view_19, permute_10);  view_19 = permute_10 = None
        add_tensor_42: "f32[3136, 96]" = torch.ops.aten.add.Tensor(arg18_1, mm_default_42);  arg18_1 = mm_default_42 = None
        view_20: "f32[1, 56, 56, 96]" = torch.ops.aten.reshape.default(add_tensor_42, [1, 56, 56, 96]);  add_tensor_42 = None
        add_9: "f32[1, 56, 56, 96]" = torch.ops.aten.add.Tensor(add_5, view_20);  add_5 = view_20 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:453 in forward, code: x = x + self.stochastic_depth(self.attn(self.norm1(x)))
        var_mean_3 = torch.ops.aten.var_mean.correction(add_9, [3], correction = 0, keepdim = True)
        getitem_6: "f32[1, 56, 56, 1]" = var_mean_3[0]
        getitem_7: "f32[1, 56, 56, 1]" = var_mean_3[1];  var_mean_3 = None
        sub_4: "f32[1, 56, 56, 96]" = torch.ops.aten.sub.Tensor(add_9, getitem_7);  getitem_7 = None
        add_10: "f32[1, 56, 56, 1]" = torch.ops.aten.add.Tensor(getitem_6, 1e-05);  getitem_6 = None
        rsqrt_3: "f32[1, 56, 56, 1]" = torch.ops.aten.rsqrt.default(add_10);  add_10 = None
        mul_10: "f32[1, 56, 56, 96]" = torch.ops.aten.mul.Tensor(sub_4, rsqrt_3);  sub_4 = rsqrt_3 = None
        mul_11: "f32[1, 56, 56, 96]" = torch.ops.aten.mul.Tensor(mul_10, arg19_1);  mul_10 = arg19_1 = None
        add_11: "f32[1, 56, 56, 96]" = torch.ops.aten.add.Tensor(mul_11, arg20_1);  mul_11 = arg20_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:167 in shifted_window_attention, code: x = torch.roll(x, shifts=(-shift_size[0], -shift_size[1]), dims=(1, 2))
        iota: "i64[56]" = torch.ops.prims.iota.default(56, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        add_12: "i64[56]" = torch.ops.aten.add.Tensor(iota, 3);  iota = None
        fmod: "i64[56]" = torch.ops.aten.fmod.Scalar(add_12, 56);  add_12 = None
        index_2: "f32[1, 56, 56, 96]" = torch.ops.aten.index.Tensor(add_11, [None, fmod]);  add_11 = fmod = None
        iota_1: "i64[56]" = torch.ops.prims.iota.default(56, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        add_13: "i64[56]" = torch.ops.aten.add.Tensor(iota_1, 3);  iota_1 = None
        fmod_1: "i64[56]" = torch.ops.aten.fmod.Scalar(add_13, 56);  add_13 = None
        index_3: "f32[1, 56, 56, 96]" = torch.ops.aten.index.Tensor(index_2, [None, None, fmod_1]);  index_2 = fmod_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:171 in shifted_window_attention, code: x = x.view(B, pad_H // window_size[0], window_size[0], pad_W // window_size[1], window_size[1], C)
        view_22: "f32[1, 8, 7, 8, 7, 96]" = torch.ops.aten.reshape.default(index_3, [1, 8, 7, 8, 7, 96]);  index_3 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:172 in shifted_window_attention, code: x = x.permute(0, 1, 3, 2, 4, 5).reshape(B * num_windows, window_size[0] * window_size[1], C)  # B*nW, Ws*Ws, C
        permute_12: "f32[1, 8, 8, 7, 7, 96]" = torch.ops.aten.permute.default(view_22, [0, 1, 3, 2, 4, 5]);  view_22 = None
        clone_9: "f32[1, 8, 8, 7, 7, 96]" = torch.ops.aten.clone.default(permute_12, memory_format = torch.contiguous_format);  permute_12 = None
        view_23: "f32[64, 49, 96]" = torch.ops.aten.reshape.default(clone_9, [64, 49, 96]);  clone_9 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:179 in shifted_window_attention, code: qkv = F.linear(x, qkv_weight, qkv_bias)
        view_24: "f32[3136, 96]" = torch.ops.aten.reshape.default(view_23, [3136, 96]);  view_23 = None
        permute_13: "f32[96, 288]" = torch.ops.aten.permute.default(arg23_1, [1, 0]);  arg23_1 = None
        mm_default_41: "f32[3136, 288]" = torch.ops.aten.mm.default(view_24, permute_13);  view_24 = permute_13 = None
        add_tensor_41: "f32[3136, 288]" = torch.ops.aten.add.Tensor(arg25_1, mm_default_41);  arg25_1 = mm_default_41 = None
        view_25: "f32[64, 49, 288]" = torch.ops.aten.reshape.default(add_tensor_41, [64, 49, 288]);  add_tensor_41 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:180 in shifted_window_attention, code: qkv = qkv.reshape(x.size(0), x.size(1), 3, num_heads, C // num_heads).permute(2, 0, 3, 1, 4)
        view_26: "f32[64, 49, 3, 3, 32]" = torch.ops.aten.reshape.default(view_25, [64, 49, 3, 3, 32]);  view_25 = None
        permute_14: "f32[3, 64, 3, 49, 32]" = torch.ops.aten.permute.default(view_26, [2, 0, 3, 1, 4]);  view_26 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:181 in shifted_window_attention, code: q, k, v = qkv[0], qkv[1], qkv[2]
        select_3: "f32[64, 3, 49, 32]" = torch.ops.aten.select.int(permute_14, 0, 0)

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:188 in shifted_window_attention, code: q = q * (C // num_heads) ** -0.5
        mul_12: "f32[64, 3, 49, 32]" = torch.ops.aten.mul.Tensor(select_3, 0.1767766952966369);  select_3 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:189 in shifted_window_attention, code: attn = q.matmul(k.transpose(-2, -1))
        expand_4: "f32[64, 3, 49, 32]" = torch.ops.aten.expand.default(mul_12, [64, 3, 49, 32]);  mul_12 = None
        clone_10: "f32[64, 3, 49, 32]" = torch.ops.aten.clone.default(expand_4, memory_format = torch.contiguous_format);  expand_4 = None
        view_27: "f32[192, 49, 32]" = torch.ops.aten.reshape.default(clone_10, [192, 49, 32]);  clone_10 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:181 in shifted_window_attention, code: q, k, v = qkv[0], qkv[1], qkv[2]
        select_4: "f32[64, 3, 49, 32]" = torch.ops.aten.select.int(permute_14, 0, 1)

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:189 in shifted_window_attention, code: attn = q.matmul(k.transpose(-2, -1))
        permute_15: "f32[64, 3, 32, 49]" = torch.ops.aten.permute.default(select_4, [0, 1, 3, 2]);  select_4 = None
        expand_5: "f32[64, 3, 32, 49]" = torch.ops.aten.expand.default(permute_15, [64, 3, 32, 49]);  permute_15 = None
        clone_11: "f32[64, 3, 32, 49]" = torch.ops.aten.clone.default(expand_5, memory_format = torch.contiguous_format);  expand_5 = None
        view_28: "f32[192, 32, 49]" = torch.ops.aten.reshape.default(clone_11, [192, 32, 49]);  clone_11 = None
        bmm_2: "f32[192, 49, 49]" = torch.ops.aten.bmm.default(view_27, view_28);  view_27 = view_28 = None
        view_29: "f32[64, 3, 49, 49]" = torch.ops.aten.reshape.default(bmm_2, [64, 3, 49, 49]);  bmm_2 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:53 in _get_relative_position_bias, code: relative_position_bias = relative_position_bias_table[relative_position_index]  # type: ignore[index]
        index_1: "f32[2401, 3]" = torch.ops.aten.index.Tensor(arg21_1, [arg22_1]);  arg21_1 = arg22_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:54 in _get_relative_position_bias, code: relative_position_bias = relative_position_bias.view(N, N, -1)
        view_21: "f32[49, 49, 3]" = torch.ops.aten.reshape.default(index_1, [49, 49, -1]);  index_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:55 in _get_relative_position_bias, code: relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous().unsqueeze(0)
        permute_11: "f32[3, 49, 49]" = torch.ops.aten.permute.default(view_21, [2, 0, 1]);  view_21 = None
        clone_8: "f32[3, 49, 49]" = torch.ops.aten.clone.default(permute_11, memory_format = torch.contiguous_format);  permute_11 = None
        unsqueeze_1: "f32[1, 3, 49, 49]" = torch.ops.aten.unsqueeze.default(clone_8, 0);  clone_8 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:191 in shifted_window_attention, code: attn = attn + relative_position_bias
        add_14: "f32[64, 3, 49, 49]" = torch.ops.aten.add.Tensor(view_29, unsqueeze_1);  view_29 = unsqueeze_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:207 in shifted_window_attention, code: attn = attn.view(x.size(0) // num_windows, num_windows, num_heads, x.size(1), x.size(1))
        view_34: "f32[1, 64, 3, 49, 49]" = torch.ops.aten.reshape.default(add_14, [1, 64, 3, 49, 49]);  add_14 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:195 in shifted_window_attention, code: attn_mask = x.new_zeros((pad_H, pad_W))
        full: "f32[56, 56]" = torch.ops.aten.full.default([56, 56], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:201 in shifted_window_attention, code: attn_mask[h[0] : h[1], w[0] : w[1]] = count
        slice_3: "f32[49, 56]" = torch.ops.aten.slice.Tensor(full, 0, 0, -7);  slice_3 = None
        full_default: "f32[49, 49]" = torch.ops.aten.full.default([49, 49], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # No stacktrace found for following nodes
        slice_tensor: "f32[49, 56]" = torch.ops.aten.slice.Tensor(full, 0, 0, -7)
        slice_scatter_default: "f32[49, 56]" = torch.ops.aten.slice_scatter.default(slice_tensor, full_default, 1, 0, -7);  slice_tensor = full_default = None
        slice_scatter_default_1: "f32[56, 56]" = torch.ops.aten.slice_scatter.default(full, slice_scatter_default, 0, 0, -7);  full = slice_scatter_default = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:201 in shifted_window_attention, code: attn_mask[h[0] : h[1], w[0] : w[1]] = count
        slice_11: "f32[49, 56]" = torch.ops.aten.slice.Tensor(slice_scatter_default_1, 0, 0, -7);  slice_11 = None
        full_default_1: "f32[49, 4]" = torch.ops.aten.full.default([49, 4], 1, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # No stacktrace found for following nodes
        slice_tensor_1: "f32[49, 56]" = torch.ops.aten.slice.Tensor(slice_scatter_default_1, 0, 0, -7)
        slice_scatter_default_2: "f32[49, 56]" = torch.ops.aten.slice_scatter.default(slice_tensor_1, full_default_1, 1, -7, -3);  slice_tensor_1 = full_default_1 = None
        slice_scatter_default_3: "f32[56, 56]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_1, slice_scatter_default_2, 0, 0, -7);  slice_scatter_default_1 = slice_scatter_default_2 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:201 in shifted_window_attention, code: attn_mask[h[0] : h[1], w[0] : w[1]] = count
        slice_19: "f32[49, 56]" = torch.ops.aten.slice.Tensor(slice_scatter_default_3, 0, 0, -7);  slice_19 = None
        full_default_2: "f32[49, 3]" = torch.ops.aten.full.default([49, 3], 2, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # No stacktrace found for following nodes
        slice_tensor_2: "f32[49, 56]" = torch.ops.aten.slice.Tensor(slice_scatter_default_3, 0, 0, -7)
        slice_scatter_default_4: "f32[49, 56]" = torch.ops.aten.slice_scatter.default(slice_tensor_2, full_default_2, 1, -3, 9223372036854775807);  slice_tensor_2 = full_default_2 = None
        slice_scatter_default_5: "f32[56, 56]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_3, slice_scatter_default_4, 0, 0, -7);  slice_scatter_default_3 = slice_scatter_default_4 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:201 in shifted_window_attention, code: attn_mask[h[0] : h[1], w[0] : w[1]] = count
        slice_27: "f32[4, 56]" = torch.ops.aten.slice.Tensor(slice_scatter_default_5, 0, -7, -3);  slice_27 = None
        full_default_3: "f32[4, 49]" = torch.ops.aten.full.default([4, 49], 3, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # No stacktrace found for following nodes
        slice_tensor_3: "f32[4, 56]" = torch.ops.aten.slice.Tensor(slice_scatter_default_5, 0, -7, -3)
        slice_scatter_default_6: "f32[4, 56]" = torch.ops.aten.slice_scatter.default(slice_tensor_3, full_default_3, 1, 0, -7);  slice_tensor_3 = full_default_3 = None
        slice_scatter_default_7: "f32[56, 56]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_5, slice_scatter_default_6, 0, -7, -3);  slice_scatter_default_5 = slice_scatter_default_6 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:201 in shifted_window_attention, code: attn_mask[h[0] : h[1], w[0] : w[1]] = count
        slice_35: "f32[4, 56]" = torch.ops.aten.slice.Tensor(slice_scatter_default_7, 0, -7, -3);  slice_35 = None
        full_default_4: "f32[4, 4]" = torch.ops.aten.full.default([4, 4], 4, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # No stacktrace found for following nodes
        slice_tensor_4: "f32[4, 56]" = torch.ops.aten.slice.Tensor(slice_scatter_default_7, 0, -7, -3)
        slice_scatter_default_8: "f32[4, 56]" = torch.ops.aten.slice_scatter.default(slice_tensor_4, full_default_4, 1, -7, -3);  slice_tensor_4 = full_default_4 = None
        slice_scatter_default_9: "f32[56, 56]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_7, slice_scatter_default_8, 0, -7, -3);  slice_scatter_default_7 = slice_scatter_default_8 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:201 in shifted_window_attention, code: attn_mask[h[0] : h[1], w[0] : w[1]] = count
        slice_43: "f32[4, 56]" = torch.ops.aten.slice.Tensor(slice_scatter_default_9, 0, -7, -3);  slice_43 = None
        full_default_5: "f32[4, 3]" = torch.ops.aten.full.default([4, 3], 5, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # No stacktrace found for following nodes
        slice_tensor_5: "f32[4, 56]" = torch.ops.aten.slice.Tensor(slice_scatter_default_9, 0, -7, -3)
        slice_scatter_default_10: "f32[4, 56]" = torch.ops.aten.slice_scatter.default(slice_tensor_5, full_default_5, 1, -3, 9223372036854775807);  slice_tensor_5 = full_default_5 = None
        slice_scatter_default_11: "f32[56, 56]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_9, slice_scatter_default_10, 0, -7, -3);  slice_scatter_default_9 = slice_scatter_default_10 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:201 in shifted_window_attention, code: attn_mask[h[0] : h[1], w[0] : w[1]] = count
        slice_51: "f32[3, 56]" = torch.ops.aten.slice.Tensor(slice_scatter_default_11, 0, -3, 9223372036854775807);  slice_51 = None
        full_default_6: "f32[3, 49]" = torch.ops.aten.full.default([3, 49], 6, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # No stacktrace found for following nodes
        slice_tensor_6: "f32[3, 56]" = torch.ops.aten.slice.Tensor(slice_scatter_default_11, 0, -3, 9223372036854775807)
        slice_scatter_default_12: "f32[3, 56]" = torch.ops.aten.slice_scatter.default(slice_tensor_6, full_default_6, 1, 0, -7);  slice_tensor_6 = full_default_6 = None
        slice_scatter_default_13: "f32[56, 56]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_11, slice_scatter_default_12, 0, -3, 9223372036854775807);  slice_scatter_default_11 = slice_scatter_default_12 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:201 in shifted_window_attention, code: attn_mask[h[0] : h[1], w[0] : w[1]] = count
        slice_59: "f32[3, 56]" = torch.ops.aten.slice.Tensor(slice_scatter_default_13, 0, -3, 9223372036854775807);  slice_59 = None
        full_default_7: "f32[3, 4]" = torch.ops.aten.full.default([3, 4], 7, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # No stacktrace found for following nodes
        slice_tensor_7: "f32[3, 56]" = torch.ops.aten.slice.Tensor(slice_scatter_default_13, 0, -3, 9223372036854775807)
        slice_scatter_default_14: "f32[3, 56]" = torch.ops.aten.slice_scatter.default(slice_tensor_7, full_default_7, 1, -7, -3);  slice_tensor_7 = full_default_7 = None
        slice_scatter_default_15: "f32[56, 56]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_13, slice_scatter_default_14, 0, -3, 9223372036854775807);  slice_scatter_default_13 = slice_scatter_default_14 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:201 in shifted_window_attention, code: attn_mask[h[0] : h[1], w[0] : w[1]] = count
        slice_67: "f32[3, 56]" = torch.ops.aten.slice.Tensor(slice_scatter_default_15, 0, -3, 9223372036854775807);  slice_67 = None
        full_default_8: "f32[3, 3]" = torch.ops.aten.full.default([3, 3], 8, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # No stacktrace found for following nodes
        slice_tensor_8: "f32[3, 56]" = torch.ops.aten.slice.Tensor(slice_scatter_default_15, 0, -3, 9223372036854775807)
        slice_scatter_default_16: "f32[3, 56]" = torch.ops.aten.slice_scatter.default(slice_tensor_8, full_default_8, 1, -3, 9223372036854775807);  slice_tensor_8 = full_default_8 = None
        slice_scatter_default_17: "f32[56, 56]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_15, slice_scatter_default_16, 0, -3, 9223372036854775807);  slice_scatter_default_15 = slice_scatter_default_16 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:204 in shifted_window_attention, code: attn_mask = attn_mask.permute(0, 2, 1, 3).reshape(num_windows, window_size[0] * window_size[1])
        view_32: "f32[8, 7, 8, 7]" = torch.ops.aten.reshape.default(slice_scatter_default_17, [8, 7, 8, 7]);  slice_scatter_default_17 = None
        permute_17: "f32[8, 8, 7, 7]" = torch.ops.aten.permute.default(view_32, [0, 2, 1, 3]);  view_32 = None
        clone_12: "f32[8, 8, 7, 7]" = torch.ops.aten.clone.default(permute_17, memory_format = torch.contiguous_format);  permute_17 = None
        view_33: "f32[64, 49]" = torch.ops.aten.reshape.default(clone_12, [64, 49]);  clone_12 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:205 in shifted_window_attention, code: attn_mask = attn_mask.unsqueeze(1) - attn_mask.unsqueeze(2)
        unsqueeze_2: "f32[64, 1, 49]" = torch.ops.aten.unsqueeze.default(view_33, 1)
        unsqueeze_3: "f32[64, 49, 1]" = torch.ops.aten.unsqueeze.default(view_33, 2);  view_33 = None
        sub_5: "f32[64, 49, 49]" = torch.ops.aten.sub.Tensor(unsqueeze_2, unsqueeze_3);  unsqueeze_2 = unsqueeze_3 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:206 in shifted_window_attention, code: attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        eq: "b8[64, 49, 49]" = torch.ops.aten.eq.Scalar(sub_5, 0)
        full_default_10: "f32[]" = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        ne: "b8[64, 49, 49]" = torch.ops.aten.ne.Scalar(sub_5, 0)
        full_default_9: "f32[]" = torch.ops.aten.full.default([], -100.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where: "f32[64, 49, 49]" = torch.ops.aten.where.self(ne, full_default_9, sub_5);  ne = full_default_9 = sub_5 = None
        where_1: "f32[64, 49, 49]" = torch.ops.aten.where.self(eq, full_default_10, where);  eq = full_default_10 = where = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:208 in shifted_window_attention, code: attn = attn + attn_mask.unsqueeze(1).unsqueeze(0)
        unsqueeze_4: "f32[64, 1, 49, 49]" = torch.ops.aten.unsqueeze.default(where_1, 1);  where_1 = None
        unsqueeze_5: "f32[1, 64, 1, 49, 49]" = torch.ops.aten.unsqueeze.default(unsqueeze_4, 0);  unsqueeze_4 = None
        add_15: "f32[1, 64, 3, 49, 49]" = torch.ops.aten.add.Tensor(view_34, unsqueeze_5);  view_34 = unsqueeze_5 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:209 in shifted_window_attention, code: attn = attn.view(-1, num_heads, x.size(1), x.size(1))
        view_35: "f32[64, 3, 49, 49]" = torch.ops.aten.reshape.default(add_15, [-1, 3, 49, 49]);  add_15 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_10 = torch.ops.prims.prepare_softmax_online.default(view_35, -1)

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:211 in shifted_window_attention, code: attn = F.softmax(attn, dim=-1)
        getitem_78: "f32[64, 3, 49, 1]" = prepare_softmax_online_default_10[0]
        getitem_79: "f32[64, 3, 49, 1]" = prepare_softmax_online_default_10[1];  prepare_softmax_online_default_10 = None
        sub_tensor_10: "f32[64, 3, 49, 49]" = torch.ops.aten.sub.Tensor(view_35, getitem_78);  view_35 = getitem_78 = None
        exp_default_10: "f32[64, 3, 49, 49]" = torch.ops.aten.exp.default(sub_tensor_10);  sub_tensor_10 = None
        div_1: "f32[64, 3, 49, 49]" = torch.ops.aten.div.Tensor(exp_default_10, getitem_79);  exp_default_10 = getitem_79 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:214 in shifted_window_attention, code: x = attn.matmul(v).transpose(1, 2).reshape(x.size(0), x.size(1), C)
        expand_6: "f32[64, 3, 49, 49]" = torch.ops.aten.expand.default(div_1, [64, 3, 49, 49]);  div_1 = None
        view_36: "f32[192, 49, 49]" = torch.ops.aten.reshape.default(expand_6, [192, 49, 49]);  expand_6 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:181 in shifted_window_attention, code: q, k, v = qkv[0], qkv[1], qkv[2]
        select_5: "f32[64, 3, 49, 32]" = torch.ops.aten.select.int(permute_14, 0, 2);  permute_14 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:214 in shifted_window_attention, code: x = attn.matmul(v).transpose(1, 2).reshape(x.size(0), x.size(1), C)
        expand_7: "f32[64, 3, 49, 32]" = torch.ops.aten.expand.default(select_5, [64, 3, 49, 32]);  select_5 = None
        clone_13: "f32[64, 3, 49, 32]" = torch.ops.aten.clone.default(expand_7, memory_format = torch.contiguous_format);  expand_7 = None
        view_37: "f32[192, 49, 32]" = torch.ops.aten.reshape.default(clone_13, [192, 49, 32]);  clone_13 = None
        bmm_3: "f32[192, 49, 32]" = torch.ops.aten.bmm.default(view_36, view_37);  view_36 = view_37 = None
        view_38: "f32[64, 3, 49, 32]" = torch.ops.aten.reshape.default(bmm_3, [64, 3, 49, 32]);  bmm_3 = None
        permute_18: "f32[64, 49, 3, 32]" = torch.ops.aten.permute.default(view_38, [0, 2, 1, 3]);  view_38 = None
        clone_14: "f32[64, 49, 3, 32]" = torch.ops.aten.clone.default(permute_18, memory_format = torch.contiguous_format);  permute_18 = None
        view_39: "f32[64, 49, 96]" = torch.ops.aten.reshape.default(clone_14, [64, 49, 96]);  clone_14 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:215 in shifted_window_attention, code: x = F.linear(x, proj_weight, proj_bias)
        view_40: "f32[3136, 96]" = torch.ops.aten.reshape.default(view_39, [3136, 96]);  view_39 = None
        permute_19: "f32[96, 96]" = torch.ops.aten.permute.default(arg24_1, [1, 0]);  arg24_1 = None
        mm_default_40: "f32[3136, 96]" = torch.ops.aten.mm.default(view_40, permute_19);  view_40 = permute_19 = None
        add_tensor_40: "f32[3136, 96]" = torch.ops.aten.add.Tensor(arg26_1, mm_default_40);  arg26_1 = mm_default_40 = None
        view_41: "f32[64, 49, 96]" = torch.ops.aten.reshape.default(add_tensor_40, [64, 49, 96]);  add_tensor_40 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:219 in shifted_window_attention, code: x = x.view(B, pad_H // window_size[0], pad_W // window_size[1], window_size[0], window_size[1], C)
        view_42: "f32[1, 8, 8, 7, 7, 96]" = torch.ops.aten.reshape.default(view_41, [1, 8, 8, 7, 7, 96]);  view_41 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:220 in shifted_window_attention, code: x = x.permute(0, 1, 3, 2, 4, 5).reshape(B, pad_H, pad_W, C)
        permute_20: "f32[1, 8, 7, 8, 7, 96]" = torch.ops.aten.permute.default(view_42, [0, 1, 3, 2, 4, 5]);  view_42 = None
        clone_15: "f32[1, 8, 7, 8, 7, 96]" = torch.ops.aten.clone.default(permute_20, memory_format = torch.contiguous_format);  permute_20 = None
        view_43: "f32[1, 56, 56, 96]" = torch.ops.aten.reshape.default(clone_15, [1, 56, 56, 96]);  clone_15 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:224 in shifted_window_attention, code: x = torch.roll(x, shifts=(shift_size[0], shift_size[1]), dims=(1, 2))
        iota_2: "i64[56]" = torch.ops.prims.iota.default(56, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        add_16: "i64[56]" = torch.ops.aten.add.Tensor(iota_2, 53);  iota_2 = None
        fmod_2: "i64[56]" = torch.ops.aten.fmod.Scalar(add_16, 56);  add_16 = None
        index_4: "f32[1, 56, 56, 96]" = torch.ops.aten.index.Tensor(view_43, [None, fmod_2]);  view_43 = fmod_2 = None
        iota_3: "i64[56]" = torch.ops.prims.iota.default(56, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        add_17: "i64[56]" = torch.ops.aten.add.Tensor(iota_3, 53);  iota_3 = None
        fmod_3: "i64[56]" = torch.ops.aten.fmod.Scalar(add_17, 56);  add_17 = None
        index_5: "f32[1, 56, 56, 96]" = torch.ops.aten.index.Tensor(index_4, [None, None, fmod_3]);  index_4 = fmod_3 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:453 in forward, code: x = x + self.stochastic_depth(self.attn(self.norm1(x)))
        add_18: "f32[1, 56, 56, 96]" = torch.ops.aten.add.Tensor(add_9, index_5);  add_9 = index_5 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:454 in forward, code: x = x + self.stochastic_depth(self.mlp(self.norm2(x)))
        var_mean_4 = torch.ops.aten.var_mean.correction(add_18, [3], correction = 0, keepdim = True)
        getitem_8: "f32[1, 56, 56, 1]" = var_mean_4[0]
        getitem_9: "f32[1, 56, 56, 1]" = var_mean_4[1];  var_mean_4 = None
        sub_7: "f32[1, 56, 56, 96]" = torch.ops.aten.sub.Tensor(add_18, getitem_9);  getitem_9 = None
        add_19: "f32[1, 56, 56, 1]" = torch.ops.aten.add.Tensor(getitem_8, 1e-05);  getitem_8 = None
        rsqrt_4: "f32[1, 56, 56, 1]" = torch.ops.aten.rsqrt.default(add_19);  add_19 = None
        mul_13: "f32[1, 56, 56, 96]" = torch.ops.aten.mul.Tensor(sub_7, rsqrt_4);  sub_7 = rsqrt_4 = None
        mul_14: "f32[1, 56, 56, 96]" = torch.ops.aten.mul.Tensor(mul_13, arg27_1);  mul_13 = arg27_1 = None
        add_20: "f32[1, 56, 56, 96]" = torch.ops.aten.add.Tensor(mul_14, arg28_1);  mul_14 = arg28_1 = None
        view_44: "f32[3136, 96]" = torch.ops.aten.reshape.default(add_20, [3136, 96]);  add_20 = None
        permute_21: "f32[96, 384]" = torch.ops.aten.permute.default(arg29_1, [1, 0]);  arg29_1 = None
        mm_default_39: "f32[3136, 384]" = torch.ops.aten.mm.default(view_44, permute_21);  view_44 = permute_21 = None
        add_tensor_39: "f32[3136, 384]" = torch.ops.aten.add.Tensor(arg30_1, mm_default_39);  arg30_1 = mm_default_39 = None
        view_45: "f32[1, 56, 56, 384]" = torch.ops.aten.reshape.default(add_tensor_39, [1, 56, 56, 384]);  add_tensor_39 = None
        mul_15: "f32[1, 56, 56, 384]" = torch.ops.aten.mul.Tensor(view_45, 0.5)
        mul_16: "f32[1, 56, 56, 384]" = torch.ops.aten.mul.Tensor(view_45, 0.7071067811865476);  view_45 = None
        erf_1: "f32[1, 56, 56, 384]" = torch.ops.aten.erf.default(mul_16);  mul_16 = None
        add_21: "f32[1, 56, 56, 384]" = torch.ops.aten.add.Tensor(erf_1, 1);  erf_1 = None
        mul_17: "f32[1, 56, 56, 384]" = torch.ops.aten.mul.Tensor(mul_15, add_21);  mul_15 = add_21 = None
        view_46: "f32[3136, 384]" = torch.ops.aten.reshape.default(mul_17, [3136, 384]);  mul_17 = None
        permute_22: "f32[384, 96]" = torch.ops.aten.permute.default(arg31_1, [1, 0]);  arg31_1 = None
        mm_default_38: "f32[3136, 96]" = torch.ops.aten.mm.default(view_46, permute_22);  view_46 = permute_22 = None
        add_tensor_38: "f32[3136, 96]" = torch.ops.aten.add.Tensor(arg32_1, mm_default_38);  arg32_1 = mm_default_38 = None
        view_47: "f32[1, 56, 56, 96]" = torch.ops.aten.reshape.default(add_tensor_38, [1, 56, 56, 96]);  add_tensor_38 = None
        add_22: "f32[1, 56, 56, 96]" = torch.ops.aten.add.Tensor(add_18, view_47);  add_18 = view_47 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:38 in _patch_merging_pad, code: x0 = x[..., 0::2, 0::2, :]  # ... H/2 W/2 C
        slice_70: "f32[1, 28, 56, 96]" = torch.ops.aten.slice.Tensor(add_22, 1, 0, 9223372036854775807, 2)
        slice_71: "f32[1, 28, 28, 96]" = torch.ops.aten.slice.Tensor(slice_70, 2, 0, 9223372036854775807, 2);  slice_70 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:39 in _patch_merging_pad, code: x1 = x[..., 1::2, 0::2, :]  # ... H/2 W/2 C
        slice_72: "f32[1, 28, 56, 96]" = torch.ops.aten.slice.Tensor(add_22, 1, 1, 9223372036854775807, 2)
        slice_73: "f32[1, 28, 28, 96]" = torch.ops.aten.slice.Tensor(slice_72, 2, 0, 9223372036854775807, 2);  slice_72 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:40 in _patch_merging_pad, code: x2 = x[..., 0::2, 1::2, :]  # ... H/2 W/2 C
        slice_74: "f32[1, 28, 56, 96]" = torch.ops.aten.slice.Tensor(add_22, 1, 0, 9223372036854775807, 2)
        slice_75: "f32[1, 28, 28, 96]" = torch.ops.aten.slice.Tensor(slice_74, 2, 1, 9223372036854775807, 2);  slice_74 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:41 in _patch_merging_pad, code: x3 = x[..., 1::2, 1::2, :]  # ... H/2 W/2 C
        slice_76: "f32[1, 28, 56, 96]" = torch.ops.aten.slice.Tensor(add_22, 1, 1, 9223372036854775807, 2);  add_22 = None
        slice_77: "f32[1, 28, 28, 96]" = torch.ops.aten.slice.Tensor(slice_76, 2, 1, 9223372036854775807, 2);  slice_76 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:42 in _patch_merging_pad, code: x = torch.cat([x0, x1, x2, x3], -1)  # ... H/2 W/2 4*C
        cat: "f32[1, 28, 28, 384]" = torch.ops.aten.cat.default([slice_71, slice_73, slice_75, slice_77], -1);  slice_71 = slice_73 = slice_75 = slice_77 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:84 in forward, code: x = self.norm(x)
        var_mean_5 = torch.ops.aten.var_mean.correction(cat, [3], correction = 0, keepdim = True)
        getitem_10: "f32[1, 28, 28, 1]" = var_mean_5[0]
        getitem_11: "f32[1, 28, 28, 1]" = var_mean_5[1];  var_mean_5 = None
        sub_8: "f32[1, 28, 28, 384]" = torch.ops.aten.sub.Tensor(cat, getitem_11);  cat = getitem_11 = None
        add_23: "f32[1, 28, 28, 1]" = torch.ops.aten.add.Tensor(getitem_10, 1e-05);  getitem_10 = None
        rsqrt_5: "f32[1, 28, 28, 1]" = torch.ops.aten.rsqrt.default(add_23);  add_23 = None
        mul_18: "f32[1, 28, 28, 384]" = torch.ops.aten.mul.Tensor(sub_8, rsqrt_5);  sub_8 = rsqrt_5 = None
        mul_19: "f32[1, 28, 28, 384]" = torch.ops.aten.mul.Tensor(mul_18, arg33_1);  mul_18 = arg33_1 = None
        add_24: "f32[1, 28, 28, 384]" = torch.ops.aten.add.Tensor(mul_19, arg34_1);  mul_19 = arg34_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:85 in forward, code: x = self.reduction(x)  # ... H/2 W/2 2*C
        view_48: "f32[784, 384]" = torch.ops.aten.reshape.default(add_24, [784, 384]);  add_24 = None
        permute_23: "f32[384, 192]" = torch.ops.aten.permute.default(arg35_1, [1, 0]);  arg35_1 = None
        mm: "f32[784, 192]" = torch.ops.aten.mm.default(view_48, permute_23);  view_48 = permute_23 = None
        view_49: "f32[1, 28, 28, 192]" = torch.ops.aten.reshape.default(mm, [1, 28, 28, 192]);  mm = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:453 in forward, code: x = x + self.stochastic_depth(self.attn(self.norm1(x)))
        var_mean_6 = torch.ops.aten.var_mean.correction(view_49, [3], correction = 0, keepdim = True)
        getitem_12: "f32[1, 28, 28, 1]" = var_mean_6[0]
        getitem_13: "f32[1, 28, 28, 1]" = var_mean_6[1];  var_mean_6 = None
        sub_9: "f32[1, 28, 28, 192]" = torch.ops.aten.sub.Tensor(view_49, getitem_13);  getitem_13 = None
        add_25: "f32[1, 28, 28, 1]" = torch.ops.aten.add.Tensor(getitem_12, 1e-05);  getitem_12 = None
        rsqrt_6: "f32[1, 28, 28, 1]" = torch.ops.aten.rsqrt.default(add_25);  add_25 = None
        mul_20: "f32[1, 28, 28, 192]" = torch.ops.aten.mul.Tensor(sub_9, rsqrt_6);  sub_9 = rsqrt_6 = None
        mul_21: "f32[1, 28, 28, 192]" = torch.ops.aten.mul.Tensor(mul_20, arg36_1);  mul_20 = arg36_1 = None
        add_26: "f32[1, 28, 28, 192]" = torch.ops.aten.add.Tensor(mul_21, arg37_1);  mul_21 = arg37_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:171 in shifted_window_attention, code: x = x.view(B, pad_H // window_size[0], window_size[0], pad_W // window_size[1], window_size[1], C)
        view_51: "f32[1, 4, 7, 4, 7, 192]" = torch.ops.aten.reshape.default(add_26, [1, 4, 7, 4, 7, 192]);  add_26 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:172 in shifted_window_attention, code: x = x.permute(0, 1, 3, 2, 4, 5).reshape(B * num_windows, window_size[0] * window_size[1], C)  # B*nW, Ws*Ws, C
        permute_25: "f32[1, 4, 4, 7, 7, 192]" = torch.ops.aten.permute.default(view_51, [0, 1, 3, 2, 4, 5]);  view_51 = None
        clone_17: "f32[1, 4, 4, 7, 7, 192]" = torch.ops.aten.clone.default(permute_25, memory_format = torch.contiguous_format);  permute_25 = None
        view_52: "f32[16, 49, 192]" = torch.ops.aten.reshape.default(clone_17, [16, 49, 192]);  clone_17 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:179 in shifted_window_attention, code: qkv = F.linear(x, qkv_weight, qkv_bias)
        view_53: "f32[784, 192]" = torch.ops.aten.reshape.default(view_52, [784, 192]);  view_52 = None
        permute_26: "f32[192, 576]" = torch.ops.aten.permute.default(arg40_1, [1, 0]);  arg40_1 = None
        mm_default_37: "f32[784, 576]" = torch.ops.aten.mm.default(view_53, permute_26);  view_53 = permute_26 = None
        add_tensor_37: "f32[784, 576]" = torch.ops.aten.add.Tensor(arg42_1, mm_default_37);  arg42_1 = mm_default_37 = None
        view_54: "f32[16, 49, 576]" = torch.ops.aten.reshape.default(add_tensor_37, [16, 49, 576]);  add_tensor_37 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:180 in shifted_window_attention, code: qkv = qkv.reshape(x.size(0), x.size(1), 3, num_heads, C // num_heads).permute(2, 0, 3, 1, 4)
        view_55: "f32[16, 49, 3, 6, 32]" = torch.ops.aten.reshape.default(view_54, [16, 49, 3, 6, 32]);  view_54 = None
        permute_27: "f32[3, 16, 6, 49, 32]" = torch.ops.aten.permute.default(view_55, [2, 0, 3, 1, 4]);  view_55 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:181 in shifted_window_attention, code: q, k, v = qkv[0], qkv[1], qkv[2]
        select_6: "f32[16, 6, 49, 32]" = torch.ops.aten.select.int(permute_27, 0, 0)

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:188 in shifted_window_attention, code: q = q * (C // num_heads) ** -0.5
        mul_22: "f32[16, 6, 49, 32]" = torch.ops.aten.mul.Tensor(select_6, 0.1767766952966369);  select_6 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:189 in shifted_window_attention, code: attn = q.matmul(k.transpose(-2, -1))
        expand_8: "f32[16, 6, 49, 32]" = torch.ops.aten.expand.default(mul_22, [16, 6, 49, 32]);  mul_22 = None
        clone_18: "f32[16, 6, 49, 32]" = torch.ops.aten.clone.default(expand_8, memory_format = torch.contiguous_format);  expand_8 = None
        view_56: "f32[96, 49, 32]" = torch.ops.aten.reshape.default(clone_18, [96, 49, 32]);  clone_18 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:181 in shifted_window_attention, code: q, k, v = qkv[0], qkv[1], qkv[2]
        select_7: "f32[16, 6, 49, 32]" = torch.ops.aten.select.int(permute_27, 0, 1)

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:189 in shifted_window_attention, code: attn = q.matmul(k.transpose(-2, -1))
        permute_28: "f32[16, 6, 32, 49]" = torch.ops.aten.permute.default(select_7, [0, 1, 3, 2]);  select_7 = None
        expand_9: "f32[16, 6, 32, 49]" = torch.ops.aten.expand.default(permute_28, [16, 6, 32, 49]);  permute_28 = None
        clone_19: "f32[16, 6, 32, 49]" = torch.ops.aten.clone.default(expand_9, memory_format = torch.contiguous_format);  expand_9 = None
        view_57: "f32[96, 32, 49]" = torch.ops.aten.reshape.default(clone_19, [96, 32, 49]);  clone_19 = None
        bmm_4: "f32[96, 49, 49]" = torch.ops.aten.bmm.default(view_56, view_57);  view_56 = view_57 = None
        view_58: "f32[16, 6, 49, 49]" = torch.ops.aten.reshape.default(bmm_4, [16, 6, 49, 49]);  bmm_4 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:53 in _get_relative_position_bias, code: relative_position_bias = relative_position_bias_table[relative_position_index]  # type: ignore[index]
        index_6: "f32[2401, 6]" = torch.ops.aten.index.Tensor(arg38_1, [arg39_1]);  arg38_1 = arg39_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:54 in _get_relative_position_bias, code: relative_position_bias = relative_position_bias.view(N, N, -1)
        view_50: "f32[49, 49, 6]" = torch.ops.aten.reshape.default(index_6, [49, 49, -1]);  index_6 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:55 in _get_relative_position_bias, code: relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous().unsqueeze(0)
        permute_24: "f32[6, 49, 49]" = torch.ops.aten.permute.default(view_50, [2, 0, 1]);  view_50 = None
        clone_16: "f32[6, 49, 49]" = torch.ops.aten.clone.default(permute_24, memory_format = torch.contiguous_format);  permute_24 = None
        unsqueeze_6: "f32[1, 6, 49, 49]" = torch.ops.aten.unsqueeze.default(clone_16, 0);  clone_16 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:191 in shifted_window_attention, code: attn = attn + relative_position_bias
        add_27: "f32[16, 6, 49, 49]" = torch.ops.aten.add.Tensor(view_58, unsqueeze_6);  view_58 = unsqueeze_6 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_9 = torch.ops.prims.prepare_softmax_online.default(add_27, -1)

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:211 in shifted_window_attention, code: attn = F.softmax(attn, dim=-1)
        getitem_76: "f32[16, 6, 49, 1]" = prepare_softmax_online_default_9[0]
        getitem_77: "f32[16, 6, 49, 1]" = prepare_softmax_online_default_9[1];  prepare_softmax_online_default_9 = None
        sub_tensor_9: "f32[16, 6, 49, 49]" = torch.ops.aten.sub.Tensor(add_27, getitem_76);  add_27 = getitem_76 = None
        exp_default_9: "f32[16, 6, 49, 49]" = torch.ops.aten.exp.default(sub_tensor_9);  sub_tensor_9 = None
        div_2: "f32[16, 6, 49, 49]" = torch.ops.aten.div.Tensor(exp_default_9, getitem_77);  exp_default_9 = getitem_77 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:214 in shifted_window_attention, code: x = attn.matmul(v).transpose(1, 2).reshape(x.size(0), x.size(1), C)
        expand_10: "f32[16, 6, 49, 49]" = torch.ops.aten.expand.default(div_2, [16, 6, 49, 49]);  div_2 = None
        view_59: "f32[96, 49, 49]" = torch.ops.aten.reshape.default(expand_10, [96, 49, 49]);  expand_10 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:181 in shifted_window_attention, code: q, k, v = qkv[0], qkv[1], qkv[2]
        select_8: "f32[16, 6, 49, 32]" = torch.ops.aten.select.int(permute_27, 0, 2);  permute_27 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:214 in shifted_window_attention, code: x = attn.matmul(v).transpose(1, 2).reshape(x.size(0), x.size(1), C)
        expand_11: "f32[16, 6, 49, 32]" = torch.ops.aten.expand.default(select_8, [16, 6, 49, 32]);  select_8 = None
        clone_20: "f32[16, 6, 49, 32]" = torch.ops.aten.clone.default(expand_11, memory_format = torch.contiguous_format);  expand_11 = None
        view_60: "f32[96, 49, 32]" = torch.ops.aten.reshape.default(clone_20, [96, 49, 32]);  clone_20 = None
        bmm_5: "f32[96, 49, 32]" = torch.ops.aten.bmm.default(view_59, view_60);  view_59 = view_60 = None
        view_61: "f32[16, 6, 49, 32]" = torch.ops.aten.reshape.default(bmm_5, [16, 6, 49, 32]);  bmm_5 = None
        permute_29: "f32[16, 49, 6, 32]" = torch.ops.aten.permute.default(view_61, [0, 2, 1, 3]);  view_61 = None
        clone_21: "f32[16, 49, 6, 32]" = torch.ops.aten.clone.default(permute_29, memory_format = torch.contiguous_format);  permute_29 = None
        view_62: "f32[16, 49, 192]" = torch.ops.aten.reshape.default(clone_21, [16, 49, 192]);  clone_21 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:215 in shifted_window_attention, code: x = F.linear(x, proj_weight, proj_bias)
        view_63: "f32[784, 192]" = torch.ops.aten.reshape.default(view_62, [784, 192]);  view_62 = None
        permute_30: "f32[192, 192]" = torch.ops.aten.permute.default(arg41_1, [1, 0]);  arg41_1 = None
        mm_default_36: "f32[784, 192]" = torch.ops.aten.mm.default(view_63, permute_30);  view_63 = permute_30 = None
        add_tensor_36: "f32[784, 192]" = torch.ops.aten.add.Tensor(arg43_1, mm_default_36);  arg43_1 = mm_default_36 = None
        view_64: "f32[16, 49, 192]" = torch.ops.aten.reshape.default(add_tensor_36, [16, 49, 192]);  add_tensor_36 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:219 in shifted_window_attention, code: x = x.view(B, pad_H // window_size[0], pad_W // window_size[1], window_size[0], window_size[1], C)
        view_65: "f32[1, 4, 4, 7, 7, 192]" = torch.ops.aten.reshape.default(view_64, [1, 4, 4, 7, 7, 192]);  view_64 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:220 in shifted_window_attention, code: x = x.permute(0, 1, 3, 2, 4, 5).reshape(B, pad_H, pad_W, C)
        permute_31: "f32[1, 4, 7, 4, 7, 192]" = torch.ops.aten.permute.default(view_65, [0, 1, 3, 2, 4, 5]);  view_65 = None
        clone_22: "f32[1, 4, 7, 4, 7, 192]" = torch.ops.aten.clone.default(permute_31, memory_format = torch.contiguous_format);  permute_31 = None
        view_66: "f32[1, 28, 28, 192]" = torch.ops.aten.reshape.default(clone_22, [1, 28, 28, 192]);  clone_22 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:453 in forward, code: x = x + self.stochastic_depth(self.attn(self.norm1(x)))
        add_28: "f32[1, 28, 28, 192]" = torch.ops.aten.add.Tensor(view_49, view_66);  view_49 = view_66 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:454 in forward, code: x = x + self.stochastic_depth(self.mlp(self.norm2(x)))
        var_mean_7 = torch.ops.aten.var_mean.correction(add_28, [3], correction = 0, keepdim = True)
        getitem_14: "f32[1, 28, 28, 1]" = var_mean_7[0]
        getitem_15: "f32[1, 28, 28, 1]" = var_mean_7[1];  var_mean_7 = None
        sub_11: "f32[1, 28, 28, 192]" = torch.ops.aten.sub.Tensor(add_28, getitem_15);  getitem_15 = None
        add_29: "f32[1, 28, 28, 1]" = torch.ops.aten.add.Tensor(getitem_14, 1e-05);  getitem_14 = None
        rsqrt_7: "f32[1, 28, 28, 1]" = torch.ops.aten.rsqrt.default(add_29);  add_29 = None
        mul_23: "f32[1, 28, 28, 192]" = torch.ops.aten.mul.Tensor(sub_11, rsqrt_7);  sub_11 = rsqrt_7 = None
        mul_24: "f32[1, 28, 28, 192]" = torch.ops.aten.mul.Tensor(mul_23, arg44_1);  mul_23 = arg44_1 = None
        add_30: "f32[1, 28, 28, 192]" = torch.ops.aten.add.Tensor(mul_24, arg45_1);  mul_24 = arg45_1 = None
        view_67: "f32[784, 192]" = torch.ops.aten.reshape.default(add_30, [784, 192]);  add_30 = None
        permute_32: "f32[192, 768]" = torch.ops.aten.permute.default(arg46_1, [1, 0]);  arg46_1 = None
        mm_default_35: "f32[784, 768]" = torch.ops.aten.mm.default(view_67, permute_32);  view_67 = permute_32 = None
        add_tensor_35: "f32[784, 768]" = torch.ops.aten.add.Tensor(arg47_1, mm_default_35);  arg47_1 = mm_default_35 = None
        view_68: "f32[1, 28, 28, 768]" = torch.ops.aten.reshape.default(add_tensor_35, [1, 28, 28, 768]);  add_tensor_35 = None
        mul_25: "f32[1, 28, 28, 768]" = torch.ops.aten.mul.Tensor(view_68, 0.5)
        mul_26: "f32[1, 28, 28, 768]" = torch.ops.aten.mul.Tensor(view_68, 0.7071067811865476);  view_68 = None
        erf_2: "f32[1, 28, 28, 768]" = torch.ops.aten.erf.default(mul_26);  mul_26 = None
        add_31: "f32[1, 28, 28, 768]" = torch.ops.aten.add.Tensor(erf_2, 1);  erf_2 = None
        mul_27: "f32[1, 28, 28, 768]" = torch.ops.aten.mul.Tensor(mul_25, add_31);  mul_25 = add_31 = None
        view_69: "f32[784, 768]" = torch.ops.aten.reshape.default(mul_27, [784, 768]);  mul_27 = None
        permute_33: "f32[768, 192]" = torch.ops.aten.permute.default(arg48_1, [1, 0]);  arg48_1 = None
        mm_default_34: "f32[784, 192]" = torch.ops.aten.mm.default(view_69, permute_33);  view_69 = permute_33 = None
        add_tensor_34: "f32[784, 192]" = torch.ops.aten.add.Tensor(arg49_1, mm_default_34);  arg49_1 = mm_default_34 = None
        view_70: "f32[1, 28, 28, 192]" = torch.ops.aten.reshape.default(add_tensor_34, [1, 28, 28, 192]);  add_tensor_34 = None
        add_32: "f32[1, 28, 28, 192]" = torch.ops.aten.add.Tensor(add_28, view_70);  add_28 = view_70 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:453 in forward, code: x = x + self.stochastic_depth(self.attn(self.norm1(x)))
        var_mean_8 = torch.ops.aten.var_mean.correction(add_32, [3], correction = 0, keepdim = True)
        getitem_16: "f32[1, 28, 28, 1]" = var_mean_8[0]
        getitem_17: "f32[1, 28, 28, 1]" = var_mean_8[1];  var_mean_8 = None
        sub_12: "f32[1, 28, 28, 192]" = torch.ops.aten.sub.Tensor(add_32, getitem_17);  getitem_17 = None
        add_33: "f32[1, 28, 28, 1]" = torch.ops.aten.add.Tensor(getitem_16, 1e-05);  getitem_16 = None
        rsqrt_8: "f32[1, 28, 28, 1]" = torch.ops.aten.rsqrt.default(add_33);  add_33 = None
        mul_28: "f32[1, 28, 28, 192]" = torch.ops.aten.mul.Tensor(sub_12, rsqrt_8);  sub_12 = rsqrt_8 = None
        mul_29: "f32[1, 28, 28, 192]" = torch.ops.aten.mul.Tensor(mul_28, arg50_1);  mul_28 = arg50_1 = None
        add_34: "f32[1, 28, 28, 192]" = torch.ops.aten.add.Tensor(mul_29, arg51_1);  mul_29 = arg51_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:167 in shifted_window_attention, code: x = torch.roll(x, shifts=(-shift_size[0], -shift_size[1]), dims=(1, 2))
        iota_4: "i64[28]" = torch.ops.prims.iota.default(28, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        add_35: "i64[28]" = torch.ops.aten.add.Tensor(iota_4, 3);  iota_4 = None
        fmod_4: "i64[28]" = torch.ops.aten.fmod.Scalar(add_35, 28);  add_35 = None
        index_8: "f32[1, 28, 28, 192]" = torch.ops.aten.index.Tensor(add_34, [None, fmod_4]);  add_34 = fmod_4 = None
        iota_5: "i64[28]" = torch.ops.prims.iota.default(28, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        add_36: "i64[28]" = torch.ops.aten.add.Tensor(iota_5, 3);  iota_5 = None
        fmod_5: "i64[28]" = torch.ops.aten.fmod.Scalar(add_36, 28);  add_36 = None
        index_9: "f32[1, 28, 28, 192]" = torch.ops.aten.index.Tensor(index_8, [None, None, fmod_5]);  index_8 = fmod_5 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:171 in shifted_window_attention, code: x = x.view(B, pad_H // window_size[0], window_size[0], pad_W // window_size[1], window_size[1], C)
        view_72: "f32[1, 4, 7, 4, 7, 192]" = torch.ops.aten.reshape.default(index_9, [1, 4, 7, 4, 7, 192]);  index_9 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:172 in shifted_window_attention, code: x = x.permute(0, 1, 3, 2, 4, 5).reshape(B * num_windows, window_size[0] * window_size[1], C)  # B*nW, Ws*Ws, C
        permute_35: "f32[1, 4, 4, 7, 7, 192]" = torch.ops.aten.permute.default(view_72, [0, 1, 3, 2, 4, 5]);  view_72 = None
        clone_24: "f32[1, 4, 4, 7, 7, 192]" = torch.ops.aten.clone.default(permute_35, memory_format = torch.contiguous_format);  permute_35 = None
        view_73: "f32[16, 49, 192]" = torch.ops.aten.reshape.default(clone_24, [16, 49, 192]);  clone_24 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:179 in shifted_window_attention, code: qkv = F.linear(x, qkv_weight, qkv_bias)
        view_74: "f32[784, 192]" = torch.ops.aten.reshape.default(view_73, [784, 192]);  view_73 = None
        permute_36: "f32[192, 576]" = torch.ops.aten.permute.default(arg54_1, [1, 0]);  arg54_1 = None
        mm_default_33: "f32[784, 576]" = torch.ops.aten.mm.default(view_74, permute_36);  view_74 = permute_36 = None
        add_tensor_33: "f32[784, 576]" = torch.ops.aten.add.Tensor(arg56_1, mm_default_33);  arg56_1 = mm_default_33 = None
        view_75: "f32[16, 49, 576]" = torch.ops.aten.reshape.default(add_tensor_33, [16, 49, 576]);  add_tensor_33 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:180 in shifted_window_attention, code: qkv = qkv.reshape(x.size(0), x.size(1), 3, num_heads, C // num_heads).permute(2, 0, 3, 1, 4)
        view_76: "f32[16, 49, 3, 6, 32]" = torch.ops.aten.reshape.default(view_75, [16, 49, 3, 6, 32]);  view_75 = None
        permute_37: "f32[3, 16, 6, 49, 32]" = torch.ops.aten.permute.default(view_76, [2, 0, 3, 1, 4]);  view_76 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:181 in shifted_window_attention, code: q, k, v = qkv[0], qkv[1], qkv[2]
        select_9: "f32[16, 6, 49, 32]" = torch.ops.aten.select.int(permute_37, 0, 0)

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:188 in shifted_window_attention, code: q = q * (C // num_heads) ** -0.5
        mul_30: "f32[16, 6, 49, 32]" = torch.ops.aten.mul.Tensor(select_9, 0.1767766952966369);  select_9 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:189 in shifted_window_attention, code: attn = q.matmul(k.transpose(-2, -1))
        expand_12: "f32[16, 6, 49, 32]" = torch.ops.aten.expand.default(mul_30, [16, 6, 49, 32]);  mul_30 = None
        clone_25: "f32[16, 6, 49, 32]" = torch.ops.aten.clone.default(expand_12, memory_format = torch.contiguous_format);  expand_12 = None
        view_77: "f32[96, 49, 32]" = torch.ops.aten.reshape.default(clone_25, [96, 49, 32]);  clone_25 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:181 in shifted_window_attention, code: q, k, v = qkv[0], qkv[1], qkv[2]
        select_10: "f32[16, 6, 49, 32]" = torch.ops.aten.select.int(permute_37, 0, 1)

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:189 in shifted_window_attention, code: attn = q.matmul(k.transpose(-2, -1))
        permute_38: "f32[16, 6, 32, 49]" = torch.ops.aten.permute.default(select_10, [0, 1, 3, 2]);  select_10 = None
        expand_13: "f32[16, 6, 32, 49]" = torch.ops.aten.expand.default(permute_38, [16, 6, 32, 49]);  permute_38 = None
        clone_26: "f32[16, 6, 32, 49]" = torch.ops.aten.clone.default(expand_13, memory_format = torch.contiguous_format);  expand_13 = None
        view_78: "f32[96, 32, 49]" = torch.ops.aten.reshape.default(clone_26, [96, 32, 49]);  clone_26 = None
        bmm_6: "f32[96, 49, 49]" = torch.ops.aten.bmm.default(view_77, view_78);  view_77 = view_78 = None
        view_79: "f32[16, 6, 49, 49]" = torch.ops.aten.reshape.default(bmm_6, [16, 6, 49, 49]);  bmm_6 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:53 in _get_relative_position_bias, code: relative_position_bias = relative_position_bias_table[relative_position_index]  # type: ignore[index]
        index_7: "f32[2401, 6]" = torch.ops.aten.index.Tensor(arg52_1, [arg53_1]);  arg52_1 = arg53_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:54 in _get_relative_position_bias, code: relative_position_bias = relative_position_bias.view(N, N, -1)
        view_71: "f32[49, 49, 6]" = torch.ops.aten.reshape.default(index_7, [49, 49, -1]);  index_7 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:55 in _get_relative_position_bias, code: relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous().unsqueeze(0)
        permute_34: "f32[6, 49, 49]" = torch.ops.aten.permute.default(view_71, [2, 0, 1]);  view_71 = None
        clone_23: "f32[6, 49, 49]" = torch.ops.aten.clone.default(permute_34, memory_format = torch.contiguous_format);  permute_34 = None
        unsqueeze_7: "f32[1, 6, 49, 49]" = torch.ops.aten.unsqueeze.default(clone_23, 0);  clone_23 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:191 in shifted_window_attention, code: attn = attn + relative_position_bias
        add_37: "f32[16, 6, 49, 49]" = torch.ops.aten.add.Tensor(view_79, unsqueeze_7);  view_79 = unsqueeze_7 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:207 in shifted_window_attention, code: attn = attn.view(x.size(0) // num_windows, num_windows, num_heads, x.size(1), x.size(1))
        view_84: "f32[1, 16, 6, 49, 49]" = torch.ops.aten.reshape.default(add_37, [1, 16, 6, 49, 49]);  add_37 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:195 in shifted_window_attention, code: attn_mask = x.new_zeros((pad_H, pad_W))
        full_10: "f32[28, 28]" = torch.ops.aten.full.default([28, 28], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:201 in shifted_window_attention, code: attn_mask[h[0] : h[1], w[0] : w[1]] = count
        slice_80: "f32[21, 28]" = torch.ops.aten.slice.Tensor(full_10, 0, 0, -7);  slice_80 = None
        full_default_11: "f32[21, 21]" = torch.ops.aten.full.default([21, 21], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # No stacktrace found for following nodes
        slice_tensor_9: "f32[21, 28]" = torch.ops.aten.slice.Tensor(full_10, 0, 0, -7)
        slice_scatter_default_18: "f32[21, 28]" = torch.ops.aten.slice_scatter.default(slice_tensor_9, full_default_11, 1, 0, -7);  slice_tensor_9 = full_default_11 = None
        slice_scatter_default_19: "f32[28, 28]" = torch.ops.aten.slice_scatter.default(full_10, slice_scatter_default_18, 0, 0, -7);  full_10 = slice_scatter_default_18 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:201 in shifted_window_attention, code: attn_mask[h[0] : h[1], w[0] : w[1]] = count
        slice_88: "f32[21, 28]" = torch.ops.aten.slice.Tensor(slice_scatter_default_19, 0, 0, -7);  slice_88 = None
        full_default_12: "f32[21, 4]" = torch.ops.aten.full.default([21, 4], 1, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # No stacktrace found for following nodes
        slice_tensor_10: "f32[21, 28]" = torch.ops.aten.slice.Tensor(slice_scatter_default_19, 0, 0, -7)
        slice_scatter_default_20: "f32[21, 28]" = torch.ops.aten.slice_scatter.default(slice_tensor_10, full_default_12, 1, -7, -3);  slice_tensor_10 = full_default_12 = None
        slice_scatter_default_21: "f32[28, 28]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_19, slice_scatter_default_20, 0, 0, -7);  slice_scatter_default_19 = slice_scatter_default_20 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:201 in shifted_window_attention, code: attn_mask[h[0] : h[1], w[0] : w[1]] = count
        slice_96: "f32[21, 28]" = torch.ops.aten.slice.Tensor(slice_scatter_default_21, 0, 0, -7);  slice_96 = None
        full_default_13: "f32[21, 3]" = torch.ops.aten.full.default([21, 3], 2, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # No stacktrace found for following nodes
        slice_tensor_11: "f32[21, 28]" = torch.ops.aten.slice.Tensor(slice_scatter_default_21, 0, 0, -7)
        slice_scatter_default_22: "f32[21, 28]" = torch.ops.aten.slice_scatter.default(slice_tensor_11, full_default_13, 1, -3, 9223372036854775807);  slice_tensor_11 = full_default_13 = None
        slice_scatter_default_23: "f32[28, 28]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_21, slice_scatter_default_22, 0, 0, -7);  slice_scatter_default_21 = slice_scatter_default_22 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:201 in shifted_window_attention, code: attn_mask[h[0] : h[1], w[0] : w[1]] = count
        slice_104: "f32[4, 28]" = torch.ops.aten.slice.Tensor(slice_scatter_default_23, 0, -7, -3);  slice_104 = None
        full_default_14: "f32[4, 21]" = torch.ops.aten.full.default([4, 21], 3, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # No stacktrace found for following nodes
        slice_tensor_12: "f32[4, 28]" = torch.ops.aten.slice.Tensor(slice_scatter_default_23, 0, -7, -3)
        slice_scatter_default_24: "f32[4, 28]" = torch.ops.aten.slice_scatter.default(slice_tensor_12, full_default_14, 1, 0, -7);  slice_tensor_12 = full_default_14 = None
        slice_scatter_default_25: "f32[28, 28]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_23, slice_scatter_default_24, 0, -7, -3);  slice_scatter_default_23 = slice_scatter_default_24 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:201 in shifted_window_attention, code: attn_mask[h[0] : h[1], w[0] : w[1]] = count
        slice_112: "f32[4, 28]" = torch.ops.aten.slice.Tensor(slice_scatter_default_25, 0, -7, -3);  slice_112 = None
        full_default_15: "f32[4, 4]" = torch.ops.aten.full.default([4, 4], 4, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # No stacktrace found for following nodes
        slice_tensor_13: "f32[4, 28]" = torch.ops.aten.slice.Tensor(slice_scatter_default_25, 0, -7, -3)
        slice_scatter_default_26: "f32[4, 28]" = torch.ops.aten.slice_scatter.default(slice_tensor_13, full_default_15, 1, -7, -3);  slice_tensor_13 = full_default_15 = None
        slice_scatter_default_27: "f32[28, 28]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_25, slice_scatter_default_26, 0, -7, -3);  slice_scatter_default_25 = slice_scatter_default_26 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:201 in shifted_window_attention, code: attn_mask[h[0] : h[1], w[0] : w[1]] = count
        slice_120: "f32[4, 28]" = torch.ops.aten.slice.Tensor(slice_scatter_default_27, 0, -7, -3);  slice_120 = None
        full_default_16: "f32[4, 3]" = torch.ops.aten.full.default([4, 3], 5, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # No stacktrace found for following nodes
        slice_tensor_14: "f32[4, 28]" = torch.ops.aten.slice.Tensor(slice_scatter_default_27, 0, -7, -3)
        slice_scatter_default_28: "f32[4, 28]" = torch.ops.aten.slice_scatter.default(slice_tensor_14, full_default_16, 1, -3, 9223372036854775807);  slice_tensor_14 = full_default_16 = None
        slice_scatter_default_29: "f32[28, 28]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_27, slice_scatter_default_28, 0, -7, -3);  slice_scatter_default_27 = slice_scatter_default_28 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:201 in shifted_window_attention, code: attn_mask[h[0] : h[1], w[0] : w[1]] = count
        slice_128: "f32[3, 28]" = torch.ops.aten.slice.Tensor(slice_scatter_default_29, 0, -3, 9223372036854775807);  slice_128 = None
        full_default_17: "f32[3, 21]" = torch.ops.aten.full.default([3, 21], 6, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # No stacktrace found for following nodes
        slice_tensor_15: "f32[3, 28]" = torch.ops.aten.slice.Tensor(slice_scatter_default_29, 0, -3, 9223372036854775807)
        slice_scatter_default_30: "f32[3, 28]" = torch.ops.aten.slice_scatter.default(slice_tensor_15, full_default_17, 1, 0, -7);  slice_tensor_15 = full_default_17 = None
        slice_scatter_default_31: "f32[28, 28]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_29, slice_scatter_default_30, 0, -3, 9223372036854775807);  slice_scatter_default_29 = slice_scatter_default_30 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:201 in shifted_window_attention, code: attn_mask[h[0] : h[1], w[0] : w[1]] = count
        slice_136: "f32[3, 28]" = torch.ops.aten.slice.Tensor(slice_scatter_default_31, 0, -3, 9223372036854775807);  slice_136 = None
        full_default_18: "f32[3, 4]" = torch.ops.aten.full.default([3, 4], 7, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # No stacktrace found for following nodes
        slice_tensor_16: "f32[3, 28]" = torch.ops.aten.slice.Tensor(slice_scatter_default_31, 0, -3, 9223372036854775807)
        slice_scatter_default_32: "f32[3, 28]" = torch.ops.aten.slice_scatter.default(slice_tensor_16, full_default_18, 1, -7, -3);  slice_tensor_16 = full_default_18 = None
        slice_scatter_default_33: "f32[28, 28]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_31, slice_scatter_default_32, 0, -3, 9223372036854775807);  slice_scatter_default_31 = slice_scatter_default_32 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:201 in shifted_window_attention, code: attn_mask[h[0] : h[1], w[0] : w[1]] = count
        slice_144: "f32[3, 28]" = torch.ops.aten.slice.Tensor(slice_scatter_default_33, 0, -3, 9223372036854775807);  slice_144 = None
        full_default_19: "f32[3, 3]" = torch.ops.aten.full.default([3, 3], 8, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # No stacktrace found for following nodes
        slice_tensor_17: "f32[3, 28]" = torch.ops.aten.slice.Tensor(slice_scatter_default_33, 0, -3, 9223372036854775807)
        slice_scatter_default_34: "f32[3, 28]" = torch.ops.aten.slice_scatter.default(slice_tensor_17, full_default_19, 1, -3, 9223372036854775807);  slice_tensor_17 = full_default_19 = None
        slice_scatter_default_35: "f32[28, 28]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_33, slice_scatter_default_34, 0, -3, 9223372036854775807);  slice_scatter_default_33 = slice_scatter_default_34 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:204 in shifted_window_attention, code: attn_mask = attn_mask.permute(0, 2, 1, 3).reshape(num_windows, window_size[0] * window_size[1])
        view_82: "f32[4, 7, 4, 7]" = torch.ops.aten.reshape.default(slice_scatter_default_35, [4, 7, 4, 7]);  slice_scatter_default_35 = None
        permute_40: "f32[4, 4, 7, 7]" = torch.ops.aten.permute.default(view_82, [0, 2, 1, 3]);  view_82 = None
        clone_27: "f32[4, 4, 7, 7]" = torch.ops.aten.clone.default(permute_40, memory_format = torch.contiguous_format);  permute_40 = None
        view_83: "f32[16, 49]" = torch.ops.aten.reshape.default(clone_27, [16, 49]);  clone_27 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:205 in shifted_window_attention, code: attn_mask = attn_mask.unsqueeze(1) - attn_mask.unsqueeze(2)
        unsqueeze_8: "f32[16, 1, 49]" = torch.ops.aten.unsqueeze.default(view_83, 1)
        unsqueeze_9: "f32[16, 49, 1]" = torch.ops.aten.unsqueeze.default(view_83, 2);  view_83 = None
        sub_13: "f32[16, 49, 49]" = torch.ops.aten.sub.Tensor(unsqueeze_8, unsqueeze_9);  unsqueeze_8 = unsqueeze_9 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:206 in shifted_window_attention, code: attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        eq_1: "b8[16, 49, 49]" = torch.ops.aten.eq.Scalar(sub_13, 0)
        full_default_21: "f32[]" = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        ne_1: "b8[16, 49, 49]" = torch.ops.aten.ne.Scalar(sub_13, 0)
        full_default_20: "f32[]" = torch.ops.aten.full.default([], -100.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_2: "f32[16, 49, 49]" = torch.ops.aten.where.self(ne_1, full_default_20, sub_13);  ne_1 = full_default_20 = sub_13 = None
        where_3: "f32[16, 49, 49]" = torch.ops.aten.where.self(eq_1, full_default_21, where_2);  eq_1 = full_default_21 = where_2 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:208 in shifted_window_attention, code: attn = attn + attn_mask.unsqueeze(1).unsqueeze(0)
        unsqueeze_10: "f32[16, 1, 49, 49]" = torch.ops.aten.unsqueeze.default(where_3, 1);  where_3 = None
        unsqueeze_11: "f32[1, 16, 1, 49, 49]" = torch.ops.aten.unsqueeze.default(unsqueeze_10, 0);  unsqueeze_10 = None
        add_38: "f32[1, 16, 6, 49, 49]" = torch.ops.aten.add.Tensor(view_84, unsqueeze_11);  view_84 = unsqueeze_11 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:209 in shifted_window_attention, code: attn = attn.view(-1, num_heads, x.size(1), x.size(1))
        view_85: "f32[16, 6, 49, 49]" = torch.ops.aten.reshape.default(add_38, [-1, 6, 49, 49]);  add_38 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_8 = torch.ops.prims.prepare_softmax_online.default(view_85, -1)

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:211 in shifted_window_attention, code: attn = F.softmax(attn, dim=-1)
        getitem_74: "f32[16, 6, 49, 1]" = prepare_softmax_online_default_8[0]
        getitem_75: "f32[16, 6, 49, 1]" = prepare_softmax_online_default_8[1];  prepare_softmax_online_default_8 = None
        sub_tensor_8: "f32[16, 6, 49, 49]" = torch.ops.aten.sub.Tensor(view_85, getitem_74);  view_85 = getitem_74 = None
        exp_default_8: "f32[16, 6, 49, 49]" = torch.ops.aten.exp.default(sub_tensor_8);  sub_tensor_8 = None
        div_3: "f32[16, 6, 49, 49]" = torch.ops.aten.div.Tensor(exp_default_8, getitem_75);  exp_default_8 = getitem_75 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:214 in shifted_window_attention, code: x = attn.matmul(v).transpose(1, 2).reshape(x.size(0), x.size(1), C)
        expand_14: "f32[16, 6, 49, 49]" = torch.ops.aten.expand.default(div_3, [16, 6, 49, 49]);  div_3 = None
        view_86: "f32[96, 49, 49]" = torch.ops.aten.reshape.default(expand_14, [96, 49, 49]);  expand_14 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:181 in shifted_window_attention, code: q, k, v = qkv[0], qkv[1], qkv[2]
        select_11: "f32[16, 6, 49, 32]" = torch.ops.aten.select.int(permute_37, 0, 2);  permute_37 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:214 in shifted_window_attention, code: x = attn.matmul(v).transpose(1, 2).reshape(x.size(0), x.size(1), C)
        expand_15: "f32[16, 6, 49, 32]" = torch.ops.aten.expand.default(select_11, [16, 6, 49, 32]);  select_11 = None
        clone_28: "f32[16, 6, 49, 32]" = torch.ops.aten.clone.default(expand_15, memory_format = torch.contiguous_format);  expand_15 = None
        view_87: "f32[96, 49, 32]" = torch.ops.aten.reshape.default(clone_28, [96, 49, 32]);  clone_28 = None
        bmm_7: "f32[96, 49, 32]" = torch.ops.aten.bmm.default(view_86, view_87);  view_86 = view_87 = None
        view_88: "f32[16, 6, 49, 32]" = torch.ops.aten.reshape.default(bmm_7, [16, 6, 49, 32]);  bmm_7 = None
        permute_41: "f32[16, 49, 6, 32]" = torch.ops.aten.permute.default(view_88, [0, 2, 1, 3]);  view_88 = None
        clone_29: "f32[16, 49, 6, 32]" = torch.ops.aten.clone.default(permute_41, memory_format = torch.contiguous_format);  permute_41 = None
        view_89: "f32[16, 49, 192]" = torch.ops.aten.reshape.default(clone_29, [16, 49, 192]);  clone_29 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:215 in shifted_window_attention, code: x = F.linear(x, proj_weight, proj_bias)
        view_90: "f32[784, 192]" = torch.ops.aten.reshape.default(view_89, [784, 192]);  view_89 = None
        permute_42: "f32[192, 192]" = torch.ops.aten.permute.default(arg55_1, [1, 0]);  arg55_1 = None
        mm_default_32: "f32[784, 192]" = torch.ops.aten.mm.default(view_90, permute_42);  view_90 = permute_42 = None
        add_tensor_32: "f32[784, 192]" = torch.ops.aten.add.Tensor(arg57_1, mm_default_32);  arg57_1 = mm_default_32 = None
        view_91: "f32[16, 49, 192]" = torch.ops.aten.reshape.default(add_tensor_32, [16, 49, 192]);  add_tensor_32 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:219 in shifted_window_attention, code: x = x.view(B, pad_H // window_size[0], pad_W // window_size[1], window_size[0], window_size[1], C)
        view_92: "f32[1, 4, 4, 7, 7, 192]" = torch.ops.aten.reshape.default(view_91, [1, 4, 4, 7, 7, 192]);  view_91 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:220 in shifted_window_attention, code: x = x.permute(0, 1, 3, 2, 4, 5).reshape(B, pad_H, pad_W, C)
        permute_43: "f32[1, 4, 7, 4, 7, 192]" = torch.ops.aten.permute.default(view_92, [0, 1, 3, 2, 4, 5]);  view_92 = None
        clone_30: "f32[1, 4, 7, 4, 7, 192]" = torch.ops.aten.clone.default(permute_43, memory_format = torch.contiguous_format);  permute_43 = None
        view_93: "f32[1, 28, 28, 192]" = torch.ops.aten.reshape.default(clone_30, [1, 28, 28, 192]);  clone_30 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:224 in shifted_window_attention, code: x = torch.roll(x, shifts=(shift_size[0], shift_size[1]), dims=(1, 2))
        iota_6: "i64[28]" = torch.ops.prims.iota.default(28, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        add_39: "i64[28]" = torch.ops.aten.add.Tensor(iota_6, 25);  iota_6 = None
        fmod_6: "i64[28]" = torch.ops.aten.fmod.Scalar(add_39, 28);  add_39 = None
        index_10: "f32[1, 28, 28, 192]" = torch.ops.aten.index.Tensor(view_93, [None, fmod_6]);  view_93 = fmod_6 = None
        iota_7: "i64[28]" = torch.ops.prims.iota.default(28, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        add_40: "i64[28]" = torch.ops.aten.add.Tensor(iota_7, 25);  iota_7 = None
        fmod_7: "i64[28]" = torch.ops.aten.fmod.Scalar(add_40, 28);  add_40 = None
        index_11: "f32[1, 28, 28, 192]" = torch.ops.aten.index.Tensor(index_10, [None, None, fmod_7]);  index_10 = fmod_7 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:453 in forward, code: x = x + self.stochastic_depth(self.attn(self.norm1(x)))
        add_41: "f32[1, 28, 28, 192]" = torch.ops.aten.add.Tensor(add_32, index_11);  add_32 = index_11 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:454 in forward, code: x = x + self.stochastic_depth(self.mlp(self.norm2(x)))
        var_mean_9 = torch.ops.aten.var_mean.correction(add_41, [3], correction = 0, keepdim = True)
        getitem_18: "f32[1, 28, 28, 1]" = var_mean_9[0]
        getitem_19: "f32[1, 28, 28, 1]" = var_mean_9[1];  var_mean_9 = None
        sub_15: "f32[1, 28, 28, 192]" = torch.ops.aten.sub.Tensor(add_41, getitem_19);  getitem_19 = None
        add_42: "f32[1, 28, 28, 1]" = torch.ops.aten.add.Tensor(getitem_18, 1e-05);  getitem_18 = None
        rsqrt_9: "f32[1, 28, 28, 1]" = torch.ops.aten.rsqrt.default(add_42);  add_42 = None
        mul_31: "f32[1, 28, 28, 192]" = torch.ops.aten.mul.Tensor(sub_15, rsqrt_9);  sub_15 = rsqrt_9 = None
        mul_32: "f32[1, 28, 28, 192]" = torch.ops.aten.mul.Tensor(mul_31, arg58_1);  mul_31 = arg58_1 = None
        add_43: "f32[1, 28, 28, 192]" = torch.ops.aten.add.Tensor(mul_32, arg59_1);  mul_32 = arg59_1 = None
        view_94: "f32[784, 192]" = torch.ops.aten.reshape.default(add_43, [784, 192]);  add_43 = None
        permute_44: "f32[192, 768]" = torch.ops.aten.permute.default(arg60_1, [1, 0]);  arg60_1 = None
        mm_default_31: "f32[784, 768]" = torch.ops.aten.mm.default(view_94, permute_44);  view_94 = permute_44 = None
        add_tensor_31: "f32[784, 768]" = torch.ops.aten.add.Tensor(arg61_1, mm_default_31);  arg61_1 = mm_default_31 = None
        view_95: "f32[1, 28, 28, 768]" = torch.ops.aten.reshape.default(add_tensor_31, [1, 28, 28, 768]);  add_tensor_31 = None
        mul_33: "f32[1, 28, 28, 768]" = torch.ops.aten.mul.Tensor(view_95, 0.5)
        mul_34: "f32[1, 28, 28, 768]" = torch.ops.aten.mul.Tensor(view_95, 0.7071067811865476);  view_95 = None
        erf_3: "f32[1, 28, 28, 768]" = torch.ops.aten.erf.default(mul_34);  mul_34 = None
        add_44: "f32[1, 28, 28, 768]" = torch.ops.aten.add.Tensor(erf_3, 1);  erf_3 = None
        mul_35: "f32[1, 28, 28, 768]" = torch.ops.aten.mul.Tensor(mul_33, add_44);  mul_33 = add_44 = None
        view_96: "f32[784, 768]" = torch.ops.aten.reshape.default(mul_35, [784, 768]);  mul_35 = None
        permute_45: "f32[768, 192]" = torch.ops.aten.permute.default(arg62_1, [1, 0]);  arg62_1 = None
        mm_default_30: "f32[784, 192]" = torch.ops.aten.mm.default(view_96, permute_45);  view_96 = permute_45 = None
        add_tensor_30: "f32[784, 192]" = torch.ops.aten.add.Tensor(arg63_1, mm_default_30);  arg63_1 = mm_default_30 = None
        view_97: "f32[1, 28, 28, 192]" = torch.ops.aten.reshape.default(add_tensor_30, [1, 28, 28, 192]);  add_tensor_30 = None
        add_45: "f32[1, 28, 28, 192]" = torch.ops.aten.add.Tensor(add_41, view_97);  add_41 = view_97 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:38 in _patch_merging_pad, code: x0 = x[..., 0::2, 0::2, :]  # ... H/2 W/2 C
        slice_147: "f32[1, 14, 28, 192]" = torch.ops.aten.slice.Tensor(add_45, 1, 0, 9223372036854775807, 2)
        slice_148: "f32[1, 14, 14, 192]" = torch.ops.aten.slice.Tensor(slice_147, 2, 0, 9223372036854775807, 2);  slice_147 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:39 in _patch_merging_pad, code: x1 = x[..., 1::2, 0::2, :]  # ... H/2 W/2 C
        slice_149: "f32[1, 14, 28, 192]" = torch.ops.aten.slice.Tensor(add_45, 1, 1, 9223372036854775807, 2)
        slice_150: "f32[1, 14, 14, 192]" = torch.ops.aten.slice.Tensor(slice_149, 2, 0, 9223372036854775807, 2);  slice_149 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:40 in _patch_merging_pad, code: x2 = x[..., 0::2, 1::2, :]  # ... H/2 W/2 C
        slice_151: "f32[1, 14, 28, 192]" = torch.ops.aten.slice.Tensor(add_45, 1, 0, 9223372036854775807, 2)
        slice_152: "f32[1, 14, 14, 192]" = torch.ops.aten.slice.Tensor(slice_151, 2, 1, 9223372036854775807, 2);  slice_151 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:41 in _patch_merging_pad, code: x3 = x[..., 1::2, 1::2, :]  # ... H/2 W/2 C
        slice_153: "f32[1, 14, 28, 192]" = torch.ops.aten.slice.Tensor(add_45, 1, 1, 9223372036854775807, 2);  add_45 = None
        slice_154: "f32[1, 14, 14, 192]" = torch.ops.aten.slice.Tensor(slice_153, 2, 1, 9223372036854775807, 2);  slice_153 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:42 in _patch_merging_pad, code: x = torch.cat([x0, x1, x2, x3], -1)  # ... H/2 W/2 4*C
        cat_1: "f32[1, 14, 14, 768]" = torch.ops.aten.cat.default([slice_148, slice_150, slice_152, slice_154], -1);  slice_148 = slice_150 = slice_152 = slice_154 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:84 in forward, code: x = self.norm(x)
        var_mean_10 = torch.ops.aten.var_mean.correction(cat_1, [3], correction = 0, keepdim = True)
        getitem_20: "f32[1, 14, 14, 1]" = var_mean_10[0]
        getitem_21: "f32[1, 14, 14, 1]" = var_mean_10[1];  var_mean_10 = None
        sub_16: "f32[1, 14, 14, 768]" = torch.ops.aten.sub.Tensor(cat_1, getitem_21);  cat_1 = getitem_21 = None
        add_46: "f32[1, 14, 14, 1]" = torch.ops.aten.add.Tensor(getitem_20, 1e-05);  getitem_20 = None
        rsqrt_10: "f32[1, 14, 14, 1]" = torch.ops.aten.rsqrt.default(add_46);  add_46 = None
        mul_36: "f32[1, 14, 14, 768]" = torch.ops.aten.mul.Tensor(sub_16, rsqrt_10);  sub_16 = rsqrt_10 = None
        mul_37: "f32[1, 14, 14, 768]" = torch.ops.aten.mul.Tensor(mul_36, arg64_1);  mul_36 = arg64_1 = None
        add_47: "f32[1, 14, 14, 768]" = torch.ops.aten.add.Tensor(mul_37, arg65_1);  mul_37 = arg65_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:85 in forward, code: x = self.reduction(x)  # ... H/2 W/2 2*C
        view_98: "f32[196, 768]" = torch.ops.aten.reshape.default(add_47, [196, 768]);  add_47 = None
        permute_46: "f32[768, 384]" = torch.ops.aten.permute.default(arg66_1, [1, 0]);  arg66_1 = None
        mm_1: "f32[196, 384]" = torch.ops.aten.mm.default(view_98, permute_46);  view_98 = permute_46 = None
        view_99: "f32[1, 14, 14, 384]" = torch.ops.aten.reshape.default(mm_1, [1, 14, 14, 384]);  mm_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:453 in forward, code: x = x + self.stochastic_depth(self.attn(self.norm1(x)))
        var_mean_11 = torch.ops.aten.var_mean.correction(view_99, [3], correction = 0, keepdim = True)
        getitem_22: "f32[1, 14, 14, 1]" = var_mean_11[0]
        getitem_23: "f32[1, 14, 14, 1]" = var_mean_11[1];  var_mean_11 = None
        sub_17: "f32[1, 14, 14, 384]" = torch.ops.aten.sub.Tensor(view_99, getitem_23);  getitem_23 = None
        add_48: "f32[1, 14, 14, 1]" = torch.ops.aten.add.Tensor(getitem_22, 1e-05);  getitem_22 = None
        rsqrt_11: "f32[1, 14, 14, 1]" = torch.ops.aten.rsqrt.default(add_48);  add_48 = None
        mul_38: "f32[1, 14, 14, 384]" = torch.ops.aten.mul.Tensor(sub_17, rsqrt_11);  sub_17 = rsqrt_11 = None
        mul_39: "f32[1, 14, 14, 384]" = torch.ops.aten.mul.Tensor(mul_38, arg67_1);  mul_38 = arg67_1 = None
        add_49: "f32[1, 14, 14, 384]" = torch.ops.aten.add.Tensor(mul_39, arg68_1);  mul_39 = arg68_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:171 in shifted_window_attention, code: x = x.view(B, pad_H // window_size[0], window_size[0], pad_W // window_size[1], window_size[1], C)
        view_101: "f32[1, 2, 7, 2, 7, 384]" = torch.ops.aten.reshape.default(add_49, [1, 2, 7, 2, 7, 384]);  add_49 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:172 in shifted_window_attention, code: x = x.permute(0, 1, 3, 2, 4, 5).reshape(B * num_windows, window_size[0] * window_size[1], C)  # B*nW, Ws*Ws, C
        permute_48: "f32[1, 2, 2, 7, 7, 384]" = torch.ops.aten.permute.default(view_101, [0, 1, 3, 2, 4, 5]);  view_101 = None
        clone_32: "f32[1, 2, 2, 7, 7, 384]" = torch.ops.aten.clone.default(permute_48, memory_format = torch.contiguous_format);  permute_48 = None
        view_102: "f32[4, 49, 384]" = torch.ops.aten.reshape.default(clone_32, [4, 49, 384]);  clone_32 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:179 in shifted_window_attention, code: qkv = F.linear(x, qkv_weight, qkv_bias)
        view_103: "f32[196, 384]" = torch.ops.aten.reshape.default(view_102, [196, 384]);  view_102 = None
        permute_49: "f32[384, 1152]" = torch.ops.aten.permute.default(arg71_1, [1, 0]);  arg71_1 = None
        mm_default_29: "f32[196, 1152]" = torch.ops.aten.mm.default(view_103, permute_49);  view_103 = permute_49 = None
        add_tensor_29: "f32[196, 1152]" = torch.ops.aten.add.Tensor(arg73_1, mm_default_29);  arg73_1 = mm_default_29 = None
        view_104: "f32[4, 49, 1152]" = torch.ops.aten.reshape.default(add_tensor_29, [4, 49, 1152]);  add_tensor_29 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:180 in shifted_window_attention, code: qkv = qkv.reshape(x.size(0), x.size(1), 3, num_heads, C // num_heads).permute(2, 0, 3, 1, 4)
        view_105: "f32[4, 49, 3, 12, 32]" = torch.ops.aten.reshape.default(view_104, [4, 49, 3, 12, 32]);  view_104 = None
        permute_50: "f32[3, 4, 12, 49, 32]" = torch.ops.aten.permute.default(view_105, [2, 0, 3, 1, 4]);  view_105 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:181 in shifted_window_attention, code: q, k, v = qkv[0], qkv[1], qkv[2]
        select_12: "f32[4, 12, 49, 32]" = torch.ops.aten.select.int(permute_50, 0, 0)

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:188 in shifted_window_attention, code: q = q * (C // num_heads) ** -0.5
        mul_40: "f32[4, 12, 49, 32]" = torch.ops.aten.mul.Tensor(select_12, 0.1767766952966369);  select_12 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:189 in shifted_window_attention, code: attn = q.matmul(k.transpose(-2, -1))
        expand_16: "f32[4, 12, 49, 32]" = torch.ops.aten.expand.default(mul_40, [4, 12, 49, 32]);  mul_40 = None
        clone_33: "f32[4, 12, 49, 32]" = torch.ops.aten.clone.default(expand_16, memory_format = torch.contiguous_format);  expand_16 = None
        view_106: "f32[48, 49, 32]" = torch.ops.aten.reshape.default(clone_33, [48, 49, 32]);  clone_33 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:181 in shifted_window_attention, code: q, k, v = qkv[0], qkv[1], qkv[2]
        select_13: "f32[4, 12, 49, 32]" = torch.ops.aten.select.int(permute_50, 0, 1)

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:189 in shifted_window_attention, code: attn = q.matmul(k.transpose(-2, -1))
        permute_51: "f32[4, 12, 32, 49]" = torch.ops.aten.permute.default(select_13, [0, 1, 3, 2]);  select_13 = None
        expand_17: "f32[4, 12, 32, 49]" = torch.ops.aten.expand.default(permute_51, [4, 12, 32, 49]);  permute_51 = None
        clone_34: "f32[4, 12, 32, 49]" = torch.ops.aten.clone.default(expand_17, memory_format = torch.contiguous_format);  expand_17 = None
        view_107: "f32[48, 32, 49]" = torch.ops.aten.reshape.default(clone_34, [48, 32, 49]);  clone_34 = None
        bmm_8: "f32[48, 49, 49]" = torch.ops.aten.bmm.default(view_106, view_107);  view_106 = view_107 = None
        view_108: "f32[4, 12, 49, 49]" = torch.ops.aten.reshape.default(bmm_8, [4, 12, 49, 49]);  bmm_8 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:53 in _get_relative_position_bias, code: relative_position_bias = relative_position_bias_table[relative_position_index]  # type: ignore[index]
        index_12: "f32[2401, 12]" = torch.ops.aten.index.Tensor(arg69_1, [arg70_1]);  arg69_1 = arg70_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:54 in _get_relative_position_bias, code: relative_position_bias = relative_position_bias.view(N, N, -1)
        view_100: "f32[49, 49, 12]" = torch.ops.aten.reshape.default(index_12, [49, 49, -1]);  index_12 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:55 in _get_relative_position_bias, code: relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous().unsqueeze(0)
        permute_47: "f32[12, 49, 49]" = torch.ops.aten.permute.default(view_100, [2, 0, 1]);  view_100 = None
        clone_31: "f32[12, 49, 49]" = torch.ops.aten.clone.default(permute_47, memory_format = torch.contiguous_format);  permute_47 = None
        unsqueeze_12: "f32[1, 12, 49, 49]" = torch.ops.aten.unsqueeze.default(clone_31, 0);  clone_31 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:191 in shifted_window_attention, code: attn = attn + relative_position_bias
        add_50: "f32[4, 12, 49, 49]" = torch.ops.aten.add.Tensor(view_108, unsqueeze_12);  view_108 = unsqueeze_12 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_7 = torch.ops.prims.prepare_softmax_online.default(add_50, -1)

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:211 in shifted_window_attention, code: attn = F.softmax(attn, dim=-1)
        getitem_72: "f32[4, 12, 49, 1]" = prepare_softmax_online_default_7[0]
        getitem_73: "f32[4, 12, 49, 1]" = prepare_softmax_online_default_7[1];  prepare_softmax_online_default_7 = None
        sub_tensor_7: "f32[4, 12, 49, 49]" = torch.ops.aten.sub.Tensor(add_50, getitem_72);  add_50 = getitem_72 = None
        exp_default_7: "f32[4, 12, 49, 49]" = torch.ops.aten.exp.default(sub_tensor_7);  sub_tensor_7 = None
        div_4: "f32[4, 12, 49, 49]" = torch.ops.aten.div.Tensor(exp_default_7, getitem_73);  exp_default_7 = getitem_73 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:214 in shifted_window_attention, code: x = attn.matmul(v).transpose(1, 2).reshape(x.size(0), x.size(1), C)
        expand_18: "f32[4, 12, 49, 49]" = torch.ops.aten.expand.default(div_4, [4, 12, 49, 49]);  div_4 = None
        view_109: "f32[48, 49, 49]" = torch.ops.aten.reshape.default(expand_18, [48, 49, 49]);  expand_18 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:181 in shifted_window_attention, code: q, k, v = qkv[0], qkv[1], qkv[2]
        select_14: "f32[4, 12, 49, 32]" = torch.ops.aten.select.int(permute_50, 0, 2);  permute_50 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:214 in shifted_window_attention, code: x = attn.matmul(v).transpose(1, 2).reshape(x.size(0), x.size(1), C)
        expand_19: "f32[4, 12, 49, 32]" = torch.ops.aten.expand.default(select_14, [4, 12, 49, 32]);  select_14 = None
        clone_35: "f32[4, 12, 49, 32]" = torch.ops.aten.clone.default(expand_19, memory_format = torch.contiguous_format);  expand_19 = None
        view_110: "f32[48, 49, 32]" = torch.ops.aten.reshape.default(clone_35, [48, 49, 32]);  clone_35 = None
        bmm_9: "f32[48, 49, 32]" = torch.ops.aten.bmm.default(view_109, view_110);  view_109 = view_110 = None
        view_111: "f32[4, 12, 49, 32]" = torch.ops.aten.reshape.default(bmm_9, [4, 12, 49, 32]);  bmm_9 = None
        permute_52: "f32[4, 49, 12, 32]" = torch.ops.aten.permute.default(view_111, [0, 2, 1, 3]);  view_111 = None
        clone_36: "f32[4, 49, 12, 32]" = torch.ops.aten.clone.default(permute_52, memory_format = torch.contiguous_format);  permute_52 = None
        view_112: "f32[4, 49, 384]" = torch.ops.aten.reshape.default(clone_36, [4, 49, 384]);  clone_36 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:215 in shifted_window_attention, code: x = F.linear(x, proj_weight, proj_bias)
        view_113: "f32[196, 384]" = torch.ops.aten.reshape.default(view_112, [196, 384]);  view_112 = None
        permute_53: "f32[384, 384]" = torch.ops.aten.permute.default(arg72_1, [1, 0]);  arg72_1 = None
        mm_default_28: "f32[196, 384]" = torch.ops.aten.mm.default(view_113, permute_53);  view_113 = permute_53 = None
        add_tensor_28: "f32[196, 384]" = torch.ops.aten.add.Tensor(arg74_1, mm_default_28);  arg74_1 = mm_default_28 = None
        view_114: "f32[4, 49, 384]" = torch.ops.aten.reshape.default(add_tensor_28, [4, 49, 384]);  add_tensor_28 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:219 in shifted_window_attention, code: x = x.view(B, pad_H // window_size[0], pad_W // window_size[1], window_size[0], window_size[1], C)
        view_115: "f32[1, 2, 2, 7, 7, 384]" = torch.ops.aten.reshape.default(view_114, [1, 2, 2, 7, 7, 384]);  view_114 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:220 in shifted_window_attention, code: x = x.permute(0, 1, 3, 2, 4, 5).reshape(B, pad_H, pad_W, C)
        permute_54: "f32[1, 2, 7, 2, 7, 384]" = torch.ops.aten.permute.default(view_115, [0, 1, 3, 2, 4, 5]);  view_115 = None
        clone_37: "f32[1, 2, 7, 2, 7, 384]" = torch.ops.aten.clone.default(permute_54, memory_format = torch.contiguous_format);  permute_54 = None
        view_116: "f32[1, 14, 14, 384]" = torch.ops.aten.reshape.default(clone_37, [1, 14, 14, 384]);  clone_37 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:453 in forward, code: x = x + self.stochastic_depth(self.attn(self.norm1(x)))
        add_51: "f32[1, 14, 14, 384]" = torch.ops.aten.add.Tensor(view_99, view_116);  view_99 = view_116 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:454 in forward, code: x = x + self.stochastic_depth(self.mlp(self.norm2(x)))
        var_mean_12 = torch.ops.aten.var_mean.correction(add_51, [3], correction = 0, keepdim = True)
        getitem_24: "f32[1, 14, 14, 1]" = var_mean_12[0]
        getitem_25: "f32[1, 14, 14, 1]" = var_mean_12[1];  var_mean_12 = None
        sub_19: "f32[1, 14, 14, 384]" = torch.ops.aten.sub.Tensor(add_51, getitem_25);  getitem_25 = None
        add_52: "f32[1, 14, 14, 1]" = torch.ops.aten.add.Tensor(getitem_24, 1e-05);  getitem_24 = None
        rsqrt_12: "f32[1, 14, 14, 1]" = torch.ops.aten.rsqrt.default(add_52);  add_52 = None
        mul_41: "f32[1, 14, 14, 384]" = torch.ops.aten.mul.Tensor(sub_19, rsqrt_12);  sub_19 = rsqrt_12 = None
        mul_42: "f32[1, 14, 14, 384]" = torch.ops.aten.mul.Tensor(mul_41, arg75_1);  mul_41 = arg75_1 = None
        add_53: "f32[1, 14, 14, 384]" = torch.ops.aten.add.Tensor(mul_42, arg76_1);  mul_42 = arg76_1 = None
        view_117: "f32[196, 384]" = torch.ops.aten.reshape.default(add_53, [196, 384]);  add_53 = None
        permute_55: "f32[384, 1536]" = torch.ops.aten.permute.default(arg77_1, [1, 0]);  arg77_1 = None
        mm_default_27: "f32[196, 1536]" = torch.ops.aten.mm.default(view_117, permute_55);  view_117 = permute_55 = None
        add_tensor_27: "f32[196, 1536]" = torch.ops.aten.add.Tensor(arg78_1, mm_default_27);  arg78_1 = mm_default_27 = None
        view_118: "f32[1, 14, 14, 1536]" = torch.ops.aten.reshape.default(add_tensor_27, [1, 14, 14, 1536]);  add_tensor_27 = None
        mul_43: "f32[1, 14, 14, 1536]" = torch.ops.aten.mul.Tensor(view_118, 0.5)
        mul_44: "f32[1, 14, 14, 1536]" = torch.ops.aten.mul.Tensor(view_118, 0.7071067811865476);  view_118 = None
        erf_4: "f32[1, 14, 14, 1536]" = torch.ops.aten.erf.default(mul_44);  mul_44 = None
        add_54: "f32[1, 14, 14, 1536]" = torch.ops.aten.add.Tensor(erf_4, 1);  erf_4 = None
        mul_45: "f32[1, 14, 14, 1536]" = torch.ops.aten.mul.Tensor(mul_43, add_54);  mul_43 = add_54 = None
        view_119: "f32[196, 1536]" = torch.ops.aten.reshape.default(mul_45, [196, 1536]);  mul_45 = None
        permute_56: "f32[1536, 384]" = torch.ops.aten.permute.default(arg79_1, [1, 0]);  arg79_1 = None
        mm_default_26: "f32[196, 384]" = torch.ops.aten.mm.default(view_119, permute_56);  view_119 = permute_56 = None
        add_tensor_26: "f32[196, 384]" = torch.ops.aten.add.Tensor(arg80_1, mm_default_26);  arg80_1 = mm_default_26 = None
        view_120: "f32[1, 14, 14, 384]" = torch.ops.aten.reshape.default(add_tensor_26, [1, 14, 14, 384]);  add_tensor_26 = None
        add_55: "f32[1, 14, 14, 384]" = torch.ops.aten.add.Tensor(add_51, view_120);  add_51 = view_120 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:453 in forward, code: x = x + self.stochastic_depth(self.attn(self.norm1(x)))
        var_mean_13 = torch.ops.aten.var_mean.correction(add_55, [3], correction = 0, keepdim = True)
        getitem_26: "f32[1, 14, 14, 1]" = var_mean_13[0]
        getitem_27: "f32[1, 14, 14, 1]" = var_mean_13[1];  var_mean_13 = None
        sub_20: "f32[1, 14, 14, 384]" = torch.ops.aten.sub.Tensor(add_55, getitem_27);  getitem_27 = None
        add_56: "f32[1, 14, 14, 1]" = torch.ops.aten.add.Tensor(getitem_26, 1e-05);  getitem_26 = None
        rsqrt_13: "f32[1, 14, 14, 1]" = torch.ops.aten.rsqrt.default(add_56);  add_56 = None
        mul_46: "f32[1, 14, 14, 384]" = torch.ops.aten.mul.Tensor(sub_20, rsqrt_13);  sub_20 = rsqrt_13 = None
        mul_47: "f32[1, 14, 14, 384]" = torch.ops.aten.mul.Tensor(mul_46, arg81_1);  mul_46 = arg81_1 = None
        add_57: "f32[1, 14, 14, 384]" = torch.ops.aten.add.Tensor(mul_47, arg82_1);  mul_47 = arg82_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:167 in shifted_window_attention, code: x = torch.roll(x, shifts=(-shift_size[0], -shift_size[1]), dims=(1, 2))
        iota_8: "i64[14]" = torch.ops.prims.iota.default(14, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        add_58: "i64[14]" = torch.ops.aten.add.Tensor(iota_8, 3);  iota_8 = None
        fmod_8: "i64[14]" = torch.ops.aten.fmod.Scalar(add_58, 14);  add_58 = None
        index_14: "f32[1, 14, 14, 384]" = torch.ops.aten.index.Tensor(add_57, [None, fmod_8]);  add_57 = fmod_8 = None
        iota_9: "i64[14]" = torch.ops.prims.iota.default(14, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        add_59: "i64[14]" = torch.ops.aten.add.Tensor(iota_9, 3);  iota_9 = None
        fmod_9: "i64[14]" = torch.ops.aten.fmod.Scalar(add_59, 14);  add_59 = None
        index_15: "f32[1, 14, 14, 384]" = torch.ops.aten.index.Tensor(index_14, [None, None, fmod_9]);  index_14 = fmod_9 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:171 in shifted_window_attention, code: x = x.view(B, pad_H // window_size[0], window_size[0], pad_W // window_size[1], window_size[1], C)
        view_122: "f32[1, 2, 7, 2, 7, 384]" = torch.ops.aten.reshape.default(index_15, [1, 2, 7, 2, 7, 384]);  index_15 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:172 in shifted_window_attention, code: x = x.permute(0, 1, 3, 2, 4, 5).reshape(B * num_windows, window_size[0] * window_size[1], C)  # B*nW, Ws*Ws, C
        permute_58: "f32[1, 2, 2, 7, 7, 384]" = torch.ops.aten.permute.default(view_122, [0, 1, 3, 2, 4, 5]);  view_122 = None
        clone_39: "f32[1, 2, 2, 7, 7, 384]" = torch.ops.aten.clone.default(permute_58, memory_format = torch.contiguous_format);  permute_58 = None
        view_123: "f32[4, 49, 384]" = torch.ops.aten.reshape.default(clone_39, [4, 49, 384]);  clone_39 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:179 in shifted_window_attention, code: qkv = F.linear(x, qkv_weight, qkv_bias)
        view_124: "f32[196, 384]" = torch.ops.aten.reshape.default(view_123, [196, 384]);  view_123 = None
        permute_59: "f32[384, 1152]" = torch.ops.aten.permute.default(arg85_1, [1, 0]);  arg85_1 = None
        mm_default_25: "f32[196, 1152]" = torch.ops.aten.mm.default(view_124, permute_59);  view_124 = permute_59 = None
        add_tensor_25: "f32[196, 1152]" = torch.ops.aten.add.Tensor(arg87_1, mm_default_25);  arg87_1 = mm_default_25 = None
        view_125: "f32[4, 49, 1152]" = torch.ops.aten.reshape.default(add_tensor_25, [4, 49, 1152]);  add_tensor_25 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:180 in shifted_window_attention, code: qkv = qkv.reshape(x.size(0), x.size(1), 3, num_heads, C // num_heads).permute(2, 0, 3, 1, 4)
        view_126: "f32[4, 49, 3, 12, 32]" = torch.ops.aten.reshape.default(view_125, [4, 49, 3, 12, 32]);  view_125 = None
        permute_60: "f32[3, 4, 12, 49, 32]" = torch.ops.aten.permute.default(view_126, [2, 0, 3, 1, 4]);  view_126 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:181 in shifted_window_attention, code: q, k, v = qkv[0], qkv[1], qkv[2]
        select_15: "f32[4, 12, 49, 32]" = torch.ops.aten.select.int(permute_60, 0, 0)

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:188 in shifted_window_attention, code: q = q * (C // num_heads) ** -0.5
        mul_48: "f32[4, 12, 49, 32]" = torch.ops.aten.mul.Tensor(select_15, 0.1767766952966369);  select_15 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:189 in shifted_window_attention, code: attn = q.matmul(k.transpose(-2, -1))
        expand_20: "f32[4, 12, 49, 32]" = torch.ops.aten.expand.default(mul_48, [4, 12, 49, 32]);  mul_48 = None
        clone_40: "f32[4, 12, 49, 32]" = torch.ops.aten.clone.default(expand_20, memory_format = torch.contiguous_format);  expand_20 = None
        view_127: "f32[48, 49, 32]" = torch.ops.aten.reshape.default(clone_40, [48, 49, 32]);  clone_40 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:181 in shifted_window_attention, code: q, k, v = qkv[0], qkv[1], qkv[2]
        select_16: "f32[4, 12, 49, 32]" = torch.ops.aten.select.int(permute_60, 0, 1)

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:189 in shifted_window_attention, code: attn = q.matmul(k.transpose(-2, -1))
        permute_61: "f32[4, 12, 32, 49]" = torch.ops.aten.permute.default(select_16, [0, 1, 3, 2]);  select_16 = None
        expand_21: "f32[4, 12, 32, 49]" = torch.ops.aten.expand.default(permute_61, [4, 12, 32, 49]);  permute_61 = None
        clone_41: "f32[4, 12, 32, 49]" = torch.ops.aten.clone.default(expand_21, memory_format = torch.contiguous_format);  expand_21 = None
        view_128: "f32[48, 32, 49]" = torch.ops.aten.reshape.default(clone_41, [48, 32, 49]);  clone_41 = None
        bmm_10: "f32[48, 49, 49]" = torch.ops.aten.bmm.default(view_127, view_128);  view_127 = view_128 = None
        view_129: "f32[4, 12, 49, 49]" = torch.ops.aten.reshape.default(bmm_10, [4, 12, 49, 49]);  bmm_10 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:53 in _get_relative_position_bias, code: relative_position_bias = relative_position_bias_table[relative_position_index]  # type: ignore[index]
        index_13: "f32[2401, 12]" = torch.ops.aten.index.Tensor(arg83_1, [arg84_1]);  arg83_1 = arg84_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:54 in _get_relative_position_bias, code: relative_position_bias = relative_position_bias.view(N, N, -1)
        view_121: "f32[49, 49, 12]" = torch.ops.aten.reshape.default(index_13, [49, 49, -1]);  index_13 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:55 in _get_relative_position_bias, code: relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous().unsqueeze(0)
        permute_57: "f32[12, 49, 49]" = torch.ops.aten.permute.default(view_121, [2, 0, 1]);  view_121 = None
        clone_38: "f32[12, 49, 49]" = torch.ops.aten.clone.default(permute_57, memory_format = torch.contiguous_format);  permute_57 = None
        unsqueeze_13: "f32[1, 12, 49, 49]" = torch.ops.aten.unsqueeze.default(clone_38, 0);  clone_38 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:191 in shifted_window_attention, code: attn = attn + relative_position_bias
        add_60: "f32[4, 12, 49, 49]" = torch.ops.aten.add.Tensor(view_129, unsqueeze_13);  view_129 = unsqueeze_13 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:207 in shifted_window_attention, code: attn = attn.view(x.size(0) // num_windows, num_windows, num_heads, x.size(1), x.size(1))
        view_134: "f32[1, 4, 12, 49, 49]" = torch.ops.aten.reshape.default(add_60, [1, 4, 12, 49, 49]);  add_60 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:195 in shifted_window_attention, code: attn_mask = x.new_zeros((pad_H, pad_W))
        full_20: "f32[14, 14]" = torch.ops.aten.full.default([14, 14], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:201 in shifted_window_attention, code: attn_mask[h[0] : h[1], w[0] : w[1]] = count
        slice_157: "f32[7, 14]" = torch.ops.aten.slice.Tensor(full_20, 0, 0, -7);  slice_157 = None
        full_default_22: "f32[7, 7]" = torch.ops.aten.full.default([7, 7], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # No stacktrace found for following nodes
        slice_tensor_18: "f32[7, 14]" = torch.ops.aten.slice.Tensor(full_20, 0, 0, -7)
        slice_scatter_default_36: "f32[7, 14]" = torch.ops.aten.slice_scatter.default(slice_tensor_18, full_default_22, 1, 0, -7);  slice_tensor_18 = full_default_22 = None
        slice_scatter_default_37: "f32[14, 14]" = torch.ops.aten.slice_scatter.default(full_20, slice_scatter_default_36, 0, 0, -7);  full_20 = slice_scatter_default_36 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:201 in shifted_window_attention, code: attn_mask[h[0] : h[1], w[0] : w[1]] = count
        slice_165: "f32[7, 14]" = torch.ops.aten.slice.Tensor(slice_scatter_default_37, 0, 0, -7);  slice_165 = None
        full_default_23: "f32[7, 4]" = torch.ops.aten.full.default([7, 4], 1, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # No stacktrace found for following nodes
        slice_tensor_19: "f32[7, 14]" = torch.ops.aten.slice.Tensor(slice_scatter_default_37, 0, 0, -7)
        slice_scatter_default_38: "f32[7, 14]" = torch.ops.aten.slice_scatter.default(slice_tensor_19, full_default_23, 1, -7, -3);  slice_tensor_19 = full_default_23 = None
        slice_scatter_default_39: "f32[14, 14]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_37, slice_scatter_default_38, 0, 0, -7);  slice_scatter_default_37 = slice_scatter_default_38 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:201 in shifted_window_attention, code: attn_mask[h[0] : h[1], w[0] : w[1]] = count
        slice_173: "f32[7, 14]" = torch.ops.aten.slice.Tensor(slice_scatter_default_39, 0, 0, -7);  slice_173 = None
        full_default_24: "f32[7, 3]" = torch.ops.aten.full.default([7, 3], 2, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # No stacktrace found for following nodes
        slice_tensor_20: "f32[7, 14]" = torch.ops.aten.slice.Tensor(slice_scatter_default_39, 0, 0, -7)
        slice_scatter_default_40: "f32[7, 14]" = torch.ops.aten.slice_scatter.default(slice_tensor_20, full_default_24, 1, -3, 9223372036854775807);  slice_tensor_20 = full_default_24 = None
        slice_scatter_default_41: "f32[14, 14]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_39, slice_scatter_default_40, 0, 0, -7);  slice_scatter_default_39 = slice_scatter_default_40 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:201 in shifted_window_attention, code: attn_mask[h[0] : h[1], w[0] : w[1]] = count
        slice_181: "f32[4, 14]" = torch.ops.aten.slice.Tensor(slice_scatter_default_41, 0, -7, -3);  slice_181 = None
        full_default_25: "f32[4, 7]" = torch.ops.aten.full.default([4, 7], 3, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # No stacktrace found for following nodes
        slice_tensor_21: "f32[4, 14]" = torch.ops.aten.slice.Tensor(slice_scatter_default_41, 0, -7, -3)
        slice_scatter_default_42: "f32[4, 14]" = torch.ops.aten.slice_scatter.default(slice_tensor_21, full_default_25, 1, 0, -7);  slice_tensor_21 = full_default_25 = None
        slice_scatter_default_43: "f32[14, 14]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_41, slice_scatter_default_42, 0, -7, -3);  slice_scatter_default_41 = slice_scatter_default_42 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:201 in shifted_window_attention, code: attn_mask[h[0] : h[1], w[0] : w[1]] = count
        slice_189: "f32[4, 14]" = torch.ops.aten.slice.Tensor(slice_scatter_default_43, 0, -7, -3);  slice_189 = None
        full_default_26: "f32[4, 4]" = torch.ops.aten.full.default([4, 4], 4, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # No stacktrace found for following nodes
        slice_tensor_22: "f32[4, 14]" = torch.ops.aten.slice.Tensor(slice_scatter_default_43, 0, -7, -3)
        slice_scatter_default_44: "f32[4, 14]" = torch.ops.aten.slice_scatter.default(slice_tensor_22, full_default_26, 1, -7, -3);  slice_tensor_22 = full_default_26 = None
        slice_scatter_default_45: "f32[14, 14]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_43, slice_scatter_default_44, 0, -7, -3);  slice_scatter_default_43 = slice_scatter_default_44 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:201 in shifted_window_attention, code: attn_mask[h[0] : h[1], w[0] : w[1]] = count
        slice_197: "f32[4, 14]" = torch.ops.aten.slice.Tensor(slice_scatter_default_45, 0, -7, -3);  slice_197 = None
        full_default_27: "f32[4, 3]" = torch.ops.aten.full.default([4, 3], 5, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # No stacktrace found for following nodes
        slice_tensor_23: "f32[4, 14]" = torch.ops.aten.slice.Tensor(slice_scatter_default_45, 0, -7, -3)
        slice_scatter_default_46: "f32[4, 14]" = torch.ops.aten.slice_scatter.default(slice_tensor_23, full_default_27, 1, -3, 9223372036854775807);  slice_tensor_23 = full_default_27 = None
        slice_scatter_default_47: "f32[14, 14]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_45, slice_scatter_default_46, 0, -7, -3);  slice_scatter_default_45 = slice_scatter_default_46 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:201 in shifted_window_attention, code: attn_mask[h[0] : h[1], w[0] : w[1]] = count
        slice_205: "f32[3, 14]" = torch.ops.aten.slice.Tensor(slice_scatter_default_47, 0, -3, 9223372036854775807);  slice_205 = None
        full_default_28: "f32[3, 7]" = torch.ops.aten.full.default([3, 7], 6, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # No stacktrace found for following nodes
        slice_tensor_24: "f32[3, 14]" = torch.ops.aten.slice.Tensor(slice_scatter_default_47, 0, -3, 9223372036854775807)
        slice_scatter_default_48: "f32[3, 14]" = torch.ops.aten.slice_scatter.default(slice_tensor_24, full_default_28, 1, 0, -7);  slice_tensor_24 = full_default_28 = None
        slice_scatter_default_49: "f32[14, 14]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_47, slice_scatter_default_48, 0, -3, 9223372036854775807);  slice_scatter_default_47 = slice_scatter_default_48 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:201 in shifted_window_attention, code: attn_mask[h[0] : h[1], w[0] : w[1]] = count
        slice_213: "f32[3, 14]" = torch.ops.aten.slice.Tensor(slice_scatter_default_49, 0, -3, 9223372036854775807);  slice_213 = None
        full_default_29: "f32[3, 4]" = torch.ops.aten.full.default([3, 4], 7, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # No stacktrace found for following nodes
        slice_tensor_25: "f32[3, 14]" = torch.ops.aten.slice.Tensor(slice_scatter_default_49, 0, -3, 9223372036854775807)
        slice_scatter_default_50: "f32[3, 14]" = torch.ops.aten.slice_scatter.default(slice_tensor_25, full_default_29, 1, -7, -3);  slice_tensor_25 = full_default_29 = None
        slice_scatter_default_51: "f32[14, 14]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_49, slice_scatter_default_50, 0, -3, 9223372036854775807);  slice_scatter_default_49 = slice_scatter_default_50 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:201 in shifted_window_attention, code: attn_mask[h[0] : h[1], w[0] : w[1]] = count
        slice_221: "f32[3, 14]" = torch.ops.aten.slice.Tensor(slice_scatter_default_51, 0, -3, 9223372036854775807);  slice_221 = None
        full_default_30: "f32[3, 3]" = torch.ops.aten.full.default([3, 3], 8, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # No stacktrace found for following nodes
        slice_tensor_26: "f32[3, 14]" = torch.ops.aten.slice.Tensor(slice_scatter_default_51, 0, -3, 9223372036854775807)
        slice_scatter_default_52: "f32[3, 14]" = torch.ops.aten.slice_scatter.default(slice_tensor_26, full_default_30, 1, -3, 9223372036854775807);  slice_tensor_26 = full_default_30 = None
        slice_scatter_default_53: "f32[14, 14]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_51, slice_scatter_default_52, 0, -3, 9223372036854775807);  slice_scatter_default_51 = slice_scatter_default_52 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:204 in shifted_window_attention, code: attn_mask = attn_mask.permute(0, 2, 1, 3).reshape(num_windows, window_size[0] * window_size[1])
        view_132: "f32[2, 7, 2, 7]" = torch.ops.aten.reshape.default(slice_scatter_default_53, [2, 7, 2, 7]);  slice_scatter_default_53 = None
        permute_63: "f32[2, 2, 7, 7]" = torch.ops.aten.permute.default(view_132, [0, 2, 1, 3]);  view_132 = None
        clone_42: "f32[2, 2, 7, 7]" = torch.ops.aten.clone.default(permute_63, memory_format = torch.contiguous_format);  permute_63 = None
        view_133: "f32[4, 49]" = torch.ops.aten.reshape.default(clone_42, [4, 49]);  clone_42 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:205 in shifted_window_attention, code: attn_mask = attn_mask.unsqueeze(1) - attn_mask.unsqueeze(2)
        unsqueeze_14: "f32[4, 1, 49]" = torch.ops.aten.unsqueeze.default(view_133, 1)
        unsqueeze_15: "f32[4, 49, 1]" = torch.ops.aten.unsqueeze.default(view_133, 2);  view_133 = None
        sub_21: "f32[4, 49, 49]" = torch.ops.aten.sub.Tensor(unsqueeze_14, unsqueeze_15);  unsqueeze_14 = unsqueeze_15 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:206 in shifted_window_attention, code: attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        eq_2: "b8[4, 49, 49]" = torch.ops.aten.eq.Scalar(sub_21, 0)
        full_default_32: "f32[]" = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        ne_2: "b8[4, 49, 49]" = torch.ops.aten.ne.Scalar(sub_21, 0)
        full_default_31: "f32[]" = torch.ops.aten.full.default([], -100.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_4: "f32[4, 49, 49]" = torch.ops.aten.where.self(ne_2, full_default_31, sub_21);  ne_2 = full_default_31 = sub_21 = None
        where_5: "f32[4, 49, 49]" = torch.ops.aten.where.self(eq_2, full_default_32, where_4);  eq_2 = full_default_32 = where_4 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:208 in shifted_window_attention, code: attn = attn + attn_mask.unsqueeze(1).unsqueeze(0)
        unsqueeze_16: "f32[4, 1, 49, 49]" = torch.ops.aten.unsqueeze.default(where_5, 1);  where_5 = None
        unsqueeze_17: "f32[1, 4, 1, 49, 49]" = torch.ops.aten.unsqueeze.default(unsqueeze_16, 0);  unsqueeze_16 = None
        add_61: "f32[1, 4, 12, 49, 49]" = torch.ops.aten.add.Tensor(view_134, unsqueeze_17);  view_134 = unsqueeze_17 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:209 in shifted_window_attention, code: attn = attn.view(-1, num_heads, x.size(1), x.size(1))
        view_135: "f32[4, 12, 49, 49]" = torch.ops.aten.reshape.default(add_61, [-1, 12, 49, 49]);  add_61 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_6 = torch.ops.prims.prepare_softmax_online.default(view_135, -1)

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:211 in shifted_window_attention, code: attn = F.softmax(attn, dim=-1)
        getitem_70: "f32[4, 12, 49, 1]" = prepare_softmax_online_default_6[0]
        getitem_71: "f32[4, 12, 49, 1]" = prepare_softmax_online_default_6[1];  prepare_softmax_online_default_6 = None
        sub_tensor_6: "f32[4, 12, 49, 49]" = torch.ops.aten.sub.Tensor(view_135, getitem_70);  view_135 = getitem_70 = None
        exp_default_6: "f32[4, 12, 49, 49]" = torch.ops.aten.exp.default(sub_tensor_6);  sub_tensor_6 = None
        div_5: "f32[4, 12, 49, 49]" = torch.ops.aten.div.Tensor(exp_default_6, getitem_71);  exp_default_6 = getitem_71 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:214 in shifted_window_attention, code: x = attn.matmul(v).transpose(1, 2).reshape(x.size(0), x.size(1), C)
        expand_22: "f32[4, 12, 49, 49]" = torch.ops.aten.expand.default(div_5, [4, 12, 49, 49]);  div_5 = None
        view_136: "f32[48, 49, 49]" = torch.ops.aten.reshape.default(expand_22, [48, 49, 49]);  expand_22 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:181 in shifted_window_attention, code: q, k, v = qkv[0], qkv[1], qkv[2]
        select_17: "f32[4, 12, 49, 32]" = torch.ops.aten.select.int(permute_60, 0, 2);  permute_60 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:214 in shifted_window_attention, code: x = attn.matmul(v).transpose(1, 2).reshape(x.size(0), x.size(1), C)
        expand_23: "f32[4, 12, 49, 32]" = torch.ops.aten.expand.default(select_17, [4, 12, 49, 32]);  select_17 = None
        clone_43: "f32[4, 12, 49, 32]" = torch.ops.aten.clone.default(expand_23, memory_format = torch.contiguous_format);  expand_23 = None
        view_137: "f32[48, 49, 32]" = torch.ops.aten.reshape.default(clone_43, [48, 49, 32]);  clone_43 = None
        bmm_11: "f32[48, 49, 32]" = torch.ops.aten.bmm.default(view_136, view_137);  view_136 = view_137 = None
        view_138: "f32[4, 12, 49, 32]" = torch.ops.aten.reshape.default(bmm_11, [4, 12, 49, 32]);  bmm_11 = None
        permute_64: "f32[4, 49, 12, 32]" = torch.ops.aten.permute.default(view_138, [0, 2, 1, 3]);  view_138 = None
        clone_44: "f32[4, 49, 12, 32]" = torch.ops.aten.clone.default(permute_64, memory_format = torch.contiguous_format);  permute_64 = None
        view_139: "f32[4, 49, 384]" = torch.ops.aten.reshape.default(clone_44, [4, 49, 384]);  clone_44 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:215 in shifted_window_attention, code: x = F.linear(x, proj_weight, proj_bias)
        view_140: "f32[196, 384]" = torch.ops.aten.reshape.default(view_139, [196, 384]);  view_139 = None
        permute_65: "f32[384, 384]" = torch.ops.aten.permute.default(arg86_1, [1, 0]);  arg86_1 = None
        mm_default_24: "f32[196, 384]" = torch.ops.aten.mm.default(view_140, permute_65);  view_140 = permute_65 = None
        add_tensor_24: "f32[196, 384]" = torch.ops.aten.add.Tensor(arg88_1, mm_default_24);  arg88_1 = mm_default_24 = None
        view_141: "f32[4, 49, 384]" = torch.ops.aten.reshape.default(add_tensor_24, [4, 49, 384]);  add_tensor_24 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:219 in shifted_window_attention, code: x = x.view(B, pad_H // window_size[0], pad_W // window_size[1], window_size[0], window_size[1], C)
        view_142: "f32[1, 2, 2, 7, 7, 384]" = torch.ops.aten.reshape.default(view_141, [1, 2, 2, 7, 7, 384]);  view_141 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:220 in shifted_window_attention, code: x = x.permute(0, 1, 3, 2, 4, 5).reshape(B, pad_H, pad_W, C)
        permute_66: "f32[1, 2, 7, 2, 7, 384]" = torch.ops.aten.permute.default(view_142, [0, 1, 3, 2, 4, 5]);  view_142 = None
        clone_45: "f32[1, 2, 7, 2, 7, 384]" = torch.ops.aten.clone.default(permute_66, memory_format = torch.contiguous_format);  permute_66 = None
        view_143: "f32[1, 14, 14, 384]" = torch.ops.aten.reshape.default(clone_45, [1, 14, 14, 384]);  clone_45 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:224 in shifted_window_attention, code: x = torch.roll(x, shifts=(shift_size[0], shift_size[1]), dims=(1, 2))
        iota_10: "i64[14]" = torch.ops.prims.iota.default(14, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        add_62: "i64[14]" = torch.ops.aten.add.Tensor(iota_10, 11);  iota_10 = None
        fmod_10: "i64[14]" = torch.ops.aten.fmod.Scalar(add_62, 14);  add_62 = None
        index_16: "f32[1, 14, 14, 384]" = torch.ops.aten.index.Tensor(view_143, [None, fmod_10]);  view_143 = fmod_10 = None
        iota_11: "i64[14]" = torch.ops.prims.iota.default(14, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        add_63: "i64[14]" = torch.ops.aten.add.Tensor(iota_11, 11);  iota_11 = None
        fmod_11: "i64[14]" = torch.ops.aten.fmod.Scalar(add_63, 14);  add_63 = None
        index_17: "f32[1, 14, 14, 384]" = torch.ops.aten.index.Tensor(index_16, [None, None, fmod_11]);  index_16 = fmod_11 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:453 in forward, code: x = x + self.stochastic_depth(self.attn(self.norm1(x)))
        add_64: "f32[1, 14, 14, 384]" = torch.ops.aten.add.Tensor(add_55, index_17);  add_55 = index_17 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:454 in forward, code: x = x + self.stochastic_depth(self.mlp(self.norm2(x)))
        var_mean_14 = torch.ops.aten.var_mean.correction(add_64, [3], correction = 0, keepdim = True)
        getitem_28: "f32[1, 14, 14, 1]" = var_mean_14[0]
        getitem_29: "f32[1, 14, 14, 1]" = var_mean_14[1];  var_mean_14 = None
        sub_23: "f32[1, 14, 14, 384]" = torch.ops.aten.sub.Tensor(add_64, getitem_29);  getitem_29 = None
        add_65: "f32[1, 14, 14, 1]" = torch.ops.aten.add.Tensor(getitem_28, 1e-05);  getitem_28 = None
        rsqrt_14: "f32[1, 14, 14, 1]" = torch.ops.aten.rsqrt.default(add_65);  add_65 = None
        mul_49: "f32[1, 14, 14, 384]" = torch.ops.aten.mul.Tensor(sub_23, rsqrt_14);  sub_23 = rsqrt_14 = None
        mul_50: "f32[1, 14, 14, 384]" = torch.ops.aten.mul.Tensor(mul_49, arg89_1);  mul_49 = arg89_1 = None
        add_66: "f32[1, 14, 14, 384]" = torch.ops.aten.add.Tensor(mul_50, arg90_1);  mul_50 = arg90_1 = None
        view_144: "f32[196, 384]" = torch.ops.aten.reshape.default(add_66, [196, 384]);  add_66 = None
        permute_67: "f32[384, 1536]" = torch.ops.aten.permute.default(arg91_1, [1, 0]);  arg91_1 = None
        mm_default_23: "f32[196, 1536]" = torch.ops.aten.mm.default(view_144, permute_67);  view_144 = permute_67 = None
        add_tensor_23: "f32[196, 1536]" = torch.ops.aten.add.Tensor(arg92_1, mm_default_23);  arg92_1 = mm_default_23 = None
        view_145: "f32[1, 14, 14, 1536]" = torch.ops.aten.reshape.default(add_tensor_23, [1, 14, 14, 1536]);  add_tensor_23 = None
        mul_51: "f32[1, 14, 14, 1536]" = torch.ops.aten.mul.Tensor(view_145, 0.5)
        mul_52: "f32[1, 14, 14, 1536]" = torch.ops.aten.mul.Tensor(view_145, 0.7071067811865476);  view_145 = None
        erf_5: "f32[1, 14, 14, 1536]" = torch.ops.aten.erf.default(mul_52);  mul_52 = None
        add_67: "f32[1, 14, 14, 1536]" = torch.ops.aten.add.Tensor(erf_5, 1);  erf_5 = None
        mul_53: "f32[1, 14, 14, 1536]" = torch.ops.aten.mul.Tensor(mul_51, add_67);  mul_51 = add_67 = None
        view_146: "f32[196, 1536]" = torch.ops.aten.reshape.default(mul_53, [196, 1536]);  mul_53 = None
        permute_68: "f32[1536, 384]" = torch.ops.aten.permute.default(arg93_1, [1, 0]);  arg93_1 = None
        mm_default_22: "f32[196, 384]" = torch.ops.aten.mm.default(view_146, permute_68);  view_146 = permute_68 = None
        add_tensor_22: "f32[196, 384]" = torch.ops.aten.add.Tensor(arg94_1, mm_default_22);  arg94_1 = mm_default_22 = None
        view_147: "f32[1, 14, 14, 384]" = torch.ops.aten.reshape.default(add_tensor_22, [1, 14, 14, 384]);  add_tensor_22 = None
        add_68: "f32[1, 14, 14, 384]" = torch.ops.aten.add.Tensor(add_64, view_147);  add_64 = view_147 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:453 in forward, code: x = x + self.stochastic_depth(self.attn(self.norm1(x)))
        var_mean_15 = torch.ops.aten.var_mean.correction(add_68, [3], correction = 0, keepdim = True)
        getitem_30: "f32[1, 14, 14, 1]" = var_mean_15[0]
        getitem_31: "f32[1, 14, 14, 1]" = var_mean_15[1];  var_mean_15 = None
        sub_24: "f32[1, 14, 14, 384]" = torch.ops.aten.sub.Tensor(add_68, getitem_31);  getitem_31 = None
        add_69: "f32[1, 14, 14, 1]" = torch.ops.aten.add.Tensor(getitem_30, 1e-05);  getitem_30 = None
        rsqrt_15: "f32[1, 14, 14, 1]" = torch.ops.aten.rsqrt.default(add_69);  add_69 = None
        mul_54: "f32[1, 14, 14, 384]" = torch.ops.aten.mul.Tensor(sub_24, rsqrt_15);  sub_24 = rsqrt_15 = None
        mul_55: "f32[1, 14, 14, 384]" = torch.ops.aten.mul.Tensor(mul_54, arg95_1);  mul_54 = arg95_1 = None
        add_70: "f32[1, 14, 14, 384]" = torch.ops.aten.add.Tensor(mul_55, arg96_1);  mul_55 = arg96_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:171 in shifted_window_attention, code: x = x.view(B, pad_H // window_size[0], window_size[0], pad_W // window_size[1], window_size[1], C)
        view_149: "f32[1, 2, 7, 2, 7, 384]" = torch.ops.aten.reshape.default(add_70, [1, 2, 7, 2, 7, 384]);  add_70 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:172 in shifted_window_attention, code: x = x.permute(0, 1, 3, 2, 4, 5).reshape(B * num_windows, window_size[0] * window_size[1], C)  # B*nW, Ws*Ws, C
        permute_70: "f32[1, 2, 2, 7, 7, 384]" = torch.ops.aten.permute.default(view_149, [0, 1, 3, 2, 4, 5]);  view_149 = None
        clone_47: "f32[1, 2, 2, 7, 7, 384]" = torch.ops.aten.clone.default(permute_70, memory_format = torch.contiguous_format);  permute_70 = None
        view_150: "f32[4, 49, 384]" = torch.ops.aten.reshape.default(clone_47, [4, 49, 384]);  clone_47 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:179 in shifted_window_attention, code: qkv = F.linear(x, qkv_weight, qkv_bias)
        view_151: "f32[196, 384]" = torch.ops.aten.reshape.default(view_150, [196, 384]);  view_150 = None
        permute_71: "f32[384, 1152]" = torch.ops.aten.permute.default(arg99_1, [1, 0]);  arg99_1 = None
        mm_default_21: "f32[196, 1152]" = torch.ops.aten.mm.default(view_151, permute_71);  view_151 = permute_71 = None
        add_tensor_21: "f32[196, 1152]" = torch.ops.aten.add.Tensor(arg101_1, mm_default_21);  arg101_1 = mm_default_21 = None
        view_152: "f32[4, 49, 1152]" = torch.ops.aten.reshape.default(add_tensor_21, [4, 49, 1152]);  add_tensor_21 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:180 in shifted_window_attention, code: qkv = qkv.reshape(x.size(0), x.size(1), 3, num_heads, C // num_heads).permute(2, 0, 3, 1, 4)
        view_153: "f32[4, 49, 3, 12, 32]" = torch.ops.aten.reshape.default(view_152, [4, 49, 3, 12, 32]);  view_152 = None
        permute_72: "f32[3, 4, 12, 49, 32]" = torch.ops.aten.permute.default(view_153, [2, 0, 3, 1, 4]);  view_153 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:181 in shifted_window_attention, code: q, k, v = qkv[0], qkv[1], qkv[2]
        select_18: "f32[4, 12, 49, 32]" = torch.ops.aten.select.int(permute_72, 0, 0)

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:188 in shifted_window_attention, code: q = q * (C // num_heads) ** -0.5
        mul_56: "f32[4, 12, 49, 32]" = torch.ops.aten.mul.Tensor(select_18, 0.1767766952966369);  select_18 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:189 in shifted_window_attention, code: attn = q.matmul(k.transpose(-2, -1))
        expand_24: "f32[4, 12, 49, 32]" = torch.ops.aten.expand.default(mul_56, [4, 12, 49, 32]);  mul_56 = None
        clone_48: "f32[4, 12, 49, 32]" = torch.ops.aten.clone.default(expand_24, memory_format = torch.contiguous_format);  expand_24 = None
        view_154: "f32[48, 49, 32]" = torch.ops.aten.reshape.default(clone_48, [48, 49, 32]);  clone_48 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:181 in shifted_window_attention, code: q, k, v = qkv[0], qkv[1], qkv[2]
        select_19: "f32[4, 12, 49, 32]" = torch.ops.aten.select.int(permute_72, 0, 1)

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:189 in shifted_window_attention, code: attn = q.matmul(k.transpose(-2, -1))
        permute_73: "f32[4, 12, 32, 49]" = torch.ops.aten.permute.default(select_19, [0, 1, 3, 2]);  select_19 = None
        expand_25: "f32[4, 12, 32, 49]" = torch.ops.aten.expand.default(permute_73, [4, 12, 32, 49]);  permute_73 = None
        clone_49: "f32[4, 12, 32, 49]" = torch.ops.aten.clone.default(expand_25, memory_format = torch.contiguous_format);  expand_25 = None
        view_155: "f32[48, 32, 49]" = torch.ops.aten.reshape.default(clone_49, [48, 32, 49]);  clone_49 = None
        bmm_12: "f32[48, 49, 49]" = torch.ops.aten.bmm.default(view_154, view_155);  view_154 = view_155 = None
        view_156: "f32[4, 12, 49, 49]" = torch.ops.aten.reshape.default(bmm_12, [4, 12, 49, 49]);  bmm_12 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:53 in _get_relative_position_bias, code: relative_position_bias = relative_position_bias_table[relative_position_index]  # type: ignore[index]
        index_18: "f32[2401, 12]" = torch.ops.aten.index.Tensor(arg97_1, [arg98_1]);  arg97_1 = arg98_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:54 in _get_relative_position_bias, code: relative_position_bias = relative_position_bias.view(N, N, -1)
        view_148: "f32[49, 49, 12]" = torch.ops.aten.reshape.default(index_18, [49, 49, -1]);  index_18 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:55 in _get_relative_position_bias, code: relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous().unsqueeze(0)
        permute_69: "f32[12, 49, 49]" = torch.ops.aten.permute.default(view_148, [2, 0, 1]);  view_148 = None
        clone_46: "f32[12, 49, 49]" = torch.ops.aten.clone.default(permute_69, memory_format = torch.contiguous_format);  permute_69 = None
        unsqueeze_18: "f32[1, 12, 49, 49]" = torch.ops.aten.unsqueeze.default(clone_46, 0);  clone_46 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:191 in shifted_window_attention, code: attn = attn + relative_position_bias
        add_71: "f32[4, 12, 49, 49]" = torch.ops.aten.add.Tensor(view_156, unsqueeze_18);  view_156 = unsqueeze_18 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_5 = torch.ops.prims.prepare_softmax_online.default(add_71, -1)

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:211 in shifted_window_attention, code: attn = F.softmax(attn, dim=-1)
        getitem_68: "f32[4, 12, 49, 1]" = prepare_softmax_online_default_5[0]
        getitem_69: "f32[4, 12, 49, 1]" = prepare_softmax_online_default_5[1];  prepare_softmax_online_default_5 = None
        sub_tensor_5: "f32[4, 12, 49, 49]" = torch.ops.aten.sub.Tensor(add_71, getitem_68);  add_71 = getitem_68 = None
        exp_default_5: "f32[4, 12, 49, 49]" = torch.ops.aten.exp.default(sub_tensor_5);  sub_tensor_5 = None
        div_6: "f32[4, 12, 49, 49]" = torch.ops.aten.div.Tensor(exp_default_5, getitem_69);  exp_default_5 = getitem_69 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:214 in shifted_window_attention, code: x = attn.matmul(v).transpose(1, 2).reshape(x.size(0), x.size(1), C)
        expand_26: "f32[4, 12, 49, 49]" = torch.ops.aten.expand.default(div_6, [4, 12, 49, 49]);  div_6 = None
        view_157: "f32[48, 49, 49]" = torch.ops.aten.reshape.default(expand_26, [48, 49, 49]);  expand_26 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:181 in shifted_window_attention, code: q, k, v = qkv[0], qkv[1], qkv[2]
        select_20: "f32[4, 12, 49, 32]" = torch.ops.aten.select.int(permute_72, 0, 2);  permute_72 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:214 in shifted_window_attention, code: x = attn.matmul(v).transpose(1, 2).reshape(x.size(0), x.size(1), C)
        expand_27: "f32[4, 12, 49, 32]" = torch.ops.aten.expand.default(select_20, [4, 12, 49, 32]);  select_20 = None
        clone_50: "f32[4, 12, 49, 32]" = torch.ops.aten.clone.default(expand_27, memory_format = torch.contiguous_format);  expand_27 = None
        view_158: "f32[48, 49, 32]" = torch.ops.aten.reshape.default(clone_50, [48, 49, 32]);  clone_50 = None
        bmm_13: "f32[48, 49, 32]" = torch.ops.aten.bmm.default(view_157, view_158);  view_157 = view_158 = None
        view_159: "f32[4, 12, 49, 32]" = torch.ops.aten.reshape.default(bmm_13, [4, 12, 49, 32]);  bmm_13 = None
        permute_74: "f32[4, 49, 12, 32]" = torch.ops.aten.permute.default(view_159, [0, 2, 1, 3]);  view_159 = None
        clone_51: "f32[4, 49, 12, 32]" = torch.ops.aten.clone.default(permute_74, memory_format = torch.contiguous_format);  permute_74 = None
        view_160: "f32[4, 49, 384]" = torch.ops.aten.reshape.default(clone_51, [4, 49, 384]);  clone_51 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:215 in shifted_window_attention, code: x = F.linear(x, proj_weight, proj_bias)
        view_161: "f32[196, 384]" = torch.ops.aten.reshape.default(view_160, [196, 384]);  view_160 = None
        permute_75: "f32[384, 384]" = torch.ops.aten.permute.default(arg100_1, [1, 0]);  arg100_1 = None
        mm_default_20: "f32[196, 384]" = torch.ops.aten.mm.default(view_161, permute_75);  view_161 = permute_75 = None
        add_tensor_20: "f32[196, 384]" = torch.ops.aten.add.Tensor(arg102_1, mm_default_20);  arg102_1 = mm_default_20 = None
        view_162: "f32[4, 49, 384]" = torch.ops.aten.reshape.default(add_tensor_20, [4, 49, 384]);  add_tensor_20 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:219 in shifted_window_attention, code: x = x.view(B, pad_H // window_size[0], pad_W // window_size[1], window_size[0], window_size[1], C)
        view_163: "f32[1, 2, 2, 7, 7, 384]" = torch.ops.aten.reshape.default(view_162, [1, 2, 2, 7, 7, 384]);  view_162 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:220 in shifted_window_attention, code: x = x.permute(0, 1, 3, 2, 4, 5).reshape(B, pad_H, pad_W, C)
        permute_76: "f32[1, 2, 7, 2, 7, 384]" = torch.ops.aten.permute.default(view_163, [0, 1, 3, 2, 4, 5]);  view_163 = None
        clone_52: "f32[1, 2, 7, 2, 7, 384]" = torch.ops.aten.clone.default(permute_76, memory_format = torch.contiguous_format);  permute_76 = None
        view_164: "f32[1, 14, 14, 384]" = torch.ops.aten.reshape.default(clone_52, [1, 14, 14, 384]);  clone_52 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:453 in forward, code: x = x + self.stochastic_depth(self.attn(self.norm1(x)))
        add_72: "f32[1, 14, 14, 384]" = torch.ops.aten.add.Tensor(add_68, view_164);  add_68 = view_164 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:454 in forward, code: x = x + self.stochastic_depth(self.mlp(self.norm2(x)))
        var_mean_16 = torch.ops.aten.var_mean.correction(add_72, [3], correction = 0, keepdim = True)
        getitem_32: "f32[1, 14, 14, 1]" = var_mean_16[0]
        getitem_33: "f32[1, 14, 14, 1]" = var_mean_16[1];  var_mean_16 = None
        sub_26: "f32[1, 14, 14, 384]" = torch.ops.aten.sub.Tensor(add_72, getitem_33);  getitem_33 = None
        add_73: "f32[1, 14, 14, 1]" = torch.ops.aten.add.Tensor(getitem_32, 1e-05);  getitem_32 = None
        rsqrt_16: "f32[1, 14, 14, 1]" = torch.ops.aten.rsqrt.default(add_73);  add_73 = None
        mul_57: "f32[1, 14, 14, 384]" = torch.ops.aten.mul.Tensor(sub_26, rsqrt_16);  sub_26 = rsqrt_16 = None
        mul_58: "f32[1, 14, 14, 384]" = torch.ops.aten.mul.Tensor(mul_57, arg103_1);  mul_57 = arg103_1 = None
        add_74: "f32[1, 14, 14, 384]" = torch.ops.aten.add.Tensor(mul_58, arg104_1);  mul_58 = arg104_1 = None
        view_165: "f32[196, 384]" = torch.ops.aten.reshape.default(add_74, [196, 384]);  add_74 = None
        permute_77: "f32[384, 1536]" = torch.ops.aten.permute.default(arg105_1, [1, 0]);  arg105_1 = None
        mm_default_19: "f32[196, 1536]" = torch.ops.aten.mm.default(view_165, permute_77);  view_165 = permute_77 = None
        add_tensor_19: "f32[196, 1536]" = torch.ops.aten.add.Tensor(arg106_1, mm_default_19);  arg106_1 = mm_default_19 = None
        view_166: "f32[1, 14, 14, 1536]" = torch.ops.aten.reshape.default(add_tensor_19, [1, 14, 14, 1536]);  add_tensor_19 = None
        mul_59: "f32[1, 14, 14, 1536]" = torch.ops.aten.mul.Tensor(view_166, 0.5)
        mul_60: "f32[1, 14, 14, 1536]" = torch.ops.aten.mul.Tensor(view_166, 0.7071067811865476);  view_166 = None
        erf_6: "f32[1, 14, 14, 1536]" = torch.ops.aten.erf.default(mul_60);  mul_60 = None
        add_75: "f32[1, 14, 14, 1536]" = torch.ops.aten.add.Tensor(erf_6, 1);  erf_6 = None
        mul_61: "f32[1, 14, 14, 1536]" = torch.ops.aten.mul.Tensor(mul_59, add_75);  mul_59 = add_75 = None
        view_167: "f32[196, 1536]" = torch.ops.aten.reshape.default(mul_61, [196, 1536]);  mul_61 = None
        permute_78: "f32[1536, 384]" = torch.ops.aten.permute.default(arg107_1, [1, 0]);  arg107_1 = None
        mm_default_18: "f32[196, 384]" = torch.ops.aten.mm.default(view_167, permute_78);  view_167 = permute_78 = None
        add_tensor_18: "f32[196, 384]" = torch.ops.aten.add.Tensor(arg108_1, mm_default_18);  arg108_1 = mm_default_18 = None
        view_168: "f32[1, 14, 14, 384]" = torch.ops.aten.reshape.default(add_tensor_18, [1, 14, 14, 384]);  add_tensor_18 = None
        add_76: "f32[1, 14, 14, 384]" = torch.ops.aten.add.Tensor(add_72, view_168);  add_72 = view_168 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:453 in forward, code: x = x + self.stochastic_depth(self.attn(self.norm1(x)))
        var_mean_17 = torch.ops.aten.var_mean.correction(add_76, [3], correction = 0, keepdim = True)
        getitem_34: "f32[1, 14, 14, 1]" = var_mean_17[0]
        getitem_35: "f32[1, 14, 14, 1]" = var_mean_17[1];  var_mean_17 = None
        sub_27: "f32[1, 14, 14, 384]" = torch.ops.aten.sub.Tensor(add_76, getitem_35);  getitem_35 = None
        add_77: "f32[1, 14, 14, 1]" = torch.ops.aten.add.Tensor(getitem_34, 1e-05);  getitem_34 = None
        rsqrt_17: "f32[1, 14, 14, 1]" = torch.ops.aten.rsqrt.default(add_77);  add_77 = None
        mul_62: "f32[1, 14, 14, 384]" = torch.ops.aten.mul.Tensor(sub_27, rsqrt_17);  sub_27 = rsqrt_17 = None
        mul_63: "f32[1, 14, 14, 384]" = torch.ops.aten.mul.Tensor(mul_62, arg109_1);  mul_62 = arg109_1 = None
        add_78: "f32[1, 14, 14, 384]" = torch.ops.aten.add.Tensor(mul_63, arg110_1);  mul_63 = arg110_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:167 in shifted_window_attention, code: x = torch.roll(x, shifts=(-shift_size[0], -shift_size[1]), dims=(1, 2))
        iota_12: "i64[14]" = torch.ops.prims.iota.default(14, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        add_79: "i64[14]" = torch.ops.aten.add.Tensor(iota_12, 3);  iota_12 = None
        fmod_12: "i64[14]" = torch.ops.aten.fmod.Scalar(add_79, 14);  add_79 = None
        index_20: "f32[1, 14, 14, 384]" = torch.ops.aten.index.Tensor(add_78, [None, fmod_12]);  add_78 = fmod_12 = None
        iota_13: "i64[14]" = torch.ops.prims.iota.default(14, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        add_80: "i64[14]" = torch.ops.aten.add.Tensor(iota_13, 3);  iota_13 = None
        fmod_13: "i64[14]" = torch.ops.aten.fmod.Scalar(add_80, 14);  add_80 = None
        index_21: "f32[1, 14, 14, 384]" = torch.ops.aten.index.Tensor(index_20, [None, None, fmod_13]);  index_20 = fmod_13 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:171 in shifted_window_attention, code: x = x.view(B, pad_H // window_size[0], window_size[0], pad_W // window_size[1], window_size[1], C)
        view_170: "f32[1, 2, 7, 2, 7, 384]" = torch.ops.aten.reshape.default(index_21, [1, 2, 7, 2, 7, 384]);  index_21 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:172 in shifted_window_attention, code: x = x.permute(0, 1, 3, 2, 4, 5).reshape(B * num_windows, window_size[0] * window_size[1], C)  # B*nW, Ws*Ws, C
        permute_80: "f32[1, 2, 2, 7, 7, 384]" = torch.ops.aten.permute.default(view_170, [0, 1, 3, 2, 4, 5]);  view_170 = None
        clone_54: "f32[1, 2, 2, 7, 7, 384]" = torch.ops.aten.clone.default(permute_80, memory_format = torch.contiguous_format);  permute_80 = None
        view_171: "f32[4, 49, 384]" = torch.ops.aten.reshape.default(clone_54, [4, 49, 384]);  clone_54 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:179 in shifted_window_attention, code: qkv = F.linear(x, qkv_weight, qkv_bias)
        view_172: "f32[196, 384]" = torch.ops.aten.reshape.default(view_171, [196, 384]);  view_171 = None
        permute_81: "f32[384, 1152]" = torch.ops.aten.permute.default(arg113_1, [1, 0]);  arg113_1 = None
        mm_default_17: "f32[196, 1152]" = torch.ops.aten.mm.default(view_172, permute_81);  view_172 = permute_81 = None
        add_tensor_17: "f32[196, 1152]" = torch.ops.aten.add.Tensor(arg115_1, mm_default_17);  arg115_1 = mm_default_17 = None
        view_173: "f32[4, 49, 1152]" = torch.ops.aten.reshape.default(add_tensor_17, [4, 49, 1152]);  add_tensor_17 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:180 in shifted_window_attention, code: qkv = qkv.reshape(x.size(0), x.size(1), 3, num_heads, C // num_heads).permute(2, 0, 3, 1, 4)
        view_174: "f32[4, 49, 3, 12, 32]" = torch.ops.aten.reshape.default(view_173, [4, 49, 3, 12, 32]);  view_173 = None
        permute_82: "f32[3, 4, 12, 49, 32]" = torch.ops.aten.permute.default(view_174, [2, 0, 3, 1, 4]);  view_174 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:181 in shifted_window_attention, code: q, k, v = qkv[0], qkv[1], qkv[2]
        select_21: "f32[4, 12, 49, 32]" = torch.ops.aten.select.int(permute_82, 0, 0)

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:188 in shifted_window_attention, code: q = q * (C // num_heads) ** -0.5
        mul_64: "f32[4, 12, 49, 32]" = torch.ops.aten.mul.Tensor(select_21, 0.1767766952966369);  select_21 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:189 in shifted_window_attention, code: attn = q.matmul(k.transpose(-2, -1))
        expand_28: "f32[4, 12, 49, 32]" = torch.ops.aten.expand.default(mul_64, [4, 12, 49, 32]);  mul_64 = None
        clone_55: "f32[4, 12, 49, 32]" = torch.ops.aten.clone.default(expand_28, memory_format = torch.contiguous_format);  expand_28 = None
        view_175: "f32[48, 49, 32]" = torch.ops.aten.reshape.default(clone_55, [48, 49, 32]);  clone_55 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:181 in shifted_window_attention, code: q, k, v = qkv[0], qkv[1], qkv[2]
        select_22: "f32[4, 12, 49, 32]" = torch.ops.aten.select.int(permute_82, 0, 1)

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:189 in shifted_window_attention, code: attn = q.matmul(k.transpose(-2, -1))
        permute_83: "f32[4, 12, 32, 49]" = torch.ops.aten.permute.default(select_22, [0, 1, 3, 2]);  select_22 = None
        expand_29: "f32[4, 12, 32, 49]" = torch.ops.aten.expand.default(permute_83, [4, 12, 32, 49]);  permute_83 = None
        clone_56: "f32[4, 12, 32, 49]" = torch.ops.aten.clone.default(expand_29, memory_format = torch.contiguous_format);  expand_29 = None
        view_176: "f32[48, 32, 49]" = torch.ops.aten.reshape.default(clone_56, [48, 32, 49]);  clone_56 = None
        bmm_14: "f32[48, 49, 49]" = torch.ops.aten.bmm.default(view_175, view_176);  view_175 = view_176 = None
        view_177: "f32[4, 12, 49, 49]" = torch.ops.aten.reshape.default(bmm_14, [4, 12, 49, 49]);  bmm_14 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:53 in _get_relative_position_bias, code: relative_position_bias = relative_position_bias_table[relative_position_index]  # type: ignore[index]
        index_19: "f32[2401, 12]" = torch.ops.aten.index.Tensor(arg111_1, [arg112_1]);  arg111_1 = arg112_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:54 in _get_relative_position_bias, code: relative_position_bias = relative_position_bias.view(N, N, -1)
        view_169: "f32[49, 49, 12]" = torch.ops.aten.reshape.default(index_19, [49, 49, -1]);  index_19 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:55 in _get_relative_position_bias, code: relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous().unsqueeze(0)
        permute_79: "f32[12, 49, 49]" = torch.ops.aten.permute.default(view_169, [2, 0, 1]);  view_169 = None
        clone_53: "f32[12, 49, 49]" = torch.ops.aten.clone.default(permute_79, memory_format = torch.contiguous_format);  permute_79 = None
        unsqueeze_19: "f32[1, 12, 49, 49]" = torch.ops.aten.unsqueeze.default(clone_53, 0);  clone_53 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:191 in shifted_window_attention, code: attn = attn + relative_position_bias
        add_81: "f32[4, 12, 49, 49]" = torch.ops.aten.add.Tensor(view_177, unsqueeze_19);  view_177 = unsqueeze_19 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:207 in shifted_window_attention, code: attn = attn.view(x.size(0) // num_windows, num_windows, num_heads, x.size(1), x.size(1))
        view_182: "f32[1, 4, 12, 49, 49]" = torch.ops.aten.reshape.default(add_81, [1, 4, 12, 49, 49]);  add_81 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:195 in shifted_window_attention, code: attn_mask = x.new_zeros((pad_H, pad_W))
        full_30: "f32[14, 14]" = torch.ops.aten.full.default([14, 14], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:201 in shifted_window_attention, code: attn_mask[h[0] : h[1], w[0] : w[1]] = count
        slice_226: "f32[7, 14]" = torch.ops.aten.slice.Tensor(full_30, 0, 0, -7);  slice_226 = None
        full_default_33: "f32[7, 7]" = torch.ops.aten.full.default([7, 7], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # No stacktrace found for following nodes
        slice_tensor_27: "f32[7, 14]" = torch.ops.aten.slice.Tensor(full_30, 0, 0, -7)
        slice_scatter_default_54: "f32[7, 14]" = torch.ops.aten.slice_scatter.default(slice_tensor_27, full_default_33, 1, 0, -7);  slice_tensor_27 = full_default_33 = None
        slice_scatter_default_55: "f32[14, 14]" = torch.ops.aten.slice_scatter.default(full_30, slice_scatter_default_54, 0, 0, -7);  full_30 = slice_scatter_default_54 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:201 in shifted_window_attention, code: attn_mask[h[0] : h[1], w[0] : w[1]] = count
        slice_234: "f32[7, 14]" = torch.ops.aten.slice.Tensor(slice_scatter_default_55, 0, 0, -7);  slice_234 = None
        full_default_34: "f32[7, 4]" = torch.ops.aten.full.default([7, 4], 1, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # No stacktrace found for following nodes
        slice_tensor_28: "f32[7, 14]" = torch.ops.aten.slice.Tensor(slice_scatter_default_55, 0, 0, -7)
        slice_scatter_default_56: "f32[7, 14]" = torch.ops.aten.slice_scatter.default(slice_tensor_28, full_default_34, 1, -7, -3);  slice_tensor_28 = full_default_34 = None
        slice_scatter_default_57: "f32[14, 14]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_55, slice_scatter_default_56, 0, 0, -7);  slice_scatter_default_55 = slice_scatter_default_56 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:201 in shifted_window_attention, code: attn_mask[h[0] : h[1], w[0] : w[1]] = count
        slice_242: "f32[7, 14]" = torch.ops.aten.slice.Tensor(slice_scatter_default_57, 0, 0, -7);  slice_242 = None
        full_default_35: "f32[7, 3]" = torch.ops.aten.full.default([7, 3], 2, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # No stacktrace found for following nodes
        slice_tensor_29: "f32[7, 14]" = torch.ops.aten.slice.Tensor(slice_scatter_default_57, 0, 0, -7)
        slice_scatter_default_58: "f32[7, 14]" = torch.ops.aten.slice_scatter.default(slice_tensor_29, full_default_35, 1, -3, 9223372036854775807);  slice_tensor_29 = full_default_35 = None
        slice_scatter_default_59: "f32[14, 14]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_57, slice_scatter_default_58, 0, 0, -7);  slice_scatter_default_57 = slice_scatter_default_58 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:201 in shifted_window_attention, code: attn_mask[h[0] : h[1], w[0] : w[1]] = count
        slice_250: "f32[4, 14]" = torch.ops.aten.slice.Tensor(slice_scatter_default_59, 0, -7, -3);  slice_250 = None
        full_default_36: "f32[4, 7]" = torch.ops.aten.full.default([4, 7], 3, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # No stacktrace found for following nodes
        slice_tensor_30: "f32[4, 14]" = torch.ops.aten.slice.Tensor(slice_scatter_default_59, 0, -7, -3)
        slice_scatter_default_60: "f32[4, 14]" = torch.ops.aten.slice_scatter.default(slice_tensor_30, full_default_36, 1, 0, -7);  slice_tensor_30 = full_default_36 = None
        slice_scatter_default_61: "f32[14, 14]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_59, slice_scatter_default_60, 0, -7, -3);  slice_scatter_default_59 = slice_scatter_default_60 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:201 in shifted_window_attention, code: attn_mask[h[0] : h[1], w[0] : w[1]] = count
        slice_258: "f32[4, 14]" = torch.ops.aten.slice.Tensor(slice_scatter_default_61, 0, -7, -3);  slice_258 = None
        full_default_37: "f32[4, 4]" = torch.ops.aten.full.default([4, 4], 4, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # No stacktrace found for following nodes
        slice_tensor_31: "f32[4, 14]" = torch.ops.aten.slice.Tensor(slice_scatter_default_61, 0, -7, -3)
        slice_scatter_default_62: "f32[4, 14]" = torch.ops.aten.slice_scatter.default(slice_tensor_31, full_default_37, 1, -7, -3);  slice_tensor_31 = full_default_37 = None
        slice_scatter_default_63: "f32[14, 14]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_61, slice_scatter_default_62, 0, -7, -3);  slice_scatter_default_61 = slice_scatter_default_62 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:201 in shifted_window_attention, code: attn_mask[h[0] : h[1], w[0] : w[1]] = count
        slice_266: "f32[4, 14]" = torch.ops.aten.slice.Tensor(slice_scatter_default_63, 0, -7, -3);  slice_266 = None
        full_default_38: "f32[4, 3]" = torch.ops.aten.full.default([4, 3], 5, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # No stacktrace found for following nodes
        slice_tensor_32: "f32[4, 14]" = torch.ops.aten.slice.Tensor(slice_scatter_default_63, 0, -7, -3)
        slice_scatter_default_64: "f32[4, 14]" = torch.ops.aten.slice_scatter.default(slice_tensor_32, full_default_38, 1, -3, 9223372036854775807);  slice_tensor_32 = full_default_38 = None
        slice_scatter_default_65: "f32[14, 14]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_63, slice_scatter_default_64, 0, -7, -3);  slice_scatter_default_63 = slice_scatter_default_64 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:201 in shifted_window_attention, code: attn_mask[h[0] : h[1], w[0] : w[1]] = count
        slice_274: "f32[3, 14]" = torch.ops.aten.slice.Tensor(slice_scatter_default_65, 0, -3, 9223372036854775807);  slice_274 = None
        full_default_39: "f32[3, 7]" = torch.ops.aten.full.default([3, 7], 6, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # No stacktrace found for following nodes
        slice_tensor_33: "f32[3, 14]" = torch.ops.aten.slice.Tensor(slice_scatter_default_65, 0, -3, 9223372036854775807)
        slice_scatter_default_66: "f32[3, 14]" = torch.ops.aten.slice_scatter.default(slice_tensor_33, full_default_39, 1, 0, -7);  slice_tensor_33 = full_default_39 = None
        slice_scatter_default_67: "f32[14, 14]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_65, slice_scatter_default_66, 0, -3, 9223372036854775807);  slice_scatter_default_65 = slice_scatter_default_66 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:201 in shifted_window_attention, code: attn_mask[h[0] : h[1], w[0] : w[1]] = count
        slice_282: "f32[3, 14]" = torch.ops.aten.slice.Tensor(slice_scatter_default_67, 0, -3, 9223372036854775807);  slice_282 = None
        full_default_40: "f32[3, 4]" = torch.ops.aten.full.default([3, 4], 7, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # No stacktrace found for following nodes
        slice_tensor_34: "f32[3, 14]" = torch.ops.aten.slice.Tensor(slice_scatter_default_67, 0, -3, 9223372036854775807)
        slice_scatter_default_68: "f32[3, 14]" = torch.ops.aten.slice_scatter.default(slice_tensor_34, full_default_40, 1, -7, -3);  slice_tensor_34 = full_default_40 = None
        slice_scatter_default_69: "f32[14, 14]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_67, slice_scatter_default_68, 0, -3, 9223372036854775807);  slice_scatter_default_67 = slice_scatter_default_68 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:201 in shifted_window_attention, code: attn_mask[h[0] : h[1], w[0] : w[1]] = count
        slice_290: "f32[3, 14]" = torch.ops.aten.slice.Tensor(slice_scatter_default_69, 0, -3, 9223372036854775807);  slice_290 = None
        full_default_41: "f32[3, 3]" = torch.ops.aten.full.default([3, 3], 8, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # No stacktrace found for following nodes
        slice_tensor_35: "f32[3, 14]" = torch.ops.aten.slice.Tensor(slice_scatter_default_69, 0, -3, 9223372036854775807)
        slice_scatter_default_70: "f32[3, 14]" = torch.ops.aten.slice_scatter.default(slice_tensor_35, full_default_41, 1, -3, 9223372036854775807);  slice_tensor_35 = full_default_41 = None
        slice_scatter_default_71: "f32[14, 14]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_69, slice_scatter_default_70, 0, -3, 9223372036854775807);  slice_scatter_default_69 = slice_scatter_default_70 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:204 in shifted_window_attention, code: attn_mask = attn_mask.permute(0, 2, 1, 3).reshape(num_windows, window_size[0] * window_size[1])
        view_180: "f32[2, 7, 2, 7]" = torch.ops.aten.reshape.default(slice_scatter_default_71, [2, 7, 2, 7]);  slice_scatter_default_71 = None
        permute_85: "f32[2, 2, 7, 7]" = torch.ops.aten.permute.default(view_180, [0, 2, 1, 3]);  view_180 = None
        clone_57: "f32[2, 2, 7, 7]" = torch.ops.aten.clone.default(permute_85, memory_format = torch.contiguous_format);  permute_85 = None
        view_181: "f32[4, 49]" = torch.ops.aten.reshape.default(clone_57, [4, 49]);  clone_57 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:205 in shifted_window_attention, code: attn_mask = attn_mask.unsqueeze(1) - attn_mask.unsqueeze(2)
        unsqueeze_20: "f32[4, 1, 49]" = torch.ops.aten.unsqueeze.default(view_181, 1)
        unsqueeze_21: "f32[4, 49, 1]" = torch.ops.aten.unsqueeze.default(view_181, 2);  view_181 = None
        sub_28: "f32[4, 49, 49]" = torch.ops.aten.sub.Tensor(unsqueeze_20, unsqueeze_21);  unsqueeze_20 = unsqueeze_21 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:206 in shifted_window_attention, code: attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        eq_3: "b8[4, 49, 49]" = torch.ops.aten.eq.Scalar(sub_28, 0)
        full_default_43: "f32[]" = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        ne_3: "b8[4, 49, 49]" = torch.ops.aten.ne.Scalar(sub_28, 0)
        full_default_42: "f32[]" = torch.ops.aten.full.default([], -100.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_6: "f32[4, 49, 49]" = torch.ops.aten.where.self(ne_3, full_default_42, sub_28);  ne_3 = full_default_42 = sub_28 = None
        where_7: "f32[4, 49, 49]" = torch.ops.aten.where.self(eq_3, full_default_43, where_6);  eq_3 = full_default_43 = where_6 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:208 in shifted_window_attention, code: attn = attn + attn_mask.unsqueeze(1).unsqueeze(0)
        unsqueeze_22: "f32[4, 1, 49, 49]" = torch.ops.aten.unsqueeze.default(where_7, 1);  where_7 = None
        unsqueeze_23: "f32[1, 4, 1, 49, 49]" = torch.ops.aten.unsqueeze.default(unsqueeze_22, 0);  unsqueeze_22 = None
        add_82: "f32[1, 4, 12, 49, 49]" = torch.ops.aten.add.Tensor(view_182, unsqueeze_23);  view_182 = unsqueeze_23 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:209 in shifted_window_attention, code: attn = attn.view(-1, num_heads, x.size(1), x.size(1))
        view_183: "f32[4, 12, 49, 49]" = torch.ops.aten.reshape.default(add_82, [-1, 12, 49, 49]);  add_82 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_4 = torch.ops.prims.prepare_softmax_online.default(view_183, -1)

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:211 in shifted_window_attention, code: attn = F.softmax(attn, dim=-1)
        getitem_66: "f32[4, 12, 49, 1]" = prepare_softmax_online_default_4[0]
        getitem_67: "f32[4, 12, 49, 1]" = prepare_softmax_online_default_4[1];  prepare_softmax_online_default_4 = None
        sub_tensor_4: "f32[4, 12, 49, 49]" = torch.ops.aten.sub.Tensor(view_183, getitem_66);  view_183 = getitem_66 = None
        exp_default_4: "f32[4, 12, 49, 49]" = torch.ops.aten.exp.default(sub_tensor_4);  sub_tensor_4 = None
        div_7: "f32[4, 12, 49, 49]" = torch.ops.aten.div.Tensor(exp_default_4, getitem_67);  exp_default_4 = getitem_67 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:214 in shifted_window_attention, code: x = attn.matmul(v).transpose(1, 2).reshape(x.size(0), x.size(1), C)
        expand_30: "f32[4, 12, 49, 49]" = torch.ops.aten.expand.default(div_7, [4, 12, 49, 49]);  div_7 = None
        view_184: "f32[48, 49, 49]" = torch.ops.aten.reshape.default(expand_30, [48, 49, 49]);  expand_30 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:181 in shifted_window_attention, code: q, k, v = qkv[0], qkv[1], qkv[2]
        select_23: "f32[4, 12, 49, 32]" = torch.ops.aten.select.int(permute_82, 0, 2);  permute_82 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:214 in shifted_window_attention, code: x = attn.matmul(v).transpose(1, 2).reshape(x.size(0), x.size(1), C)
        expand_31: "f32[4, 12, 49, 32]" = torch.ops.aten.expand.default(select_23, [4, 12, 49, 32]);  select_23 = None
        clone_58: "f32[4, 12, 49, 32]" = torch.ops.aten.clone.default(expand_31, memory_format = torch.contiguous_format);  expand_31 = None
        view_185: "f32[48, 49, 32]" = torch.ops.aten.reshape.default(clone_58, [48, 49, 32]);  clone_58 = None
        bmm_15: "f32[48, 49, 32]" = torch.ops.aten.bmm.default(view_184, view_185);  view_184 = view_185 = None
        view_186: "f32[4, 12, 49, 32]" = torch.ops.aten.reshape.default(bmm_15, [4, 12, 49, 32]);  bmm_15 = None
        permute_86: "f32[4, 49, 12, 32]" = torch.ops.aten.permute.default(view_186, [0, 2, 1, 3]);  view_186 = None
        clone_59: "f32[4, 49, 12, 32]" = torch.ops.aten.clone.default(permute_86, memory_format = torch.contiguous_format);  permute_86 = None
        view_187: "f32[4, 49, 384]" = torch.ops.aten.reshape.default(clone_59, [4, 49, 384]);  clone_59 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:215 in shifted_window_attention, code: x = F.linear(x, proj_weight, proj_bias)
        view_188: "f32[196, 384]" = torch.ops.aten.reshape.default(view_187, [196, 384]);  view_187 = None
        permute_87: "f32[384, 384]" = torch.ops.aten.permute.default(arg114_1, [1, 0]);  arg114_1 = None
        mm_default_16: "f32[196, 384]" = torch.ops.aten.mm.default(view_188, permute_87);  view_188 = permute_87 = None
        add_tensor_16: "f32[196, 384]" = torch.ops.aten.add.Tensor(arg116_1, mm_default_16);  arg116_1 = mm_default_16 = None
        view_189: "f32[4, 49, 384]" = torch.ops.aten.reshape.default(add_tensor_16, [4, 49, 384]);  add_tensor_16 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:219 in shifted_window_attention, code: x = x.view(B, pad_H // window_size[0], pad_W // window_size[1], window_size[0], window_size[1], C)
        view_190: "f32[1, 2, 2, 7, 7, 384]" = torch.ops.aten.reshape.default(view_189, [1, 2, 2, 7, 7, 384]);  view_189 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:220 in shifted_window_attention, code: x = x.permute(0, 1, 3, 2, 4, 5).reshape(B, pad_H, pad_W, C)
        permute_88: "f32[1, 2, 7, 2, 7, 384]" = torch.ops.aten.permute.default(view_190, [0, 1, 3, 2, 4, 5]);  view_190 = None
        clone_60: "f32[1, 2, 7, 2, 7, 384]" = torch.ops.aten.clone.default(permute_88, memory_format = torch.contiguous_format);  permute_88 = None
        view_191: "f32[1, 14, 14, 384]" = torch.ops.aten.reshape.default(clone_60, [1, 14, 14, 384]);  clone_60 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:224 in shifted_window_attention, code: x = torch.roll(x, shifts=(shift_size[0], shift_size[1]), dims=(1, 2))
        iota_14: "i64[14]" = torch.ops.prims.iota.default(14, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        add_83: "i64[14]" = torch.ops.aten.add.Tensor(iota_14, 11);  iota_14 = None
        fmod_14: "i64[14]" = torch.ops.aten.fmod.Scalar(add_83, 14);  add_83 = None
        index_22: "f32[1, 14, 14, 384]" = torch.ops.aten.index.Tensor(view_191, [None, fmod_14]);  view_191 = fmod_14 = None
        iota_15: "i64[14]" = torch.ops.prims.iota.default(14, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        add_84: "i64[14]" = torch.ops.aten.add.Tensor(iota_15, 11);  iota_15 = None
        fmod_15: "i64[14]" = torch.ops.aten.fmod.Scalar(add_84, 14);  add_84 = None
        index_23: "f32[1, 14, 14, 384]" = torch.ops.aten.index.Tensor(index_22, [None, None, fmod_15]);  index_22 = fmod_15 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:453 in forward, code: x = x + self.stochastic_depth(self.attn(self.norm1(x)))
        add_85: "f32[1, 14, 14, 384]" = torch.ops.aten.add.Tensor(add_76, index_23);  add_76 = index_23 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:454 in forward, code: x = x + self.stochastic_depth(self.mlp(self.norm2(x)))
        var_mean_18 = torch.ops.aten.var_mean.correction(add_85, [3], correction = 0, keepdim = True)
        getitem_36: "f32[1, 14, 14, 1]" = var_mean_18[0]
        getitem_37: "f32[1, 14, 14, 1]" = var_mean_18[1];  var_mean_18 = None
        sub_30: "f32[1, 14, 14, 384]" = torch.ops.aten.sub.Tensor(add_85, getitem_37);  getitem_37 = None
        add_86: "f32[1, 14, 14, 1]" = torch.ops.aten.add.Tensor(getitem_36, 1e-05);  getitem_36 = None
        rsqrt_18: "f32[1, 14, 14, 1]" = torch.ops.aten.rsqrt.default(add_86);  add_86 = None
        mul_65: "f32[1, 14, 14, 384]" = torch.ops.aten.mul.Tensor(sub_30, rsqrt_18);  sub_30 = rsqrt_18 = None
        mul_66: "f32[1, 14, 14, 384]" = torch.ops.aten.mul.Tensor(mul_65, arg117_1);  mul_65 = arg117_1 = None
        add_87: "f32[1, 14, 14, 384]" = torch.ops.aten.add.Tensor(mul_66, arg118_1);  mul_66 = arg118_1 = None
        view_192: "f32[196, 384]" = torch.ops.aten.reshape.default(add_87, [196, 384]);  add_87 = None
        permute_89: "f32[384, 1536]" = torch.ops.aten.permute.default(arg119_1, [1, 0]);  arg119_1 = None
        mm_default_15: "f32[196, 1536]" = torch.ops.aten.mm.default(view_192, permute_89);  view_192 = permute_89 = None
        add_tensor_15: "f32[196, 1536]" = torch.ops.aten.add.Tensor(arg120_1, mm_default_15);  arg120_1 = mm_default_15 = None
        view_193: "f32[1, 14, 14, 1536]" = torch.ops.aten.reshape.default(add_tensor_15, [1, 14, 14, 1536]);  add_tensor_15 = None
        mul_67: "f32[1, 14, 14, 1536]" = torch.ops.aten.mul.Tensor(view_193, 0.5)
        mul_68: "f32[1, 14, 14, 1536]" = torch.ops.aten.mul.Tensor(view_193, 0.7071067811865476);  view_193 = None
        erf_7: "f32[1, 14, 14, 1536]" = torch.ops.aten.erf.default(mul_68);  mul_68 = None
        add_88: "f32[1, 14, 14, 1536]" = torch.ops.aten.add.Tensor(erf_7, 1);  erf_7 = None
        mul_69: "f32[1, 14, 14, 1536]" = torch.ops.aten.mul.Tensor(mul_67, add_88);  mul_67 = add_88 = None
        view_194: "f32[196, 1536]" = torch.ops.aten.reshape.default(mul_69, [196, 1536]);  mul_69 = None
        permute_90: "f32[1536, 384]" = torch.ops.aten.permute.default(arg121_1, [1, 0]);  arg121_1 = None
        mm_default_14: "f32[196, 384]" = torch.ops.aten.mm.default(view_194, permute_90);  view_194 = permute_90 = None
        add_tensor_14: "f32[196, 384]" = torch.ops.aten.add.Tensor(arg122_1, mm_default_14);  arg122_1 = mm_default_14 = None
        view_195: "f32[1, 14, 14, 384]" = torch.ops.aten.reshape.default(add_tensor_14, [1, 14, 14, 384]);  add_tensor_14 = None
        add_89: "f32[1, 14, 14, 384]" = torch.ops.aten.add.Tensor(add_85, view_195);  add_85 = view_195 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:453 in forward, code: x = x + self.stochastic_depth(self.attn(self.norm1(x)))
        var_mean_19 = torch.ops.aten.var_mean.correction(add_89, [3], correction = 0, keepdim = True)
        getitem_38: "f32[1, 14, 14, 1]" = var_mean_19[0]
        getitem_39: "f32[1, 14, 14, 1]" = var_mean_19[1];  var_mean_19 = None
        sub_31: "f32[1, 14, 14, 384]" = torch.ops.aten.sub.Tensor(add_89, getitem_39);  getitem_39 = None
        add_90: "f32[1, 14, 14, 1]" = torch.ops.aten.add.Tensor(getitem_38, 1e-05);  getitem_38 = None
        rsqrt_19: "f32[1, 14, 14, 1]" = torch.ops.aten.rsqrt.default(add_90);  add_90 = None
        mul_70: "f32[1, 14, 14, 384]" = torch.ops.aten.mul.Tensor(sub_31, rsqrt_19);  sub_31 = rsqrt_19 = None
        mul_71: "f32[1, 14, 14, 384]" = torch.ops.aten.mul.Tensor(mul_70, arg123_1);  mul_70 = arg123_1 = None
        add_91: "f32[1, 14, 14, 384]" = torch.ops.aten.add.Tensor(mul_71, arg124_1);  mul_71 = arg124_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:171 in shifted_window_attention, code: x = x.view(B, pad_H // window_size[0], window_size[0], pad_W // window_size[1], window_size[1], C)
        view_197: "f32[1, 2, 7, 2, 7, 384]" = torch.ops.aten.reshape.default(add_91, [1, 2, 7, 2, 7, 384]);  add_91 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:172 in shifted_window_attention, code: x = x.permute(0, 1, 3, 2, 4, 5).reshape(B * num_windows, window_size[0] * window_size[1], C)  # B*nW, Ws*Ws, C
        permute_92: "f32[1, 2, 2, 7, 7, 384]" = torch.ops.aten.permute.default(view_197, [0, 1, 3, 2, 4, 5]);  view_197 = None
        clone_62: "f32[1, 2, 2, 7, 7, 384]" = torch.ops.aten.clone.default(permute_92, memory_format = torch.contiguous_format);  permute_92 = None
        view_198: "f32[4, 49, 384]" = torch.ops.aten.reshape.default(clone_62, [4, 49, 384]);  clone_62 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:179 in shifted_window_attention, code: qkv = F.linear(x, qkv_weight, qkv_bias)
        view_199: "f32[196, 384]" = torch.ops.aten.reshape.default(view_198, [196, 384]);  view_198 = None
        permute_93: "f32[384, 1152]" = torch.ops.aten.permute.default(arg127_1, [1, 0]);  arg127_1 = None
        mm_default_13: "f32[196, 1152]" = torch.ops.aten.mm.default(view_199, permute_93);  view_199 = permute_93 = None
        add_tensor_13: "f32[196, 1152]" = torch.ops.aten.add.Tensor(arg129_1, mm_default_13);  arg129_1 = mm_default_13 = None
        view_200: "f32[4, 49, 1152]" = torch.ops.aten.reshape.default(add_tensor_13, [4, 49, 1152]);  add_tensor_13 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:180 in shifted_window_attention, code: qkv = qkv.reshape(x.size(0), x.size(1), 3, num_heads, C // num_heads).permute(2, 0, 3, 1, 4)
        view_201: "f32[4, 49, 3, 12, 32]" = torch.ops.aten.reshape.default(view_200, [4, 49, 3, 12, 32]);  view_200 = None
        permute_94: "f32[3, 4, 12, 49, 32]" = torch.ops.aten.permute.default(view_201, [2, 0, 3, 1, 4]);  view_201 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:181 in shifted_window_attention, code: q, k, v = qkv[0], qkv[1], qkv[2]
        select_24: "f32[4, 12, 49, 32]" = torch.ops.aten.select.int(permute_94, 0, 0)

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:188 in shifted_window_attention, code: q = q * (C // num_heads) ** -0.5
        mul_72: "f32[4, 12, 49, 32]" = torch.ops.aten.mul.Tensor(select_24, 0.1767766952966369);  select_24 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:189 in shifted_window_attention, code: attn = q.matmul(k.transpose(-2, -1))
        expand_32: "f32[4, 12, 49, 32]" = torch.ops.aten.expand.default(mul_72, [4, 12, 49, 32]);  mul_72 = None
        clone_63: "f32[4, 12, 49, 32]" = torch.ops.aten.clone.default(expand_32, memory_format = torch.contiguous_format);  expand_32 = None
        view_202: "f32[48, 49, 32]" = torch.ops.aten.reshape.default(clone_63, [48, 49, 32]);  clone_63 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:181 in shifted_window_attention, code: q, k, v = qkv[0], qkv[1], qkv[2]
        select_25: "f32[4, 12, 49, 32]" = torch.ops.aten.select.int(permute_94, 0, 1)

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:189 in shifted_window_attention, code: attn = q.matmul(k.transpose(-2, -1))
        permute_95: "f32[4, 12, 32, 49]" = torch.ops.aten.permute.default(select_25, [0, 1, 3, 2]);  select_25 = None
        expand_33: "f32[4, 12, 32, 49]" = torch.ops.aten.expand.default(permute_95, [4, 12, 32, 49]);  permute_95 = None
        clone_64: "f32[4, 12, 32, 49]" = torch.ops.aten.clone.default(expand_33, memory_format = torch.contiguous_format);  expand_33 = None
        view_203: "f32[48, 32, 49]" = torch.ops.aten.reshape.default(clone_64, [48, 32, 49]);  clone_64 = None
        bmm_16: "f32[48, 49, 49]" = torch.ops.aten.bmm.default(view_202, view_203);  view_202 = view_203 = None
        view_204: "f32[4, 12, 49, 49]" = torch.ops.aten.reshape.default(bmm_16, [4, 12, 49, 49]);  bmm_16 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:53 in _get_relative_position_bias, code: relative_position_bias = relative_position_bias_table[relative_position_index]  # type: ignore[index]
        index_24: "f32[2401, 12]" = torch.ops.aten.index.Tensor(arg125_1, [arg126_1]);  arg125_1 = arg126_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:54 in _get_relative_position_bias, code: relative_position_bias = relative_position_bias.view(N, N, -1)
        view_196: "f32[49, 49, 12]" = torch.ops.aten.reshape.default(index_24, [49, 49, -1]);  index_24 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:55 in _get_relative_position_bias, code: relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous().unsqueeze(0)
        permute_91: "f32[12, 49, 49]" = torch.ops.aten.permute.default(view_196, [2, 0, 1]);  view_196 = None
        clone_61: "f32[12, 49, 49]" = torch.ops.aten.clone.default(permute_91, memory_format = torch.contiguous_format);  permute_91 = None
        unsqueeze_24: "f32[1, 12, 49, 49]" = torch.ops.aten.unsqueeze.default(clone_61, 0);  clone_61 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:191 in shifted_window_attention, code: attn = attn + relative_position_bias
        add_92: "f32[4, 12, 49, 49]" = torch.ops.aten.add.Tensor(view_204, unsqueeze_24);  view_204 = unsqueeze_24 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_3 = torch.ops.prims.prepare_softmax_online.default(add_92, -1)

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:211 in shifted_window_attention, code: attn = F.softmax(attn, dim=-1)
        getitem_64: "f32[4, 12, 49, 1]" = prepare_softmax_online_default_3[0]
        getitem_65: "f32[4, 12, 49, 1]" = prepare_softmax_online_default_3[1];  prepare_softmax_online_default_3 = None
        sub_tensor_3: "f32[4, 12, 49, 49]" = torch.ops.aten.sub.Tensor(add_92, getitem_64);  add_92 = getitem_64 = None
        exp_default_3: "f32[4, 12, 49, 49]" = torch.ops.aten.exp.default(sub_tensor_3);  sub_tensor_3 = None
        div_8: "f32[4, 12, 49, 49]" = torch.ops.aten.div.Tensor(exp_default_3, getitem_65);  exp_default_3 = getitem_65 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:214 in shifted_window_attention, code: x = attn.matmul(v).transpose(1, 2).reshape(x.size(0), x.size(1), C)
        expand_34: "f32[4, 12, 49, 49]" = torch.ops.aten.expand.default(div_8, [4, 12, 49, 49]);  div_8 = None
        view_205: "f32[48, 49, 49]" = torch.ops.aten.reshape.default(expand_34, [48, 49, 49]);  expand_34 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:181 in shifted_window_attention, code: q, k, v = qkv[0], qkv[1], qkv[2]
        select_26: "f32[4, 12, 49, 32]" = torch.ops.aten.select.int(permute_94, 0, 2);  permute_94 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:214 in shifted_window_attention, code: x = attn.matmul(v).transpose(1, 2).reshape(x.size(0), x.size(1), C)
        expand_35: "f32[4, 12, 49, 32]" = torch.ops.aten.expand.default(select_26, [4, 12, 49, 32]);  select_26 = None
        clone_65: "f32[4, 12, 49, 32]" = torch.ops.aten.clone.default(expand_35, memory_format = torch.contiguous_format);  expand_35 = None
        view_206: "f32[48, 49, 32]" = torch.ops.aten.reshape.default(clone_65, [48, 49, 32]);  clone_65 = None
        bmm_17: "f32[48, 49, 32]" = torch.ops.aten.bmm.default(view_205, view_206);  view_205 = view_206 = None
        view_207: "f32[4, 12, 49, 32]" = torch.ops.aten.reshape.default(bmm_17, [4, 12, 49, 32]);  bmm_17 = None
        permute_96: "f32[4, 49, 12, 32]" = torch.ops.aten.permute.default(view_207, [0, 2, 1, 3]);  view_207 = None
        clone_66: "f32[4, 49, 12, 32]" = torch.ops.aten.clone.default(permute_96, memory_format = torch.contiguous_format);  permute_96 = None
        view_208: "f32[4, 49, 384]" = torch.ops.aten.reshape.default(clone_66, [4, 49, 384]);  clone_66 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:215 in shifted_window_attention, code: x = F.linear(x, proj_weight, proj_bias)
        view_209: "f32[196, 384]" = torch.ops.aten.reshape.default(view_208, [196, 384]);  view_208 = None
        permute_97: "f32[384, 384]" = torch.ops.aten.permute.default(arg128_1, [1, 0]);  arg128_1 = None
        mm_default_12: "f32[196, 384]" = torch.ops.aten.mm.default(view_209, permute_97);  view_209 = permute_97 = None
        add_tensor_12: "f32[196, 384]" = torch.ops.aten.add.Tensor(arg130_1, mm_default_12);  arg130_1 = mm_default_12 = None
        view_210: "f32[4, 49, 384]" = torch.ops.aten.reshape.default(add_tensor_12, [4, 49, 384]);  add_tensor_12 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:219 in shifted_window_attention, code: x = x.view(B, pad_H // window_size[0], pad_W // window_size[1], window_size[0], window_size[1], C)
        view_211: "f32[1, 2, 2, 7, 7, 384]" = torch.ops.aten.reshape.default(view_210, [1, 2, 2, 7, 7, 384]);  view_210 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:220 in shifted_window_attention, code: x = x.permute(0, 1, 3, 2, 4, 5).reshape(B, pad_H, pad_W, C)
        permute_98: "f32[1, 2, 7, 2, 7, 384]" = torch.ops.aten.permute.default(view_211, [0, 1, 3, 2, 4, 5]);  view_211 = None
        clone_67: "f32[1, 2, 7, 2, 7, 384]" = torch.ops.aten.clone.default(permute_98, memory_format = torch.contiguous_format);  permute_98 = None
        view_212: "f32[1, 14, 14, 384]" = torch.ops.aten.reshape.default(clone_67, [1, 14, 14, 384]);  clone_67 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:453 in forward, code: x = x + self.stochastic_depth(self.attn(self.norm1(x)))
        add_93: "f32[1, 14, 14, 384]" = torch.ops.aten.add.Tensor(add_89, view_212);  add_89 = view_212 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:454 in forward, code: x = x + self.stochastic_depth(self.mlp(self.norm2(x)))
        var_mean_20 = torch.ops.aten.var_mean.correction(add_93, [3], correction = 0, keepdim = True)
        getitem_40: "f32[1, 14, 14, 1]" = var_mean_20[0]
        getitem_41: "f32[1, 14, 14, 1]" = var_mean_20[1];  var_mean_20 = None
        sub_33: "f32[1, 14, 14, 384]" = torch.ops.aten.sub.Tensor(add_93, getitem_41);  getitem_41 = None
        add_94: "f32[1, 14, 14, 1]" = torch.ops.aten.add.Tensor(getitem_40, 1e-05);  getitem_40 = None
        rsqrt_20: "f32[1, 14, 14, 1]" = torch.ops.aten.rsqrt.default(add_94);  add_94 = None
        mul_73: "f32[1, 14, 14, 384]" = torch.ops.aten.mul.Tensor(sub_33, rsqrt_20);  sub_33 = rsqrt_20 = None
        mul_74: "f32[1, 14, 14, 384]" = torch.ops.aten.mul.Tensor(mul_73, arg131_1);  mul_73 = arg131_1 = None
        add_95: "f32[1, 14, 14, 384]" = torch.ops.aten.add.Tensor(mul_74, arg132_1);  mul_74 = arg132_1 = None
        view_213: "f32[196, 384]" = torch.ops.aten.reshape.default(add_95, [196, 384]);  add_95 = None
        permute_99: "f32[384, 1536]" = torch.ops.aten.permute.default(arg133_1, [1, 0]);  arg133_1 = None
        mm_default_11: "f32[196, 1536]" = torch.ops.aten.mm.default(view_213, permute_99);  view_213 = permute_99 = None
        add_tensor_11: "f32[196, 1536]" = torch.ops.aten.add.Tensor(arg134_1, mm_default_11);  arg134_1 = mm_default_11 = None
        view_214: "f32[1, 14, 14, 1536]" = torch.ops.aten.reshape.default(add_tensor_11, [1, 14, 14, 1536]);  add_tensor_11 = None
        mul_75: "f32[1, 14, 14, 1536]" = torch.ops.aten.mul.Tensor(view_214, 0.5)
        mul_76: "f32[1, 14, 14, 1536]" = torch.ops.aten.mul.Tensor(view_214, 0.7071067811865476);  view_214 = None
        erf_8: "f32[1, 14, 14, 1536]" = torch.ops.aten.erf.default(mul_76);  mul_76 = None
        add_96: "f32[1, 14, 14, 1536]" = torch.ops.aten.add.Tensor(erf_8, 1);  erf_8 = None
        mul_77: "f32[1, 14, 14, 1536]" = torch.ops.aten.mul.Tensor(mul_75, add_96);  mul_75 = add_96 = None
        view_215: "f32[196, 1536]" = torch.ops.aten.reshape.default(mul_77, [196, 1536]);  mul_77 = None
        permute_100: "f32[1536, 384]" = torch.ops.aten.permute.default(arg135_1, [1, 0]);  arg135_1 = None
        mm_default_10: "f32[196, 384]" = torch.ops.aten.mm.default(view_215, permute_100);  view_215 = permute_100 = None
        add_tensor_10: "f32[196, 384]" = torch.ops.aten.add.Tensor(arg136_1, mm_default_10);  arg136_1 = mm_default_10 = None
        view_216: "f32[1, 14, 14, 384]" = torch.ops.aten.reshape.default(add_tensor_10, [1, 14, 14, 384]);  add_tensor_10 = None
        add_97: "f32[1, 14, 14, 384]" = torch.ops.aten.add.Tensor(add_93, view_216);  add_93 = view_216 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:453 in forward, code: x = x + self.stochastic_depth(self.attn(self.norm1(x)))
        var_mean_21 = torch.ops.aten.var_mean.correction(add_97, [3], correction = 0, keepdim = True)
        getitem_42: "f32[1, 14, 14, 1]" = var_mean_21[0]
        getitem_43: "f32[1, 14, 14, 1]" = var_mean_21[1];  var_mean_21 = None
        sub_34: "f32[1, 14, 14, 384]" = torch.ops.aten.sub.Tensor(add_97, getitem_43);  getitem_43 = None
        add_98: "f32[1, 14, 14, 1]" = torch.ops.aten.add.Tensor(getitem_42, 1e-05);  getitem_42 = None
        rsqrt_21: "f32[1, 14, 14, 1]" = torch.ops.aten.rsqrt.default(add_98);  add_98 = None
        mul_78: "f32[1, 14, 14, 384]" = torch.ops.aten.mul.Tensor(sub_34, rsqrt_21);  sub_34 = rsqrt_21 = None
        mul_79: "f32[1, 14, 14, 384]" = torch.ops.aten.mul.Tensor(mul_78, arg137_1);  mul_78 = arg137_1 = None
        add_99: "f32[1, 14, 14, 384]" = torch.ops.aten.add.Tensor(mul_79, arg138_1);  mul_79 = arg138_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:167 in shifted_window_attention, code: x = torch.roll(x, shifts=(-shift_size[0], -shift_size[1]), dims=(1, 2))
        iota_16: "i64[14]" = torch.ops.prims.iota.default(14, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        add_100: "i64[14]" = torch.ops.aten.add.Tensor(iota_16, 3);  iota_16 = None
        fmod_16: "i64[14]" = torch.ops.aten.fmod.Scalar(add_100, 14);  add_100 = None
        index_26: "f32[1, 14, 14, 384]" = torch.ops.aten.index.Tensor(add_99, [None, fmod_16]);  add_99 = fmod_16 = None
        iota_17: "i64[14]" = torch.ops.prims.iota.default(14, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        add_101: "i64[14]" = torch.ops.aten.add.Tensor(iota_17, 3);  iota_17 = None
        fmod_17: "i64[14]" = torch.ops.aten.fmod.Scalar(add_101, 14);  add_101 = None
        index_27: "f32[1, 14, 14, 384]" = torch.ops.aten.index.Tensor(index_26, [None, None, fmod_17]);  index_26 = fmod_17 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:171 in shifted_window_attention, code: x = x.view(B, pad_H // window_size[0], window_size[0], pad_W // window_size[1], window_size[1], C)
        view_218: "f32[1, 2, 7, 2, 7, 384]" = torch.ops.aten.reshape.default(index_27, [1, 2, 7, 2, 7, 384]);  index_27 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:172 in shifted_window_attention, code: x = x.permute(0, 1, 3, 2, 4, 5).reshape(B * num_windows, window_size[0] * window_size[1], C)  # B*nW, Ws*Ws, C
        permute_102: "f32[1, 2, 2, 7, 7, 384]" = torch.ops.aten.permute.default(view_218, [0, 1, 3, 2, 4, 5]);  view_218 = None
        clone_69: "f32[1, 2, 2, 7, 7, 384]" = torch.ops.aten.clone.default(permute_102, memory_format = torch.contiguous_format);  permute_102 = None
        view_219: "f32[4, 49, 384]" = torch.ops.aten.reshape.default(clone_69, [4, 49, 384]);  clone_69 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:179 in shifted_window_attention, code: qkv = F.linear(x, qkv_weight, qkv_bias)
        view_220: "f32[196, 384]" = torch.ops.aten.reshape.default(view_219, [196, 384]);  view_219 = None
        permute_103: "f32[384, 1152]" = torch.ops.aten.permute.default(arg141_1, [1, 0]);  arg141_1 = None
        mm_default_9: "f32[196, 1152]" = torch.ops.aten.mm.default(view_220, permute_103);  view_220 = permute_103 = None
        add_tensor_9: "f32[196, 1152]" = torch.ops.aten.add.Tensor(arg143_1, mm_default_9);  arg143_1 = mm_default_9 = None
        view_221: "f32[4, 49, 1152]" = torch.ops.aten.reshape.default(add_tensor_9, [4, 49, 1152]);  add_tensor_9 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:180 in shifted_window_attention, code: qkv = qkv.reshape(x.size(0), x.size(1), 3, num_heads, C // num_heads).permute(2, 0, 3, 1, 4)
        view_222: "f32[4, 49, 3, 12, 32]" = torch.ops.aten.reshape.default(view_221, [4, 49, 3, 12, 32]);  view_221 = None
        permute_104: "f32[3, 4, 12, 49, 32]" = torch.ops.aten.permute.default(view_222, [2, 0, 3, 1, 4]);  view_222 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:181 in shifted_window_attention, code: q, k, v = qkv[0], qkv[1], qkv[2]
        select_27: "f32[4, 12, 49, 32]" = torch.ops.aten.select.int(permute_104, 0, 0)

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:188 in shifted_window_attention, code: q = q * (C // num_heads) ** -0.5
        mul_80: "f32[4, 12, 49, 32]" = torch.ops.aten.mul.Tensor(select_27, 0.1767766952966369);  select_27 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:189 in shifted_window_attention, code: attn = q.matmul(k.transpose(-2, -1))
        expand_36: "f32[4, 12, 49, 32]" = torch.ops.aten.expand.default(mul_80, [4, 12, 49, 32]);  mul_80 = None
        clone_70: "f32[4, 12, 49, 32]" = torch.ops.aten.clone.default(expand_36, memory_format = torch.contiguous_format);  expand_36 = None
        view_223: "f32[48, 49, 32]" = torch.ops.aten.reshape.default(clone_70, [48, 49, 32]);  clone_70 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:181 in shifted_window_attention, code: q, k, v = qkv[0], qkv[1], qkv[2]
        select_28: "f32[4, 12, 49, 32]" = torch.ops.aten.select.int(permute_104, 0, 1)

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:189 in shifted_window_attention, code: attn = q.matmul(k.transpose(-2, -1))
        permute_105: "f32[4, 12, 32, 49]" = torch.ops.aten.permute.default(select_28, [0, 1, 3, 2]);  select_28 = None
        expand_37: "f32[4, 12, 32, 49]" = torch.ops.aten.expand.default(permute_105, [4, 12, 32, 49]);  permute_105 = None
        clone_71: "f32[4, 12, 32, 49]" = torch.ops.aten.clone.default(expand_37, memory_format = torch.contiguous_format);  expand_37 = None
        view_224: "f32[48, 32, 49]" = torch.ops.aten.reshape.default(clone_71, [48, 32, 49]);  clone_71 = None
        bmm_18: "f32[48, 49, 49]" = torch.ops.aten.bmm.default(view_223, view_224);  view_223 = view_224 = None
        view_225: "f32[4, 12, 49, 49]" = torch.ops.aten.reshape.default(bmm_18, [4, 12, 49, 49]);  bmm_18 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:53 in _get_relative_position_bias, code: relative_position_bias = relative_position_bias_table[relative_position_index]  # type: ignore[index]
        index_25: "f32[2401, 12]" = torch.ops.aten.index.Tensor(arg139_1, [arg140_1]);  arg139_1 = arg140_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:54 in _get_relative_position_bias, code: relative_position_bias = relative_position_bias.view(N, N, -1)
        view_217: "f32[49, 49, 12]" = torch.ops.aten.reshape.default(index_25, [49, 49, -1]);  index_25 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:55 in _get_relative_position_bias, code: relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous().unsqueeze(0)
        permute_101: "f32[12, 49, 49]" = torch.ops.aten.permute.default(view_217, [2, 0, 1]);  view_217 = None
        clone_68: "f32[12, 49, 49]" = torch.ops.aten.clone.default(permute_101, memory_format = torch.contiguous_format);  permute_101 = None
        unsqueeze_25: "f32[1, 12, 49, 49]" = torch.ops.aten.unsqueeze.default(clone_68, 0);  clone_68 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:191 in shifted_window_attention, code: attn = attn + relative_position_bias
        add_102: "f32[4, 12, 49, 49]" = torch.ops.aten.add.Tensor(view_225, unsqueeze_25);  view_225 = unsqueeze_25 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:207 in shifted_window_attention, code: attn = attn.view(x.size(0) // num_windows, num_windows, num_heads, x.size(1), x.size(1))
        view_230: "f32[1, 4, 12, 49, 49]" = torch.ops.aten.reshape.default(add_102, [1, 4, 12, 49, 49]);  add_102 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:195 in shifted_window_attention, code: attn_mask = x.new_zeros((pad_H, pad_W))
        full_40: "f32[14, 14]" = torch.ops.aten.full.default([14, 14], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:201 in shifted_window_attention, code: attn_mask[h[0] : h[1], w[0] : w[1]] = count
        slice_295: "f32[7, 14]" = torch.ops.aten.slice.Tensor(full_40, 0, 0, -7);  slice_295 = None
        full_default_44: "f32[7, 7]" = torch.ops.aten.full.default([7, 7], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # No stacktrace found for following nodes
        slice_tensor_36: "f32[7, 14]" = torch.ops.aten.slice.Tensor(full_40, 0, 0, -7)
        slice_scatter_default_72: "f32[7, 14]" = torch.ops.aten.slice_scatter.default(slice_tensor_36, full_default_44, 1, 0, -7);  slice_tensor_36 = full_default_44 = None
        slice_scatter_default_73: "f32[14, 14]" = torch.ops.aten.slice_scatter.default(full_40, slice_scatter_default_72, 0, 0, -7);  full_40 = slice_scatter_default_72 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:201 in shifted_window_attention, code: attn_mask[h[0] : h[1], w[0] : w[1]] = count
        slice_303: "f32[7, 14]" = torch.ops.aten.slice.Tensor(slice_scatter_default_73, 0, 0, -7);  slice_303 = None
        full_default_45: "f32[7, 4]" = torch.ops.aten.full.default([7, 4], 1, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # No stacktrace found for following nodes
        slice_tensor_37: "f32[7, 14]" = torch.ops.aten.slice.Tensor(slice_scatter_default_73, 0, 0, -7)
        slice_scatter_default_74: "f32[7, 14]" = torch.ops.aten.slice_scatter.default(slice_tensor_37, full_default_45, 1, -7, -3);  slice_tensor_37 = full_default_45 = None
        slice_scatter_default_75: "f32[14, 14]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_73, slice_scatter_default_74, 0, 0, -7);  slice_scatter_default_73 = slice_scatter_default_74 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:201 in shifted_window_attention, code: attn_mask[h[0] : h[1], w[0] : w[1]] = count
        slice_311: "f32[7, 14]" = torch.ops.aten.slice.Tensor(slice_scatter_default_75, 0, 0, -7);  slice_311 = None
        full_default_46: "f32[7, 3]" = torch.ops.aten.full.default([7, 3], 2, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # No stacktrace found for following nodes
        slice_tensor_38: "f32[7, 14]" = torch.ops.aten.slice.Tensor(slice_scatter_default_75, 0, 0, -7)
        slice_scatter_default_76: "f32[7, 14]" = torch.ops.aten.slice_scatter.default(slice_tensor_38, full_default_46, 1, -3, 9223372036854775807);  slice_tensor_38 = full_default_46 = None
        slice_scatter_default_77: "f32[14, 14]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_75, slice_scatter_default_76, 0, 0, -7);  slice_scatter_default_75 = slice_scatter_default_76 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:201 in shifted_window_attention, code: attn_mask[h[0] : h[1], w[0] : w[1]] = count
        slice_319: "f32[4, 14]" = torch.ops.aten.slice.Tensor(slice_scatter_default_77, 0, -7, -3);  slice_319 = None
        full_default_47: "f32[4, 7]" = torch.ops.aten.full.default([4, 7], 3, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # No stacktrace found for following nodes
        slice_tensor_39: "f32[4, 14]" = torch.ops.aten.slice.Tensor(slice_scatter_default_77, 0, -7, -3)
        slice_scatter_default_78: "f32[4, 14]" = torch.ops.aten.slice_scatter.default(slice_tensor_39, full_default_47, 1, 0, -7);  slice_tensor_39 = full_default_47 = None
        slice_scatter_default_79: "f32[14, 14]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_77, slice_scatter_default_78, 0, -7, -3);  slice_scatter_default_77 = slice_scatter_default_78 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:201 in shifted_window_attention, code: attn_mask[h[0] : h[1], w[0] : w[1]] = count
        slice_327: "f32[4, 14]" = torch.ops.aten.slice.Tensor(slice_scatter_default_79, 0, -7, -3);  slice_327 = None
        full_default_48: "f32[4, 4]" = torch.ops.aten.full.default([4, 4], 4, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # No stacktrace found for following nodes
        slice_tensor_40: "f32[4, 14]" = torch.ops.aten.slice.Tensor(slice_scatter_default_79, 0, -7, -3)
        slice_scatter_default_80: "f32[4, 14]" = torch.ops.aten.slice_scatter.default(slice_tensor_40, full_default_48, 1, -7, -3);  slice_tensor_40 = full_default_48 = None
        slice_scatter_default_81: "f32[14, 14]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_79, slice_scatter_default_80, 0, -7, -3);  slice_scatter_default_79 = slice_scatter_default_80 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:201 in shifted_window_attention, code: attn_mask[h[0] : h[1], w[0] : w[1]] = count
        slice_335: "f32[4, 14]" = torch.ops.aten.slice.Tensor(slice_scatter_default_81, 0, -7, -3);  slice_335 = None
        full_default_49: "f32[4, 3]" = torch.ops.aten.full.default([4, 3], 5, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # No stacktrace found for following nodes
        slice_tensor_41: "f32[4, 14]" = torch.ops.aten.slice.Tensor(slice_scatter_default_81, 0, -7, -3)
        slice_scatter_default_82: "f32[4, 14]" = torch.ops.aten.slice_scatter.default(slice_tensor_41, full_default_49, 1, -3, 9223372036854775807);  slice_tensor_41 = full_default_49 = None
        slice_scatter_default_83: "f32[14, 14]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_81, slice_scatter_default_82, 0, -7, -3);  slice_scatter_default_81 = slice_scatter_default_82 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:201 in shifted_window_attention, code: attn_mask[h[0] : h[1], w[0] : w[1]] = count
        slice_343: "f32[3, 14]" = torch.ops.aten.slice.Tensor(slice_scatter_default_83, 0, -3, 9223372036854775807);  slice_343 = None
        full_default_50: "f32[3, 7]" = torch.ops.aten.full.default([3, 7], 6, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # No stacktrace found for following nodes
        slice_tensor_42: "f32[3, 14]" = torch.ops.aten.slice.Tensor(slice_scatter_default_83, 0, -3, 9223372036854775807)
        slice_scatter_default_84: "f32[3, 14]" = torch.ops.aten.slice_scatter.default(slice_tensor_42, full_default_50, 1, 0, -7);  slice_tensor_42 = full_default_50 = None
        slice_scatter_default_85: "f32[14, 14]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_83, slice_scatter_default_84, 0, -3, 9223372036854775807);  slice_scatter_default_83 = slice_scatter_default_84 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:201 in shifted_window_attention, code: attn_mask[h[0] : h[1], w[0] : w[1]] = count
        slice_351: "f32[3, 14]" = torch.ops.aten.slice.Tensor(slice_scatter_default_85, 0, -3, 9223372036854775807);  slice_351 = None
        full_default_51: "f32[3, 4]" = torch.ops.aten.full.default([3, 4], 7, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # No stacktrace found for following nodes
        slice_tensor_43: "f32[3, 14]" = torch.ops.aten.slice.Tensor(slice_scatter_default_85, 0, -3, 9223372036854775807)
        slice_scatter_default_86: "f32[3, 14]" = torch.ops.aten.slice_scatter.default(slice_tensor_43, full_default_51, 1, -7, -3);  slice_tensor_43 = full_default_51 = None
        slice_scatter_default_87: "f32[14, 14]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_85, slice_scatter_default_86, 0, -3, 9223372036854775807);  slice_scatter_default_85 = slice_scatter_default_86 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:201 in shifted_window_attention, code: attn_mask[h[0] : h[1], w[0] : w[1]] = count
        slice_359: "f32[3, 14]" = torch.ops.aten.slice.Tensor(slice_scatter_default_87, 0, -3, 9223372036854775807);  slice_359 = None
        full_default_52: "f32[3, 3]" = torch.ops.aten.full.default([3, 3], 8, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)

        # No stacktrace found for following nodes
        slice_tensor_44: "f32[3, 14]" = torch.ops.aten.slice.Tensor(slice_scatter_default_87, 0, -3, 9223372036854775807)
        slice_scatter_default_88: "f32[3, 14]" = torch.ops.aten.slice_scatter.default(slice_tensor_44, full_default_52, 1, -3, 9223372036854775807);  slice_tensor_44 = full_default_52 = None
        slice_scatter_default_89: "f32[14, 14]" = torch.ops.aten.slice_scatter.default(slice_scatter_default_87, slice_scatter_default_88, 0, -3, 9223372036854775807);  slice_scatter_default_87 = slice_scatter_default_88 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:204 in shifted_window_attention, code: attn_mask = attn_mask.permute(0, 2, 1, 3).reshape(num_windows, window_size[0] * window_size[1])
        view_228: "f32[2, 7, 2, 7]" = torch.ops.aten.reshape.default(slice_scatter_default_89, [2, 7, 2, 7]);  slice_scatter_default_89 = None
        permute_107: "f32[2, 2, 7, 7]" = torch.ops.aten.permute.default(view_228, [0, 2, 1, 3]);  view_228 = None
        clone_72: "f32[2, 2, 7, 7]" = torch.ops.aten.clone.default(permute_107, memory_format = torch.contiguous_format);  permute_107 = None
        view_229: "f32[4, 49]" = torch.ops.aten.reshape.default(clone_72, [4, 49]);  clone_72 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:205 in shifted_window_attention, code: attn_mask = attn_mask.unsqueeze(1) - attn_mask.unsqueeze(2)
        unsqueeze_26: "f32[4, 1, 49]" = torch.ops.aten.unsqueeze.default(view_229, 1)
        unsqueeze_27: "f32[4, 49, 1]" = torch.ops.aten.unsqueeze.default(view_229, 2);  view_229 = None
        sub_35: "f32[4, 49, 49]" = torch.ops.aten.sub.Tensor(unsqueeze_26, unsqueeze_27);  unsqueeze_26 = unsqueeze_27 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:206 in shifted_window_attention, code: attn_mask = attn_mask.masked_fill(attn_mask != 0, float(-100.0)).masked_fill(attn_mask == 0, float(0.0))
        eq_4: "b8[4, 49, 49]" = torch.ops.aten.eq.Scalar(sub_35, 0)
        full_default_54: "f32[]" = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        ne_4: "b8[4, 49, 49]" = torch.ops.aten.ne.Scalar(sub_35, 0)
        full_default_53: "f32[]" = torch.ops.aten.full.default([], -100.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where_8: "f32[4, 49, 49]" = torch.ops.aten.where.self(ne_4, full_default_53, sub_35);  ne_4 = full_default_53 = sub_35 = None
        where_9: "f32[4, 49, 49]" = torch.ops.aten.where.self(eq_4, full_default_54, where_8);  eq_4 = full_default_54 = where_8 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:208 in shifted_window_attention, code: attn = attn + attn_mask.unsqueeze(1).unsqueeze(0)
        unsqueeze_28: "f32[4, 1, 49, 49]" = torch.ops.aten.unsqueeze.default(where_9, 1);  where_9 = None
        unsqueeze_29: "f32[1, 4, 1, 49, 49]" = torch.ops.aten.unsqueeze.default(unsqueeze_28, 0);  unsqueeze_28 = None
        add_103: "f32[1, 4, 12, 49, 49]" = torch.ops.aten.add.Tensor(view_230, unsqueeze_29);  view_230 = unsqueeze_29 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:209 in shifted_window_attention, code: attn = attn.view(-1, num_heads, x.size(1), x.size(1))
        view_231: "f32[4, 12, 49, 49]" = torch.ops.aten.reshape.default(add_103, [-1, 12, 49, 49]);  add_103 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_2 = torch.ops.prims.prepare_softmax_online.default(view_231, -1)

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:211 in shifted_window_attention, code: attn = F.softmax(attn, dim=-1)
        getitem_62: "f32[4, 12, 49, 1]" = prepare_softmax_online_default_2[0]
        getitem_63: "f32[4, 12, 49, 1]" = prepare_softmax_online_default_2[1];  prepare_softmax_online_default_2 = None
        sub_tensor_2: "f32[4, 12, 49, 49]" = torch.ops.aten.sub.Tensor(view_231, getitem_62);  view_231 = getitem_62 = None
        exp_default_2: "f32[4, 12, 49, 49]" = torch.ops.aten.exp.default(sub_tensor_2);  sub_tensor_2 = None
        div_9: "f32[4, 12, 49, 49]" = torch.ops.aten.div.Tensor(exp_default_2, getitem_63);  exp_default_2 = getitem_63 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:214 in shifted_window_attention, code: x = attn.matmul(v).transpose(1, 2).reshape(x.size(0), x.size(1), C)
        expand_38: "f32[4, 12, 49, 49]" = torch.ops.aten.expand.default(div_9, [4, 12, 49, 49]);  div_9 = None
        view_232: "f32[48, 49, 49]" = torch.ops.aten.reshape.default(expand_38, [48, 49, 49]);  expand_38 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:181 in shifted_window_attention, code: q, k, v = qkv[0], qkv[1], qkv[2]
        select_29: "f32[4, 12, 49, 32]" = torch.ops.aten.select.int(permute_104, 0, 2);  permute_104 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:214 in shifted_window_attention, code: x = attn.matmul(v).transpose(1, 2).reshape(x.size(0), x.size(1), C)
        expand_39: "f32[4, 12, 49, 32]" = torch.ops.aten.expand.default(select_29, [4, 12, 49, 32]);  select_29 = None
        clone_73: "f32[4, 12, 49, 32]" = torch.ops.aten.clone.default(expand_39, memory_format = torch.contiguous_format);  expand_39 = None
        view_233: "f32[48, 49, 32]" = torch.ops.aten.reshape.default(clone_73, [48, 49, 32]);  clone_73 = None
        bmm_19: "f32[48, 49, 32]" = torch.ops.aten.bmm.default(view_232, view_233);  view_232 = view_233 = None
        view_234: "f32[4, 12, 49, 32]" = torch.ops.aten.reshape.default(bmm_19, [4, 12, 49, 32]);  bmm_19 = None
        permute_108: "f32[4, 49, 12, 32]" = torch.ops.aten.permute.default(view_234, [0, 2, 1, 3]);  view_234 = None
        clone_74: "f32[4, 49, 12, 32]" = torch.ops.aten.clone.default(permute_108, memory_format = torch.contiguous_format);  permute_108 = None
        view_235: "f32[4, 49, 384]" = torch.ops.aten.reshape.default(clone_74, [4, 49, 384]);  clone_74 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:215 in shifted_window_attention, code: x = F.linear(x, proj_weight, proj_bias)
        view_236: "f32[196, 384]" = torch.ops.aten.reshape.default(view_235, [196, 384]);  view_235 = None
        permute_109: "f32[384, 384]" = torch.ops.aten.permute.default(arg142_1, [1, 0]);  arg142_1 = None
        mm_default_8: "f32[196, 384]" = torch.ops.aten.mm.default(view_236, permute_109);  view_236 = permute_109 = None
        add_tensor_8: "f32[196, 384]" = torch.ops.aten.add.Tensor(arg144_1, mm_default_8);  arg144_1 = mm_default_8 = None
        view_237: "f32[4, 49, 384]" = torch.ops.aten.reshape.default(add_tensor_8, [4, 49, 384]);  add_tensor_8 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:219 in shifted_window_attention, code: x = x.view(B, pad_H // window_size[0], pad_W // window_size[1], window_size[0], window_size[1], C)
        view_238: "f32[1, 2, 2, 7, 7, 384]" = torch.ops.aten.reshape.default(view_237, [1, 2, 2, 7, 7, 384]);  view_237 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:220 in shifted_window_attention, code: x = x.permute(0, 1, 3, 2, 4, 5).reshape(B, pad_H, pad_W, C)
        permute_110: "f32[1, 2, 7, 2, 7, 384]" = torch.ops.aten.permute.default(view_238, [0, 1, 3, 2, 4, 5]);  view_238 = None
        clone_75: "f32[1, 2, 7, 2, 7, 384]" = torch.ops.aten.clone.default(permute_110, memory_format = torch.contiguous_format);  permute_110 = None
        view_239: "f32[1, 14, 14, 384]" = torch.ops.aten.reshape.default(clone_75, [1, 14, 14, 384]);  clone_75 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:224 in shifted_window_attention, code: x = torch.roll(x, shifts=(shift_size[0], shift_size[1]), dims=(1, 2))
        iota_18: "i64[14]" = torch.ops.prims.iota.default(14, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        add_104: "i64[14]" = torch.ops.aten.add.Tensor(iota_18, 11);  iota_18 = None
        fmod_18: "i64[14]" = torch.ops.aten.fmod.Scalar(add_104, 14);  add_104 = None
        index_28: "f32[1, 14, 14, 384]" = torch.ops.aten.index.Tensor(view_239, [None, fmod_18]);  view_239 = fmod_18 = None
        iota_19: "i64[14]" = torch.ops.prims.iota.default(14, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        add_105: "i64[14]" = torch.ops.aten.add.Tensor(iota_19, 11);  iota_19 = None
        fmod_19: "i64[14]" = torch.ops.aten.fmod.Scalar(add_105, 14);  add_105 = None
        index_29: "f32[1, 14, 14, 384]" = torch.ops.aten.index.Tensor(index_28, [None, None, fmod_19]);  index_28 = fmod_19 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:453 in forward, code: x = x + self.stochastic_depth(self.attn(self.norm1(x)))
        add_106: "f32[1, 14, 14, 384]" = torch.ops.aten.add.Tensor(add_97, index_29);  add_97 = index_29 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:454 in forward, code: x = x + self.stochastic_depth(self.mlp(self.norm2(x)))
        var_mean_22 = torch.ops.aten.var_mean.correction(add_106, [3], correction = 0, keepdim = True)
        getitem_44: "f32[1, 14, 14, 1]" = var_mean_22[0]
        getitem_45: "f32[1, 14, 14, 1]" = var_mean_22[1];  var_mean_22 = None
        sub_37: "f32[1, 14, 14, 384]" = torch.ops.aten.sub.Tensor(add_106, getitem_45);  getitem_45 = None
        add_107: "f32[1, 14, 14, 1]" = torch.ops.aten.add.Tensor(getitem_44, 1e-05);  getitem_44 = None
        rsqrt_22: "f32[1, 14, 14, 1]" = torch.ops.aten.rsqrt.default(add_107);  add_107 = None
        mul_81: "f32[1, 14, 14, 384]" = torch.ops.aten.mul.Tensor(sub_37, rsqrt_22);  sub_37 = rsqrt_22 = None
        mul_82: "f32[1, 14, 14, 384]" = torch.ops.aten.mul.Tensor(mul_81, arg145_1);  mul_81 = arg145_1 = None
        add_108: "f32[1, 14, 14, 384]" = torch.ops.aten.add.Tensor(mul_82, arg146_1);  mul_82 = arg146_1 = None
        view_240: "f32[196, 384]" = torch.ops.aten.reshape.default(add_108, [196, 384]);  add_108 = None
        permute_111: "f32[384, 1536]" = torch.ops.aten.permute.default(arg147_1, [1, 0]);  arg147_1 = None
        mm_default_7: "f32[196, 1536]" = torch.ops.aten.mm.default(view_240, permute_111);  view_240 = permute_111 = None
        add_tensor_7: "f32[196, 1536]" = torch.ops.aten.add.Tensor(arg148_1, mm_default_7);  arg148_1 = mm_default_7 = None
        view_241: "f32[1, 14, 14, 1536]" = torch.ops.aten.reshape.default(add_tensor_7, [1, 14, 14, 1536]);  add_tensor_7 = None
        mul_83: "f32[1, 14, 14, 1536]" = torch.ops.aten.mul.Tensor(view_241, 0.5)
        mul_84: "f32[1, 14, 14, 1536]" = torch.ops.aten.mul.Tensor(view_241, 0.7071067811865476);  view_241 = None
        erf_9: "f32[1, 14, 14, 1536]" = torch.ops.aten.erf.default(mul_84);  mul_84 = None
        add_109: "f32[1, 14, 14, 1536]" = torch.ops.aten.add.Tensor(erf_9, 1);  erf_9 = None
        mul_85: "f32[1, 14, 14, 1536]" = torch.ops.aten.mul.Tensor(mul_83, add_109);  mul_83 = add_109 = None
        view_242: "f32[196, 1536]" = torch.ops.aten.reshape.default(mul_85, [196, 1536]);  mul_85 = None
        permute_112: "f32[1536, 384]" = torch.ops.aten.permute.default(arg149_1, [1, 0]);  arg149_1 = None
        mm_default_6: "f32[196, 384]" = torch.ops.aten.mm.default(view_242, permute_112);  view_242 = permute_112 = None
        add_tensor_6: "f32[196, 384]" = torch.ops.aten.add.Tensor(arg150_1, mm_default_6);  arg150_1 = mm_default_6 = None
        view_243: "f32[1, 14, 14, 384]" = torch.ops.aten.reshape.default(add_tensor_6, [1, 14, 14, 384]);  add_tensor_6 = None
        add_110: "f32[1, 14, 14, 384]" = torch.ops.aten.add.Tensor(add_106, view_243);  add_106 = view_243 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:38 in _patch_merging_pad, code: x0 = x[..., 0::2, 0::2, :]  # ... H/2 W/2 C
        slice_362: "f32[1, 7, 14, 384]" = torch.ops.aten.slice.Tensor(add_110, 1, 0, 9223372036854775807, 2)
        slice_363: "f32[1, 7, 7, 384]" = torch.ops.aten.slice.Tensor(slice_362, 2, 0, 9223372036854775807, 2);  slice_362 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:39 in _patch_merging_pad, code: x1 = x[..., 1::2, 0::2, :]  # ... H/2 W/2 C
        slice_364: "f32[1, 7, 14, 384]" = torch.ops.aten.slice.Tensor(add_110, 1, 1, 9223372036854775807, 2)
        slice_365: "f32[1, 7, 7, 384]" = torch.ops.aten.slice.Tensor(slice_364, 2, 0, 9223372036854775807, 2);  slice_364 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:40 in _patch_merging_pad, code: x2 = x[..., 0::2, 1::2, :]  # ... H/2 W/2 C
        slice_366: "f32[1, 7, 14, 384]" = torch.ops.aten.slice.Tensor(add_110, 1, 0, 9223372036854775807, 2)
        slice_367: "f32[1, 7, 7, 384]" = torch.ops.aten.slice.Tensor(slice_366, 2, 1, 9223372036854775807, 2);  slice_366 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:41 in _patch_merging_pad, code: x3 = x[..., 1::2, 1::2, :]  # ... H/2 W/2 C
        slice_368: "f32[1, 7, 14, 384]" = torch.ops.aten.slice.Tensor(add_110, 1, 1, 9223372036854775807, 2);  add_110 = None
        slice_369: "f32[1, 7, 7, 384]" = torch.ops.aten.slice.Tensor(slice_368, 2, 1, 9223372036854775807, 2);  slice_368 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:42 in _patch_merging_pad, code: x = torch.cat([x0, x1, x2, x3], -1)  # ... H/2 W/2 4*C
        cat_2: "f32[1, 7, 7, 1536]" = torch.ops.aten.cat.default([slice_363, slice_365, slice_367, slice_369], -1);  slice_363 = slice_365 = slice_367 = slice_369 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:84 in forward, code: x = self.norm(x)
        var_mean_23 = torch.ops.aten.var_mean.correction(cat_2, [3], correction = 0, keepdim = True)
        getitem_46: "f32[1, 7, 7, 1]" = var_mean_23[0]
        getitem_47: "f32[1, 7, 7, 1]" = var_mean_23[1];  var_mean_23 = None
        sub_38: "f32[1, 7, 7, 1536]" = torch.ops.aten.sub.Tensor(cat_2, getitem_47);  cat_2 = getitem_47 = None
        add_111: "f32[1, 7, 7, 1]" = torch.ops.aten.add.Tensor(getitem_46, 1e-05);  getitem_46 = None
        rsqrt_23: "f32[1, 7, 7, 1]" = torch.ops.aten.rsqrt.default(add_111);  add_111 = None
        mul_86: "f32[1, 7, 7, 1536]" = torch.ops.aten.mul.Tensor(sub_38, rsqrt_23);  sub_38 = rsqrt_23 = None
        mul_87: "f32[1, 7, 7, 1536]" = torch.ops.aten.mul.Tensor(mul_86, arg151_1);  mul_86 = arg151_1 = None
        add_112: "f32[1, 7, 7, 1536]" = torch.ops.aten.add.Tensor(mul_87, arg152_1);  mul_87 = arg152_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:85 in forward, code: x = self.reduction(x)  # ... H/2 W/2 2*C
        view_244: "f32[49, 1536]" = torch.ops.aten.reshape.default(add_112, [49, 1536]);  add_112 = None
        permute_113: "f32[1536, 768]" = torch.ops.aten.permute.default(arg153_1, [1, 0]);  arg153_1 = None
        mm_2: "f32[49, 768]" = torch.ops.aten.mm.default(view_244, permute_113);  view_244 = permute_113 = None
        view_245: "f32[1, 7, 7, 768]" = torch.ops.aten.reshape.default(mm_2, [1, 7, 7, 768]);  mm_2 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:453 in forward, code: x = x + self.stochastic_depth(self.attn(self.norm1(x)))
        var_mean_24 = torch.ops.aten.var_mean.correction(view_245, [3], correction = 0, keepdim = True)
        getitem_48: "f32[1, 7, 7, 1]" = var_mean_24[0]
        getitem_49: "f32[1, 7, 7, 1]" = var_mean_24[1];  var_mean_24 = None
        sub_39: "f32[1, 7, 7, 768]" = torch.ops.aten.sub.Tensor(view_245, getitem_49);  getitem_49 = None
        add_113: "f32[1, 7, 7, 1]" = torch.ops.aten.add.Tensor(getitem_48, 1e-05);  getitem_48 = None
        rsqrt_24: "f32[1, 7, 7, 1]" = torch.ops.aten.rsqrt.default(add_113);  add_113 = None
        mul_88: "f32[1, 7, 7, 768]" = torch.ops.aten.mul.Tensor(sub_39, rsqrt_24);  sub_39 = rsqrt_24 = None
        mul_89: "f32[1, 7, 7, 768]" = torch.ops.aten.mul.Tensor(mul_88, arg154_1);  mul_88 = arg154_1 = None
        add_114: "f32[1, 7, 7, 768]" = torch.ops.aten.add.Tensor(mul_89, arg155_1);  mul_89 = arg155_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:171 in shifted_window_attention, code: x = x.view(B, pad_H // window_size[0], window_size[0], pad_W // window_size[1], window_size[1], C)
        view_247: "f32[1, 1, 7, 1, 7, 768]" = torch.ops.aten.reshape.default(add_114, [1, 1, 7, 1, 7, 768]);  add_114 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:172 in shifted_window_attention, code: x = x.permute(0, 1, 3, 2, 4, 5).reshape(B * num_windows, window_size[0] * window_size[1], C)  # B*nW, Ws*Ws, C
        permute_115: "f32[1, 1, 1, 7, 7, 768]" = torch.ops.aten.permute.default(view_247, [0, 1, 3, 2, 4, 5]);  view_247 = None
        view_248: "f32[1, 49, 768]" = torch.ops.aten.reshape.default(permute_115, [1, 49, 768]);  permute_115 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:179 in shifted_window_attention, code: qkv = F.linear(x, qkv_weight, qkv_bias)
        view_249: "f32[49, 768]" = torch.ops.aten.reshape.default(view_248, [49, 768]);  view_248 = None
        permute_116: "f32[768, 2304]" = torch.ops.aten.permute.default(arg158_1, [1, 0]);  arg158_1 = None
        addmm_40: "f32[49, 2304]" = torch.ops.aten.addmm.default(arg160_1, view_249, permute_116);  arg160_1 = view_249 = permute_116 = None
        view_250: "f32[1, 49, 2304]" = torch.ops.aten.reshape.default(addmm_40, [1, 49, 2304]);  addmm_40 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:180 in shifted_window_attention, code: qkv = qkv.reshape(x.size(0), x.size(1), 3, num_heads, C // num_heads).permute(2, 0, 3, 1, 4)
        view_251: "f32[1, 49, 3, 24, 32]" = torch.ops.aten.reshape.default(view_250, [1, 49, 3, 24, 32]);  view_250 = None
        permute_117: "f32[3, 1, 24, 49, 32]" = torch.ops.aten.permute.default(view_251, [2, 0, 3, 1, 4]);  view_251 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:181 in shifted_window_attention, code: q, k, v = qkv[0], qkv[1], qkv[2]
        select_30: "f32[1, 24, 49, 32]" = torch.ops.aten.select.int(permute_117, 0, 0)

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:188 in shifted_window_attention, code: q = q * (C // num_heads) ** -0.5
        mul_90: "f32[1, 24, 49, 32]" = torch.ops.aten.mul.Tensor(select_30, 0.1767766952966369);  select_30 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:189 in shifted_window_attention, code: attn = q.matmul(k.transpose(-2, -1))
        expand_40: "f32[1, 24, 49, 32]" = torch.ops.aten.expand.default(mul_90, [1, 24, 49, 32]);  mul_90 = None
        view_252: "f32[24, 49, 32]" = torch.ops.aten.reshape.default(expand_40, [24, 49, 32]);  expand_40 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:181 in shifted_window_attention, code: q, k, v = qkv[0], qkv[1], qkv[2]
        select_31: "f32[1, 24, 49, 32]" = torch.ops.aten.select.int(permute_117, 0, 1)

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:189 in shifted_window_attention, code: attn = q.matmul(k.transpose(-2, -1))
        permute_118: "f32[1, 24, 32, 49]" = torch.ops.aten.permute.default(select_31, [0, 1, 3, 2]);  select_31 = None
        expand_41: "f32[1, 24, 32, 49]" = torch.ops.aten.expand.default(permute_118, [1, 24, 32, 49]);  permute_118 = None
        view_253: "f32[24, 32, 49]" = torch.ops.aten.reshape.default(expand_41, [24, 32, 49]);  expand_41 = None
        bmm_20: "f32[24, 49, 49]" = torch.ops.aten.bmm.default(view_252, view_253);  view_252 = view_253 = None
        view_254: "f32[1, 24, 49, 49]" = torch.ops.aten.reshape.default(bmm_20, [1, 24, 49, 49]);  bmm_20 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:53 in _get_relative_position_bias, code: relative_position_bias = relative_position_bias_table[relative_position_index]  # type: ignore[index]
        index_30: "f32[2401, 24]" = torch.ops.aten.index.Tensor(arg156_1, [arg157_1]);  arg156_1 = arg157_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:54 in _get_relative_position_bias, code: relative_position_bias = relative_position_bias.view(N, N, -1)
        view_246: "f32[49, 49, 24]" = torch.ops.aten.reshape.default(index_30, [49, 49, -1]);  index_30 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:55 in _get_relative_position_bias, code: relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous().unsqueeze(0)
        permute_114: "f32[24, 49, 49]" = torch.ops.aten.permute.default(view_246, [2, 0, 1]);  view_246 = None
        clone_76: "f32[24, 49, 49]" = torch.ops.aten.clone.default(permute_114, memory_format = torch.contiguous_format);  permute_114 = None
        unsqueeze_30: "f32[1, 24, 49, 49]" = torch.ops.aten.unsqueeze.default(clone_76, 0);  clone_76 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:191 in shifted_window_attention, code: attn = attn + relative_position_bias
        add_115: "f32[1, 24, 49, 49]" = torch.ops.aten.add.Tensor(view_254, unsqueeze_30);  view_254 = unsqueeze_30 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default_1 = torch.ops.prims.prepare_softmax_online.default(add_115, -1)

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:211 in shifted_window_attention, code: attn = F.softmax(attn, dim=-1)
        getitem_60: "f32[1, 24, 49, 1]" = prepare_softmax_online_default_1[0]
        getitem_61: "f32[1, 24, 49, 1]" = prepare_softmax_online_default_1[1];  prepare_softmax_online_default_1 = None
        sub_tensor_1: "f32[1, 24, 49, 49]" = torch.ops.aten.sub.Tensor(add_115, getitem_60);  add_115 = getitem_60 = None
        exp_default_1: "f32[1, 24, 49, 49]" = torch.ops.aten.exp.default(sub_tensor_1);  sub_tensor_1 = None
        div_10: "f32[1, 24, 49, 49]" = torch.ops.aten.div.Tensor(exp_default_1, getitem_61);  exp_default_1 = getitem_61 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:214 in shifted_window_attention, code: x = attn.matmul(v).transpose(1, 2).reshape(x.size(0), x.size(1), C)
        expand_42: "f32[1, 24, 49, 49]" = torch.ops.aten.expand.default(div_10, [1, 24, 49, 49]);  div_10 = None
        view_255: "f32[24, 49, 49]" = torch.ops.aten.reshape.default(expand_42, [24, 49, 49]);  expand_42 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:181 in shifted_window_attention, code: q, k, v = qkv[0], qkv[1], qkv[2]
        select_32: "f32[1, 24, 49, 32]" = torch.ops.aten.select.int(permute_117, 0, 2);  permute_117 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:214 in shifted_window_attention, code: x = attn.matmul(v).transpose(1, 2).reshape(x.size(0), x.size(1), C)
        expand_43: "f32[1, 24, 49, 32]" = torch.ops.aten.expand.default(select_32, [1, 24, 49, 32]);  select_32 = None
        view_256: "f32[24, 49, 32]" = torch.ops.aten.reshape.default(expand_43, [24, 49, 32]);  expand_43 = None
        bmm_21: "f32[24, 49, 32]" = torch.ops.aten.bmm.default(view_255, view_256);  view_255 = view_256 = None
        view_257: "f32[1, 24, 49, 32]" = torch.ops.aten.reshape.default(bmm_21, [1, 24, 49, 32]);  bmm_21 = None
        permute_119: "f32[1, 49, 24, 32]" = torch.ops.aten.permute.default(view_257, [0, 2, 1, 3]);  view_257 = None
        clone_77: "f32[1, 49, 24, 32]" = torch.ops.aten.clone.default(permute_119, memory_format = torch.contiguous_format);  permute_119 = None
        view_258: "f32[1, 49, 768]" = torch.ops.aten.reshape.default(clone_77, [1, 49, 768]);  clone_77 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:215 in shifted_window_attention, code: x = F.linear(x, proj_weight, proj_bias)
        view_259: "f32[49, 768]" = torch.ops.aten.reshape.default(view_258, [49, 768]);  view_258 = None
        permute_120: "f32[768, 768]" = torch.ops.aten.permute.default(arg159_1, [1, 0]);  arg159_1 = None
        mm_default_5: "f32[49, 768]" = torch.ops.aten.mm.default(view_259, permute_120);  view_259 = permute_120 = None
        add_tensor_5: "f32[49, 768]" = torch.ops.aten.add.Tensor(arg161_1, mm_default_5);  arg161_1 = mm_default_5 = None
        view_260: "f32[1, 49, 768]" = torch.ops.aten.reshape.default(add_tensor_5, [1, 49, 768]);  add_tensor_5 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:219 in shifted_window_attention, code: x = x.view(B, pad_H // window_size[0], pad_W // window_size[1], window_size[0], window_size[1], C)
        view_261: "f32[1, 1, 1, 7, 7, 768]" = torch.ops.aten.reshape.default(view_260, [1, 1, 1, 7, 7, 768]);  view_260 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:220 in shifted_window_attention, code: x = x.permute(0, 1, 3, 2, 4, 5).reshape(B, pad_H, pad_W, C)
        permute_121: "f32[1, 1, 7, 1, 7, 768]" = torch.ops.aten.permute.default(view_261, [0, 1, 3, 2, 4, 5]);  view_261 = None
        view_262: "f32[1, 7, 7, 768]" = torch.ops.aten.reshape.default(permute_121, [1, 7, 7, 768]);  permute_121 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:453 in forward, code: x = x + self.stochastic_depth(self.attn(self.norm1(x)))
        add_116: "f32[1, 7, 7, 768]" = torch.ops.aten.add.Tensor(view_245, view_262);  view_245 = view_262 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:454 in forward, code: x = x + self.stochastic_depth(self.mlp(self.norm2(x)))
        var_mean_25 = torch.ops.aten.var_mean.correction(add_116, [3], correction = 0, keepdim = True)
        getitem_50: "f32[1, 7, 7, 1]" = var_mean_25[0]
        getitem_51: "f32[1, 7, 7, 1]" = var_mean_25[1];  var_mean_25 = None
        sub_41: "f32[1, 7, 7, 768]" = torch.ops.aten.sub.Tensor(add_116, getitem_51);  getitem_51 = None
        add_117: "f32[1, 7, 7, 1]" = torch.ops.aten.add.Tensor(getitem_50, 1e-05);  getitem_50 = None
        rsqrt_25: "f32[1, 7, 7, 1]" = torch.ops.aten.rsqrt.default(add_117);  add_117 = None
        mul_91: "f32[1, 7, 7, 768]" = torch.ops.aten.mul.Tensor(sub_41, rsqrt_25);  sub_41 = rsqrt_25 = None
        mul_92: "f32[1, 7, 7, 768]" = torch.ops.aten.mul.Tensor(mul_91, arg162_1);  mul_91 = arg162_1 = None
        add_118: "f32[1, 7, 7, 768]" = torch.ops.aten.add.Tensor(mul_92, arg163_1);  mul_92 = arg163_1 = None
        view_263: "f32[49, 768]" = torch.ops.aten.reshape.default(add_118, [49, 768]);  add_118 = None
        permute_122: "f32[768, 3072]" = torch.ops.aten.permute.default(arg164_1, [1, 0]);  arg164_1 = None
        mm_default_4: "f32[49, 3072]" = torch.ops.aten.mm.default(view_263, permute_122);  view_263 = permute_122 = None
        add_tensor_4: "f32[49, 3072]" = torch.ops.aten.add.Tensor(arg165_1, mm_default_4);  arg165_1 = mm_default_4 = None
        view_264: "f32[1, 7, 7, 3072]" = torch.ops.aten.reshape.default(add_tensor_4, [1, 7, 7, 3072]);  add_tensor_4 = None
        mul_93: "f32[1, 7, 7, 3072]" = torch.ops.aten.mul.Tensor(view_264, 0.5)
        mul_94: "f32[1, 7, 7, 3072]" = torch.ops.aten.mul.Tensor(view_264, 0.7071067811865476);  view_264 = None
        erf_10: "f32[1, 7, 7, 3072]" = torch.ops.aten.erf.default(mul_94);  mul_94 = None
        add_119: "f32[1, 7, 7, 3072]" = torch.ops.aten.add.Tensor(erf_10, 1);  erf_10 = None
        mul_95: "f32[1, 7, 7, 3072]" = torch.ops.aten.mul.Tensor(mul_93, add_119);  mul_93 = add_119 = None
        view_265: "f32[49, 3072]" = torch.ops.aten.reshape.default(mul_95, [49, 3072]);  mul_95 = None
        permute_123: "f32[3072, 768]" = torch.ops.aten.permute.default(arg166_1, [1, 0]);  arg166_1 = None
        mm_default_3: "f32[49, 768]" = torch.ops.aten.mm.default(view_265, permute_123);  view_265 = permute_123 = None
        add_tensor_3: "f32[49, 768]" = torch.ops.aten.add.Tensor(arg167_1, mm_default_3);  arg167_1 = mm_default_3 = None
        view_266: "f32[1, 7, 7, 768]" = torch.ops.aten.reshape.default(add_tensor_3, [1, 7, 7, 768]);  add_tensor_3 = None
        add_120: "f32[1, 7, 7, 768]" = torch.ops.aten.add.Tensor(add_116, view_266);  add_116 = view_266 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:453 in forward, code: x = x + self.stochastic_depth(self.attn(self.norm1(x)))
        var_mean_26 = torch.ops.aten.var_mean.correction(add_120, [3], correction = 0, keepdim = True)
        getitem_52: "f32[1, 7, 7, 1]" = var_mean_26[0]
        getitem_53: "f32[1, 7, 7, 1]" = var_mean_26[1];  var_mean_26 = None
        sub_42: "f32[1, 7, 7, 768]" = torch.ops.aten.sub.Tensor(add_120, getitem_53);  getitem_53 = None
        add_121: "f32[1, 7, 7, 1]" = torch.ops.aten.add.Tensor(getitem_52, 1e-05);  getitem_52 = None
        rsqrt_26: "f32[1, 7, 7, 1]" = torch.ops.aten.rsqrt.default(add_121);  add_121 = None
        mul_96: "f32[1, 7, 7, 768]" = torch.ops.aten.mul.Tensor(sub_42, rsqrt_26);  sub_42 = rsqrt_26 = None
        mul_97: "f32[1, 7, 7, 768]" = torch.ops.aten.mul.Tensor(mul_96, arg168_1);  mul_96 = arg168_1 = None
        add_122: "f32[1, 7, 7, 768]" = torch.ops.aten.add.Tensor(mul_97, arg169_1);  mul_97 = arg169_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:171 in shifted_window_attention, code: x = x.view(B, pad_H // window_size[0], window_size[0], pad_W // window_size[1], window_size[1], C)
        view_268: "f32[1, 1, 7, 1, 7, 768]" = torch.ops.aten.reshape.default(add_122, [1, 1, 7, 1, 7, 768]);  add_122 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:172 in shifted_window_attention, code: x = x.permute(0, 1, 3, 2, 4, 5).reshape(B * num_windows, window_size[0] * window_size[1], C)  # B*nW, Ws*Ws, C
        permute_125: "f32[1, 1, 1, 7, 7, 768]" = torch.ops.aten.permute.default(view_268, [0, 1, 3, 2, 4, 5]);  view_268 = None
        view_269: "f32[1, 49, 768]" = torch.ops.aten.reshape.default(permute_125, [1, 49, 768]);  permute_125 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:179 in shifted_window_attention, code: qkv = F.linear(x, qkv_weight, qkv_bias)
        view_270: "f32[49, 768]" = torch.ops.aten.reshape.default(view_269, [49, 768]);  view_269 = None
        permute_126: "f32[768, 2304]" = torch.ops.aten.permute.default(arg172_1, [1, 0]);  arg172_1 = None
        addmm_44: "f32[49, 2304]" = torch.ops.aten.addmm.default(arg174_1, view_270, permute_126);  arg174_1 = view_270 = permute_126 = None
        view_271: "f32[1, 49, 2304]" = torch.ops.aten.reshape.default(addmm_44, [1, 49, 2304]);  addmm_44 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:180 in shifted_window_attention, code: qkv = qkv.reshape(x.size(0), x.size(1), 3, num_heads, C // num_heads).permute(2, 0, 3, 1, 4)
        view_272: "f32[1, 49, 3, 24, 32]" = torch.ops.aten.reshape.default(view_271, [1, 49, 3, 24, 32]);  view_271 = None
        permute_127: "f32[3, 1, 24, 49, 32]" = torch.ops.aten.permute.default(view_272, [2, 0, 3, 1, 4]);  view_272 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:181 in shifted_window_attention, code: q, k, v = qkv[0], qkv[1], qkv[2]
        select_33: "f32[1, 24, 49, 32]" = torch.ops.aten.select.int(permute_127, 0, 0)

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:188 in shifted_window_attention, code: q = q * (C // num_heads) ** -0.5
        mul_98: "f32[1, 24, 49, 32]" = torch.ops.aten.mul.Tensor(select_33, 0.1767766952966369);  select_33 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:189 in shifted_window_attention, code: attn = q.matmul(k.transpose(-2, -1))
        expand_44: "f32[1, 24, 49, 32]" = torch.ops.aten.expand.default(mul_98, [1, 24, 49, 32]);  mul_98 = None
        view_273: "f32[24, 49, 32]" = torch.ops.aten.reshape.default(expand_44, [24, 49, 32]);  expand_44 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:181 in shifted_window_attention, code: q, k, v = qkv[0], qkv[1], qkv[2]
        select_34: "f32[1, 24, 49, 32]" = torch.ops.aten.select.int(permute_127, 0, 1)

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:189 in shifted_window_attention, code: attn = q.matmul(k.transpose(-2, -1))
        permute_128: "f32[1, 24, 32, 49]" = torch.ops.aten.permute.default(select_34, [0, 1, 3, 2]);  select_34 = None
        expand_45: "f32[1, 24, 32, 49]" = torch.ops.aten.expand.default(permute_128, [1, 24, 32, 49]);  permute_128 = None
        view_274: "f32[24, 32, 49]" = torch.ops.aten.reshape.default(expand_45, [24, 32, 49]);  expand_45 = None
        bmm_22: "f32[24, 49, 49]" = torch.ops.aten.bmm.default(view_273, view_274);  view_273 = view_274 = None
        view_275: "f32[1, 24, 49, 49]" = torch.ops.aten.reshape.default(bmm_22, [1, 24, 49, 49]);  bmm_22 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:53 in _get_relative_position_bias, code: relative_position_bias = relative_position_bias_table[relative_position_index]  # type: ignore[index]
        index_31: "f32[2401, 24]" = torch.ops.aten.index.Tensor(arg170_1, [arg171_1]);  arg170_1 = arg171_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:54 in _get_relative_position_bias, code: relative_position_bias = relative_position_bias.view(N, N, -1)
        view_267: "f32[49, 49, 24]" = torch.ops.aten.reshape.default(index_31, [49, 49, -1]);  index_31 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:55 in _get_relative_position_bias, code: relative_position_bias = relative_position_bias.permute(2, 0, 1).contiguous().unsqueeze(0)
        permute_124: "f32[24, 49, 49]" = torch.ops.aten.permute.default(view_267, [2, 0, 1]);  view_267 = None
        clone_78: "f32[24, 49, 49]" = torch.ops.aten.clone.default(permute_124, memory_format = torch.contiguous_format);  permute_124 = None
        unsqueeze_31: "f32[1, 24, 49, 49]" = torch.ops.aten.unsqueeze.default(clone_78, 0);  clone_78 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:191 in shifted_window_attention, code: attn = attn + relative_position_bias
        add_123: "f32[1, 24, 49, 49]" = torch.ops.aten.add.Tensor(view_275, unsqueeze_31);  view_275 = unsqueeze_31 = None

        # No stacktrace found for following nodes
        prepare_softmax_online_default = torch.ops.prims.prepare_softmax_online.default(add_123, -1)

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:211 in shifted_window_attention, code: attn = F.softmax(attn, dim=-1)
        getitem_58: "f32[1, 24, 49, 1]" = prepare_softmax_online_default[0]
        getitem_59: "f32[1, 24, 49, 1]" = prepare_softmax_online_default[1];  prepare_softmax_online_default = None
        sub_tensor: "f32[1, 24, 49, 49]" = torch.ops.aten.sub.Tensor(add_123, getitem_58);  add_123 = getitem_58 = None
        exp_default: "f32[1, 24, 49, 49]" = torch.ops.aten.exp.default(sub_tensor);  sub_tensor = None
        div_11: "f32[1, 24, 49, 49]" = torch.ops.aten.div.Tensor(exp_default, getitem_59);  exp_default = getitem_59 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:214 in shifted_window_attention, code: x = attn.matmul(v).transpose(1, 2).reshape(x.size(0), x.size(1), C)
        expand_46: "f32[1, 24, 49, 49]" = torch.ops.aten.expand.default(div_11, [1, 24, 49, 49]);  div_11 = None
        view_276: "f32[24, 49, 49]" = torch.ops.aten.reshape.default(expand_46, [24, 49, 49]);  expand_46 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:181 in shifted_window_attention, code: q, k, v = qkv[0], qkv[1], qkv[2]
        select_35: "f32[1, 24, 49, 32]" = torch.ops.aten.select.int(permute_127, 0, 2);  permute_127 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:214 in shifted_window_attention, code: x = attn.matmul(v).transpose(1, 2).reshape(x.size(0), x.size(1), C)
        expand_47: "f32[1, 24, 49, 32]" = torch.ops.aten.expand.default(select_35, [1, 24, 49, 32]);  select_35 = None
        view_277: "f32[24, 49, 32]" = torch.ops.aten.reshape.default(expand_47, [24, 49, 32]);  expand_47 = None
        bmm_23: "f32[24, 49, 32]" = torch.ops.aten.bmm.default(view_276, view_277);  view_276 = view_277 = None
        view_278: "f32[1, 24, 49, 32]" = torch.ops.aten.reshape.default(bmm_23, [1, 24, 49, 32]);  bmm_23 = None
        permute_129: "f32[1, 49, 24, 32]" = torch.ops.aten.permute.default(view_278, [0, 2, 1, 3]);  view_278 = None
        clone_79: "f32[1, 49, 24, 32]" = torch.ops.aten.clone.default(permute_129, memory_format = torch.contiguous_format);  permute_129 = None
        view_279: "f32[1, 49, 768]" = torch.ops.aten.reshape.default(clone_79, [1, 49, 768]);  clone_79 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:215 in shifted_window_attention, code: x = F.linear(x, proj_weight, proj_bias)
        view_280: "f32[49, 768]" = torch.ops.aten.reshape.default(view_279, [49, 768]);  view_279 = None
        permute_130: "f32[768, 768]" = torch.ops.aten.permute.default(arg173_1, [1, 0]);  arg173_1 = None
        mm_default_2: "f32[49, 768]" = torch.ops.aten.mm.default(view_280, permute_130);  view_280 = permute_130 = None
        add_tensor_2: "f32[49, 768]" = torch.ops.aten.add.Tensor(arg175_1, mm_default_2);  arg175_1 = mm_default_2 = None
        view_281: "f32[1, 49, 768]" = torch.ops.aten.reshape.default(add_tensor_2, [1, 49, 768]);  add_tensor_2 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:219 in shifted_window_attention, code: x = x.view(B, pad_H // window_size[0], pad_W // window_size[1], window_size[0], window_size[1], C)
        view_282: "f32[1, 1, 1, 7, 7, 768]" = torch.ops.aten.reshape.default(view_281, [1, 1, 1, 7, 7, 768]);  view_281 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:220 in shifted_window_attention, code: x = x.permute(0, 1, 3, 2, 4, 5).reshape(B, pad_H, pad_W, C)
        permute_131: "f32[1, 1, 7, 1, 7, 768]" = torch.ops.aten.permute.default(view_282, [0, 1, 3, 2, 4, 5]);  view_282 = None
        view_283: "f32[1, 7, 7, 768]" = torch.ops.aten.reshape.default(permute_131, [1, 7, 7, 768]);  permute_131 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:453 in forward, code: x = x + self.stochastic_depth(self.attn(self.norm1(x)))
        add_124: "f32[1, 7, 7, 768]" = torch.ops.aten.add.Tensor(add_120, view_283);  add_120 = view_283 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:454 in forward, code: x = x + self.stochastic_depth(self.mlp(self.norm2(x)))
        var_mean_27 = torch.ops.aten.var_mean.correction(add_124, [3], correction = 0, keepdim = True)
        getitem_54: "f32[1, 7, 7, 1]" = var_mean_27[0]
        getitem_55: "f32[1, 7, 7, 1]" = var_mean_27[1];  var_mean_27 = None
        sub_44: "f32[1, 7, 7, 768]" = torch.ops.aten.sub.Tensor(add_124, getitem_55);  getitem_55 = None
        add_125: "f32[1, 7, 7, 1]" = torch.ops.aten.add.Tensor(getitem_54, 1e-05);  getitem_54 = None
        rsqrt_27: "f32[1, 7, 7, 1]" = torch.ops.aten.rsqrt.default(add_125);  add_125 = None
        mul_99: "f32[1, 7, 7, 768]" = torch.ops.aten.mul.Tensor(sub_44, rsqrt_27);  sub_44 = rsqrt_27 = None
        mul_100: "f32[1, 7, 7, 768]" = torch.ops.aten.mul.Tensor(mul_99, arg176_1);  mul_99 = arg176_1 = None
        add_126: "f32[1, 7, 7, 768]" = torch.ops.aten.add.Tensor(mul_100, arg177_1);  mul_100 = arg177_1 = None
        view_284: "f32[49, 768]" = torch.ops.aten.reshape.default(add_126, [49, 768]);  add_126 = None
        permute_132: "f32[768, 3072]" = torch.ops.aten.permute.default(arg178_1, [1, 0]);  arg178_1 = None
        mm_default_1: "f32[49, 3072]" = torch.ops.aten.mm.default(view_284, permute_132);  view_284 = permute_132 = None
        add_tensor_1: "f32[49, 3072]" = torch.ops.aten.add.Tensor(arg179_1, mm_default_1);  arg179_1 = mm_default_1 = None
        view_285: "f32[1, 7, 7, 3072]" = torch.ops.aten.reshape.default(add_tensor_1, [1, 7, 7, 3072]);  add_tensor_1 = None
        mul_101: "f32[1, 7, 7, 3072]" = torch.ops.aten.mul.Tensor(view_285, 0.5)
        mul_102: "f32[1, 7, 7, 3072]" = torch.ops.aten.mul.Tensor(view_285, 0.7071067811865476);  view_285 = None
        erf_11: "f32[1, 7, 7, 3072]" = torch.ops.aten.erf.default(mul_102);  mul_102 = None
        add_127: "f32[1, 7, 7, 3072]" = torch.ops.aten.add.Tensor(erf_11, 1);  erf_11 = None
        mul_103: "f32[1, 7, 7, 3072]" = torch.ops.aten.mul.Tensor(mul_101, add_127);  mul_101 = add_127 = None
        view_286: "f32[49, 3072]" = torch.ops.aten.reshape.default(mul_103, [49, 3072]);  mul_103 = None
        permute_133: "f32[3072, 768]" = torch.ops.aten.permute.default(arg180_1, [1, 0]);  arg180_1 = None
        mm_default: "f32[49, 768]" = torch.ops.aten.mm.default(view_286, permute_133);  view_286 = permute_133 = None
        add_tensor: "f32[49, 768]" = torch.ops.aten.add.Tensor(arg181_1, mm_default);  arg181_1 = mm_default = None
        view_287: "f32[1, 7, 7, 768]" = torch.ops.aten.reshape.default(add_tensor, [1, 7, 7, 768]);  add_tensor = None
        add_128: "f32[1, 7, 7, 768]" = torch.ops.aten.add.Tensor(add_124, view_287);  add_124 = view_287 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:609 in forward, code: x = self.norm(x)
        var_mean_28 = torch.ops.aten.var_mean.correction(add_128, [3], correction = 0, keepdim = True)
        getitem_56: "f32[1, 7, 7, 1]" = var_mean_28[0]
        getitem_57: "f32[1, 7, 7, 1]" = var_mean_28[1];  var_mean_28 = None
        sub_45: "f32[1, 7, 7, 768]" = torch.ops.aten.sub.Tensor(add_128, getitem_57);  add_128 = getitem_57 = None
        add_129: "f32[1, 7, 7, 1]" = torch.ops.aten.add.Tensor(getitem_56, 1e-05);  getitem_56 = None
        rsqrt_28: "f32[1, 7, 7, 1]" = torch.ops.aten.rsqrt.default(add_129);  add_129 = None
        mul_104: "f32[1, 7, 7, 768]" = torch.ops.aten.mul.Tensor(sub_45, rsqrt_28);  sub_45 = rsqrt_28 = None
        mul_105: "f32[1, 7, 7, 768]" = torch.ops.aten.mul.Tensor(mul_104, arg182_1);  mul_104 = arg182_1 = None
        add_130: "f32[1, 7, 7, 768]" = torch.ops.aten.add.Tensor(mul_105, arg183_1);  mul_105 = arg183_1 = None

        # File: /workspace/work/vision-follow/deps/torchvision/ops/misc.py:321 in forward, code: return torch.permute(x, self.dims)
        permute_134: "f32[1, 768, 7, 7]" = torch.ops.aten.permute.default(add_130, [0, 3, 1, 2]);  add_130 = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:611 in forward, code: x = self.avgpool(x)
        mean: "f32[1, 768, 1, 1]" = torch.ops.aten.mean.dim(permute_134, [-1, -2], True);  permute_134 = None
        as_strided: "f32[1, 768, 1, 1]" = torch.ops.aten.as_strided.default(mean, [1, 768, 1, 1], [768, 1, 768, 768]);  mean = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:612 in forward, code: x = self.flatten(x)
        view_288: "f32[1, 768]" = torch.ops.aten.reshape.default(as_strided, [1, 768]);  as_strided = None

        # File: /workspace/work/vision-follow/deps/torchvision/models/swin_transformer.py:613 in forward, code: x = self.head(x)
        permute_135: "f32[768, 1000]" = torch.ops.aten.permute.default(arg184_1, [1, 0]);  arg184_1 = None
        addmm_48: "f32[1, 1000]" = torch.ops.aten.addmm.default(arg185_1, view_288, permute_135);  arg185_1 = view_288 = permute_135 = None
        return (addmm_48,)
