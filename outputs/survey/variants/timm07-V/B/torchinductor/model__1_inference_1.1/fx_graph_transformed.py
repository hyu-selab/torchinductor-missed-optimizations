class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[24, 3, 4, 4]", arg1_1: "f32[24]", arg2_1: "f32[1, 3, 256, 256]", arg3_1: "f32[24]", arg4_1: "f32[24]", arg5_1: "f32[24, 1, 3, 3]", arg6_1: "f32[24]", arg7_1: "f32[24]", arg8_1: "f32[24]", arg9_1: "f32[96, 24]", arg10_1: "f32[96]", arg11_1: "f32[24, 96]", arg12_1: "f32[24]", arg13_1: "f32[24]", arg14_1: "f32[24, 1, 3, 3]", arg15_1: "f32[24]", arg16_1: "f32[24]", arg17_1: "f32[24]", arg18_1: "f32[96, 24]", arg19_1: "f32[96]", arg20_1: "f32[24, 96]", arg21_1: "f32[24]", arg22_1: "f32[24]", arg23_1: "f32[24]", arg24_1: "f32[24]", arg25_1: "f32[48, 24, 2, 2]", arg26_1: "f32[48]", arg27_1: "f32[48, 1, 5, 5]", arg28_1: "f32[48]", arg29_1: "f32[48]", arg30_1: "f32[48]", arg31_1: "f32[192, 48]", arg32_1: "f32[192]", arg33_1: "f32[48, 192]", arg34_1: "f32[48]", arg35_1: "f32[48]", arg36_1: "f32[24, 1, 3, 3]", arg37_1: "f32[24]", arg38_1: "f32[48, 64, 1, 1]", arg39_1: "f32[48]", arg40_1: "f32[48]", arg41_1: "f32[48]", arg42_1: "f32[48]", arg43_1: "f32[144, 48]", arg44_1: "f32[144]", arg45_1: "f32[4, 1, 1]", arg46_1: "f32[48, 48]", arg47_1: "f32[48]", arg48_1: "f32[48]", arg49_1: "f32[48]", arg50_1: "f32[192, 48]", arg51_1: "f32[192]", arg52_1: "f32[48, 192]", arg53_1: "f32[48]", arg54_1: "f32[48]", arg55_1: "f32[48]", arg56_1: "f32[48]", arg57_1: "f32[88, 48, 2, 2]", arg58_1: "f32[88]", arg59_1: "f32[88, 1, 7, 7]", arg60_1: "f32[88]", arg61_1: "f32[88]", arg62_1: "f32[88]", arg63_1: "f32[352, 88]", arg64_1: "f32[352]", arg65_1: "f32[88, 352]", arg66_1: "f32[88]", arg67_1: "f32[88]", arg68_1: "f32[88, 1, 7, 7]", arg69_1: "f32[88]", arg70_1: "f32[88]", arg71_1: "f32[88]", arg72_1: "f32[352, 88]", arg73_1: "f32[352]", arg74_1: "f32[88, 352]", arg75_1: "f32[88]", arg76_1: "f32[88]", arg77_1: "f32[88, 1, 7, 7]", arg78_1: "f32[88]", arg79_1: "f32[88]", arg80_1: "f32[88]", arg81_1: "f32[352, 88]", arg82_1: "f32[352]", arg83_1: "f32[88, 352]", arg84_1: "f32[88]", arg85_1: "f32[88]", arg86_1: "f32[88, 1, 7, 7]", arg87_1: "f32[88]", arg88_1: "f32[88]", arg89_1: "f32[88]", arg90_1: "f32[352, 88]", arg91_1: "f32[352]", arg92_1: "f32[88, 352]", arg93_1: "f32[88]", arg94_1: "f32[88]", arg95_1: "f32[88, 1, 7, 7]", arg96_1: "f32[88]", arg97_1: "f32[88]", arg98_1: "f32[88]", arg99_1: "f32[352, 88]", arg100_1: "f32[352]", arg101_1: "f32[88, 352]", arg102_1: "f32[88]", arg103_1: "f32[88]", arg104_1: "f32[30, 1, 3, 3]", arg105_1: "f32[30]", arg106_1: "f32[30, 1, 3, 3]", arg107_1: "f32[30]", arg108_1: "f32[88]", arg109_1: "f32[88]", arg110_1: "f32[88]", arg111_1: "f32[264, 88]", arg112_1: "f32[264]", arg113_1: "f32[4, 1, 1]", arg114_1: "f32[88, 88]", arg115_1: "f32[88]", arg116_1: "f32[88]", arg117_1: "f32[88]", arg118_1: "f32[352, 88]", arg119_1: "f32[352]", arg120_1: "f32[88, 352]", arg121_1: "f32[88]", arg122_1: "f32[88]", arg123_1: "f32[88]", arg124_1: "f32[88]", arg125_1: "f32[168, 88, 2, 2]", arg126_1: "f32[168]", arg127_1: "f32[168, 1, 9, 9]", arg128_1: "f32[168]", arg129_1: "f32[168]", arg130_1: "f32[168]", arg131_1: "f32[672, 168]", arg132_1: "f32[672]", arg133_1: "f32[168, 672]", arg134_1: "f32[168]", arg135_1: "f32[168]", arg136_1: "f32[42, 1, 3, 3]", arg137_1: "f32[42]", arg138_1: "f32[42, 1, 3, 3]", arg139_1: "f32[42]", arg140_1: "f32[42, 1, 3, 3]", arg141_1: "f32[42]", arg142_1: "f32[168]", arg143_1: "f32[168]", arg144_1: "f32[168]", arg145_1: "f32[504, 168]", arg146_1: "f32[504]", arg147_1: "f32[4, 1, 1]", arg148_1: "f32[168, 168]", arg149_1: "f32[168]", arg150_1: "f32[168]", arg151_1: "f32[168]", arg152_1: "f32[672, 168]", arg153_1: "f32[672]", arg154_1: "f32[168, 672]", arg155_1: "f32[168]", arg156_1: "f32[168]", arg157_1: "f32[168]", arg158_1: "f32[168]", arg159_1: "f32[1000, 168]", arg160_1: "f32[1000]"):
        # File: /workspace/work/survey/deps/timm/models/edgenext.py:562 in forward_features, code: x = self.stem(x)
        convolution: "f32[1, 24, 64, 64]" = torch.ops.aten.convolution.default(arg2_1, arg0_1, arg1_1, [4, 4], [0, 0], [1, 1], False, [0, 0], 1);  arg2_1 = arg0_1 = arg1_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:128 in forward, code: x = x.permute(0, 2, 3, 1)
        permute: "f32[1, 64, 64, 24]" = torch.ops.aten.permute.default(convolution, [0, 2, 3, 1]);  convolution = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:132 in forward, code: x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        clone: "f32[1, 64, 64, 24]" = torch.ops.aten.clone.default(permute, memory_format = torch.contiguous_format);  permute = None
        var_mean = torch.ops.aten.var_mean.correction(clone, [3], correction = 0, keepdim = True)
        getitem: "f32[1, 64, 64, 1]" = var_mean[0]
        getitem_1: "f32[1, 64, 64, 1]" = var_mean[1];  var_mean = None
        sub: "f32[1, 64, 64, 24]" = torch.ops.aten.sub.Tensor(clone, getitem_1);  clone = getitem_1 = None
        add: "f32[1, 64, 64, 1]" = torch.ops.aten.add.Tensor(getitem, 1e-06);  getitem = None
        rsqrt: "f32[1, 64, 64, 1]" = torch.ops.aten.rsqrt.default(add);  add = None
        mul: "f32[1, 64, 64, 24]" = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = rsqrt = None
        mul_1: "f32[1, 64, 64, 24]" = torch.ops.aten.mul.Tensor(mul, arg3_1);  mul = arg3_1 = None
        add_1: "f32[1, 64, 64, 24]" = torch.ops.aten.add.Tensor(mul_1, arg4_1);  mul_1 = arg4_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:133 in forward, code: x = x.permute(0, 3, 1, 2)
        permute_1: "f32[1, 24, 64, 64]" = torch.ops.aten.permute.default(add_1, [0, 3, 1, 2]);  add_1 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:128 in forward, code: x = self.conv_dw(x)
        convolution_1: "f32[1, 24, 64, 64]" = torch.ops.aten.convolution.default(permute_1, arg5_1, arg6_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 24);  arg5_1 = arg6_1 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:132 in forward, code: x = x.permute(0, 2, 3, 1)  # (N, C, H, W) -> (N, H, W, C)
        permute_2: "f32[1, 64, 64, 24]" = torch.ops.aten.permute.default(convolution_1, [0, 2, 3, 1]);  convolution_1 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:133 in forward, code: x = self.norm(x)
        var_mean_1 = torch.ops.aten.var_mean.correction(permute_2, [3], correction = 0, keepdim = True)
        getitem_2: "f32[1, 64, 64, 1]" = var_mean_1[0]
        getitem_3: "f32[1, 64, 64, 1]" = var_mean_1[1];  var_mean_1 = None
        sub_1: "f32[1, 64, 64, 24]" = torch.ops.aten.sub.Tensor(permute_2, getitem_3);  permute_2 = getitem_3 = None
        add_2: "f32[1, 64, 64, 1]" = torch.ops.aten.add.Tensor(getitem_2, 1e-06);  getitem_2 = None
        rsqrt_1: "f32[1, 64, 64, 1]" = torch.ops.aten.rsqrt.default(add_2);  add_2 = None
        mul_2: "f32[1, 64, 64, 24]" = torch.ops.aten.mul.Tensor(sub_1, rsqrt_1);  sub_1 = rsqrt_1 = None
        mul_3: "f32[1, 64, 64, 24]" = torch.ops.aten.mul.Tensor(mul_2, arg7_1);  mul_2 = arg7_1 = None
        add_3: "f32[1, 64, 64, 24]" = torch.ops.aten.add.Tensor(mul_3, arg8_1);  mul_3 = arg8_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        view: "f32[4096, 24]" = torch.ops.aten.reshape.default(add_3, [4096, 24]);  add_3 = None
        permute_3: "f32[24, 96]" = torch.ops.aten.permute.default(arg9_1, [1, 0]);  arg9_1 = None
        mm_default_23: "f32[4096, 96]" = torch.ops.aten.mm.default(view, permute_3);  view = permute_3 = None
        add_tensor_25: "f32[4096, 96]" = torch.ops.aten.add.Tensor(arg10_1, mm_default_23);  arg10_1 = mm_default_23 = None
        view_1: "f32[1, 64, 64, 96]" = torch.ops.aten.reshape.default(add_tensor_25, [1, 64, 64, 96]);  add_tensor_25 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:49 in forward, code: x = self.act(x)
        mul_4: "f32[1, 64, 64, 96]" = torch.ops.aten.mul.Tensor(view_1, 0.5)
        mul_5: "f32[1, 64, 64, 96]" = torch.ops.aten.mul.Tensor(view_1, 0.7071067811865476);  view_1 = None
        erf: "f32[1, 64, 64, 96]" = torch.ops.aten.erf.default(mul_5);  mul_5 = None
        add_4: "f32[1, 64, 64, 96]" = torch.ops.aten.add.Tensor(erf, 1);  erf = None
        mul_6: "f32[1, 64, 64, 96]" = torch.ops.aten.mul.Tensor(mul_4, add_4);  mul_4 = add_4 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        view_2: "f32[4096, 96]" = torch.ops.aten.reshape.default(mul_6, [4096, 96]);  mul_6 = None
        permute_4: "f32[96, 24]" = torch.ops.aten.permute.default(arg11_1, [1, 0]);  arg11_1 = None
        mm_default_22: "f32[4096, 24]" = torch.ops.aten.mm.default(view_2, permute_4);  view_2 = permute_4 = None
        add_tensor_24: "f32[4096, 24]" = torch.ops.aten.add.Tensor(arg12_1, mm_default_22);  arg12_1 = mm_default_22 = None
        view_3: "f32[1, 64, 64, 24]" = torch.ops.aten.reshape.default(add_tensor_24, [1, 64, 64, 24]);  add_tensor_24 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:136 in forward, code: x = self.gamma * x
        mul_7: "f32[1, 64, 64, 24]" = torch.ops.aten.mul.Tensor(arg13_1, view_3);  arg13_1 = view_3 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:137 in forward, code: x = x.permute(0, 3, 1, 2)  # (N, H, W, C) -> (N, C, H, W)
        permute_5: "f32[1, 24, 64, 64]" = torch.ops.aten.permute.default(mul_7, [0, 3, 1, 2]);  mul_7 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:139 in forward, code: x = shortcut + self.drop_path(x)
        add_5: "f32[1, 24, 64, 64]" = torch.ops.aten.add.Tensor(permute_1, permute_5);  permute_1 = permute_5 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:128 in forward, code: x = self.conv_dw(x)
        convolution_2: "f32[1, 24, 64, 64]" = torch.ops.aten.convolution.default(add_5, arg14_1, arg15_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 24);  arg14_1 = arg15_1 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:132 in forward, code: x = x.permute(0, 2, 3, 1)  # (N, C, H, W) -> (N, H, W, C)
        permute_6: "f32[1, 64, 64, 24]" = torch.ops.aten.permute.default(convolution_2, [0, 2, 3, 1]);  convolution_2 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:133 in forward, code: x = self.norm(x)
        var_mean_2 = torch.ops.aten.var_mean.correction(permute_6, [3], correction = 0, keepdim = True)
        getitem_4: "f32[1, 64, 64, 1]" = var_mean_2[0]
        getitem_5: "f32[1, 64, 64, 1]" = var_mean_2[1];  var_mean_2 = None
        sub_2: "f32[1, 64, 64, 24]" = torch.ops.aten.sub.Tensor(permute_6, getitem_5);  permute_6 = getitem_5 = None
        add_6: "f32[1, 64, 64, 1]" = torch.ops.aten.add.Tensor(getitem_4, 1e-06);  getitem_4 = None
        rsqrt_2: "f32[1, 64, 64, 1]" = torch.ops.aten.rsqrt.default(add_6);  add_6 = None
        mul_8: "f32[1, 64, 64, 24]" = torch.ops.aten.mul.Tensor(sub_2, rsqrt_2);  sub_2 = rsqrt_2 = None
        mul_9: "f32[1, 64, 64, 24]" = torch.ops.aten.mul.Tensor(mul_8, arg16_1);  mul_8 = arg16_1 = None
        add_7: "f32[1, 64, 64, 24]" = torch.ops.aten.add.Tensor(mul_9, arg17_1);  mul_9 = arg17_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        view_4: "f32[4096, 24]" = torch.ops.aten.reshape.default(add_7, [4096, 24]);  add_7 = None
        permute_7: "f32[24, 96]" = torch.ops.aten.permute.default(arg18_1, [1, 0]);  arg18_1 = None
        mm_default_21: "f32[4096, 96]" = torch.ops.aten.mm.default(view_4, permute_7);  view_4 = permute_7 = None
        add_tensor_23: "f32[4096, 96]" = torch.ops.aten.add.Tensor(arg19_1, mm_default_21);  arg19_1 = mm_default_21 = None
        view_5: "f32[1, 64, 64, 96]" = torch.ops.aten.reshape.default(add_tensor_23, [1, 64, 64, 96]);  add_tensor_23 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:49 in forward, code: x = self.act(x)
        mul_10: "f32[1, 64, 64, 96]" = torch.ops.aten.mul.Tensor(view_5, 0.5)
        mul_11: "f32[1, 64, 64, 96]" = torch.ops.aten.mul.Tensor(view_5, 0.7071067811865476);  view_5 = None
        erf_1: "f32[1, 64, 64, 96]" = torch.ops.aten.erf.default(mul_11);  mul_11 = None
        add_8: "f32[1, 64, 64, 96]" = torch.ops.aten.add.Tensor(erf_1, 1);  erf_1 = None
        mul_12: "f32[1, 64, 64, 96]" = torch.ops.aten.mul.Tensor(mul_10, add_8);  mul_10 = add_8 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        view_6: "f32[4096, 96]" = torch.ops.aten.reshape.default(mul_12, [4096, 96]);  mul_12 = None
        permute_8: "f32[96, 24]" = torch.ops.aten.permute.default(arg20_1, [1, 0]);  arg20_1 = None
        mm_default_20: "f32[4096, 24]" = torch.ops.aten.mm.default(view_6, permute_8);  view_6 = permute_8 = None
        add_tensor_22: "f32[4096, 24]" = torch.ops.aten.add.Tensor(arg21_1, mm_default_20);  arg21_1 = mm_default_20 = None
        view_7: "f32[1, 64, 64, 24]" = torch.ops.aten.reshape.default(add_tensor_22, [1, 64, 64, 24]);  add_tensor_22 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:136 in forward, code: x = self.gamma * x
        mul_13: "f32[1, 64, 64, 24]" = torch.ops.aten.mul.Tensor(arg22_1, view_7);  arg22_1 = view_7 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:137 in forward, code: x = x.permute(0, 3, 1, 2)  # (N, H, W, C) -> (N, C, H, W)
        permute_9: "f32[1, 24, 64, 64]" = torch.ops.aten.permute.default(mul_13, [0, 3, 1, 2]);  mul_13 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:139 in forward, code: x = shortcut + self.drop_path(x)
        add_9: "f32[1, 24, 64, 64]" = torch.ops.aten.add.Tensor(add_5, permute_9);  add_5 = permute_9 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:128 in forward, code: x = x.permute(0, 2, 3, 1)
        permute_10: "f32[1, 64, 64, 24]" = torch.ops.aten.permute.default(add_9, [0, 2, 3, 1]);  add_9 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:132 in forward, code: x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        var_mean_3 = torch.ops.aten.var_mean.correction(permute_10, [3], correction = 0, keepdim = True)
        getitem_6: "f32[1, 64, 64, 1]" = var_mean_3[0]
        getitem_7: "f32[1, 64, 64, 1]" = var_mean_3[1];  var_mean_3 = None
        sub_3: "f32[1, 64, 64, 24]" = torch.ops.aten.sub.Tensor(permute_10, getitem_7);  permute_10 = getitem_7 = None
        add_10: "f32[1, 64, 64, 1]" = torch.ops.aten.add.Tensor(getitem_6, 1e-06);  getitem_6 = None
        rsqrt_3: "f32[1, 64, 64, 1]" = torch.ops.aten.rsqrt.default(add_10);  add_10 = None
        mul_14: "f32[1, 64, 64, 24]" = torch.ops.aten.mul.Tensor(sub_3, rsqrt_3);  sub_3 = rsqrt_3 = None
        mul_15: "f32[1, 64, 64, 24]" = torch.ops.aten.mul.Tensor(mul_14, arg23_1);  mul_14 = arg23_1 = None
        add_11: "f32[1, 64, 64, 24]" = torch.ops.aten.add.Tensor(mul_15, arg24_1);  mul_15 = arg24_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:133 in forward, code: x = x.permute(0, 3, 1, 2)
        permute_11: "f32[1, 24, 64, 64]" = torch.ops.aten.permute.default(add_11, [0, 3, 1, 2]);  add_11 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:349 in forward, code: x = self.downsample(x)
        convolution_3: "f32[1, 48, 32, 32]" = torch.ops.aten.convolution.default(permute_11, arg25_1, arg26_1, [2, 2], [0, 0], [1, 1], False, [0, 0], 1);  permute_11 = arg25_1 = arg26_1 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:128 in forward, code: x = self.conv_dw(x)
        convolution_4: "f32[1, 48, 32, 32]" = torch.ops.aten.convolution.default(convolution_3, arg27_1, arg28_1, [1, 1], [2, 2], [1, 1], False, [0, 0], 48);  arg27_1 = arg28_1 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:132 in forward, code: x = x.permute(0, 2, 3, 1)  # (N, C, H, W) -> (N, H, W, C)
        permute_12: "f32[1, 32, 32, 48]" = torch.ops.aten.permute.default(convolution_4, [0, 2, 3, 1]);  convolution_4 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:133 in forward, code: x = self.norm(x)
        var_mean_4 = torch.ops.aten.var_mean.correction(permute_12, [3], correction = 0, keepdim = True)
        getitem_8: "f32[1, 32, 32, 1]" = var_mean_4[0]
        getitem_9: "f32[1, 32, 32, 1]" = var_mean_4[1];  var_mean_4 = None
        sub_4: "f32[1, 32, 32, 48]" = torch.ops.aten.sub.Tensor(permute_12, getitem_9);  permute_12 = getitem_9 = None
        add_12: "f32[1, 32, 32, 1]" = torch.ops.aten.add.Tensor(getitem_8, 1e-06);  getitem_8 = None
        rsqrt_4: "f32[1, 32, 32, 1]" = torch.ops.aten.rsqrt.default(add_12);  add_12 = None
        mul_16: "f32[1, 32, 32, 48]" = torch.ops.aten.mul.Tensor(sub_4, rsqrt_4);  sub_4 = rsqrt_4 = None
        mul_17: "f32[1, 32, 32, 48]" = torch.ops.aten.mul.Tensor(mul_16, arg29_1);  mul_16 = arg29_1 = None
        add_13: "f32[1, 32, 32, 48]" = torch.ops.aten.add.Tensor(mul_17, arg30_1);  mul_17 = arg30_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        view_8: "f32[1024, 48]" = torch.ops.aten.reshape.default(add_13, [1024, 48]);  add_13 = None
        permute_13: "f32[48, 192]" = torch.ops.aten.permute.default(arg31_1, [1, 0]);  arg31_1 = None
        mm_default_19: "f32[1024, 192]" = torch.ops.aten.mm.default(view_8, permute_13);  view_8 = permute_13 = None
        add_tensor_21: "f32[1024, 192]" = torch.ops.aten.add.Tensor(arg32_1, mm_default_19);  arg32_1 = mm_default_19 = None
        view_9: "f32[1, 32, 32, 192]" = torch.ops.aten.reshape.default(add_tensor_21, [1, 32, 32, 192]);  add_tensor_21 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:49 in forward, code: x = self.act(x)
        mul_18: "f32[1, 32, 32, 192]" = torch.ops.aten.mul.Tensor(view_9, 0.5)
        mul_19: "f32[1, 32, 32, 192]" = torch.ops.aten.mul.Tensor(view_9, 0.7071067811865476);  view_9 = None
        erf_2: "f32[1, 32, 32, 192]" = torch.ops.aten.erf.default(mul_19);  mul_19 = None
        add_14: "f32[1, 32, 32, 192]" = torch.ops.aten.add.Tensor(erf_2, 1);  erf_2 = None
        mul_20: "f32[1, 32, 32, 192]" = torch.ops.aten.mul.Tensor(mul_18, add_14);  mul_18 = add_14 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        view_10: "f32[1024, 192]" = torch.ops.aten.reshape.default(mul_20, [1024, 192]);  mul_20 = None
        permute_14: "f32[192, 48]" = torch.ops.aten.permute.default(arg33_1, [1, 0]);  arg33_1 = None
        mm_default_18: "f32[1024, 48]" = torch.ops.aten.mm.default(view_10, permute_14);  view_10 = permute_14 = None
        add_tensor_20: "f32[1024, 48]" = torch.ops.aten.add.Tensor(arg34_1, mm_default_18);  arg34_1 = mm_default_18 = None
        view_11: "f32[1, 32, 32, 48]" = torch.ops.aten.reshape.default(add_tensor_20, [1, 32, 32, 48]);  add_tensor_20 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:136 in forward, code: x = self.gamma * x
        mul_21: "f32[1, 32, 32, 48]" = torch.ops.aten.mul.Tensor(arg35_1, view_11);  arg35_1 = view_11 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:137 in forward, code: x = x.permute(0, 3, 1, 2)  # (N, H, W, C) -> (N, C, H, W)
        permute_15: "f32[1, 48, 32, 32]" = torch.ops.aten.permute.default(mul_21, [0, 3, 1, 2]);  mul_21 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:139 in forward, code: x = shortcut + self.drop_path(x)
        add_15: "f32[1, 48, 32, 32]" = torch.ops.aten.add.Tensor(convolution_3, permute_15);  convolution_3 = permute_15 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:244 in forward, code: spx = x.chunk(len(self.convs) + 1, dim=1)
        split = torch.ops.aten.split.Tensor(add_15, 24, 1)
        getitem_10: "f32[1, 24, 32, 32]" = split[0]
        getitem_11: "f32[1, 24, 32, 32]" = split[1];  split = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:62 in forward, code: inv_mask = ~torch.zeros(shape).to(device=device, dtype=torch.bool)
        full: "f32[1, 32, 32]" = torch.ops.aten.full.default([1, 32, 32], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cpu'), pin_memory = False)
        device_put: "f32[1, 32, 32]" = torch.ops.prims.device_put.default(full, device(type='cuda', index=0));  full = None
        convert_element_type: "b8[1, 32, 32]" = torch.ops.prims.convert_element_type.default(device_put, torch.bool);  device_put = convert_element_type = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:250 in forward, code: sp = conv(sp)
        convolution_5: "f32[1, 24, 32, 32]" = torch.ops.aten.convolution.default(getitem_10, arg36_1, arg37_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 24);  getitem_10 = arg36_1 = arg37_1 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:253 in forward, code: x = torch.cat(spo, 1)
        cat: "f32[1, 48, 32, 32]" = torch.ops.aten.cat.default([convolution_5, getitem_11], 1);  convolution_5 = getitem_11 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:257 in forward, code: x = x.reshape(B, C, H * W).permute(0, 2, 1)
        view_12: "f32[1, 48, 1024]" = torch.ops.aten.reshape.default(cat, [1, 48, 1024]);  cat = None
        permute_16: "f32[1, 1024, 48]" = torch.ops.aten.permute.default(view_12, [0, 2, 1]);  view_12 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:62 in forward, code: inv_mask = ~torch.zeros(shape).to(device=device, dtype=torch.bool)
        full_default: "b8[1, 32, 32]" = torch.ops.aten.full.default([1, 32, 32], True, dtype = torch.bool, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False);  full_default = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:63 in forward, code: y_embed = inv_mask.cumsum(1, dtype=torch.float32)
        iota_default_1: "i64[32]" = torch.ops.prims.iota.default(32, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        mul_tensor_17: "i64[32]" = torch.ops.aten.mul.Tensor(iota_default_1, 1);  iota_default_1 = None
        add_tensor_1: "i64[32]" = torch.ops.aten.add.Tensor(mul_tensor_17, 1);  mul_tensor_17 = None
        convert_element_type_default_2: "f64[32]" = torch.ops.prims.convert_element_type.default(add_tensor_1, torch.float64);  add_tensor_1 = None
        mul_tensor_18: "f64[32]" = torch.ops.aten.mul.Tensor(convert_element_type_default_2, 1);  convert_element_type_default_2 = None
        view_default_1: "f64[1, 32, 1]" = torch.ops.aten.view.default(mul_tensor_18, [1, 32, 1]);  mul_tensor_18 = None
        expand_default_1: "f64[1, 32, 32]" = torch.ops.aten.expand.default(view_default_1, [1, 32, 32]);  view_default_1 = None
        convert_element_type_default_3: "f32[1, 32, 32]" = torch.ops.prims.convert_element_type.default(expand_default_1, torch.float32);  expand_default_1 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:66 in forward, code: y_embed = y_embed / (y_embed[:, -1:, :] + eps) * self.scale
        slice_1: "f32[1, 1, 32]" = torch.ops.aten.slice.Tensor(convert_element_type_default_3, 1, -1, 9223372036854775807)
        add_16: "f32[1, 1, 32]" = torch.ops.aten.add.Tensor(slice_1, 1e-06);  slice_1 = None
        div: "f32[1, 32, 32]" = torch.ops.aten.div.Tensor(convert_element_type_default_3, add_16);  convert_element_type_default_3 = add_16 = None
        mul_22: "f32[1, 32, 32]" = torch.ops.aten.mul.Tensor(div, 6.283185307179586);  div = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:73 in forward, code: pos_y = y_embed[:, :, :, None] / dim_t
        unsqueeze_1: "f32[1, 32, 32, 1]" = torch.ops.aten.unsqueeze.default(mul_22, 3);  mul_22 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:69 in forward, code: dim_t = torch.arange(self.hidden_dim, dtype=torch.int64, device=device).to(torch.float32)
        iota: "i64[32]" = torch.ops.prims.iota.default(32, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        convert_element_type_1: "f32[32]" = torch.ops.prims.convert_element_type.default(iota, torch.float32);  iota = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:70 in forward, code: dim_t = self.temperature ** (2 * torch.div(dim_t, 2, rounding_mode='floor') / self.hidden_dim)
        div_2: "f32[32]" = torch.ops.aten.div.Tensor_mode(convert_element_type_1, 2, rounding_mode = 'floor');  convert_element_type_1 = None
        mul_24: "f32[32]" = torch.ops.aten.mul.Tensor(div_2, 2);  div_2 = None
        div_3: "f32[32]" = torch.ops.aten.div.Tensor(mul_24, 32);  mul_24 = None
        pow_1: "f32[32]" = torch.ops.aten.pow.Scalar(10000.0, div_3);  div_3 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:73 in forward, code: pos_y = y_embed[:, :, :, None] / dim_t
        div_5: "f32[1, 32, 32, 32]" = torch.ops.aten.div.Tensor(unsqueeze_1, pow_1);  unsqueeze_1 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:78 in forward, code: (pos_y[:, :, :, 0::2].sin(),
        slice_5: "f32[1, 32, 32, 16]" = torch.ops.aten.slice.Tensor(div_5, 3, 0, 9223372036854775807, 2)
        sin_1: "f32[1, 32, 32, 16]" = torch.ops.aten.sin.default(slice_5);  slice_5 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:77 in forward, code: pos_y = torch.stack(
        unsqueeze_4: "f32[1, 32, 32, 16, 1]" = torch.ops.aten.unsqueeze.default(sin_1, 4);  sin_1 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:79 in forward, code: pos_y[:, :, :, 1::2].cos()), dim=4).flatten(3)
        slice_6: "f32[1, 32, 32, 16]" = torch.ops.aten.slice.Tensor(div_5, 3, 1, 9223372036854775807, 2);  div_5 = None
        cos_1: "f32[1, 32, 32, 16]" = torch.ops.aten.cos.default(slice_6);  slice_6 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:77 in forward, code: pos_y = torch.stack(
        unsqueeze_5: "f32[1, 32, 32, 16, 1]" = torch.ops.aten.unsqueeze.default(cos_1, 4);  cos_1 = None
        cat_2: "f32[1, 32, 32, 16, 2]" = torch.ops.aten.cat.default([unsqueeze_4, unsqueeze_5], 4);  unsqueeze_4 = unsqueeze_5 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:79 in forward, code: pos_y[:, :, :, 1::2].cos()), dim=4).flatten(3)
        view_14: "f32[1, 32, 32, 32]" = torch.ops.aten.reshape.default(cat_2, [1, 32, 32, 32]);  cat_2 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:64 in forward, code: x_embed = inv_mask.cumsum(2, dtype=torch.float32)
        iota_default: "i64[32]" = torch.ops.prims.iota.default(32, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        mul_tensor_15: "i64[32]" = torch.ops.aten.mul.Tensor(iota_default, 1);  iota_default = None
        add_tensor: "i64[32]" = torch.ops.aten.add.Tensor(mul_tensor_15, 1);  mul_tensor_15 = None
        convert_element_type_default: "f64[32]" = torch.ops.prims.convert_element_type.default(add_tensor, torch.float64);  add_tensor = None
        mul_tensor_16: "f64[32]" = torch.ops.aten.mul.Tensor(convert_element_type_default, 1);  convert_element_type_default = None
        view_default: "f64[1, 1, 32]" = torch.ops.aten.view.default(mul_tensor_16, [1, 1, 32]);  mul_tensor_16 = None
        expand_default: "f64[1, 32, 32]" = torch.ops.aten.expand.default(view_default, [1, 32, 32]);  view_default = None
        convert_element_type_default_1: "f32[1, 32, 32]" = torch.ops.prims.convert_element_type.default(expand_default, torch.float32);  expand_default = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:67 in forward, code: x_embed = x_embed / (x_embed[:, :, -1:] + eps) * self.scale
        slice_2: "f32[1, 32, 1]" = torch.ops.aten.slice.Tensor(convert_element_type_default_1, 2, -1, 9223372036854775807)
        add_17: "f32[1, 32, 1]" = torch.ops.aten.add.Tensor(slice_2, 1e-06);  slice_2 = None
        div_1: "f32[1, 32, 32]" = torch.ops.aten.div.Tensor(convert_element_type_default_1, add_17);  convert_element_type_default_1 = add_17 = None
        mul_23: "f32[1, 32, 32]" = torch.ops.aten.mul.Tensor(div_1, 6.283185307179586);  div_1 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:72 in forward, code: pos_x = x_embed[:, :, :, None] / dim_t
        unsqueeze: "f32[1, 32, 32, 1]" = torch.ops.aten.unsqueeze.default(mul_23, 3);  mul_23 = None
        div_4: "f32[1, 32, 32, 32]" = torch.ops.aten.div.Tensor(unsqueeze, pow_1);  unsqueeze = pow_1 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:75 in forward, code: (pos_x[:, :, :, 0::2].sin(),
        slice_3: "f32[1, 32, 32, 16]" = torch.ops.aten.slice.Tensor(div_4, 3, 0, 9223372036854775807, 2)
        sin: "f32[1, 32, 32, 16]" = torch.ops.aten.sin.default(slice_3);  slice_3 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:74 in forward, code: pos_x = torch.stack(
        unsqueeze_2: "f32[1, 32, 32, 16, 1]" = torch.ops.aten.unsqueeze.default(sin, 4);  sin = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:76 in forward, code: pos_x[:, :, :, 1::2].cos()), dim=4).flatten(3)
        slice_4: "f32[1, 32, 32, 16]" = torch.ops.aten.slice.Tensor(div_4, 3, 1, 9223372036854775807, 2);  div_4 = None
        cos: "f32[1, 32, 32, 16]" = torch.ops.aten.cos.default(slice_4);  slice_4 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:74 in forward, code: pos_x = torch.stack(
        unsqueeze_3: "f32[1, 32, 32, 16, 1]" = torch.ops.aten.unsqueeze.default(cos, 4);  cos = None
        cat_1: "f32[1, 32, 32, 16, 2]" = torch.ops.aten.cat.default([unsqueeze_2, unsqueeze_3], 4);  unsqueeze_2 = unsqueeze_3 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:76 in forward, code: pos_x[:, :, :, 1::2].cos()), dim=4).flatten(3)
        view_13: "f32[1, 32, 32, 32]" = torch.ops.aten.reshape.default(cat_1, [1, 32, 32, 32]);  cat_1 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:80 in forward, code: pos = torch.cat((pos_y, pos_x), dim=3).permute(0, 3, 1, 2)
        cat_3: "f32[1, 32, 32, 64]" = torch.ops.aten.cat.default([view_14, view_13], 3);  view_14 = view_13 = None
        permute_17: "f32[1, 64, 32, 32]" = torch.ops.aten.permute.default(cat_3, [0, 3, 1, 2]);  cat_3 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:81 in forward, code: pos = self.token_projection(pos.to(dtype))
        convolution_6: "f32[1, 48, 32, 32]" = torch.ops.aten.convolution.default(permute_17, arg38_1, arg39_1, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  permute_17 = arg38_1 = arg39_1 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:259 in forward, code: pos_encoding = self.pos_embd((B, H, W)).reshape(B, -1, x.shape[1]).permute(0, 2, 1)
        view_15: "f32[1, 48, 1024]" = torch.ops.aten.reshape.default(convolution_6, [1, 48, 1024]);  convolution_6 = None
        permute_18: "f32[1, 1024, 48]" = torch.ops.aten.permute.default(view_15, [0, 2, 1]);  view_15 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:260 in forward, code: x = x + pos_encoding
        add_18: "f32[1, 1024, 48]" = torch.ops.aten.add.Tensor(permute_16, permute_18);  permute_16 = permute_18 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:261 in forward, code: x = x + self.drop_path(self.gamma_xca * self.xca(self.norm_xca(x)))
        var_mean_5 = torch.ops.aten.var_mean.correction(add_18, [2], correction = 0, keepdim = True)
        getitem_12: "f32[1, 1024, 1]" = var_mean_5[0]
        getitem_13: "f32[1, 1024, 1]" = var_mean_5[1];  var_mean_5 = None
        sub_5: "f32[1, 1024, 48]" = torch.ops.aten.sub.Tensor(add_18, getitem_13);  getitem_13 = None
        add_19: "f32[1, 1024, 1]" = torch.ops.aten.add.Tensor(getitem_12, 1e-06);  getitem_12 = None
        rsqrt_5: "f32[1, 1024, 1]" = torch.ops.aten.rsqrt.default(add_19);  add_19 = None
        mul_25: "f32[1, 1024, 48]" = torch.ops.aten.mul.Tensor(sub_5, rsqrt_5);  sub_5 = rsqrt_5 = None
        mul_26: "f32[1, 1024, 48]" = torch.ops.aten.mul.Tensor(mul_25, arg41_1);  mul_25 = arg41_1 = None
        add_20: "f32[1, 1024, 48]" = torch.ops.aten.add.Tensor(mul_26, arg42_1);  mul_26 = arg42_1 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:166 in forward, code: qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, -1).permute(2, 0, 3, 4, 1)
        view_16: "f32[1024, 48]" = torch.ops.aten.reshape.default(add_20, [1024, 48]);  add_20 = None
        permute_19: "f32[48, 144]" = torch.ops.aten.permute.default(arg43_1, [1, 0]);  arg43_1 = None
        addmm_6: "f32[1024, 144]" = torch.ops.aten.addmm.default(arg44_1, view_16, permute_19);  arg44_1 = view_16 = permute_19 = None
        view_17: "f32[1, 1024, 144]" = torch.ops.aten.reshape.default(addmm_6, [1, 1024, 144]);  addmm_6 = None
        view_18: "f32[1, 1024, 3, 4, 12]" = torch.ops.aten.reshape.default(view_17, [1, 1024, 3, 4, -1]);  view_17 = None
        permute_20: "f32[3, 1, 4, 12, 1024]" = torch.ops.aten.permute.default(view_18, [2, 0, 3, 4, 1]);  view_18 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:167 in forward, code: q, k, v = qkv.unbind(0)
        unbind = torch.ops.aten.unbind.int(permute_20);  permute_20 = None
        getitem_14: "f32[1, 4, 12, 1024]" = unbind[0]
        getitem_15: "f32[1, 4, 12, 1024]" = unbind[1]
        getitem_16: "f32[1, 4, 12, 1024]" = unbind[2];  unbind = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:170 in forward, code: attn = (F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).transpose(-2, -1)) * self.temperature
        pow_2: "f32[1, 4, 12, 1024]" = torch.ops.aten.pow.Tensor_Scalar(getitem_14, 2.0)
        sum_1: "f32[1, 4, 12, 1]" = torch.ops.aten.sum.dim_IntList(pow_2, [3], True);  pow_2 = None
        pow_3: "f32[1, 4, 12, 1]" = torch.ops.aten.pow.Tensor_Scalar(sum_1, 0.5);  sum_1 = None
        clamp_min: "f32[1, 4, 12, 1]" = torch.ops.aten.clamp_min.default(pow_3, 1e-12);  pow_3 = None
        expand: "f32[1, 4, 12, 1024]" = torch.ops.aten.expand.default(clamp_min, [1, 4, 12, 1024]);  clamp_min = None
        div_6: "f32[1, 4, 12, 1024]" = torch.ops.aten.div.Tensor(getitem_14, expand);  getitem_14 = expand = None
        expand_2: "f32[1, 4, 12, 1024]" = torch.ops.aten.expand.default(div_6, [1, 4, 12, 1024]);  div_6 = None
        view_19: "f32[4, 12, 1024]" = torch.ops.aten.reshape.default(expand_2, [4, 12, 1024]);  expand_2 = None
        pow_4: "f32[1, 4, 12, 1024]" = torch.ops.aten.pow.Tensor_Scalar(getitem_15, 2.0)
        sum_2: "f32[1, 4, 12, 1]" = torch.ops.aten.sum.dim_IntList(pow_4, [3], True);  pow_4 = None
        pow_5: "f32[1, 4, 12, 1]" = torch.ops.aten.pow.Tensor_Scalar(sum_2, 0.5);  sum_2 = None
        clamp_min_1: "f32[1, 4, 12, 1]" = torch.ops.aten.clamp_min.default(pow_5, 1e-12);  pow_5 = None
        expand_1: "f32[1, 4, 12, 1024]" = torch.ops.aten.expand.default(clamp_min_1, [1, 4, 12, 1024]);  clamp_min_1 = None
        div_7: "f32[1, 4, 12, 1024]" = torch.ops.aten.div.Tensor(getitem_15, expand_1);  getitem_15 = expand_1 = None
        permute_21: "f32[1, 4, 1024, 12]" = torch.ops.aten.permute.default(div_7, [0, 1, 3, 2]);  div_7 = None
        expand_3: "f32[1, 4, 1024, 12]" = torch.ops.aten.expand.default(permute_21, [1, 4, 1024, 12]);  permute_21 = None
        view_20: "f32[4, 1024, 12]" = torch.ops.aten.reshape.default(expand_3, [4, 1024, 12]);  expand_3 = None
        bmm: "f32[4, 12, 12]" = torch.ops.aten.bmm.default(view_19, view_20);  view_19 = view_20 = None
        view_21: "f32[1, 4, 12, 12]" = torch.ops.aten.reshape.default(bmm, [1, 4, 12, 12]);  bmm = None

        # No stacktrace found for following nodes
        mul_tensor_10: "f32[1, 4, 12, 12]" = torch.ops.aten.mul.Tensor(view_21, arg45_1)
        eq_tensor_2: "b8[1, 4, 12, 12]" = torch.ops.aten.eq.Tensor(mul_tensor_10, mul_tensor_10)
        abs_default_2: "f32[1, 4, 12, 12]" = torch.ops.aten.abs.default(mul_tensor_10)
        ne_scalar_2: "b8[1, 4, 12, 12]" = torch.ops.aten.ne.Scalar(abs_default_2, inf);  abs_default_2 = None
        mul_tensor_14: "b8[1, 4, 12, 12]" = torch.ops.aten.mul.Tensor(eq_tensor_2, ne_scalar_2);  eq_tensor_2 = ne_scalar_2 = None
        logical_not_default_4: "b8[1, 4, 12, 12]" = torch.ops.aten.logical_not.default(mul_tensor_14);  mul_tensor_14 = None
        any_dims_2: "b8[1, 4, 12, 1]" = torch.ops.aten.any.dims(logical_not_default_4, [-1], True);  logical_not_default_4 = None
        logical_not_default_5: "b8[1, 4, 12, 1]" = torch.ops.aten.logical_not.default(any_dims_2);  any_dims_2 = None
        ge_scalar_2: "b8[4, 1, 1]" = torch.ops.aten.ge.Scalar(arg45_1, 0)
        scalar_tensor_default_2: "f32[]" = torch.ops.aten.scalar_tensor.default(1, dtype = torch.float32, device = device(type='cuda', index=0), pin_memory = False)
        neg_default_2: "f32[]" = torch.ops.aten.neg.default(scalar_tensor_default_2)
        where_self_4: "f32[4, 1, 1]" = torch.ops.aten.where.self(ge_scalar_2, scalar_tensor_default_2, neg_default_2);  ge_scalar_2 = scalar_tensor_default_2 = neg_default_2 = None
        mul_tensor_11: "f32[1, 4, 12, 12]" = torch.ops.aten.mul.Tensor(view_21, where_self_4);  view_21 = None
        amax_default_4: "f32[1, 4, 12, 1]" = torch.ops.aten.amax.default(mul_tensor_11, [-1], True)
        sub_tensor_4: "f32[1, 4, 12, 12]" = torch.ops.aten.sub.Tensor(mul_tensor_11, amax_default_4);  mul_tensor_11 = amax_default_4 = None
        mul_tensor_12: "f32[4, 1, 1]" = torch.ops.aten.mul.Tensor(where_self_4, arg45_1);  where_self_4 = arg45_1 = None
        mul_tensor_13: "f32[1, 4, 12, 12]" = torch.ops.aten.mul.Tensor(sub_tensor_4, mul_tensor_12);  sub_tensor_4 = mul_tensor_12 = None
        amax_default_5: "f32[1, 4, 12, 1]" = torch.ops.aten.amax.default(mul_tensor_10, [-1], True)
        sub_tensor_5: "f32[1, 4, 12, 12]" = torch.ops.aten.sub.Tensor(mul_tensor_10, amax_default_5);  mul_tensor_10 = amax_default_5 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:171 in forward, code: attn = attn.softmax(dim=-1)
        where_self_5: "f32[1, 4, 12, 12]" = torch.ops.aten.where.self(logical_not_default_5, mul_tensor_13, sub_tensor_5);  logical_not_default_5 = mul_tensor_13 = sub_tensor_5 = None
        exp: "f32[1, 4, 12, 12]" = torch.ops.aten.exp.default(where_self_5);  where_self_5 = None
        sum_3: "f32[1, 4, 12, 1]" = torch.ops.aten.sum.dim_IntList(exp, [-1], True)
        div_8: "f32[1, 4, 12, 12]" = torch.ops.aten.div.Tensor(exp, sum_3);  exp = sum_3 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:173 in forward, code: x = (attn @ v)
        expand_4: "f32[1, 4, 12, 12]" = torch.ops.aten.expand.default(div_8, [1, 4, 12, 12]);  div_8 = None
        view_22: "f32[4, 12, 12]" = torch.ops.aten.reshape.default(expand_4, [4, 12, 12]);  expand_4 = None
        expand_5: "f32[1, 4, 12, 1024]" = torch.ops.aten.expand.default(getitem_16, [1, 4, 12, 1024]);  getitem_16 = None
        view_23: "f32[4, 12, 1024]" = torch.ops.aten.reshape.default(expand_5, [4, 12, 1024]);  expand_5 = None
        bmm_1: "f32[4, 12, 1024]" = torch.ops.aten.bmm.default(view_22, view_23);  view_22 = view_23 = None
        view_24: "f32[1, 4, 12, 1024]" = torch.ops.aten.reshape.default(bmm_1, [1, 4, 12, 1024]);  bmm_1 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:175 in forward, code: x = x.permute(0, 3, 1, 2).reshape(B, N, C)
        permute_22: "f32[1, 1024, 4, 12]" = torch.ops.aten.permute.default(view_24, [0, 3, 1, 2]);  view_24 = None
        view_25: "f32[1, 1024, 48]" = torch.ops.aten.reshape.default(permute_22, [1, 1024, 48]);  permute_22 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_26: "f32[1024, 48]" = torch.ops.aten.reshape.default(view_25, [1024, 48]);  view_25 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_23: "f32[48, 48]" = torch.ops.aten.permute.default(arg46_1, [1, 0]);  arg46_1 = None
        mm: "f32[1024, 48]" = torch.ops.aten.mm.default(view_26, permute_23);  view_26 = permute_23 = None
        add_21: "f32[1024, 48]" = torch.ops.aten.add.Tensor(mm, arg47_1);  mm = arg47_1 = None
        view_27: "f32[1, 1024, 48]" = torch.ops.aten.reshape.default(add_21, [1, 1024, 48]);  add_21 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:261 in forward, code: x = x + self.drop_path(self.gamma_xca * self.xca(self.norm_xca(x)))
        mul_28: "f32[1, 1024, 48]" = torch.ops.aten.mul.Tensor(arg40_1, view_27);  arg40_1 = view_27 = None
        add_22: "f32[1, 1024, 48]" = torch.ops.aten.add.Tensor(add_18, mul_28);  add_18 = mul_28 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:262 in forward, code: x = x.reshape(B, H, W, C)
        view_28: "f32[1, 32, 32, 48]" = torch.ops.aten.reshape.default(add_22, [1, 32, 32, 48]);  add_22 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:265 in forward, code: x = self.norm(x)
        var_mean_6 = torch.ops.aten.var_mean.correction(view_28, [3], correction = 0, keepdim = True)
        getitem_17: "f32[1, 32, 32, 1]" = var_mean_6[0]
        getitem_18: "f32[1, 32, 32, 1]" = var_mean_6[1];  var_mean_6 = None
        sub_7: "f32[1, 32, 32, 48]" = torch.ops.aten.sub.Tensor(view_28, getitem_18);  view_28 = getitem_18 = None
        add_23: "f32[1, 32, 32, 1]" = torch.ops.aten.add.Tensor(getitem_17, 1e-06);  getitem_17 = None
        rsqrt_6: "f32[1, 32, 32, 1]" = torch.ops.aten.rsqrt.default(add_23);  add_23 = None
        mul_29: "f32[1, 32, 32, 48]" = torch.ops.aten.mul.Tensor(sub_7, rsqrt_6);  sub_7 = rsqrt_6 = None
        mul_30: "f32[1, 32, 32, 48]" = torch.ops.aten.mul.Tensor(mul_29, arg48_1);  mul_29 = arg48_1 = None
        add_24: "f32[1, 32, 32, 48]" = torch.ops.aten.add.Tensor(mul_30, arg49_1);  mul_30 = arg49_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        view_29: "f32[1024, 48]" = torch.ops.aten.reshape.default(add_24, [1024, 48]);  add_24 = None
        permute_24: "f32[48, 192]" = torch.ops.aten.permute.default(arg50_1, [1, 0]);  arg50_1 = None
        mm_default_17: "f32[1024, 192]" = torch.ops.aten.mm.default(view_29, permute_24);  view_29 = permute_24 = None
        add_tensor_19: "f32[1024, 192]" = torch.ops.aten.add.Tensor(arg51_1, mm_default_17);  arg51_1 = mm_default_17 = None
        view_30: "f32[1, 32, 32, 192]" = torch.ops.aten.reshape.default(add_tensor_19, [1, 32, 32, 192]);  add_tensor_19 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:49 in forward, code: x = self.act(x)
        mul_31: "f32[1, 32, 32, 192]" = torch.ops.aten.mul.Tensor(view_30, 0.5)
        mul_32: "f32[1, 32, 32, 192]" = torch.ops.aten.mul.Tensor(view_30, 0.7071067811865476);  view_30 = None
        erf_3: "f32[1, 32, 32, 192]" = torch.ops.aten.erf.default(mul_32);  mul_32 = None
        add_25: "f32[1, 32, 32, 192]" = torch.ops.aten.add.Tensor(erf_3, 1);  erf_3 = None
        mul_33: "f32[1, 32, 32, 192]" = torch.ops.aten.mul.Tensor(mul_31, add_25);  mul_31 = add_25 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        view_31: "f32[1024, 192]" = torch.ops.aten.reshape.default(mul_33, [1024, 192]);  mul_33 = None
        permute_25: "f32[192, 48]" = torch.ops.aten.permute.default(arg52_1, [1, 0]);  arg52_1 = None
        mm_default_16: "f32[1024, 48]" = torch.ops.aten.mm.default(view_31, permute_25);  view_31 = permute_25 = None
        add_tensor_18: "f32[1024, 48]" = torch.ops.aten.add.Tensor(arg53_1, mm_default_16);  arg53_1 = mm_default_16 = None
        view_32: "f32[1, 32, 32, 48]" = torch.ops.aten.reshape.default(add_tensor_18, [1, 32, 32, 48]);  add_tensor_18 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:268 in forward, code: x = self.gamma * x
        mul_34: "f32[1, 32, 32, 48]" = torch.ops.aten.mul.Tensor(arg54_1, view_32);  arg54_1 = view_32 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:269 in forward, code: x = x.permute(0, 3, 1, 2)  # (N, H, W, C) -> (N, C, H, W)
        permute_26: "f32[1, 48, 32, 32]" = torch.ops.aten.permute.default(mul_34, [0, 3, 1, 2]);  mul_34 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:271 in forward, code: x = shortcut + self.drop_path(x)
        add_26: "f32[1, 48, 32, 32]" = torch.ops.aten.add.Tensor(add_15, permute_26);  add_15 = permute_26 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:128 in forward, code: x = x.permute(0, 2, 3, 1)
        permute_27: "f32[1, 32, 32, 48]" = torch.ops.aten.permute.default(add_26, [0, 2, 3, 1]);  add_26 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:132 in forward, code: x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        var_mean_7 = torch.ops.aten.var_mean.correction(permute_27, [3], correction = 0, keepdim = True)
        getitem_19: "f32[1, 32, 32, 1]" = var_mean_7[0]
        getitem_20: "f32[1, 32, 32, 1]" = var_mean_7[1];  var_mean_7 = None
        sub_8: "f32[1, 32, 32, 48]" = torch.ops.aten.sub.Tensor(permute_27, getitem_20);  permute_27 = getitem_20 = None
        add_27: "f32[1, 32, 32, 1]" = torch.ops.aten.add.Tensor(getitem_19, 1e-06);  getitem_19 = None
        rsqrt_7: "f32[1, 32, 32, 1]" = torch.ops.aten.rsqrt.default(add_27);  add_27 = None
        mul_35: "f32[1, 32, 32, 48]" = torch.ops.aten.mul.Tensor(sub_8, rsqrt_7);  sub_8 = rsqrt_7 = None
        mul_36: "f32[1, 32, 32, 48]" = torch.ops.aten.mul.Tensor(mul_35, arg55_1);  mul_35 = arg55_1 = None
        add_28: "f32[1, 32, 32, 48]" = torch.ops.aten.add.Tensor(mul_36, arg56_1);  mul_36 = arg56_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:133 in forward, code: x = x.permute(0, 3, 1, 2)
        permute_28: "f32[1, 48, 32, 32]" = torch.ops.aten.permute.default(add_28, [0, 3, 1, 2]);  add_28 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:349 in forward, code: x = self.downsample(x)
        convolution_7: "f32[1, 88, 16, 16]" = torch.ops.aten.convolution.default(permute_28, arg57_1, arg58_1, [2, 2], [0, 0], [1, 1], False, [0, 0], 1);  permute_28 = arg57_1 = arg58_1 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:128 in forward, code: x = self.conv_dw(x)
        convolution_8: "f32[1, 88, 16, 16]" = torch.ops.aten.convolution.default(convolution_7, arg59_1, arg60_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 88);  arg59_1 = arg60_1 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:132 in forward, code: x = x.permute(0, 2, 3, 1)  # (N, C, H, W) -> (N, H, W, C)
        permute_29: "f32[1, 16, 16, 88]" = torch.ops.aten.permute.default(convolution_8, [0, 2, 3, 1]);  convolution_8 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:133 in forward, code: x = self.norm(x)
        var_mean_8 = torch.ops.aten.var_mean.correction(permute_29, [3], correction = 0, keepdim = True)
        getitem_21: "f32[1, 16, 16, 1]" = var_mean_8[0]
        getitem_22: "f32[1, 16, 16, 1]" = var_mean_8[1];  var_mean_8 = None
        sub_9: "f32[1, 16, 16, 88]" = torch.ops.aten.sub.Tensor(permute_29, getitem_22);  permute_29 = getitem_22 = None
        add_29: "f32[1, 16, 16, 1]" = torch.ops.aten.add.Tensor(getitem_21, 1e-06);  getitem_21 = None
        rsqrt_8: "f32[1, 16, 16, 1]" = torch.ops.aten.rsqrt.default(add_29);  add_29 = None
        mul_37: "f32[1, 16, 16, 88]" = torch.ops.aten.mul.Tensor(sub_9, rsqrt_8);  sub_9 = rsqrt_8 = None
        mul_38: "f32[1, 16, 16, 88]" = torch.ops.aten.mul.Tensor(mul_37, arg61_1);  mul_37 = arg61_1 = None
        add_30: "f32[1, 16, 16, 88]" = torch.ops.aten.add.Tensor(mul_38, arg62_1);  mul_38 = arg62_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        view_33: "f32[256, 88]" = torch.ops.aten.reshape.default(add_30, [256, 88]);  add_30 = None
        permute_30: "f32[88, 352]" = torch.ops.aten.permute.default(arg63_1, [1, 0]);  arg63_1 = None
        mm_default_15: "f32[256, 352]" = torch.ops.aten.mm.default(view_33, permute_30);  view_33 = permute_30 = None
        add_tensor_17: "f32[256, 352]" = torch.ops.aten.add.Tensor(arg64_1, mm_default_15);  arg64_1 = mm_default_15 = None
        view_34: "f32[1, 16, 16, 352]" = torch.ops.aten.reshape.default(add_tensor_17, [1, 16, 16, 352]);  add_tensor_17 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:49 in forward, code: x = self.act(x)
        mul_39: "f32[1, 16, 16, 352]" = torch.ops.aten.mul.Tensor(view_34, 0.5)
        mul_40: "f32[1, 16, 16, 352]" = torch.ops.aten.mul.Tensor(view_34, 0.7071067811865476);  view_34 = None
        erf_4: "f32[1, 16, 16, 352]" = torch.ops.aten.erf.default(mul_40);  mul_40 = None
        add_31: "f32[1, 16, 16, 352]" = torch.ops.aten.add.Tensor(erf_4, 1);  erf_4 = None
        mul_41: "f32[1, 16, 16, 352]" = torch.ops.aten.mul.Tensor(mul_39, add_31);  mul_39 = add_31 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        view_35: "f32[256, 352]" = torch.ops.aten.reshape.default(mul_41, [256, 352]);  mul_41 = None
        permute_31: "f32[352, 88]" = torch.ops.aten.permute.default(arg65_1, [1, 0]);  arg65_1 = None
        mm_default_14: "f32[256, 88]" = torch.ops.aten.mm.default(view_35, permute_31);  view_35 = permute_31 = None
        add_tensor_16: "f32[256, 88]" = torch.ops.aten.add.Tensor(arg66_1, mm_default_14);  arg66_1 = mm_default_14 = None
        view_36: "f32[1, 16, 16, 88]" = torch.ops.aten.reshape.default(add_tensor_16, [1, 16, 16, 88]);  add_tensor_16 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:136 in forward, code: x = self.gamma * x
        mul_42: "f32[1, 16, 16, 88]" = torch.ops.aten.mul.Tensor(arg67_1, view_36);  arg67_1 = view_36 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:137 in forward, code: x = x.permute(0, 3, 1, 2)  # (N, H, W, C) -> (N, C, H, W)
        permute_32: "f32[1, 88, 16, 16]" = torch.ops.aten.permute.default(mul_42, [0, 3, 1, 2]);  mul_42 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:139 in forward, code: x = shortcut + self.drop_path(x)
        add_32: "f32[1, 88, 16, 16]" = torch.ops.aten.add.Tensor(convolution_7, permute_32);  convolution_7 = permute_32 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:128 in forward, code: x = self.conv_dw(x)
        convolution_9: "f32[1, 88, 16, 16]" = torch.ops.aten.convolution.default(add_32, arg68_1, arg69_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 88);  arg68_1 = arg69_1 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:132 in forward, code: x = x.permute(0, 2, 3, 1)  # (N, C, H, W) -> (N, H, W, C)
        permute_33: "f32[1, 16, 16, 88]" = torch.ops.aten.permute.default(convolution_9, [0, 2, 3, 1]);  convolution_9 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:133 in forward, code: x = self.norm(x)
        var_mean_9 = torch.ops.aten.var_mean.correction(permute_33, [3], correction = 0, keepdim = True)
        getitem_23: "f32[1, 16, 16, 1]" = var_mean_9[0]
        getitem_24: "f32[1, 16, 16, 1]" = var_mean_9[1];  var_mean_9 = None
        sub_10: "f32[1, 16, 16, 88]" = torch.ops.aten.sub.Tensor(permute_33, getitem_24);  permute_33 = getitem_24 = None
        add_33: "f32[1, 16, 16, 1]" = torch.ops.aten.add.Tensor(getitem_23, 1e-06);  getitem_23 = None
        rsqrt_9: "f32[1, 16, 16, 1]" = torch.ops.aten.rsqrt.default(add_33);  add_33 = None
        mul_43: "f32[1, 16, 16, 88]" = torch.ops.aten.mul.Tensor(sub_10, rsqrt_9);  sub_10 = rsqrt_9 = None
        mul_44: "f32[1, 16, 16, 88]" = torch.ops.aten.mul.Tensor(mul_43, arg70_1);  mul_43 = arg70_1 = None
        add_34: "f32[1, 16, 16, 88]" = torch.ops.aten.add.Tensor(mul_44, arg71_1);  mul_44 = arg71_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        view_37: "f32[256, 88]" = torch.ops.aten.reshape.default(add_34, [256, 88]);  add_34 = None
        permute_34: "f32[88, 352]" = torch.ops.aten.permute.default(arg72_1, [1, 0]);  arg72_1 = None
        mm_default_13: "f32[256, 352]" = torch.ops.aten.mm.default(view_37, permute_34);  view_37 = permute_34 = None
        add_tensor_15: "f32[256, 352]" = torch.ops.aten.add.Tensor(arg73_1, mm_default_13);  arg73_1 = mm_default_13 = None
        view_38: "f32[1, 16, 16, 352]" = torch.ops.aten.reshape.default(add_tensor_15, [1, 16, 16, 352]);  add_tensor_15 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:49 in forward, code: x = self.act(x)
        mul_45: "f32[1, 16, 16, 352]" = torch.ops.aten.mul.Tensor(view_38, 0.5)
        mul_46: "f32[1, 16, 16, 352]" = torch.ops.aten.mul.Tensor(view_38, 0.7071067811865476);  view_38 = None
        erf_5: "f32[1, 16, 16, 352]" = torch.ops.aten.erf.default(mul_46);  mul_46 = None
        add_35: "f32[1, 16, 16, 352]" = torch.ops.aten.add.Tensor(erf_5, 1);  erf_5 = None
        mul_47: "f32[1, 16, 16, 352]" = torch.ops.aten.mul.Tensor(mul_45, add_35);  mul_45 = add_35 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        view_39: "f32[256, 352]" = torch.ops.aten.reshape.default(mul_47, [256, 352]);  mul_47 = None
        permute_35: "f32[352, 88]" = torch.ops.aten.permute.default(arg74_1, [1, 0]);  arg74_1 = None
        mm_default_12: "f32[256, 88]" = torch.ops.aten.mm.default(view_39, permute_35);  view_39 = permute_35 = None
        add_tensor_14: "f32[256, 88]" = torch.ops.aten.add.Tensor(arg75_1, mm_default_12);  arg75_1 = mm_default_12 = None
        view_40: "f32[1, 16, 16, 88]" = torch.ops.aten.reshape.default(add_tensor_14, [1, 16, 16, 88]);  add_tensor_14 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:136 in forward, code: x = self.gamma * x
        mul_48: "f32[1, 16, 16, 88]" = torch.ops.aten.mul.Tensor(arg76_1, view_40);  arg76_1 = view_40 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:137 in forward, code: x = x.permute(0, 3, 1, 2)  # (N, H, W, C) -> (N, C, H, W)
        permute_36: "f32[1, 88, 16, 16]" = torch.ops.aten.permute.default(mul_48, [0, 3, 1, 2]);  mul_48 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:139 in forward, code: x = shortcut + self.drop_path(x)
        add_36: "f32[1, 88, 16, 16]" = torch.ops.aten.add.Tensor(add_32, permute_36);  add_32 = permute_36 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:128 in forward, code: x = self.conv_dw(x)
        convolution_10: "f32[1, 88, 16, 16]" = torch.ops.aten.convolution.default(add_36, arg77_1, arg78_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 88);  arg77_1 = arg78_1 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:132 in forward, code: x = x.permute(0, 2, 3, 1)  # (N, C, H, W) -> (N, H, W, C)
        permute_37: "f32[1, 16, 16, 88]" = torch.ops.aten.permute.default(convolution_10, [0, 2, 3, 1]);  convolution_10 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:133 in forward, code: x = self.norm(x)
        var_mean_10 = torch.ops.aten.var_mean.correction(permute_37, [3], correction = 0, keepdim = True)
        getitem_25: "f32[1, 16, 16, 1]" = var_mean_10[0]
        getitem_26: "f32[1, 16, 16, 1]" = var_mean_10[1];  var_mean_10 = None
        sub_11: "f32[1, 16, 16, 88]" = torch.ops.aten.sub.Tensor(permute_37, getitem_26);  permute_37 = getitem_26 = None
        add_37: "f32[1, 16, 16, 1]" = torch.ops.aten.add.Tensor(getitem_25, 1e-06);  getitem_25 = None
        rsqrt_10: "f32[1, 16, 16, 1]" = torch.ops.aten.rsqrt.default(add_37);  add_37 = None
        mul_49: "f32[1, 16, 16, 88]" = torch.ops.aten.mul.Tensor(sub_11, rsqrt_10);  sub_11 = rsqrt_10 = None
        mul_50: "f32[1, 16, 16, 88]" = torch.ops.aten.mul.Tensor(mul_49, arg79_1);  mul_49 = arg79_1 = None
        add_38: "f32[1, 16, 16, 88]" = torch.ops.aten.add.Tensor(mul_50, arg80_1);  mul_50 = arg80_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        view_41: "f32[256, 88]" = torch.ops.aten.reshape.default(add_38, [256, 88]);  add_38 = None
        permute_38: "f32[88, 352]" = torch.ops.aten.permute.default(arg81_1, [1, 0]);  arg81_1 = None
        mm_default_11: "f32[256, 352]" = torch.ops.aten.mm.default(view_41, permute_38);  view_41 = permute_38 = None
        add_tensor_13: "f32[256, 352]" = torch.ops.aten.add.Tensor(arg82_1, mm_default_11);  arg82_1 = mm_default_11 = None
        view_42: "f32[1, 16, 16, 352]" = torch.ops.aten.reshape.default(add_tensor_13, [1, 16, 16, 352]);  add_tensor_13 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:49 in forward, code: x = self.act(x)
        mul_51: "f32[1, 16, 16, 352]" = torch.ops.aten.mul.Tensor(view_42, 0.5)
        mul_52: "f32[1, 16, 16, 352]" = torch.ops.aten.mul.Tensor(view_42, 0.7071067811865476);  view_42 = None
        erf_6: "f32[1, 16, 16, 352]" = torch.ops.aten.erf.default(mul_52);  mul_52 = None
        add_39: "f32[1, 16, 16, 352]" = torch.ops.aten.add.Tensor(erf_6, 1);  erf_6 = None
        mul_53: "f32[1, 16, 16, 352]" = torch.ops.aten.mul.Tensor(mul_51, add_39);  mul_51 = add_39 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        view_43: "f32[256, 352]" = torch.ops.aten.reshape.default(mul_53, [256, 352]);  mul_53 = None
        permute_39: "f32[352, 88]" = torch.ops.aten.permute.default(arg83_1, [1, 0]);  arg83_1 = None
        mm_default_10: "f32[256, 88]" = torch.ops.aten.mm.default(view_43, permute_39);  view_43 = permute_39 = None
        add_tensor_12: "f32[256, 88]" = torch.ops.aten.add.Tensor(arg84_1, mm_default_10);  arg84_1 = mm_default_10 = None
        view_44: "f32[1, 16, 16, 88]" = torch.ops.aten.reshape.default(add_tensor_12, [1, 16, 16, 88]);  add_tensor_12 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:136 in forward, code: x = self.gamma * x
        mul_54: "f32[1, 16, 16, 88]" = torch.ops.aten.mul.Tensor(arg85_1, view_44);  arg85_1 = view_44 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:137 in forward, code: x = x.permute(0, 3, 1, 2)  # (N, H, W, C) -> (N, C, H, W)
        permute_40: "f32[1, 88, 16, 16]" = torch.ops.aten.permute.default(mul_54, [0, 3, 1, 2]);  mul_54 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:139 in forward, code: x = shortcut + self.drop_path(x)
        add_40: "f32[1, 88, 16, 16]" = torch.ops.aten.add.Tensor(add_36, permute_40);  add_36 = permute_40 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:128 in forward, code: x = self.conv_dw(x)
        convolution_11: "f32[1, 88, 16, 16]" = torch.ops.aten.convolution.default(add_40, arg86_1, arg87_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 88);  arg86_1 = arg87_1 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:132 in forward, code: x = x.permute(0, 2, 3, 1)  # (N, C, H, W) -> (N, H, W, C)
        permute_41: "f32[1, 16, 16, 88]" = torch.ops.aten.permute.default(convolution_11, [0, 2, 3, 1]);  convolution_11 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:133 in forward, code: x = self.norm(x)
        var_mean_11 = torch.ops.aten.var_mean.correction(permute_41, [3], correction = 0, keepdim = True)
        getitem_27: "f32[1, 16, 16, 1]" = var_mean_11[0]
        getitem_28: "f32[1, 16, 16, 1]" = var_mean_11[1];  var_mean_11 = None
        sub_12: "f32[1, 16, 16, 88]" = torch.ops.aten.sub.Tensor(permute_41, getitem_28);  permute_41 = getitem_28 = None
        add_41: "f32[1, 16, 16, 1]" = torch.ops.aten.add.Tensor(getitem_27, 1e-06);  getitem_27 = None
        rsqrt_11: "f32[1, 16, 16, 1]" = torch.ops.aten.rsqrt.default(add_41);  add_41 = None
        mul_55: "f32[1, 16, 16, 88]" = torch.ops.aten.mul.Tensor(sub_12, rsqrt_11);  sub_12 = rsqrt_11 = None
        mul_56: "f32[1, 16, 16, 88]" = torch.ops.aten.mul.Tensor(mul_55, arg88_1);  mul_55 = arg88_1 = None
        add_42: "f32[1, 16, 16, 88]" = torch.ops.aten.add.Tensor(mul_56, arg89_1);  mul_56 = arg89_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        view_45: "f32[256, 88]" = torch.ops.aten.reshape.default(add_42, [256, 88]);  add_42 = None
        permute_42: "f32[88, 352]" = torch.ops.aten.permute.default(arg90_1, [1, 0]);  arg90_1 = None
        mm_default_9: "f32[256, 352]" = torch.ops.aten.mm.default(view_45, permute_42);  view_45 = permute_42 = None
        add_tensor_11: "f32[256, 352]" = torch.ops.aten.add.Tensor(arg91_1, mm_default_9);  arg91_1 = mm_default_9 = None
        view_46: "f32[1, 16, 16, 352]" = torch.ops.aten.reshape.default(add_tensor_11, [1, 16, 16, 352]);  add_tensor_11 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:49 in forward, code: x = self.act(x)
        mul_57: "f32[1, 16, 16, 352]" = torch.ops.aten.mul.Tensor(view_46, 0.5)
        mul_58: "f32[1, 16, 16, 352]" = torch.ops.aten.mul.Tensor(view_46, 0.7071067811865476);  view_46 = None
        erf_7: "f32[1, 16, 16, 352]" = torch.ops.aten.erf.default(mul_58);  mul_58 = None
        add_43: "f32[1, 16, 16, 352]" = torch.ops.aten.add.Tensor(erf_7, 1);  erf_7 = None
        mul_59: "f32[1, 16, 16, 352]" = torch.ops.aten.mul.Tensor(mul_57, add_43);  mul_57 = add_43 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        view_47: "f32[256, 352]" = torch.ops.aten.reshape.default(mul_59, [256, 352]);  mul_59 = None
        permute_43: "f32[352, 88]" = torch.ops.aten.permute.default(arg92_1, [1, 0]);  arg92_1 = None
        mm_default_8: "f32[256, 88]" = torch.ops.aten.mm.default(view_47, permute_43);  view_47 = permute_43 = None
        add_tensor_10: "f32[256, 88]" = torch.ops.aten.add.Tensor(arg93_1, mm_default_8);  arg93_1 = mm_default_8 = None
        view_48: "f32[1, 16, 16, 88]" = torch.ops.aten.reshape.default(add_tensor_10, [1, 16, 16, 88]);  add_tensor_10 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:136 in forward, code: x = self.gamma * x
        mul_60: "f32[1, 16, 16, 88]" = torch.ops.aten.mul.Tensor(arg94_1, view_48);  arg94_1 = view_48 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:137 in forward, code: x = x.permute(0, 3, 1, 2)  # (N, H, W, C) -> (N, C, H, W)
        permute_44: "f32[1, 88, 16, 16]" = torch.ops.aten.permute.default(mul_60, [0, 3, 1, 2]);  mul_60 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:139 in forward, code: x = shortcut + self.drop_path(x)
        add_44: "f32[1, 88, 16, 16]" = torch.ops.aten.add.Tensor(add_40, permute_44);  add_40 = permute_44 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:128 in forward, code: x = self.conv_dw(x)
        convolution_12: "f32[1, 88, 16, 16]" = torch.ops.aten.convolution.default(add_44, arg95_1, arg96_1, [1, 1], [3, 3], [1, 1], False, [0, 0], 88);  arg95_1 = arg96_1 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:132 in forward, code: x = x.permute(0, 2, 3, 1)  # (N, C, H, W) -> (N, H, W, C)
        permute_45: "f32[1, 16, 16, 88]" = torch.ops.aten.permute.default(convolution_12, [0, 2, 3, 1]);  convolution_12 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:133 in forward, code: x = self.norm(x)
        var_mean_12 = torch.ops.aten.var_mean.correction(permute_45, [3], correction = 0, keepdim = True)
        getitem_29: "f32[1, 16, 16, 1]" = var_mean_12[0]
        getitem_30: "f32[1, 16, 16, 1]" = var_mean_12[1];  var_mean_12 = None
        sub_13: "f32[1, 16, 16, 88]" = torch.ops.aten.sub.Tensor(permute_45, getitem_30);  permute_45 = getitem_30 = None
        add_45: "f32[1, 16, 16, 1]" = torch.ops.aten.add.Tensor(getitem_29, 1e-06);  getitem_29 = None
        rsqrt_12: "f32[1, 16, 16, 1]" = torch.ops.aten.rsqrt.default(add_45);  add_45 = None
        mul_61: "f32[1, 16, 16, 88]" = torch.ops.aten.mul.Tensor(sub_13, rsqrt_12);  sub_13 = rsqrt_12 = None
        mul_62: "f32[1, 16, 16, 88]" = torch.ops.aten.mul.Tensor(mul_61, arg97_1);  mul_61 = arg97_1 = None
        add_46: "f32[1, 16, 16, 88]" = torch.ops.aten.add.Tensor(mul_62, arg98_1);  mul_62 = arg98_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        view_49: "f32[256, 88]" = torch.ops.aten.reshape.default(add_46, [256, 88]);  add_46 = None
        permute_46: "f32[88, 352]" = torch.ops.aten.permute.default(arg99_1, [1, 0]);  arg99_1 = None
        mm_default_7: "f32[256, 352]" = torch.ops.aten.mm.default(view_49, permute_46);  view_49 = permute_46 = None
        add_tensor_9: "f32[256, 352]" = torch.ops.aten.add.Tensor(arg100_1, mm_default_7);  arg100_1 = mm_default_7 = None
        view_50: "f32[1, 16, 16, 352]" = torch.ops.aten.reshape.default(add_tensor_9, [1, 16, 16, 352]);  add_tensor_9 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:49 in forward, code: x = self.act(x)
        mul_63: "f32[1, 16, 16, 352]" = torch.ops.aten.mul.Tensor(view_50, 0.5)
        mul_64: "f32[1, 16, 16, 352]" = torch.ops.aten.mul.Tensor(view_50, 0.7071067811865476);  view_50 = None
        erf_8: "f32[1, 16, 16, 352]" = torch.ops.aten.erf.default(mul_64);  mul_64 = None
        add_47: "f32[1, 16, 16, 352]" = torch.ops.aten.add.Tensor(erf_8, 1);  erf_8 = None
        mul_65: "f32[1, 16, 16, 352]" = torch.ops.aten.mul.Tensor(mul_63, add_47);  mul_63 = add_47 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        view_51: "f32[256, 352]" = torch.ops.aten.reshape.default(mul_65, [256, 352]);  mul_65 = None
        permute_47: "f32[352, 88]" = torch.ops.aten.permute.default(arg101_1, [1, 0]);  arg101_1 = None
        mm_default_6: "f32[256, 88]" = torch.ops.aten.mm.default(view_51, permute_47);  view_51 = permute_47 = None
        add_tensor_8: "f32[256, 88]" = torch.ops.aten.add.Tensor(arg102_1, mm_default_6);  arg102_1 = mm_default_6 = None
        view_52: "f32[1, 16, 16, 88]" = torch.ops.aten.reshape.default(add_tensor_8, [1, 16, 16, 88]);  add_tensor_8 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:136 in forward, code: x = self.gamma * x
        mul_66: "f32[1, 16, 16, 88]" = torch.ops.aten.mul.Tensor(arg103_1, view_52);  arg103_1 = view_52 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:137 in forward, code: x = x.permute(0, 3, 1, 2)  # (N, H, W, C) -> (N, C, H, W)
        permute_48: "f32[1, 88, 16, 16]" = torch.ops.aten.permute.default(mul_66, [0, 3, 1, 2]);  mul_66 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:139 in forward, code: x = shortcut + self.drop_path(x)
        add_48: "f32[1, 88, 16, 16]" = torch.ops.aten.add.Tensor(add_44, permute_48);  add_44 = permute_48 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:244 in forward, code: spx = x.chunk(len(self.convs) + 1, dim=1)
        split_1 = torch.ops.aten.split.Tensor(add_48, 30, 1)
        getitem_31: "f32[1, 30, 16, 16]" = split_1[0]
        getitem_32: "f32[1, 30, 16, 16]" = split_1[1]
        getitem_33: "f32[1, 28, 16, 16]" = split_1[2];  split_1 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:250 in forward, code: sp = conv(sp)
        convolution_13: "f32[1, 30, 16, 16]" = torch.ops.aten.convolution.default(getitem_31, arg104_1, arg105_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 30);  getitem_31 = arg104_1 = arg105_1 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:249 in forward, code: sp = sp + spx[i]
        add_49: "f32[1, 30, 16, 16]" = torch.ops.aten.add.Tensor(convolution_13, getitem_32);  getitem_32 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:250 in forward, code: sp = conv(sp)
        convolution_14: "f32[1, 30, 16, 16]" = torch.ops.aten.convolution.default(add_49, arg106_1, arg107_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 30);  add_49 = arg106_1 = arg107_1 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:253 in forward, code: x = torch.cat(spo, 1)
        cat_4: "f32[1, 88, 16, 16]" = torch.ops.aten.cat.default([convolution_13, convolution_14, getitem_33], 1);  convolution_13 = convolution_14 = getitem_33 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:257 in forward, code: x = x.reshape(B, C, H * W).permute(0, 2, 1)
        view_53: "f32[1, 88, 256]" = torch.ops.aten.reshape.default(cat_4, [1, 88, 256]);  cat_4 = None
        permute_49: "f32[1, 256, 88]" = torch.ops.aten.permute.default(view_53, [0, 2, 1]);  view_53 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:261 in forward, code: x = x + self.drop_path(self.gamma_xca * self.xca(self.norm_xca(x)))
        var_mean_13 = torch.ops.aten.var_mean.correction(permute_49, [2], correction = 0, keepdim = True)
        getitem_34: "f32[1, 256, 1]" = var_mean_13[0]
        getitem_35: "f32[1, 256, 1]" = var_mean_13[1];  var_mean_13 = None
        sub_14: "f32[1, 256, 88]" = torch.ops.aten.sub.Tensor(permute_49, getitem_35);  getitem_35 = None
        add_50: "f32[1, 256, 1]" = torch.ops.aten.add.Tensor(getitem_34, 1e-06);  getitem_34 = None
        rsqrt_13: "f32[1, 256, 1]" = torch.ops.aten.rsqrt.default(add_50);  add_50 = None
        mul_67: "f32[1, 256, 88]" = torch.ops.aten.mul.Tensor(sub_14, rsqrt_13);  sub_14 = rsqrt_13 = None
        mul_68: "f32[1, 256, 88]" = torch.ops.aten.mul.Tensor(mul_67, arg109_1);  mul_67 = arg109_1 = None
        add_51: "f32[1, 256, 88]" = torch.ops.aten.add.Tensor(mul_68, arg110_1);  mul_68 = arg110_1 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:166 in forward, code: qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, -1).permute(2, 0, 3, 4, 1)
        view_54: "f32[256, 88]" = torch.ops.aten.reshape.default(add_51, [256, 88]);  add_51 = None
        permute_50: "f32[88, 264]" = torch.ops.aten.permute.default(arg111_1, [1, 0]);  arg111_1 = None
        addmm_19: "f32[256, 264]" = torch.ops.aten.addmm.default(arg112_1, view_54, permute_50);  arg112_1 = view_54 = permute_50 = None
        view_55: "f32[1, 256, 264]" = torch.ops.aten.reshape.default(addmm_19, [1, 256, 264]);  addmm_19 = None
        view_56: "f32[1, 256, 3, 4, 22]" = torch.ops.aten.reshape.default(view_55, [1, 256, 3, 4, -1]);  view_55 = None
        permute_51: "f32[3, 1, 4, 22, 256]" = torch.ops.aten.permute.default(view_56, [2, 0, 3, 4, 1]);  view_56 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:167 in forward, code: q, k, v = qkv.unbind(0)
        unbind_1 = torch.ops.aten.unbind.int(permute_51);  permute_51 = None
        getitem_36: "f32[1, 4, 22, 256]" = unbind_1[0]
        getitem_37: "f32[1, 4, 22, 256]" = unbind_1[1]
        getitem_38: "f32[1, 4, 22, 256]" = unbind_1[2];  unbind_1 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:170 in forward, code: attn = (F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).transpose(-2, -1)) * self.temperature
        pow_6: "f32[1, 4, 22, 256]" = torch.ops.aten.pow.Tensor_Scalar(getitem_36, 2.0)
        sum_4: "f32[1, 4, 22, 1]" = torch.ops.aten.sum.dim_IntList(pow_6, [3], True);  pow_6 = None
        pow_7: "f32[1, 4, 22, 1]" = torch.ops.aten.pow.Tensor_Scalar(sum_4, 0.5);  sum_4 = None
        clamp_min_2: "f32[1, 4, 22, 1]" = torch.ops.aten.clamp_min.default(pow_7, 1e-12);  pow_7 = None
        expand_6: "f32[1, 4, 22, 256]" = torch.ops.aten.expand.default(clamp_min_2, [1, 4, 22, 256]);  clamp_min_2 = None
        div_9: "f32[1, 4, 22, 256]" = torch.ops.aten.div.Tensor(getitem_36, expand_6);  getitem_36 = expand_6 = None
        expand_8: "f32[1, 4, 22, 256]" = torch.ops.aten.expand.default(div_9, [1, 4, 22, 256]);  div_9 = None
        view_57: "f32[4, 22, 256]" = torch.ops.aten.reshape.default(expand_8, [4, 22, 256]);  expand_8 = None
        pow_8: "f32[1, 4, 22, 256]" = torch.ops.aten.pow.Tensor_Scalar(getitem_37, 2.0)
        sum_5: "f32[1, 4, 22, 1]" = torch.ops.aten.sum.dim_IntList(pow_8, [3], True);  pow_8 = None
        pow_9: "f32[1, 4, 22, 1]" = torch.ops.aten.pow.Tensor_Scalar(sum_5, 0.5);  sum_5 = None
        clamp_min_3: "f32[1, 4, 22, 1]" = torch.ops.aten.clamp_min.default(pow_9, 1e-12);  pow_9 = None
        expand_7: "f32[1, 4, 22, 256]" = torch.ops.aten.expand.default(clamp_min_3, [1, 4, 22, 256]);  clamp_min_3 = None
        div_10: "f32[1, 4, 22, 256]" = torch.ops.aten.div.Tensor(getitem_37, expand_7);  getitem_37 = expand_7 = None
        permute_52: "f32[1, 4, 256, 22]" = torch.ops.aten.permute.default(div_10, [0, 1, 3, 2]);  div_10 = None
        expand_9: "f32[1, 4, 256, 22]" = torch.ops.aten.expand.default(permute_52, [1, 4, 256, 22]);  permute_52 = None
        view_58: "f32[4, 256, 22]" = torch.ops.aten.reshape.default(expand_9, [4, 256, 22]);  expand_9 = None
        bmm_2: "f32[4, 22, 22]" = torch.ops.aten.bmm.default(view_57, view_58);  view_57 = view_58 = None
        view_59: "f32[1, 4, 22, 22]" = torch.ops.aten.reshape.default(bmm_2, [1, 4, 22, 22]);  bmm_2 = None

        # No stacktrace found for following nodes
        mul_tensor_5: "f32[1, 4, 22, 22]" = torch.ops.aten.mul.Tensor(view_59, arg113_1)
        eq_tensor_1: "b8[1, 4, 22, 22]" = torch.ops.aten.eq.Tensor(mul_tensor_5, mul_tensor_5)
        abs_default_1: "f32[1, 4, 22, 22]" = torch.ops.aten.abs.default(mul_tensor_5)
        ne_scalar_1: "b8[1, 4, 22, 22]" = torch.ops.aten.ne.Scalar(abs_default_1, inf);  abs_default_1 = None
        mul_tensor_9: "b8[1, 4, 22, 22]" = torch.ops.aten.mul.Tensor(eq_tensor_1, ne_scalar_1);  eq_tensor_1 = ne_scalar_1 = None
        logical_not_default_2: "b8[1, 4, 22, 22]" = torch.ops.aten.logical_not.default(mul_tensor_9);  mul_tensor_9 = None
        any_dims_1: "b8[1, 4, 22, 1]" = torch.ops.aten.any.dims(logical_not_default_2, [-1], True);  logical_not_default_2 = None
        logical_not_default_3: "b8[1, 4, 22, 1]" = torch.ops.aten.logical_not.default(any_dims_1);  any_dims_1 = None
        ge_scalar_1: "b8[4, 1, 1]" = torch.ops.aten.ge.Scalar(arg113_1, 0)
        scalar_tensor_default_1: "f32[]" = torch.ops.aten.scalar_tensor.default(1, dtype = torch.float32, device = device(type='cuda', index=0), pin_memory = False)
        neg_default_1: "f32[]" = torch.ops.aten.neg.default(scalar_tensor_default_1)
        where_self_2: "f32[4, 1, 1]" = torch.ops.aten.where.self(ge_scalar_1, scalar_tensor_default_1, neg_default_1);  ge_scalar_1 = scalar_tensor_default_1 = neg_default_1 = None
        mul_tensor_6: "f32[1, 4, 22, 22]" = torch.ops.aten.mul.Tensor(view_59, where_self_2);  view_59 = None
        amax_default_2: "f32[1, 4, 22, 1]" = torch.ops.aten.amax.default(mul_tensor_6, [-1], True)
        sub_tensor_2: "f32[1, 4, 22, 22]" = torch.ops.aten.sub.Tensor(mul_tensor_6, amax_default_2);  mul_tensor_6 = amax_default_2 = None
        mul_tensor_7: "f32[4, 1, 1]" = torch.ops.aten.mul.Tensor(where_self_2, arg113_1);  where_self_2 = arg113_1 = None
        mul_tensor_8: "f32[1, 4, 22, 22]" = torch.ops.aten.mul.Tensor(sub_tensor_2, mul_tensor_7);  sub_tensor_2 = mul_tensor_7 = None
        amax_default_3: "f32[1, 4, 22, 1]" = torch.ops.aten.amax.default(mul_tensor_5, [-1], True)
        sub_tensor_3: "f32[1, 4, 22, 22]" = torch.ops.aten.sub.Tensor(mul_tensor_5, amax_default_3);  mul_tensor_5 = amax_default_3 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:171 in forward, code: attn = attn.softmax(dim=-1)
        where_self_3: "f32[1, 4, 22, 22]" = torch.ops.aten.where.self(logical_not_default_3, mul_tensor_8, sub_tensor_3);  logical_not_default_3 = mul_tensor_8 = sub_tensor_3 = None
        exp_1: "f32[1, 4, 22, 22]" = torch.ops.aten.exp.default(where_self_3);  where_self_3 = None
        sum_6: "f32[1, 4, 22, 1]" = torch.ops.aten.sum.dim_IntList(exp_1, [-1], True)
        div_11: "f32[1, 4, 22, 22]" = torch.ops.aten.div.Tensor(exp_1, sum_6);  exp_1 = sum_6 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:173 in forward, code: x = (attn @ v)
        expand_10: "f32[1, 4, 22, 22]" = torch.ops.aten.expand.default(div_11, [1, 4, 22, 22]);  div_11 = None
        view_60: "f32[4, 22, 22]" = torch.ops.aten.reshape.default(expand_10, [4, 22, 22]);  expand_10 = None
        expand_11: "f32[1, 4, 22, 256]" = torch.ops.aten.expand.default(getitem_38, [1, 4, 22, 256]);  getitem_38 = None
        view_61: "f32[4, 22, 256]" = torch.ops.aten.reshape.default(expand_11, [4, 22, 256]);  expand_11 = None
        bmm_3: "f32[4, 22, 256]" = torch.ops.aten.bmm.default(view_60, view_61);  view_60 = view_61 = None
        view_62: "f32[1, 4, 22, 256]" = torch.ops.aten.reshape.default(bmm_3, [1, 4, 22, 256]);  bmm_3 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:175 in forward, code: x = x.permute(0, 3, 1, 2).reshape(B, N, C)
        permute_53: "f32[1, 256, 4, 22]" = torch.ops.aten.permute.default(view_62, [0, 3, 1, 2]);  view_62 = None
        view_63: "f32[1, 256, 88]" = torch.ops.aten.reshape.default(permute_53, [1, 256, 88]);  permute_53 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_64: "f32[256, 88]" = torch.ops.aten.reshape.default(view_63, [256, 88]);  view_63 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_54: "f32[88, 88]" = torch.ops.aten.permute.default(arg114_1, [1, 0]);  arg114_1 = None
        mm_1: "f32[256, 88]" = torch.ops.aten.mm.default(view_64, permute_54);  view_64 = permute_54 = None
        add_52: "f32[256, 88]" = torch.ops.aten.add.Tensor(mm_1, arg115_1);  mm_1 = arg115_1 = None
        view_65: "f32[1, 256, 88]" = torch.ops.aten.reshape.default(add_52, [1, 256, 88]);  add_52 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:261 in forward, code: x = x + self.drop_path(self.gamma_xca * self.xca(self.norm_xca(x)))
        mul_70: "f32[1, 256, 88]" = torch.ops.aten.mul.Tensor(arg108_1, view_65);  arg108_1 = view_65 = None
        add_53: "f32[1, 256, 88]" = torch.ops.aten.add.Tensor(permute_49, mul_70);  permute_49 = mul_70 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:262 in forward, code: x = x.reshape(B, H, W, C)
        view_66: "f32[1, 16, 16, 88]" = torch.ops.aten.reshape.default(add_53, [1, 16, 16, 88]);  add_53 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:265 in forward, code: x = self.norm(x)
        var_mean_14 = torch.ops.aten.var_mean.correction(view_66, [3], correction = 0, keepdim = True)
        getitem_39: "f32[1, 16, 16, 1]" = var_mean_14[0]
        getitem_40: "f32[1, 16, 16, 1]" = var_mean_14[1];  var_mean_14 = None
        sub_16: "f32[1, 16, 16, 88]" = torch.ops.aten.sub.Tensor(view_66, getitem_40);  view_66 = getitem_40 = None
        add_54: "f32[1, 16, 16, 1]" = torch.ops.aten.add.Tensor(getitem_39, 1e-06);  getitem_39 = None
        rsqrt_14: "f32[1, 16, 16, 1]" = torch.ops.aten.rsqrt.default(add_54);  add_54 = None
        mul_71: "f32[1, 16, 16, 88]" = torch.ops.aten.mul.Tensor(sub_16, rsqrt_14);  sub_16 = rsqrt_14 = None
        mul_72: "f32[1, 16, 16, 88]" = torch.ops.aten.mul.Tensor(mul_71, arg116_1);  mul_71 = arg116_1 = None
        add_55: "f32[1, 16, 16, 88]" = torch.ops.aten.add.Tensor(mul_72, arg117_1);  mul_72 = arg117_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        view_67: "f32[256, 88]" = torch.ops.aten.reshape.default(add_55, [256, 88]);  add_55 = None
        permute_55: "f32[88, 352]" = torch.ops.aten.permute.default(arg118_1, [1, 0]);  arg118_1 = None
        mm_default_5: "f32[256, 352]" = torch.ops.aten.mm.default(view_67, permute_55);  view_67 = permute_55 = None
        add_tensor_7: "f32[256, 352]" = torch.ops.aten.add.Tensor(arg119_1, mm_default_5);  arg119_1 = mm_default_5 = None
        view_68: "f32[1, 16, 16, 352]" = torch.ops.aten.reshape.default(add_tensor_7, [1, 16, 16, 352]);  add_tensor_7 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:49 in forward, code: x = self.act(x)
        mul_73: "f32[1, 16, 16, 352]" = torch.ops.aten.mul.Tensor(view_68, 0.5)
        mul_74: "f32[1, 16, 16, 352]" = torch.ops.aten.mul.Tensor(view_68, 0.7071067811865476);  view_68 = None
        erf_9: "f32[1, 16, 16, 352]" = torch.ops.aten.erf.default(mul_74);  mul_74 = None
        add_56: "f32[1, 16, 16, 352]" = torch.ops.aten.add.Tensor(erf_9, 1);  erf_9 = None
        mul_75: "f32[1, 16, 16, 352]" = torch.ops.aten.mul.Tensor(mul_73, add_56);  mul_73 = add_56 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        view_69: "f32[256, 352]" = torch.ops.aten.reshape.default(mul_75, [256, 352]);  mul_75 = None
        permute_56: "f32[352, 88]" = torch.ops.aten.permute.default(arg120_1, [1, 0]);  arg120_1 = None
        mm_default_4: "f32[256, 88]" = torch.ops.aten.mm.default(view_69, permute_56);  view_69 = permute_56 = None
        add_tensor_6: "f32[256, 88]" = torch.ops.aten.add.Tensor(arg121_1, mm_default_4);  arg121_1 = mm_default_4 = None
        view_70: "f32[1, 16, 16, 88]" = torch.ops.aten.reshape.default(add_tensor_6, [1, 16, 16, 88]);  add_tensor_6 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:268 in forward, code: x = self.gamma * x
        mul_76: "f32[1, 16, 16, 88]" = torch.ops.aten.mul.Tensor(arg122_1, view_70);  arg122_1 = view_70 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:269 in forward, code: x = x.permute(0, 3, 1, 2)  # (N, H, W, C) -> (N, C, H, W)
        permute_57: "f32[1, 88, 16, 16]" = torch.ops.aten.permute.default(mul_76, [0, 3, 1, 2]);  mul_76 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:271 in forward, code: x = shortcut + self.drop_path(x)
        add_57: "f32[1, 88, 16, 16]" = torch.ops.aten.add.Tensor(add_48, permute_57);  add_48 = permute_57 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:128 in forward, code: x = x.permute(0, 2, 3, 1)
        permute_58: "f32[1, 16, 16, 88]" = torch.ops.aten.permute.default(add_57, [0, 2, 3, 1]);  add_57 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:132 in forward, code: x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        var_mean_15 = torch.ops.aten.var_mean.correction(permute_58, [3], correction = 0, keepdim = True)
        getitem_41: "f32[1, 16, 16, 1]" = var_mean_15[0]
        getitem_42: "f32[1, 16, 16, 1]" = var_mean_15[1];  var_mean_15 = None
        sub_17: "f32[1, 16, 16, 88]" = torch.ops.aten.sub.Tensor(permute_58, getitem_42);  permute_58 = getitem_42 = None
        add_58: "f32[1, 16, 16, 1]" = torch.ops.aten.add.Tensor(getitem_41, 1e-06);  getitem_41 = None
        rsqrt_15: "f32[1, 16, 16, 1]" = torch.ops.aten.rsqrt.default(add_58);  add_58 = None
        mul_77: "f32[1, 16, 16, 88]" = torch.ops.aten.mul.Tensor(sub_17, rsqrt_15);  sub_17 = rsqrt_15 = None
        mul_78: "f32[1, 16, 16, 88]" = torch.ops.aten.mul.Tensor(mul_77, arg123_1);  mul_77 = arg123_1 = None
        add_59: "f32[1, 16, 16, 88]" = torch.ops.aten.add.Tensor(mul_78, arg124_1);  mul_78 = arg124_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:133 in forward, code: x = x.permute(0, 3, 1, 2)
        permute_59: "f32[1, 88, 16, 16]" = torch.ops.aten.permute.default(add_59, [0, 3, 1, 2]);  add_59 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:349 in forward, code: x = self.downsample(x)
        convolution_15: "f32[1, 168, 8, 8]" = torch.ops.aten.convolution.default(permute_59, arg125_1, arg126_1, [2, 2], [0, 0], [1, 1], False, [0, 0], 1);  permute_59 = arg125_1 = arg126_1 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:128 in forward, code: x = self.conv_dw(x)
        convolution_16: "f32[1, 168, 8, 8]" = torch.ops.aten.convolution.default(convolution_15, arg127_1, arg128_1, [1, 1], [4, 4], [1, 1], False, [0, 0], 168);  arg127_1 = arg128_1 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:132 in forward, code: x = x.permute(0, 2, 3, 1)  # (N, C, H, W) -> (N, H, W, C)
        permute_60: "f32[1, 8, 8, 168]" = torch.ops.aten.permute.default(convolution_16, [0, 2, 3, 1]);  convolution_16 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:133 in forward, code: x = self.norm(x)
        var_mean_16 = torch.ops.aten.var_mean.correction(permute_60, [3], correction = 0, keepdim = True)
        getitem_43: "f32[1, 8, 8, 1]" = var_mean_16[0]
        getitem_44: "f32[1, 8, 8, 1]" = var_mean_16[1];  var_mean_16 = None
        sub_18: "f32[1, 8, 8, 168]" = torch.ops.aten.sub.Tensor(permute_60, getitem_44);  permute_60 = getitem_44 = None
        add_60: "f32[1, 8, 8, 1]" = torch.ops.aten.add.Tensor(getitem_43, 1e-06);  getitem_43 = None
        rsqrt_16: "f32[1, 8, 8, 1]" = torch.ops.aten.rsqrt.default(add_60);  add_60 = None
        mul_79: "f32[1, 8, 8, 168]" = torch.ops.aten.mul.Tensor(sub_18, rsqrt_16);  sub_18 = rsqrt_16 = None
        mul_80: "f32[1, 8, 8, 168]" = torch.ops.aten.mul.Tensor(mul_79, arg129_1);  mul_79 = arg129_1 = None
        add_61: "f32[1, 8, 8, 168]" = torch.ops.aten.add.Tensor(mul_80, arg130_1);  mul_80 = arg130_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        view_71: "f32[64, 168]" = torch.ops.aten.reshape.default(add_61, [64, 168]);  add_61 = None
        permute_61: "f32[168, 672]" = torch.ops.aten.permute.default(arg131_1, [1, 0]);  arg131_1 = None
        mm_default_3: "f32[64, 672]" = torch.ops.aten.mm.default(view_71, permute_61);  view_71 = permute_61 = None
        add_tensor_5: "f32[64, 672]" = torch.ops.aten.add.Tensor(arg132_1, mm_default_3);  arg132_1 = mm_default_3 = None
        view_72: "f32[1, 8, 8, 672]" = torch.ops.aten.reshape.default(add_tensor_5, [1, 8, 8, 672]);  add_tensor_5 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:49 in forward, code: x = self.act(x)
        mul_81: "f32[1, 8, 8, 672]" = torch.ops.aten.mul.Tensor(view_72, 0.5)
        mul_82: "f32[1, 8, 8, 672]" = torch.ops.aten.mul.Tensor(view_72, 0.7071067811865476);  view_72 = None
        erf_10: "f32[1, 8, 8, 672]" = torch.ops.aten.erf.default(mul_82);  mul_82 = None
        add_62: "f32[1, 8, 8, 672]" = torch.ops.aten.add.Tensor(erf_10, 1);  erf_10 = None
        mul_83: "f32[1, 8, 8, 672]" = torch.ops.aten.mul.Tensor(mul_81, add_62);  mul_81 = add_62 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        view_73: "f32[64, 672]" = torch.ops.aten.reshape.default(mul_83, [64, 672]);  mul_83 = None
        permute_62: "f32[672, 168]" = torch.ops.aten.permute.default(arg133_1, [1, 0]);  arg133_1 = None
        mm_default_2: "f32[64, 168]" = torch.ops.aten.mm.default(view_73, permute_62);  view_73 = permute_62 = None
        add_tensor_4: "f32[64, 168]" = torch.ops.aten.add.Tensor(arg134_1, mm_default_2);  arg134_1 = mm_default_2 = None
        view_74: "f32[1, 8, 8, 168]" = torch.ops.aten.reshape.default(add_tensor_4, [1, 8, 8, 168]);  add_tensor_4 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:136 in forward, code: x = self.gamma * x
        mul_84: "f32[1, 8, 8, 168]" = torch.ops.aten.mul.Tensor(arg135_1, view_74);  arg135_1 = view_74 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:137 in forward, code: x = x.permute(0, 3, 1, 2)  # (N, H, W, C) -> (N, C, H, W)
        permute_63: "f32[1, 168, 8, 8]" = torch.ops.aten.permute.default(mul_84, [0, 3, 1, 2]);  mul_84 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:139 in forward, code: x = shortcut + self.drop_path(x)
        add_63: "f32[1, 168, 8, 8]" = torch.ops.aten.add.Tensor(convolution_15, permute_63);  convolution_15 = permute_63 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:244 in forward, code: spx = x.chunk(len(self.convs) + 1, dim=1)
        split_2 = torch.ops.aten.split.Tensor(add_63, 42, 1)
        getitem_45: "f32[1, 42, 8, 8]" = split_2[0]
        getitem_46: "f32[1, 42, 8, 8]" = split_2[1]
        getitem_47: "f32[1, 42, 8, 8]" = split_2[2]
        getitem_48: "f32[1, 42, 8, 8]" = split_2[3];  split_2 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:250 in forward, code: sp = conv(sp)
        convolution_17: "f32[1, 42, 8, 8]" = torch.ops.aten.convolution.default(getitem_45, arg136_1, arg137_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 42);  getitem_45 = arg136_1 = arg137_1 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:249 in forward, code: sp = sp + spx[i]
        add_64: "f32[1, 42, 8, 8]" = torch.ops.aten.add.Tensor(convolution_17, getitem_46);  getitem_46 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:250 in forward, code: sp = conv(sp)
        convolution_18: "f32[1, 42, 8, 8]" = torch.ops.aten.convolution.default(add_64, arg138_1, arg139_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 42);  add_64 = arg138_1 = arg139_1 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:249 in forward, code: sp = sp + spx[i]
        add_65: "f32[1, 42, 8, 8]" = torch.ops.aten.add.Tensor(convolution_18, getitem_47);  getitem_47 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:250 in forward, code: sp = conv(sp)
        convolution_19: "f32[1, 42, 8, 8]" = torch.ops.aten.convolution.default(add_65, arg140_1, arg141_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 42);  add_65 = arg140_1 = arg141_1 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:253 in forward, code: x = torch.cat(spo, 1)
        cat_5: "f32[1, 168, 8, 8]" = torch.ops.aten.cat.default([convolution_17, convolution_18, convolution_19, getitem_48], 1);  convolution_17 = convolution_18 = convolution_19 = getitem_48 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:257 in forward, code: x = x.reshape(B, C, H * W).permute(0, 2, 1)
        view_75: "f32[1, 168, 64]" = torch.ops.aten.reshape.default(cat_5, [1, 168, 64]);  cat_5 = None
        permute_64: "f32[1, 64, 168]" = torch.ops.aten.permute.default(view_75, [0, 2, 1]);  view_75 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:261 in forward, code: x = x + self.drop_path(self.gamma_xca * self.xca(self.norm_xca(x)))
        var_mean_17 = torch.ops.aten.var_mean.correction(permute_64, [2], correction = 0, keepdim = True)
        getitem_49: "f32[1, 64, 1]" = var_mean_17[0]
        getitem_50: "f32[1, 64, 1]" = var_mean_17[1];  var_mean_17 = None
        sub_19: "f32[1, 64, 168]" = torch.ops.aten.sub.Tensor(permute_64, getitem_50);  getitem_50 = None
        add_66: "f32[1, 64, 1]" = torch.ops.aten.add.Tensor(getitem_49, 1e-06);  getitem_49 = None
        rsqrt_17: "f32[1, 64, 1]" = torch.ops.aten.rsqrt.default(add_66);  add_66 = None
        mul_85: "f32[1, 64, 168]" = torch.ops.aten.mul.Tensor(sub_19, rsqrt_17);  sub_19 = rsqrt_17 = None
        mul_86: "f32[1, 64, 168]" = torch.ops.aten.mul.Tensor(mul_85, arg143_1);  mul_85 = arg143_1 = None
        add_67: "f32[1, 64, 168]" = torch.ops.aten.add.Tensor(mul_86, arg144_1);  mul_86 = arg144_1 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:166 in forward, code: qkv = self.qkv(x).reshape(B, N, 3, self.num_heads, -1).permute(2, 0, 3, 4, 1)
        view_76: "f32[64, 168]" = torch.ops.aten.reshape.default(add_67, [64, 168]);  add_67 = None
        permute_65: "f32[168, 504]" = torch.ops.aten.permute.default(arg145_1, [1, 0]);  arg145_1 = None
        addmm_24: "f32[64, 504]" = torch.ops.aten.addmm.default(arg146_1, view_76, permute_65);  arg146_1 = view_76 = permute_65 = None
        view_77: "f32[1, 64, 504]" = torch.ops.aten.reshape.default(addmm_24, [1, 64, 504]);  addmm_24 = None
        view_78: "f32[1, 64, 3, 4, 42]" = torch.ops.aten.reshape.default(view_77, [1, 64, 3, 4, -1]);  view_77 = None
        permute_66: "f32[3, 1, 4, 42, 64]" = torch.ops.aten.permute.default(view_78, [2, 0, 3, 4, 1]);  view_78 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:167 in forward, code: q, k, v = qkv.unbind(0)
        unbind_2 = torch.ops.aten.unbind.int(permute_66);  permute_66 = None
        getitem_51: "f32[1, 4, 42, 64]" = unbind_2[0]
        getitem_52: "f32[1, 4, 42, 64]" = unbind_2[1]
        getitem_53: "f32[1, 4, 42, 64]" = unbind_2[2];  unbind_2 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:170 in forward, code: attn = (F.normalize(q, dim=-1) @ F.normalize(k, dim=-1).transpose(-2, -1)) * self.temperature
        pow_10: "f32[1, 4, 42, 64]" = torch.ops.aten.pow.Tensor_Scalar(getitem_51, 2.0)
        sum_7: "f32[1, 4, 42, 1]" = torch.ops.aten.sum.dim_IntList(pow_10, [3], True);  pow_10 = None
        pow_11: "f32[1, 4, 42, 1]" = torch.ops.aten.pow.Tensor_Scalar(sum_7, 0.5);  sum_7 = None
        clamp_min_4: "f32[1, 4, 42, 1]" = torch.ops.aten.clamp_min.default(pow_11, 1e-12);  pow_11 = None
        expand_12: "f32[1, 4, 42, 64]" = torch.ops.aten.expand.default(clamp_min_4, [1, 4, 42, 64]);  clamp_min_4 = None
        div_12: "f32[1, 4, 42, 64]" = torch.ops.aten.div.Tensor(getitem_51, expand_12);  getitem_51 = expand_12 = None
        expand_14: "f32[1, 4, 42, 64]" = torch.ops.aten.expand.default(div_12, [1, 4, 42, 64]);  div_12 = None
        view_79: "f32[4, 42, 64]" = torch.ops.aten.reshape.default(expand_14, [4, 42, 64]);  expand_14 = None
        pow_12: "f32[1, 4, 42, 64]" = torch.ops.aten.pow.Tensor_Scalar(getitem_52, 2.0)
        sum_8: "f32[1, 4, 42, 1]" = torch.ops.aten.sum.dim_IntList(pow_12, [3], True);  pow_12 = None
        pow_13: "f32[1, 4, 42, 1]" = torch.ops.aten.pow.Tensor_Scalar(sum_8, 0.5);  sum_8 = None
        clamp_min_5: "f32[1, 4, 42, 1]" = torch.ops.aten.clamp_min.default(pow_13, 1e-12);  pow_13 = None
        expand_13: "f32[1, 4, 42, 64]" = torch.ops.aten.expand.default(clamp_min_5, [1, 4, 42, 64]);  clamp_min_5 = None
        div_13: "f32[1, 4, 42, 64]" = torch.ops.aten.div.Tensor(getitem_52, expand_13);  getitem_52 = expand_13 = None
        permute_67: "f32[1, 4, 64, 42]" = torch.ops.aten.permute.default(div_13, [0, 1, 3, 2]);  div_13 = None
        expand_15: "f32[1, 4, 64, 42]" = torch.ops.aten.expand.default(permute_67, [1, 4, 64, 42]);  permute_67 = None
        view_80: "f32[4, 64, 42]" = torch.ops.aten.reshape.default(expand_15, [4, 64, 42]);  expand_15 = None
        bmm_4: "f32[4, 42, 42]" = torch.ops.aten.bmm.default(view_79, view_80);  view_79 = view_80 = None
        view_81: "f32[1, 4, 42, 42]" = torch.ops.aten.reshape.default(bmm_4, [1, 4, 42, 42]);  bmm_4 = None

        # No stacktrace found for following nodes
        mul_tensor: "f32[1, 4, 42, 42]" = torch.ops.aten.mul.Tensor(view_81, arg147_1)
        eq_tensor: "b8[1, 4, 42, 42]" = torch.ops.aten.eq.Tensor(mul_tensor, mul_tensor)
        abs_default: "f32[1, 4, 42, 42]" = torch.ops.aten.abs.default(mul_tensor)
        ne_scalar: "b8[1, 4, 42, 42]" = torch.ops.aten.ne.Scalar(abs_default, inf);  abs_default = None
        mul_tensor_4: "b8[1, 4, 42, 42]" = torch.ops.aten.mul.Tensor(eq_tensor, ne_scalar);  eq_tensor = ne_scalar = None
        logical_not_default: "b8[1, 4, 42, 42]" = torch.ops.aten.logical_not.default(mul_tensor_4);  mul_tensor_4 = None
        any_dims: "b8[1, 4, 42, 1]" = torch.ops.aten.any.dims(logical_not_default, [-1], True);  logical_not_default = None
        logical_not_default_1: "b8[1, 4, 42, 1]" = torch.ops.aten.logical_not.default(any_dims);  any_dims = None
        ge_scalar: "b8[4, 1, 1]" = torch.ops.aten.ge.Scalar(arg147_1, 0)
        scalar_tensor_default: "f32[]" = torch.ops.aten.scalar_tensor.default(1, dtype = torch.float32, device = device(type='cuda', index=0), pin_memory = False)
        neg_default: "f32[]" = torch.ops.aten.neg.default(scalar_tensor_default)
        where_self: "f32[4, 1, 1]" = torch.ops.aten.where.self(ge_scalar, scalar_tensor_default, neg_default);  ge_scalar = scalar_tensor_default = neg_default = None
        mul_tensor_1: "f32[1, 4, 42, 42]" = torch.ops.aten.mul.Tensor(view_81, where_self);  view_81 = None
        amax_default: "f32[1, 4, 42, 1]" = torch.ops.aten.amax.default(mul_tensor_1, [-1], True)
        sub_tensor: "f32[1, 4, 42, 42]" = torch.ops.aten.sub.Tensor(mul_tensor_1, amax_default);  mul_tensor_1 = amax_default = None
        mul_tensor_2: "f32[4, 1, 1]" = torch.ops.aten.mul.Tensor(where_self, arg147_1);  where_self = arg147_1 = None
        mul_tensor_3: "f32[1, 4, 42, 42]" = torch.ops.aten.mul.Tensor(sub_tensor, mul_tensor_2);  sub_tensor = mul_tensor_2 = None
        amax_default_1: "f32[1, 4, 42, 1]" = torch.ops.aten.amax.default(mul_tensor, [-1], True)
        sub_tensor_1: "f32[1, 4, 42, 42]" = torch.ops.aten.sub.Tensor(mul_tensor, amax_default_1);  mul_tensor = amax_default_1 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:171 in forward, code: attn = attn.softmax(dim=-1)
        where_self_1: "f32[1, 4, 42, 42]" = torch.ops.aten.where.self(logical_not_default_1, mul_tensor_3, sub_tensor_1);  logical_not_default_1 = mul_tensor_3 = sub_tensor_1 = None
        exp_2: "f32[1, 4, 42, 42]" = torch.ops.aten.exp.default(where_self_1);  where_self_1 = None
        sum_9: "f32[1, 4, 42, 1]" = torch.ops.aten.sum.dim_IntList(exp_2, [-1], True)
        div_14: "f32[1, 4, 42, 42]" = torch.ops.aten.div.Tensor(exp_2, sum_9);  exp_2 = sum_9 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:173 in forward, code: x = (attn @ v)
        expand_16: "f32[1, 4, 42, 42]" = torch.ops.aten.expand.default(div_14, [1, 4, 42, 42]);  div_14 = None
        view_82: "f32[4, 42, 42]" = torch.ops.aten.reshape.default(expand_16, [4, 42, 42]);  expand_16 = None
        expand_17: "f32[1, 4, 42, 64]" = torch.ops.aten.expand.default(getitem_53, [1, 4, 42, 64]);  getitem_53 = None
        view_83: "f32[4, 42, 64]" = torch.ops.aten.reshape.default(expand_17, [4, 42, 64]);  expand_17 = None
        bmm_5: "f32[4, 42, 64]" = torch.ops.aten.bmm.default(view_82, view_83);  view_82 = view_83 = None
        view_84: "f32[1, 4, 42, 64]" = torch.ops.aten.reshape.default(bmm_5, [1, 4, 42, 64]);  bmm_5 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:175 in forward, code: x = x.permute(0, 3, 1, 2).reshape(B, N, C)
        permute_68: "f32[1, 64, 4, 42]" = torch.ops.aten.permute.default(view_84, [0, 3, 1, 2]);  view_84 = None
        view_85: "f32[1, 64, 168]" = torch.ops.aten.reshape.default(permute_68, [1, 64, 168]);  permute_68 = None

        # File: /workspace/outputs/survey/code/models.py:78 in separate, code: flat=x.reshape(-1,x.shape[-1])
        view_86: "f32[64, 168]" = torch.ops.aten.reshape.default(view_85, [64, 168]);  view_85 = None

        # File: /workspace/outputs/survey/code/models.py:79 in separate, code: return (flat@self.weight.T+self.bias).reshape(*x.shape[:-1],self.weight.shape[0])
        permute_69: "f32[168, 168]" = torch.ops.aten.permute.default(arg148_1, [1, 0]);  arg148_1 = None
        mm_2: "f32[64, 168]" = torch.ops.aten.mm.default(view_86, permute_69);  view_86 = permute_69 = None
        add_68: "f32[64, 168]" = torch.ops.aten.add.Tensor(mm_2, arg149_1);  mm_2 = arg149_1 = None
        view_87: "f32[1, 64, 168]" = torch.ops.aten.reshape.default(add_68, [1, 64, 168]);  add_68 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:261 in forward, code: x = x + self.drop_path(self.gamma_xca * self.xca(self.norm_xca(x)))
        mul_88: "f32[1, 64, 168]" = torch.ops.aten.mul.Tensor(arg142_1, view_87);  arg142_1 = view_87 = None
        add_69: "f32[1, 64, 168]" = torch.ops.aten.add.Tensor(permute_64, mul_88);  permute_64 = mul_88 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:262 in forward, code: x = x.reshape(B, H, W, C)
        view_88: "f32[1, 8, 8, 168]" = torch.ops.aten.reshape.default(add_69, [1, 8, 8, 168]);  add_69 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:265 in forward, code: x = self.norm(x)
        var_mean_18 = torch.ops.aten.var_mean.correction(view_88, [3], correction = 0, keepdim = True)
        getitem_54: "f32[1, 8, 8, 1]" = var_mean_18[0]
        getitem_55: "f32[1, 8, 8, 1]" = var_mean_18[1];  var_mean_18 = None
        sub_21: "f32[1, 8, 8, 168]" = torch.ops.aten.sub.Tensor(view_88, getitem_55);  view_88 = getitem_55 = None
        add_70: "f32[1, 8, 8, 1]" = torch.ops.aten.add.Tensor(getitem_54, 1e-06);  getitem_54 = None
        rsqrt_18: "f32[1, 8, 8, 1]" = torch.ops.aten.rsqrt.default(add_70);  add_70 = None
        mul_89: "f32[1, 8, 8, 168]" = torch.ops.aten.mul.Tensor(sub_21, rsqrt_18);  sub_21 = rsqrt_18 = None
        mul_90: "f32[1, 8, 8, 168]" = torch.ops.aten.mul.Tensor(mul_89, arg150_1);  mul_89 = arg150_1 = None
        add_71: "f32[1, 8, 8, 168]" = torch.ops.aten.add.Tensor(mul_90, arg151_1);  mul_90 = arg151_1 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:48 in forward, code: x = self.fc1(x)
        view_89: "f32[64, 168]" = torch.ops.aten.reshape.default(add_71, [64, 168]);  add_71 = None
        permute_70: "f32[168, 672]" = torch.ops.aten.permute.default(arg152_1, [1, 0]);  arg152_1 = None
        mm_default_1: "f32[64, 672]" = torch.ops.aten.mm.default(view_89, permute_70);  view_89 = permute_70 = None
        add_tensor_3: "f32[64, 672]" = torch.ops.aten.add.Tensor(arg153_1, mm_default_1);  arg153_1 = mm_default_1 = None
        view_90: "f32[1, 8, 8, 672]" = torch.ops.aten.reshape.default(add_tensor_3, [1, 8, 8, 672]);  add_tensor_3 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:49 in forward, code: x = self.act(x)
        mul_91: "f32[1, 8, 8, 672]" = torch.ops.aten.mul.Tensor(view_90, 0.5)
        mul_92: "f32[1, 8, 8, 672]" = torch.ops.aten.mul.Tensor(view_90, 0.7071067811865476);  view_90 = None
        erf_11: "f32[1, 8, 8, 672]" = torch.ops.aten.erf.default(mul_92);  mul_92 = None
        add_72: "f32[1, 8, 8, 672]" = torch.ops.aten.add.Tensor(erf_11, 1);  erf_11 = None
        mul_93: "f32[1, 8, 8, 672]" = torch.ops.aten.mul.Tensor(mul_91, add_72);  mul_91 = add_72 = None

        # File: /workspace/work/survey/deps/timm/layers/mlp.py:52 in forward, code: x = self.fc2(x)
        view_91: "f32[64, 672]" = torch.ops.aten.reshape.default(mul_93, [64, 672]);  mul_93 = None
        permute_71: "f32[672, 168]" = torch.ops.aten.permute.default(arg154_1, [1, 0]);  arg154_1 = None
        mm_default: "f32[64, 168]" = torch.ops.aten.mm.default(view_91, permute_71);  view_91 = permute_71 = None
        add_tensor_2: "f32[64, 168]" = torch.ops.aten.add.Tensor(arg155_1, mm_default);  arg155_1 = mm_default = None
        view_92: "f32[1, 8, 8, 168]" = torch.ops.aten.reshape.default(add_tensor_2, [1, 8, 8, 168]);  add_tensor_2 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:268 in forward, code: x = self.gamma * x
        mul_94: "f32[1, 8, 8, 168]" = torch.ops.aten.mul.Tensor(arg156_1, view_92);  arg156_1 = view_92 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:269 in forward, code: x = x.permute(0, 3, 1, 2)  # (N, H, W, C) -> (N, C, H, W)
        permute_72: "f32[1, 168, 8, 8]" = torch.ops.aten.permute.default(mul_94, [0, 3, 1, 2]);  mul_94 = None

        # File: /workspace/work/survey/deps/timm/models/edgenext.py:271 in forward, code: x = shortcut + self.drop_path(x)
        add_73: "f32[1, 168, 8, 8]" = torch.ops.aten.add.Tensor(add_63, permute_72);  add_63 = permute_72 = None

        # File: /workspace/work/survey/deps/timm/layers/adaptive_avgmax_pool.py:172 in forward, code: x = self.pool(x)
        mean: "f32[1, 168, 1, 1]" = torch.ops.aten.mean.dim(add_73, [-1, -2], True);  add_73 = None
        as_strided: "f32[1, 168, 1, 1]" = torch.ops.aten.as_strided.default(mean, [1, 168, 1, 1], [168, 1, 168, 168]);  mean = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:128 in forward, code: x = x.permute(0, 2, 3, 1)
        permute_73: "f32[1, 1, 1, 168]" = torch.ops.aten.permute.default(as_strided, [0, 2, 3, 1]);  as_strided = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:132 in forward, code: x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        var_mean_19 = torch.ops.aten.var_mean.correction(permute_73, [3], correction = 0, keepdim = True)
        getitem_56: "f32[1, 1, 1, 1]" = var_mean_19[0]
        getitem_57: "f32[1, 1, 1, 1]" = var_mean_19[1];  var_mean_19 = None
        sub_22: "f32[1, 1, 1, 168]" = torch.ops.aten.sub.Tensor(permute_73, getitem_57);  permute_73 = getitem_57 = None
        add_74: "f32[1, 1, 1, 1]" = torch.ops.aten.add.Tensor(getitem_56, 1e-06);  getitem_56 = None
        rsqrt_19: "f32[1, 1, 1, 1]" = torch.ops.aten.rsqrt.default(add_74);  add_74 = None
        mul_95: "f32[1, 1, 1, 168]" = torch.ops.aten.mul.Tensor(sub_22, rsqrt_19);  sub_22 = rsqrt_19 = None
        mul_96: "f32[1, 1, 1, 168]" = torch.ops.aten.mul.Tensor(mul_95, arg157_1);  mul_95 = arg157_1 = None
        add_75: "f32[1, 1, 1, 168]" = torch.ops.aten.add.Tensor(mul_96, arg158_1);  mul_96 = arg158_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:133 in forward, code: x = x.permute(0, 3, 1, 2)
        permute_74: "f32[1, 168, 1, 1]" = torch.ops.aten.permute.default(add_75, [0, 3, 1, 2]);  add_75 = None

        # File: /workspace/work/survey/deps/timm/layers/classifier.py:269 in forward, code: x = self.flatten(x)
        view_93: "f32[1, 168]" = torch.ops.aten.reshape.default(permute_74, [1, 168]);  permute_74 = None

        # File: /workspace/work/survey/deps/timm/layers/classifier.py:274 in forward, code: x = self.fc(x)
        permute_75: "f32[168, 1000]" = torch.ops.aten.permute.default(arg159_1, [1, 0]);  arg159_1 = None
        addmm_27: "f32[1, 1000]" = torch.ops.aten.addmm.default(arg160_1, view_93, permute_75);  arg160_1 = view_93 = permute_75 = None
        return (addmm_27,)
