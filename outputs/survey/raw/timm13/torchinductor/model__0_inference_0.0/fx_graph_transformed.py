class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[32, 3, 7, 7]", arg1_1: "f32[32]", arg2_1: "f32[1, 3, 224, 224]", arg3_1: "f32[32]", arg4_1: "f32[32]", arg5_1: "f32[32]", arg6_1: "f32[32]", arg7_1: "f32[32, 32]", arg8_1: "f32[32]", arg9_1: "f32[32, 32, 8, 8]", arg10_1: "f32[32]", arg11_1: "f32[32]", arg12_1: "f32[32]", arg13_1: "f32[64, 32]", arg14_1: "f32[64]", arg15_1: "f32[32, 32]", arg16_1: "f32[32]", arg17_1: "f32[32]", arg18_1: "f32[32]", arg19_1: "f32[256, 32]", arg20_1: "f32[256]", arg21_1: "f32[256, 1, 3, 3]", arg22_1: "f32[256]", arg23_1: "f32[32, 256]", arg24_1: "f32[32]", arg25_1: "f32[32]", arg26_1: "f32[32]", arg27_1: "f32[32, 32]", arg28_1: "f32[32]", arg29_1: "f32[32, 32, 8, 8]", arg30_1: "f32[32]", arg31_1: "f32[32]", arg32_1: "f32[32]", arg33_1: "f32[64, 32]", arg34_1: "f32[64]", arg35_1: "f32[32, 32]", arg36_1: "f32[32]", arg37_1: "f32[32]", arg38_1: "f32[32]", arg39_1: "f32[256, 32]", arg40_1: "f32[256]", arg41_1: "f32[256, 1, 3, 3]", arg42_1: "f32[256]", arg43_1: "f32[32, 256]", arg44_1: "f32[32]", arg45_1: "f32[32]", arg46_1: "f32[32]", arg47_1: "f32[64, 32, 3, 3]", arg48_1: "f32[64]", arg49_1: "f32[64]", arg50_1: "f32[64]", arg51_1: "f32[64]", arg52_1: "f32[64]", arg53_1: "f32[64, 64]", arg54_1: "f32[64]", arg55_1: "f32[64, 64, 4, 4]", arg56_1: "f32[64]", arg57_1: "f32[64]", arg58_1: "f32[64]", arg59_1: "f32[128, 64]", arg60_1: "f32[128]", arg61_1: "f32[64, 64]", arg62_1: "f32[64]", arg63_1: "f32[64]", arg64_1: "f32[64]", arg65_1: "f32[512, 64]", arg66_1: "f32[512]", arg67_1: "f32[512, 1, 3, 3]", arg68_1: "f32[512]", arg69_1: "f32[64, 512]", arg70_1: "f32[64]", arg71_1: "f32[64]", arg72_1: "f32[64]", arg73_1: "f32[64, 64]", arg74_1: "f32[64]", arg75_1: "f32[64, 64, 4, 4]", arg76_1: "f32[64]", arg77_1: "f32[64]", arg78_1: "f32[64]", arg79_1: "f32[128, 64]", arg80_1: "f32[128]", arg81_1: "f32[64, 64]", arg82_1: "f32[64]", arg83_1: "f32[64]", arg84_1: "f32[64]", arg85_1: "f32[512, 64]", arg86_1: "f32[512]", arg87_1: "f32[512, 1, 3, 3]", arg88_1: "f32[512]", arg89_1: "f32[64, 512]", arg90_1: "f32[64]", arg91_1: "f32[64]", arg92_1: "f32[64]", arg93_1: "f32[160, 64, 3, 3]", arg94_1: "f32[160]", arg95_1: "f32[160]", arg96_1: "f32[160]", arg97_1: "f32[160]", arg98_1: "f32[160]", arg99_1: "f32[160, 160]", arg100_1: "f32[160]", arg101_1: "f32[160, 160, 2, 2]", arg102_1: "f32[160]", arg103_1: "f32[160]", arg104_1: "f32[160]", arg105_1: "f32[320, 160]", arg106_1: "f32[320]", arg107_1: "f32[160, 160]", arg108_1: "f32[160]", arg109_1: "f32[160]", arg110_1: "f32[160]", arg111_1: "f32[640, 160]", arg112_1: "f32[640]", arg113_1: "f32[640, 1, 3, 3]", arg114_1: "f32[640]", arg115_1: "f32[160, 640]", arg116_1: "f32[160]", arg117_1: "f32[160]", arg118_1: "f32[160]", arg119_1: "f32[160, 160]", arg120_1: "f32[160]", arg121_1: "f32[160, 160, 2, 2]", arg122_1: "f32[160]", arg123_1: "f32[160]", arg124_1: "f32[160]", arg125_1: "f32[320, 160]", arg126_1: "f32[320]", arg127_1: "f32[160, 160]", arg128_1: "f32[160]", arg129_1: "f32[160]", arg130_1: "f32[160]", arg131_1: "f32[640, 160]", arg132_1: "f32[640]", arg133_1: "f32[640, 1, 3, 3]", arg134_1: "f32[640]", arg135_1: "f32[160, 640]", arg136_1: "f32[160]", arg137_1: "f32[160]", arg138_1: "f32[160]", arg139_1: "f32[256, 160, 3, 3]", arg140_1: "f32[256]", arg141_1: "f32[256]", arg142_1: "f32[256]", arg143_1: "f32[256]", arg144_1: "f32[256]", arg145_1: "f32[256, 256]", arg146_1: "f32[256]", arg147_1: "f32[512, 256]", arg148_1: "f32[512]", arg149_1: "f32[256, 256]", arg150_1: "f32[256]", arg151_1: "f32[256]", arg152_1: "f32[256]", arg153_1: "f32[1024, 256]", arg154_1: "f32[1024]", arg155_1: "f32[1024, 1, 3, 3]", arg156_1: "f32[1024]", arg157_1: "f32[256, 1024]", arg158_1: "f32[256]", arg159_1: "f32[256]", arg160_1: "f32[256]", arg161_1: "f32[256, 256]", arg162_1: "f32[256]", arg163_1: "f32[512, 256]", arg164_1: "f32[512]", arg165_1: "f32[256, 256]", arg166_1: "f32[256]", arg167_1: "f32[256]", arg168_1: "f32[256]", arg169_1: "f32[1024, 256]", arg170_1: "f32[1024]", arg171_1: "f32[1024, 1, 3, 3]", arg172_1: "f32[1024]", arg173_1: "f32[256, 1024]", arg174_1: "f32[256]", arg175_1: "f32[256]", arg176_1: "f32[256]", arg177_1: "f32[1000, 256]", arg178_1: "f32[1000]"):
        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:231 in forward, code: x = self.proj(x)
        convolution: "f32[1, 32, 56, 56]" = torch.ops.aten.convolution.default(arg2_1, arg0_1, arg1_1, [4, 4], [3, 3], [1, 1], False, [0, 0], 1);  arg2_1 = arg0_1 = arg1_1 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:232 in forward, code: x = x.permute(0, 2, 3, 1)
        permute: "f32[1, 56, 56, 32]" = torch.ops.aten.permute.default(convolution, [0, 2, 3, 1]);  convolution = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:233 in forward, code: x = self.norm(x)
        clone: "f32[1, 56, 56, 32]" = torch.ops.aten.clone.default(permute, memory_format = torch.contiguous_format);  permute = None
        var_mean = torch.ops.aten.var_mean.correction(clone, [3], correction = 0, keepdim = True)
        getitem: "f32[1, 56, 56, 1]" = var_mean[0]
        getitem_1: "f32[1, 56, 56, 1]" = var_mean[1];  var_mean = None
        sub: "f32[1, 56, 56, 32]" = torch.ops.aten.sub.Tensor(clone, getitem_1);  clone = getitem_1 = None
        add: "f32[1, 56, 56, 1]" = torch.ops.aten.add.Tensor(getitem, 1e-05);  getitem = None
        rsqrt: "f32[1, 56, 56, 1]" = torch.ops.aten.rsqrt.default(add);  add = None
        mul: "f32[1, 56, 56, 32]" = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = rsqrt = None
        mul_1: "f32[1, 56, 56, 32]" = torch.ops.aten.mul.Tensor(mul, arg3_1);  mul = arg3_1 = None
        add_1: "f32[1, 56, 56, 32]" = torch.ops.aten.add.Tensor(mul_1, arg4_1);  mul_1 = arg4_1 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:295 in forward, code: x = x.reshape(B, -1, C)
        view: "f32[1, 3136, 32]" = torch.ops.aten.reshape.default(add_1, [1, -1, 32]);  add_1 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:89 in forward, code: x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        var_mean_1 = torch.ops.aten.var_mean.correction(view, [2], correction = 0, keepdim = True)
        getitem_2: "f32[1, 3136, 1]" = var_mean_1[0]
        getitem_3: "f32[1, 3136, 1]" = var_mean_1[1];  var_mean_1 = None
        sub_1: "f32[1, 3136, 32]" = torch.ops.aten.sub.Tensor(view, getitem_3);  getitem_3 = None
        add_2: "f32[1, 3136, 1]" = torch.ops.aten.add.Tensor(getitem_2, 1e-06);  getitem_2 = None
        rsqrt_1: "f32[1, 3136, 1]" = torch.ops.aten.rsqrt.default(add_2);  add_2 = None
        mul_2: "f32[1, 3136, 32]" = torch.ops.aten.mul.Tensor(sub_1, rsqrt_1);  sub_1 = rsqrt_1 = None
        mul_3: "f32[1, 3136, 32]" = torch.ops.aten.mul.Tensor(mul_2, arg5_1);  mul_2 = arg5_1 = None
        add_3: "f32[1, 3136, 32]" = torch.ops.aten.add.Tensor(mul_3, arg6_1);  mul_3 = arg6_1 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:134 in forward, code: x = x.permute(0, 2, 1).reshape(B, C, H, W)
        permute_3: "f32[1, 32, 3136]" = torch.ops.aten.permute.default(add_3, [0, 2, 1])
        view_4: "f32[1, 32, 56, 56]" = torch.ops.aten.reshape.default(permute_3, [1, 32, 56, 56]);  permute_3 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:135 in forward, code: x = self.sr(x).reshape(B, C, -1).permute(0, 2, 1)
        convolution_1: "f32[1, 32, 7, 7]" = torch.ops.aten.convolution.default(view_4, arg9_1, arg10_1, [8, 8], [0, 0], [1, 1], False, [0, 0], 1);  view_4 = arg9_1 = arg10_1 = None
        view_5: "f32[1, 32, 49]" = torch.ops.aten.reshape.default(convolution_1, [1, 32, 49]);  convolution_1 = None
        permute_4: "f32[1, 49, 32]" = torch.ops.aten.permute.default(view_5, [0, 2, 1]);  view_5 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:136 in forward, code: x = self.norm(x)
        var_mean_2 = torch.ops.aten.var_mean.correction(permute_4, [2], correction = 0, keepdim = True)
        getitem_4: "f32[1, 49, 1]" = var_mean_2[0]
        getitem_5: "f32[1, 49, 1]" = var_mean_2[1];  var_mean_2 = None
        sub_2: "f32[1, 49, 32]" = torch.ops.aten.sub.Tensor(permute_4, getitem_5);  permute_4 = getitem_5 = None
        add_4: "f32[1, 49, 1]" = torch.ops.aten.add.Tensor(getitem_4, 1e-05);  getitem_4 = None
        rsqrt_2: "f32[1, 49, 1]" = torch.ops.aten.rsqrt.default(add_4);  add_4 = None
        mul_4: "f32[1, 49, 32]" = torch.ops.aten.mul.Tensor(sub_2, rsqrt_2);  sub_2 = rsqrt_2 = None
        mul_5: "f32[1, 49, 32]" = torch.ops.aten.mul.Tensor(mul_4, arg11_1);  mul_4 = arg11_1 = None
        add_5: "f32[1, 49, 32]" = torch.ops.aten.add.Tensor(mul_5, arg12_1);  mul_5 = arg12_1 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:137 in forward, code: kv = self.kv(x).reshape(B, -1, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        view_6: "f32[49, 32]" = torch.ops.aten.reshape.default(add_5, [49, 32]);  add_5 = None
        permute_5: "f32[32, 64]" = torch.ops.aten.permute.default(arg13_1, [1, 0]);  arg13_1 = None
        addmm_1: "f32[49, 64]" = torch.ops.aten.addmm.default(arg14_1, view_6, permute_5);  arg14_1 = view_6 = permute_5 = None
        view_7: "f32[1, 49, 64]" = torch.ops.aten.reshape.default(addmm_1, [1, 49, 64]);  addmm_1 = None
        view_8: "f32[1, 49, 2, 1, 32]" = torch.ops.aten.reshape.default(view_7, [1, -1, 2, 1, 32]);  view_7 = None
        permute_6: "f32[2, 1, 1, 49, 32]" = torch.ops.aten.permute.default(view_8, [2, 0, 3, 1, 4]);  view_8 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:140 in forward, code: k, v = kv.unbind(0)
        unbind = torch.ops.aten.unbind.int(permute_6);  permute_6 = None
        getitem_6: "f32[1, 1, 49, 32]" = unbind[0]
        getitem_7: "f32[1, 1, 49, 32]" = unbind[1];  unbind = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:124 in forward, code: q = self.q(x).reshape(B, N, self.num_heads, -1).permute(0, 2, 1, 3)
        view_1: "f32[3136, 32]" = torch.ops.aten.reshape.default(add_3, [3136, 32]);  add_3 = None
        permute_1: "f32[32, 32]" = torch.ops.aten.permute.default(arg7_1, [1, 0]);  arg7_1 = None
        addmm: "f32[3136, 32]" = torch.ops.aten.addmm.default(arg8_1, view_1, permute_1);  arg8_1 = view_1 = permute_1 = None
        view_2: "f32[1, 3136, 32]" = torch.ops.aten.reshape.default(addmm, [1, 3136, 32]);  addmm = None
        view_3: "f32[1, 3136, 1, 32]" = torch.ops.aten.reshape.default(view_2, [1, 3136, 1, -1]);  view_2 = None
        permute_2: "f32[1, 1, 3136, 32]" = torch.ops.aten.permute.default(view_3, [0, 2, 1, 3]);  view_3 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:143 in forward, code: x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop.p if self.training else 0.)
        _scaled_dot_product_efficient_attention = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_2, getitem_6, getitem_7, None, False);  permute_2 = getitem_6 = getitem_7 = None
        getitem_8: "f32[1, 1, 3136, 32]" = _scaled_dot_product_efficient_attention[0];  _scaled_dot_product_efficient_attention = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:151 in forward, code: x = x.transpose(1, 2).reshape(B, N, C)
        permute_7: "f32[1, 3136, 1, 32]" = torch.ops.aten.permute.default(getitem_8, [0, 2, 1, 3]);  getitem_8 = None
        view_9: "f32[1, 3136, 32]" = torch.ops.aten.reshape.default(permute_7, [1, 3136, 32]);  permute_7 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:152 in forward, code: x = self.proj(x)
        view_10: "f32[3136, 32]" = torch.ops.aten.reshape.default(view_9, [3136, 32]);  view_9 = None
        permute_8: "f32[32, 32]" = torch.ops.aten.permute.default(arg15_1, [1, 0]);  arg15_1 = None
        mm_default_15: "f32[3136, 32]" = torch.ops.aten.mm.default(view_10, permute_8);  view_10 = permute_8 = None
        add_tensor_15: "f32[3136, 32]" = torch.ops.aten.add.Tensor(arg16_1, mm_default_15);  arg16_1 = mm_default_15 = None
        view_11: "f32[1, 3136, 32]" = torch.ops.aten.reshape.default(add_tensor_15, [1, 3136, 32]);  add_tensor_15 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:202 in forward, code: x = x + self.drop_path1(self.attn(self.norm1(x), feat_size))
        add_6: "f32[1, 3136, 32]" = torch.ops.aten.add.Tensor(view, view_11);  view = view_11 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:89 in forward, code: x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        var_mean_3 = torch.ops.aten.var_mean.correction(add_6, [2], correction = 0, keepdim = True)
        getitem_12: "f32[1, 3136, 1]" = var_mean_3[0]
        getitem_13: "f32[1, 3136, 1]" = var_mean_3[1];  var_mean_3 = None
        sub_3: "f32[1, 3136, 32]" = torch.ops.aten.sub.Tensor(add_6, getitem_13);  getitem_13 = None
        add_7: "f32[1, 3136, 1]" = torch.ops.aten.add.Tensor(getitem_12, 1e-06);  getitem_12 = None
        rsqrt_3: "f32[1, 3136, 1]" = torch.ops.aten.rsqrt.default(add_7);  add_7 = None
        mul_6: "f32[1, 3136, 32]" = torch.ops.aten.mul.Tensor(sub_3, rsqrt_3);  sub_3 = rsqrt_3 = None
        mul_7: "f32[1, 3136, 32]" = torch.ops.aten.mul.Tensor(mul_6, arg17_1);  mul_6 = arg17_1 = None
        add_8: "f32[1, 3136, 32]" = torch.ops.aten.add.Tensor(mul_7, arg18_1);  mul_7 = arg18_1 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:62 in forward, code: x = self.fc1(x)
        view_12: "f32[3136, 32]" = torch.ops.aten.reshape.default(add_8, [3136, 32]);  add_8 = None
        permute_9: "f32[32, 256]" = torch.ops.aten.permute.default(arg19_1, [1, 0]);  arg19_1 = None
        addmm_3: "f32[3136, 256]" = torch.ops.aten.addmm.default(arg20_1, view_12, permute_9);  arg20_1 = view_12 = permute_9 = None
        view_13: "f32[1, 3136, 256]" = torch.ops.aten.reshape.default(addmm_3, [1, 3136, 256]);  addmm_3 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:64 in forward, code: x = x.transpose(1, 2).view(B, C, feat_size[0], feat_size[1])
        permute_10: "f32[1, 256, 3136]" = torch.ops.aten.permute.default(view_13, [0, 2, 1]);  view_13 = None
        view_14: "f32[1, 256, 56, 56]" = torch.ops.aten.reshape.default(permute_10, [1, 256, 56, 56]);  permute_10 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:66 in forward, code: x = self.dwconv(x)
        convolution_2: "f32[1, 256, 56, 56]" = torch.ops.aten.convolution.default(view_14, arg21_1, arg22_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 256);  view_14 = arg21_1 = arg22_1 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:67 in forward, code: x = x.flatten(2).transpose(1, 2)
        view_15: "f32[1, 256, 3136]" = torch.ops.aten.reshape.default(convolution_2, [1, 256, 3136]);  convolution_2 = None
        permute_11: "f32[1, 3136, 256]" = torch.ops.aten.permute.default(view_15, [0, 2, 1]);  view_15 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:68 in forward, code: x = self.act(x)
        mul_8: "f32[1, 3136, 256]" = torch.ops.aten.mul.Tensor(permute_11, 0.5)
        mul_9: "f32[1, 3136, 256]" = torch.ops.aten.mul.Tensor(permute_11, 0.7071067811865476);  permute_11 = None
        erf: "f32[1, 3136, 256]" = torch.ops.aten.erf.default(mul_9);  mul_9 = None
        add_9: "f32[1, 3136, 256]" = torch.ops.aten.add.Tensor(erf, 1);  erf = None
        mul_10: "f32[1, 3136, 256]" = torch.ops.aten.mul.Tensor(mul_8, add_9);  mul_8 = add_9 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:70 in forward, code: x = self.fc2(x)
        view_16: "f32[3136, 256]" = torch.ops.aten.reshape.default(mul_10, [3136, 256]);  mul_10 = None
        permute_12: "f32[256, 32]" = torch.ops.aten.permute.default(arg23_1, [1, 0]);  arg23_1 = None
        mm_default_14: "f32[3136, 32]" = torch.ops.aten.mm.default(view_16, permute_12);  view_16 = permute_12 = None
        add_tensor_14: "f32[3136, 32]" = torch.ops.aten.add.Tensor(arg24_1, mm_default_14);  arg24_1 = mm_default_14 = None
        view_17: "f32[1, 3136, 32]" = torch.ops.aten.reshape.default(add_tensor_14, [1, 3136, 32]);  add_tensor_14 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:203 in forward, code: x = x + self.drop_path2(self.mlp(self.norm2(x), feat_size))
        add_10: "f32[1, 3136, 32]" = torch.ops.aten.add.Tensor(add_6, view_17);  add_6 = view_17 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:89 in forward, code: x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        var_mean_4 = torch.ops.aten.var_mean.correction(add_10, [2], correction = 0, keepdim = True)
        getitem_14: "f32[1, 3136, 1]" = var_mean_4[0]
        getitem_15: "f32[1, 3136, 1]" = var_mean_4[1];  var_mean_4 = None
        sub_4: "f32[1, 3136, 32]" = torch.ops.aten.sub.Tensor(add_10, getitem_15);  getitem_15 = None
        add_11: "f32[1, 3136, 1]" = torch.ops.aten.add.Tensor(getitem_14, 1e-06);  getitem_14 = None
        rsqrt_4: "f32[1, 3136, 1]" = torch.ops.aten.rsqrt.default(add_11);  add_11 = None
        mul_11: "f32[1, 3136, 32]" = torch.ops.aten.mul.Tensor(sub_4, rsqrt_4);  sub_4 = rsqrt_4 = None
        mul_12: "f32[1, 3136, 32]" = torch.ops.aten.mul.Tensor(mul_11, arg25_1);  mul_11 = arg25_1 = None
        add_12: "f32[1, 3136, 32]" = torch.ops.aten.add.Tensor(mul_12, arg26_1);  mul_12 = arg26_1 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:134 in forward, code: x = x.permute(0, 2, 1).reshape(B, C, H, W)
        permute_15: "f32[1, 32, 3136]" = torch.ops.aten.permute.default(add_12, [0, 2, 1])
        view_21: "f32[1, 32, 56, 56]" = torch.ops.aten.reshape.default(permute_15, [1, 32, 56, 56]);  permute_15 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:135 in forward, code: x = self.sr(x).reshape(B, C, -1).permute(0, 2, 1)
        convolution_3: "f32[1, 32, 7, 7]" = torch.ops.aten.convolution.default(view_21, arg29_1, arg30_1, [8, 8], [0, 0], [1, 1], False, [0, 0], 1);  view_21 = arg29_1 = arg30_1 = None
        view_22: "f32[1, 32, 49]" = torch.ops.aten.reshape.default(convolution_3, [1, 32, 49]);  convolution_3 = None
        permute_16: "f32[1, 49, 32]" = torch.ops.aten.permute.default(view_22, [0, 2, 1]);  view_22 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:136 in forward, code: x = self.norm(x)
        var_mean_5 = torch.ops.aten.var_mean.correction(permute_16, [2], correction = 0, keepdim = True)
        getitem_16: "f32[1, 49, 1]" = var_mean_5[0]
        getitem_17: "f32[1, 49, 1]" = var_mean_5[1];  var_mean_5 = None
        sub_5: "f32[1, 49, 32]" = torch.ops.aten.sub.Tensor(permute_16, getitem_17);  permute_16 = getitem_17 = None
        add_13: "f32[1, 49, 1]" = torch.ops.aten.add.Tensor(getitem_16, 1e-05);  getitem_16 = None
        rsqrt_5: "f32[1, 49, 1]" = torch.ops.aten.rsqrt.default(add_13);  add_13 = None
        mul_13: "f32[1, 49, 32]" = torch.ops.aten.mul.Tensor(sub_5, rsqrt_5);  sub_5 = rsqrt_5 = None
        mul_14: "f32[1, 49, 32]" = torch.ops.aten.mul.Tensor(mul_13, arg31_1);  mul_13 = arg31_1 = None
        add_14: "f32[1, 49, 32]" = torch.ops.aten.add.Tensor(mul_14, arg32_1);  mul_14 = arg32_1 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:137 in forward, code: kv = self.kv(x).reshape(B, -1, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        view_23: "f32[49, 32]" = torch.ops.aten.reshape.default(add_14, [49, 32]);  add_14 = None
        permute_17: "f32[32, 64]" = torch.ops.aten.permute.default(arg33_1, [1, 0]);  arg33_1 = None
        addmm_6: "f32[49, 64]" = torch.ops.aten.addmm.default(arg34_1, view_23, permute_17);  arg34_1 = view_23 = permute_17 = None
        view_24: "f32[1, 49, 64]" = torch.ops.aten.reshape.default(addmm_6, [1, 49, 64]);  addmm_6 = None
        view_25: "f32[1, 49, 2, 1, 32]" = torch.ops.aten.reshape.default(view_24, [1, -1, 2, 1, 32]);  view_24 = None
        permute_18: "f32[2, 1, 1, 49, 32]" = torch.ops.aten.permute.default(view_25, [2, 0, 3, 1, 4]);  view_25 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:140 in forward, code: k, v = kv.unbind(0)
        unbind_1 = torch.ops.aten.unbind.int(permute_18);  permute_18 = None
        getitem_18: "f32[1, 1, 49, 32]" = unbind_1[0]
        getitem_19: "f32[1, 1, 49, 32]" = unbind_1[1];  unbind_1 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:124 in forward, code: q = self.q(x).reshape(B, N, self.num_heads, -1).permute(0, 2, 1, 3)
        view_18: "f32[3136, 32]" = torch.ops.aten.reshape.default(add_12, [3136, 32]);  add_12 = None
        permute_13: "f32[32, 32]" = torch.ops.aten.permute.default(arg27_1, [1, 0]);  arg27_1 = None
        addmm_5: "f32[3136, 32]" = torch.ops.aten.addmm.default(arg28_1, view_18, permute_13);  arg28_1 = view_18 = permute_13 = None
        view_19: "f32[1, 3136, 32]" = torch.ops.aten.reshape.default(addmm_5, [1, 3136, 32]);  addmm_5 = None
        view_20: "f32[1, 3136, 1, 32]" = torch.ops.aten.reshape.default(view_19, [1, 3136, 1, -1]);  view_19 = None
        permute_14: "f32[1, 1, 3136, 32]" = torch.ops.aten.permute.default(view_20, [0, 2, 1, 3]);  view_20 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:143 in forward, code: x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop.p if self.training else 0.)
        _scaled_dot_product_efficient_attention_1 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_14, getitem_18, getitem_19, None, False);  permute_14 = getitem_18 = getitem_19 = None
        getitem_20: "f32[1, 1, 3136, 32]" = _scaled_dot_product_efficient_attention_1[0];  _scaled_dot_product_efficient_attention_1 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:151 in forward, code: x = x.transpose(1, 2).reshape(B, N, C)
        permute_19: "f32[1, 3136, 1, 32]" = torch.ops.aten.permute.default(getitem_20, [0, 2, 1, 3]);  getitem_20 = None
        view_26: "f32[1, 3136, 32]" = torch.ops.aten.reshape.default(permute_19, [1, 3136, 32]);  permute_19 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:152 in forward, code: x = self.proj(x)
        view_27: "f32[3136, 32]" = torch.ops.aten.reshape.default(view_26, [3136, 32]);  view_26 = None
        permute_20: "f32[32, 32]" = torch.ops.aten.permute.default(arg35_1, [1, 0]);  arg35_1 = None
        mm_default_13: "f32[3136, 32]" = torch.ops.aten.mm.default(view_27, permute_20);  view_27 = permute_20 = None
        add_tensor_13: "f32[3136, 32]" = torch.ops.aten.add.Tensor(arg36_1, mm_default_13);  arg36_1 = mm_default_13 = None
        view_28: "f32[1, 3136, 32]" = torch.ops.aten.reshape.default(add_tensor_13, [1, 3136, 32]);  add_tensor_13 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:202 in forward, code: x = x + self.drop_path1(self.attn(self.norm1(x), feat_size))
        add_15: "f32[1, 3136, 32]" = torch.ops.aten.add.Tensor(add_10, view_28);  add_10 = view_28 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:89 in forward, code: x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        var_mean_6 = torch.ops.aten.var_mean.correction(add_15, [2], correction = 0, keepdim = True)
        getitem_24: "f32[1, 3136, 1]" = var_mean_6[0]
        getitem_25: "f32[1, 3136, 1]" = var_mean_6[1];  var_mean_6 = None
        sub_6: "f32[1, 3136, 32]" = torch.ops.aten.sub.Tensor(add_15, getitem_25);  getitem_25 = None
        add_16: "f32[1, 3136, 1]" = torch.ops.aten.add.Tensor(getitem_24, 1e-06);  getitem_24 = None
        rsqrt_6: "f32[1, 3136, 1]" = torch.ops.aten.rsqrt.default(add_16);  add_16 = None
        mul_15: "f32[1, 3136, 32]" = torch.ops.aten.mul.Tensor(sub_6, rsqrt_6);  sub_6 = rsqrt_6 = None
        mul_16: "f32[1, 3136, 32]" = torch.ops.aten.mul.Tensor(mul_15, arg37_1);  mul_15 = arg37_1 = None
        add_17: "f32[1, 3136, 32]" = torch.ops.aten.add.Tensor(mul_16, arg38_1);  mul_16 = arg38_1 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:62 in forward, code: x = self.fc1(x)
        view_29: "f32[3136, 32]" = torch.ops.aten.reshape.default(add_17, [3136, 32]);  add_17 = None
        permute_21: "f32[32, 256]" = torch.ops.aten.permute.default(arg39_1, [1, 0]);  arg39_1 = None
        addmm_8: "f32[3136, 256]" = torch.ops.aten.addmm.default(arg40_1, view_29, permute_21);  arg40_1 = view_29 = permute_21 = None
        view_30: "f32[1, 3136, 256]" = torch.ops.aten.reshape.default(addmm_8, [1, 3136, 256]);  addmm_8 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:64 in forward, code: x = x.transpose(1, 2).view(B, C, feat_size[0], feat_size[1])
        permute_22: "f32[1, 256, 3136]" = torch.ops.aten.permute.default(view_30, [0, 2, 1]);  view_30 = None
        view_31: "f32[1, 256, 56, 56]" = torch.ops.aten.reshape.default(permute_22, [1, 256, 56, 56]);  permute_22 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:66 in forward, code: x = self.dwconv(x)
        convolution_4: "f32[1, 256, 56, 56]" = torch.ops.aten.convolution.default(view_31, arg41_1, arg42_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 256);  view_31 = arg41_1 = arg42_1 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:67 in forward, code: x = x.flatten(2).transpose(1, 2)
        view_32: "f32[1, 256, 3136]" = torch.ops.aten.reshape.default(convolution_4, [1, 256, 3136]);  convolution_4 = None
        permute_23: "f32[1, 3136, 256]" = torch.ops.aten.permute.default(view_32, [0, 2, 1]);  view_32 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:68 in forward, code: x = self.act(x)
        mul_17: "f32[1, 3136, 256]" = torch.ops.aten.mul.Tensor(permute_23, 0.5)
        mul_18: "f32[1, 3136, 256]" = torch.ops.aten.mul.Tensor(permute_23, 0.7071067811865476);  permute_23 = None
        erf_1: "f32[1, 3136, 256]" = torch.ops.aten.erf.default(mul_18);  mul_18 = None
        add_18: "f32[1, 3136, 256]" = torch.ops.aten.add.Tensor(erf_1, 1);  erf_1 = None
        mul_19: "f32[1, 3136, 256]" = torch.ops.aten.mul.Tensor(mul_17, add_18);  mul_17 = add_18 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:70 in forward, code: x = self.fc2(x)
        view_33: "f32[3136, 256]" = torch.ops.aten.reshape.default(mul_19, [3136, 256]);  mul_19 = None
        permute_24: "f32[256, 32]" = torch.ops.aten.permute.default(arg43_1, [1, 0]);  arg43_1 = None
        mm_default_12: "f32[3136, 32]" = torch.ops.aten.mm.default(view_33, permute_24);  view_33 = permute_24 = None
        add_tensor_12: "f32[3136, 32]" = torch.ops.aten.add.Tensor(arg44_1, mm_default_12);  arg44_1 = mm_default_12 = None
        view_34: "f32[1, 3136, 32]" = torch.ops.aten.reshape.default(add_tensor_12, [1, 3136, 32]);  add_tensor_12 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:203 in forward, code: x = x + self.drop_path2(self.mlp(self.norm2(x), feat_size))
        add_19: "f32[1, 3136, 32]" = torch.ops.aten.add.Tensor(add_15, view_34);  add_15 = view_34 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:89 in forward, code: x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        var_mean_7 = torch.ops.aten.var_mean.correction(add_19, [2], correction = 0, keepdim = True)
        getitem_26: "f32[1, 3136, 1]" = var_mean_7[0]
        getitem_27: "f32[1, 3136, 1]" = var_mean_7[1];  var_mean_7 = None
        sub_7: "f32[1, 3136, 32]" = torch.ops.aten.sub.Tensor(add_19, getitem_27);  add_19 = getitem_27 = None
        add_20: "f32[1, 3136, 1]" = torch.ops.aten.add.Tensor(getitem_26, 1e-06);  getitem_26 = None
        rsqrt_7: "f32[1, 3136, 1]" = torch.ops.aten.rsqrt.default(add_20);  add_20 = None
        mul_20: "f32[1, 3136, 32]" = torch.ops.aten.mul.Tensor(sub_7, rsqrt_7);  sub_7 = rsqrt_7 = None
        mul_21: "f32[1, 3136, 32]" = torch.ops.aten.mul.Tensor(mul_20, arg45_1);  mul_20 = arg45_1 = None
        add_21: "f32[1, 3136, 32]" = torch.ops.aten.add.Tensor(mul_21, arg46_1);  mul_21 = arg46_1 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:302 in forward, code: x = x.reshape(B, feat_size[0], feat_size[1], -1).permute(0, 3, 1, 2).contiguous()
        view_35: "f32[1, 56, 56, 32]" = torch.ops.aten.reshape.default(add_21, [1, 56, 56, -1]);  add_21 = None
        permute_25: "f32[1, 32, 56, 56]" = torch.ops.aten.permute.default(view_35, [0, 3, 1, 2]);  view_35 = None
        clone_1: "f32[1, 32, 56, 56]" = torch.ops.aten.clone.default(permute_25, memory_format = torch.contiguous_format);  permute_25 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:231 in forward, code: x = self.proj(x)
        convolution_5: "f32[1, 64, 28, 28]" = torch.ops.aten.convolution.default(clone_1, arg47_1, arg48_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 1);  clone_1 = arg47_1 = arg48_1 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:232 in forward, code: x = x.permute(0, 2, 3, 1)
        permute_26: "f32[1, 28, 28, 64]" = torch.ops.aten.permute.default(convolution_5, [0, 2, 3, 1]);  convolution_5 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:233 in forward, code: x = self.norm(x)
        clone_2: "f32[1, 28, 28, 64]" = torch.ops.aten.clone.default(permute_26, memory_format = torch.contiguous_format);  permute_26 = None
        var_mean_8 = torch.ops.aten.var_mean.correction(clone_2, [3], correction = 0, keepdim = True)
        getitem_28: "f32[1, 28, 28, 1]" = var_mean_8[0]
        getitem_29: "f32[1, 28, 28, 1]" = var_mean_8[1];  var_mean_8 = None
        sub_8: "f32[1, 28, 28, 64]" = torch.ops.aten.sub.Tensor(clone_2, getitem_29);  clone_2 = getitem_29 = None
        add_22: "f32[1, 28, 28, 1]" = torch.ops.aten.add.Tensor(getitem_28, 1e-05);  getitem_28 = None
        rsqrt_8: "f32[1, 28, 28, 1]" = torch.ops.aten.rsqrt.default(add_22);  add_22 = None
        mul_22: "f32[1, 28, 28, 64]" = torch.ops.aten.mul.Tensor(sub_8, rsqrt_8);  sub_8 = rsqrt_8 = None
        mul_23: "f32[1, 28, 28, 64]" = torch.ops.aten.mul.Tensor(mul_22, arg49_1);  mul_22 = arg49_1 = None
        add_23: "f32[1, 28, 28, 64]" = torch.ops.aten.add.Tensor(mul_23, arg50_1);  mul_23 = arg50_1 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:295 in forward, code: x = x.reshape(B, -1, C)
        view_36: "f32[1, 784, 64]" = torch.ops.aten.reshape.default(add_23, [1, -1, 64]);  add_23 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:89 in forward, code: x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        var_mean_9 = torch.ops.aten.var_mean.correction(view_36, [2], correction = 0, keepdim = True)
        getitem_30: "f32[1, 784, 1]" = var_mean_9[0]
        getitem_31: "f32[1, 784, 1]" = var_mean_9[1];  var_mean_9 = None
        sub_9: "f32[1, 784, 64]" = torch.ops.aten.sub.Tensor(view_36, getitem_31);  getitem_31 = None
        add_24: "f32[1, 784, 1]" = torch.ops.aten.add.Tensor(getitem_30, 1e-06);  getitem_30 = None
        rsqrt_9: "f32[1, 784, 1]" = torch.ops.aten.rsqrt.default(add_24);  add_24 = None
        mul_24: "f32[1, 784, 64]" = torch.ops.aten.mul.Tensor(sub_9, rsqrt_9);  sub_9 = rsqrt_9 = None
        mul_25: "f32[1, 784, 64]" = torch.ops.aten.mul.Tensor(mul_24, arg51_1);  mul_24 = arg51_1 = None
        add_25: "f32[1, 784, 64]" = torch.ops.aten.add.Tensor(mul_25, arg52_1);  mul_25 = arg52_1 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:134 in forward, code: x = x.permute(0, 2, 1).reshape(B, C, H, W)
        permute_29: "f32[1, 64, 784]" = torch.ops.aten.permute.default(add_25, [0, 2, 1])
        view_40: "f32[1, 64, 28, 28]" = torch.ops.aten.reshape.default(permute_29, [1, 64, 28, 28]);  permute_29 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:135 in forward, code: x = self.sr(x).reshape(B, C, -1).permute(0, 2, 1)
        convolution_6: "f32[1, 64, 7, 7]" = torch.ops.aten.convolution.default(view_40, arg55_1, arg56_1, [4, 4], [0, 0], [1, 1], False, [0, 0], 1);  view_40 = arg55_1 = arg56_1 = None
        view_41: "f32[1, 64, 49]" = torch.ops.aten.reshape.default(convolution_6, [1, 64, 49]);  convolution_6 = None
        permute_30: "f32[1, 49, 64]" = torch.ops.aten.permute.default(view_41, [0, 2, 1]);  view_41 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:136 in forward, code: x = self.norm(x)
        var_mean_10 = torch.ops.aten.var_mean.correction(permute_30, [2], correction = 0, keepdim = True)
        getitem_32: "f32[1, 49, 1]" = var_mean_10[0]
        getitem_33: "f32[1, 49, 1]" = var_mean_10[1];  var_mean_10 = None
        sub_10: "f32[1, 49, 64]" = torch.ops.aten.sub.Tensor(permute_30, getitem_33);  permute_30 = getitem_33 = None
        add_26: "f32[1, 49, 1]" = torch.ops.aten.add.Tensor(getitem_32, 1e-05);  getitem_32 = None
        rsqrt_10: "f32[1, 49, 1]" = torch.ops.aten.rsqrt.default(add_26);  add_26 = None
        mul_26: "f32[1, 49, 64]" = torch.ops.aten.mul.Tensor(sub_10, rsqrt_10);  sub_10 = rsqrt_10 = None
        mul_27: "f32[1, 49, 64]" = torch.ops.aten.mul.Tensor(mul_26, arg57_1);  mul_26 = arg57_1 = None
        add_27: "f32[1, 49, 64]" = torch.ops.aten.add.Tensor(mul_27, arg58_1);  mul_27 = arg58_1 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:137 in forward, code: kv = self.kv(x).reshape(B, -1, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        view_42: "f32[49, 64]" = torch.ops.aten.reshape.default(add_27, [49, 64]);  add_27 = None
        permute_31: "f32[64, 128]" = torch.ops.aten.permute.default(arg59_1, [1, 0]);  arg59_1 = None
        addmm_11: "f32[49, 128]" = torch.ops.aten.addmm.default(arg60_1, view_42, permute_31);  arg60_1 = view_42 = permute_31 = None
        view_43: "f32[1, 49, 128]" = torch.ops.aten.reshape.default(addmm_11, [1, 49, 128]);  addmm_11 = None
        view_44: "f32[1, 49, 2, 2, 32]" = torch.ops.aten.reshape.default(view_43, [1, -1, 2, 2, 32]);  view_43 = None
        permute_32: "f32[2, 1, 2, 49, 32]" = torch.ops.aten.permute.default(view_44, [2, 0, 3, 1, 4]);  view_44 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:140 in forward, code: k, v = kv.unbind(0)
        unbind_2 = torch.ops.aten.unbind.int(permute_32);  permute_32 = None
        getitem_34: "f32[1, 2, 49, 32]" = unbind_2[0]
        getitem_35: "f32[1, 2, 49, 32]" = unbind_2[1];  unbind_2 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:124 in forward, code: q = self.q(x).reshape(B, N, self.num_heads, -1).permute(0, 2, 1, 3)
        view_37: "f32[784, 64]" = torch.ops.aten.reshape.default(add_25, [784, 64]);  add_25 = None
        permute_27: "f32[64, 64]" = torch.ops.aten.permute.default(arg53_1, [1, 0]);  arg53_1 = None
        addmm_10: "f32[784, 64]" = torch.ops.aten.addmm.default(arg54_1, view_37, permute_27);  arg54_1 = view_37 = permute_27 = None
        view_38: "f32[1, 784, 64]" = torch.ops.aten.reshape.default(addmm_10, [1, 784, 64]);  addmm_10 = None
        view_39: "f32[1, 784, 2, 32]" = torch.ops.aten.reshape.default(view_38, [1, 784, 2, -1]);  view_38 = None
        permute_28: "f32[1, 2, 784, 32]" = torch.ops.aten.permute.default(view_39, [0, 2, 1, 3]);  view_39 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:143 in forward, code: x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop.p if self.training else 0.)
        _scaled_dot_product_efficient_attention_2 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_28, getitem_34, getitem_35, None, False);  permute_28 = getitem_34 = getitem_35 = None
        getitem_36: "f32[1, 2, 784, 32]" = _scaled_dot_product_efficient_attention_2[0];  _scaled_dot_product_efficient_attention_2 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:151 in forward, code: x = x.transpose(1, 2).reshape(B, N, C)
        permute_33: "f32[1, 784, 2, 32]" = torch.ops.aten.permute.default(getitem_36, [0, 2, 1, 3]);  getitem_36 = None
        view_45: "f32[1, 784, 64]" = torch.ops.aten.reshape.default(permute_33, [1, 784, 64]);  permute_33 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:152 in forward, code: x = self.proj(x)
        view_46: "f32[784, 64]" = torch.ops.aten.reshape.default(view_45, [784, 64]);  view_45 = None
        permute_34: "f32[64, 64]" = torch.ops.aten.permute.default(arg61_1, [1, 0]);  arg61_1 = None
        mm_default_11: "f32[784, 64]" = torch.ops.aten.mm.default(view_46, permute_34);  view_46 = permute_34 = None
        add_tensor_11: "f32[784, 64]" = torch.ops.aten.add.Tensor(arg62_1, mm_default_11);  arg62_1 = mm_default_11 = None
        view_47: "f32[1, 784, 64]" = torch.ops.aten.reshape.default(add_tensor_11, [1, 784, 64]);  add_tensor_11 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:202 in forward, code: x = x + self.drop_path1(self.attn(self.norm1(x), feat_size))
        add_28: "f32[1, 784, 64]" = torch.ops.aten.add.Tensor(view_36, view_47);  view_36 = view_47 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:89 in forward, code: x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        var_mean_11 = torch.ops.aten.var_mean.correction(add_28, [2], correction = 0, keepdim = True)
        getitem_40: "f32[1, 784, 1]" = var_mean_11[0]
        getitem_41: "f32[1, 784, 1]" = var_mean_11[1];  var_mean_11 = None
        sub_11: "f32[1, 784, 64]" = torch.ops.aten.sub.Tensor(add_28, getitem_41);  getitem_41 = None
        add_29: "f32[1, 784, 1]" = torch.ops.aten.add.Tensor(getitem_40, 1e-06);  getitem_40 = None
        rsqrt_11: "f32[1, 784, 1]" = torch.ops.aten.rsqrt.default(add_29);  add_29 = None
        mul_28: "f32[1, 784, 64]" = torch.ops.aten.mul.Tensor(sub_11, rsqrt_11);  sub_11 = rsqrt_11 = None
        mul_29: "f32[1, 784, 64]" = torch.ops.aten.mul.Tensor(mul_28, arg63_1);  mul_28 = arg63_1 = None
        add_30: "f32[1, 784, 64]" = torch.ops.aten.add.Tensor(mul_29, arg64_1);  mul_29 = arg64_1 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:62 in forward, code: x = self.fc1(x)
        view_48: "f32[784, 64]" = torch.ops.aten.reshape.default(add_30, [784, 64]);  add_30 = None
        permute_35: "f32[64, 512]" = torch.ops.aten.permute.default(arg65_1, [1, 0]);  arg65_1 = None
        addmm_13: "f32[784, 512]" = torch.ops.aten.addmm.default(arg66_1, view_48, permute_35);  arg66_1 = view_48 = permute_35 = None
        view_49: "f32[1, 784, 512]" = torch.ops.aten.reshape.default(addmm_13, [1, 784, 512]);  addmm_13 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:64 in forward, code: x = x.transpose(1, 2).view(B, C, feat_size[0], feat_size[1])
        permute_36: "f32[1, 512, 784]" = torch.ops.aten.permute.default(view_49, [0, 2, 1]);  view_49 = None
        view_50: "f32[1, 512, 28, 28]" = torch.ops.aten.reshape.default(permute_36, [1, 512, 28, 28]);  permute_36 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:66 in forward, code: x = self.dwconv(x)
        convolution_7: "f32[1, 512, 28, 28]" = torch.ops.aten.convolution.default(view_50, arg67_1, arg68_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 512);  view_50 = arg67_1 = arg68_1 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:67 in forward, code: x = x.flatten(2).transpose(1, 2)
        view_51: "f32[1, 512, 784]" = torch.ops.aten.reshape.default(convolution_7, [1, 512, 784]);  convolution_7 = None
        permute_37: "f32[1, 784, 512]" = torch.ops.aten.permute.default(view_51, [0, 2, 1]);  view_51 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:68 in forward, code: x = self.act(x)
        mul_30: "f32[1, 784, 512]" = torch.ops.aten.mul.Tensor(permute_37, 0.5)
        mul_31: "f32[1, 784, 512]" = torch.ops.aten.mul.Tensor(permute_37, 0.7071067811865476);  permute_37 = None
        erf_2: "f32[1, 784, 512]" = torch.ops.aten.erf.default(mul_31);  mul_31 = None
        add_31: "f32[1, 784, 512]" = torch.ops.aten.add.Tensor(erf_2, 1);  erf_2 = None
        mul_32: "f32[1, 784, 512]" = torch.ops.aten.mul.Tensor(mul_30, add_31);  mul_30 = add_31 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:70 in forward, code: x = self.fc2(x)
        view_52: "f32[784, 512]" = torch.ops.aten.reshape.default(mul_32, [784, 512]);  mul_32 = None
        permute_38: "f32[512, 64]" = torch.ops.aten.permute.default(arg69_1, [1, 0]);  arg69_1 = None
        mm_default_10: "f32[784, 64]" = torch.ops.aten.mm.default(view_52, permute_38);  view_52 = permute_38 = None
        add_tensor_10: "f32[784, 64]" = torch.ops.aten.add.Tensor(arg70_1, mm_default_10);  arg70_1 = mm_default_10 = None
        view_53: "f32[1, 784, 64]" = torch.ops.aten.reshape.default(add_tensor_10, [1, 784, 64]);  add_tensor_10 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:203 in forward, code: x = x + self.drop_path2(self.mlp(self.norm2(x), feat_size))
        add_32: "f32[1, 784, 64]" = torch.ops.aten.add.Tensor(add_28, view_53);  add_28 = view_53 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:89 in forward, code: x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        var_mean_12 = torch.ops.aten.var_mean.correction(add_32, [2], correction = 0, keepdim = True)
        getitem_42: "f32[1, 784, 1]" = var_mean_12[0]
        getitem_43: "f32[1, 784, 1]" = var_mean_12[1];  var_mean_12 = None
        sub_12: "f32[1, 784, 64]" = torch.ops.aten.sub.Tensor(add_32, getitem_43);  getitem_43 = None
        add_33: "f32[1, 784, 1]" = torch.ops.aten.add.Tensor(getitem_42, 1e-06);  getitem_42 = None
        rsqrt_12: "f32[1, 784, 1]" = torch.ops.aten.rsqrt.default(add_33);  add_33 = None
        mul_33: "f32[1, 784, 64]" = torch.ops.aten.mul.Tensor(sub_12, rsqrt_12);  sub_12 = rsqrt_12 = None
        mul_34: "f32[1, 784, 64]" = torch.ops.aten.mul.Tensor(mul_33, arg71_1);  mul_33 = arg71_1 = None
        add_34: "f32[1, 784, 64]" = torch.ops.aten.add.Tensor(mul_34, arg72_1);  mul_34 = arg72_1 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:134 in forward, code: x = x.permute(0, 2, 1).reshape(B, C, H, W)
        permute_41: "f32[1, 64, 784]" = torch.ops.aten.permute.default(add_34, [0, 2, 1])
        view_57: "f32[1, 64, 28, 28]" = torch.ops.aten.reshape.default(permute_41, [1, 64, 28, 28]);  permute_41 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:135 in forward, code: x = self.sr(x).reshape(B, C, -1).permute(0, 2, 1)
        convolution_8: "f32[1, 64, 7, 7]" = torch.ops.aten.convolution.default(view_57, arg75_1, arg76_1, [4, 4], [0, 0], [1, 1], False, [0, 0], 1);  view_57 = arg75_1 = arg76_1 = None
        view_58: "f32[1, 64, 49]" = torch.ops.aten.reshape.default(convolution_8, [1, 64, 49]);  convolution_8 = None
        permute_42: "f32[1, 49, 64]" = torch.ops.aten.permute.default(view_58, [0, 2, 1]);  view_58 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:136 in forward, code: x = self.norm(x)
        var_mean_13 = torch.ops.aten.var_mean.correction(permute_42, [2], correction = 0, keepdim = True)
        getitem_44: "f32[1, 49, 1]" = var_mean_13[0]
        getitem_45: "f32[1, 49, 1]" = var_mean_13[1];  var_mean_13 = None
        sub_13: "f32[1, 49, 64]" = torch.ops.aten.sub.Tensor(permute_42, getitem_45);  permute_42 = getitem_45 = None
        add_35: "f32[1, 49, 1]" = torch.ops.aten.add.Tensor(getitem_44, 1e-05);  getitem_44 = None
        rsqrt_13: "f32[1, 49, 1]" = torch.ops.aten.rsqrt.default(add_35);  add_35 = None
        mul_35: "f32[1, 49, 64]" = torch.ops.aten.mul.Tensor(sub_13, rsqrt_13);  sub_13 = rsqrt_13 = None
        mul_36: "f32[1, 49, 64]" = torch.ops.aten.mul.Tensor(mul_35, arg77_1);  mul_35 = arg77_1 = None
        add_36: "f32[1, 49, 64]" = torch.ops.aten.add.Tensor(mul_36, arg78_1);  mul_36 = arg78_1 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:137 in forward, code: kv = self.kv(x).reshape(B, -1, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        view_59: "f32[49, 64]" = torch.ops.aten.reshape.default(add_36, [49, 64]);  add_36 = None
        permute_43: "f32[64, 128]" = torch.ops.aten.permute.default(arg79_1, [1, 0]);  arg79_1 = None
        addmm_16: "f32[49, 128]" = torch.ops.aten.addmm.default(arg80_1, view_59, permute_43);  arg80_1 = view_59 = permute_43 = None
        view_60: "f32[1, 49, 128]" = torch.ops.aten.reshape.default(addmm_16, [1, 49, 128]);  addmm_16 = None
        view_61: "f32[1, 49, 2, 2, 32]" = torch.ops.aten.reshape.default(view_60, [1, -1, 2, 2, 32]);  view_60 = None
        permute_44: "f32[2, 1, 2, 49, 32]" = torch.ops.aten.permute.default(view_61, [2, 0, 3, 1, 4]);  view_61 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:140 in forward, code: k, v = kv.unbind(0)
        unbind_3 = torch.ops.aten.unbind.int(permute_44);  permute_44 = None
        getitem_46: "f32[1, 2, 49, 32]" = unbind_3[0]
        getitem_47: "f32[1, 2, 49, 32]" = unbind_3[1];  unbind_3 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:124 in forward, code: q = self.q(x).reshape(B, N, self.num_heads, -1).permute(0, 2, 1, 3)
        view_54: "f32[784, 64]" = torch.ops.aten.reshape.default(add_34, [784, 64]);  add_34 = None
        permute_39: "f32[64, 64]" = torch.ops.aten.permute.default(arg73_1, [1, 0]);  arg73_1 = None
        addmm_15: "f32[784, 64]" = torch.ops.aten.addmm.default(arg74_1, view_54, permute_39);  arg74_1 = view_54 = permute_39 = None
        view_55: "f32[1, 784, 64]" = torch.ops.aten.reshape.default(addmm_15, [1, 784, 64]);  addmm_15 = None
        view_56: "f32[1, 784, 2, 32]" = torch.ops.aten.reshape.default(view_55, [1, 784, 2, -1]);  view_55 = None
        permute_40: "f32[1, 2, 784, 32]" = torch.ops.aten.permute.default(view_56, [0, 2, 1, 3]);  view_56 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:143 in forward, code: x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop.p if self.training else 0.)
        _scaled_dot_product_efficient_attention_3 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_40, getitem_46, getitem_47, None, False);  permute_40 = getitem_46 = getitem_47 = None
        getitem_48: "f32[1, 2, 784, 32]" = _scaled_dot_product_efficient_attention_3[0];  _scaled_dot_product_efficient_attention_3 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:151 in forward, code: x = x.transpose(1, 2).reshape(B, N, C)
        permute_45: "f32[1, 784, 2, 32]" = torch.ops.aten.permute.default(getitem_48, [0, 2, 1, 3]);  getitem_48 = None
        view_62: "f32[1, 784, 64]" = torch.ops.aten.reshape.default(permute_45, [1, 784, 64]);  permute_45 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:152 in forward, code: x = self.proj(x)
        view_63: "f32[784, 64]" = torch.ops.aten.reshape.default(view_62, [784, 64]);  view_62 = None
        permute_46: "f32[64, 64]" = torch.ops.aten.permute.default(arg81_1, [1, 0]);  arg81_1 = None
        mm_default_9: "f32[784, 64]" = torch.ops.aten.mm.default(view_63, permute_46);  view_63 = permute_46 = None
        add_tensor_9: "f32[784, 64]" = torch.ops.aten.add.Tensor(arg82_1, mm_default_9);  arg82_1 = mm_default_9 = None
        view_64: "f32[1, 784, 64]" = torch.ops.aten.reshape.default(add_tensor_9, [1, 784, 64]);  add_tensor_9 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:202 in forward, code: x = x + self.drop_path1(self.attn(self.norm1(x), feat_size))
        add_37: "f32[1, 784, 64]" = torch.ops.aten.add.Tensor(add_32, view_64);  add_32 = view_64 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:89 in forward, code: x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        var_mean_14 = torch.ops.aten.var_mean.correction(add_37, [2], correction = 0, keepdim = True)
        getitem_52: "f32[1, 784, 1]" = var_mean_14[0]
        getitem_53: "f32[1, 784, 1]" = var_mean_14[1];  var_mean_14 = None
        sub_14: "f32[1, 784, 64]" = torch.ops.aten.sub.Tensor(add_37, getitem_53);  getitem_53 = None
        add_38: "f32[1, 784, 1]" = torch.ops.aten.add.Tensor(getitem_52, 1e-06);  getitem_52 = None
        rsqrt_14: "f32[1, 784, 1]" = torch.ops.aten.rsqrt.default(add_38);  add_38 = None
        mul_37: "f32[1, 784, 64]" = torch.ops.aten.mul.Tensor(sub_14, rsqrt_14);  sub_14 = rsqrt_14 = None
        mul_38: "f32[1, 784, 64]" = torch.ops.aten.mul.Tensor(mul_37, arg83_1);  mul_37 = arg83_1 = None
        add_39: "f32[1, 784, 64]" = torch.ops.aten.add.Tensor(mul_38, arg84_1);  mul_38 = arg84_1 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:62 in forward, code: x = self.fc1(x)
        view_65: "f32[784, 64]" = torch.ops.aten.reshape.default(add_39, [784, 64]);  add_39 = None
        permute_47: "f32[64, 512]" = torch.ops.aten.permute.default(arg85_1, [1, 0]);  arg85_1 = None
        addmm_18: "f32[784, 512]" = torch.ops.aten.addmm.default(arg86_1, view_65, permute_47);  arg86_1 = view_65 = permute_47 = None
        view_66: "f32[1, 784, 512]" = torch.ops.aten.reshape.default(addmm_18, [1, 784, 512]);  addmm_18 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:64 in forward, code: x = x.transpose(1, 2).view(B, C, feat_size[0], feat_size[1])
        permute_48: "f32[1, 512, 784]" = torch.ops.aten.permute.default(view_66, [0, 2, 1]);  view_66 = None
        view_67: "f32[1, 512, 28, 28]" = torch.ops.aten.reshape.default(permute_48, [1, 512, 28, 28]);  permute_48 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:66 in forward, code: x = self.dwconv(x)
        convolution_9: "f32[1, 512, 28, 28]" = torch.ops.aten.convolution.default(view_67, arg87_1, arg88_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 512);  view_67 = arg87_1 = arg88_1 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:67 in forward, code: x = x.flatten(2).transpose(1, 2)
        view_68: "f32[1, 512, 784]" = torch.ops.aten.reshape.default(convolution_9, [1, 512, 784]);  convolution_9 = None
        permute_49: "f32[1, 784, 512]" = torch.ops.aten.permute.default(view_68, [0, 2, 1]);  view_68 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:68 in forward, code: x = self.act(x)
        mul_39: "f32[1, 784, 512]" = torch.ops.aten.mul.Tensor(permute_49, 0.5)
        mul_40: "f32[1, 784, 512]" = torch.ops.aten.mul.Tensor(permute_49, 0.7071067811865476);  permute_49 = None
        erf_3: "f32[1, 784, 512]" = torch.ops.aten.erf.default(mul_40);  mul_40 = None
        add_40: "f32[1, 784, 512]" = torch.ops.aten.add.Tensor(erf_3, 1);  erf_3 = None
        mul_41: "f32[1, 784, 512]" = torch.ops.aten.mul.Tensor(mul_39, add_40);  mul_39 = add_40 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:70 in forward, code: x = self.fc2(x)
        view_69: "f32[784, 512]" = torch.ops.aten.reshape.default(mul_41, [784, 512]);  mul_41 = None
        permute_50: "f32[512, 64]" = torch.ops.aten.permute.default(arg89_1, [1, 0]);  arg89_1 = None
        mm_default_8: "f32[784, 64]" = torch.ops.aten.mm.default(view_69, permute_50);  view_69 = permute_50 = None
        add_tensor_8: "f32[784, 64]" = torch.ops.aten.add.Tensor(arg90_1, mm_default_8);  arg90_1 = mm_default_8 = None
        view_70: "f32[1, 784, 64]" = torch.ops.aten.reshape.default(add_tensor_8, [1, 784, 64]);  add_tensor_8 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:203 in forward, code: x = x + self.drop_path2(self.mlp(self.norm2(x), feat_size))
        add_41: "f32[1, 784, 64]" = torch.ops.aten.add.Tensor(add_37, view_70);  add_37 = view_70 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:89 in forward, code: x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        var_mean_15 = torch.ops.aten.var_mean.correction(add_41, [2], correction = 0, keepdim = True)
        getitem_54: "f32[1, 784, 1]" = var_mean_15[0]
        getitem_55: "f32[1, 784, 1]" = var_mean_15[1];  var_mean_15 = None
        sub_15: "f32[1, 784, 64]" = torch.ops.aten.sub.Tensor(add_41, getitem_55);  add_41 = getitem_55 = None
        add_42: "f32[1, 784, 1]" = torch.ops.aten.add.Tensor(getitem_54, 1e-06);  getitem_54 = None
        rsqrt_15: "f32[1, 784, 1]" = torch.ops.aten.rsqrt.default(add_42);  add_42 = None
        mul_42: "f32[1, 784, 64]" = torch.ops.aten.mul.Tensor(sub_15, rsqrt_15);  sub_15 = rsqrt_15 = None
        mul_43: "f32[1, 784, 64]" = torch.ops.aten.mul.Tensor(mul_42, arg91_1);  mul_42 = arg91_1 = None
        add_43: "f32[1, 784, 64]" = torch.ops.aten.add.Tensor(mul_43, arg92_1);  mul_43 = arg92_1 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:302 in forward, code: x = x.reshape(B, feat_size[0], feat_size[1], -1).permute(0, 3, 1, 2).contiguous()
        view_71: "f32[1, 28, 28, 64]" = torch.ops.aten.reshape.default(add_43, [1, 28, 28, -1]);  add_43 = None
        permute_51: "f32[1, 64, 28, 28]" = torch.ops.aten.permute.default(view_71, [0, 3, 1, 2]);  view_71 = None
        clone_3: "f32[1, 64, 28, 28]" = torch.ops.aten.clone.default(permute_51, memory_format = torch.contiguous_format);  permute_51 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:231 in forward, code: x = self.proj(x)
        convolution_10: "f32[1, 160, 14, 14]" = torch.ops.aten.convolution.default(clone_3, arg93_1, arg94_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 1);  clone_3 = arg93_1 = arg94_1 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:232 in forward, code: x = x.permute(0, 2, 3, 1)
        permute_52: "f32[1, 14, 14, 160]" = torch.ops.aten.permute.default(convolution_10, [0, 2, 3, 1]);  convolution_10 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:233 in forward, code: x = self.norm(x)
        clone_4: "f32[1, 14, 14, 160]" = torch.ops.aten.clone.default(permute_52, memory_format = torch.contiguous_format);  permute_52 = None
        var_mean_16 = torch.ops.aten.var_mean.correction(clone_4, [3], correction = 0, keepdim = True)
        getitem_56: "f32[1, 14, 14, 1]" = var_mean_16[0]
        getitem_57: "f32[1, 14, 14, 1]" = var_mean_16[1];  var_mean_16 = None
        sub_16: "f32[1, 14, 14, 160]" = torch.ops.aten.sub.Tensor(clone_4, getitem_57);  clone_4 = getitem_57 = None
        add_44: "f32[1, 14, 14, 1]" = torch.ops.aten.add.Tensor(getitem_56, 1e-05);  getitem_56 = None
        rsqrt_16: "f32[1, 14, 14, 1]" = torch.ops.aten.rsqrt.default(add_44);  add_44 = None
        mul_44: "f32[1, 14, 14, 160]" = torch.ops.aten.mul.Tensor(sub_16, rsqrt_16);  sub_16 = rsqrt_16 = None
        mul_45: "f32[1, 14, 14, 160]" = torch.ops.aten.mul.Tensor(mul_44, arg95_1);  mul_44 = arg95_1 = None
        add_45: "f32[1, 14, 14, 160]" = torch.ops.aten.add.Tensor(mul_45, arg96_1);  mul_45 = arg96_1 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:295 in forward, code: x = x.reshape(B, -1, C)
        view_72: "f32[1, 196, 160]" = torch.ops.aten.reshape.default(add_45, [1, -1, 160]);  add_45 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:89 in forward, code: x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        var_mean_17 = torch.ops.aten.var_mean.correction(view_72, [2], correction = 0, keepdim = True)
        getitem_58: "f32[1, 196, 1]" = var_mean_17[0]
        getitem_59: "f32[1, 196, 1]" = var_mean_17[1];  var_mean_17 = None
        sub_17: "f32[1, 196, 160]" = torch.ops.aten.sub.Tensor(view_72, getitem_59);  getitem_59 = None
        add_46: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_58, 1e-06);  getitem_58 = None
        rsqrt_17: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_46);  add_46 = None
        mul_46: "f32[1, 196, 160]" = torch.ops.aten.mul.Tensor(sub_17, rsqrt_17);  sub_17 = rsqrt_17 = None
        mul_47: "f32[1, 196, 160]" = torch.ops.aten.mul.Tensor(mul_46, arg97_1);  mul_46 = arg97_1 = None
        add_47: "f32[1, 196, 160]" = torch.ops.aten.add.Tensor(mul_47, arg98_1);  mul_47 = arg98_1 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:134 in forward, code: x = x.permute(0, 2, 1).reshape(B, C, H, W)
        permute_55: "f32[1, 160, 196]" = torch.ops.aten.permute.default(add_47, [0, 2, 1])
        view_76: "f32[1, 160, 14, 14]" = torch.ops.aten.reshape.default(permute_55, [1, 160, 14, 14]);  permute_55 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:135 in forward, code: x = self.sr(x).reshape(B, C, -1).permute(0, 2, 1)
        convolution_11: "f32[1, 160, 7, 7]" = torch.ops.aten.convolution.default(view_76, arg101_1, arg102_1, [2, 2], [0, 0], [1, 1], False, [0, 0], 1);  view_76 = arg101_1 = arg102_1 = None
        view_77: "f32[1, 160, 49]" = torch.ops.aten.reshape.default(convolution_11, [1, 160, 49]);  convolution_11 = None
        permute_56: "f32[1, 49, 160]" = torch.ops.aten.permute.default(view_77, [0, 2, 1]);  view_77 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:136 in forward, code: x = self.norm(x)
        var_mean_18 = torch.ops.aten.var_mean.correction(permute_56, [2], correction = 0, keepdim = True)
        getitem_60: "f32[1, 49, 1]" = var_mean_18[0]
        getitem_61: "f32[1, 49, 1]" = var_mean_18[1];  var_mean_18 = None
        sub_18: "f32[1, 49, 160]" = torch.ops.aten.sub.Tensor(permute_56, getitem_61);  permute_56 = getitem_61 = None
        add_48: "f32[1, 49, 1]" = torch.ops.aten.add.Tensor(getitem_60, 1e-05);  getitem_60 = None
        rsqrt_18: "f32[1, 49, 1]" = torch.ops.aten.rsqrt.default(add_48);  add_48 = None
        mul_48: "f32[1, 49, 160]" = torch.ops.aten.mul.Tensor(sub_18, rsqrt_18);  sub_18 = rsqrt_18 = None
        mul_49: "f32[1, 49, 160]" = torch.ops.aten.mul.Tensor(mul_48, arg103_1);  mul_48 = arg103_1 = None
        add_49: "f32[1, 49, 160]" = torch.ops.aten.add.Tensor(mul_49, arg104_1);  mul_49 = arg104_1 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:137 in forward, code: kv = self.kv(x).reshape(B, -1, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        view_78: "f32[49, 160]" = torch.ops.aten.reshape.default(add_49, [49, 160]);  add_49 = None
        permute_57: "f32[160, 320]" = torch.ops.aten.permute.default(arg105_1, [1, 0]);  arg105_1 = None
        addmm_21: "f32[49, 320]" = torch.ops.aten.addmm.default(arg106_1, view_78, permute_57);  arg106_1 = view_78 = permute_57 = None
        view_79: "f32[1, 49, 320]" = torch.ops.aten.reshape.default(addmm_21, [1, 49, 320]);  addmm_21 = None
        view_80: "f32[1, 49, 2, 5, 32]" = torch.ops.aten.reshape.default(view_79, [1, -1, 2, 5, 32]);  view_79 = None
        permute_58: "f32[2, 1, 5, 49, 32]" = torch.ops.aten.permute.default(view_80, [2, 0, 3, 1, 4]);  view_80 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:140 in forward, code: k, v = kv.unbind(0)
        unbind_4 = torch.ops.aten.unbind.int(permute_58);  permute_58 = None
        getitem_62: "f32[1, 5, 49, 32]" = unbind_4[0]
        getitem_63: "f32[1, 5, 49, 32]" = unbind_4[1];  unbind_4 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:124 in forward, code: q = self.q(x).reshape(B, N, self.num_heads, -1).permute(0, 2, 1, 3)
        view_73: "f32[196, 160]" = torch.ops.aten.reshape.default(add_47, [196, 160]);  add_47 = None
        permute_53: "f32[160, 160]" = torch.ops.aten.permute.default(arg99_1, [1, 0]);  arg99_1 = None
        addmm_20: "f32[196, 160]" = torch.ops.aten.addmm.default(arg100_1, view_73, permute_53);  arg100_1 = view_73 = permute_53 = None
        view_74: "f32[1, 196, 160]" = torch.ops.aten.reshape.default(addmm_20, [1, 196, 160]);  addmm_20 = None
        view_75: "f32[1, 196, 5, 32]" = torch.ops.aten.reshape.default(view_74, [1, 196, 5, -1]);  view_74 = None
        permute_54: "f32[1, 5, 196, 32]" = torch.ops.aten.permute.default(view_75, [0, 2, 1, 3]);  view_75 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:143 in forward, code: x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop.p if self.training else 0.)
        _scaled_dot_product_efficient_attention_4 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_54, getitem_62, getitem_63, None, False);  permute_54 = getitem_62 = getitem_63 = None
        getitem_64: "f32[1, 5, 196, 32]" = _scaled_dot_product_efficient_attention_4[0];  _scaled_dot_product_efficient_attention_4 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:151 in forward, code: x = x.transpose(1, 2).reshape(B, N, C)
        permute_59: "f32[1, 196, 5, 32]" = torch.ops.aten.permute.default(getitem_64, [0, 2, 1, 3]);  getitem_64 = None
        view_81: "f32[1, 196, 160]" = torch.ops.aten.reshape.default(permute_59, [1, 196, 160]);  permute_59 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:152 in forward, code: x = self.proj(x)
        view_82: "f32[196, 160]" = torch.ops.aten.reshape.default(view_81, [196, 160]);  view_81 = None
        permute_60: "f32[160, 160]" = torch.ops.aten.permute.default(arg107_1, [1, 0]);  arg107_1 = None
        mm_default_7: "f32[196, 160]" = torch.ops.aten.mm.default(view_82, permute_60);  view_82 = permute_60 = None
        add_tensor_7: "f32[196, 160]" = torch.ops.aten.add.Tensor(arg108_1, mm_default_7);  arg108_1 = mm_default_7 = None
        view_83: "f32[1, 196, 160]" = torch.ops.aten.reshape.default(add_tensor_7, [1, 196, 160]);  add_tensor_7 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:202 in forward, code: x = x + self.drop_path1(self.attn(self.norm1(x), feat_size))
        add_50: "f32[1, 196, 160]" = torch.ops.aten.add.Tensor(view_72, view_83);  view_72 = view_83 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:89 in forward, code: x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        var_mean_19 = torch.ops.aten.var_mean.correction(add_50, [2], correction = 0, keepdim = True)
        getitem_68: "f32[1, 196, 1]" = var_mean_19[0]
        getitem_69: "f32[1, 196, 1]" = var_mean_19[1];  var_mean_19 = None
        sub_19: "f32[1, 196, 160]" = torch.ops.aten.sub.Tensor(add_50, getitem_69);  getitem_69 = None
        add_51: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_68, 1e-06);  getitem_68 = None
        rsqrt_19: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_51);  add_51 = None
        mul_50: "f32[1, 196, 160]" = torch.ops.aten.mul.Tensor(sub_19, rsqrt_19);  sub_19 = rsqrt_19 = None
        mul_51: "f32[1, 196, 160]" = torch.ops.aten.mul.Tensor(mul_50, arg109_1);  mul_50 = arg109_1 = None
        add_52: "f32[1, 196, 160]" = torch.ops.aten.add.Tensor(mul_51, arg110_1);  mul_51 = arg110_1 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:62 in forward, code: x = self.fc1(x)
        view_84: "f32[196, 160]" = torch.ops.aten.reshape.default(add_52, [196, 160]);  add_52 = None
        permute_61: "f32[160, 640]" = torch.ops.aten.permute.default(arg111_1, [1, 0]);  arg111_1 = None
        addmm_23: "f32[196, 640]" = torch.ops.aten.addmm.default(arg112_1, view_84, permute_61);  arg112_1 = view_84 = permute_61 = None
        view_85: "f32[1, 196, 640]" = torch.ops.aten.reshape.default(addmm_23, [1, 196, 640]);  addmm_23 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:64 in forward, code: x = x.transpose(1, 2).view(B, C, feat_size[0], feat_size[1])
        permute_62: "f32[1, 640, 196]" = torch.ops.aten.permute.default(view_85, [0, 2, 1]);  view_85 = None
        view_86: "f32[1, 640, 14, 14]" = torch.ops.aten.reshape.default(permute_62, [1, 640, 14, 14]);  permute_62 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:66 in forward, code: x = self.dwconv(x)
        convolution_12: "f32[1, 640, 14, 14]" = torch.ops.aten.convolution.default(view_86, arg113_1, arg114_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 640);  view_86 = arg113_1 = arg114_1 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:67 in forward, code: x = x.flatten(2).transpose(1, 2)
        view_87: "f32[1, 640, 196]" = torch.ops.aten.reshape.default(convolution_12, [1, 640, 196]);  convolution_12 = None
        permute_63: "f32[1, 196, 640]" = torch.ops.aten.permute.default(view_87, [0, 2, 1]);  view_87 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:68 in forward, code: x = self.act(x)
        mul_52: "f32[1, 196, 640]" = torch.ops.aten.mul.Tensor(permute_63, 0.5)
        mul_53: "f32[1, 196, 640]" = torch.ops.aten.mul.Tensor(permute_63, 0.7071067811865476);  permute_63 = None
        erf_4: "f32[1, 196, 640]" = torch.ops.aten.erf.default(mul_53);  mul_53 = None
        add_53: "f32[1, 196, 640]" = torch.ops.aten.add.Tensor(erf_4, 1);  erf_4 = None
        mul_54: "f32[1, 196, 640]" = torch.ops.aten.mul.Tensor(mul_52, add_53);  mul_52 = add_53 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:70 in forward, code: x = self.fc2(x)
        view_88: "f32[196, 640]" = torch.ops.aten.reshape.default(mul_54, [196, 640]);  mul_54 = None
        permute_64: "f32[640, 160]" = torch.ops.aten.permute.default(arg115_1, [1, 0]);  arg115_1 = None
        mm_default_6: "f32[196, 160]" = torch.ops.aten.mm.default(view_88, permute_64);  view_88 = permute_64 = None
        add_tensor_6: "f32[196, 160]" = torch.ops.aten.add.Tensor(arg116_1, mm_default_6);  arg116_1 = mm_default_6 = None
        view_89: "f32[1, 196, 160]" = torch.ops.aten.reshape.default(add_tensor_6, [1, 196, 160]);  add_tensor_6 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:203 in forward, code: x = x + self.drop_path2(self.mlp(self.norm2(x), feat_size))
        add_54: "f32[1, 196, 160]" = torch.ops.aten.add.Tensor(add_50, view_89);  add_50 = view_89 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:89 in forward, code: x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        var_mean_20 = torch.ops.aten.var_mean.correction(add_54, [2], correction = 0, keepdim = True)
        getitem_70: "f32[1, 196, 1]" = var_mean_20[0]
        getitem_71: "f32[1, 196, 1]" = var_mean_20[1];  var_mean_20 = None
        sub_20: "f32[1, 196, 160]" = torch.ops.aten.sub.Tensor(add_54, getitem_71);  getitem_71 = None
        add_55: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_70, 1e-06);  getitem_70 = None
        rsqrt_20: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_55);  add_55 = None
        mul_55: "f32[1, 196, 160]" = torch.ops.aten.mul.Tensor(sub_20, rsqrt_20);  sub_20 = rsqrt_20 = None
        mul_56: "f32[1, 196, 160]" = torch.ops.aten.mul.Tensor(mul_55, arg117_1);  mul_55 = arg117_1 = None
        add_56: "f32[1, 196, 160]" = torch.ops.aten.add.Tensor(mul_56, arg118_1);  mul_56 = arg118_1 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:134 in forward, code: x = x.permute(0, 2, 1).reshape(B, C, H, W)
        permute_67: "f32[1, 160, 196]" = torch.ops.aten.permute.default(add_56, [0, 2, 1])
        view_93: "f32[1, 160, 14, 14]" = torch.ops.aten.reshape.default(permute_67, [1, 160, 14, 14]);  permute_67 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:135 in forward, code: x = self.sr(x).reshape(B, C, -1).permute(0, 2, 1)
        convolution_13: "f32[1, 160, 7, 7]" = torch.ops.aten.convolution.default(view_93, arg121_1, arg122_1, [2, 2], [0, 0], [1, 1], False, [0, 0], 1);  view_93 = arg121_1 = arg122_1 = None
        view_94: "f32[1, 160, 49]" = torch.ops.aten.reshape.default(convolution_13, [1, 160, 49]);  convolution_13 = None
        permute_68: "f32[1, 49, 160]" = torch.ops.aten.permute.default(view_94, [0, 2, 1]);  view_94 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:136 in forward, code: x = self.norm(x)
        var_mean_21 = torch.ops.aten.var_mean.correction(permute_68, [2], correction = 0, keepdim = True)
        getitem_72: "f32[1, 49, 1]" = var_mean_21[0]
        getitem_73: "f32[1, 49, 1]" = var_mean_21[1];  var_mean_21 = None
        sub_21: "f32[1, 49, 160]" = torch.ops.aten.sub.Tensor(permute_68, getitem_73);  permute_68 = getitem_73 = None
        add_57: "f32[1, 49, 1]" = torch.ops.aten.add.Tensor(getitem_72, 1e-05);  getitem_72 = None
        rsqrt_21: "f32[1, 49, 1]" = torch.ops.aten.rsqrt.default(add_57);  add_57 = None
        mul_57: "f32[1, 49, 160]" = torch.ops.aten.mul.Tensor(sub_21, rsqrt_21);  sub_21 = rsqrt_21 = None
        mul_58: "f32[1, 49, 160]" = torch.ops.aten.mul.Tensor(mul_57, arg123_1);  mul_57 = arg123_1 = None
        add_58: "f32[1, 49, 160]" = torch.ops.aten.add.Tensor(mul_58, arg124_1);  mul_58 = arg124_1 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:137 in forward, code: kv = self.kv(x).reshape(B, -1, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        view_95: "f32[49, 160]" = torch.ops.aten.reshape.default(add_58, [49, 160]);  add_58 = None
        permute_69: "f32[160, 320]" = torch.ops.aten.permute.default(arg125_1, [1, 0]);  arg125_1 = None
        addmm_26: "f32[49, 320]" = torch.ops.aten.addmm.default(arg126_1, view_95, permute_69);  arg126_1 = view_95 = permute_69 = None
        view_96: "f32[1, 49, 320]" = torch.ops.aten.reshape.default(addmm_26, [1, 49, 320]);  addmm_26 = None
        view_97: "f32[1, 49, 2, 5, 32]" = torch.ops.aten.reshape.default(view_96, [1, -1, 2, 5, 32]);  view_96 = None
        permute_70: "f32[2, 1, 5, 49, 32]" = torch.ops.aten.permute.default(view_97, [2, 0, 3, 1, 4]);  view_97 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:140 in forward, code: k, v = kv.unbind(0)
        unbind_5 = torch.ops.aten.unbind.int(permute_70);  permute_70 = None
        getitem_74: "f32[1, 5, 49, 32]" = unbind_5[0]
        getitem_75: "f32[1, 5, 49, 32]" = unbind_5[1];  unbind_5 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:124 in forward, code: q = self.q(x).reshape(B, N, self.num_heads, -1).permute(0, 2, 1, 3)
        view_90: "f32[196, 160]" = torch.ops.aten.reshape.default(add_56, [196, 160]);  add_56 = None
        permute_65: "f32[160, 160]" = torch.ops.aten.permute.default(arg119_1, [1, 0]);  arg119_1 = None
        addmm_25: "f32[196, 160]" = torch.ops.aten.addmm.default(arg120_1, view_90, permute_65);  arg120_1 = view_90 = permute_65 = None
        view_91: "f32[1, 196, 160]" = torch.ops.aten.reshape.default(addmm_25, [1, 196, 160]);  addmm_25 = None
        view_92: "f32[1, 196, 5, 32]" = torch.ops.aten.reshape.default(view_91, [1, 196, 5, -1]);  view_91 = None
        permute_66: "f32[1, 5, 196, 32]" = torch.ops.aten.permute.default(view_92, [0, 2, 1, 3]);  view_92 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:143 in forward, code: x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop.p if self.training else 0.)
        _scaled_dot_product_efficient_attention_5 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_66, getitem_74, getitem_75, None, False);  permute_66 = getitem_74 = getitem_75 = None
        getitem_76: "f32[1, 5, 196, 32]" = _scaled_dot_product_efficient_attention_5[0];  _scaled_dot_product_efficient_attention_5 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:151 in forward, code: x = x.transpose(1, 2).reshape(B, N, C)
        permute_71: "f32[1, 196, 5, 32]" = torch.ops.aten.permute.default(getitem_76, [0, 2, 1, 3]);  getitem_76 = None
        view_98: "f32[1, 196, 160]" = torch.ops.aten.reshape.default(permute_71, [1, 196, 160]);  permute_71 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:152 in forward, code: x = self.proj(x)
        view_99: "f32[196, 160]" = torch.ops.aten.reshape.default(view_98, [196, 160]);  view_98 = None
        permute_72: "f32[160, 160]" = torch.ops.aten.permute.default(arg127_1, [1, 0]);  arg127_1 = None
        mm_default_5: "f32[196, 160]" = torch.ops.aten.mm.default(view_99, permute_72);  view_99 = permute_72 = None
        add_tensor_5: "f32[196, 160]" = torch.ops.aten.add.Tensor(arg128_1, mm_default_5);  arg128_1 = mm_default_5 = None
        view_100: "f32[1, 196, 160]" = torch.ops.aten.reshape.default(add_tensor_5, [1, 196, 160]);  add_tensor_5 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:202 in forward, code: x = x + self.drop_path1(self.attn(self.norm1(x), feat_size))
        add_59: "f32[1, 196, 160]" = torch.ops.aten.add.Tensor(add_54, view_100);  add_54 = view_100 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:89 in forward, code: x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        var_mean_22 = torch.ops.aten.var_mean.correction(add_59, [2], correction = 0, keepdim = True)
        getitem_80: "f32[1, 196, 1]" = var_mean_22[0]
        getitem_81: "f32[1, 196, 1]" = var_mean_22[1];  var_mean_22 = None
        sub_22: "f32[1, 196, 160]" = torch.ops.aten.sub.Tensor(add_59, getitem_81);  getitem_81 = None
        add_60: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_80, 1e-06);  getitem_80 = None
        rsqrt_22: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_60);  add_60 = None
        mul_59: "f32[1, 196, 160]" = torch.ops.aten.mul.Tensor(sub_22, rsqrt_22);  sub_22 = rsqrt_22 = None
        mul_60: "f32[1, 196, 160]" = torch.ops.aten.mul.Tensor(mul_59, arg129_1);  mul_59 = arg129_1 = None
        add_61: "f32[1, 196, 160]" = torch.ops.aten.add.Tensor(mul_60, arg130_1);  mul_60 = arg130_1 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:62 in forward, code: x = self.fc1(x)
        view_101: "f32[196, 160]" = torch.ops.aten.reshape.default(add_61, [196, 160]);  add_61 = None
        permute_73: "f32[160, 640]" = torch.ops.aten.permute.default(arg131_1, [1, 0]);  arg131_1 = None
        addmm_28: "f32[196, 640]" = torch.ops.aten.addmm.default(arg132_1, view_101, permute_73);  arg132_1 = view_101 = permute_73 = None
        view_102: "f32[1, 196, 640]" = torch.ops.aten.reshape.default(addmm_28, [1, 196, 640]);  addmm_28 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:64 in forward, code: x = x.transpose(1, 2).view(B, C, feat_size[0], feat_size[1])
        permute_74: "f32[1, 640, 196]" = torch.ops.aten.permute.default(view_102, [0, 2, 1]);  view_102 = None
        view_103: "f32[1, 640, 14, 14]" = torch.ops.aten.reshape.default(permute_74, [1, 640, 14, 14]);  permute_74 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:66 in forward, code: x = self.dwconv(x)
        convolution_14: "f32[1, 640, 14, 14]" = torch.ops.aten.convolution.default(view_103, arg133_1, arg134_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 640);  view_103 = arg133_1 = arg134_1 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:67 in forward, code: x = x.flatten(2).transpose(1, 2)
        view_104: "f32[1, 640, 196]" = torch.ops.aten.reshape.default(convolution_14, [1, 640, 196]);  convolution_14 = None
        permute_75: "f32[1, 196, 640]" = torch.ops.aten.permute.default(view_104, [0, 2, 1]);  view_104 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:68 in forward, code: x = self.act(x)
        mul_61: "f32[1, 196, 640]" = torch.ops.aten.mul.Tensor(permute_75, 0.5)
        mul_62: "f32[1, 196, 640]" = torch.ops.aten.mul.Tensor(permute_75, 0.7071067811865476);  permute_75 = None
        erf_5: "f32[1, 196, 640]" = torch.ops.aten.erf.default(mul_62);  mul_62 = None
        add_62: "f32[1, 196, 640]" = torch.ops.aten.add.Tensor(erf_5, 1);  erf_5 = None
        mul_63: "f32[1, 196, 640]" = torch.ops.aten.mul.Tensor(mul_61, add_62);  mul_61 = add_62 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:70 in forward, code: x = self.fc2(x)
        view_105: "f32[196, 640]" = torch.ops.aten.reshape.default(mul_63, [196, 640]);  mul_63 = None
        permute_76: "f32[640, 160]" = torch.ops.aten.permute.default(arg135_1, [1, 0]);  arg135_1 = None
        mm_default_4: "f32[196, 160]" = torch.ops.aten.mm.default(view_105, permute_76);  view_105 = permute_76 = None
        add_tensor_4: "f32[196, 160]" = torch.ops.aten.add.Tensor(arg136_1, mm_default_4);  arg136_1 = mm_default_4 = None
        view_106: "f32[1, 196, 160]" = torch.ops.aten.reshape.default(add_tensor_4, [1, 196, 160]);  add_tensor_4 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:203 in forward, code: x = x + self.drop_path2(self.mlp(self.norm2(x), feat_size))
        add_63: "f32[1, 196, 160]" = torch.ops.aten.add.Tensor(add_59, view_106);  add_59 = view_106 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:89 in forward, code: x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        var_mean_23 = torch.ops.aten.var_mean.correction(add_63, [2], correction = 0, keepdim = True)
        getitem_82: "f32[1, 196, 1]" = var_mean_23[0]
        getitem_83: "f32[1, 196, 1]" = var_mean_23[1];  var_mean_23 = None
        sub_23: "f32[1, 196, 160]" = torch.ops.aten.sub.Tensor(add_63, getitem_83);  add_63 = getitem_83 = None
        add_64: "f32[1, 196, 1]" = torch.ops.aten.add.Tensor(getitem_82, 1e-06);  getitem_82 = None
        rsqrt_23: "f32[1, 196, 1]" = torch.ops.aten.rsqrt.default(add_64);  add_64 = None
        mul_64: "f32[1, 196, 160]" = torch.ops.aten.mul.Tensor(sub_23, rsqrt_23);  sub_23 = rsqrt_23 = None
        mul_65: "f32[1, 196, 160]" = torch.ops.aten.mul.Tensor(mul_64, arg137_1);  mul_64 = arg137_1 = None
        add_65: "f32[1, 196, 160]" = torch.ops.aten.add.Tensor(mul_65, arg138_1);  mul_65 = arg138_1 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:302 in forward, code: x = x.reshape(B, feat_size[0], feat_size[1], -1).permute(0, 3, 1, 2).contiguous()
        view_107: "f32[1, 14, 14, 160]" = torch.ops.aten.reshape.default(add_65, [1, 14, 14, -1]);  add_65 = None
        permute_77: "f32[1, 160, 14, 14]" = torch.ops.aten.permute.default(view_107, [0, 3, 1, 2]);  view_107 = None
        clone_5: "f32[1, 160, 14, 14]" = torch.ops.aten.clone.default(permute_77, memory_format = torch.contiguous_format);  permute_77 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:231 in forward, code: x = self.proj(x)
        convolution_15: "f32[1, 256, 7, 7]" = torch.ops.aten.convolution.default(clone_5, arg139_1, arg140_1, [2, 2], [1, 1], [1, 1], False, [0, 0], 1);  clone_5 = arg139_1 = arg140_1 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:232 in forward, code: x = x.permute(0, 2, 3, 1)
        permute_78: "f32[1, 7, 7, 256]" = torch.ops.aten.permute.default(convolution_15, [0, 2, 3, 1]);  convolution_15 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:233 in forward, code: x = self.norm(x)
        clone_6: "f32[1, 7, 7, 256]" = torch.ops.aten.clone.default(permute_78, memory_format = torch.contiguous_format);  permute_78 = None
        var_mean_24 = torch.ops.aten.var_mean.correction(clone_6, [3], correction = 0, keepdim = True)
        getitem_84: "f32[1, 7, 7, 1]" = var_mean_24[0]
        getitem_85: "f32[1, 7, 7, 1]" = var_mean_24[1];  var_mean_24 = None
        sub_24: "f32[1, 7, 7, 256]" = torch.ops.aten.sub.Tensor(clone_6, getitem_85);  clone_6 = getitem_85 = None
        add_66: "f32[1, 7, 7, 1]" = torch.ops.aten.add.Tensor(getitem_84, 1e-05);  getitem_84 = None
        rsqrt_24: "f32[1, 7, 7, 1]" = torch.ops.aten.rsqrt.default(add_66);  add_66 = None
        mul_66: "f32[1, 7, 7, 256]" = torch.ops.aten.mul.Tensor(sub_24, rsqrt_24);  sub_24 = rsqrt_24 = None
        mul_67: "f32[1, 7, 7, 256]" = torch.ops.aten.mul.Tensor(mul_66, arg141_1);  mul_66 = arg141_1 = None
        add_67: "f32[1, 7, 7, 256]" = torch.ops.aten.add.Tensor(mul_67, arg142_1);  mul_67 = arg142_1 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:295 in forward, code: x = x.reshape(B, -1, C)
        view_108: "f32[1, 49, 256]" = torch.ops.aten.reshape.default(add_67, [1, -1, 256]);  add_67 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:89 in forward, code: x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        var_mean_25 = torch.ops.aten.var_mean.correction(view_108, [2], correction = 0, keepdim = True)
        getitem_86: "f32[1, 49, 1]" = var_mean_25[0]
        getitem_87: "f32[1, 49, 1]" = var_mean_25[1];  var_mean_25 = None
        sub_25: "f32[1, 49, 256]" = torch.ops.aten.sub.Tensor(view_108, getitem_87);  getitem_87 = None
        add_68: "f32[1, 49, 1]" = torch.ops.aten.add.Tensor(getitem_86, 1e-06);  getitem_86 = None
        rsqrt_25: "f32[1, 49, 1]" = torch.ops.aten.rsqrt.default(add_68);  add_68 = None
        mul_68: "f32[1, 49, 256]" = torch.ops.aten.mul.Tensor(sub_25, rsqrt_25);  sub_25 = rsqrt_25 = None
        mul_69: "f32[1, 49, 256]" = torch.ops.aten.mul.Tensor(mul_68, arg143_1);  mul_68 = arg143_1 = None
        add_69: "f32[1, 49, 256]" = torch.ops.aten.add.Tensor(mul_69, arg144_1);  mul_69 = arg144_1 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:139 in forward, code: kv = self.kv(x).reshape(B, -1, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        view_112: "f32[49, 256]" = torch.ops.aten.reshape.default(add_69, [49, 256])
        permute_81: "f32[256, 512]" = torch.ops.aten.permute.default(arg147_1, [1, 0]);  arg147_1 = None
        addmm_31: "f32[49, 512]" = torch.ops.aten.addmm.default(arg148_1, view_112, permute_81);  arg148_1 = view_112 = permute_81 = None
        view_113: "f32[1, 49, 512]" = torch.ops.aten.reshape.default(addmm_31, [1, 49, 512]);  addmm_31 = None
        view_114: "f32[1, 49, 2, 8, 32]" = torch.ops.aten.reshape.default(view_113, [1, -1, 2, 8, 32]);  view_113 = None
        permute_82: "f32[2, 1, 8, 49, 32]" = torch.ops.aten.permute.default(view_114, [2, 0, 3, 1, 4]);  view_114 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:140 in forward, code: k, v = kv.unbind(0)
        unbind_6 = torch.ops.aten.unbind.int(permute_82);  permute_82 = None
        getitem_88: "f32[1, 8, 49, 32]" = unbind_6[0]
        getitem_89: "f32[1, 8, 49, 32]" = unbind_6[1];  unbind_6 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:124 in forward, code: q = self.q(x).reshape(B, N, self.num_heads, -1).permute(0, 2, 1, 3)
        view_109: "f32[49, 256]" = torch.ops.aten.reshape.default(add_69, [49, 256]);  add_69 = None
        permute_79: "f32[256, 256]" = torch.ops.aten.permute.default(arg145_1, [1, 0]);  arg145_1 = None
        addmm_30: "f32[49, 256]" = torch.ops.aten.addmm.default(arg146_1, view_109, permute_79);  arg146_1 = view_109 = permute_79 = None
        view_110: "f32[1, 49, 256]" = torch.ops.aten.reshape.default(addmm_30, [1, 49, 256]);  addmm_30 = None
        view_111: "f32[1, 49, 8, 32]" = torch.ops.aten.reshape.default(view_110, [1, 49, 8, -1]);  view_110 = None
        permute_80: "f32[1, 8, 49, 32]" = torch.ops.aten.permute.default(view_111, [0, 2, 1, 3]);  view_111 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:143 in forward, code: x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop.p if self.training else 0.)
        _scaled_dot_product_efficient_attention_6 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_80, getitem_88, getitem_89, None, False);  permute_80 = getitem_88 = getitem_89 = None
        getitem_90: "f32[1, 8, 49, 32]" = _scaled_dot_product_efficient_attention_6[0];  _scaled_dot_product_efficient_attention_6 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:151 in forward, code: x = x.transpose(1, 2).reshape(B, N, C)
        permute_83: "f32[1, 49, 8, 32]" = torch.ops.aten.permute.default(getitem_90, [0, 2, 1, 3]);  getitem_90 = None
        view_115: "f32[1, 49, 256]" = torch.ops.aten.reshape.default(permute_83, [1, 49, 256]);  permute_83 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:152 in forward, code: x = self.proj(x)
        view_116: "f32[49, 256]" = torch.ops.aten.reshape.default(view_115, [49, 256]);  view_115 = None
        permute_84: "f32[256, 256]" = torch.ops.aten.permute.default(arg149_1, [1, 0]);  arg149_1 = None
        mm_default_3: "f32[49, 256]" = torch.ops.aten.mm.default(view_116, permute_84);  view_116 = permute_84 = None
        add_tensor_3: "f32[49, 256]" = torch.ops.aten.add.Tensor(arg150_1, mm_default_3);  arg150_1 = mm_default_3 = None
        view_117: "f32[1, 49, 256]" = torch.ops.aten.reshape.default(add_tensor_3, [1, 49, 256]);  add_tensor_3 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:202 in forward, code: x = x + self.drop_path1(self.attn(self.norm1(x), feat_size))
        add_70: "f32[1, 49, 256]" = torch.ops.aten.add.Tensor(view_108, view_117);  view_108 = view_117 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:89 in forward, code: x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        var_mean_26 = torch.ops.aten.var_mean.correction(add_70, [2], correction = 0, keepdim = True)
        getitem_94: "f32[1, 49, 1]" = var_mean_26[0]
        getitem_95: "f32[1, 49, 1]" = var_mean_26[1];  var_mean_26 = None
        sub_26: "f32[1, 49, 256]" = torch.ops.aten.sub.Tensor(add_70, getitem_95);  getitem_95 = None
        add_71: "f32[1, 49, 1]" = torch.ops.aten.add.Tensor(getitem_94, 1e-06);  getitem_94 = None
        rsqrt_26: "f32[1, 49, 1]" = torch.ops.aten.rsqrt.default(add_71);  add_71 = None
        mul_70: "f32[1, 49, 256]" = torch.ops.aten.mul.Tensor(sub_26, rsqrt_26);  sub_26 = rsqrt_26 = None
        mul_71: "f32[1, 49, 256]" = torch.ops.aten.mul.Tensor(mul_70, arg151_1);  mul_70 = arg151_1 = None
        add_72: "f32[1, 49, 256]" = torch.ops.aten.add.Tensor(mul_71, arg152_1);  mul_71 = arg152_1 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:62 in forward, code: x = self.fc1(x)
        view_118: "f32[49, 256]" = torch.ops.aten.reshape.default(add_72, [49, 256]);  add_72 = None
        permute_85: "f32[256, 1024]" = torch.ops.aten.permute.default(arg153_1, [1, 0]);  arg153_1 = None
        addmm_33: "f32[49, 1024]" = torch.ops.aten.addmm.default(arg154_1, view_118, permute_85);  arg154_1 = view_118 = permute_85 = None
        view_119: "f32[1, 49, 1024]" = torch.ops.aten.reshape.default(addmm_33, [1, 49, 1024]);  addmm_33 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:64 in forward, code: x = x.transpose(1, 2).view(B, C, feat_size[0], feat_size[1])
        permute_86: "f32[1, 1024, 49]" = torch.ops.aten.permute.default(view_119, [0, 2, 1]);  view_119 = None
        view_120: "f32[1, 1024, 7, 7]" = torch.ops.aten.reshape.default(permute_86, [1, 1024, 7, 7]);  permute_86 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:66 in forward, code: x = self.dwconv(x)
        convolution_16: "f32[1, 1024, 7, 7]" = torch.ops.aten.convolution.default(view_120, arg155_1, arg156_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 1024);  view_120 = arg155_1 = arg156_1 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:67 in forward, code: x = x.flatten(2).transpose(1, 2)
        view_121: "f32[1, 1024, 49]" = torch.ops.aten.reshape.default(convolution_16, [1, 1024, 49]);  convolution_16 = None
        permute_87: "f32[1, 49, 1024]" = torch.ops.aten.permute.default(view_121, [0, 2, 1]);  view_121 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:68 in forward, code: x = self.act(x)
        mul_72: "f32[1, 49, 1024]" = torch.ops.aten.mul.Tensor(permute_87, 0.5)
        mul_73: "f32[1, 49, 1024]" = torch.ops.aten.mul.Tensor(permute_87, 0.7071067811865476);  permute_87 = None
        erf_6: "f32[1, 49, 1024]" = torch.ops.aten.erf.default(mul_73);  mul_73 = None
        add_73: "f32[1, 49, 1024]" = torch.ops.aten.add.Tensor(erf_6, 1);  erf_6 = None
        mul_74: "f32[1, 49, 1024]" = torch.ops.aten.mul.Tensor(mul_72, add_73);  mul_72 = add_73 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:70 in forward, code: x = self.fc2(x)
        view_122: "f32[49, 1024]" = torch.ops.aten.reshape.default(mul_74, [49, 1024]);  mul_74 = None
        permute_88: "f32[1024, 256]" = torch.ops.aten.permute.default(arg157_1, [1, 0]);  arg157_1 = None
        mm_default_2: "f32[49, 256]" = torch.ops.aten.mm.default(view_122, permute_88);  view_122 = permute_88 = None
        add_tensor_2: "f32[49, 256]" = torch.ops.aten.add.Tensor(arg158_1, mm_default_2);  arg158_1 = mm_default_2 = None
        view_123: "f32[1, 49, 256]" = torch.ops.aten.reshape.default(add_tensor_2, [1, 49, 256]);  add_tensor_2 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:203 in forward, code: x = x + self.drop_path2(self.mlp(self.norm2(x), feat_size))
        add_74: "f32[1, 49, 256]" = torch.ops.aten.add.Tensor(add_70, view_123);  add_70 = view_123 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:89 in forward, code: x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        var_mean_27 = torch.ops.aten.var_mean.correction(add_74, [2], correction = 0, keepdim = True)
        getitem_96: "f32[1, 49, 1]" = var_mean_27[0]
        getitem_97: "f32[1, 49, 1]" = var_mean_27[1];  var_mean_27 = None
        sub_27: "f32[1, 49, 256]" = torch.ops.aten.sub.Tensor(add_74, getitem_97);  getitem_97 = None
        add_75: "f32[1, 49, 1]" = torch.ops.aten.add.Tensor(getitem_96, 1e-06);  getitem_96 = None
        rsqrt_27: "f32[1, 49, 1]" = torch.ops.aten.rsqrt.default(add_75);  add_75 = None
        mul_75: "f32[1, 49, 256]" = torch.ops.aten.mul.Tensor(sub_27, rsqrt_27);  sub_27 = rsqrt_27 = None
        mul_76: "f32[1, 49, 256]" = torch.ops.aten.mul.Tensor(mul_75, arg159_1);  mul_75 = arg159_1 = None
        add_76: "f32[1, 49, 256]" = torch.ops.aten.add.Tensor(mul_76, arg160_1);  mul_76 = arg160_1 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:139 in forward, code: kv = self.kv(x).reshape(B, -1, 2, self.num_heads, self.head_dim).permute(2, 0, 3, 1, 4)
        view_127: "f32[49, 256]" = torch.ops.aten.reshape.default(add_76, [49, 256])
        permute_91: "f32[256, 512]" = torch.ops.aten.permute.default(arg163_1, [1, 0]);  arg163_1 = None
        addmm_36: "f32[49, 512]" = torch.ops.aten.addmm.default(arg164_1, view_127, permute_91);  arg164_1 = view_127 = permute_91 = None
        view_128: "f32[1, 49, 512]" = torch.ops.aten.reshape.default(addmm_36, [1, 49, 512]);  addmm_36 = None
        view_129: "f32[1, 49, 2, 8, 32]" = torch.ops.aten.reshape.default(view_128, [1, -1, 2, 8, 32]);  view_128 = None
        permute_92: "f32[2, 1, 8, 49, 32]" = torch.ops.aten.permute.default(view_129, [2, 0, 3, 1, 4]);  view_129 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:140 in forward, code: k, v = kv.unbind(0)
        unbind_7 = torch.ops.aten.unbind.int(permute_92);  permute_92 = None
        getitem_98: "f32[1, 8, 49, 32]" = unbind_7[0]
        getitem_99: "f32[1, 8, 49, 32]" = unbind_7[1];  unbind_7 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:124 in forward, code: q = self.q(x).reshape(B, N, self.num_heads, -1).permute(0, 2, 1, 3)
        view_124: "f32[49, 256]" = torch.ops.aten.reshape.default(add_76, [49, 256]);  add_76 = None
        permute_89: "f32[256, 256]" = torch.ops.aten.permute.default(arg161_1, [1, 0]);  arg161_1 = None
        addmm_35: "f32[49, 256]" = torch.ops.aten.addmm.default(arg162_1, view_124, permute_89);  arg162_1 = view_124 = permute_89 = None
        view_125: "f32[1, 49, 256]" = torch.ops.aten.reshape.default(addmm_35, [1, 49, 256]);  addmm_35 = None
        view_126: "f32[1, 49, 8, 32]" = torch.ops.aten.reshape.default(view_125, [1, 49, 8, -1]);  view_125 = None
        permute_90: "f32[1, 8, 49, 32]" = torch.ops.aten.permute.default(view_126, [0, 2, 1, 3]);  view_126 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:143 in forward, code: x = F.scaled_dot_product_attention(q, k, v, dropout_p=self.attn_drop.p if self.training else 0.)
        _scaled_dot_product_efficient_attention_7 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_90, getitem_98, getitem_99, None, False);  permute_90 = getitem_98 = getitem_99 = None
        getitem_100: "f32[1, 8, 49, 32]" = _scaled_dot_product_efficient_attention_7[0];  _scaled_dot_product_efficient_attention_7 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:151 in forward, code: x = x.transpose(1, 2).reshape(B, N, C)
        permute_93: "f32[1, 49, 8, 32]" = torch.ops.aten.permute.default(getitem_100, [0, 2, 1, 3]);  getitem_100 = None
        view_130: "f32[1, 49, 256]" = torch.ops.aten.reshape.default(permute_93, [1, 49, 256]);  permute_93 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:152 in forward, code: x = self.proj(x)
        view_131: "f32[49, 256]" = torch.ops.aten.reshape.default(view_130, [49, 256]);  view_130 = None
        permute_94: "f32[256, 256]" = torch.ops.aten.permute.default(arg165_1, [1, 0]);  arg165_1 = None
        mm_default_1: "f32[49, 256]" = torch.ops.aten.mm.default(view_131, permute_94);  view_131 = permute_94 = None
        add_tensor_1: "f32[49, 256]" = torch.ops.aten.add.Tensor(arg166_1, mm_default_1);  arg166_1 = mm_default_1 = None
        view_132: "f32[1, 49, 256]" = torch.ops.aten.reshape.default(add_tensor_1, [1, 49, 256]);  add_tensor_1 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:202 in forward, code: x = x + self.drop_path1(self.attn(self.norm1(x), feat_size))
        add_77: "f32[1, 49, 256]" = torch.ops.aten.add.Tensor(add_74, view_132);  add_74 = view_132 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:89 in forward, code: x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        var_mean_28 = torch.ops.aten.var_mean.correction(add_77, [2], correction = 0, keepdim = True)
        getitem_104: "f32[1, 49, 1]" = var_mean_28[0]
        getitem_105: "f32[1, 49, 1]" = var_mean_28[1];  var_mean_28 = None
        sub_28: "f32[1, 49, 256]" = torch.ops.aten.sub.Tensor(add_77, getitem_105);  getitem_105 = None
        add_78: "f32[1, 49, 1]" = torch.ops.aten.add.Tensor(getitem_104, 1e-06);  getitem_104 = None
        rsqrt_28: "f32[1, 49, 1]" = torch.ops.aten.rsqrt.default(add_78);  add_78 = None
        mul_77: "f32[1, 49, 256]" = torch.ops.aten.mul.Tensor(sub_28, rsqrt_28);  sub_28 = rsqrt_28 = None
        mul_78: "f32[1, 49, 256]" = torch.ops.aten.mul.Tensor(mul_77, arg167_1);  mul_77 = arg167_1 = None
        add_79: "f32[1, 49, 256]" = torch.ops.aten.add.Tensor(mul_78, arg168_1);  mul_78 = arg168_1 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:62 in forward, code: x = self.fc1(x)
        view_133: "f32[49, 256]" = torch.ops.aten.reshape.default(add_79, [49, 256]);  add_79 = None
        permute_95: "f32[256, 1024]" = torch.ops.aten.permute.default(arg169_1, [1, 0]);  arg169_1 = None
        addmm_38: "f32[49, 1024]" = torch.ops.aten.addmm.default(arg170_1, view_133, permute_95);  arg170_1 = view_133 = permute_95 = None
        view_134: "f32[1, 49, 1024]" = torch.ops.aten.reshape.default(addmm_38, [1, 49, 1024]);  addmm_38 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:64 in forward, code: x = x.transpose(1, 2).view(B, C, feat_size[0], feat_size[1])
        permute_96: "f32[1, 1024, 49]" = torch.ops.aten.permute.default(view_134, [0, 2, 1]);  view_134 = None
        view_135: "f32[1, 1024, 7, 7]" = torch.ops.aten.reshape.default(permute_96, [1, 1024, 7, 7]);  permute_96 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:66 in forward, code: x = self.dwconv(x)
        convolution_17: "f32[1, 1024, 7, 7]" = torch.ops.aten.convolution.default(view_135, arg171_1, arg172_1, [1, 1], [1, 1], [1, 1], False, [0, 0], 1024);  view_135 = arg171_1 = arg172_1 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:67 in forward, code: x = x.flatten(2).transpose(1, 2)
        view_136: "f32[1, 1024, 49]" = torch.ops.aten.reshape.default(convolution_17, [1, 1024, 49]);  convolution_17 = None
        permute_97: "f32[1, 49, 1024]" = torch.ops.aten.permute.default(view_136, [0, 2, 1]);  view_136 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:68 in forward, code: x = self.act(x)
        mul_79: "f32[1, 49, 1024]" = torch.ops.aten.mul.Tensor(permute_97, 0.5)
        mul_80: "f32[1, 49, 1024]" = torch.ops.aten.mul.Tensor(permute_97, 0.7071067811865476);  permute_97 = None
        erf_7: "f32[1, 49, 1024]" = torch.ops.aten.erf.default(mul_80);  mul_80 = None
        add_80: "f32[1, 49, 1024]" = torch.ops.aten.add.Tensor(erf_7, 1);  erf_7 = None
        mul_81: "f32[1, 49, 1024]" = torch.ops.aten.mul.Tensor(mul_79, add_80);  mul_79 = add_80 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:70 in forward, code: x = self.fc2(x)
        view_137: "f32[49, 1024]" = torch.ops.aten.reshape.default(mul_81, [49, 1024]);  mul_81 = None
        permute_98: "f32[1024, 256]" = torch.ops.aten.permute.default(arg173_1, [1, 0]);  arg173_1 = None
        mm_default: "f32[49, 256]" = torch.ops.aten.mm.default(view_137, permute_98);  view_137 = permute_98 = None
        add_tensor: "f32[49, 256]" = torch.ops.aten.add.Tensor(arg174_1, mm_default);  arg174_1 = mm_default = None
        view_138: "f32[1, 49, 256]" = torch.ops.aten.reshape.default(add_tensor, [1, 49, 256]);  add_tensor = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:203 in forward, code: x = x + self.drop_path2(self.mlp(self.norm2(x), feat_size))
        add_81: "f32[1, 49, 256]" = torch.ops.aten.add.Tensor(add_77, view_138);  add_77 = view_138 = None

        # File: /workspace/work/survey/deps/timm/layers/norm.py:89 in forward, code: x = F.layer_norm(x, self.normalized_shape, self.weight, self.bias, self.eps)
        var_mean_29 = torch.ops.aten.var_mean.correction(add_81, [2], correction = 0, keepdim = True)
        getitem_106: "f32[1, 49, 1]" = var_mean_29[0]
        getitem_107: "f32[1, 49, 1]" = var_mean_29[1];  var_mean_29 = None
        sub_29: "f32[1, 49, 256]" = torch.ops.aten.sub.Tensor(add_81, getitem_107);  add_81 = getitem_107 = None
        add_82: "f32[1, 49, 1]" = torch.ops.aten.add.Tensor(getitem_106, 1e-06);  getitem_106 = None
        rsqrt_29: "f32[1, 49, 1]" = torch.ops.aten.rsqrt.default(add_82);  add_82 = None
        mul_82: "f32[1, 49, 256]" = torch.ops.aten.mul.Tensor(sub_29, rsqrt_29);  sub_29 = rsqrt_29 = None
        mul_83: "f32[1, 49, 256]" = torch.ops.aten.mul.Tensor(mul_82, arg175_1);  mul_82 = arg175_1 = None
        add_83: "f32[1, 49, 256]" = torch.ops.aten.add.Tensor(mul_83, arg176_1);  mul_83 = arg176_1 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:302 in forward, code: x = x.reshape(B, feat_size[0], feat_size[1], -1).permute(0, 3, 1, 2).contiguous()
        view_139: "f32[1, 7, 7, 256]" = torch.ops.aten.reshape.default(add_83, [1, 7, 7, -1]);  add_83 = None
        permute_99: "f32[1, 256, 7, 7]" = torch.ops.aten.permute.default(view_139, [0, 3, 1, 2]);  view_139 = None
        clone_7: "f32[1, 256, 7, 7]" = torch.ops.aten.clone.default(permute_99, memory_format = torch.contiguous_format);  permute_99 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:493 in forward_head, code: x = x.mean(dim=(-1, -2))
        mean: "f32[1, 256]" = torch.ops.aten.mean.dim(clone_7, [-1, -2]);  clone_7 = None

        # File: /workspace/work/survey/deps/timm/models/pvt_v2.py:495 in forward_head, code: return x if pre_logits else self.head(x)
        permute_100: "f32[256, 1000]" = torch.ops.aten.permute.default(arg177_1, [1, 0]);  arg177_1 = None
        addmm_40: "f32[1, 1000]" = torch.ops.aten.addmm.default(arg178_1, mean, permute_100);  arg178_1 = mean = permute_100 = None
        return (addmm_40,)
