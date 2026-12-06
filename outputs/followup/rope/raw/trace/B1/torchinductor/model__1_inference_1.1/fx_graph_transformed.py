class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "i64[2, 128]", arg1_1: "f32[32000, 288]", arg2_1: "f32[256, 24]", arg3_1: "f32[256, 24]", arg4_1: "f32[288]", arg5_1: "f32[288, 288]", arg6_1: "f32[288, 288]", arg7_1: "f32[288, 288]", arg8_1: "f32[288, 288]", arg9_1: "f32[288]", arg10_1: "f32[768, 288]", arg11_1: "f32[768, 288]", arg12_1: "f32[288, 768]", arg13_1: "f32[288]", arg14_1: "f32[288, 288]", arg15_1: "f32[288, 288]", arg16_1: "f32[288, 288]", arg17_1: "f32[288, 288]", arg18_1: "f32[288]", arg19_1: "f32[768, 288]", arg20_1: "f32[768, 288]", arg21_1: "f32[288, 768]", arg22_1: "f32[288]", arg23_1: "f32[288, 288]", arg24_1: "f32[288, 288]", arg25_1: "f32[288, 288]", arg26_1: "f32[288, 288]", arg27_1: "f32[288]", arg28_1: "f32[768, 288]", arg29_1: "f32[768, 288]", arg30_1: "f32[288, 768]", arg31_1: "f32[288]", arg32_1: "f32[288, 288]", arg33_1: "f32[288, 288]", arg34_1: "f32[288, 288]", arg35_1: "f32[288, 288]", arg36_1: "f32[288]", arg37_1: "f32[768, 288]", arg38_1: "f32[768, 288]", arg39_1: "f32[288, 768]", arg40_1: "f32[288]", arg41_1: "f32[288, 288]", arg42_1: "f32[288, 288]", arg43_1: "f32[288, 288]", arg44_1: "f32[288, 288]", arg45_1: "f32[288]", arg46_1: "f32[768, 288]", arg47_1: "f32[768, 288]", arg48_1: "f32[288, 768]", arg49_1: "f32[288]", arg50_1: "f32[288, 288]", arg51_1: "f32[288, 288]", arg52_1: "f32[288, 288]", arg53_1: "f32[288, 288]", arg54_1: "f32[288]", arg55_1: "f32[768, 288]", arg56_1: "f32[768, 288]", arg57_1: "f32[288, 768]", arg58_1: "f32[288]"):
        # File: /artifact/outputs/followup/rope/source/model.py:251 in forward, code: h = self.tok_embeddings(tokens)
        embedding: "f32[2, 128, 288]" = torch.ops.aten.embedding.default(arg1_1, arg0_1);  arg0_1 = None

        # File: /artifact/outputs/followup/rope/source/model.py:34 in _norm, code: return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        pow_1: "f32[2, 128, 288]" = torch.ops.aten.pow.Tensor_Scalar(embedding, 2)
        mean: "f32[2, 128, 1]" = torch.ops.aten.mean.dim(pow_1, [-1], True);  pow_1 = None
        add: "f32[2, 128, 1]" = torch.ops.aten.add.Tensor(mean, 1e-05);  mean = None
        rsqrt: "f32[2, 128, 1]" = torch.ops.aten.rsqrt.default(add);  add = None
        mul: "f32[2, 128, 288]" = torch.ops.aten.mul.Tensor(embedding, rsqrt);  rsqrt = None

        # File: /artifact/outputs/followup/rope/source/model.py:38 in forward, code: return output * self.weight
        mul_1: "f32[2, 128, 288]" = torch.ops.aten.mul.Tensor(mul, arg4_1);  mul = arg4_1 = None

        # File: /artifact/outputs/followup/rope/source/model.py:129 in forward, code: xq, xk, xv = self.wq(x), self.wk(x), self.wv(x)
        view: "f32[256, 288]" = torch.ops.aten.reshape.default(mul_1, [256, 288])
        permute: "f32[288, 288]" = torch.ops.aten.permute.default(arg5_1, [1, 0]);  arg5_1 = None
        mm: "f32[256, 288]" = torch.ops.aten.mm.default(view, permute);  view = permute = None
        view_1: "f32[2, 128, 288]" = torch.ops.aten.reshape.default(mm, [2, 128, 288]);  mm = None

        # File: /artifact/outputs/followup/rope/source/model.py:130 in forward, code: xq = xq.view(bsz, seqlen, self.n_local_heads, self.head_dim)
        view_6: "f32[2, 128, 6, 48]" = torch.ops.aten.reshape.default(view_1, [2, 128, 6, 48]);  view_1 = None

        # File: /artifact/outputs/followup/rope/run.py:20 in apply, code: z=x.float().unflatten(-1,(-1,2))
        view_9: "f32[2, 128, 6, 24, 2]" = torch.ops.aten.reshape.default(view_6, [2, 128, 6, 24, 2]);  view_6 = None

        # File: /artifact/outputs/followup/rope/run.py:21 in apply, code: a,b=z.unbind(-1)
        unbind = torch.ops.aten.unbind.int(view_9, -1)
        getitem: "f32[2, 128, 6, 24]" = unbind[0]
        getitem_1: "f32[2, 128, 6, 24]" = unbind[1];  unbind = None

        # File: /artifact/outputs/followup/rope/source/model.py:129 in forward, code: xq, xk, xv = self.wq(x), self.wk(x), self.wv(x)
        view_2: "f32[256, 288]" = torch.ops.aten.reshape.default(mul_1, [256, 288])
        permute_1: "f32[288, 288]" = torch.ops.aten.permute.default(arg6_1, [1, 0]);  arg6_1 = None
        mm_1: "f32[256, 288]" = torch.ops.aten.mm.default(view_2, permute_1);  view_2 = permute_1 = None
        view_3: "f32[2, 128, 288]" = torch.ops.aten.reshape.default(mm_1, [2, 128, 288]);  mm_1 = None

        # File: /artifact/outputs/followup/rope/source/model.py:131 in forward, code: xk = xk.view(bsz, seqlen, self.n_local_kv_heads, self.head_dim)
        view_7: "f32[2, 128, 6, 48]" = torch.ops.aten.reshape.default(view_3, [2, 128, 6, 48]);  view_3 = None

        # File: /artifact/outputs/followup/rope/run.py:20 in apply, code: z=x.float().unflatten(-1,(-1,2))
        view_13: "f32[2, 128, 6, 24, 2]" = torch.ops.aten.reshape.default(view_7, [2, 128, 6, 24, 2]);  view_7 = None

        # File: /artifact/outputs/followup/rope/run.py:21 in apply, code: a,b=z.unbind(-1)
        unbind_1 = torch.ops.aten.unbind.int(view_13, -1)
        getitem_2: "f32[2, 128, 6, 24]" = unbind_1[0]
        getitem_3: "f32[2, 128, 6, 24]" = unbind_1[1];  unbind_1 = None

        # File: /artifact/outputs/followup/rope/source/model.py:253 in forward, code: freqs_cos = self.freqs_cos[:seqlen]
        slice_1: "f32[128, 24]" = torch.ops.aten.slice.Tensor(arg2_1, 0, 0, 128);  arg2_1 = None

        # File: /artifact/outputs/followup/rope/run.py:23 in apply, code: c=freqs_cos.view(1,z.shape[1],1,z.shape[3],1)
        view_10: "f32[1, 128, 1, 24, 1]" = torch.ops.aten.reshape.default(slice_1, [1, 128, 1, 24, 1])

        # File: /artifact/outputs/followup/rope/run.py:25 in apply, code: return (z*c+rotation*s).flatten(-2).type_as(x)
        mul_2: "f32[2, 128, 6, 24, 2]" = torch.ops.aten.mul.Tensor(view_9, view_10);  view_9 = view_10 = None

        # File: /artifact/outputs/followup/rope/run.py:22 in apply, code: rotation=torch.stack((-b,a),dim=-1)
        neg: "f32[2, 128, 6, 24]" = torch.ops.aten.neg.default(getitem_1);  getitem_1 = None
        unsqueeze: "f32[2, 128, 6, 24, 1]" = torch.ops.aten.unsqueeze.default(neg, 4);  neg = None
        unsqueeze_1: "f32[2, 128, 6, 24, 1]" = torch.ops.aten.unsqueeze.default(getitem, 4);  getitem = None
        cat: "f32[2, 128, 6, 24, 2]" = torch.ops.aten.cat.default([unsqueeze, unsqueeze_1], -1);  unsqueeze = unsqueeze_1 = None

        # File: /artifact/outputs/followup/rope/source/model.py:254 in forward, code: freqs_sin = self.freqs_sin[:seqlen]
        slice_2: "f32[128, 24]" = torch.ops.aten.slice.Tensor(arg3_1, 0, 0, 128);  arg3_1 = None

        # File: /artifact/outputs/followup/rope/run.py:24 in apply, code: s=freqs_sin.view(1,z.shape[1],1,z.shape[3],1)
        view_11: "f32[1, 128, 1, 24, 1]" = torch.ops.aten.reshape.default(slice_2, [1, 128, 1, 24, 1])

        # File: /artifact/outputs/followup/rope/run.py:25 in apply, code: return (z*c+rotation*s).flatten(-2).type_as(x)
        mul_3: "f32[2, 128, 6, 24, 2]" = torch.ops.aten.mul.Tensor(cat, view_11);  cat = view_11 = None
        add_1: "f32[2, 128, 6, 24, 2]" = torch.ops.aten.add.Tensor(mul_2, mul_3);  mul_2 = mul_3 = None
        view_12: "f32[2, 128, 6, 48]" = torch.ops.aten.reshape.default(add_1, [2, 128, 6, 48]);  add_1 = None

        # File: /artifact/outputs/followup/rope/source/model.py:142 in forward, code: xq = xq.transpose(1, 2)  # (bs, n_local_heads, seqlen, head_dim)
        permute_3: "f32[2, 6, 128, 48]" = torch.ops.aten.permute.default(view_12, [0, 2, 1, 3]);  view_12 = None

        # File: /artifact/outputs/followup/rope/run.py:23 in apply, code: c=freqs_cos.view(1,z.shape[1],1,z.shape[3],1)
        view_14: "f32[1, 128, 1, 24, 1]" = torch.ops.aten.reshape.default(slice_1, [1, 128, 1, 24, 1])

        # File: /artifact/outputs/followup/rope/run.py:25 in apply, code: return (z*c+rotation*s).flatten(-2).type_as(x)
        mul_4: "f32[2, 128, 6, 24, 2]" = torch.ops.aten.mul.Tensor(view_13, view_14);  view_13 = view_14 = None

        # File: /artifact/outputs/followup/rope/run.py:22 in apply, code: rotation=torch.stack((-b,a),dim=-1)
        neg_1: "f32[2, 128, 6, 24]" = torch.ops.aten.neg.default(getitem_3);  getitem_3 = None
        unsqueeze_2: "f32[2, 128, 6, 24, 1]" = torch.ops.aten.unsqueeze.default(neg_1, 4);  neg_1 = None
        unsqueeze_3: "f32[2, 128, 6, 24, 1]" = torch.ops.aten.unsqueeze.default(getitem_2, 4);  getitem_2 = None
        cat_1: "f32[2, 128, 6, 24, 2]" = torch.ops.aten.cat.default([unsqueeze_2, unsqueeze_3], -1);  unsqueeze_2 = unsqueeze_3 = None

        # File: /artifact/outputs/followup/rope/run.py:24 in apply, code: s=freqs_sin.view(1,z.shape[1],1,z.shape[3],1)
        view_15: "f32[1, 128, 1, 24, 1]" = torch.ops.aten.reshape.default(slice_2, [1, 128, 1, 24, 1])

        # File: /artifact/outputs/followup/rope/run.py:25 in apply, code: return (z*c+rotation*s).flatten(-2).type_as(x)
        mul_5: "f32[2, 128, 6, 24, 2]" = torch.ops.aten.mul.Tensor(cat_1, view_15);  cat_1 = view_15 = None
        add_2: "f32[2, 128, 6, 24, 2]" = torch.ops.aten.add.Tensor(mul_4, mul_5);  mul_4 = mul_5 = None
        view_16: "f32[2, 128, 6, 48]" = torch.ops.aten.reshape.default(add_2, [2, 128, 6, 48]);  add_2 = None

        # File: /artifact/outputs/followup/rope/source/model.py:143 in forward, code: xk = xk.transpose(1, 2)
        permute_4: "f32[2, 6, 128, 48]" = torch.ops.aten.permute.default(view_16, [0, 2, 1, 3]);  view_16 = None

        # File: /artifact/outputs/followup/rope/source/model.py:129 in forward, code: xq, xk, xv = self.wq(x), self.wk(x), self.wv(x)
        view_4: "f32[256, 288]" = torch.ops.aten.reshape.default(mul_1, [256, 288]);  mul_1 = None
        permute_2: "f32[288, 288]" = torch.ops.aten.permute.default(arg7_1, [1, 0]);  arg7_1 = None
        mm_2: "f32[256, 288]" = torch.ops.aten.mm.default(view_4, permute_2);  view_4 = permute_2 = None
        view_5: "f32[2, 128, 288]" = torch.ops.aten.reshape.default(mm_2, [2, 128, 288]);  mm_2 = None

        # File: /artifact/outputs/followup/rope/source/model.py:132 in forward, code: xv = xv.view(bsz, seqlen, self.n_local_kv_heads, self.head_dim)
        view_8: "f32[2, 128, 6, 48]" = torch.ops.aten.reshape.default(view_5, [2, 128, 6, 48]);  view_5 = None

        # File: /artifact/outputs/followup/rope/source/model.py:144 in forward, code: xv = xv.transpose(1, 2)
        permute_5: "f32[2, 6, 128, 48]" = torch.ops.aten.permute.default(view_8, [0, 2, 1, 3]);  view_8 = None

        # File: /artifact/outputs/followup/rope/source/model.py:148 in forward, code: output = torch.nn.functional.scaled_dot_product_attention(xq, xk, xv, attn_mask=None, dropout_p=self.dropout if self.training else 0.0, is_causal=True)
        _scaled_dot_product_efficient_attention = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_3, permute_4, permute_5, None, False, 0.0, True);  permute_3 = permute_4 = permute_5 = None
        getitem_4: "f32[2, 6, 128, 48]" = _scaled_dot_product_efficient_attention[0];  _scaled_dot_product_efficient_attention = None

        # File: /artifact/outputs/followup/rope/source/model.py:159 in forward, code: output = output.transpose(1, 2).contiguous().view(bsz, seqlen, -1)
        permute_6: "f32[2, 128, 6, 48]" = torch.ops.aten.permute.default(getitem_4, [0, 2, 1, 3]);  getitem_4 = None
        view_17: "f32[2, 128, 288]" = torch.ops.aten.reshape.default(permute_6, [2, 128, -1]);  permute_6 = None

        # File: /artifact/outputs/followup/rope/source/model.py:162 in forward, code: output = self.wo(output)
        view_18: "f32[256, 288]" = torch.ops.aten.reshape.default(view_17, [256, 288]);  view_17 = None
        permute_7: "f32[288, 288]" = torch.ops.aten.permute.default(arg8_1, [1, 0]);  arg8_1 = None
        mm_3: "f32[256, 288]" = torch.ops.aten.mm.default(view_18, permute_7);  view_18 = permute_7 = None
        view_19: "f32[2, 128, 288]" = torch.ops.aten.reshape.default(mm_3, [2, 128, 288]);  mm_3 = None

        # File: /artifact/outputs/followup/rope/source/model.py:201 in forward, code: h = x + self.attention.forward(self.attention_norm(x), freqs_cos, freqs_sin)
        add_3: "f32[2, 128, 288]" = torch.ops.aten.add.Tensor(embedding, view_19);  embedding = view_19 = None

        # File: /artifact/outputs/followup/rope/source/model.py:34 in _norm, code: return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        pow_2: "f32[2, 128, 288]" = torch.ops.aten.pow.Tensor_Scalar(add_3, 2)
        mean_1: "f32[2, 128, 1]" = torch.ops.aten.mean.dim(pow_2, [-1], True);  pow_2 = None
        add_4: "f32[2, 128, 1]" = torch.ops.aten.add.Tensor(mean_1, 1e-05);  mean_1 = None
        rsqrt_1: "f32[2, 128, 1]" = torch.ops.aten.rsqrt.default(add_4);  add_4 = None
        mul_6: "f32[2, 128, 288]" = torch.ops.aten.mul.Tensor(add_3, rsqrt_1);  rsqrt_1 = None

        # File: /artifact/outputs/followup/rope/source/model.py:38 in forward, code: return output * self.weight
        mul_7: "f32[2, 128, 288]" = torch.ops.aten.mul.Tensor(mul_6, arg9_1);  mul_6 = arg9_1 = None

        # File: /artifact/outputs/followup/rope/source/model.py:180 in forward, code: return self.dropout(self.w2(F.silu(self.w1(x)) * self.w3(x)))
        view_20: "f32[256, 288]" = torch.ops.aten.reshape.default(mul_7, [256, 288])
        permute_8: "f32[288, 768]" = torch.ops.aten.permute.default(arg10_1, [1, 0]);  arg10_1 = None
        mm_4: "f32[256, 768]" = torch.ops.aten.mm.default(view_20, permute_8);  view_20 = permute_8 = None
        view_21: "f32[2, 128, 768]" = torch.ops.aten.reshape.default(mm_4, [2, 128, 768]);  mm_4 = None
        neg_2: "f32[2, 128, 768]" = torch.ops.aten.neg.default(view_21)
        exp: "f32[2, 128, 768]" = torch.ops.aten.exp.default(neg_2);  neg_2 = None
        add_5: "f32[2, 128, 768]" = torch.ops.aten.add.Tensor(exp, 1);  exp = None
        div: "f32[2, 128, 768]" = torch.ops.aten.div.Tensor(view_21, add_5);  view_21 = add_5 = None
        view_22: "f32[256, 288]" = torch.ops.aten.reshape.default(mul_7, [256, 288]);  mul_7 = None
        permute_9: "f32[288, 768]" = torch.ops.aten.permute.default(arg11_1, [1, 0]);  arg11_1 = None
        mm_5: "f32[256, 768]" = torch.ops.aten.mm.default(view_22, permute_9);  view_22 = permute_9 = None
        view_23: "f32[2, 128, 768]" = torch.ops.aten.reshape.default(mm_5, [2, 128, 768]);  mm_5 = None
        mul_8: "f32[2, 128, 768]" = torch.ops.aten.mul.Tensor(div, view_23);  div = view_23 = None
        view_24: "f32[256, 768]" = torch.ops.aten.reshape.default(mul_8, [256, 768]);  mul_8 = None
        permute_10: "f32[768, 288]" = torch.ops.aten.permute.default(arg12_1, [1, 0]);  arg12_1 = None
        mm_6: "f32[256, 288]" = torch.ops.aten.mm.default(view_24, permute_10);  view_24 = permute_10 = None
        view_25: "f32[2, 128, 288]" = torch.ops.aten.reshape.default(mm_6, [2, 128, 288]);  mm_6 = None

        # File: /artifact/outputs/followup/rope/source/model.py:202 in forward, code: out = h + self.feed_forward.forward(self.ffn_norm(h))
        add_6: "f32[2, 128, 288]" = torch.ops.aten.add.Tensor(add_3, view_25);  add_3 = view_25 = None

        # File: /artifact/outputs/followup/rope/source/model.py:34 in _norm, code: return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        pow_3: "f32[2, 128, 288]" = torch.ops.aten.pow.Tensor_Scalar(add_6, 2)
        mean_2: "f32[2, 128, 1]" = torch.ops.aten.mean.dim(pow_3, [-1], True);  pow_3 = None
        add_7: "f32[2, 128, 1]" = torch.ops.aten.add.Tensor(mean_2, 1e-05);  mean_2 = None
        rsqrt_2: "f32[2, 128, 1]" = torch.ops.aten.rsqrt.default(add_7);  add_7 = None
        mul_9: "f32[2, 128, 288]" = torch.ops.aten.mul.Tensor(add_6, rsqrt_2);  rsqrt_2 = None

        # File: /artifact/outputs/followup/rope/source/model.py:38 in forward, code: return output * self.weight
        mul_10: "f32[2, 128, 288]" = torch.ops.aten.mul.Tensor(mul_9, arg13_1);  mul_9 = arg13_1 = None

        # File: /artifact/outputs/followup/rope/source/model.py:129 in forward, code: xq, xk, xv = self.wq(x), self.wk(x), self.wv(x)
        view_26: "f32[256, 288]" = torch.ops.aten.reshape.default(mul_10, [256, 288])
        permute_11: "f32[288, 288]" = torch.ops.aten.permute.default(arg14_1, [1, 0]);  arg14_1 = None
        mm_7: "f32[256, 288]" = torch.ops.aten.mm.default(view_26, permute_11);  view_26 = permute_11 = None
        view_27: "f32[2, 128, 288]" = torch.ops.aten.reshape.default(mm_7, [2, 128, 288]);  mm_7 = None

        # File: /artifact/outputs/followup/rope/source/model.py:130 in forward, code: xq = xq.view(bsz, seqlen, self.n_local_heads, self.head_dim)
        view_32: "f32[2, 128, 6, 48]" = torch.ops.aten.reshape.default(view_27, [2, 128, 6, 48]);  view_27 = None

        # File: /artifact/outputs/followup/rope/source/model.py:64 in apply_rotary_emb, code: xq_r, xq_i = xq.float().reshape(xq.shape[:-1] + (-1, 2)).unbind(-1)
        view_35: "f32[2, 128, 6, 24, 2]" = torch.ops.aten.reshape.default(view_32, [2, 128, 6, -1, 2]);  view_32 = None
        unbind_2 = torch.ops.aten.unbind.int(view_35, -1);  view_35 = None
        getitem_8: "f32[2, 128, 6, 24]" = unbind_2[0]
        getitem_9: "f32[2, 128, 6, 24]" = unbind_2[1];  unbind_2 = None

        # File: /artifact/outputs/followup/rope/source/model.py:129 in forward, code: xq, xk, xv = self.wq(x), self.wk(x), self.wv(x)
        view_28: "f32[256, 288]" = torch.ops.aten.reshape.default(mul_10, [256, 288])
        permute_12: "f32[288, 288]" = torch.ops.aten.permute.default(arg15_1, [1, 0]);  arg15_1 = None
        mm_8: "f32[256, 288]" = torch.ops.aten.mm.default(view_28, permute_12);  view_28 = permute_12 = None
        view_29: "f32[2, 128, 288]" = torch.ops.aten.reshape.default(mm_8, [2, 128, 288]);  mm_8 = None

        # File: /artifact/outputs/followup/rope/source/model.py:131 in forward, code: xk = xk.view(bsz, seqlen, self.n_local_kv_heads, self.head_dim)
        view_33: "f32[2, 128, 6, 48]" = torch.ops.aten.reshape.default(view_29, [2, 128, 6, 48]);  view_29 = None

        # File: /artifact/outputs/followup/rope/source/model.py:65 in apply_rotary_emb, code: xk_r, xk_i = xk.float().reshape(xk.shape[:-1] + (-1, 2)).unbind(-1)
        view_36: "f32[2, 128, 6, 24, 2]" = torch.ops.aten.reshape.default(view_33, [2, 128, 6, -1, 2]);  view_33 = None
        unbind_3 = torch.ops.aten.unbind.int(view_36, -1);  view_36 = None
        getitem_10: "f32[2, 128, 6, 24]" = unbind_3[0]
        getitem_11: "f32[2, 128, 6, 24]" = unbind_3[1];  unbind_3 = None

        # File: /artifact/outputs/followup/rope/source/model.py:54 in reshape_for_broadcast, code: return freqs_cis.view(shape)
        view_37: "f32[1, 128, 1, 24]" = torch.ops.aten.reshape.default(slice_1, [1, 128, 1, 24])

        # File: /artifact/outputs/followup/rope/source/model.py:72 in apply_rotary_emb, code: xq_out_r = xq_r * freqs_cos - xq_i * freqs_sin
        mul_11: "f32[2, 128, 6, 24]" = torch.ops.aten.mul.Tensor(getitem_8, view_37)

        # File: /artifact/outputs/followup/rope/source/model.py:54 in reshape_for_broadcast, code: return freqs_cis.view(shape)
        view_38: "f32[1, 128, 1, 24]" = torch.ops.aten.reshape.default(slice_2, [1, 128, 1, 24])

        # File: /artifact/outputs/followup/rope/source/model.py:72 in apply_rotary_emb, code: xq_out_r = xq_r * freqs_cos - xq_i * freqs_sin
        mul_12: "f32[2, 128, 6, 24]" = torch.ops.aten.mul.Tensor(getitem_9, view_38)
        sub: "f32[2, 128, 6, 24]" = torch.ops.aten.sub.Tensor(mul_11, mul_12);  mul_11 = mul_12 = None

        # File: /artifact/outputs/followup/rope/source/model.py:78 in apply_rotary_emb, code: xq_out = torch.stack([xq_out_r, xq_out_i], dim=-1).flatten(3)
        unsqueeze_4: "f32[2, 128, 6, 24, 1]" = torch.ops.aten.unsqueeze.default(sub, 4);  sub = None

        # File: /artifact/outputs/followup/rope/source/model.py:73 in apply_rotary_emb, code: xq_out_i = xq_r * freqs_sin + xq_i * freqs_cos
        mul_13: "f32[2, 128, 6, 24]" = torch.ops.aten.mul.Tensor(getitem_8, view_38);  getitem_8 = None
        mul_14: "f32[2, 128, 6, 24]" = torch.ops.aten.mul.Tensor(getitem_9, view_37);  getitem_9 = None
        add_8: "f32[2, 128, 6, 24]" = torch.ops.aten.add.Tensor(mul_13, mul_14);  mul_13 = mul_14 = None

        # File: /artifact/outputs/followup/rope/source/model.py:78 in apply_rotary_emb, code: xq_out = torch.stack([xq_out_r, xq_out_i], dim=-1).flatten(3)
        unsqueeze_5: "f32[2, 128, 6, 24, 1]" = torch.ops.aten.unsqueeze.default(add_8, 4);  add_8 = None
        cat_2: "f32[2, 128, 6, 24, 2]" = torch.ops.aten.cat.default([unsqueeze_4, unsqueeze_5], -1);  unsqueeze_4 = unsqueeze_5 = None
        view_39: "f32[2, 128, 6, 48]" = torch.ops.aten.reshape.default(cat_2, [2, 128, 6, 48]);  cat_2 = None

        # File: /artifact/outputs/followup/rope/source/model.py:142 in forward, code: xq = xq.transpose(1, 2)  # (bs, n_local_heads, seqlen, head_dim)
        permute_14: "f32[2, 6, 128, 48]" = torch.ops.aten.permute.default(view_39, [0, 2, 1, 3]);  view_39 = None

        # File: /artifact/outputs/followup/rope/source/model.py:74 in apply_rotary_emb, code: xk_out_r = xk_r * freqs_cos - xk_i * freqs_sin
        mul_15: "f32[2, 128, 6, 24]" = torch.ops.aten.mul.Tensor(getitem_10, view_37)
        mul_16: "f32[2, 128, 6, 24]" = torch.ops.aten.mul.Tensor(getitem_11, view_38)
        sub_1: "f32[2, 128, 6, 24]" = torch.ops.aten.sub.Tensor(mul_15, mul_16);  mul_15 = mul_16 = None

        # File: /artifact/outputs/followup/rope/source/model.py:79 in apply_rotary_emb, code: xk_out = torch.stack([xk_out_r, xk_out_i], dim=-1).flatten(3)
        unsqueeze_6: "f32[2, 128, 6, 24, 1]" = torch.ops.aten.unsqueeze.default(sub_1, 4);  sub_1 = None

        # File: /artifact/outputs/followup/rope/source/model.py:75 in apply_rotary_emb, code: xk_out_i = xk_r * freqs_sin + xk_i * freqs_cos
        mul_17: "f32[2, 128, 6, 24]" = torch.ops.aten.mul.Tensor(getitem_10, view_38);  getitem_10 = view_38 = None
        mul_18: "f32[2, 128, 6, 24]" = torch.ops.aten.mul.Tensor(getitem_11, view_37);  getitem_11 = view_37 = None
        add_9: "f32[2, 128, 6, 24]" = torch.ops.aten.add.Tensor(mul_17, mul_18);  mul_17 = mul_18 = None

        # File: /artifact/outputs/followup/rope/source/model.py:79 in apply_rotary_emb, code: xk_out = torch.stack([xk_out_r, xk_out_i], dim=-1).flatten(3)
        unsqueeze_7: "f32[2, 128, 6, 24, 1]" = torch.ops.aten.unsqueeze.default(add_9, 4);  add_9 = None
        cat_3: "f32[2, 128, 6, 24, 2]" = torch.ops.aten.cat.default([unsqueeze_6, unsqueeze_7], -1);  unsqueeze_6 = unsqueeze_7 = None
        view_40: "f32[2, 128, 6, 48]" = torch.ops.aten.reshape.default(cat_3, [2, 128, 6, 48]);  cat_3 = None

        # File: /artifact/outputs/followup/rope/source/model.py:143 in forward, code: xk = xk.transpose(1, 2)
        permute_15: "f32[2, 6, 128, 48]" = torch.ops.aten.permute.default(view_40, [0, 2, 1, 3]);  view_40 = None

        # File: /artifact/outputs/followup/rope/source/model.py:129 in forward, code: xq, xk, xv = self.wq(x), self.wk(x), self.wv(x)
        view_30: "f32[256, 288]" = torch.ops.aten.reshape.default(mul_10, [256, 288]);  mul_10 = None
        permute_13: "f32[288, 288]" = torch.ops.aten.permute.default(arg16_1, [1, 0]);  arg16_1 = None
        mm_9: "f32[256, 288]" = torch.ops.aten.mm.default(view_30, permute_13);  view_30 = permute_13 = None
        view_31: "f32[2, 128, 288]" = torch.ops.aten.reshape.default(mm_9, [2, 128, 288]);  mm_9 = None

        # File: /artifact/outputs/followup/rope/source/model.py:132 in forward, code: xv = xv.view(bsz, seqlen, self.n_local_kv_heads, self.head_dim)
        view_34: "f32[2, 128, 6, 48]" = torch.ops.aten.reshape.default(view_31, [2, 128, 6, 48]);  view_31 = None

        # File: /artifact/outputs/followup/rope/source/model.py:144 in forward, code: xv = xv.transpose(1, 2)
        permute_16: "f32[2, 6, 128, 48]" = torch.ops.aten.permute.default(view_34, [0, 2, 1, 3]);  view_34 = None

        # File: /artifact/outputs/followup/rope/source/model.py:148 in forward, code: output = torch.nn.functional.scaled_dot_product_attention(xq, xk, xv, attn_mask=None, dropout_p=self.dropout if self.training else 0.0, is_causal=True)
        _scaled_dot_product_efficient_attention_1 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_14, permute_15, permute_16, None, False, 0.0, True);  permute_14 = permute_15 = permute_16 = None
        getitem_12: "f32[2, 6, 128, 48]" = _scaled_dot_product_efficient_attention_1[0];  _scaled_dot_product_efficient_attention_1 = None

        # File: /artifact/outputs/followup/rope/source/model.py:159 in forward, code: output = output.transpose(1, 2).contiguous().view(bsz, seqlen, -1)
        permute_17: "f32[2, 128, 6, 48]" = torch.ops.aten.permute.default(getitem_12, [0, 2, 1, 3]);  getitem_12 = None
        view_41: "f32[2, 128, 288]" = torch.ops.aten.reshape.default(permute_17, [2, 128, -1]);  permute_17 = None

        # File: /artifact/outputs/followup/rope/source/model.py:162 in forward, code: output = self.wo(output)
        view_42: "f32[256, 288]" = torch.ops.aten.reshape.default(view_41, [256, 288]);  view_41 = None
        permute_18: "f32[288, 288]" = torch.ops.aten.permute.default(arg17_1, [1, 0]);  arg17_1 = None
        mm_10: "f32[256, 288]" = torch.ops.aten.mm.default(view_42, permute_18);  view_42 = permute_18 = None
        view_43: "f32[2, 128, 288]" = torch.ops.aten.reshape.default(mm_10, [2, 128, 288]);  mm_10 = None

        # File: /artifact/outputs/followup/rope/source/model.py:201 in forward, code: h = x + self.attention.forward(self.attention_norm(x), freqs_cos, freqs_sin)
        add_10: "f32[2, 128, 288]" = torch.ops.aten.add.Tensor(add_6, view_43);  add_6 = view_43 = None

        # File: /artifact/outputs/followup/rope/source/model.py:34 in _norm, code: return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        pow_4: "f32[2, 128, 288]" = torch.ops.aten.pow.Tensor_Scalar(add_10, 2)
        mean_3: "f32[2, 128, 1]" = torch.ops.aten.mean.dim(pow_4, [-1], True);  pow_4 = None
        add_11: "f32[2, 128, 1]" = torch.ops.aten.add.Tensor(mean_3, 1e-05);  mean_3 = None
        rsqrt_3: "f32[2, 128, 1]" = torch.ops.aten.rsqrt.default(add_11);  add_11 = None
        mul_19: "f32[2, 128, 288]" = torch.ops.aten.mul.Tensor(add_10, rsqrt_3);  rsqrt_3 = None

        # File: /artifact/outputs/followup/rope/source/model.py:38 in forward, code: return output * self.weight
        mul_20: "f32[2, 128, 288]" = torch.ops.aten.mul.Tensor(mul_19, arg18_1);  mul_19 = arg18_1 = None

        # File: /artifact/outputs/followup/rope/source/model.py:180 in forward, code: return self.dropout(self.w2(F.silu(self.w1(x)) * self.w3(x)))
        view_44: "f32[256, 288]" = torch.ops.aten.reshape.default(mul_20, [256, 288])
        permute_19: "f32[288, 768]" = torch.ops.aten.permute.default(arg19_1, [1, 0]);  arg19_1 = None
        mm_11: "f32[256, 768]" = torch.ops.aten.mm.default(view_44, permute_19);  view_44 = permute_19 = None
        view_45: "f32[2, 128, 768]" = torch.ops.aten.reshape.default(mm_11, [2, 128, 768]);  mm_11 = None
        neg_3: "f32[2, 128, 768]" = torch.ops.aten.neg.default(view_45)
        exp_1: "f32[2, 128, 768]" = torch.ops.aten.exp.default(neg_3);  neg_3 = None
        add_12: "f32[2, 128, 768]" = torch.ops.aten.add.Tensor(exp_1, 1);  exp_1 = None
        div_1: "f32[2, 128, 768]" = torch.ops.aten.div.Tensor(view_45, add_12);  view_45 = add_12 = None
        view_46: "f32[256, 288]" = torch.ops.aten.reshape.default(mul_20, [256, 288]);  mul_20 = None
        permute_20: "f32[288, 768]" = torch.ops.aten.permute.default(arg20_1, [1, 0]);  arg20_1 = None
        mm_12: "f32[256, 768]" = torch.ops.aten.mm.default(view_46, permute_20);  view_46 = permute_20 = None
        view_47: "f32[2, 128, 768]" = torch.ops.aten.reshape.default(mm_12, [2, 128, 768]);  mm_12 = None
        mul_21: "f32[2, 128, 768]" = torch.ops.aten.mul.Tensor(div_1, view_47);  div_1 = view_47 = None
        view_48: "f32[256, 768]" = torch.ops.aten.reshape.default(mul_21, [256, 768]);  mul_21 = None
        permute_21: "f32[768, 288]" = torch.ops.aten.permute.default(arg21_1, [1, 0]);  arg21_1 = None
        mm_13: "f32[256, 288]" = torch.ops.aten.mm.default(view_48, permute_21);  view_48 = permute_21 = None
        view_49: "f32[2, 128, 288]" = torch.ops.aten.reshape.default(mm_13, [2, 128, 288]);  mm_13 = None

        # File: /artifact/outputs/followup/rope/source/model.py:202 in forward, code: out = h + self.feed_forward.forward(self.ffn_norm(h))
        add_13: "f32[2, 128, 288]" = torch.ops.aten.add.Tensor(add_10, view_49);  add_10 = view_49 = None

        # File: /artifact/outputs/followup/rope/source/model.py:34 in _norm, code: return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        pow_5: "f32[2, 128, 288]" = torch.ops.aten.pow.Tensor_Scalar(add_13, 2)
        mean_4: "f32[2, 128, 1]" = torch.ops.aten.mean.dim(pow_5, [-1], True);  pow_5 = None
        add_14: "f32[2, 128, 1]" = torch.ops.aten.add.Tensor(mean_4, 1e-05);  mean_4 = None
        rsqrt_4: "f32[2, 128, 1]" = torch.ops.aten.rsqrt.default(add_14);  add_14 = None
        mul_22: "f32[2, 128, 288]" = torch.ops.aten.mul.Tensor(add_13, rsqrt_4);  rsqrt_4 = None

        # File: /artifact/outputs/followup/rope/source/model.py:38 in forward, code: return output * self.weight
        mul_23: "f32[2, 128, 288]" = torch.ops.aten.mul.Tensor(mul_22, arg22_1);  mul_22 = arg22_1 = None

        # File: /artifact/outputs/followup/rope/source/model.py:129 in forward, code: xq, xk, xv = self.wq(x), self.wk(x), self.wv(x)
        view_50: "f32[256, 288]" = torch.ops.aten.reshape.default(mul_23, [256, 288])
        permute_22: "f32[288, 288]" = torch.ops.aten.permute.default(arg23_1, [1, 0]);  arg23_1 = None
        mm_14: "f32[256, 288]" = torch.ops.aten.mm.default(view_50, permute_22);  view_50 = permute_22 = None
        view_51: "f32[2, 128, 288]" = torch.ops.aten.reshape.default(mm_14, [2, 128, 288]);  mm_14 = None

        # File: /artifact/outputs/followup/rope/source/model.py:130 in forward, code: xq = xq.view(bsz, seqlen, self.n_local_heads, self.head_dim)
        view_56: "f32[2, 128, 6, 48]" = torch.ops.aten.reshape.default(view_51, [2, 128, 6, 48]);  view_51 = None

        # File: /artifact/outputs/followup/rope/source/model.py:64 in apply_rotary_emb, code: xq_r, xq_i = xq.float().reshape(xq.shape[:-1] + (-1, 2)).unbind(-1)
        view_59: "f32[2, 128, 6, 24, 2]" = torch.ops.aten.reshape.default(view_56, [2, 128, 6, -1, 2]);  view_56 = None
        unbind_4 = torch.ops.aten.unbind.int(view_59, -1);  view_59 = None
        getitem_16: "f32[2, 128, 6, 24]" = unbind_4[0]
        getitem_17: "f32[2, 128, 6, 24]" = unbind_4[1];  unbind_4 = None

        # File: /artifact/outputs/followup/rope/source/model.py:129 in forward, code: xq, xk, xv = self.wq(x), self.wk(x), self.wv(x)
        view_52: "f32[256, 288]" = torch.ops.aten.reshape.default(mul_23, [256, 288])
        permute_23: "f32[288, 288]" = torch.ops.aten.permute.default(arg24_1, [1, 0]);  arg24_1 = None
        mm_15: "f32[256, 288]" = torch.ops.aten.mm.default(view_52, permute_23);  view_52 = permute_23 = None
        view_53: "f32[2, 128, 288]" = torch.ops.aten.reshape.default(mm_15, [2, 128, 288]);  mm_15 = None

        # File: /artifact/outputs/followup/rope/source/model.py:131 in forward, code: xk = xk.view(bsz, seqlen, self.n_local_kv_heads, self.head_dim)
        view_57: "f32[2, 128, 6, 48]" = torch.ops.aten.reshape.default(view_53, [2, 128, 6, 48]);  view_53 = None

        # File: /artifact/outputs/followup/rope/source/model.py:65 in apply_rotary_emb, code: xk_r, xk_i = xk.float().reshape(xk.shape[:-1] + (-1, 2)).unbind(-1)
        view_60: "f32[2, 128, 6, 24, 2]" = torch.ops.aten.reshape.default(view_57, [2, 128, 6, -1, 2]);  view_57 = None
        unbind_5 = torch.ops.aten.unbind.int(view_60, -1);  view_60 = None
        getitem_18: "f32[2, 128, 6, 24]" = unbind_5[0]
        getitem_19: "f32[2, 128, 6, 24]" = unbind_5[1];  unbind_5 = None

        # File: /artifact/outputs/followup/rope/source/model.py:54 in reshape_for_broadcast, code: return freqs_cis.view(shape)
        view_61: "f32[1, 128, 1, 24]" = torch.ops.aten.reshape.default(slice_1, [1, 128, 1, 24])

        # File: /artifact/outputs/followup/rope/source/model.py:72 in apply_rotary_emb, code: xq_out_r = xq_r * freqs_cos - xq_i * freqs_sin
        mul_24: "f32[2, 128, 6, 24]" = torch.ops.aten.mul.Tensor(getitem_16, view_61)

        # File: /artifact/outputs/followup/rope/source/model.py:54 in reshape_for_broadcast, code: return freqs_cis.view(shape)
        view_62: "f32[1, 128, 1, 24]" = torch.ops.aten.reshape.default(slice_2, [1, 128, 1, 24])

        # File: /artifact/outputs/followup/rope/source/model.py:72 in apply_rotary_emb, code: xq_out_r = xq_r * freqs_cos - xq_i * freqs_sin
        mul_25: "f32[2, 128, 6, 24]" = torch.ops.aten.mul.Tensor(getitem_17, view_62)
        sub_2: "f32[2, 128, 6, 24]" = torch.ops.aten.sub.Tensor(mul_24, mul_25);  mul_24 = mul_25 = None

        # File: /artifact/outputs/followup/rope/source/model.py:78 in apply_rotary_emb, code: xq_out = torch.stack([xq_out_r, xq_out_i], dim=-1).flatten(3)
        unsqueeze_8: "f32[2, 128, 6, 24, 1]" = torch.ops.aten.unsqueeze.default(sub_2, 4);  sub_2 = None

        # File: /artifact/outputs/followup/rope/source/model.py:73 in apply_rotary_emb, code: xq_out_i = xq_r * freqs_sin + xq_i * freqs_cos
        mul_26: "f32[2, 128, 6, 24]" = torch.ops.aten.mul.Tensor(getitem_16, view_62);  getitem_16 = None
        mul_27: "f32[2, 128, 6, 24]" = torch.ops.aten.mul.Tensor(getitem_17, view_61);  getitem_17 = None
        add_15: "f32[2, 128, 6, 24]" = torch.ops.aten.add.Tensor(mul_26, mul_27);  mul_26 = mul_27 = None

        # File: /artifact/outputs/followup/rope/source/model.py:78 in apply_rotary_emb, code: xq_out = torch.stack([xq_out_r, xq_out_i], dim=-1).flatten(3)
        unsqueeze_9: "f32[2, 128, 6, 24, 1]" = torch.ops.aten.unsqueeze.default(add_15, 4);  add_15 = None
        cat_4: "f32[2, 128, 6, 24, 2]" = torch.ops.aten.cat.default([unsqueeze_8, unsqueeze_9], -1);  unsqueeze_8 = unsqueeze_9 = None
        view_63: "f32[2, 128, 6, 48]" = torch.ops.aten.reshape.default(cat_4, [2, 128, 6, 48]);  cat_4 = None

        # File: /artifact/outputs/followup/rope/source/model.py:142 in forward, code: xq = xq.transpose(1, 2)  # (bs, n_local_heads, seqlen, head_dim)
        permute_25: "f32[2, 6, 128, 48]" = torch.ops.aten.permute.default(view_63, [0, 2, 1, 3]);  view_63 = None

        # File: /artifact/outputs/followup/rope/source/model.py:74 in apply_rotary_emb, code: xk_out_r = xk_r * freqs_cos - xk_i * freqs_sin
        mul_28: "f32[2, 128, 6, 24]" = torch.ops.aten.mul.Tensor(getitem_18, view_61)
        mul_29: "f32[2, 128, 6, 24]" = torch.ops.aten.mul.Tensor(getitem_19, view_62)
        sub_3: "f32[2, 128, 6, 24]" = torch.ops.aten.sub.Tensor(mul_28, mul_29);  mul_28 = mul_29 = None

        # File: /artifact/outputs/followup/rope/source/model.py:79 in apply_rotary_emb, code: xk_out = torch.stack([xk_out_r, xk_out_i], dim=-1).flatten(3)
        unsqueeze_10: "f32[2, 128, 6, 24, 1]" = torch.ops.aten.unsqueeze.default(sub_3, 4);  sub_3 = None

        # File: /artifact/outputs/followup/rope/source/model.py:75 in apply_rotary_emb, code: xk_out_i = xk_r * freqs_sin + xk_i * freqs_cos
        mul_30: "f32[2, 128, 6, 24]" = torch.ops.aten.mul.Tensor(getitem_18, view_62);  getitem_18 = view_62 = None
        mul_31: "f32[2, 128, 6, 24]" = torch.ops.aten.mul.Tensor(getitem_19, view_61);  getitem_19 = view_61 = None
        add_16: "f32[2, 128, 6, 24]" = torch.ops.aten.add.Tensor(mul_30, mul_31);  mul_30 = mul_31 = None

        # File: /artifact/outputs/followup/rope/source/model.py:79 in apply_rotary_emb, code: xk_out = torch.stack([xk_out_r, xk_out_i], dim=-1).flatten(3)
        unsqueeze_11: "f32[2, 128, 6, 24, 1]" = torch.ops.aten.unsqueeze.default(add_16, 4);  add_16 = None
        cat_5: "f32[2, 128, 6, 24, 2]" = torch.ops.aten.cat.default([unsqueeze_10, unsqueeze_11], -1);  unsqueeze_10 = unsqueeze_11 = None
        view_64: "f32[2, 128, 6, 48]" = torch.ops.aten.reshape.default(cat_5, [2, 128, 6, 48]);  cat_5 = None

        # File: /artifact/outputs/followup/rope/source/model.py:143 in forward, code: xk = xk.transpose(1, 2)
        permute_26: "f32[2, 6, 128, 48]" = torch.ops.aten.permute.default(view_64, [0, 2, 1, 3]);  view_64 = None

        # File: /artifact/outputs/followup/rope/source/model.py:129 in forward, code: xq, xk, xv = self.wq(x), self.wk(x), self.wv(x)
        view_54: "f32[256, 288]" = torch.ops.aten.reshape.default(mul_23, [256, 288]);  mul_23 = None
        permute_24: "f32[288, 288]" = torch.ops.aten.permute.default(arg25_1, [1, 0]);  arg25_1 = None
        mm_16: "f32[256, 288]" = torch.ops.aten.mm.default(view_54, permute_24);  view_54 = permute_24 = None
        view_55: "f32[2, 128, 288]" = torch.ops.aten.reshape.default(mm_16, [2, 128, 288]);  mm_16 = None

        # File: /artifact/outputs/followup/rope/source/model.py:132 in forward, code: xv = xv.view(bsz, seqlen, self.n_local_kv_heads, self.head_dim)
        view_58: "f32[2, 128, 6, 48]" = torch.ops.aten.reshape.default(view_55, [2, 128, 6, 48]);  view_55 = None

        # File: /artifact/outputs/followup/rope/source/model.py:144 in forward, code: xv = xv.transpose(1, 2)
        permute_27: "f32[2, 6, 128, 48]" = torch.ops.aten.permute.default(view_58, [0, 2, 1, 3]);  view_58 = None

        # File: /artifact/outputs/followup/rope/source/model.py:148 in forward, code: output = torch.nn.functional.scaled_dot_product_attention(xq, xk, xv, attn_mask=None, dropout_p=self.dropout if self.training else 0.0, is_causal=True)
        _scaled_dot_product_efficient_attention_2 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_25, permute_26, permute_27, None, False, 0.0, True);  permute_25 = permute_26 = permute_27 = None
        getitem_20: "f32[2, 6, 128, 48]" = _scaled_dot_product_efficient_attention_2[0];  _scaled_dot_product_efficient_attention_2 = None

        # File: /artifact/outputs/followup/rope/source/model.py:159 in forward, code: output = output.transpose(1, 2).contiguous().view(bsz, seqlen, -1)
        permute_28: "f32[2, 128, 6, 48]" = torch.ops.aten.permute.default(getitem_20, [0, 2, 1, 3]);  getitem_20 = None
        view_65: "f32[2, 128, 288]" = torch.ops.aten.reshape.default(permute_28, [2, 128, -1]);  permute_28 = None

        # File: /artifact/outputs/followup/rope/source/model.py:162 in forward, code: output = self.wo(output)
        view_66: "f32[256, 288]" = torch.ops.aten.reshape.default(view_65, [256, 288]);  view_65 = None
        permute_29: "f32[288, 288]" = torch.ops.aten.permute.default(arg26_1, [1, 0]);  arg26_1 = None
        mm_17: "f32[256, 288]" = torch.ops.aten.mm.default(view_66, permute_29);  view_66 = permute_29 = None
        view_67: "f32[2, 128, 288]" = torch.ops.aten.reshape.default(mm_17, [2, 128, 288]);  mm_17 = None

        # File: /artifact/outputs/followup/rope/source/model.py:201 in forward, code: h = x + self.attention.forward(self.attention_norm(x), freqs_cos, freqs_sin)
        add_17: "f32[2, 128, 288]" = torch.ops.aten.add.Tensor(add_13, view_67);  add_13 = view_67 = None

        # File: /artifact/outputs/followup/rope/source/model.py:34 in _norm, code: return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        pow_6: "f32[2, 128, 288]" = torch.ops.aten.pow.Tensor_Scalar(add_17, 2)
        mean_5: "f32[2, 128, 1]" = torch.ops.aten.mean.dim(pow_6, [-1], True);  pow_6 = None
        add_18: "f32[2, 128, 1]" = torch.ops.aten.add.Tensor(mean_5, 1e-05);  mean_5 = None
        rsqrt_5: "f32[2, 128, 1]" = torch.ops.aten.rsqrt.default(add_18);  add_18 = None
        mul_32: "f32[2, 128, 288]" = torch.ops.aten.mul.Tensor(add_17, rsqrt_5);  rsqrt_5 = None

        # File: /artifact/outputs/followup/rope/source/model.py:38 in forward, code: return output * self.weight
        mul_33: "f32[2, 128, 288]" = torch.ops.aten.mul.Tensor(mul_32, arg27_1);  mul_32 = arg27_1 = None

        # File: /artifact/outputs/followup/rope/source/model.py:180 in forward, code: return self.dropout(self.w2(F.silu(self.w1(x)) * self.w3(x)))
        view_68: "f32[256, 288]" = torch.ops.aten.reshape.default(mul_33, [256, 288])
        permute_30: "f32[288, 768]" = torch.ops.aten.permute.default(arg28_1, [1, 0]);  arg28_1 = None
        mm_18: "f32[256, 768]" = torch.ops.aten.mm.default(view_68, permute_30);  view_68 = permute_30 = None
        view_69: "f32[2, 128, 768]" = torch.ops.aten.reshape.default(mm_18, [2, 128, 768]);  mm_18 = None
        neg_4: "f32[2, 128, 768]" = torch.ops.aten.neg.default(view_69)
        exp_2: "f32[2, 128, 768]" = torch.ops.aten.exp.default(neg_4);  neg_4 = None
        add_19: "f32[2, 128, 768]" = torch.ops.aten.add.Tensor(exp_2, 1);  exp_2 = None
        div_2: "f32[2, 128, 768]" = torch.ops.aten.div.Tensor(view_69, add_19);  view_69 = add_19 = None
        view_70: "f32[256, 288]" = torch.ops.aten.reshape.default(mul_33, [256, 288]);  mul_33 = None
        permute_31: "f32[288, 768]" = torch.ops.aten.permute.default(arg29_1, [1, 0]);  arg29_1 = None
        mm_19: "f32[256, 768]" = torch.ops.aten.mm.default(view_70, permute_31);  view_70 = permute_31 = None
        view_71: "f32[2, 128, 768]" = torch.ops.aten.reshape.default(mm_19, [2, 128, 768]);  mm_19 = None
        mul_34: "f32[2, 128, 768]" = torch.ops.aten.mul.Tensor(div_2, view_71);  div_2 = view_71 = None
        view_72: "f32[256, 768]" = torch.ops.aten.reshape.default(mul_34, [256, 768]);  mul_34 = None
        permute_32: "f32[768, 288]" = torch.ops.aten.permute.default(arg30_1, [1, 0]);  arg30_1 = None
        mm_20: "f32[256, 288]" = torch.ops.aten.mm.default(view_72, permute_32);  view_72 = permute_32 = None
        view_73: "f32[2, 128, 288]" = torch.ops.aten.reshape.default(mm_20, [2, 128, 288]);  mm_20 = None

        # File: /artifact/outputs/followup/rope/source/model.py:202 in forward, code: out = h + self.feed_forward.forward(self.ffn_norm(h))
        add_20: "f32[2, 128, 288]" = torch.ops.aten.add.Tensor(add_17, view_73);  add_17 = view_73 = None

        # File: /artifact/outputs/followup/rope/source/model.py:34 in _norm, code: return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        pow_7: "f32[2, 128, 288]" = torch.ops.aten.pow.Tensor_Scalar(add_20, 2)
        mean_6: "f32[2, 128, 1]" = torch.ops.aten.mean.dim(pow_7, [-1], True);  pow_7 = None
        add_21: "f32[2, 128, 1]" = torch.ops.aten.add.Tensor(mean_6, 1e-05);  mean_6 = None
        rsqrt_6: "f32[2, 128, 1]" = torch.ops.aten.rsqrt.default(add_21);  add_21 = None
        mul_35: "f32[2, 128, 288]" = torch.ops.aten.mul.Tensor(add_20, rsqrt_6);  rsqrt_6 = None

        # File: /artifact/outputs/followup/rope/source/model.py:38 in forward, code: return output * self.weight
        mul_36: "f32[2, 128, 288]" = torch.ops.aten.mul.Tensor(mul_35, arg31_1);  mul_35 = arg31_1 = None

        # File: /artifact/outputs/followup/rope/source/model.py:129 in forward, code: xq, xk, xv = self.wq(x), self.wk(x), self.wv(x)
        view_74: "f32[256, 288]" = torch.ops.aten.reshape.default(mul_36, [256, 288])
        permute_33: "f32[288, 288]" = torch.ops.aten.permute.default(arg32_1, [1, 0]);  arg32_1 = None
        mm_21: "f32[256, 288]" = torch.ops.aten.mm.default(view_74, permute_33);  view_74 = permute_33 = None
        view_75: "f32[2, 128, 288]" = torch.ops.aten.reshape.default(mm_21, [2, 128, 288]);  mm_21 = None

        # File: /artifact/outputs/followup/rope/source/model.py:130 in forward, code: xq = xq.view(bsz, seqlen, self.n_local_heads, self.head_dim)
        view_80: "f32[2, 128, 6, 48]" = torch.ops.aten.reshape.default(view_75, [2, 128, 6, 48]);  view_75 = None

        # File: /artifact/outputs/followup/rope/source/model.py:64 in apply_rotary_emb, code: xq_r, xq_i = xq.float().reshape(xq.shape[:-1] + (-1, 2)).unbind(-1)
        view_83: "f32[2, 128, 6, 24, 2]" = torch.ops.aten.reshape.default(view_80, [2, 128, 6, -1, 2]);  view_80 = None
        unbind_6 = torch.ops.aten.unbind.int(view_83, -1);  view_83 = None
        getitem_24: "f32[2, 128, 6, 24]" = unbind_6[0]
        getitem_25: "f32[2, 128, 6, 24]" = unbind_6[1];  unbind_6 = None

        # File: /artifact/outputs/followup/rope/source/model.py:129 in forward, code: xq, xk, xv = self.wq(x), self.wk(x), self.wv(x)
        view_76: "f32[256, 288]" = torch.ops.aten.reshape.default(mul_36, [256, 288])
        permute_34: "f32[288, 288]" = torch.ops.aten.permute.default(arg33_1, [1, 0]);  arg33_1 = None
        mm_22: "f32[256, 288]" = torch.ops.aten.mm.default(view_76, permute_34);  view_76 = permute_34 = None
        view_77: "f32[2, 128, 288]" = torch.ops.aten.reshape.default(mm_22, [2, 128, 288]);  mm_22 = None

        # File: /artifact/outputs/followup/rope/source/model.py:131 in forward, code: xk = xk.view(bsz, seqlen, self.n_local_kv_heads, self.head_dim)
        view_81: "f32[2, 128, 6, 48]" = torch.ops.aten.reshape.default(view_77, [2, 128, 6, 48]);  view_77 = None

        # File: /artifact/outputs/followup/rope/source/model.py:65 in apply_rotary_emb, code: xk_r, xk_i = xk.float().reshape(xk.shape[:-1] + (-1, 2)).unbind(-1)
        view_84: "f32[2, 128, 6, 24, 2]" = torch.ops.aten.reshape.default(view_81, [2, 128, 6, -1, 2]);  view_81 = None
        unbind_7 = torch.ops.aten.unbind.int(view_84, -1);  view_84 = None
        getitem_26: "f32[2, 128, 6, 24]" = unbind_7[0]
        getitem_27: "f32[2, 128, 6, 24]" = unbind_7[1];  unbind_7 = None

        # File: /artifact/outputs/followup/rope/source/model.py:54 in reshape_for_broadcast, code: return freqs_cis.view(shape)
        view_85: "f32[1, 128, 1, 24]" = torch.ops.aten.reshape.default(slice_1, [1, 128, 1, 24])

        # File: /artifact/outputs/followup/rope/source/model.py:72 in apply_rotary_emb, code: xq_out_r = xq_r * freqs_cos - xq_i * freqs_sin
        mul_37: "f32[2, 128, 6, 24]" = torch.ops.aten.mul.Tensor(getitem_24, view_85)

        # File: /artifact/outputs/followup/rope/source/model.py:54 in reshape_for_broadcast, code: return freqs_cis.view(shape)
        view_86: "f32[1, 128, 1, 24]" = torch.ops.aten.reshape.default(slice_2, [1, 128, 1, 24])

        # File: /artifact/outputs/followup/rope/source/model.py:72 in apply_rotary_emb, code: xq_out_r = xq_r * freqs_cos - xq_i * freqs_sin
        mul_38: "f32[2, 128, 6, 24]" = torch.ops.aten.mul.Tensor(getitem_25, view_86)
        sub_4: "f32[2, 128, 6, 24]" = torch.ops.aten.sub.Tensor(mul_37, mul_38);  mul_37 = mul_38 = None

        # File: /artifact/outputs/followup/rope/source/model.py:78 in apply_rotary_emb, code: xq_out = torch.stack([xq_out_r, xq_out_i], dim=-1).flatten(3)
        unsqueeze_12: "f32[2, 128, 6, 24, 1]" = torch.ops.aten.unsqueeze.default(sub_4, 4);  sub_4 = None

        # File: /artifact/outputs/followup/rope/source/model.py:73 in apply_rotary_emb, code: xq_out_i = xq_r * freqs_sin + xq_i * freqs_cos
        mul_39: "f32[2, 128, 6, 24]" = torch.ops.aten.mul.Tensor(getitem_24, view_86);  getitem_24 = None
        mul_40: "f32[2, 128, 6, 24]" = torch.ops.aten.mul.Tensor(getitem_25, view_85);  getitem_25 = None
        add_22: "f32[2, 128, 6, 24]" = torch.ops.aten.add.Tensor(mul_39, mul_40);  mul_39 = mul_40 = None

        # File: /artifact/outputs/followup/rope/source/model.py:78 in apply_rotary_emb, code: xq_out = torch.stack([xq_out_r, xq_out_i], dim=-1).flatten(3)
        unsqueeze_13: "f32[2, 128, 6, 24, 1]" = torch.ops.aten.unsqueeze.default(add_22, 4);  add_22 = None
        cat_6: "f32[2, 128, 6, 24, 2]" = torch.ops.aten.cat.default([unsqueeze_12, unsqueeze_13], -1);  unsqueeze_12 = unsqueeze_13 = None
        view_87: "f32[2, 128, 6, 48]" = torch.ops.aten.reshape.default(cat_6, [2, 128, 6, 48]);  cat_6 = None

        # File: /artifact/outputs/followup/rope/source/model.py:142 in forward, code: xq = xq.transpose(1, 2)  # (bs, n_local_heads, seqlen, head_dim)
        permute_36: "f32[2, 6, 128, 48]" = torch.ops.aten.permute.default(view_87, [0, 2, 1, 3]);  view_87 = None

        # File: /artifact/outputs/followup/rope/source/model.py:74 in apply_rotary_emb, code: xk_out_r = xk_r * freqs_cos - xk_i * freqs_sin
        mul_41: "f32[2, 128, 6, 24]" = torch.ops.aten.mul.Tensor(getitem_26, view_85)
        mul_42: "f32[2, 128, 6, 24]" = torch.ops.aten.mul.Tensor(getitem_27, view_86)
        sub_5: "f32[2, 128, 6, 24]" = torch.ops.aten.sub.Tensor(mul_41, mul_42);  mul_41 = mul_42 = None

        # File: /artifact/outputs/followup/rope/source/model.py:79 in apply_rotary_emb, code: xk_out = torch.stack([xk_out_r, xk_out_i], dim=-1).flatten(3)
        unsqueeze_14: "f32[2, 128, 6, 24, 1]" = torch.ops.aten.unsqueeze.default(sub_5, 4);  sub_5 = None

        # File: /artifact/outputs/followup/rope/source/model.py:75 in apply_rotary_emb, code: xk_out_i = xk_r * freqs_sin + xk_i * freqs_cos
        mul_43: "f32[2, 128, 6, 24]" = torch.ops.aten.mul.Tensor(getitem_26, view_86);  getitem_26 = view_86 = None
        mul_44: "f32[2, 128, 6, 24]" = torch.ops.aten.mul.Tensor(getitem_27, view_85);  getitem_27 = view_85 = None
        add_23: "f32[2, 128, 6, 24]" = torch.ops.aten.add.Tensor(mul_43, mul_44);  mul_43 = mul_44 = None

        # File: /artifact/outputs/followup/rope/source/model.py:79 in apply_rotary_emb, code: xk_out = torch.stack([xk_out_r, xk_out_i], dim=-1).flatten(3)
        unsqueeze_15: "f32[2, 128, 6, 24, 1]" = torch.ops.aten.unsqueeze.default(add_23, 4);  add_23 = None
        cat_7: "f32[2, 128, 6, 24, 2]" = torch.ops.aten.cat.default([unsqueeze_14, unsqueeze_15], -1);  unsqueeze_14 = unsqueeze_15 = None
        view_88: "f32[2, 128, 6, 48]" = torch.ops.aten.reshape.default(cat_7, [2, 128, 6, 48]);  cat_7 = None

        # File: /artifact/outputs/followup/rope/source/model.py:143 in forward, code: xk = xk.transpose(1, 2)
        permute_37: "f32[2, 6, 128, 48]" = torch.ops.aten.permute.default(view_88, [0, 2, 1, 3]);  view_88 = None

        # File: /artifact/outputs/followup/rope/source/model.py:129 in forward, code: xq, xk, xv = self.wq(x), self.wk(x), self.wv(x)
        view_78: "f32[256, 288]" = torch.ops.aten.reshape.default(mul_36, [256, 288]);  mul_36 = None
        permute_35: "f32[288, 288]" = torch.ops.aten.permute.default(arg34_1, [1, 0]);  arg34_1 = None
        mm_23: "f32[256, 288]" = torch.ops.aten.mm.default(view_78, permute_35);  view_78 = permute_35 = None
        view_79: "f32[2, 128, 288]" = torch.ops.aten.reshape.default(mm_23, [2, 128, 288]);  mm_23 = None

        # File: /artifact/outputs/followup/rope/source/model.py:132 in forward, code: xv = xv.view(bsz, seqlen, self.n_local_kv_heads, self.head_dim)
        view_82: "f32[2, 128, 6, 48]" = torch.ops.aten.reshape.default(view_79, [2, 128, 6, 48]);  view_79 = None

        # File: /artifact/outputs/followup/rope/source/model.py:144 in forward, code: xv = xv.transpose(1, 2)
        permute_38: "f32[2, 6, 128, 48]" = torch.ops.aten.permute.default(view_82, [0, 2, 1, 3]);  view_82 = None

        # File: /artifact/outputs/followup/rope/source/model.py:148 in forward, code: output = torch.nn.functional.scaled_dot_product_attention(xq, xk, xv, attn_mask=None, dropout_p=self.dropout if self.training else 0.0, is_causal=True)
        _scaled_dot_product_efficient_attention_3 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_36, permute_37, permute_38, None, False, 0.0, True);  permute_36 = permute_37 = permute_38 = None
        getitem_28: "f32[2, 6, 128, 48]" = _scaled_dot_product_efficient_attention_3[0];  _scaled_dot_product_efficient_attention_3 = None

        # File: /artifact/outputs/followup/rope/source/model.py:159 in forward, code: output = output.transpose(1, 2).contiguous().view(bsz, seqlen, -1)
        permute_39: "f32[2, 128, 6, 48]" = torch.ops.aten.permute.default(getitem_28, [0, 2, 1, 3]);  getitem_28 = None
        view_89: "f32[2, 128, 288]" = torch.ops.aten.reshape.default(permute_39, [2, 128, -1]);  permute_39 = None

        # File: /artifact/outputs/followup/rope/source/model.py:162 in forward, code: output = self.wo(output)
        view_90: "f32[256, 288]" = torch.ops.aten.reshape.default(view_89, [256, 288]);  view_89 = None
        permute_40: "f32[288, 288]" = torch.ops.aten.permute.default(arg35_1, [1, 0]);  arg35_1 = None
        mm_24: "f32[256, 288]" = torch.ops.aten.mm.default(view_90, permute_40);  view_90 = permute_40 = None
        view_91: "f32[2, 128, 288]" = torch.ops.aten.reshape.default(mm_24, [2, 128, 288]);  mm_24 = None

        # File: /artifact/outputs/followup/rope/source/model.py:201 in forward, code: h = x + self.attention.forward(self.attention_norm(x), freqs_cos, freqs_sin)
        add_24: "f32[2, 128, 288]" = torch.ops.aten.add.Tensor(add_20, view_91);  add_20 = view_91 = None

        # File: /artifact/outputs/followup/rope/source/model.py:34 in _norm, code: return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        pow_8: "f32[2, 128, 288]" = torch.ops.aten.pow.Tensor_Scalar(add_24, 2)
        mean_7: "f32[2, 128, 1]" = torch.ops.aten.mean.dim(pow_8, [-1], True);  pow_8 = None
        add_25: "f32[2, 128, 1]" = torch.ops.aten.add.Tensor(mean_7, 1e-05);  mean_7 = None
        rsqrt_7: "f32[2, 128, 1]" = torch.ops.aten.rsqrt.default(add_25);  add_25 = None
        mul_45: "f32[2, 128, 288]" = torch.ops.aten.mul.Tensor(add_24, rsqrt_7);  rsqrt_7 = None

        # File: /artifact/outputs/followup/rope/source/model.py:38 in forward, code: return output * self.weight
        mul_46: "f32[2, 128, 288]" = torch.ops.aten.mul.Tensor(mul_45, arg36_1);  mul_45 = arg36_1 = None

        # File: /artifact/outputs/followup/rope/source/model.py:180 in forward, code: return self.dropout(self.w2(F.silu(self.w1(x)) * self.w3(x)))
        view_92: "f32[256, 288]" = torch.ops.aten.reshape.default(mul_46, [256, 288])
        permute_41: "f32[288, 768]" = torch.ops.aten.permute.default(arg37_1, [1, 0]);  arg37_1 = None
        mm_25: "f32[256, 768]" = torch.ops.aten.mm.default(view_92, permute_41);  view_92 = permute_41 = None
        view_93: "f32[2, 128, 768]" = torch.ops.aten.reshape.default(mm_25, [2, 128, 768]);  mm_25 = None
        neg_5: "f32[2, 128, 768]" = torch.ops.aten.neg.default(view_93)
        exp_3: "f32[2, 128, 768]" = torch.ops.aten.exp.default(neg_5);  neg_5 = None
        add_26: "f32[2, 128, 768]" = torch.ops.aten.add.Tensor(exp_3, 1);  exp_3 = None
        div_3: "f32[2, 128, 768]" = torch.ops.aten.div.Tensor(view_93, add_26);  view_93 = add_26 = None
        view_94: "f32[256, 288]" = torch.ops.aten.reshape.default(mul_46, [256, 288]);  mul_46 = None
        permute_42: "f32[288, 768]" = torch.ops.aten.permute.default(arg38_1, [1, 0]);  arg38_1 = None
        mm_26: "f32[256, 768]" = torch.ops.aten.mm.default(view_94, permute_42);  view_94 = permute_42 = None
        view_95: "f32[2, 128, 768]" = torch.ops.aten.reshape.default(mm_26, [2, 128, 768]);  mm_26 = None
        mul_47: "f32[2, 128, 768]" = torch.ops.aten.mul.Tensor(div_3, view_95);  div_3 = view_95 = None
        view_96: "f32[256, 768]" = torch.ops.aten.reshape.default(mul_47, [256, 768]);  mul_47 = None
        permute_43: "f32[768, 288]" = torch.ops.aten.permute.default(arg39_1, [1, 0]);  arg39_1 = None
        mm_27: "f32[256, 288]" = torch.ops.aten.mm.default(view_96, permute_43);  view_96 = permute_43 = None
        view_97: "f32[2, 128, 288]" = torch.ops.aten.reshape.default(mm_27, [2, 128, 288]);  mm_27 = None

        # File: /artifact/outputs/followup/rope/source/model.py:202 in forward, code: out = h + self.feed_forward.forward(self.ffn_norm(h))
        add_27: "f32[2, 128, 288]" = torch.ops.aten.add.Tensor(add_24, view_97);  add_24 = view_97 = None

        # File: /artifact/outputs/followup/rope/source/model.py:34 in _norm, code: return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        pow_9: "f32[2, 128, 288]" = torch.ops.aten.pow.Tensor_Scalar(add_27, 2)
        mean_8: "f32[2, 128, 1]" = torch.ops.aten.mean.dim(pow_9, [-1], True);  pow_9 = None
        add_28: "f32[2, 128, 1]" = torch.ops.aten.add.Tensor(mean_8, 1e-05);  mean_8 = None
        rsqrt_8: "f32[2, 128, 1]" = torch.ops.aten.rsqrt.default(add_28);  add_28 = None
        mul_48: "f32[2, 128, 288]" = torch.ops.aten.mul.Tensor(add_27, rsqrt_8);  rsqrt_8 = None

        # File: /artifact/outputs/followup/rope/source/model.py:38 in forward, code: return output * self.weight
        mul_49: "f32[2, 128, 288]" = torch.ops.aten.mul.Tensor(mul_48, arg40_1);  mul_48 = arg40_1 = None

        # File: /artifact/outputs/followup/rope/source/model.py:129 in forward, code: xq, xk, xv = self.wq(x), self.wk(x), self.wv(x)
        view_98: "f32[256, 288]" = torch.ops.aten.reshape.default(mul_49, [256, 288])
        permute_44: "f32[288, 288]" = torch.ops.aten.permute.default(arg41_1, [1, 0]);  arg41_1 = None
        mm_28: "f32[256, 288]" = torch.ops.aten.mm.default(view_98, permute_44);  view_98 = permute_44 = None
        view_99: "f32[2, 128, 288]" = torch.ops.aten.reshape.default(mm_28, [2, 128, 288]);  mm_28 = None

        # File: /artifact/outputs/followup/rope/source/model.py:130 in forward, code: xq = xq.view(bsz, seqlen, self.n_local_heads, self.head_dim)
        view_104: "f32[2, 128, 6, 48]" = torch.ops.aten.reshape.default(view_99, [2, 128, 6, 48]);  view_99 = None

        # File: /artifact/outputs/followup/rope/source/model.py:64 in apply_rotary_emb, code: xq_r, xq_i = xq.float().reshape(xq.shape[:-1] + (-1, 2)).unbind(-1)
        view_107: "f32[2, 128, 6, 24, 2]" = torch.ops.aten.reshape.default(view_104, [2, 128, 6, -1, 2]);  view_104 = None
        unbind_8 = torch.ops.aten.unbind.int(view_107, -1);  view_107 = None
        getitem_32: "f32[2, 128, 6, 24]" = unbind_8[0]
        getitem_33: "f32[2, 128, 6, 24]" = unbind_8[1];  unbind_8 = None

        # File: /artifact/outputs/followup/rope/source/model.py:129 in forward, code: xq, xk, xv = self.wq(x), self.wk(x), self.wv(x)
        view_100: "f32[256, 288]" = torch.ops.aten.reshape.default(mul_49, [256, 288])
        permute_45: "f32[288, 288]" = torch.ops.aten.permute.default(arg42_1, [1, 0]);  arg42_1 = None
        mm_29: "f32[256, 288]" = torch.ops.aten.mm.default(view_100, permute_45);  view_100 = permute_45 = None
        view_101: "f32[2, 128, 288]" = torch.ops.aten.reshape.default(mm_29, [2, 128, 288]);  mm_29 = None

        # File: /artifact/outputs/followup/rope/source/model.py:131 in forward, code: xk = xk.view(bsz, seqlen, self.n_local_kv_heads, self.head_dim)
        view_105: "f32[2, 128, 6, 48]" = torch.ops.aten.reshape.default(view_101, [2, 128, 6, 48]);  view_101 = None

        # File: /artifact/outputs/followup/rope/source/model.py:65 in apply_rotary_emb, code: xk_r, xk_i = xk.float().reshape(xk.shape[:-1] + (-1, 2)).unbind(-1)
        view_108: "f32[2, 128, 6, 24, 2]" = torch.ops.aten.reshape.default(view_105, [2, 128, 6, -1, 2]);  view_105 = None
        unbind_9 = torch.ops.aten.unbind.int(view_108, -1);  view_108 = None
        getitem_34: "f32[2, 128, 6, 24]" = unbind_9[0]
        getitem_35: "f32[2, 128, 6, 24]" = unbind_9[1];  unbind_9 = None

        # File: /artifact/outputs/followup/rope/source/model.py:54 in reshape_for_broadcast, code: return freqs_cis.view(shape)
        view_109: "f32[1, 128, 1, 24]" = torch.ops.aten.reshape.default(slice_1, [1, 128, 1, 24])

        # File: /artifact/outputs/followup/rope/source/model.py:72 in apply_rotary_emb, code: xq_out_r = xq_r * freqs_cos - xq_i * freqs_sin
        mul_50: "f32[2, 128, 6, 24]" = torch.ops.aten.mul.Tensor(getitem_32, view_109)

        # File: /artifact/outputs/followup/rope/source/model.py:54 in reshape_for_broadcast, code: return freqs_cis.view(shape)
        view_110: "f32[1, 128, 1, 24]" = torch.ops.aten.reshape.default(slice_2, [1, 128, 1, 24])

        # File: /artifact/outputs/followup/rope/source/model.py:72 in apply_rotary_emb, code: xq_out_r = xq_r * freqs_cos - xq_i * freqs_sin
        mul_51: "f32[2, 128, 6, 24]" = torch.ops.aten.mul.Tensor(getitem_33, view_110)
        sub_6: "f32[2, 128, 6, 24]" = torch.ops.aten.sub.Tensor(mul_50, mul_51);  mul_50 = mul_51 = None

        # File: /artifact/outputs/followup/rope/source/model.py:78 in apply_rotary_emb, code: xq_out = torch.stack([xq_out_r, xq_out_i], dim=-1).flatten(3)
        unsqueeze_16: "f32[2, 128, 6, 24, 1]" = torch.ops.aten.unsqueeze.default(sub_6, 4);  sub_6 = None

        # File: /artifact/outputs/followup/rope/source/model.py:73 in apply_rotary_emb, code: xq_out_i = xq_r * freqs_sin + xq_i * freqs_cos
        mul_52: "f32[2, 128, 6, 24]" = torch.ops.aten.mul.Tensor(getitem_32, view_110);  getitem_32 = None
        mul_53: "f32[2, 128, 6, 24]" = torch.ops.aten.mul.Tensor(getitem_33, view_109);  getitem_33 = None
        add_29: "f32[2, 128, 6, 24]" = torch.ops.aten.add.Tensor(mul_52, mul_53);  mul_52 = mul_53 = None

        # File: /artifact/outputs/followup/rope/source/model.py:78 in apply_rotary_emb, code: xq_out = torch.stack([xq_out_r, xq_out_i], dim=-1).flatten(3)
        unsqueeze_17: "f32[2, 128, 6, 24, 1]" = torch.ops.aten.unsqueeze.default(add_29, 4);  add_29 = None
        cat_8: "f32[2, 128, 6, 24, 2]" = torch.ops.aten.cat.default([unsqueeze_16, unsqueeze_17], -1);  unsqueeze_16 = unsqueeze_17 = None
        view_111: "f32[2, 128, 6, 48]" = torch.ops.aten.reshape.default(cat_8, [2, 128, 6, 48]);  cat_8 = None

        # File: /artifact/outputs/followup/rope/source/model.py:142 in forward, code: xq = xq.transpose(1, 2)  # (bs, n_local_heads, seqlen, head_dim)
        permute_47: "f32[2, 6, 128, 48]" = torch.ops.aten.permute.default(view_111, [0, 2, 1, 3]);  view_111 = None

        # File: /artifact/outputs/followup/rope/source/model.py:74 in apply_rotary_emb, code: xk_out_r = xk_r * freqs_cos - xk_i * freqs_sin
        mul_54: "f32[2, 128, 6, 24]" = torch.ops.aten.mul.Tensor(getitem_34, view_109)
        mul_55: "f32[2, 128, 6, 24]" = torch.ops.aten.mul.Tensor(getitem_35, view_110)
        sub_7: "f32[2, 128, 6, 24]" = torch.ops.aten.sub.Tensor(mul_54, mul_55);  mul_54 = mul_55 = None

        # File: /artifact/outputs/followup/rope/source/model.py:79 in apply_rotary_emb, code: xk_out = torch.stack([xk_out_r, xk_out_i], dim=-1).flatten(3)
        unsqueeze_18: "f32[2, 128, 6, 24, 1]" = torch.ops.aten.unsqueeze.default(sub_7, 4);  sub_7 = None

        # File: /artifact/outputs/followup/rope/source/model.py:75 in apply_rotary_emb, code: xk_out_i = xk_r * freqs_sin + xk_i * freqs_cos
        mul_56: "f32[2, 128, 6, 24]" = torch.ops.aten.mul.Tensor(getitem_34, view_110);  getitem_34 = view_110 = None
        mul_57: "f32[2, 128, 6, 24]" = torch.ops.aten.mul.Tensor(getitem_35, view_109);  getitem_35 = view_109 = None
        add_30: "f32[2, 128, 6, 24]" = torch.ops.aten.add.Tensor(mul_56, mul_57);  mul_56 = mul_57 = None

        # File: /artifact/outputs/followup/rope/source/model.py:79 in apply_rotary_emb, code: xk_out = torch.stack([xk_out_r, xk_out_i], dim=-1).flatten(3)
        unsqueeze_19: "f32[2, 128, 6, 24, 1]" = torch.ops.aten.unsqueeze.default(add_30, 4);  add_30 = None
        cat_9: "f32[2, 128, 6, 24, 2]" = torch.ops.aten.cat.default([unsqueeze_18, unsqueeze_19], -1);  unsqueeze_18 = unsqueeze_19 = None
        view_112: "f32[2, 128, 6, 48]" = torch.ops.aten.reshape.default(cat_9, [2, 128, 6, 48]);  cat_9 = None

        # File: /artifact/outputs/followup/rope/source/model.py:143 in forward, code: xk = xk.transpose(1, 2)
        permute_48: "f32[2, 6, 128, 48]" = torch.ops.aten.permute.default(view_112, [0, 2, 1, 3]);  view_112 = None

        # File: /artifact/outputs/followup/rope/source/model.py:129 in forward, code: xq, xk, xv = self.wq(x), self.wk(x), self.wv(x)
        view_102: "f32[256, 288]" = torch.ops.aten.reshape.default(mul_49, [256, 288]);  mul_49 = None
        permute_46: "f32[288, 288]" = torch.ops.aten.permute.default(arg43_1, [1, 0]);  arg43_1 = None
        mm_30: "f32[256, 288]" = torch.ops.aten.mm.default(view_102, permute_46);  view_102 = permute_46 = None
        view_103: "f32[2, 128, 288]" = torch.ops.aten.reshape.default(mm_30, [2, 128, 288]);  mm_30 = None

        # File: /artifact/outputs/followup/rope/source/model.py:132 in forward, code: xv = xv.view(bsz, seqlen, self.n_local_kv_heads, self.head_dim)
        view_106: "f32[2, 128, 6, 48]" = torch.ops.aten.reshape.default(view_103, [2, 128, 6, 48]);  view_103 = None

        # File: /artifact/outputs/followup/rope/source/model.py:144 in forward, code: xv = xv.transpose(1, 2)
        permute_49: "f32[2, 6, 128, 48]" = torch.ops.aten.permute.default(view_106, [0, 2, 1, 3]);  view_106 = None

        # File: /artifact/outputs/followup/rope/source/model.py:148 in forward, code: output = torch.nn.functional.scaled_dot_product_attention(xq, xk, xv, attn_mask=None, dropout_p=self.dropout if self.training else 0.0, is_causal=True)
        _scaled_dot_product_efficient_attention_4 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_47, permute_48, permute_49, None, False, 0.0, True);  permute_47 = permute_48 = permute_49 = None
        getitem_36: "f32[2, 6, 128, 48]" = _scaled_dot_product_efficient_attention_4[0];  _scaled_dot_product_efficient_attention_4 = None

        # File: /artifact/outputs/followup/rope/source/model.py:159 in forward, code: output = output.transpose(1, 2).contiguous().view(bsz, seqlen, -1)
        permute_50: "f32[2, 128, 6, 48]" = torch.ops.aten.permute.default(getitem_36, [0, 2, 1, 3]);  getitem_36 = None
        view_113: "f32[2, 128, 288]" = torch.ops.aten.reshape.default(permute_50, [2, 128, -1]);  permute_50 = None

        # File: /artifact/outputs/followup/rope/source/model.py:162 in forward, code: output = self.wo(output)
        view_114: "f32[256, 288]" = torch.ops.aten.reshape.default(view_113, [256, 288]);  view_113 = None
        permute_51: "f32[288, 288]" = torch.ops.aten.permute.default(arg44_1, [1, 0]);  arg44_1 = None
        mm_31: "f32[256, 288]" = torch.ops.aten.mm.default(view_114, permute_51);  view_114 = permute_51 = None
        view_115: "f32[2, 128, 288]" = torch.ops.aten.reshape.default(mm_31, [2, 128, 288]);  mm_31 = None

        # File: /artifact/outputs/followup/rope/source/model.py:201 in forward, code: h = x + self.attention.forward(self.attention_norm(x), freqs_cos, freqs_sin)
        add_31: "f32[2, 128, 288]" = torch.ops.aten.add.Tensor(add_27, view_115);  add_27 = view_115 = None

        # File: /artifact/outputs/followup/rope/source/model.py:34 in _norm, code: return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        pow_10: "f32[2, 128, 288]" = torch.ops.aten.pow.Tensor_Scalar(add_31, 2)
        mean_9: "f32[2, 128, 1]" = torch.ops.aten.mean.dim(pow_10, [-1], True);  pow_10 = None
        add_32: "f32[2, 128, 1]" = torch.ops.aten.add.Tensor(mean_9, 1e-05);  mean_9 = None
        rsqrt_9: "f32[2, 128, 1]" = torch.ops.aten.rsqrt.default(add_32);  add_32 = None
        mul_58: "f32[2, 128, 288]" = torch.ops.aten.mul.Tensor(add_31, rsqrt_9);  rsqrt_9 = None

        # File: /artifact/outputs/followup/rope/source/model.py:38 in forward, code: return output * self.weight
        mul_59: "f32[2, 128, 288]" = torch.ops.aten.mul.Tensor(mul_58, arg45_1);  mul_58 = arg45_1 = None

        # File: /artifact/outputs/followup/rope/source/model.py:180 in forward, code: return self.dropout(self.w2(F.silu(self.w1(x)) * self.w3(x)))
        view_116: "f32[256, 288]" = torch.ops.aten.reshape.default(mul_59, [256, 288])
        permute_52: "f32[288, 768]" = torch.ops.aten.permute.default(arg46_1, [1, 0]);  arg46_1 = None
        mm_32: "f32[256, 768]" = torch.ops.aten.mm.default(view_116, permute_52);  view_116 = permute_52 = None
        view_117: "f32[2, 128, 768]" = torch.ops.aten.reshape.default(mm_32, [2, 128, 768]);  mm_32 = None
        neg_6: "f32[2, 128, 768]" = torch.ops.aten.neg.default(view_117)
        exp_4: "f32[2, 128, 768]" = torch.ops.aten.exp.default(neg_6);  neg_6 = None
        add_33: "f32[2, 128, 768]" = torch.ops.aten.add.Tensor(exp_4, 1);  exp_4 = None
        div_4: "f32[2, 128, 768]" = torch.ops.aten.div.Tensor(view_117, add_33);  view_117 = add_33 = None
        view_118: "f32[256, 288]" = torch.ops.aten.reshape.default(mul_59, [256, 288]);  mul_59 = None
        permute_53: "f32[288, 768]" = torch.ops.aten.permute.default(arg47_1, [1, 0]);  arg47_1 = None
        mm_33: "f32[256, 768]" = torch.ops.aten.mm.default(view_118, permute_53);  view_118 = permute_53 = None
        view_119: "f32[2, 128, 768]" = torch.ops.aten.reshape.default(mm_33, [2, 128, 768]);  mm_33 = None
        mul_60: "f32[2, 128, 768]" = torch.ops.aten.mul.Tensor(div_4, view_119);  div_4 = view_119 = None
        view_120: "f32[256, 768]" = torch.ops.aten.reshape.default(mul_60, [256, 768]);  mul_60 = None
        permute_54: "f32[768, 288]" = torch.ops.aten.permute.default(arg48_1, [1, 0]);  arg48_1 = None
        mm_34: "f32[256, 288]" = torch.ops.aten.mm.default(view_120, permute_54);  view_120 = permute_54 = None
        view_121: "f32[2, 128, 288]" = torch.ops.aten.reshape.default(mm_34, [2, 128, 288]);  mm_34 = None

        # File: /artifact/outputs/followup/rope/source/model.py:202 in forward, code: out = h + self.feed_forward.forward(self.ffn_norm(h))
        add_34: "f32[2, 128, 288]" = torch.ops.aten.add.Tensor(add_31, view_121);  add_31 = view_121 = None

        # File: /artifact/outputs/followup/rope/source/model.py:34 in _norm, code: return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        pow_11: "f32[2, 128, 288]" = torch.ops.aten.pow.Tensor_Scalar(add_34, 2)
        mean_10: "f32[2, 128, 1]" = torch.ops.aten.mean.dim(pow_11, [-1], True);  pow_11 = None
        add_35: "f32[2, 128, 1]" = torch.ops.aten.add.Tensor(mean_10, 1e-05);  mean_10 = None
        rsqrt_10: "f32[2, 128, 1]" = torch.ops.aten.rsqrt.default(add_35);  add_35 = None
        mul_61: "f32[2, 128, 288]" = torch.ops.aten.mul.Tensor(add_34, rsqrt_10);  rsqrt_10 = None

        # File: /artifact/outputs/followup/rope/source/model.py:38 in forward, code: return output * self.weight
        mul_62: "f32[2, 128, 288]" = torch.ops.aten.mul.Tensor(mul_61, arg49_1);  mul_61 = arg49_1 = None

        # File: /artifact/outputs/followup/rope/source/model.py:129 in forward, code: xq, xk, xv = self.wq(x), self.wk(x), self.wv(x)
        view_122: "f32[256, 288]" = torch.ops.aten.reshape.default(mul_62, [256, 288])
        permute_55: "f32[288, 288]" = torch.ops.aten.permute.default(arg50_1, [1, 0]);  arg50_1 = None
        mm_35: "f32[256, 288]" = torch.ops.aten.mm.default(view_122, permute_55);  view_122 = permute_55 = None
        view_123: "f32[2, 128, 288]" = torch.ops.aten.reshape.default(mm_35, [2, 128, 288]);  mm_35 = None

        # File: /artifact/outputs/followup/rope/source/model.py:130 in forward, code: xq = xq.view(bsz, seqlen, self.n_local_heads, self.head_dim)
        view_128: "f32[2, 128, 6, 48]" = torch.ops.aten.reshape.default(view_123, [2, 128, 6, 48]);  view_123 = None

        # File: /artifact/outputs/followup/rope/source/model.py:64 in apply_rotary_emb, code: xq_r, xq_i = xq.float().reshape(xq.shape[:-1] + (-1, 2)).unbind(-1)
        view_131: "f32[2, 128, 6, 24, 2]" = torch.ops.aten.reshape.default(view_128, [2, 128, 6, -1, 2]);  view_128 = None
        unbind_10 = torch.ops.aten.unbind.int(view_131, -1);  view_131 = None
        getitem_40: "f32[2, 128, 6, 24]" = unbind_10[0]
        getitem_41: "f32[2, 128, 6, 24]" = unbind_10[1];  unbind_10 = None

        # File: /artifact/outputs/followup/rope/source/model.py:129 in forward, code: xq, xk, xv = self.wq(x), self.wk(x), self.wv(x)
        view_124: "f32[256, 288]" = torch.ops.aten.reshape.default(mul_62, [256, 288])
        permute_56: "f32[288, 288]" = torch.ops.aten.permute.default(arg51_1, [1, 0]);  arg51_1 = None
        mm_36: "f32[256, 288]" = torch.ops.aten.mm.default(view_124, permute_56);  view_124 = permute_56 = None
        view_125: "f32[2, 128, 288]" = torch.ops.aten.reshape.default(mm_36, [2, 128, 288]);  mm_36 = None

        # File: /artifact/outputs/followup/rope/source/model.py:131 in forward, code: xk = xk.view(bsz, seqlen, self.n_local_kv_heads, self.head_dim)
        view_129: "f32[2, 128, 6, 48]" = torch.ops.aten.reshape.default(view_125, [2, 128, 6, 48]);  view_125 = None

        # File: /artifact/outputs/followup/rope/source/model.py:65 in apply_rotary_emb, code: xk_r, xk_i = xk.float().reshape(xk.shape[:-1] + (-1, 2)).unbind(-1)
        view_132: "f32[2, 128, 6, 24, 2]" = torch.ops.aten.reshape.default(view_129, [2, 128, 6, -1, 2]);  view_129 = None
        unbind_11 = torch.ops.aten.unbind.int(view_132, -1);  view_132 = None
        getitem_42: "f32[2, 128, 6, 24]" = unbind_11[0]
        getitem_43: "f32[2, 128, 6, 24]" = unbind_11[1];  unbind_11 = None

        # File: /artifact/outputs/followup/rope/source/model.py:54 in reshape_for_broadcast, code: return freqs_cis.view(shape)
        view_133: "f32[1, 128, 1, 24]" = torch.ops.aten.reshape.default(slice_1, [1, 128, 1, 24]);  slice_1 = None

        # File: /artifact/outputs/followup/rope/source/model.py:72 in apply_rotary_emb, code: xq_out_r = xq_r * freqs_cos - xq_i * freqs_sin
        mul_63: "f32[2, 128, 6, 24]" = torch.ops.aten.mul.Tensor(getitem_40, view_133)

        # File: /artifact/outputs/followup/rope/source/model.py:54 in reshape_for_broadcast, code: return freqs_cis.view(shape)
        view_134: "f32[1, 128, 1, 24]" = torch.ops.aten.reshape.default(slice_2, [1, 128, 1, 24]);  slice_2 = None

        # File: /artifact/outputs/followup/rope/source/model.py:72 in apply_rotary_emb, code: xq_out_r = xq_r * freqs_cos - xq_i * freqs_sin
        mul_64: "f32[2, 128, 6, 24]" = torch.ops.aten.mul.Tensor(getitem_41, view_134)
        sub_8: "f32[2, 128, 6, 24]" = torch.ops.aten.sub.Tensor(mul_63, mul_64);  mul_63 = mul_64 = None

        # File: /artifact/outputs/followup/rope/source/model.py:78 in apply_rotary_emb, code: xq_out = torch.stack([xq_out_r, xq_out_i], dim=-1).flatten(3)
        unsqueeze_20: "f32[2, 128, 6, 24, 1]" = torch.ops.aten.unsqueeze.default(sub_8, 4);  sub_8 = None

        # File: /artifact/outputs/followup/rope/source/model.py:73 in apply_rotary_emb, code: xq_out_i = xq_r * freqs_sin + xq_i * freqs_cos
        mul_65: "f32[2, 128, 6, 24]" = torch.ops.aten.mul.Tensor(getitem_40, view_134);  getitem_40 = None
        mul_66: "f32[2, 128, 6, 24]" = torch.ops.aten.mul.Tensor(getitem_41, view_133);  getitem_41 = None
        add_36: "f32[2, 128, 6, 24]" = torch.ops.aten.add.Tensor(mul_65, mul_66);  mul_65 = mul_66 = None

        # File: /artifact/outputs/followup/rope/source/model.py:78 in apply_rotary_emb, code: xq_out = torch.stack([xq_out_r, xq_out_i], dim=-1).flatten(3)
        unsqueeze_21: "f32[2, 128, 6, 24, 1]" = torch.ops.aten.unsqueeze.default(add_36, 4);  add_36 = None
        cat_10: "f32[2, 128, 6, 24, 2]" = torch.ops.aten.cat.default([unsqueeze_20, unsqueeze_21], -1);  unsqueeze_20 = unsqueeze_21 = None
        view_135: "f32[2, 128, 6, 48]" = torch.ops.aten.reshape.default(cat_10, [2, 128, 6, 48]);  cat_10 = None

        # File: /artifact/outputs/followup/rope/source/model.py:142 in forward, code: xq = xq.transpose(1, 2)  # (bs, n_local_heads, seqlen, head_dim)
        permute_58: "f32[2, 6, 128, 48]" = torch.ops.aten.permute.default(view_135, [0, 2, 1, 3]);  view_135 = None

        # File: /artifact/outputs/followup/rope/source/model.py:74 in apply_rotary_emb, code: xk_out_r = xk_r * freqs_cos - xk_i * freqs_sin
        mul_67: "f32[2, 128, 6, 24]" = torch.ops.aten.mul.Tensor(getitem_42, view_133)
        mul_68: "f32[2, 128, 6, 24]" = torch.ops.aten.mul.Tensor(getitem_43, view_134)
        sub_9: "f32[2, 128, 6, 24]" = torch.ops.aten.sub.Tensor(mul_67, mul_68);  mul_67 = mul_68 = None

        # File: /artifact/outputs/followup/rope/source/model.py:79 in apply_rotary_emb, code: xk_out = torch.stack([xk_out_r, xk_out_i], dim=-1).flatten(3)
        unsqueeze_22: "f32[2, 128, 6, 24, 1]" = torch.ops.aten.unsqueeze.default(sub_9, 4);  sub_9 = None

        # File: /artifact/outputs/followup/rope/source/model.py:75 in apply_rotary_emb, code: xk_out_i = xk_r * freqs_sin + xk_i * freqs_cos
        mul_69: "f32[2, 128, 6, 24]" = torch.ops.aten.mul.Tensor(getitem_42, view_134);  getitem_42 = view_134 = None
        mul_70: "f32[2, 128, 6, 24]" = torch.ops.aten.mul.Tensor(getitem_43, view_133);  getitem_43 = view_133 = None
        add_37: "f32[2, 128, 6, 24]" = torch.ops.aten.add.Tensor(mul_69, mul_70);  mul_69 = mul_70 = None

        # File: /artifact/outputs/followup/rope/source/model.py:79 in apply_rotary_emb, code: xk_out = torch.stack([xk_out_r, xk_out_i], dim=-1).flatten(3)
        unsqueeze_23: "f32[2, 128, 6, 24, 1]" = torch.ops.aten.unsqueeze.default(add_37, 4);  add_37 = None
        cat_11: "f32[2, 128, 6, 24, 2]" = torch.ops.aten.cat.default([unsqueeze_22, unsqueeze_23], -1);  unsqueeze_22 = unsqueeze_23 = None
        view_136: "f32[2, 128, 6, 48]" = torch.ops.aten.reshape.default(cat_11, [2, 128, 6, 48]);  cat_11 = None

        # File: /artifact/outputs/followup/rope/source/model.py:143 in forward, code: xk = xk.transpose(1, 2)
        permute_59: "f32[2, 6, 128, 48]" = torch.ops.aten.permute.default(view_136, [0, 2, 1, 3]);  view_136 = None

        # File: /artifact/outputs/followup/rope/source/model.py:129 in forward, code: xq, xk, xv = self.wq(x), self.wk(x), self.wv(x)
        view_126: "f32[256, 288]" = torch.ops.aten.reshape.default(mul_62, [256, 288]);  mul_62 = None
        permute_57: "f32[288, 288]" = torch.ops.aten.permute.default(arg52_1, [1, 0]);  arg52_1 = None
        mm_37: "f32[256, 288]" = torch.ops.aten.mm.default(view_126, permute_57);  view_126 = permute_57 = None
        view_127: "f32[2, 128, 288]" = torch.ops.aten.reshape.default(mm_37, [2, 128, 288]);  mm_37 = None

        # File: /artifact/outputs/followup/rope/source/model.py:132 in forward, code: xv = xv.view(bsz, seqlen, self.n_local_kv_heads, self.head_dim)
        view_130: "f32[2, 128, 6, 48]" = torch.ops.aten.reshape.default(view_127, [2, 128, 6, 48]);  view_127 = None

        # File: /artifact/outputs/followup/rope/source/model.py:144 in forward, code: xv = xv.transpose(1, 2)
        permute_60: "f32[2, 6, 128, 48]" = torch.ops.aten.permute.default(view_130, [0, 2, 1, 3]);  view_130 = None

        # File: /artifact/outputs/followup/rope/source/model.py:148 in forward, code: output = torch.nn.functional.scaled_dot_product_attention(xq, xk, xv, attn_mask=None, dropout_p=self.dropout if self.training else 0.0, is_causal=True)
        _scaled_dot_product_efficient_attention_5 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_58, permute_59, permute_60, None, False, 0.0, True);  permute_58 = permute_59 = permute_60 = None
        getitem_44: "f32[2, 6, 128, 48]" = _scaled_dot_product_efficient_attention_5[0];  _scaled_dot_product_efficient_attention_5 = None

        # File: /artifact/outputs/followup/rope/source/model.py:159 in forward, code: output = output.transpose(1, 2).contiguous().view(bsz, seqlen, -1)
        permute_61: "f32[2, 128, 6, 48]" = torch.ops.aten.permute.default(getitem_44, [0, 2, 1, 3]);  getitem_44 = None
        view_137: "f32[2, 128, 288]" = torch.ops.aten.reshape.default(permute_61, [2, 128, -1]);  permute_61 = None

        # File: /artifact/outputs/followup/rope/source/model.py:162 in forward, code: output = self.wo(output)
        view_138: "f32[256, 288]" = torch.ops.aten.reshape.default(view_137, [256, 288]);  view_137 = None
        permute_62: "f32[288, 288]" = torch.ops.aten.permute.default(arg53_1, [1, 0]);  arg53_1 = None
        mm_38: "f32[256, 288]" = torch.ops.aten.mm.default(view_138, permute_62);  view_138 = permute_62 = None
        view_139: "f32[2, 128, 288]" = torch.ops.aten.reshape.default(mm_38, [2, 128, 288]);  mm_38 = None

        # File: /artifact/outputs/followup/rope/source/model.py:201 in forward, code: h = x + self.attention.forward(self.attention_norm(x), freqs_cos, freqs_sin)
        add_38: "f32[2, 128, 288]" = torch.ops.aten.add.Tensor(add_34, view_139);  add_34 = view_139 = None

        # File: /artifact/outputs/followup/rope/source/model.py:34 in _norm, code: return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        pow_12: "f32[2, 128, 288]" = torch.ops.aten.pow.Tensor_Scalar(add_38, 2)
        mean_11: "f32[2, 128, 1]" = torch.ops.aten.mean.dim(pow_12, [-1], True);  pow_12 = None
        add_39: "f32[2, 128, 1]" = torch.ops.aten.add.Tensor(mean_11, 1e-05);  mean_11 = None
        rsqrt_11: "f32[2, 128, 1]" = torch.ops.aten.rsqrt.default(add_39);  add_39 = None
        mul_71: "f32[2, 128, 288]" = torch.ops.aten.mul.Tensor(add_38, rsqrt_11);  rsqrt_11 = None

        # File: /artifact/outputs/followup/rope/source/model.py:38 in forward, code: return output * self.weight
        mul_72: "f32[2, 128, 288]" = torch.ops.aten.mul.Tensor(mul_71, arg54_1);  mul_71 = arg54_1 = None

        # File: /artifact/outputs/followup/rope/source/model.py:180 in forward, code: return self.dropout(self.w2(F.silu(self.w1(x)) * self.w3(x)))
        view_140: "f32[256, 288]" = torch.ops.aten.reshape.default(mul_72, [256, 288])
        permute_63: "f32[288, 768]" = torch.ops.aten.permute.default(arg55_1, [1, 0]);  arg55_1 = None
        mm_39: "f32[256, 768]" = torch.ops.aten.mm.default(view_140, permute_63);  view_140 = permute_63 = None
        view_141: "f32[2, 128, 768]" = torch.ops.aten.reshape.default(mm_39, [2, 128, 768]);  mm_39 = None
        neg_7: "f32[2, 128, 768]" = torch.ops.aten.neg.default(view_141)
        exp_5: "f32[2, 128, 768]" = torch.ops.aten.exp.default(neg_7);  neg_7 = None
        add_40: "f32[2, 128, 768]" = torch.ops.aten.add.Tensor(exp_5, 1);  exp_5 = None
        div_5: "f32[2, 128, 768]" = torch.ops.aten.div.Tensor(view_141, add_40);  view_141 = add_40 = None
        view_142: "f32[256, 288]" = torch.ops.aten.reshape.default(mul_72, [256, 288]);  mul_72 = None
        permute_64: "f32[288, 768]" = torch.ops.aten.permute.default(arg56_1, [1, 0]);  arg56_1 = None
        mm_40: "f32[256, 768]" = torch.ops.aten.mm.default(view_142, permute_64);  view_142 = permute_64 = None
        view_143: "f32[2, 128, 768]" = torch.ops.aten.reshape.default(mm_40, [2, 128, 768]);  mm_40 = None
        mul_73: "f32[2, 128, 768]" = torch.ops.aten.mul.Tensor(div_5, view_143);  div_5 = view_143 = None
        view_144: "f32[256, 768]" = torch.ops.aten.reshape.default(mul_73, [256, 768]);  mul_73 = None
        permute_65: "f32[768, 288]" = torch.ops.aten.permute.default(arg57_1, [1, 0]);  arg57_1 = None
        mm_41: "f32[256, 288]" = torch.ops.aten.mm.default(view_144, permute_65);  view_144 = permute_65 = None
        view_145: "f32[2, 128, 288]" = torch.ops.aten.reshape.default(mm_41, [2, 128, 288]);  mm_41 = None

        # File: /artifact/outputs/followup/rope/source/model.py:202 in forward, code: out = h + self.feed_forward.forward(self.ffn_norm(h))
        add_41: "f32[2, 128, 288]" = torch.ops.aten.add.Tensor(add_38, view_145);  add_38 = view_145 = None

        # File: /artifact/outputs/followup/rope/source/model.py:34 in _norm, code: return x * torch.rsqrt(x.pow(2).mean(-1, keepdim=True) + self.eps)
        pow_13: "f32[2, 128, 288]" = torch.ops.aten.pow.Tensor_Scalar(add_41, 2)
        mean_12: "f32[2, 128, 1]" = torch.ops.aten.mean.dim(pow_13, [-1], True);  pow_13 = None
        add_42: "f32[2, 128, 1]" = torch.ops.aten.add.Tensor(mean_12, 1e-05);  mean_12 = None
        rsqrt_12: "f32[2, 128, 1]" = torch.ops.aten.rsqrt.default(add_42);  add_42 = None
        mul_74: "f32[2, 128, 288]" = torch.ops.aten.mul.Tensor(add_41, rsqrt_12);  add_41 = rsqrt_12 = None

        # File: /artifact/outputs/followup/rope/source/model.py:38 in forward, code: return output * self.weight
        mul_75: "f32[2, 128, 288]" = torch.ops.aten.mul.Tensor(mul_74, arg58_1);  mul_74 = arg58_1 = None

        # File: /artifact/outputs/followup/rope/source/model.py:266 in forward, code: logits = self.output(h[:, [-1], :]) # note: using list [-1] to preserve the time dim
        full_default: "i64[1]" = torch.ops.aten.full.default([1], -1, dtype = torch.int64, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        index: "f32[2, 1, 288]" = torch.ops.aten.index.Tensor(mul_75, [None, full_default]);  mul_75 = full_default = None
        view_146: "f32[2, 288]" = torch.ops.aten.reshape.default(index, [2, 288]);  index = None
        permute_66: "f32[288, 32000]" = torch.ops.aten.permute.default(arg1_1, [1, 0]);  arg1_1 = None
        mm_42: "f32[2, 32000]" = torch.ops.aten.mm.default(view_146, permute_66);  view_146 = permute_66 = None
        view_147: "f32[2, 1, 32000]" = torch.ops.aten.reshape.default(mm_42, [2, 1, 32000]);  mm_42 = None
        return (view_147,)
