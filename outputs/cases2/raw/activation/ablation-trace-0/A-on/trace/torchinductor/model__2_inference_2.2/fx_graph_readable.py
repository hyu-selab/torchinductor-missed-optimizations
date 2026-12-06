class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[2, 116, 28, 28]", arg1_1: "f32[58, 58, 1, 1]", arg2_1: "f32[58]", arg3_1: "f32[58]", arg4_1: "f32[58]", arg5_1: "f32[58]", arg6_1: "f32[116, 116, 1, 1]"):
        # File: /artifact/outputs/cases2/blocks.py:15 in forward, code: a, b = x.chunk(2, 1)
        split = torch.ops.aten.split.Tensor(arg0_1, 58, 1);  arg0_1 = None
        getitem: "f32[2, 58, 28, 28]" = split[0]
        getitem_1: "f32[2, 58, 28, 28]" = split[1];  split = None

        # File: /artifact/outputs/cases2/blocks.py:16 in forward, code: z = self.act(self.bn(self.c1(b)))
        convolution: "f32[2, 58, 28, 28]" = torch.ops.aten.convolution.default(getitem_1, arg1_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  getitem_1 = arg1_1 = None
        add: "f32[58]" = torch.ops.aten.add.Tensor(arg3_1, 1e-05);  arg3_1 = None
        rsqrt: "f32[58]" = torch.ops.aten.rsqrt.default(add);  add = None
        unsqueeze: "f32[58, 1]" = torch.ops.aten.unsqueeze.default(arg2_1, -1);  arg2_1 = None
        unsqueeze_1: "f32[58, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze, -1);  unsqueeze = None
        unsqueeze_2: "f32[58, 1]" = torch.ops.aten.unsqueeze.default(rsqrt, -1);  rsqrt = None
        unsqueeze_3: "f32[58, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_2, -1);  unsqueeze_2 = None
        sub: "f32[2, 58, 28, 28]" = torch.ops.aten.sub.Tensor(convolution, unsqueeze_1);  convolution = unsqueeze_1 = None
        mul: "f32[2, 58, 28, 28]" = torch.ops.aten.mul.Tensor(sub, unsqueeze_3);  sub = unsqueeze_3 = None
        unsqueeze_4: "f32[58, 1]" = torch.ops.aten.unsqueeze.default(arg4_1, -1);  arg4_1 = None
        unsqueeze_5: "f32[58, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_4, -1);  unsqueeze_4 = None
        mul_1: "f32[2, 58, 28, 28]" = torch.ops.aten.mul.Tensor(mul, unsqueeze_5);  mul = unsqueeze_5 = None
        unsqueeze_6: "f32[58, 1]" = torch.ops.aten.unsqueeze.default(arg5_1, -1);  arg5_1 = None
        unsqueeze_7: "f32[58, 1, 1]" = torch.ops.aten.unsqueeze.default(unsqueeze_6, -1);  unsqueeze_6 = None
        add_1: "f32[2, 58, 28, 28]" = torch.ops.aten.add.Tensor(mul_1, unsqueeze_7);  mul_1 = unsqueeze_7 = None

        # File: /artifact/outputs/cases2/run_case.py:38 in <lambda>, code: a = Block(lambda z: torch.where(z > 0, z, torch.zeros_like(z)))
        gt: "b8[2, 58, 28, 28]" = torch.ops.aten.gt.Scalar(add_1, 0)
        full_default: "f32[2, 58, 28, 28]" = torch.ops.aten.full.default([2, 58, 28, 28], 0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where: "f32[2, 58, 28, 28]" = torch.ops.aten.where.self(gt, add_1, full_default);  gt = add_1 = full_default = None

        # File: /artifact/outputs/cases2/blocks.py:17 in forward, code: return self.c2(torch.cat((a, z), 1))
        cat: "f32[2, 116, 28, 28]" = torch.ops.aten.cat.default([getitem, where], 1);  getitem = where = None
        convolution_1: "f32[2, 116, 28, 28]" = torch.ops.aten.convolution.default(cat, arg6_1, None, [1, 1], [0, 0], [1, 1], False, [0, 0], 1);  cat = arg6_1 = None
        return (convolution_1,)
