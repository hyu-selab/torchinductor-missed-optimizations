class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[384, 128]", arg1_1: "f32[1, 128, 128]", arg2_1: "f32[384]"):
        # File: /artifact/outputs/experiment1/trace_case.py:20 in original, code: return x @ w.T + b
        view: "f32[128, 128]" = torch.ops.aten.reshape.default(arg1_1, [128, 128]);  arg1_1 = None
        permute: "f32[128, 384]" = torch.ops.aten.permute.default(arg0_1, [1, 0]);  arg0_1 = None
        mm: "f32[128, 384]" = torch.ops.aten.mm.default(view, permute);  view = permute = None
        view_1: "f32[1, 128, 384]" = torch.ops.aten.reshape.default(mm, [1, 128, 384]);  mm = None
        add: "f32[1, 128, 384]" = torch.ops.aten.add.Tensor(view_1, arg2_1);  view_1 = arg2_1 = None
        return (add,)
