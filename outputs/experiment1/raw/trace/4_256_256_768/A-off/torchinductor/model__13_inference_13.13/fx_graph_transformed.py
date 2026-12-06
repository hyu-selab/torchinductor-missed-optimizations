class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[768, 256]", arg1_1: "f32[4, 256, 256]", arg2_1: "f32[768]"):
        # File: /artifact/outputs/experiment1/trace_case.py:20 in original, code: return x @ w.T + b
        view: "f32[1024, 256]" = torch.ops.aten.reshape.default(arg1_1, [1024, 256]);  arg1_1 = None
        permute: "f32[256, 768]" = torch.ops.aten.permute.default(arg0_1, [1, 0]);  arg0_1 = None
        mm: "f32[1024, 768]" = torch.ops.aten.mm.default(view, permute);  view = permute = None
        view_1: "f32[4, 256, 768]" = torch.ops.aten.reshape.default(mm, [4, 256, 768]);  mm = None
        add: "f32[4, 256, 768]" = torch.ops.aten.add.Tensor(view_1, arg2_1);  view_1 = arg2_1 = None
        return (add,)
