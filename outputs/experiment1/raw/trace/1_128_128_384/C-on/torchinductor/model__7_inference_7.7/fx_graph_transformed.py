class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[1, 128, 128]", arg1_1: "f32[384, 128]", arg2_1: "f32[384]"):
        # File: /artifact/outputs/experiment1/trace_case.py:29 in native_api, code: return F.linear(x, w, b)
        view: "f32[128, 128]" = torch.ops.aten.reshape.default(arg0_1, [128, 128]);  arg0_1 = None
        permute: "f32[128, 384]" = torch.ops.aten.permute.default(arg1_1, [1, 0]);  arg1_1 = None
        addmm: "f32[128, 384]" = torch.ops.aten.addmm.default(arg2_1, view, permute);  arg2_1 = view = permute = None
        view_1: "f32[1, 128, 384]" = torch.ops.aten.reshape.default(addmm, [1, 128, 384]);  addmm = None
        return (view_1,)
