class <lambda>(torch.nn.Module):
    def forward(self, arg0_1: "f32[4, 256, 256]", arg1_1: "f32[768, 256]", arg2_1: "f32[768]"):
        # File: /artifact/outputs/experiment1/trace_case.py:29 in native_api, code: return F.linear(x, w, b)
        view: "f32[1024, 256]" = torch.ops.aten.reshape.default(arg0_1, [1024, 256]);  arg0_1 = None
        permute: "f32[256, 768]" = torch.ops.aten.permute.default(arg1_1, [1, 0]);  arg1_1 = None
        addmm: "f32[1024, 768]" = torch.ops.aten.addmm.default(arg2_1, view, permute);  arg2_1 = view = permute = None
        view_1: "f32[4, 256, 768]" = torch.ops.aten.reshape.default(addmm, [4, 256, 768]);  addmm = None
        return (view_1,)
