


def forward(self, L_x_ : torch.Tensor, L_w_ : torch.Tensor, L_b_ : torch.Tensor):
    l_x_ = L_x_
    l_w_ = L_w_
    l_b_ = L_b_
    flat = l_x_.reshape(-1, 256);  l_x_ = None
    numpy_t = torch.ops.aten.numpy_T(l_w_);  l_w_ = None
    matmul = flat @ numpy_t;  flat = numpy_t = None
    add = matmul + l_b_;  matmul = l_b_ = None
    reshape_1 = add.reshape(4, 256, -1);  add = None
    return (reshape_1,)
    