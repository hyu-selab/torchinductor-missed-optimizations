


def forward(self, L_w_ : torch.Tensor, L_x_ : torch.Tensor, L_b_ : torch.Tensor):
    l_w_ = L_w_
    l_x_ = L_x_
    l_b_ = L_b_
    numpy_t = torch.ops.aten.numpy_T(l_w_);  l_w_ = None
    matmul = l_x_ @ numpy_t;  l_x_ = numpy_t = None
    add = matmul + l_b_;  matmul = l_b_ = None
    return (add,)
    