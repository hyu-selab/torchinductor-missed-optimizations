"""One semantic intervention: make the SE elementwise product a kernel boundary."""
from contextlib import contextmanager
from unittest.mock import patch


@contextmanager
def se_product_boundary(off, trace, emit):
    from torch._inductor import lowering
    from torch._inductor.scheduler import Scheduler
    from torch._inductor.virtualized import V
    import torch
    op=torch.ops.aten.sum.dim_IntList
    native=lowering.lowerings[op]
    original_can_fuse=Scheduler.can_fuse
    product_buffers=set()
    def wrap(x,*args,**kw):
        node=V.get_current_node()
        source=node.meta.get('stack_trace','')
        block_stack=str(node.meta.get('nn_module_stack',{}))
        product=node.args[0]
        is_se='SqueezeExcitation' in block_stack
        is_product=getattr(product,'target',None)==torch.ops.aten.mul.Tensor
        if is_se and is_product:
            chain=[];item=x
            while item is not None and len(chain)<6:
                chain.append(type(item).__name__);item=getattr(item,'data',None)
            name=None
            if off:
                # The product has a single graph consumer, this reduction.
                assert len(product.users)==1,(product,node)
                name=x.realize()
                assert isinstance(name,str),name
                product_buffers.add(name)
            if trace: emit('sum_input',sum=node.name,product=product.name,shape=x.get_size(),ir_before=chain,forced_buffer=name,source=source[-550:])
        return native(x,*args,**kw)
    def block(self,left,right,*args,**kw):
        if off:
            buf=product_buffers.intersection(left.get_buffer_names())
            hits=buf.intersection(dep.name for dep in right.read_writes.reads)
            if hits:
                if trace: emit('retain_sum_boundary',left=left.get_name(),right=right.get_name(),product_buffers=sorted(hits))
                return False
        return original_can_fuse(self,left,right,*args,**kw)
    with patch.dict(lowering.lowerings,{op:wrap}),patch.object(Scheduler,'can_fuse',block):
        yield
