"""Print environment metadata for reproduction, without changing driver settings."""
import json
import os
import platform
import sys
from importlib.metadata import version
import torch
import triton
from torch._inductor import config


def describe(i):
    p=torch.cuda.get_device_properties(i)
    free, total=torch.cuda.mem_get_info(i)
    return dict(index=i,name=p.name,uuid=str(p.uuid),sm=[p.major,p.minor],
                properties_total_bytes=p.total_memory,cuda_free_bytes=free,cuda_total_bytes=total)


print(json.dumps(dict(python=sys.version,platform=platform.platform(),torch=torch.__version__,
  commit=torch.version.git_version,torch_config=torch.__config__.show(),torch_cuda=torch.version.cuda,
  triton=triton.__version__,cublas=version('nvidia-cublas'),cudnn=version('nvidia-cudnn-cu13'),
  cpu=platform.machine(),gpu=[describe(i) for i in range(torch.cuda.device_count())],
  default_inductor={k:str(v) for k,v in config.get_config_copy().items()},
  overrides_environment={k:v for k,v in os.environ.items() if k.startswith(('TORCH','CUDA','CUBLAS','CUDNN','NVIDIA','TRITON','OMP_'))}
),indent=2))
