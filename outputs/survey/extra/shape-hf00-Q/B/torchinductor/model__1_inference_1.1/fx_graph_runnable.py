
import os
os.environ['TORCHINDUCTOR_CACHE_DIR'] = '/workspace/work/survey/cache'
os.environ['TRITON_CACHE_DIR'] = '/workspace/work/survey/triton'
os.environ['TORCHINDUCTOR_COMPILE_THREADS'] = '3'
os.environ['TORCH_HOME'] = '/workspace/work/survey/torch'
os.environ.pop('TORCHDYNAMO_REPRO_AFTER', None)
os.environ.pop('TORCHDYNAMO_REPRO_LEVEL', None)

import torch
from torch import tensor, device
import torch.fx as fx
from torch._dynamo.testing import rand_strided
import math
from math import inf
import torch._inductor.inductor_prims



import torch._dynamo.config
import torch._inductor.config
import torch._functorch.config
import torch.fx.experimental._config
torch._dynamo.config.assume_static_by_default = True
torch._dynamo.config.automatic_dynamic_shapes = False
torch._inductor.config.fx_graph_cache = False
torch._inductor.config.fx_graph_remote_cache = False
torch._inductor.config.max_autotune = False
torch._inductor.config.freezing = True
torch._inductor.config.triton.cudagraphs = False
torch._inductor.config.trace.enabled = False
torch._inductor.config.trace.save_real_tensors = False
torch._inductor.config.trace.debug_dir = '/workspace/outputs/survey/extra/shape-hf00-Q/B'
torch._inductor.config.deterministic = False
torch._functorch.config.functionalize_rng_ops = False
torch._functorch.config.enable_autograd_cache = False
torch._functorch.config.enable_remote_autograd_cache = False
torch._functorch.config.fake_tensor_allow_unsafe_data_ptr_access = True
torch._functorch.config.unlift_effect_tokens = True
torch._functorch.config.selective_decompose = False




isolate_fails_code_str = None





if "__compile_source__" in globals():
    import inspect as __after_aot_inspect
    import linecache as __after_aot_linecache
    __after_aot_filename = __after_aot_inspect.currentframe().f_code.co_filename
    __after_aot_linecache.cache[__after_aot_filename] = (
        len(__compile_source__),
        None,
        __compile_source__.splitlines(True),
        __after_aot_filename,
    )
# torch version: 2.15.0+cu132
# torch cuda version: 13.2
# torch git version: d0f2af8b66b20da4baa50644c0cd3f887a2eae2e


# CUDA Info: 
# nvcc: NVIDIA (R) Cuda compiler driver 
# Copyright (c) 2005-2025 NVIDIA Corporation 
# Built on Wed_Jul_16_07:30:01_PM_PDT_2025 
# Cuda compilation tools, release 13.0, V13.0.48 
# Build cuda_13.0.r13.0/compiler.36260728_0 

# GPU Hardware Info: 
# NVIDIA RTX PRO 4500 Blackwell : 1 

torch._higher_order_ops.triton_kernel_wrap.kernel_side_table.reset_table()

from torch.nn import *
class Repro(torch.nn.Module):
    def __init__(self) -> None:
        super().__init__()
        self.register_buffer('_frozen_param1119', torch.randint(1, size=[1, 512], dtype=torch.int64).to("cuda:0"))
        self.register_buffer('_frozen_param1120', torch.randn([384, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1121', torch.randn([1, 48, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1127', torch.randn([128, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1128', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1129', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1130', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1131', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1132', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1133', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1134', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1135', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1136', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1142', torch.randn([128, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1143', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1144', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1145', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1146', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1147', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1148', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1149', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1150', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1151', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1157', torch.randn([128, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1158', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1159', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1160', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1161', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1162', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1163', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1164', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1165', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1166', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1172', torch.randn([128, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1173', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1174', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1175', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1176', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1177', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1178', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1179', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1180', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1181', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1187', torch.randn([128, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1188', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1189', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1190', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1191', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1192', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1193', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1194', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1195', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1196', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1202', torch.randn([128, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1203', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1204', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1205', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1206', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1207', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1208', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1209', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1210', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1211', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1217', torch.randn([128, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1218', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1219', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1220', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1221', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1222', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1223', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1224', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1225', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1226', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1232', torch.randn([128, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1233', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1234', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1235', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1236', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1237', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1238', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1239', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1240', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1241', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1247', torch.randn([128, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1248', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1249', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1250', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1251', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1252', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1253', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1254', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1255', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1256', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1262', torch.randn([128, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1263', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1264', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1265', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1266', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1267', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1268', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1269', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1270', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1271', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1277', torch.randn([128, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1278', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1279', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1280', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1281', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1282', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1283', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1284', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1285', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1286', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1292', torch.randn([128, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1293', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1294', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1295', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1296', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1297', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1298', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1299', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1300', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1301', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1307', torch.randn([128, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1308', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1309', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1310', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1311', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1312', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1313', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1314', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1315', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1316', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1322', torch.randn([128, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1323', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1324', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1325', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1326', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1327', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1328', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1329', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1330', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1331', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1337', torch.randn([128, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1338', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1339', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1340', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1341', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1342', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1343', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1344', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1345', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1346', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1352', torch.randn([128, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1353', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1354', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1355', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1356', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1357', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1358', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1359', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1360', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1361', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1367', torch.randn([128, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1368', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1369', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1370', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1371', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1372', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1373', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1374', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1375', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1376', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1382', torch.randn([128, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1383', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1384', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1385', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1386', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1387', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1388', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1389', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1390', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1391', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1397', torch.randn([128, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1398', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1399', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1400', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1401', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1402', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1403', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1404', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1405', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1406', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1412', torch.randn([128, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1413', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1414', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1415', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1416', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1417', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1418', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1419', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1420', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1421', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1427', torch.randn([128, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1428', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1429', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1430', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1431', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1432', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1433', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1434', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1435', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1436', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1442', torch.randn([128, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1443', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1444', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1445', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1446', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1447', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1448', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1449', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1450', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1451', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1457', torch.randn([128, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1458', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1459', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1460', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1461', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1462', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1463', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1464', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1465', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1466', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1472', torch.randn([128, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1473', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1474', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1475', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1476', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1477', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1478', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1479', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1480', torch.randn([512, 128], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1481', torch.randn([128, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1482', torch.randn([512, 512], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1483', torch.randn([512, 30522], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1484', torch.randn([512, 2], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1485', torch.randn([384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1486', torch.randn([128, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1487', torch.randn([512, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1488', torch.randn([384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1489', torch.randn([128, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1490', torch.randn([512, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1491', torch.randn([384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1492', torch.randn([128, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1493', torch.randn([512, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1494', torch.randn([384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1495', torch.randn([128, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1496', torch.randn([512, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1497', torch.randn([384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1498', torch.randn([128, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1499', torch.randn([512, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1500', torch.randn([384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1501', torch.randn([128, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1502', torch.randn([512, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1503', torch.randn([384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1504', torch.randn([128, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1505', torch.randn([512, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1506', torch.randn([384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1507', torch.randn([128, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1508', torch.randn([512, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1509', torch.randn([384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1510', torch.randn([128, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1511', torch.randn([512, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1512', torch.randn([384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1513', torch.randn([128, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1514', torch.randn([512, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1515', torch.randn([384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1516', torch.randn([128, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1517', torch.randn([512, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1518', torch.randn([384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1519', torch.randn([128, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1520', torch.randn([512, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1521', torch.randn([384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1522', torch.randn([128, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1523', torch.randn([512, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1524', torch.randn([384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1525', torch.randn([128, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1526', torch.randn([512, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1527', torch.randn([384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1528', torch.randn([128, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1529', torch.randn([512, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1530', torch.randn([384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1531', torch.randn([128, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1532', torch.randn([512, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1533', torch.randn([384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1534', torch.randn([128, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1535', torch.randn([512, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1536', torch.randn([384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1537', torch.randn([128, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1538', torch.randn([512, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1539', torch.randn([384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1540', torch.randn([128, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1541', torch.randn([512, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1542', torch.randn([384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1543', torch.randn([128, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1544', torch.randn([512, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1545', torch.randn([384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1546', torch.randn([128, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1547', torch.randn([512, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1548', torch.randn([384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1549', torch.randn([128, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1550', torch.randn([512, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1551', torch.randn([384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1552', torch.randn([128, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1553', torch.randn([512, 384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1554', torch.randn([384], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1555', torch.randn([128, 256], dtype=torch.float32).to("cuda:0"))
        self.register_buffer('_frozen_param1556', torch.randn([512, 384], dtype=torch.float32).to("cuda:0"))
        self._frozen_param0 = torch.nn.Parameter(torch.randn([30522, 128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param2 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param4 = torch.nn.Parameter(torch.randn([2, 512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param5 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param6 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param9 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param10 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param13 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param14 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param16 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param18 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param22 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param23 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param24 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param26 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param28 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param29 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param30 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param32 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param34 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param35 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param36 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param38 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param40 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param41 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param42 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param44 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param46 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param47 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param48 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param50 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param51 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param52 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param55 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param56 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param59 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param60 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param62 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param64 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param68 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param69 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param70 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param72 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param74 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param75 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param76 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param78 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param80 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param81 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param82 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param84 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param86 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param87 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param88 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param90 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param92 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param93 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param94 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param96 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param97 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param98 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param101 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param102 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param105 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param106 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param108 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param110 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param114 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param115 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param116 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param118 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param120 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param121 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param122 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param124 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param126 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param127 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param128 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param130 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param132 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param133 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param134 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param136 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param138 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param139 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param140 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param142 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param143 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param144 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param147 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param148 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param151 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param152 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param154 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param156 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param160 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param161 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param162 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param164 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param166 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param167 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param168 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param170 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param172 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param173 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param174 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param176 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param178 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param179 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param180 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param182 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param184 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param185 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param186 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param188 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param189 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param190 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param193 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param194 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param197 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param198 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param200 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param202 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param206 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param207 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param208 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param210 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param212 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param213 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param214 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param216 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param218 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param219 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param220 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param222 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param224 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param225 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param226 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param228 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param230 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param231 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param232 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param234 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param235 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param236 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param239 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param240 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param243 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param244 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param246 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param248 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param252 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param253 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param254 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param256 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param258 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param259 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param260 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param262 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param264 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param265 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param266 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param268 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param270 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param271 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param272 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param274 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param276 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param277 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param278 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param280 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param281 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param282 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param285 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param286 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param289 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param290 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param292 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param294 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param298 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param299 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param300 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param302 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param304 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param305 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param306 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param308 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param310 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param311 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param312 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param314 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param316 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param317 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param318 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param320 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param322 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param323 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param324 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param326 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param327 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param328 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param331 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param332 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param335 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param336 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param338 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param340 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param344 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param345 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param346 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param348 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param350 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param351 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param352 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param354 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param356 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param357 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param358 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param360 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param362 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param363 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param364 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param366 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param368 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param369 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param370 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param372 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param373 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param374 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param377 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param378 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param381 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param382 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param384 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param386 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param390 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param391 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param392 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param394 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param396 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param397 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param398 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param400 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param402 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param403 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param404 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param406 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param408 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param409 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param410 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param412 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param414 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param415 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param416 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param418 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param419 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param420 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param423 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param424 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param427 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param428 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param430 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param432 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param436 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param437 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param438 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param440 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param442 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param443 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param444 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param446 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param448 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param449 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param450 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param452 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param454 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param455 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param456 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param458 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param460 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param461 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param462 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param464 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param465 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param466 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param469 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param470 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param473 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param474 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param476 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param478 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param482 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param483 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param484 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param486 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param488 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param489 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param490 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param492 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param494 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param495 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param496 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param498 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param500 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param501 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param502 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param504 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param506 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param507 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param508 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param510 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param511 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param512 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param515 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param516 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param519 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param520 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param522 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param524 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param528 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param529 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param530 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param532 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param534 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param535 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param536 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param538 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param540 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param541 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param542 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param544 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param546 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param547 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param548 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param550 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param552 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param553 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param554 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param556 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param557 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param558 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param561 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param562 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param565 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param566 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param568 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param570 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param574 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param575 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param576 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param578 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param580 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param581 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param582 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param584 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param586 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param587 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param588 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param590 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param592 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param593 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param594 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param596 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param598 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param599 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param600 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param602 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param603 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param604 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param607 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param608 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param611 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param612 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param614 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param616 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param620 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param621 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param622 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param624 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param626 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param627 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param628 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param630 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param632 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param633 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param634 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param636 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param638 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param639 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param640 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param642 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param644 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param645 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param646 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param648 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param649 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param650 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param653 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param654 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param657 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param658 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param660 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param662 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param666 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param667 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param668 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param670 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param672 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param673 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param674 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param676 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param678 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param679 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param680 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param682 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param684 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param685 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param686 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param688 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param690 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param691 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param692 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param694 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param695 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param696 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param699 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param700 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param703 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param704 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param706 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param708 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param712 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param713 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param714 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param716 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param718 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param719 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param720 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param722 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param724 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param725 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param726 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param728 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param730 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param731 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param732 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param734 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param736 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param737 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param738 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param740 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param741 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param742 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param745 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param746 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param749 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param750 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param752 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param754 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param758 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param759 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param760 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param762 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param764 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param765 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param766 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param768 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param770 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param771 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param772 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param774 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param776 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param777 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param778 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param780 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param782 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param783 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param784 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param786 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param787 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param788 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param791 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param792 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param795 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param796 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param798 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param800 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param804 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param805 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param806 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param808 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param810 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param811 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param812 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param814 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param816 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param817 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param818 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param820 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param822 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param823 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param824 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param826 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param828 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param829 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param830 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param832 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param833 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param834 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param837 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param838 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param841 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param842 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param844 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param846 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param850 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param851 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param852 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param854 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param856 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param857 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param858 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param860 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param862 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param863 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param864 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param866 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param868 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param869 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param870 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param872 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param874 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param875 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param876 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param878 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param879 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param880 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param883 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param884 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param887 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param888 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param890 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param892 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param896 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param897 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param898 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param900 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param902 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param903 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param904 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param906 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param908 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param909 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param910 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param912 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param914 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param915 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param916 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param918 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param920 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param921 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param922 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param924 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param925 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param926 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param929 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param930 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param933 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param934 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param936 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param938 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param942 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param943 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param944 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param946 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param948 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param949 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param950 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param952 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param954 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param955 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param956 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param958 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param960 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param961 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param962 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param964 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param966 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param967 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param968 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param970 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param971 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param972 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param975 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param976 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param979 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param980 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param982 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param984 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param988 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param989 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param990 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param992 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param994 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param995 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param996 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param998 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1000 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1001 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1002 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1004 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1006 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1007 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1008 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1010 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1012 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1013 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1014 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1016 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1017 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1018 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1021 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1022 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1025 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1026 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1028 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1030 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1034 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1035 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1036 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1038 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1040 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1041 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1042 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1044 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1046 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1047 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1048 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1050 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1052 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1053 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1054 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1056 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1058 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1059 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1060 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1062 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1063 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1064 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1067 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1068 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1071 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1072 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1074 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1076 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1080 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1081 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1082 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1084 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1086 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1087 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1088 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1090 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1092 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1093 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1094 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1096 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1098 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1099 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1100 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1102 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1104 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1105 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1106 = torch.nn.Parameter(torch.randn([128], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1108 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1109 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1110 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1112 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1113 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1114 = torch.nn.Parameter(torch.randn([512], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1116 = torch.nn.Parameter(torch.randn([30522], dtype=torch.float32, device="cuda:0"))
        self._frozen_param1118 = torch.nn.Parameter(torch.randn([2], dtype=torch.float32, device="cuda:0"))



    def forward(self, arg1120_1):
        arg0_1 = self._frozen_param0
        arg2_1 = self._frozen_param2
        arg4_1 = self._frozen_param4
        arg5_1 = self._frozen_param5
        arg6_1 = self._frozen_param6
        arg9_1 = self._frozen_param9
        arg10_1 = self._frozen_param10
        arg13_1 = self._frozen_param13
        arg14_1 = self._frozen_param14
        arg16_1 = self._frozen_param16
        arg18_1 = self._frozen_param18
        arg22_1 = self._frozen_param22
        arg23_1 = self._frozen_param23
        arg24_1 = self._frozen_param24
        arg26_1 = self._frozen_param26
        arg28_1 = self._frozen_param28
        arg29_1 = self._frozen_param29
        arg30_1 = self._frozen_param30
        arg32_1 = self._frozen_param32
        arg34_1 = self._frozen_param34
        arg35_1 = self._frozen_param35
        arg36_1 = self._frozen_param36
        arg38_1 = self._frozen_param38
        arg40_1 = self._frozen_param40
        arg41_1 = self._frozen_param41
        arg42_1 = self._frozen_param42
        arg44_1 = self._frozen_param44
        arg46_1 = self._frozen_param46
        arg47_1 = self._frozen_param47
        arg48_1 = self._frozen_param48
        arg50_1 = self._frozen_param50
        arg51_1 = self._frozen_param51
        arg52_1 = self._frozen_param52
        arg55_1 = self._frozen_param55
        arg56_1 = self._frozen_param56
        arg59_1 = self._frozen_param59
        arg60_1 = self._frozen_param60
        arg62_1 = self._frozen_param62
        arg64_1 = self._frozen_param64
        arg68_1 = self._frozen_param68
        arg69_1 = self._frozen_param69
        arg70_1 = self._frozen_param70
        arg72_1 = self._frozen_param72
        arg74_1 = self._frozen_param74
        arg75_1 = self._frozen_param75
        arg76_1 = self._frozen_param76
        arg78_1 = self._frozen_param78
        arg80_1 = self._frozen_param80
        arg81_1 = self._frozen_param81
        arg82_1 = self._frozen_param82
        arg84_1 = self._frozen_param84
        arg86_1 = self._frozen_param86
        arg87_1 = self._frozen_param87
        arg88_1 = self._frozen_param88
        arg90_1 = self._frozen_param90
        arg92_1 = self._frozen_param92
        arg93_1 = self._frozen_param93
        arg94_1 = self._frozen_param94
        arg96_1 = self._frozen_param96
        arg97_1 = self._frozen_param97
        arg98_1 = self._frozen_param98
        arg101_1 = self._frozen_param101
        arg102_1 = self._frozen_param102
        arg105_1 = self._frozen_param105
        arg106_1 = self._frozen_param106
        arg108_1 = self._frozen_param108
        arg110_1 = self._frozen_param110
        arg114_1 = self._frozen_param114
        arg115_1 = self._frozen_param115
        arg116_1 = self._frozen_param116
        arg118_1 = self._frozen_param118
        arg120_1 = self._frozen_param120
        arg121_1 = self._frozen_param121
        arg122_1 = self._frozen_param122
        arg124_1 = self._frozen_param124
        arg126_1 = self._frozen_param126
        arg127_1 = self._frozen_param127
        arg128_1 = self._frozen_param128
        arg130_1 = self._frozen_param130
        arg132_1 = self._frozen_param132
        arg133_1 = self._frozen_param133
        arg134_1 = self._frozen_param134
        arg136_1 = self._frozen_param136
        arg138_1 = self._frozen_param138
        arg139_1 = self._frozen_param139
        arg140_1 = self._frozen_param140
        arg142_1 = self._frozen_param142
        arg143_1 = self._frozen_param143
        arg144_1 = self._frozen_param144
        arg147_1 = self._frozen_param147
        arg148_1 = self._frozen_param148
        arg151_1 = self._frozen_param151
        arg152_1 = self._frozen_param152
        arg154_1 = self._frozen_param154
        arg156_1 = self._frozen_param156
        arg160_1 = self._frozen_param160
        arg161_1 = self._frozen_param161
        arg162_1 = self._frozen_param162
        arg164_1 = self._frozen_param164
        arg166_1 = self._frozen_param166
        arg167_1 = self._frozen_param167
        arg168_1 = self._frozen_param168
        arg170_1 = self._frozen_param170
        arg172_1 = self._frozen_param172
        arg173_1 = self._frozen_param173
        arg174_1 = self._frozen_param174
        arg176_1 = self._frozen_param176
        arg178_1 = self._frozen_param178
        arg179_1 = self._frozen_param179
        arg180_1 = self._frozen_param180
        arg182_1 = self._frozen_param182
        arg184_1 = self._frozen_param184
        arg185_1 = self._frozen_param185
        arg186_1 = self._frozen_param186
        arg188_1 = self._frozen_param188
        arg189_1 = self._frozen_param189
        arg190_1 = self._frozen_param190
        arg193_1 = self._frozen_param193
        arg194_1 = self._frozen_param194
        arg197_1 = self._frozen_param197
        arg198_1 = self._frozen_param198
        arg200_1 = self._frozen_param200
        arg202_1 = self._frozen_param202
        arg206_1 = self._frozen_param206
        arg207_1 = self._frozen_param207
        arg208_1 = self._frozen_param208
        arg210_1 = self._frozen_param210
        arg212_1 = self._frozen_param212
        arg213_1 = self._frozen_param213
        arg214_1 = self._frozen_param214
        arg216_1 = self._frozen_param216
        arg218_1 = self._frozen_param218
        arg219_1 = self._frozen_param219
        arg220_1 = self._frozen_param220
        arg222_1 = self._frozen_param222
        arg224_1 = self._frozen_param224
        arg225_1 = self._frozen_param225
        arg226_1 = self._frozen_param226
        arg228_1 = self._frozen_param228
        arg230_1 = self._frozen_param230
        arg231_1 = self._frozen_param231
        arg232_1 = self._frozen_param232
        arg234_1 = self._frozen_param234
        arg235_1 = self._frozen_param235
        arg236_1 = self._frozen_param236
        arg239_1 = self._frozen_param239
        arg240_1 = self._frozen_param240
        arg243_1 = self._frozen_param243
        arg244_1 = self._frozen_param244
        arg246_1 = self._frozen_param246
        arg248_1 = self._frozen_param248
        arg252_1 = self._frozen_param252
        arg253_1 = self._frozen_param253
        arg254_1 = self._frozen_param254
        arg256_1 = self._frozen_param256
        arg258_1 = self._frozen_param258
        arg259_1 = self._frozen_param259
        arg260_1 = self._frozen_param260
        arg262_1 = self._frozen_param262
        arg264_1 = self._frozen_param264
        arg265_1 = self._frozen_param265
        arg266_1 = self._frozen_param266
        arg268_1 = self._frozen_param268
        arg270_1 = self._frozen_param270
        arg271_1 = self._frozen_param271
        arg272_1 = self._frozen_param272
        arg274_1 = self._frozen_param274
        arg276_1 = self._frozen_param276
        arg277_1 = self._frozen_param277
        arg278_1 = self._frozen_param278
        arg280_1 = self._frozen_param280
        arg281_1 = self._frozen_param281
        arg282_1 = self._frozen_param282
        arg285_1 = self._frozen_param285
        arg286_1 = self._frozen_param286
        arg289_1 = self._frozen_param289
        arg290_1 = self._frozen_param290
        arg292_1 = self._frozen_param292
        arg294_1 = self._frozen_param294
        arg298_1 = self._frozen_param298
        arg299_1 = self._frozen_param299
        arg300_1 = self._frozen_param300
        arg302_1 = self._frozen_param302
        arg304_1 = self._frozen_param304
        arg305_1 = self._frozen_param305
        arg306_1 = self._frozen_param306
        arg308_1 = self._frozen_param308
        arg310_1 = self._frozen_param310
        arg311_1 = self._frozen_param311
        arg312_1 = self._frozen_param312
        arg314_1 = self._frozen_param314
        arg316_1 = self._frozen_param316
        arg317_1 = self._frozen_param317
        arg318_1 = self._frozen_param318
        arg320_1 = self._frozen_param320
        arg322_1 = self._frozen_param322
        arg323_1 = self._frozen_param323
        arg324_1 = self._frozen_param324
        arg326_1 = self._frozen_param326
        arg327_1 = self._frozen_param327
        arg328_1 = self._frozen_param328
        arg331_1 = self._frozen_param331
        arg332_1 = self._frozen_param332
        arg335_1 = self._frozen_param335
        arg336_1 = self._frozen_param336
        arg338_1 = self._frozen_param338
        arg340_1 = self._frozen_param340
        arg344_1 = self._frozen_param344
        arg345_1 = self._frozen_param345
        arg346_1 = self._frozen_param346
        arg348_1 = self._frozen_param348
        arg350_1 = self._frozen_param350
        arg351_1 = self._frozen_param351
        arg352_1 = self._frozen_param352
        arg354_1 = self._frozen_param354
        arg356_1 = self._frozen_param356
        arg357_1 = self._frozen_param357
        arg358_1 = self._frozen_param358
        arg360_1 = self._frozen_param360
        arg362_1 = self._frozen_param362
        arg363_1 = self._frozen_param363
        arg364_1 = self._frozen_param364
        arg366_1 = self._frozen_param366
        arg368_1 = self._frozen_param368
        arg369_1 = self._frozen_param369
        arg370_1 = self._frozen_param370
        arg372_1 = self._frozen_param372
        arg373_1 = self._frozen_param373
        arg374_1 = self._frozen_param374
        arg377_1 = self._frozen_param377
        arg378_1 = self._frozen_param378
        arg381_1 = self._frozen_param381
        arg382_1 = self._frozen_param382
        arg384_1 = self._frozen_param384
        arg386_1 = self._frozen_param386
        arg390_1 = self._frozen_param390
        arg391_1 = self._frozen_param391
        arg392_1 = self._frozen_param392
        arg394_1 = self._frozen_param394
        arg396_1 = self._frozen_param396
        arg397_1 = self._frozen_param397
        arg398_1 = self._frozen_param398
        arg400_1 = self._frozen_param400
        arg402_1 = self._frozen_param402
        arg403_1 = self._frozen_param403
        arg404_1 = self._frozen_param404
        arg406_1 = self._frozen_param406
        arg408_1 = self._frozen_param408
        arg409_1 = self._frozen_param409
        arg410_1 = self._frozen_param410
        arg412_1 = self._frozen_param412
        arg414_1 = self._frozen_param414
        arg415_1 = self._frozen_param415
        arg416_1 = self._frozen_param416
        arg418_1 = self._frozen_param418
        arg419_1 = self._frozen_param419
        arg420_1 = self._frozen_param420
        arg423_1 = self._frozen_param423
        arg424_1 = self._frozen_param424
        arg427_1 = self._frozen_param427
        arg428_1 = self._frozen_param428
        arg430_1 = self._frozen_param430
        arg432_1 = self._frozen_param432
        arg436_1 = self._frozen_param436
        arg437_1 = self._frozen_param437
        arg438_1 = self._frozen_param438
        arg440_1 = self._frozen_param440
        arg442_1 = self._frozen_param442
        arg443_1 = self._frozen_param443
        arg444_1 = self._frozen_param444
        arg446_1 = self._frozen_param446
        arg448_1 = self._frozen_param448
        arg449_1 = self._frozen_param449
        arg450_1 = self._frozen_param450
        arg452_1 = self._frozen_param452
        arg454_1 = self._frozen_param454
        arg455_1 = self._frozen_param455
        arg456_1 = self._frozen_param456
        arg458_1 = self._frozen_param458
        arg460_1 = self._frozen_param460
        arg461_1 = self._frozen_param461
        arg462_1 = self._frozen_param462
        arg464_1 = self._frozen_param464
        arg465_1 = self._frozen_param465
        arg466_1 = self._frozen_param466
        arg469_1 = self._frozen_param469
        arg470_1 = self._frozen_param470
        arg473_1 = self._frozen_param473
        arg474_1 = self._frozen_param474
        arg476_1 = self._frozen_param476
        arg478_1 = self._frozen_param478
        arg482_1 = self._frozen_param482
        arg483_1 = self._frozen_param483
        arg484_1 = self._frozen_param484
        arg486_1 = self._frozen_param486
        arg488_1 = self._frozen_param488
        arg489_1 = self._frozen_param489
        arg490_1 = self._frozen_param490
        arg492_1 = self._frozen_param492
        arg494_1 = self._frozen_param494
        arg495_1 = self._frozen_param495
        arg496_1 = self._frozen_param496
        arg498_1 = self._frozen_param498
        arg500_1 = self._frozen_param500
        arg501_1 = self._frozen_param501
        arg502_1 = self._frozen_param502
        arg504_1 = self._frozen_param504
        arg506_1 = self._frozen_param506
        arg507_1 = self._frozen_param507
        arg508_1 = self._frozen_param508
        arg510_1 = self._frozen_param510
        arg511_1 = self._frozen_param511
        arg512_1 = self._frozen_param512
        arg515_1 = self._frozen_param515
        arg516_1 = self._frozen_param516
        arg519_1 = self._frozen_param519
        arg520_1 = self._frozen_param520
        arg522_1 = self._frozen_param522
        arg524_1 = self._frozen_param524
        arg528_1 = self._frozen_param528
        arg529_1 = self._frozen_param529
        arg530_1 = self._frozen_param530
        arg532_1 = self._frozen_param532
        arg534_1 = self._frozen_param534
        arg535_1 = self._frozen_param535
        arg536_1 = self._frozen_param536
        arg538_1 = self._frozen_param538
        arg540_1 = self._frozen_param540
        arg541_1 = self._frozen_param541
        arg542_1 = self._frozen_param542
        arg544_1 = self._frozen_param544
        arg546_1 = self._frozen_param546
        arg547_1 = self._frozen_param547
        arg548_1 = self._frozen_param548
        arg550_1 = self._frozen_param550
        arg552_1 = self._frozen_param552
        arg553_1 = self._frozen_param553
        arg554_1 = self._frozen_param554
        arg556_1 = self._frozen_param556
        arg557_1 = self._frozen_param557
        arg558_1 = self._frozen_param558
        arg561_1 = self._frozen_param561
        arg562_1 = self._frozen_param562
        arg565_1 = self._frozen_param565
        arg566_1 = self._frozen_param566
        arg568_1 = self._frozen_param568
        arg570_1 = self._frozen_param570
        arg574_1 = self._frozen_param574
        arg575_1 = self._frozen_param575
        arg576_1 = self._frozen_param576
        arg578_1 = self._frozen_param578
        arg580_1 = self._frozen_param580
        arg581_1 = self._frozen_param581
        arg582_1 = self._frozen_param582
        arg584_1 = self._frozen_param584
        arg586_1 = self._frozen_param586
        arg587_1 = self._frozen_param587
        arg588_1 = self._frozen_param588
        arg590_1 = self._frozen_param590
        arg592_1 = self._frozen_param592
        arg593_1 = self._frozen_param593
        arg594_1 = self._frozen_param594
        arg596_1 = self._frozen_param596
        arg598_1 = self._frozen_param598
        arg599_1 = self._frozen_param599
        arg600_1 = self._frozen_param600
        arg602_1 = self._frozen_param602
        arg603_1 = self._frozen_param603
        arg604_1 = self._frozen_param604
        arg607_1 = self._frozen_param607
        arg608_1 = self._frozen_param608
        arg611_1 = self._frozen_param611
        arg612_1 = self._frozen_param612
        arg614_1 = self._frozen_param614
        arg616_1 = self._frozen_param616
        arg620_1 = self._frozen_param620
        arg621_1 = self._frozen_param621
        arg622_1 = self._frozen_param622
        arg624_1 = self._frozen_param624
        arg626_1 = self._frozen_param626
        arg627_1 = self._frozen_param627
        arg628_1 = self._frozen_param628
        arg630_1 = self._frozen_param630
        arg632_1 = self._frozen_param632
        arg633_1 = self._frozen_param633
        arg634_1 = self._frozen_param634
        arg636_1 = self._frozen_param636
        arg638_1 = self._frozen_param638
        arg639_1 = self._frozen_param639
        arg640_1 = self._frozen_param640
        arg642_1 = self._frozen_param642
        arg644_1 = self._frozen_param644
        arg645_1 = self._frozen_param645
        arg646_1 = self._frozen_param646
        arg648_1 = self._frozen_param648
        arg649_1 = self._frozen_param649
        arg650_1 = self._frozen_param650
        arg653_1 = self._frozen_param653
        arg654_1 = self._frozen_param654
        arg657_1 = self._frozen_param657
        arg658_1 = self._frozen_param658
        arg660_1 = self._frozen_param660
        arg662_1 = self._frozen_param662
        arg666_1 = self._frozen_param666
        arg667_1 = self._frozen_param667
        arg668_1 = self._frozen_param668
        arg670_1 = self._frozen_param670
        arg672_1 = self._frozen_param672
        arg673_1 = self._frozen_param673
        arg674_1 = self._frozen_param674
        arg676_1 = self._frozen_param676
        arg678_1 = self._frozen_param678
        arg679_1 = self._frozen_param679
        arg680_1 = self._frozen_param680
        arg682_1 = self._frozen_param682
        arg684_1 = self._frozen_param684
        arg685_1 = self._frozen_param685
        arg686_1 = self._frozen_param686
        arg688_1 = self._frozen_param688
        arg690_1 = self._frozen_param690
        arg691_1 = self._frozen_param691
        arg692_1 = self._frozen_param692
        arg694_1 = self._frozen_param694
        arg695_1 = self._frozen_param695
        arg696_1 = self._frozen_param696
        arg699_1 = self._frozen_param699
        arg700_1 = self._frozen_param700
        arg703_1 = self._frozen_param703
        arg704_1 = self._frozen_param704
        arg706_1 = self._frozen_param706
        arg708_1 = self._frozen_param708
        arg712_1 = self._frozen_param712
        arg713_1 = self._frozen_param713
        arg714_1 = self._frozen_param714
        arg716_1 = self._frozen_param716
        arg718_1 = self._frozen_param718
        arg719_1 = self._frozen_param719
        arg720_1 = self._frozen_param720
        arg722_1 = self._frozen_param722
        arg724_1 = self._frozen_param724
        arg725_1 = self._frozen_param725
        arg726_1 = self._frozen_param726
        arg728_1 = self._frozen_param728
        arg730_1 = self._frozen_param730
        arg731_1 = self._frozen_param731
        arg732_1 = self._frozen_param732
        arg734_1 = self._frozen_param734
        arg736_1 = self._frozen_param736
        arg737_1 = self._frozen_param737
        arg738_1 = self._frozen_param738
        arg740_1 = self._frozen_param740
        arg741_1 = self._frozen_param741
        arg742_1 = self._frozen_param742
        arg745_1 = self._frozen_param745
        arg746_1 = self._frozen_param746
        arg749_1 = self._frozen_param749
        arg750_1 = self._frozen_param750
        arg752_1 = self._frozen_param752
        arg754_1 = self._frozen_param754
        arg758_1 = self._frozen_param758
        arg759_1 = self._frozen_param759
        arg760_1 = self._frozen_param760
        arg762_1 = self._frozen_param762
        arg764_1 = self._frozen_param764
        arg765_1 = self._frozen_param765
        arg766_1 = self._frozen_param766
        arg768_1 = self._frozen_param768
        arg770_1 = self._frozen_param770
        arg771_1 = self._frozen_param771
        arg772_1 = self._frozen_param772
        arg774_1 = self._frozen_param774
        arg776_1 = self._frozen_param776
        arg777_1 = self._frozen_param777
        arg778_1 = self._frozen_param778
        arg780_1 = self._frozen_param780
        arg782_1 = self._frozen_param782
        arg783_1 = self._frozen_param783
        arg784_1 = self._frozen_param784
        arg786_1 = self._frozen_param786
        arg787_1 = self._frozen_param787
        arg788_1 = self._frozen_param788
        arg791_1 = self._frozen_param791
        arg792_1 = self._frozen_param792
        arg795_1 = self._frozen_param795
        arg796_1 = self._frozen_param796
        arg798_1 = self._frozen_param798
        arg800_1 = self._frozen_param800
        arg804_1 = self._frozen_param804
        arg805_1 = self._frozen_param805
        arg806_1 = self._frozen_param806
        arg808_1 = self._frozen_param808
        arg810_1 = self._frozen_param810
        arg811_1 = self._frozen_param811
        arg812_1 = self._frozen_param812
        arg814_1 = self._frozen_param814
        arg816_1 = self._frozen_param816
        arg817_1 = self._frozen_param817
        arg818_1 = self._frozen_param818
        arg820_1 = self._frozen_param820
        arg822_1 = self._frozen_param822
        arg823_1 = self._frozen_param823
        arg824_1 = self._frozen_param824
        arg826_1 = self._frozen_param826
        arg828_1 = self._frozen_param828
        arg829_1 = self._frozen_param829
        arg830_1 = self._frozen_param830
        arg832_1 = self._frozen_param832
        arg833_1 = self._frozen_param833
        arg834_1 = self._frozen_param834
        arg837_1 = self._frozen_param837
        arg838_1 = self._frozen_param838
        arg841_1 = self._frozen_param841
        arg842_1 = self._frozen_param842
        arg844_1 = self._frozen_param844
        arg846_1 = self._frozen_param846
        arg850_1 = self._frozen_param850
        arg851_1 = self._frozen_param851
        arg852_1 = self._frozen_param852
        arg854_1 = self._frozen_param854
        arg856_1 = self._frozen_param856
        arg857_1 = self._frozen_param857
        arg858_1 = self._frozen_param858
        arg860_1 = self._frozen_param860
        arg862_1 = self._frozen_param862
        arg863_1 = self._frozen_param863
        arg864_1 = self._frozen_param864
        arg866_1 = self._frozen_param866
        arg868_1 = self._frozen_param868
        arg869_1 = self._frozen_param869
        arg870_1 = self._frozen_param870
        arg872_1 = self._frozen_param872
        arg874_1 = self._frozen_param874
        arg875_1 = self._frozen_param875
        arg876_1 = self._frozen_param876
        arg878_1 = self._frozen_param878
        arg879_1 = self._frozen_param879
        arg880_1 = self._frozen_param880
        arg883_1 = self._frozen_param883
        arg884_1 = self._frozen_param884
        arg887_1 = self._frozen_param887
        arg888_1 = self._frozen_param888
        arg890_1 = self._frozen_param890
        arg892_1 = self._frozen_param892
        arg896_1 = self._frozen_param896
        arg897_1 = self._frozen_param897
        arg898_1 = self._frozen_param898
        arg900_1 = self._frozen_param900
        arg902_1 = self._frozen_param902
        arg903_1 = self._frozen_param903
        arg904_1 = self._frozen_param904
        arg906_1 = self._frozen_param906
        arg908_1 = self._frozen_param908
        arg909_1 = self._frozen_param909
        arg910_1 = self._frozen_param910
        arg912_1 = self._frozen_param912
        arg914_1 = self._frozen_param914
        arg915_1 = self._frozen_param915
        arg916_1 = self._frozen_param916
        arg918_1 = self._frozen_param918
        arg920_1 = self._frozen_param920
        arg921_1 = self._frozen_param921
        arg922_1 = self._frozen_param922
        arg924_1 = self._frozen_param924
        arg925_1 = self._frozen_param925
        arg926_1 = self._frozen_param926
        arg929_1 = self._frozen_param929
        arg930_1 = self._frozen_param930
        arg933_1 = self._frozen_param933
        arg934_1 = self._frozen_param934
        arg936_1 = self._frozen_param936
        arg938_1 = self._frozen_param938
        arg942_1 = self._frozen_param942
        arg943_1 = self._frozen_param943
        arg944_1 = self._frozen_param944
        arg946_1 = self._frozen_param946
        arg948_1 = self._frozen_param948
        arg949_1 = self._frozen_param949
        arg950_1 = self._frozen_param950
        arg952_1 = self._frozen_param952
        arg954_1 = self._frozen_param954
        arg955_1 = self._frozen_param955
        arg956_1 = self._frozen_param956
        arg958_1 = self._frozen_param958
        arg960_1 = self._frozen_param960
        arg961_1 = self._frozen_param961
        arg962_1 = self._frozen_param962
        arg964_1 = self._frozen_param964
        arg966_1 = self._frozen_param966
        arg967_1 = self._frozen_param967
        arg968_1 = self._frozen_param968
        arg970_1 = self._frozen_param970
        arg971_1 = self._frozen_param971
        arg972_1 = self._frozen_param972
        arg975_1 = self._frozen_param975
        arg976_1 = self._frozen_param976
        arg979_1 = self._frozen_param979
        arg980_1 = self._frozen_param980
        arg982_1 = self._frozen_param982
        arg984_1 = self._frozen_param984
        arg988_1 = self._frozen_param988
        arg989_1 = self._frozen_param989
        arg990_1 = self._frozen_param990
        arg992_1 = self._frozen_param992
        arg994_1 = self._frozen_param994
        arg995_1 = self._frozen_param995
        arg996_1 = self._frozen_param996
        arg998_1 = self._frozen_param998
        arg1000_1 = self._frozen_param1000
        arg1001_1 = self._frozen_param1001
        arg1002_1 = self._frozen_param1002
        arg1004_1 = self._frozen_param1004
        arg1006_1 = self._frozen_param1006
        arg1007_1 = self._frozen_param1007
        arg1008_1 = self._frozen_param1008
        arg1010_1 = self._frozen_param1010
        arg1012_1 = self._frozen_param1012
        arg1013_1 = self._frozen_param1013
        arg1014_1 = self._frozen_param1014
        arg1016_1 = self._frozen_param1016
        arg1017_1 = self._frozen_param1017
        arg1018_1 = self._frozen_param1018
        arg1021_1 = self._frozen_param1021
        arg1022_1 = self._frozen_param1022
        arg1025_1 = self._frozen_param1025
        arg1026_1 = self._frozen_param1026
        arg1028_1 = self._frozen_param1028
        arg1030_1 = self._frozen_param1030
        arg1034_1 = self._frozen_param1034
        arg1035_1 = self._frozen_param1035
        arg1036_1 = self._frozen_param1036
        arg1038_1 = self._frozen_param1038
        arg1040_1 = self._frozen_param1040
        arg1041_1 = self._frozen_param1041
        arg1042_1 = self._frozen_param1042
        arg1044_1 = self._frozen_param1044
        arg1046_1 = self._frozen_param1046
        arg1047_1 = self._frozen_param1047
        arg1048_1 = self._frozen_param1048
        arg1050_1 = self._frozen_param1050
        arg1052_1 = self._frozen_param1052
        arg1053_1 = self._frozen_param1053
        arg1054_1 = self._frozen_param1054
        arg1056_1 = self._frozen_param1056
        arg1058_1 = self._frozen_param1058
        arg1059_1 = self._frozen_param1059
        arg1060_1 = self._frozen_param1060
        arg1062_1 = self._frozen_param1062
        arg1063_1 = self._frozen_param1063
        arg1064_1 = self._frozen_param1064
        arg1067_1 = self._frozen_param1067
        arg1068_1 = self._frozen_param1068
        arg1071_1 = self._frozen_param1071
        arg1072_1 = self._frozen_param1072
        arg1074_1 = self._frozen_param1074
        arg1076_1 = self._frozen_param1076
        arg1080_1 = self._frozen_param1080
        arg1081_1 = self._frozen_param1081
        arg1082_1 = self._frozen_param1082
        arg1084_1 = self._frozen_param1084
        arg1086_1 = self._frozen_param1086
        arg1087_1 = self._frozen_param1087
        arg1088_1 = self._frozen_param1088
        arg1090_1 = self._frozen_param1090
        arg1092_1 = self._frozen_param1092
        arg1093_1 = self._frozen_param1093
        arg1094_1 = self._frozen_param1094
        arg1096_1 = self._frozen_param1096
        arg1098_1 = self._frozen_param1098
        arg1099_1 = self._frozen_param1099
        arg1100_1 = self._frozen_param1100
        arg1102_1 = self._frozen_param1102
        arg1104_1 = self._frozen_param1104
        arg1105_1 = self._frozen_param1105
        arg1106_1 = self._frozen_param1106
        arg1108_1 = self._frozen_param1108
        arg1109_1 = self._frozen_param1109
        arg1110_1 = self._frozen_param1110
        arg1112_1 = self._frozen_param1112
        arg1113_1 = self._frozen_param1113
        arg1114_1 = self._frozen_param1114
        arg1116_1 = self._frozen_param1116
        arg1118_1 = self._frozen_param1118
        full_default = torch.ops.aten.full.default([1, 48], 0, dtype = torch.int64, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        embedding = torch.ops.aten.embedding.default(arg0_1, arg1120_1, 0);  arg0_1 = arg1120_1 = None
        slice_2 = torch.ops.aten.slice.Tensor(embedding, 1, 1, 9223372036854775807)
        constant_pad_nd = torch.ops.aten.constant_pad_nd.default(slice_2, [0, 0, 0, 1, 0, 0], 0.0);  slice_2 = None
        slice_3 = torch.ops.aten.slice.Tensor(embedding, 1, 0, -1)
        constant_pad_nd_1 = torch.ops.aten.constant_pad_nd.default(slice_3, [0, 0, 1, 0, 0, 0], 0.0);  slice_3 = None
        cat = torch.ops.aten.cat.default([constant_pad_nd, embedding, constant_pad_nd_1], 2);  constant_pad_nd = embedding = constant_pad_nd_1 = None
        view = torch.ops.aten.reshape.default(cat, [48, 384]);  cat = None
        permute = self._frozen_param1120
        addmm = torch.ops.aten.addmm.default(arg2_1, view, permute);  arg2_1 = view = permute = None
        view_1 = torch.ops.aten.reshape.default(addmm, [1, 48, 512]);  addmm = None
        embedding_1 = self._frozen_param1121
        embedding_2 = torch.ops.aten.embedding.default(arg4_1, full_default);  arg4_1 = full_default = None
        add = torch.ops.aten.add.Tensor(view_1, embedding_1);  view_1 = embedding_1 = None
        add_1 = torch.ops.aten.add.Tensor(add, embedding_2);  add = embedding_2 = None
        mul = torch.ops.aten.mul.Tensor(add_1, arg5_1);  add_1 = arg5_1 = None
        add_2 = torch.ops.aten.add.Tensor(mul, arg6_1);  mul = arg6_1 = None
        full_default_1 = torch.ops.aten.full.default([1, 48], True, dtype = torch.bool, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        iota = torch.ops.prims.iota.default(1, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        iota_2 = torch.ops.prims.iota.default(48, start = 0, step = 1, dtype = torch.int64, device = device(type='cuda', index=0), requires_grad = False)
        unsqueeze = torch.ops.aten.unsqueeze.default(iota, 1);  iota = None
        unsqueeze_1 = torch.ops.aten.unsqueeze.default(unsqueeze, 2);  unsqueeze = None
        unsqueeze_2 = torch.ops.aten.unsqueeze.default(unsqueeze_1, 3);  unsqueeze_1 = None
        unsqueeze_3 = torch.ops.aten.unsqueeze.default(iota_2, 0);  iota_2 = None
        unsqueeze_4 = torch.ops.aten.unsqueeze.default(unsqueeze_3, 1);  unsqueeze_3 = None
        unsqueeze_5 = torch.ops.aten.unsqueeze.default(unsqueeze_4, 3)
        unsqueeze_8 = torch.ops.aten.unsqueeze.default(unsqueeze_4, 2);  unsqueeze_4 = None
        full_default_2 = torch.ops.aten.full.default([], True, dtype = torch.bool, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        ge = torch.ops.aten.ge.Scalar(unsqueeze_5, 0);  unsqueeze_5 = None
        bitwise_and = torch.ops.aten.bitwise_and.Tensor(full_default_2, ge);  full_default_2 = ge = None
        index = torch.ops.aten.index.Tensor(full_default_1, [unsqueeze_2, unsqueeze_8]);  full_default_1 = unsqueeze_2 = unsqueeze_8 = None
        bitwise_and_1 = torch.ops.aten.bitwise_and.Tensor(bitwise_and, index);  bitwise_and = index = None
        expand = torch.ops.aten.expand.default(bitwise_and_1, [1, -1, 48, 48]);  bitwise_and_1 = None
        view_2 = torch.ops.aten.reshape.default(add_2, [48, 512])
        cat_default_70 = self._frozen_param1485
        cat_default_71 = self._frozen_param1486
        cat_default_69 = self._frozen_param1487
        addmm_default_23 = torch.ops.aten.addmm.default(cat_default_70, view_2, cat_default_69);  cat_default_70 = view_2 = cat_default_69 = None
        split_with_sizes_default_46 = torch.ops.aten.split_with_sizes.default(addmm_default_23, [128, 128, 128], 1);  addmm_default_23 = None
        getitem_213 = split_with_sizes_default_46[0]
        getitem_214 = split_with_sizes_default_46[1]
        view_3 = torch.ops.aten.reshape.default(getitem_214, [1, 48, 128]);  getitem_214 = None
        mul_1 = torch.ops.aten.mul.Tensor(view_3, arg9_1);  view_3 = arg9_1 = None
        add_5 = torch.ops.aten.add.Tensor(mul_1, arg10_1);  mul_1 = arg10_1 = None
        getitem_215 = split_with_sizes_default_46[2];  split_with_sizes_default_46 = None
        view_5 = torch.ops.aten.reshape.default(getitem_215, [1, 48, 128]);  getitem_215 = None
        mul_2 = torch.ops.aten.mul.Tensor(view_5, arg13_1);  view_5 = arg13_1 = None
        add_6 = torch.ops.aten.add.Tensor(mul_2, arg14_1);  mul_2 = arg14_1 = None
        view_6 = torch.ops.aten.reshape.default(add_6, [-1, 128]);  add_6 = None
        mm_default_23 = torch.ops.aten.mm.default(view_6, cat_default_71);  view_6 = cat_default_71 = None
        split_with_sizes_default_47 = torch.ops.aten.split_with_sizes.default(mm_default_23, [128, 128], 1);  mm_default_23 = None
        getitem_216 = split_with_sizes_default_47[0]
        add_8 = torch.ops.aten.add.Tensor(getitem_216, arg18_1);  getitem_216 = arg18_1 = None
        view_10 = torch.ops.aten.reshape.default(add_8, [1, 48, 128]);  add_8 = None
        view_11 = torch.ops.aten.reshape.default(view_10, [1, 48, -1, 32]);  view_10 = None
        permute_6 = torch.ops.aten.permute.default(view_11, [0, 2, 1, 3]);  view_11 = None
        getitem_217 = split_with_sizes_default_47[1];  split_with_sizes_default_47 = None
        add_7 = torch.ops.aten.add.Tensor(getitem_217, arg16_1);  getitem_217 = arg16_1 = None
        view_7 = torch.ops.aten.reshape.default(add_7, [1, 48, 128]);  add_7 = None
        view_8 = torch.ops.aten.reshape.default(view_7, [1, 48, -1, 32]);  view_7 = None
        permute_4 = torch.ops.aten.permute.default(view_8, [0, 2, 1, 3]);  view_8 = None
        view_13 = torch.ops.aten.reshape.default(getitem_213, [1, 48, 128]);  getitem_213 = None
        view_14 = torch.ops.aten.reshape.default(view_13, [1, 48, -1, 32]);  view_13 = None
        permute_8 = torch.ops.aten.permute.default(view_14, [0, 2, 1, 3]);  view_14 = None
        full_default_3 = torch.ops.aten.full.default([], -inf, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        full_default_4 = torch.ops.aten.full.default([], 0.0, dtype = torch.float32, layout = torch.strided, device = device(type='cuda', index=0), pin_memory = False)
        where = torch.ops.aten.where.self(expand, full_default_4, full_default_3);  expand = full_default_4 = full_default_3 = None
        expand_1 = torch.ops.aten.expand.default(where, [1, 4, 48, 48]);  where = None
        _scaled_dot_product_efficient_attention = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_4, permute_6, permute_8, expand_1, False, scale = 0.1767766952966369);  permute_4 = permute_6 = permute_8 = None
        getitem = _scaled_dot_product_efficient_attention[0];  _scaled_dot_product_efficient_attention = None
        permute_9 = torch.ops.aten.permute.default(getitem, [0, 2, 1, 3]);  getitem = None
        view_16 = torch.ops.aten.reshape.default(permute_9, [1, 48, -1]);  permute_9 = None
        view_17 = torch.ops.aten.reshape.default(view_16, [48, 128]);  view_16 = None
        permute_10 = self._frozen_param1127
        addmm_4 = torch.ops.aten.addmm.default(arg22_1, view_17, permute_10);  arg22_1 = view_17 = permute_10 = None
        view_18 = torch.ops.aten.reshape.default(addmm_4, [1, 48, 128]);  addmm_4 = None
        add_9 = torch.ops.aten.add.Tensor(view_18, add_5);  view_18 = add_5 = None
        mul_3 = torch.ops.aten.mul.Tensor(add_9, arg23_1);  add_9 = arg23_1 = None
        add_10 = torch.ops.aten.add.Tensor(mul_3, arg24_1);  mul_3 = arg24_1 = None
        view_19 = torch.ops.aten.reshape.default(add_10, [48, 128])
        permute_11 = self._frozen_param1128
        addmm_5 = torch.ops.aten.addmm.default(arg26_1, view_19, permute_11);  arg26_1 = view_19 = permute_11 = None
        view_20 = torch.ops.aten.reshape.default(addmm_5, [1, 48, 512]);  addmm_5 = None
        relu = torch.ops.aten.relu.default(view_20);  view_20 = None
        view_21 = torch.ops.aten.reshape.default(relu, [48, 512]);  relu = None
        permute_12 = self._frozen_param1129
        addmm_6 = torch.ops.aten.addmm.default(arg28_1, view_21, permute_12);  arg28_1 = view_21 = permute_12 = None
        view_22 = torch.ops.aten.reshape.default(addmm_6, [1, 48, 128]);  addmm_6 = None
        add_11 = torch.ops.aten.add.Tensor(view_22, add_10);  view_22 = add_10 = None
        mul_4 = torch.ops.aten.mul.Tensor(add_11, arg29_1);  add_11 = arg29_1 = None
        add_12 = torch.ops.aten.add.Tensor(mul_4, arg30_1);  mul_4 = arg30_1 = None
        view_23 = torch.ops.aten.reshape.default(add_12, [48, 128])
        permute_13 = self._frozen_param1130
        addmm_7 = torch.ops.aten.addmm.default(arg32_1, view_23, permute_13);  arg32_1 = view_23 = permute_13 = None
        view_24 = torch.ops.aten.reshape.default(addmm_7, [1, 48, 512]);  addmm_7 = None
        relu_1 = torch.ops.aten.relu.default(view_24);  view_24 = None
        view_25 = torch.ops.aten.reshape.default(relu_1, [48, 512]);  relu_1 = None
        permute_14 = self._frozen_param1131
        addmm_8 = torch.ops.aten.addmm.default(arg34_1, view_25, permute_14);  arg34_1 = view_25 = permute_14 = None
        view_26 = torch.ops.aten.reshape.default(addmm_8, [1, 48, 128]);  addmm_8 = None
        add_13 = torch.ops.aten.add.Tensor(view_26, add_12);  view_26 = add_12 = None
        mul_5 = torch.ops.aten.mul.Tensor(add_13, arg35_1);  add_13 = arg35_1 = None
        add_14 = torch.ops.aten.add.Tensor(mul_5, arg36_1);  mul_5 = arg36_1 = None
        view_27 = torch.ops.aten.reshape.default(add_14, [48, 128])
        permute_15 = self._frozen_param1132
        addmm_9 = torch.ops.aten.addmm.default(arg38_1, view_27, permute_15);  arg38_1 = view_27 = permute_15 = None
        view_28 = torch.ops.aten.reshape.default(addmm_9, [1, 48, 512]);  addmm_9 = None
        relu_2 = torch.ops.aten.relu.default(view_28);  view_28 = None
        view_29 = torch.ops.aten.reshape.default(relu_2, [48, 512]);  relu_2 = None
        permute_16 = self._frozen_param1133
        addmm_10 = torch.ops.aten.addmm.default(arg40_1, view_29, permute_16);  arg40_1 = view_29 = permute_16 = None
        view_30 = torch.ops.aten.reshape.default(addmm_10, [1, 48, 128]);  addmm_10 = None
        add_15 = torch.ops.aten.add.Tensor(view_30, add_14);  view_30 = add_14 = None
        mul_6 = torch.ops.aten.mul.Tensor(add_15, arg41_1);  add_15 = arg41_1 = None
        add_16 = torch.ops.aten.add.Tensor(mul_6, arg42_1);  mul_6 = arg42_1 = None
        view_31 = torch.ops.aten.reshape.default(add_16, [48, 128])
        permute_17 = self._frozen_param1134
        addmm_11 = torch.ops.aten.addmm.default(arg44_1, view_31, permute_17);  arg44_1 = view_31 = permute_17 = None
        view_32 = torch.ops.aten.reshape.default(addmm_11, [1, 48, 512]);  addmm_11 = None
        relu_3 = torch.ops.aten.relu.default(view_32);  view_32 = None
        view_33 = torch.ops.aten.reshape.default(relu_3, [48, 512]);  relu_3 = None
        permute_18 = self._frozen_param1135
        addmm_12 = torch.ops.aten.addmm.default(arg46_1, view_33, permute_18);  arg46_1 = view_33 = permute_18 = None
        view_34 = torch.ops.aten.reshape.default(addmm_12, [1, 48, 128]);  addmm_12 = None
        add_17 = torch.ops.aten.add.Tensor(view_34, add_16);  view_34 = add_16 = None
        mul_7 = torch.ops.aten.mul.Tensor(add_17, arg47_1);  add_17 = arg47_1 = None
        add_18 = torch.ops.aten.add.Tensor(mul_7, arg48_1);  mul_7 = arg48_1 = None
        view_35 = torch.ops.aten.reshape.default(add_18, [48, 128]);  add_18 = None
        permute_19 = self._frozen_param1136
        addmm_13 = torch.ops.aten.addmm.default(arg50_1, view_35, permute_19);  arg50_1 = view_35 = permute_19 = None
        view_36 = torch.ops.aten.reshape.default(addmm_13, [1, 48, 512]);  addmm_13 = None
        add_19 = torch.ops.aten.add.Tensor(view_36, add_2);  view_36 = add_2 = None
        mul_8 = torch.ops.aten.mul.Tensor(add_19, arg51_1);  add_19 = arg51_1 = None
        add_20 = torch.ops.aten.add.Tensor(mul_8, arg52_1);  mul_8 = arg52_1 = None
        view_37 = torch.ops.aten.reshape.default(add_20, [48, 512])
        cat_default_67 = self._frozen_param1488
        cat_default_68 = self._frozen_param1489
        cat_default_66 = self._frozen_param1490
        addmm_default_22 = torch.ops.aten.addmm.default(cat_default_67, view_37, cat_default_66);  cat_default_67 = view_37 = cat_default_66 = None
        split_with_sizes_default_44 = torch.ops.aten.split_with_sizes.default(addmm_default_22, [128, 128, 128], 1);  addmm_default_22 = None
        getitem_208 = split_with_sizes_default_44[0]
        getitem_209 = split_with_sizes_default_44[1]
        view_38 = torch.ops.aten.reshape.default(getitem_209, [1, 48, 128]);  getitem_209 = None
        mul_9 = torch.ops.aten.mul.Tensor(view_38, arg55_1);  view_38 = arg55_1 = None
        add_21 = torch.ops.aten.add.Tensor(mul_9, arg56_1);  mul_9 = arg56_1 = None
        getitem_210 = split_with_sizes_default_44[2];  split_with_sizes_default_44 = None
        view_40 = torch.ops.aten.reshape.default(getitem_210, [1, 48, 128]);  getitem_210 = None
        mul_10 = torch.ops.aten.mul.Tensor(view_40, arg59_1);  view_40 = arg59_1 = None
        add_22 = torch.ops.aten.add.Tensor(mul_10, arg60_1);  mul_10 = arg60_1 = None
        view_41 = torch.ops.aten.reshape.default(add_22, [-1, 128]);  add_22 = None
        mm_default_22 = torch.ops.aten.mm.default(view_41, cat_default_68);  view_41 = cat_default_68 = None
        split_with_sizes_default_45 = torch.ops.aten.split_with_sizes.default(mm_default_22, [128, 128], 1);  mm_default_22 = None
        getitem_211 = split_with_sizes_default_45[0]
        add_24 = torch.ops.aten.add.Tensor(getitem_211, arg64_1);  getitem_211 = arg64_1 = None
        view_45 = torch.ops.aten.reshape.default(add_24, [1, 48, 128]);  add_24 = None
        view_46 = torch.ops.aten.reshape.default(view_45, [1, 48, -1, 32]);  view_45 = None
        permute_25 = torch.ops.aten.permute.default(view_46, [0, 2, 1, 3]);  view_46 = None
        getitem_212 = split_with_sizes_default_45[1];  split_with_sizes_default_45 = None
        add_23 = torch.ops.aten.add.Tensor(getitem_212, arg62_1);  getitem_212 = arg62_1 = None
        view_42 = torch.ops.aten.reshape.default(add_23, [1, 48, 128]);  add_23 = None
        view_43 = torch.ops.aten.reshape.default(view_42, [1, 48, -1, 32]);  view_42 = None
        permute_23 = torch.ops.aten.permute.default(view_43, [0, 2, 1, 3]);  view_43 = None
        view_48 = torch.ops.aten.reshape.default(getitem_208, [1, 48, 128]);  getitem_208 = None
        view_49 = torch.ops.aten.reshape.default(view_48, [1, 48, -1, 32]);  view_48 = None
        permute_27 = torch.ops.aten.permute.default(view_49, [0, 2, 1, 3]);  view_49 = None
        _scaled_dot_product_efficient_attention_1 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_23, permute_25, permute_27, expand_1, False, scale = 0.1767766952966369);  permute_23 = permute_25 = permute_27 = None
        getitem_4 = _scaled_dot_product_efficient_attention_1[0];  _scaled_dot_product_efficient_attention_1 = None
        permute_28 = torch.ops.aten.permute.default(getitem_4, [0, 2, 1, 3]);  getitem_4 = None
        view_51 = torch.ops.aten.reshape.default(permute_28, [1, 48, -1]);  permute_28 = None
        view_52 = torch.ops.aten.reshape.default(view_51, [48, 128]);  view_51 = None
        permute_29 = self._frozen_param1142
        addmm_17 = torch.ops.aten.addmm.default(arg68_1, view_52, permute_29);  arg68_1 = view_52 = permute_29 = None
        view_53 = torch.ops.aten.reshape.default(addmm_17, [1, 48, 128]);  addmm_17 = None
        add_25 = torch.ops.aten.add.Tensor(view_53, add_21);  view_53 = add_21 = None
        mul_11 = torch.ops.aten.mul.Tensor(add_25, arg69_1);  add_25 = arg69_1 = None
        add_26 = torch.ops.aten.add.Tensor(mul_11, arg70_1);  mul_11 = arg70_1 = None
        view_54 = torch.ops.aten.reshape.default(add_26, [48, 128])
        permute_30 = self._frozen_param1143
        addmm_18 = torch.ops.aten.addmm.default(arg72_1, view_54, permute_30);  arg72_1 = view_54 = permute_30 = None
        view_55 = torch.ops.aten.reshape.default(addmm_18, [1, 48, 512]);  addmm_18 = None
        relu_4 = torch.ops.aten.relu.default(view_55);  view_55 = None
        view_56 = torch.ops.aten.reshape.default(relu_4, [48, 512]);  relu_4 = None
        permute_31 = self._frozen_param1144
        addmm_19 = torch.ops.aten.addmm.default(arg74_1, view_56, permute_31);  arg74_1 = view_56 = permute_31 = None
        view_57 = torch.ops.aten.reshape.default(addmm_19, [1, 48, 128]);  addmm_19 = None
        add_27 = torch.ops.aten.add.Tensor(view_57, add_26);  view_57 = add_26 = None
        mul_12 = torch.ops.aten.mul.Tensor(add_27, arg75_1);  add_27 = arg75_1 = None
        add_28 = torch.ops.aten.add.Tensor(mul_12, arg76_1);  mul_12 = arg76_1 = None
        view_58 = torch.ops.aten.reshape.default(add_28, [48, 128])
        permute_32 = self._frozen_param1145
        addmm_20 = torch.ops.aten.addmm.default(arg78_1, view_58, permute_32);  arg78_1 = view_58 = permute_32 = None
        view_59 = torch.ops.aten.reshape.default(addmm_20, [1, 48, 512]);  addmm_20 = None
        relu_5 = torch.ops.aten.relu.default(view_59);  view_59 = None
        view_60 = torch.ops.aten.reshape.default(relu_5, [48, 512]);  relu_5 = None
        permute_33 = self._frozen_param1146
        addmm_21 = torch.ops.aten.addmm.default(arg80_1, view_60, permute_33);  arg80_1 = view_60 = permute_33 = None
        view_61 = torch.ops.aten.reshape.default(addmm_21, [1, 48, 128]);  addmm_21 = None
        add_29 = torch.ops.aten.add.Tensor(view_61, add_28);  view_61 = add_28 = None
        mul_13 = torch.ops.aten.mul.Tensor(add_29, arg81_1);  add_29 = arg81_1 = None
        add_30 = torch.ops.aten.add.Tensor(mul_13, arg82_1);  mul_13 = arg82_1 = None
        view_62 = torch.ops.aten.reshape.default(add_30, [48, 128])
        permute_34 = self._frozen_param1147
        addmm_22 = torch.ops.aten.addmm.default(arg84_1, view_62, permute_34);  arg84_1 = view_62 = permute_34 = None
        view_63 = torch.ops.aten.reshape.default(addmm_22, [1, 48, 512]);  addmm_22 = None
        relu_6 = torch.ops.aten.relu.default(view_63);  view_63 = None
        view_64 = torch.ops.aten.reshape.default(relu_6, [48, 512]);  relu_6 = None
        permute_35 = self._frozen_param1148
        addmm_23 = torch.ops.aten.addmm.default(arg86_1, view_64, permute_35);  arg86_1 = view_64 = permute_35 = None
        view_65 = torch.ops.aten.reshape.default(addmm_23, [1, 48, 128]);  addmm_23 = None
        add_31 = torch.ops.aten.add.Tensor(view_65, add_30);  view_65 = add_30 = None
        mul_14 = torch.ops.aten.mul.Tensor(add_31, arg87_1);  add_31 = arg87_1 = None
        add_32 = torch.ops.aten.add.Tensor(mul_14, arg88_1);  mul_14 = arg88_1 = None
        view_66 = torch.ops.aten.reshape.default(add_32, [48, 128])
        permute_36 = self._frozen_param1149
        addmm_24 = torch.ops.aten.addmm.default(arg90_1, view_66, permute_36);  arg90_1 = view_66 = permute_36 = None
        view_67 = torch.ops.aten.reshape.default(addmm_24, [1, 48, 512]);  addmm_24 = None
        relu_7 = torch.ops.aten.relu.default(view_67);  view_67 = None
        view_68 = torch.ops.aten.reshape.default(relu_7, [48, 512]);  relu_7 = None
        permute_37 = self._frozen_param1150
        addmm_25 = torch.ops.aten.addmm.default(arg92_1, view_68, permute_37);  arg92_1 = view_68 = permute_37 = None
        view_69 = torch.ops.aten.reshape.default(addmm_25, [1, 48, 128]);  addmm_25 = None
        add_33 = torch.ops.aten.add.Tensor(view_69, add_32);  view_69 = add_32 = None
        mul_15 = torch.ops.aten.mul.Tensor(add_33, arg93_1);  add_33 = arg93_1 = None
        add_34 = torch.ops.aten.add.Tensor(mul_15, arg94_1);  mul_15 = arg94_1 = None
        view_70 = torch.ops.aten.reshape.default(add_34, [48, 128]);  add_34 = None
        permute_38 = self._frozen_param1151
        addmm_26 = torch.ops.aten.addmm.default(arg96_1, view_70, permute_38);  arg96_1 = view_70 = permute_38 = None
        view_71 = torch.ops.aten.reshape.default(addmm_26, [1, 48, 512]);  addmm_26 = None
        add_35 = torch.ops.aten.add.Tensor(view_71, add_20);  view_71 = add_20 = None
        mul_16 = torch.ops.aten.mul.Tensor(add_35, arg97_1);  add_35 = arg97_1 = None
        add_36 = torch.ops.aten.add.Tensor(mul_16, arg98_1);  mul_16 = arg98_1 = None
        view_72 = torch.ops.aten.reshape.default(add_36, [48, 512])
        cat_default_64 = self._frozen_param1491
        cat_default_65 = self._frozen_param1492
        cat_default_63 = self._frozen_param1493
        addmm_default_21 = torch.ops.aten.addmm.default(cat_default_64, view_72, cat_default_63);  cat_default_64 = view_72 = cat_default_63 = None
        split_with_sizes_default_42 = torch.ops.aten.split_with_sizes.default(addmm_default_21, [128, 128, 128], 1);  addmm_default_21 = None
        getitem_203 = split_with_sizes_default_42[0]
        getitem_204 = split_with_sizes_default_42[1]
        view_73 = torch.ops.aten.reshape.default(getitem_204, [1, 48, 128]);  getitem_204 = None
        mul_17 = torch.ops.aten.mul.Tensor(view_73, arg101_1);  view_73 = arg101_1 = None
        add_37 = torch.ops.aten.add.Tensor(mul_17, arg102_1);  mul_17 = arg102_1 = None
        getitem_205 = split_with_sizes_default_42[2];  split_with_sizes_default_42 = None
        view_75 = torch.ops.aten.reshape.default(getitem_205, [1, 48, 128]);  getitem_205 = None
        mul_18 = torch.ops.aten.mul.Tensor(view_75, arg105_1);  view_75 = arg105_1 = None
        add_38 = torch.ops.aten.add.Tensor(mul_18, arg106_1);  mul_18 = arg106_1 = None
        view_76 = torch.ops.aten.reshape.default(add_38, [-1, 128]);  add_38 = None
        mm_default_21 = torch.ops.aten.mm.default(view_76, cat_default_65);  view_76 = cat_default_65 = None
        split_with_sizes_default_43 = torch.ops.aten.split_with_sizes.default(mm_default_21, [128, 128], 1);  mm_default_21 = None
        getitem_206 = split_with_sizes_default_43[0]
        add_40 = torch.ops.aten.add.Tensor(getitem_206, arg110_1);  getitem_206 = arg110_1 = None
        view_80 = torch.ops.aten.reshape.default(add_40, [1, 48, 128]);  add_40 = None
        view_81 = torch.ops.aten.reshape.default(view_80, [1, 48, -1, 32]);  view_80 = None
        permute_44 = torch.ops.aten.permute.default(view_81, [0, 2, 1, 3]);  view_81 = None
        getitem_207 = split_with_sizes_default_43[1];  split_with_sizes_default_43 = None
        add_39 = torch.ops.aten.add.Tensor(getitem_207, arg108_1);  getitem_207 = arg108_1 = None
        view_77 = torch.ops.aten.reshape.default(add_39, [1, 48, 128]);  add_39 = None
        view_78 = torch.ops.aten.reshape.default(view_77, [1, 48, -1, 32]);  view_77 = None
        permute_42 = torch.ops.aten.permute.default(view_78, [0, 2, 1, 3]);  view_78 = None
        view_83 = torch.ops.aten.reshape.default(getitem_203, [1, 48, 128]);  getitem_203 = None
        view_84 = torch.ops.aten.reshape.default(view_83, [1, 48, -1, 32]);  view_83 = None
        permute_46 = torch.ops.aten.permute.default(view_84, [0, 2, 1, 3]);  view_84 = None
        _scaled_dot_product_efficient_attention_2 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_42, permute_44, permute_46, expand_1, False, scale = 0.1767766952966369);  permute_42 = permute_44 = permute_46 = None
        getitem_8 = _scaled_dot_product_efficient_attention_2[0];  _scaled_dot_product_efficient_attention_2 = None
        permute_47 = torch.ops.aten.permute.default(getitem_8, [0, 2, 1, 3]);  getitem_8 = None
        view_86 = torch.ops.aten.reshape.default(permute_47, [1, 48, -1]);  permute_47 = None
        view_87 = torch.ops.aten.reshape.default(view_86, [48, 128]);  view_86 = None
        permute_48 = self._frozen_param1157
        addmm_30 = torch.ops.aten.addmm.default(arg114_1, view_87, permute_48);  arg114_1 = view_87 = permute_48 = None
        view_88 = torch.ops.aten.reshape.default(addmm_30, [1, 48, 128]);  addmm_30 = None
        add_41 = torch.ops.aten.add.Tensor(view_88, add_37);  view_88 = add_37 = None
        mul_19 = torch.ops.aten.mul.Tensor(add_41, arg115_1);  add_41 = arg115_1 = None
        add_42 = torch.ops.aten.add.Tensor(mul_19, arg116_1);  mul_19 = arg116_1 = None
        view_89 = torch.ops.aten.reshape.default(add_42, [48, 128])
        permute_49 = self._frozen_param1158
        addmm_31 = torch.ops.aten.addmm.default(arg118_1, view_89, permute_49);  arg118_1 = view_89 = permute_49 = None
        view_90 = torch.ops.aten.reshape.default(addmm_31, [1, 48, 512]);  addmm_31 = None
        relu_8 = torch.ops.aten.relu.default(view_90);  view_90 = None
        view_91 = torch.ops.aten.reshape.default(relu_8, [48, 512]);  relu_8 = None
        permute_50 = self._frozen_param1159
        addmm_32 = torch.ops.aten.addmm.default(arg120_1, view_91, permute_50);  arg120_1 = view_91 = permute_50 = None
        view_92 = torch.ops.aten.reshape.default(addmm_32, [1, 48, 128]);  addmm_32 = None
        add_43 = torch.ops.aten.add.Tensor(view_92, add_42);  view_92 = add_42 = None
        mul_20 = torch.ops.aten.mul.Tensor(add_43, arg121_1);  add_43 = arg121_1 = None
        add_44 = torch.ops.aten.add.Tensor(mul_20, arg122_1);  mul_20 = arg122_1 = None
        view_93 = torch.ops.aten.reshape.default(add_44, [48, 128])
        permute_51 = self._frozen_param1160
        addmm_33 = torch.ops.aten.addmm.default(arg124_1, view_93, permute_51);  arg124_1 = view_93 = permute_51 = None
        view_94 = torch.ops.aten.reshape.default(addmm_33, [1, 48, 512]);  addmm_33 = None
        relu_9 = torch.ops.aten.relu.default(view_94);  view_94 = None
        view_95 = torch.ops.aten.reshape.default(relu_9, [48, 512]);  relu_9 = None
        permute_52 = self._frozen_param1161
        addmm_34 = torch.ops.aten.addmm.default(arg126_1, view_95, permute_52);  arg126_1 = view_95 = permute_52 = None
        view_96 = torch.ops.aten.reshape.default(addmm_34, [1, 48, 128]);  addmm_34 = None
        add_45 = torch.ops.aten.add.Tensor(view_96, add_44);  view_96 = add_44 = None
        mul_21 = torch.ops.aten.mul.Tensor(add_45, arg127_1);  add_45 = arg127_1 = None
        add_46 = torch.ops.aten.add.Tensor(mul_21, arg128_1);  mul_21 = arg128_1 = None
        view_97 = torch.ops.aten.reshape.default(add_46, [48, 128])
        permute_53 = self._frozen_param1162
        addmm_35 = torch.ops.aten.addmm.default(arg130_1, view_97, permute_53);  arg130_1 = view_97 = permute_53 = None
        view_98 = torch.ops.aten.reshape.default(addmm_35, [1, 48, 512]);  addmm_35 = None
        relu_10 = torch.ops.aten.relu.default(view_98);  view_98 = None
        view_99 = torch.ops.aten.reshape.default(relu_10, [48, 512]);  relu_10 = None
        permute_54 = self._frozen_param1163
        addmm_36 = torch.ops.aten.addmm.default(arg132_1, view_99, permute_54);  arg132_1 = view_99 = permute_54 = None
        view_100 = torch.ops.aten.reshape.default(addmm_36, [1, 48, 128]);  addmm_36 = None
        add_47 = torch.ops.aten.add.Tensor(view_100, add_46);  view_100 = add_46 = None
        mul_22 = torch.ops.aten.mul.Tensor(add_47, arg133_1);  add_47 = arg133_1 = None
        add_48 = torch.ops.aten.add.Tensor(mul_22, arg134_1);  mul_22 = arg134_1 = None
        view_101 = torch.ops.aten.reshape.default(add_48, [48, 128])
        permute_55 = self._frozen_param1164
        addmm_37 = torch.ops.aten.addmm.default(arg136_1, view_101, permute_55);  arg136_1 = view_101 = permute_55 = None
        view_102 = torch.ops.aten.reshape.default(addmm_37, [1, 48, 512]);  addmm_37 = None
        relu_11 = torch.ops.aten.relu.default(view_102);  view_102 = None
        view_103 = torch.ops.aten.reshape.default(relu_11, [48, 512]);  relu_11 = None
        permute_56 = self._frozen_param1165
        addmm_38 = torch.ops.aten.addmm.default(arg138_1, view_103, permute_56);  arg138_1 = view_103 = permute_56 = None
        view_104 = torch.ops.aten.reshape.default(addmm_38, [1, 48, 128]);  addmm_38 = None
        add_49 = torch.ops.aten.add.Tensor(view_104, add_48);  view_104 = add_48 = None
        mul_23 = torch.ops.aten.mul.Tensor(add_49, arg139_1);  add_49 = arg139_1 = None
        add_50 = torch.ops.aten.add.Tensor(mul_23, arg140_1);  mul_23 = arg140_1 = None
        view_105 = torch.ops.aten.reshape.default(add_50, [48, 128]);  add_50 = None
        permute_57 = self._frozen_param1166
        addmm_39 = torch.ops.aten.addmm.default(arg142_1, view_105, permute_57);  arg142_1 = view_105 = permute_57 = None
        view_106 = torch.ops.aten.reshape.default(addmm_39, [1, 48, 512]);  addmm_39 = None
        add_51 = torch.ops.aten.add.Tensor(view_106, add_36);  view_106 = add_36 = None
        mul_24 = torch.ops.aten.mul.Tensor(add_51, arg143_1);  add_51 = arg143_1 = None
        add_52 = torch.ops.aten.add.Tensor(mul_24, arg144_1);  mul_24 = arg144_1 = None
        view_107 = torch.ops.aten.reshape.default(add_52, [48, 512])
        cat_default_61 = self._frozen_param1494
        cat_default_62 = self._frozen_param1495
        cat_default_60 = self._frozen_param1496
        addmm_default_20 = torch.ops.aten.addmm.default(cat_default_61, view_107, cat_default_60);  cat_default_61 = view_107 = cat_default_60 = None
        split_with_sizes_default_40 = torch.ops.aten.split_with_sizes.default(addmm_default_20, [128, 128, 128], 1);  addmm_default_20 = None
        getitem_198 = split_with_sizes_default_40[0]
        getitem_199 = split_with_sizes_default_40[1]
        view_108 = torch.ops.aten.reshape.default(getitem_199, [1, 48, 128]);  getitem_199 = None
        mul_25 = torch.ops.aten.mul.Tensor(view_108, arg147_1);  view_108 = arg147_1 = None
        add_53 = torch.ops.aten.add.Tensor(mul_25, arg148_1);  mul_25 = arg148_1 = None
        getitem_200 = split_with_sizes_default_40[2];  split_with_sizes_default_40 = None
        view_110 = torch.ops.aten.reshape.default(getitem_200, [1, 48, 128]);  getitem_200 = None
        mul_26 = torch.ops.aten.mul.Tensor(view_110, arg151_1);  view_110 = arg151_1 = None
        add_54 = torch.ops.aten.add.Tensor(mul_26, arg152_1);  mul_26 = arg152_1 = None
        view_111 = torch.ops.aten.reshape.default(add_54, [-1, 128]);  add_54 = None
        mm_default_20 = torch.ops.aten.mm.default(view_111, cat_default_62);  view_111 = cat_default_62 = None
        split_with_sizes_default_41 = torch.ops.aten.split_with_sizes.default(mm_default_20, [128, 128], 1);  mm_default_20 = None
        getitem_201 = split_with_sizes_default_41[0]
        add_56 = torch.ops.aten.add.Tensor(getitem_201, arg156_1);  getitem_201 = arg156_1 = None
        view_115 = torch.ops.aten.reshape.default(add_56, [1, 48, 128]);  add_56 = None
        view_116 = torch.ops.aten.reshape.default(view_115, [1, 48, -1, 32]);  view_115 = None
        permute_63 = torch.ops.aten.permute.default(view_116, [0, 2, 1, 3]);  view_116 = None
        getitem_202 = split_with_sizes_default_41[1];  split_with_sizes_default_41 = None
        add_55 = torch.ops.aten.add.Tensor(getitem_202, arg154_1);  getitem_202 = arg154_1 = None
        view_112 = torch.ops.aten.reshape.default(add_55, [1, 48, 128]);  add_55 = None
        view_113 = torch.ops.aten.reshape.default(view_112, [1, 48, -1, 32]);  view_112 = None
        permute_61 = torch.ops.aten.permute.default(view_113, [0, 2, 1, 3]);  view_113 = None
        view_118 = torch.ops.aten.reshape.default(getitem_198, [1, 48, 128]);  getitem_198 = None
        view_119 = torch.ops.aten.reshape.default(view_118, [1, 48, -1, 32]);  view_118 = None
        permute_65 = torch.ops.aten.permute.default(view_119, [0, 2, 1, 3]);  view_119 = None
        _scaled_dot_product_efficient_attention_3 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_61, permute_63, permute_65, expand_1, False, scale = 0.1767766952966369);  permute_61 = permute_63 = permute_65 = None
        getitem_12 = _scaled_dot_product_efficient_attention_3[0];  _scaled_dot_product_efficient_attention_3 = None
        permute_66 = torch.ops.aten.permute.default(getitem_12, [0, 2, 1, 3]);  getitem_12 = None
        view_121 = torch.ops.aten.reshape.default(permute_66, [1, 48, -1]);  permute_66 = None
        view_122 = torch.ops.aten.reshape.default(view_121, [48, 128]);  view_121 = None
        permute_67 = self._frozen_param1172
        addmm_43 = torch.ops.aten.addmm.default(arg160_1, view_122, permute_67);  arg160_1 = view_122 = permute_67 = None
        view_123 = torch.ops.aten.reshape.default(addmm_43, [1, 48, 128]);  addmm_43 = None
        add_57 = torch.ops.aten.add.Tensor(view_123, add_53);  view_123 = add_53 = None
        mul_27 = torch.ops.aten.mul.Tensor(add_57, arg161_1);  add_57 = arg161_1 = None
        add_58 = torch.ops.aten.add.Tensor(mul_27, arg162_1);  mul_27 = arg162_1 = None
        view_124 = torch.ops.aten.reshape.default(add_58, [48, 128])
        permute_68 = self._frozen_param1173
        addmm_44 = torch.ops.aten.addmm.default(arg164_1, view_124, permute_68);  arg164_1 = view_124 = permute_68 = None
        view_125 = torch.ops.aten.reshape.default(addmm_44, [1, 48, 512]);  addmm_44 = None
        relu_12 = torch.ops.aten.relu.default(view_125);  view_125 = None
        view_126 = torch.ops.aten.reshape.default(relu_12, [48, 512]);  relu_12 = None
        permute_69 = self._frozen_param1174
        addmm_45 = torch.ops.aten.addmm.default(arg166_1, view_126, permute_69);  arg166_1 = view_126 = permute_69 = None
        view_127 = torch.ops.aten.reshape.default(addmm_45, [1, 48, 128]);  addmm_45 = None
        add_59 = torch.ops.aten.add.Tensor(view_127, add_58);  view_127 = add_58 = None
        mul_28 = torch.ops.aten.mul.Tensor(add_59, arg167_1);  add_59 = arg167_1 = None
        add_60 = torch.ops.aten.add.Tensor(mul_28, arg168_1);  mul_28 = arg168_1 = None
        view_128 = torch.ops.aten.reshape.default(add_60, [48, 128])
        permute_70 = self._frozen_param1175
        addmm_46 = torch.ops.aten.addmm.default(arg170_1, view_128, permute_70);  arg170_1 = view_128 = permute_70 = None
        view_129 = torch.ops.aten.reshape.default(addmm_46, [1, 48, 512]);  addmm_46 = None
        relu_13 = torch.ops.aten.relu.default(view_129);  view_129 = None
        view_130 = torch.ops.aten.reshape.default(relu_13, [48, 512]);  relu_13 = None
        permute_71 = self._frozen_param1176
        addmm_47 = torch.ops.aten.addmm.default(arg172_1, view_130, permute_71);  arg172_1 = view_130 = permute_71 = None
        view_131 = torch.ops.aten.reshape.default(addmm_47, [1, 48, 128]);  addmm_47 = None
        add_61 = torch.ops.aten.add.Tensor(view_131, add_60);  view_131 = add_60 = None
        mul_29 = torch.ops.aten.mul.Tensor(add_61, arg173_1);  add_61 = arg173_1 = None
        add_62 = torch.ops.aten.add.Tensor(mul_29, arg174_1);  mul_29 = arg174_1 = None
        view_132 = torch.ops.aten.reshape.default(add_62, [48, 128])
        permute_72 = self._frozen_param1177
        addmm_48 = torch.ops.aten.addmm.default(arg176_1, view_132, permute_72);  arg176_1 = view_132 = permute_72 = None
        view_133 = torch.ops.aten.reshape.default(addmm_48, [1, 48, 512]);  addmm_48 = None
        relu_14 = torch.ops.aten.relu.default(view_133);  view_133 = None
        view_134 = torch.ops.aten.reshape.default(relu_14, [48, 512]);  relu_14 = None
        permute_73 = self._frozen_param1178
        addmm_49 = torch.ops.aten.addmm.default(arg178_1, view_134, permute_73);  arg178_1 = view_134 = permute_73 = None
        view_135 = torch.ops.aten.reshape.default(addmm_49, [1, 48, 128]);  addmm_49 = None
        add_63 = torch.ops.aten.add.Tensor(view_135, add_62);  view_135 = add_62 = None
        mul_30 = torch.ops.aten.mul.Tensor(add_63, arg179_1);  add_63 = arg179_1 = None
        add_64 = torch.ops.aten.add.Tensor(mul_30, arg180_1);  mul_30 = arg180_1 = None
        view_136 = torch.ops.aten.reshape.default(add_64, [48, 128])
        permute_74 = self._frozen_param1179
        addmm_50 = torch.ops.aten.addmm.default(arg182_1, view_136, permute_74);  arg182_1 = view_136 = permute_74 = None
        view_137 = torch.ops.aten.reshape.default(addmm_50, [1, 48, 512]);  addmm_50 = None
        relu_15 = torch.ops.aten.relu.default(view_137);  view_137 = None
        view_138 = torch.ops.aten.reshape.default(relu_15, [48, 512]);  relu_15 = None
        permute_75 = self._frozen_param1180
        addmm_51 = torch.ops.aten.addmm.default(arg184_1, view_138, permute_75);  arg184_1 = view_138 = permute_75 = None
        view_139 = torch.ops.aten.reshape.default(addmm_51, [1, 48, 128]);  addmm_51 = None
        add_65 = torch.ops.aten.add.Tensor(view_139, add_64);  view_139 = add_64 = None
        mul_31 = torch.ops.aten.mul.Tensor(add_65, arg185_1);  add_65 = arg185_1 = None
        add_66 = torch.ops.aten.add.Tensor(mul_31, arg186_1);  mul_31 = arg186_1 = None
        view_140 = torch.ops.aten.reshape.default(add_66, [48, 128]);  add_66 = None
        permute_76 = self._frozen_param1181
        addmm_52 = torch.ops.aten.addmm.default(arg188_1, view_140, permute_76);  arg188_1 = view_140 = permute_76 = None
        view_141 = torch.ops.aten.reshape.default(addmm_52, [1, 48, 512]);  addmm_52 = None
        add_67 = torch.ops.aten.add.Tensor(view_141, add_52);  view_141 = add_52 = None
        mul_32 = torch.ops.aten.mul.Tensor(add_67, arg189_1);  add_67 = arg189_1 = None
        add_68 = torch.ops.aten.add.Tensor(mul_32, arg190_1);  mul_32 = arg190_1 = None
        view_142 = torch.ops.aten.reshape.default(add_68, [48, 512])
        cat_default_58 = self._frozen_param1497
        cat_default_59 = self._frozen_param1498
        cat_default_57 = self._frozen_param1499
        addmm_default_19 = torch.ops.aten.addmm.default(cat_default_58, view_142, cat_default_57);  cat_default_58 = view_142 = cat_default_57 = None
        split_with_sizes_default_38 = torch.ops.aten.split_with_sizes.default(addmm_default_19, [128, 128, 128], 1);  addmm_default_19 = None
        getitem_193 = split_with_sizes_default_38[0]
        getitem_194 = split_with_sizes_default_38[1]
        view_143 = torch.ops.aten.reshape.default(getitem_194, [1, 48, 128]);  getitem_194 = None
        mul_33 = torch.ops.aten.mul.Tensor(view_143, arg193_1);  view_143 = arg193_1 = None
        add_69 = torch.ops.aten.add.Tensor(mul_33, arg194_1);  mul_33 = arg194_1 = None
        getitem_195 = split_with_sizes_default_38[2];  split_with_sizes_default_38 = None
        view_145 = torch.ops.aten.reshape.default(getitem_195, [1, 48, 128]);  getitem_195 = None
        mul_34 = torch.ops.aten.mul.Tensor(view_145, arg197_1);  view_145 = arg197_1 = None
        add_70 = torch.ops.aten.add.Tensor(mul_34, arg198_1);  mul_34 = arg198_1 = None
        view_146 = torch.ops.aten.reshape.default(add_70, [-1, 128]);  add_70 = None
        mm_default_19 = torch.ops.aten.mm.default(view_146, cat_default_59);  view_146 = cat_default_59 = None
        split_with_sizes_default_39 = torch.ops.aten.split_with_sizes.default(mm_default_19, [128, 128], 1);  mm_default_19 = None
        getitem_196 = split_with_sizes_default_39[0]
        add_72 = torch.ops.aten.add.Tensor(getitem_196, arg202_1);  getitem_196 = arg202_1 = None
        view_150 = torch.ops.aten.reshape.default(add_72, [1, 48, 128]);  add_72 = None
        view_151 = torch.ops.aten.reshape.default(view_150, [1, 48, -1, 32]);  view_150 = None
        permute_82 = torch.ops.aten.permute.default(view_151, [0, 2, 1, 3]);  view_151 = None
        getitem_197 = split_with_sizes_default_39[1];  split_with_sizes_default_39 = None
        add_71 = torch.ops.aten.add.Tensor(getitem_197, arg200_1);  getitem_197 = arg200_1 = None
        view_147 = torch.ops.aten.reshape.default(add_71, [1, 48, 128]);  add_71 = None
        view_148 = torch.ops.aten.reshape.default(view_147, [1, 48, -1, 32]);  view_147 = None
        permute_80 = torch.ops.aten.permute.default(view_148, [0, 2, 1, 3]);  view_148 = None
        view_153 = torch.ops.aten.reshape.default(getitem_193, [1, 48, 128]);  getitem_193 = None
        view_154 = torch.ops.aten.reshape.default(view_153, [1, 48, -1, 32]);  view_153 = None
        permute_84 = torch.ops.aten.permute.default(view_154, [0, 2, 1, 3]);  view_154 = None
        _scaled_dot_product_efficient_attention_4 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_80, permute_82, permute_84, expand_1, False, scale = 0.1767766952966369);  permute_80 = permute_82 = permute_84 = None
        getitem_16 = _scaled_dot_product_efficient_attention_4[0];  _scaled_dot_product_efficient_attention_4 = None
        permute_85 = torch.ops.aten.permute.default(getitem_16, [0, 2, 1, 3]);  getitem_16 = None
        view_156 = torch.ops.aten.reshape.default(permute_85, [1, 48, -1]);  permute_85 = None
        view_157 = torch.ops.aten.reshape.default(view_156, [48, 128]);  view_156 = None
        permute_86 = self._frozen_param1187
        addmm_56 = torch.ops.aten.addmm.default(arg206_1, view_157, permute_86);  arg206_1 = view_157 = permute_86 = None
        view_158 = torch.ops.aten.reshape.default(addmm_56, [1, 48, 128]);  addmm_56 = None
        add_73 = torch.ops.aten.add.Tensor(view_158, add_69);  view_158 = add_69 = None
        mul_35 = torch.ops.aten.mul.Tensor(add_73, arg207_1);  add_73 = arg207_1 = None
        add_74 = torch.ops.aten.add.Tensor(mul_35, arg208_1);  mul_35 = arg208_1 = None
        view_159 = torch.ops.aten.reshape.default(add_74, [48, 128])
        permute_87 = self._frozen_param1188
        addmm_57 = torch.ops.aten.addmm.default(arg210_1, view_159, permute_87);  arg210_1 = view_159 = permute_87 = None
        view_160 = torch.ops.aten.reshape.default(addmm_57, [1, 48, 512]);  addmm_57 = None
        relu_16 = torch.ops.aten.relu.default(view_160);  view_160 = None
        view_161 = torch.ops.aten.reshape.default(relu_16, [48, 512]);  relu_16 = None
        permute_88 = self._frozen_param1189
        addmm_58 = torch.ops.aten.addmm.default(arg212_1, view_161, permute_88);  arg212_1 = view_161 = permute_88 = None
        view_162 = torch.ops.aten.reshape.default(addmm_58, [1, 48, 128]);  addmm_58 = None
        add_75 = torch.ops.aten.add.Tensor(view_162, add_74);  view_162 = add_74 = None
        mul_36 = torch.ops.aten.mul.Tensor(add_75, arg213_1);  add_75 = arg213_1 = None
        add_76 = torch.ops.aten.add.Tensor(mul_36, arg214_1);  mul_36 = arg214_1 = None
        view_163 = torch.ops.aten.reshape.default(add_76, [48, 128])
        permute_89 = self._frozen_param1190
        addmm_59 = torch.ops.aten.addmm.default(arg216_1, view_163, permute_89);  arg216_1 = view_163 = permute_89 = None
        view_164 = torch.ops.aten.reshape.default(addmm_59, [1, 48, 512]);  addmm_59 = None
        relu_17 = torch.ops.aten.relu.default(view_164);  view_164 = None
        view_165 = torch.ops.aten.reshape.default(relu_17, [48, 512]);  relu_17 = None
        permute_90 = self._frozen_param1191
        addmm_60 = torch.ops.aten.addmm.default(arg218_1, view_165, permute_90);  arg218_1 = view_165 = permute_90 = None
        view_166 = torch.ops.aten.reshape.default(addmm_60, [1, 48, 128]);  addmm_60 = None
        add_77 = torch.ops.aten.add.Tensor(view_166, add_76);  view_166 = add_76 = None
        mul_37 = torch.ops.aten.mul.Tensor(add_77, arg219_1);  add_77 = arg219_1 = None
        add_78 = torch.ops.aten.add.Tensor(mul_37, arg220_1);  mul_37 = arg220_1 = None
        view_167 = torch.ops.aten.reshape.default(add_78, [48, 128])
        permute_91 = self._frozen_param1192
        addmm_61 = torch.ops.aten.addmm.default(arg222_1, view_167, permute_91);  arg222_1 = view_167 = permute_91 = None
        view_168 = torch.ops.aten.reshape.default(addmm_61, [1, 48, 512]);  addmm_61 = None
        relu_18 = torch.ops.aten.relu.default(view_168);  view_168 = None
        view_169 = torch.ops.aten.reshape.default(relu_18, [48, 512]);  relu_18 = None
        permute_92 = self._frozen_param1193
        addmm_62 = torch.ops.aten.addmm.default(arg224_1, view_169, permute_92);  arg224_1 = view_169 = permute_92 = None
        view_170 = torch.ops.aten.reshape.default(addmm_62, [1, 48, 128]);  addmm_62 = None
        add_79 = torch.ops.aten.add.Tensor(view_170, add_78);  view_170 = add_78 = None
        mul_38 = torch.ops.aten.mul.Tensor(add_79, arg225_1);  add_79 = arg225_1 = None
        add_80 = torch.ops.aten.add.Tensor(mul_38, arg226_1);  mul_38 = arg226_1 = None
        view_171 = torch.ops.aten.reshape.default(add_80, [48, 128])
        permute_93 = self._frozen_param1194
        addmm_63 = torch.ops.aten.addmm.default(arg228_1, view_171, permute_93);  arg228_1 = view_171 = permute_93 = None
        view_172 = torch.ops.aten.reshape.default(addmm_63, [1, 48, 512]);  addmm_63 = None
        relu_19 = torch.ops.aten.relu.default(view_172);  view_172 = None
        view_173 = torch.ops.aten.reshape.default(relu_19, [48, 512]);  relu_19 = None
        permute_94 = self._frozen_param1195
        addmm_64 = torch.ops.aten.addmm.default(arg230_1, view_173, permute_94);  arg230_1 = view_173 = permute_94 = None
        view_174 = torch.ops.aten.reshape.default(addmm_64, [1, 48, 128]);  addmm_64 = None
        add_81 = torch.ops.aten.add.Tensor(view_174, add_80);  view_174 = add_80 = None
        mul_39 = torch.ops.aten.mul.Tensor(add_81, arg231_1);  add_81 = arg231_1 = None
        add_82 = torch.ops.aten.add.Tensor(mul_39, arg232_1);  mul_39 = arg232_1 = None
        view_175 = torch.ops.aten.reshape.default(add_82, [48, 128]);  add_82 = None
        permute_95 = self._frozen_param1196
        addmm_65 = torch.ops.aten.addmm.default(arg234_1, view_175, permute_95);  arg234_1 = view_175 = permute_95 = None
        view_176 = torch.ops.aten.reshape.default(addmm_65, [1, 48, 512]);  addmm_65 = None
        add_83 = torch.ops.aten.add.Tensor(view_176, add_68);  view_176 = add_68 = None
        mul_40 = torch.ops.aten.mul.Tensor(add_83, arg235_1);  add_83 = arg235_1 = None
        add_84 = torch.ops.aten.add.Tensor(mul_40, arg236_1);  mul_40 = arg236_1 = None
        view_177 = torch.ops.aten.reshape.default(add_84, [48, 512])
        cat_default_55 = self._frozen_param1500
        cat_default_56 = self._frozen_param1501
        cat_default_54 = self._frozen_param1502
        addmm_default_18 = torch.ops.aten.addmm.default(cat_default_55, view_177, cat_default_54);  cat_default_55 = view_177 = cat_default_54 = None
        split_with_sizes_default_36 = torch.ops.aten.split_with_sizes.default(addmm_default_18, [128, 128, 128], 1);  addmm_default_18 = None
        getitem_188 = split_with_sizes_default_36[0]
        getitem_189 = split_with_sizes_default_36[1]
        view_178 = torch.ops.aten.reshape.default(getitem_189, [1, 48, 128]);  getitem_189 = None
        mul_41 = torch.ops.aten.mul.Tensor(view_178, arg239_1);  view_178 = arg239_1 = None
        add_85 = torch.ops.aten.add.Tensor(mul_41, arg240_1);  mul_41 = arg240_1 = None
        getitem_190 = split_with_sizes_default_36[2];  split_with_sizes_default_36 = None
        view_180 = torch.ops.aten.reshape.default(getitem_190, [1, 48, 128]);  getitem_190 = None
        mul_42 = torch.ops.aten.mul.Tensor(view_180, arg243_1);  view_180 = arg243_1 = None
        add_86 = torch.ops.aten.add.Tensor(mul_42, arg244_1);  mul_42 = arg244_1 = None
        view_181 = torch.ops.aten.reshape.default(add_86, [-1, 128]);  add_86 = None
        mm_default_18 = torch.ops.aten.mm.default(view_181, cat_default_56);  view_181 = cat_default_56 = None
        split_with_sizes_default_37 = torch.ops.aten.split_with_sizes.default(mm_default_18, [128, 128], 1);  mm_default_18 = None
        getitem_191 = split_with_sizes_default_37[0]
        add_88 = torch.ops.aten.add.Tensor(getitem_191, arg248_1);  getitem_191 = arg248_1 = None
        view_185 = torch.ops.aten.reshape.default(add_88, [1, 48, 128]);  add_88 = None
        view_186 = torch.ops.aten.reshape.default(view_185, [1, 48, -1, 32]);  view_185 = None
        permute_101 = torch.ops.aten.permute.default(view_186, [0, 2, 1, 3]);  view_186 = None
        getitem_192 = split_with_sizes_default_37[1];  split_with_sizes_default_37 = None
        add_87 = torch.ops.aten.add.Tensor(getitem_192, arg246_1);  getitem_192 = arg246_1 = None
        view_182 = torch.ops.aten.reshape.default(add_87, [1, 48, 128]);  add_87 = None
        view_183 = torch.ops.aten.reshape.default(view_182, [1, 48, -1, 32]);  view_182 = None
        permute_99 = torch.ops.aten.permute.default(view_183, [0, 2, 1, 3]);  view_183 = None
        view_188 = torch.ops.aten.reshape.default(getitem_188, [1, 48, 128]);  getitem_188 = None
        view_189 = torch.ops.aten.reshape.default(view_188, [1, 48, -1, 32]);  view_188 = None
        permute_103 = torch.ops.aten.permute.default(view_189, [0, 2, 1, 3]);  view_189 = None
        _scaled_dot_product_efficient_attention_5 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_99, permute_101, permute_103, expand_1, False, scale = 0.1767766952966369);  permute_99 = permute_101 = permute_103 = None
        getitem_20 = _scaled_dot_product_efficient_attention_5[0];  _scaled_dot_product_efficient_attention_5 = None
        permute_104 = torch.ops.aten.permute.default(getitem_20, [0, 2, 1, 3]);  getitem_20 = None
        view_191 = torch.ops.aten.reshape.default(permute_104, [1, 48, -1]);  permute_104 = None
        view_192 = torch.ops.aten.reshape.default(view_191, [48, 128]);  view_191 = None
        permute_105 = self._frozen_param1202
        addmm_69 = torch.ops.aten.addmm.default(arg252_1, view_192, permute_105);  arg252_1 = view_192 = permute_105 = None
        view_193 = torch.ops.aten.reshape.default(addmm_69, [1, 48, 128]);  addmm_69 = None
        add_89 = torch.ops.aten.add.Tensor(view_193, add_85);  view_193 = add_85 = None
        mul_43 = torch.ops.aten.mul.Tensor(add_89, arg253_1);  add_89 = arg253_1 = None
        add_90 = torch.ops.aten.add.Tensor(mul_43, arg254_1);  mul_43 = arg254_1 = None
        view_194 = torch.ops.aten.reshape.default(add_90, [48, 128])
        permute_106 = self._frozen_param1203
        addmm_70 = torch.ops.aten.addmm.default(arg256_1, view_194, permute_106);  arg256_1 = view_194 = permute_106 = None
        view_195 = torch.ops.aten.reshape.default(addmm_70, [1, 48, 512]);  addmm_70 = None
        relu_20 = torch.ops.aten.relu.default(view_195);  view_195 = None
        view_196 = torch.ops.aten.reshape.default(relu_20, [48, 512]);  relu_20 = None
        permute_107 = self._frozen_param1204
        addmm_71 = torch.ops.aten.addmm.default(arg258_1, view_196, permute_107);  arg258_1 = view_196 = permute_107 = None
        view_197 = torch.ops.aten.reshape.default(addmm_71, [1, 48, 128]);  addmm_71 = None
        add_91 = torch.ops.aten.add.Tensor(view_197, add_90);  view_197 = add_90 = None
        mul_44 = torch.ops.aten.mul.Tensor(add_91, arg259_1);  add_91 = arg259_1 = None
        add_92 = torch.ops.aten.add.Tensor(mul_44, arg260_1);  mul_44 = arg260_1 = None
        view_198 = torch.ops.aten.reshape.default(add_92, [48, 128])
        permute_108 = self._frozen_param1205
        addmm_72 = torch.ops.aten.addmm.default(arg262_1, view_198, permute_108);  arg262_1 = view_198 = permute_108 = None
        view_199 = torch.ops.aten.reshape.default(addmm_72, [1, 48, 512]);  addmm_72 = None
        relu_21 = torch.ops.aten.relu.default(view_199);  view_199 = None
        view_200 = torch.ops.aten.reshape.default(relu_21, [48, 512]);  relu_21 = None
        permute_109 = self._frozen_param1206
        addmm_73 = torch.ops.aten.addmm.default(arg264_1, view_200, permute_109);  arg264_1 = view_200 = permute_109 = None
        view_201 = torch.ops.aten.reshape.default(addmm_73, [1, 48, 128]);  addmm_73 = None
        add_93 = torch.ops.aten.add.Tensor(view_201, add_92);  view_201 = add_92 = None
        mul_45 = torch.ops.aten.mul.Tensor(add_93, arg265_1);  add_93 = arg265_1 = None
        add_94 = torch.ops.aten.add.Tensor(mul_45, arg266_1);  mul_45 = arg266_1 = None
        view_202 = torch.ops.aten.reshape.default(add_94, [48, 128])
        permute_110 = self._frozen_param1207
        addmm_74 = torch.ops.aten.addmm.default(arg268_1, view_202, permute_110);  arg268_1 = view_202 = permute_110 = None
        view_203 = torch.ops.aten.reshape.default(addmm_74, [1, 48, 512]);  addmm_74 = None
        relu_22 = torch.ops.aten.relu.default(view_203);  view_203 = None
        view_204 = torch.ops.aten.reshape.default(relu_22, [48, 512]);  relu_22 = None
        permute_111 = self._frozen_param1208
        addmm_75 = torch.ops.aten.addmm.default(arg270_1, view_204, permute_111);  arg270_1 = view_204 = permute_111 = None
        view_205 = torch.ops.aten.reshape.default(addmm_75, [1, 48, 128]);  addmm_75 = None
        add_95 = torch.ops.aten.add.Tensor(view_205, add_94);  view_205 = add_94 = None
        mul_46 = torch.ops.aten.mul.Tensor(add_95, arg271_1);  add_95 = arg271_1 = None
        add_96 = torch.ops.aten.add.Tensor(mul_46, arg272_1);  mul_46 = arg272_1 = None
        view_206 = torch.ops.aten.reshape.default(add_96, [48, 128])
        permute_112 = self._frozen_param1209
        addmm_76 = torch.ops.aten.addmm.default(arg274_1, view_206, permute_112);  arg274_1 = view_206 = permute_112 = None
        view_207 = torch.ops.aten.reshape.default(addmm_76, [1, 48, 512]);  addmm_76 = None
        relu_23 = torch.ops.aten.relu.default(view_207);  view_207 = None
        view_208 = torch.ops.aten.reshape.default(relu_23, [48, 512]);  relu_23 = None
        permute_113 = self._frozen_param1210
        addmm_77 = torch.ops.aten.addmm.default(arg276_1, view_208, permute_113);  arg276_1 = view_208 = permute_113 = None
        view_209 = torch.ops.aten.reshape.default(addmm_77, [1, 48, 128]);  addmm_77 = None
        add_97 = torch.ops.aten.add.Tensor(view_209, add_96);  view_209 = add_96 = None
        mul_47 = torch.ops.aten.mul.Tensor(add_97, arg277_1);  add_97 = arg277_1 = None
        add_98 = torch.ops.aten.add.Tensor(mul_47, arg278_1);  mul_47 = arg278_1 = None
        view_210 = torch.ops.aten.reshape.default(add_98, [48, 128]);  add_98 = None
        permute_114 = self._frozen_param1211
        addmm_78 = torch.ops.aten.addmm.default(arg280_1, view_210, permute_114);  arg280_1 = view_210 = permute_114 = None
        view_211 = torch.ops.aten.reshape.default(addmm_78, [1, 48, 512]);  addmm_78 = None
        add_99 = torch.ops.aten.add.Tensor(view_211, add_84);  view_211 = add_84 = None
        mul_48 = torch.ops.aten.mul.Tensor(add_99, arg281_1);  add_99 = arg281_1 = None
        add_100 = torch.ops.aten.add.Tensor(mul_48, arg282_1);  mul_48 = arg282_1 = None
        view_212 = torch.ops.aten.reshape.default(add_100, [48, 512])
        cat_default_52 = self._frozen_param1503
        cat_default_53 = self._frozen_param1504
        cat_default_51 = self._frozen_param1505
        addmm_default_17 = torch.ops.aten.addmm.default(cat_default_52, view_212, cat_default_51);  cat_default_52 = view_212 = cat_default_51 = None
        split_with_sizes_default_34 = torch.ops.aten.split_with_sizes.default(addmm_default_17, [128, 128, 128], 1);  addmm_default_17 = None
        getitem_183 = split_with_sizes_default_34[0]
        getitem_184 = split_with_sizes_default_34[1]
        view_213 = torch.ops.aten.reshape.default(getitem_184, [1, 48, 128]);  getitem_184 = None
        mul_49 = torch.ops.aten.mul.Tensor(view_213, arg285_1);  view_213 = arg285_1 = None
        add_101 = torch.ops.aten.add.Tensor(mul_49, arg286_1);  mul_49 = arg286_1 = None
        getitem_185 = split_with_sizes_default_34[2];  split_with_sizes_default_34 = None
        view_215 = torch.ops.aten.reshape.default(getitem_185, [1, 48, 128]);  getitem_185 = None
        mul_50 = torch.ops.aten.mul.Tensor(view_215, arg289_1);  view_215 = arg289_1 = None
        add_102 = torch.ops.aten.add.Tensor(mul_50, arg290_1);  mul_50 = arg290_1 = None
        view_216 = torch.ops.aten.reshape.default(add_102, [-1, 128]);  add_102 = None
        mm_default_17 = torch.ops.aten.mm.default(view_216, cat_default_53);  view_216 = cat_default_53 = None
        split_with_sizes_default_35 = torch.ops.aten.split_with_sizes.default(mm_default_17, [128, 128], 1);  mm_default_17 = None
        getitem_186 = split_with_sizes_default_35[0]
        add_104 = torch.ops.aten.add.Tensor(getitem_186, arg294_1);  getitem_186 = arg294_1 = None
        view_220 = torch.ops.aten.reshape.default(add_104, [1, 48, 128]);  add_104 = None
        view_221 = torch.ops.aten.reshape.default(view_220, [1, 48, -1, 32]);  view_220 = None
        permute_120 = torch.ops.aten.permute.default(view_221, [0, 2, 1, 3]);  view_221 = None
        getitem_187 = split_with_sizes_default_35[1];  split_with_sizes_default_35 = None
        add_103 = torch.ops.aten.add.Tensor(getitem_187, arg292_1);  getitem_187 = arg292_1 = None
        view_217 = torch.ops.aten.reshape.default(add_103, [1, 48, 128]);  add_103 = None
        view_218 = torch.ops.aten.reshape.default(view_217, [1, 48, -1, 32]);  view_217 = None
        permute_118 = torch.ops.aten.permute.default(view_218, [0, 2, 1, 3]);  view_218 = None
        view_223 = torch.ops.aten.reshape.default(getitem_183, [1, 48, 128]);  getitem_183 = None
        view_224 = torch.ops.aten.reshape.default(view_223, [1, 48, -1, 32]);  view_223 = None
        permute_122 = torch.ops.aten.permute.default(view_224, [0, 2, 1, 3]);  view_224 = None
        _scaled_dot_product_efficient_attention_6 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_118, permute_120, permute_122, expand_1, False, scale = 0.1767766952966369);  permute_118 = permute_120 = permute_122 = None
        getitem_24 = _scaled_dot_product_efficient_attention_6[0];  _scaled_dot_product_efficient_attention_6 = None
        permute_123 = torch.ops.aten.permute.default(getitem_24, [0, 2, 1, 3]);  getitem_24 = None
        view_226 = torch.ops.aten.reshape.default(permute_123, [1, 48, -1]);  permute_123 = None
        view_227 = torch.ops.aten.reshape.default(view_226, [48, 128]);  view_226 = None
        permute_124 = self._frozen_param1217
        addmm_82 = torch.ops.aten.addmm.default(arg298_1, view_227, permute_124);  arg298_1 = view_227 = permute_124 = None
        view_228 = torch.ops.aten.reshape.default(addmm_82, [1, 48, 128]);  addmm_82 = None
        add_105 = torch.ops.aten.add.Tensor(view_228, add_101);  view_228 = add_101 = None
        mul_51 = torch.ops.aten.mul.Tensor(add_105, arg299_1);  add_105 = arg299_1 = None
        add_106 = torch.ops.aten.add.Tensor(mul_51, arg300_1);  mul_51 = arg300_1 = None
        view_229 = torch.ops.aten.reshape.default(add_106, [48, 128])
        permute_125 = self._frozen_param1218
        addmm_83 = torch.ops.aten.addmm.default(arg302_1, view_229, permute_125);  arg302_1 = view_229 = permute_125 = None
        view_230 = torch.ops.aten.reshape.default(addmm_83, [1, 48, 512]);  addmm_83 = None
        relu_24 = torch.ops.aten.relu.default(view_230);  view_230 = None
        view_231 = torch.ops.aten.reshape.default(relu_24, [48, 512]);  relu_24 = None
        permute_126 = self._frozen_param1219
        addmm_84 = torch.ops.aten.addmm.default(arg304_1, view_231, permute_126);  arg304_1 = view_231 = permute_126 = None
        view_232 = torch.ops.aten.reshape.default(addmm_84, [1, 48, 128]);  addmm_84 = None
        add_107 = torch.ops.aten.add.Tensor(view_232, add_106);  view_232 = add_106 = None
        mul_52 = torch.ops.aten.mul.Tensor(add_107, arg305_1);  add_107 = arg305_1 = None
        add_108 = torch.ops.aten.add.Tensor(mul_52, arg306_1);  mul_52 = arg306_1 = None
        view_233 = torch.ops.aten.reshape.default(add_108, [48, 128])
        permute_127 = self._frozen_param1220
        addmm_85 = torch.ops.aten.addmm.default(arg308_1, view_233, permute_127);  arg308_1 = view_233 = permute_127 = None
        view_234 = torch.ops.aten.reshape.default(addmm_85, [1, 48, 512]);  addmm_85 = None
        relu_25 = torch.ops.aten.relu.default(view_234);  view_234 = None
        view_235 = torch.ops.aten.reshape.default(relu_25, [48, 512]);  relu_25 = None
        permute_128 = self._frozen_param1221
        addmm_86 = torch.ops.aten.addmm.default(arg310_1, view_235, permute_128);  arg310_1 = view_235 = permute_128 = None
        view_236 = torch.ops.aten.reshape.default(addmm_86, [1, 48, 128]);  addmm_86 = None
        add_109 = torch.ops.aten.add.Tensor(view_236, add_108);  view_236 = add_108 = None
        mul_53 = torch.ops.aten.mul.Tensor(add_109, arg311_1);  add_109 = arg311_1 = None
        add_110 = torch.ops.aten.add.Tensor(mul_53, arg312_1);  mul_53 = arg312_1 = None
        view_237 = torch.ops.aten.reshape.default(add_110, [48, 128])
        permute_129 = self._frozen_param1222
        addmm_87 = torch.ops.aten.addmm.default(arg314_1, view_237, permute_129);  arg314_1 = view_237 = permute_129 = None
        view_238 = torch.ops.aten.reshape.default(addmm_87, [1, 48, 512]);  addmm_87 = None
        relu_26 = torch.ops.aten.relu.default(view_238);  view_238 = None
        view_239 = torch.ops.aten.reshape.default(relu_26, [48, 512]);  relu_26 = None
        permute_130 = self._frozen_param1223
        addmm_88 = torch.ops.aten.addmm.default(arg316_1, view_239, permute_130);  arg316_1 = view_239 = permute_130 = None
        view_240 = torch.ops.aten.reshape.default(addmm_88, [1, 48, 128]);  addmm_88 = None
        add_111 = torch.ops.aten.add.Tensor(view_240, add_110);  view_240 = add_110 = None
        mul_54 = torch.ops.aten.mul.Tensor(add_111, arg317_1);  add_111 = arg317_1 = None
        add_112 = torch.ops.aten.add.Tensor(mul_54, arg318_1);  mul_54 = arg318_1 = None
        view_241 = torch.ops.aten.reshape.default(add_112, [48, 128])
        permute_131 = self._frozen_param1224
        addmm_89 = torch.ops.aten.addmm.default(arg320_1, view_241, permute_131);  arg320_1 = view_241 = permute_131 = None
        view_242 = torch.ops.aten.reshape.default(addmm_89, [1, 48, 512]);  addmm_89 = None
        relu_27 = torch.ops.aten.relu.default(view_242);  view_242 = None
        view_243 = torch.ops.aten.reshape.default(relu_27, [48, 512]);  relu_27 = None
        permute_132 = self._frozen_param1225
        addmm_90 = torch.ops.aten.addmm.default(arg322_1, view_243, permute_132);  arg322_1 = view_243 = permute_132 = None
        view_244 = torch.ops.aten.reshape.default(addmm_90, [1, 48, 128]);  addmm_90 = None
        add_113 = torch.ops.aten.add.Tensor(view_244, add_112);  view_244 = add_112 = None
        mul_55 = torch.ops.aten.mul.Tensor(add_113, arg323_1);  add_113 = arg323_1 = None
        add_114 = torch.ops.aten.add.Tensor(mul_55, arg324_1);  mul_55 = arg324_1 = None
        view_245 = torch.ops.aten.reshape.default(add_114, [48, 128]);  add_114 = None
        permute_133 = self._frozen_param1226
        addmm_91 = torch.ops.aten.addmm.default(arg326_1, view_245, permute_133);  arg326_1 = view_245 = permute_133 = None
        view_246 = torch.ops.aten.reshape.default(addmm_91, [1, 48, 512]);  addmm_91 = None
        add_115 = torch.ops.aten.add.Tensor(view_246, add_100);  view_246 = add_100 = None
        mul_56 = torch.ops.aten.mul.Tensor(add_115, arg327_1);  add_115 = arg327_1 = None
        add_116 = torch.ops.aten.add.Tensor(mul_56, arg328_1);  mul_56 = arg328_1 = None
        view_247 = torch.ops.aten.reshape.default(add_116, [48, 512])
        cat_default_49 = self._frozen_param1506
        cat_default_50 = self._frozen_param1507
        cat_default_48 = self._frozen_param1508
        addmm_default_16 = torch.ops.aten.addmm.default(cat_default_49, view_247, cat_default_48);  cat_default_49 = view_247 = cat_default_48 = None
        split_with_sizes_default_32 = torch.ops.aten.split_with_sizes.default(addmm_default_16, [128, 128, 128], 1);  addmm_default_16 = None
        getitem_178 = split_with_sizes_default_32[0]
        getitem_179 = split_with_sizes_default_32[1]
        view_248 = torch.ops.aten.reshape.default(getitem_179, [1, 48, 128]);  getitem_179 = None
        mul_57 = torch.ops.aten.mul.Tensor(view_248, arg331_1);  view_248 = arg331_1 = None
        add_117 = torch.ops.aten.add.Tensor(mul_57, arg332_1);  mul_57 = arg332_1 = None
        getitem_180 = split_with_sizes_default_32[2];  split_with_sizes_default_32 = None
        view_250 = torch.ops.aten.reshape.default(getitem_180, [1, 48, 128]);  getitem_180 = None
        mul_58 = torch.ops.aten.mul.Tensor(view_250, arg335_1);  view_250 = arg335_1 = None
        add_118 = torch.ops.aten.add.Tensor(mul_58, arg336_1);  mul_58 = arg336_1 = None
        view_251 = torch.ops.aten.reshape.default(add_118, [-1, 128]);  add_118 = None
        mm_default_16 = torch.ops.aten.mm.default(view_251, cat_default_50);  view_251 = cat_default_50 = None
        split_with_sizes_default_33 = torch.ops.aten.split_with_sizes.default(mm_default_16, [128, 128], 1);  mm_default_16 = None
        getitem_181 = split_with_sizes_default_33[0]
        add_120 = torch.ops.aten.add.Tensor(getitem_181, arg340_1);  getitem_181 = arg340_1 = None
        view_255 = torch.ops.aten.reshape.default(add_120, [1, 48, 128]);  add_120 = None
        view_256 = torch.ops.aten.reshape.default(view_255, [1, 48, -1, 32]);  view_255 = None
        permute_139 = torch.ops.aten.permute.default(view_256, [0, 2, 1, 3]);  view_256 = None
        getitem_182 = split_with_sizes_default_33[1];  split_with_sizes_default_33 = None
        add_119 = torch.ops.aten.add.Tensor(getitem_182, arg338_1);  getitem_182 = arg338_1 = None
        view_252 = torch.ops.aten.reshape.default(add_119, [1, 48, 128]);  add_119 = None
        view_253 = torch.ops.aten.reshape.default(view_252, [1, 48, -1, 32]);  view_252 = None
        permute_137 = torch.ops.aten.permute.default(view_253, [0, 2, 1, 3]);  view_253 = None
        view_258 = torch.ops.aten.reshape.default(getitem_178, [1, 48, 128]);  getitem_178 = None
        view_259 = torch.ops.aten.reshape.default(view_258, [1, 48, -1, 32]);  view_258 = None
        permute_141 = torch.ops.aten.permute.default(view_259, [0, 2, 1, 3]);  view_259 = None
        _scaled_dot_product_efficient_attention_7 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_137, permute_139, permute_141, expand_1, False, scale = 0.1767766952966369);  permute_137 = permute_139 = permute_141 = None
        getitem_28 = _scaled_dot_product_efficient_attention_7[0];  _scaled_dot_product_efficient_attention_7 = None
        permute_142 = torch.ops.aten.permute.default(getitem_28, [0, 2, 1, 3]);  getitem_28 = None
        view_261 = torch.ops.aten.reshape.default(permute_142, [1, 48, -1]);  permute_142 = None
        view_262 = torch.ops.aten.reshape.default(view_261, [48, 128]);  view_261 = None
        permute_143 = self._frozen_param1232
        addmm_95 = torch.ops.aten.addmm.default(arg344_1, view_262, permute_143);  arg344_1 = view_262 = permute_143 = None
        view_263 = torch.ops.aten.reshape.default(addmm_95, [1, 48, 128]);  addmm_95 = None
        add_121 = torch.ops.aten.add.Tensor(view_263, add_117);  view_263 = add_117 = None
        mul_59 = torch.ops.aten.mul.Tensor(add_121, arg345_1);  add_121 = arg345_1 = None
        add_122 = torch.ops.aten.add.Tensor(mul_59, arg346_1);  mul_59 = arg346_1 = None
        view_264 = torch.ops.aten.reshape.default(add_122, [48, 128])
        permute_144 = self._frozen_param1233
        addmm_96 = torch.ops.aten.addmm.default(arg348_1, view_264, permute_144);  arg348_1 = view_264 = permute_144 = None
        view_265 = torch.ops.aten.reshape.default(addmm_96, [1, 48, 512]);  addmm_96 = None
        relu_28 = torch.ops.aten.relu.default(view_265);  view_265 = None
        view_266 = torch.ops.aten.reshape.default(relu_28, [48, 512]);  relu_28 = None
        permute_145 = self._frozen_param1234
        addmm_97 = torch.ops.aten.addmm.default(arg350_1, view_266, permute_145);  arg350_1 = view_266 = permute_145 = None
        view_267 = torch.ops.aten.reshape.default(addmm_97, [1, 48, 128]);  addmm_97 = None
        add_123 = torch.ops.aten.add.Tensor(view_267, add_122);  view_267 = add_122 = None
        mul_60 = torch.ops.aten.mul.Tensor(add_123, arg351_1);  add_123 = arg351_1 = None
        add_124 = torch.ops.aten.add.Tensor(mul_60, arg352_1);  mul_60 = arg352_1 = None
        view_268 = torch.ops.aten.reshape.default(add_124, [48, 128])
        permute_146 = self._frozen_param1235
        addmm_98 = torch.ops.aten.addmm.default(arg354_1, view_268, permute_146);  arg354_1 = view_268 = permute_146 = None
        view_269 = torch.ops.aten.reshape.default(addmm_98, [1, 48, 512]);  addmm_98 = None
        relu_29 = torch.ops.aten.relu.default(view_269);  view_269 = None
        view_270 = torch.ops.aten.reshape.default(relu_29, [48, 512]);  relu_29 = None
        permute_147 = self._frozen_param1236
        addmm_99 = torch.ops.aten.addmm.default(arg356_1, view_270, permute_147);  arg356_1 = view_270 = permute_147 = None
        view_271 = torch.ops.aten.reshape.default(addmm_99, [1, 48, 128]);  addmm_99 = None
        add_125 = torch.ops.aten.add.Tensor(view_271, add_124);  view_271 = add_124 = None
        mul_61 = torch.ops.aten.mul.Tensor(add_125, arg357_1);  add_125 = arg357_1 = None
        add_126 = torch.ops.aten.add.Tensor(mul_61, arg358_1);  mul_61 = arg358_1 = None
        view_272 = torch.ops.aten.reshape.default(add_126, [48, 128])
        permute_148 = self._frozen_param1237
        addmm_100 = torch.ops.aten.addmm.default(arg360_1, view_272, permute_148);  arg360_1 = view_272 = permute_148 = None
        view_273 = torch.ops.aten.reshape.default(addmm_100, [1, 48, 512]);  addmm_100 = None
        relu_30 = torch.ops.aten.relu.default(view_273);  view_273 = None
        view_274 = torch.ops.aten.reshape.default(relu_30, [48, 512]);  relu_30 = None
        permute_149 = self._frozen_param1238
        addmm_101 = torch.ops.aten.addmm.default(arg362_1, view_274, permute_149);  arg362_1 = view_274 = permute_149 = None
        view_275 = torch.ops.aten.reshape.default(addmm_101, [1, 48, 128]);  addmm_101 = None
        add_127 = torch.ops.aten.add.Tensor(view_275, add_126);  view_275 = add_126 = None
        mul_62 = torch.ops.aten.mul.Tensor(add_127, arg363_1);  add_127 = arg363_1 = None
        add_128 = torch.ops.aten.add.Tensor(mul_62, arg364_1);  mul_62 = arg364_1 = None
        view_276 = torch.ops.aten.reshape.default(add_128, [48, 128])
        permute_150 = self._frozen_param1239
        addmm_102 = torch.ops.aten.addmm.default(arg366_1, view_276, permute_150);  arg366_1 = view_276 = permute_150 = None
        view_277 = torch.ops.aten.reshape.default(addmm_102, [1, 48, 512]);  addmm_102 = None
        relu_31 = torch.ops.aten.relu.default(view_277);  view_277 = None
        view_278 = torch.ops.aten.reshape.default(relu_31, [48, 512]);  relu_31 = None
        permute_151 = self._frozen_param1240
        addmm_103 = torch.ops.aten.addmm.default(arg368_1, view_278, permute_151);  arg368_1 = view_278 = permute_151 = None
        view_279 = torch.ops.aten.reshape.default(addmm_103, [1, 48, 128]);  addmm_103 = None
        add_129 = torch.ops.aten.add.Tensor(view_279, add_128);  view_279 = add_128 = None
        mul_63 = torch.ops.aten.mul.Tensor(add_129, arg369_1);  add_129 = arg369_1 = None
        add_130 = torch.ops.aten.add.Tensor(mul_63, arg370_1);  mul_63 = arg370_1 = None
        view_280 = torch.ops.aten.reshape.default(add_130, [48, 128]);  add_130 = None
        permute_152 = self._frozen_param1241
        addmm_104 = torch.ops.aten.addmm.default(arg372_1, view_280, permute_152);  arg372_1 = view_280 = permute_152 = None
        view_281 = torch.ops.aten.reshape.default(addmm_104, [1, 48, 512]);  addmm_104 = None
        add_131 = torch.ops.aten.add.Tensor(view_281, add_116);  view_281 = add_116 = None
        mul_64 = torch.ops.aten.mul.Tensor(add_131, arg373_1);  add_131 = arg373_1 = None
        add_132 = torch.ops.aten.add.Tensor(mul_64, arg374_1);  mul_64 = arg374_1 = None
        view_282 = torch.ops.aten.reshape.default(add_132, [48, 512])
        cat_default_46 = self._frozen_param1509
        cat_default_47 = self._frozen_param1510
        cat_default_45 = self._frozen_param1511
        addmm_default_15 = torch.ops.aten.addmm.default(cat_default_46, view_282, cat_default_45);  cat_default_46 = view_282 = cat_default_45 = None
        split_with_sizes_default_30 = torch.ops.aten.split_with_sizes.default(addmm_default_15, [128, 128, 128], 1);  addmm_default_15 = None
        getitem_173 = split_with_sizes_default_30[0]
        getitem_174 = split_with_sizes_default_30[1]
        view_283 = torch.ops.aten.reshape.default(getitem_174, [1, 48, 128]);  getitem_174 = None
        mul_65 = torch.ops.aten.mul.Tensor(view_283, arg377_1);  view_283 = arg377_1 = None
        add_133 = torch.ops.aten.add.Tensor(mul_65, arg378_1);  mul_65 = arg378_1 = None
        getitem_175 = split_with_sizes_default_30[2];  split_with_sizes_default_30 = None
        view_285 = torch.ops.aten.reshape.default(getitem_175, [1, 48, 128]);  getitem_175 = None
        mul_66 = torch.ops.aten.mul.Tensor(view_285, arg381_1);  view_285 = arg381_1 = None
        add_134 = torch.ops.aten.add.Tensor(mul_66, arg382_1);  mul_66 = arg382_1 = None
        view_286 = torch.ops.aten.reshape.default(add_134, [-1, 128]);  add_134 = None
        mm_default_15 = torch.ops.aten.mm.default(view_286, cat_default_47);  view_286 = cat_default_47 = None
        split_with_sizes_default_31 = torch.ops.aten.split_with_sizes.default(mm_default_15, [128, 128], 1);  mm_default_15 = None
        getitem_176 = split_with_sizes_default_31[0]
        add_136 = torch.ops.aten.add.Tensor(getitem_176, arg386_1);  getitem_176 = arg386_1 = None
        view_290 = torch.ops.aten.reshape.default(add_136, [1, 48, 128]);  add_136 = None
        view_291 = torch.ops.aten.reshape.default(view_290, [1, 48, -1, 32]);  view_290 = None
        permute_158 = torch.ops.aten.permute.default(view_291, [0, 2, 1, 3]);  view_291 = None
        getitem_177 = split_with_sizes_default_31[1];  split_with_sizes_default_31 = None
        add_135 = torch.ops.aten.add.Tensor(getitem_177, arg384_1);  getitem_177 = arg384_1 = None
        view_287 = torch.ops.aten.reshape.default(add_135, [1, 48, 128]);  add_135 = None
        view_288 = torch.ops.aten.reshape.default(view_287, [1, 48, -1, 32]);  view_287 = None
        permute_156 = torch.ops.aten.permute.default(view_288, [0, 2, 1, 3]);  view_288 = None
        view_293 = torch.ops.aten.reshape.default(getitem_173, [1, 48, 128]);  getitem_173 = None
        view_294 = torch.ops.aten.reshape.default(view_293, [1, 48, -1, 32]);  view_293 = None
        permute_160 = torch.ops.aten.permute.default(view_294, [0, 2, 1, 3]);  view_294 = None
        _scaled_dot_product_efficient_attention_8 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_156, permute_158, permute_160, expand_1, False, scale = 0.1767766952966369);  permute_156 = permute_158 = permute_160 = None
        getitem_32 = _scaled_dot_product_efficient_attention_8[0];  _scaled_dot_product_efficient_attention_8 = None
        permute_161 = torch.ops.aten.permute.default(getitem_32, [0, 2, 1, 3]);  getitem_32 = None
        view_296 = torch.ops.aten.reshape.default(permute_161, [1, 48, -1]);  permute_161 = None
        view_297 = torch.ops.aten.reshape.default(view_296, [48, 128]);  view_296 = None
        permute_162 = self._frozen_param1247
        addmm_108 = torch.ops.aten.addmm.default(arg390_1, view_297, permute_162);  arg390_1 = view_297 = permute_162 = None
        view_298 = torch.ops.aten.reshape.default(addmm_108, [1, 48, 128]);  addmm_108 = None
        add_137 = torch.ops.aten.add.Tensor(view_298, add_133);  view_298 = add_133 = None
        mul_67 = torch.ops.aten.mul.Tensor(add_137, arg391_1);  add_137 = arg391_1 = None
        add_138 = torch.ops.aten.add.Tensor(mul_67, arg392_1);  mul_67 = arg392_1 = None
        view_299 = torch.ops.aten.reshape.default(add_138, [48, 128])
        permute_163 = self._frozen_param1248
        addmm_109 = torch.ops.aten.addmm.default(arg394_1, view_299, permute_163);  arg394_1 = view_299 = permute_163 = None
        view_300 = torch.ops.aten.reshape.default(addmm_109, [1, 48, 512]);  addmm_109 = None
        relu_32 = torch.ops.aten.relu.default(view_300);  view_300 = None
        view_301 = torch.ops.aten.reshape.default(relu_32, [48, 512]);  relu_32 = None
        permute_164 = self._frozen_param1249
        addmm_110 = torch.ops.aten.addmm.default(arg396_1, view_301, permute_164);  arg396_1 = view_301 = permute_164 = None
        view_302 = torch.ops.aten.reshape.default(addmm_110, [1, 48, 128]);  addmm_110 = None
        add_139 = torch.ops.aten.add.Tensor(view_302, add_138);  view_302 = add_138 = None
        mul_68 = torch.ops.aten.mul.Tensor(add_139, arg397_1);  add_139 = arg397_1 = None
        add_140 = torch.ops.aten.add.Tensor(mul_68, arg398_1);  mul_68 = arg398_1 = None
        view_303 = torch.ops.aten.reshape.default(add_140, [48, 128])
        permute_165 = self._frozen_param1250
        addmm_111 = torch.ops.aten.addmm.default(arg400_1, view_303, permute_165);  arg400_1 = view_303 = permute_165 = None
        view_304 = torch.ops.aten.reshape.default(addmm_111, [1, 48, 512]);  addmm_111 = None
        relu_33 = torch.ops.aten.relu.default(view_304);  view_304 = None
        view_305 = torch.ops.aten.reshape.default(relu_33, [48, 512]);  relu_33 = None
        permute_166 = self._frozen_param1251
        addmm_112 = torch.ops.aten.addmm.default(arg402_1, view_305, permute_166);  arg402_1 = view_305 = permute_166 = None
        view_306 = torch.ops.aten.reshape.default(addmm_112, [1, 48, 128]);  addmm_112 = None
        add_141 = torch.ops.aten.add.Tensor(view_306, add_140);  view_306 = add_140 = None
        mul_69 = torch.ops.aten.mul.Tensor(add_141, arg403_1);  add_141 = arg403_1 = None
        add_142 = torch.ops.aten.add.Tensor(mul_69, arg404_1);  mul_69 = arg404_1 = None
        view_307 = torch.ops.aten.reshape.default(add_142, [48, 128])
        permute_167 = self._frozen_param1252
        addmm_113 = torch.ops.aten.addmm.default(arg406_1, view_307, permute_167);  arg406_1 = view_307 = permute_167 = None
        view_308 = torch.ops.aten.reshape.default(addmm_113, [1, 48, 512]);  addmm_113 = None
        relu_34 = torch.ops.aten.relu.default(view_308);  view_308 = None
        view_309 = torch.ops.aten.reshape.default(relu_34, [48, 512]);  relu_34 = None
        permute_168 = self._frozen_param1253
        addmm_114 = torch.ops.aten.addmm.default(arg408_1, view_309, permute_168);  arg408_1 = view_309 = permute_168 = None
        view_310 = torch.ops.aten.reshape.default(addmm_114, [1, 48, 128]);  addmm_114 = None
        add_143 = torch.ops.aten.add.Tensor(view_310, add_142);  view_310 = add_142 = None
        mul_70 = torch.ops.aten.mul.Tensor(add_143, arg409_1);  add_143 = arg409_1 = None
        add_144 = torch.ops.aten.add.Tensor(mul_70, arg410_1);  mul_70 = arg410_1 = None
        view_311 = torch.ops.aten.reshape.default(add_144, [48, 128])
        permute_169 = self._frozen_param1254
        addmm_115 = torch.ops.aten.addmm.default(arg412_1, view_311, permute_169);  arg412_1 = view_311 = permute_169 = None
        view_312 = torch.ops.aten.reshape.default(addmm_115, [1, 48, 512]);  addmm_115 = None
        relu_35 = torch.ops.aten.relu.default(view_312);  view_312 = None
        view_313 = torch.ops.aten.reshape.default(relu_35, [48, 512]);  relu_35 = None
        permute_170 = self._frozen_param1255
        addmm_116 = torch.ops.aten.addmm.default(arg414_1, view_313, permute_170);  arg414_1 = view_313 = permute_170 = None
        view_314 = torch.ops.aten.reshape.default(addmm_116, [1, 48, 128]);  addmm_116 = None
        add_145 = torch.ops.aten.add.Tensor(view_314, add_144);  view_314 = add_144 = None
        mul_71 = torch.ops.aten.mul.Tensor(add_145, arg415_1);  add_145 = arg415_1 = None
        add_146 = torch.ops.aten.add.Tensor(mul_71, arg416_1);  mul_71 = arg416_1 = None
        view_315 = torch.ops.aten.reshape.default(add_146, [48, 128]);  add_146 = None
        permute_171 = self._frozen_param1256
        addmm_117 = torch.ops.aten.addmm.default(arg418_1, view_315, permute_171);  arg418_1 = view_315 = permute_171 = None
        view_316 = torch.ops.aten.reshape.default(addmm_117, [1, 48, 512]);  addmm_117 = None
        add_147 = torch.ops.aten.add.Tensor(view_316, add_132);  view_316 = add_132 = None
        mul_72 = torch.ops.aten.mul.Tensor(add_147, arg419_1);  add_147 = arg419_1 = None
        add_148 = torch.ops.aten.add.Tensor(mul_72, arg420_1);  mul_72 = arg420_1 = None
        view_317 = torch.ops.aten.reshape.default(add_148, [48, 512])
        cat_default_43 = self._frozen_param1512
        cat_default_44 = self._frozen_param1513
        cat_default_42 = self._frozen_param1514
        addmm_default_14 = torch.ops.aten.addmm.default(cat_default_43, view_317, cat_default_42);  cat_default_43 = view_317 = cat_default_42 = None
        split_with_sizes_default_28 = torch.ops.aten.split_with_sizes.default(addmm_default_14, [128, 128, 128], 1);  addmm_default_14 = None
        getitem_168 = split_with_sizes_default_28[0]
        getitem_169 = split_with_sizes_default_28[1]
        view_318 = torch.ops.aten.reshape.default(getitem_169, [1, 48, 128]);  getitem_169 = None
        mul_73 = torch.ops.aten.mul.Tensor(view_318, arg423_1);  view_318 = arg423_1 = None
        add_149 = torch.ops.aten.add.Tensor(mul_73, arg424_1);  mul_73 = arg424_1 = None
        getitem_170 = split_with_sizes_default_28[2];  split_with_sizes_default_28 = None
        view_320 = torch.ops.aten.reshape.default(getitem_170, [1, 48, 128]);  getitem_170 = None
        mul_74 = torch.ops.aten.mul.Tensor(view_320, arg427_1);  view_320 = arg427_1 = None
        add_150 = torch.ops.aten.add.Tensor(mul_74, arg428_1);  mul_74 = arg428_1 = None
        view_321 = torch.ops.aten.reshape.default(add_150, [-1, 128]);  add_150 = None
        mm_default_14 = torch.ops.aten.mm.default(view_321, cat_default_44);  view_321 = cat_default_44 = None
        split_with_sizes_default_29 = torch.ops.aten.split_with_sizes.default(mm_default_14, [128, 128], 1);  mm_default_14 = None
        getitem_171 = split_with_sizes_default_29[0]
        add_152 = torch.ops.aten.add.Tensor(getitem_171, arg432_1);  getitem_171 = arg432_1 = None
        view_325 = torch.ops.aten.reshape.default(add_152, [1, 48, 128]);  add_152 = None
        view_326 = torch.ops.aten.reshape.default(view_325, [1, 48, -1, 32]);  view_325 = None
        permute_177 = torch.ops.aten.permute.default(view_326, [0, 2, 1, 3]);  view_326 = None
        getitem_172 = split_with_sizes_default_29[1];  split_with_sizes_default_29 = None
        add_151 = torch.ops.aten.add.Tensor(getitem_172, arg430_1);  getitem_172 = arg430_1 = None
        view_322 = torch.ops.aten.reshape.default(add_151, [1, 48, 128]);  add_151 = None
        view_323 = torch.ops.aten.reshape.default(view_322, [1, 48, -1, 32]);  view_322 = None
        permute_175 = torch.ops.aten.permute.default(view_323, [0, 2, 1, 3]);  view_323 = None
        view_328 = torch.ops.aten.reshape.default(getitem_168, [1, 48, 128]);  getitem_168 = None
        view_329 = torch.ops.aten.reshape.default(view_328, [1, 48, -1, 32]);  view_328 = None
        permute_179 = torch.ops.aten.permute.default(view_329, [0, 2, 1, 3]);  view_329 = None
        _scaled_dot_product_efficient_attention_9 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_175, permute_177, permute_179, expand_1, False, scale = 0.1767766952966369);  permute_175 = permute_177 = permute_179 = None
        getitem_36 = _scaled_dot_product_efficient_attention_9[0];  _scaled_dot_product_efficient_attention_9 = None
        permute_180 = torch.ops.aten.permute.default(getitem_36, [0, 2, 1, 3]);  getitem_36 = None
        view_331 = torch.ops.aten.reshape.default(permute_180, [1, 48, -1]);  permute_180 = None
        view_332 = torch.ops.aten.reshape.default(view_331, [48, 128]);  view_331 = None
        permute_181 = self._frozen_param1262
        addmm_121 = torch.ops.aten.addmm.default(arg436_1, view_332, permute_181);  arg436_1 = view_332 = permute_181 = None
        view_333 = torch.ops.aten.reshape.default(addmm_121, [1, 48, 128]);  addmm_121 = None
        add_153 = torch.ops.aten.add.Tensor(view_333, add_149);  view_333 = add_149 = None
        mul_75 = torch.ops.aten.mul.Tensor(add_153, arg437_1);  add_153 = arg437_1 = None
        add_154 = torch.ops.aten.add.Tensor(mul_75, arg438_1);  mul_75 = arg438_1 = None
        view_334 = torch.ops.aten.reshape.default(add_154, [48, 128])
        permute_182 = self._frozen_param1263
        addmm_122 = torch.ops.aten.addmm.default(arg440_1, view_334, permute_182);  arg440_1 = view_334 = permute_182 = None
        view_335 = torch.ops.aten.reshape.default(addmm_122, [1, 48, 512]);  addmm_122 = None
        relu_36 = torch.ops.aten.relu.default(view_335);  view_335 = None
        view_336 = torch.ops.aten.reshape.default(relu_36, [48, 512]);  relu_36 = None
        permute_183 = self._frozen_param1264
        addmm_123 = torch.ops.aten.addmm.default(arg442_1, view_336, permute_183);  arg442_1 = view_336 = permute_183 = None
        view_337 = torch.ops.aten.reshape.default(addmm_123, [1, 48, 128]);  addmm_123 = None
        add_155 = torch.ops.aten.add.Tensor(view_337, add_154);  view_337 = add_154 = None
        mul_76 = torch.ops.aten.mul.Tensor(add_155, arg443_1);  add_155 = arg443_1 = None
        add_156 = torch.ops.aten.add.Tensor(mul_76, arg444_1);  mul_76 = arg444_1 = None
        view_338 = torch.ops.aten.reshape.default(add_156, [48, 128])
        permute_184 = self._frozen_param1265
        addmm_124 = torch.ops.aten.addmm.default(arg446_1, view_338, permute_184);  arg446_1 = view_338 = permute_184 = None
        view_339 = torch.ops.aten.reshape.default(addmm_124, [1, 48, 512]);  addmm_124 = None
        relu_37 = torch.ops.aten.relu.default(view_339);  view_339 = None
        view_340 = torch.ops.aten.reshape.default(relu_37, [48, 512]);  relu_37 = None
        permute_185 = self._frozen_param1266
        addmm_125 = torch.ops.aten.addmm.default(arg448_1, view_340, permute_185);  arg448_1 = view_340 = permute_185 = None
        view_341 = torch.ops.aten.reshape.default(addmm_125, [1, 48, 128]);  addmm_125 = None
        add_157 = torch.ops.aten.add.Tensor(view_341, add_156);  view_341 = add_156 = None
        mul_77 = torch.ops.aten.mul.Tensor(add_157, arg449_1);  add_157 = arg449_1 = None
        add_158 = torch.ops.aten.add.Tensor(mul_77, arg450_1);  mul_77 = arg450_1 = None
        view_342 = torch.ops.aten.reshape.default(add_158, [48, 128])
        permute_186 = self._frozen_param1267
        addmm_126 = torch.ops.aten.addmm.default(arg452_1, view_342, permute_186);  arg452_1 = view_342 = permute_186 = None
        view_343 = torch.ops.aten.reshape.default(addmm_126, [1, 48, 512]);  addmm_126 = None
        relu_38 = torch.ops.aten.relu.default(view_343);  view_343 = None
        view_344 = torch.ops.aten.reshape.default(relu_38, [48, 512]);  relu_38 = None
        permute_187 = self._frozen_param1268
        addmm_127 = torch.ops.aten.addmm.default(arg454_1, view_344, permute_187);  arg454_1 = view_344 = permute_187 = None
        view_345 = torch.ops.aten.reshape.default(addmm_127, [1, 48, 128]);  addmm_127 = None
        add_159 = torch.ops.aten.add.Tensor(view_345, add_158);  view_345 = add_158 = None
        mul_78 = torch.ops.aten.mul.Tensor(add_159, arg455_1);  add_159 = arg455_1 = None
        add_160 = torch.ops.aten.add.Tensor(mul_78, arg456_1);  mul_78 = arg456_1 = None
        view_346 = torch.ops.aten.reshape.default(add_160, [48, 128])
        permute_188 = self._frozen_param1269
        addmm_128 = torch.ops.aten.addmm.default(arg458_1, view_346, permute_188);  arg458_1 = view_346 = permute_188 = None
        view_347 = torch.ops.aten.reshape.default(addmm_128, [1, 48, 512]);  addmm_128 = None
        relu_39 = torch.ops.aten.relu.default(view_347);  view_347 = None
        view_348 = torch.ops.aten.reshape.default(relu_39, [48, 512]);  relu_39 = None
        permute_189 = self._frozen_param1270
        addmm_129 = torch.ops.aten.addmm.default(arg460_1, view_348, permute_189);  arg460_1 = view_348 = permute_189 = None
        view_349 = torch.ops.aten.reshape.default(addmm_129, [1, 48, 128]);  addmm_129 = None
        add_161 = torch.ops.aten.add.Tensor(view_349, add_160);  view_349 = add_160 = None
        mul_79 = torch.ops.aten.mul.Tensor(add_161, arg461_1);  add_161 = arg461_1 = None
        add_162 = torch.ops.aten.add.Tensor(mul_79, arg462_1);  mul_79 = arg462_1 = None
        view_350 = torch.ops.aten.reshape.default(add_162, [48, 128]);  add_162 = None
        permute_190 = self._frozen_param1271
        addmm_130 = torch.ops.aten.addmm.default(arg464_1, view_350, permute_190);  arg464_1 = view_350 = permute_190 = None
        view_351 = torch.ops.aten.reshape.default(addmm_130, [1, 48, 512]);  addmm_130 = None
        add_163 = torch.ops.aten.add.Tensor(view_351, add_148);  view_351 = add_148 = None
        mul_80 = torch.ops.aten.mul.Tensor(add_163, arg465_1);  add_163 = arg465_1 = None
        add_164 = torch.ops.aten.add.Tensor(mul_80, arg466_1);  mul_80 = arg466_1 = None
        view_352 = torch.ops.aten.reshape.default(add_164, [48, 512])
        cat_default_40 = self._frozen_param1515
        cat_default_41 = self._frozen_param1516
        cat_default_39 = self._frozen_param1517
        addmm_default_13 = torch.ops.aten.addmm.default(cat_default_40, view_352, cat_default_39);  cat_default_40 = view_352 = cat_default_39 = None
        split_with_sizes_default_26 = torch.ops.aten.split_with_sizes.default(addmm_default_13, [128, 128, 128], 1);  addmm_default_13 = None
        getitem_163 = split_with_sizes_default_26[0]
        getitem_164 = split_with_sizes_default_26[1]
        view_353 = torch.ops.aten.reshape.default(getitem_164, [1, 48, 128]);  getitem_164 = None
        mul_81 = torch.ops.aten.mul.Tensor(view_353, arg469_1);  view_353 = arg469_1 = None
        add_165 = torch.ops.aten.add.Tensor(mul_81, arg470_1);  mul_81 = arg470_1 = None
        getitem_165 = split_with_sizes_default_26[2];  split_with_sizes_default_26 = None
        view_355 = torch.ops.aten.reshape.default(getitem_165, [1, 48, 128]);  getitem_165 = None
        mul_82 = torch.ops.aten.mul.Tensor(view_355, arg473_1);  view_355 = arg473_1 = None
        add_166 = torch.ops.aten.add.Tensor(mul_82, arg474_1);  mul_82 = arg474_1 = None
        view_356 = torch.ops.aten.reshape.default(add_166, [-1, 128]);  add_166 = None
        mm_default_13 = torch.ops.aten.mm.default(view_356, cat_default_41);  view_356 = cat_default_41 = None
        split_with_sizes_default_27 = torch.ops.aten.split_with_sizes.default(mm_default_13, [128, 128], 1);  mm_default_13 = None
        getitem_166 = split_with_sizes_default_27[0]
        add_168 = torch.ops.aten.add.Tensor(getitem_166, arg478_1);  getitem_166 = arg478_1 = None
        view_360 = torch.ops.aten.reshape.default(add_168, [1, 48, 128]);  add_168 = None
        view_361 = torch.ops.aten.reshape.default(view_360, [1, 48, -1, 32]);  view_360 = None
        permute_196 = torch.ops.aten.permute.default(view_361, [0, 2, 1, 3]);  view_361 = None
        getitem_167 = split_with_sizes_default_27[1];  split_with_sizes_default_27 = None
        add_167 = torch.ops.aten.add.Tensor(getitem_167, arg476_1);  getitem_167 = arg476_1 = None
        view_357 = torch.ops.aten.reshape.default(add_167, [1, 48, 128]);  add_167 = None
        view_358 = torch.ops.aten.reshape.default(view_357, [1, 48, -1, 32]);  view_357 = None
        permute_194 = torch.ops.aten.permute.default(view_358, [0, 2, 1, 3]);  view_358 = None
        view_363 = torch.ops.aten.reshape.default(getitem_163, [1, 48, 128]);  getitem_163 = None
        view_364 = torch.ops.aten.reshape.default(view_363, [1, 48, -1, 32]);  view_363 = None
        permute_198 = torch.ops.aten.permute.default(view_364, [0, 2, 1, 3]);  view_364 = None
        _scaled_dot_product_efficient_attention_10 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_194, permute_196, permute_198, expand_1, False, scale = 0.1767766952966369);  permute_194 = permute_196 = permute_198 = None
        getitem_40 = _scaled_dot_product_efficient_attention_10[0];  _scaled_dot_product_efficient_attention_10 = None
        permute_199 = torch.ops.aten.permute.default(getitem_40, [0, 2, 1, 3]);  getitem_40 = None
        view_366 = torch.ops.aten.reshape.default(permute_199, [1, 48, -1]);  permute_199 = None
        view_367 = torch.ops.aten.reshape.default(view_366, [48, 128]);  view_366 = None
        permute_200 = self._frozen_param1277
        addmm_134 = torch.ops.aten.addmm.default(arg482_1, view_367, permute_200);  arg482_1 = view_367 = permute_200 = None
        view_368 = torch.ops.aten.reshape.default(addmm_134, [1, 48, 128]);  addmm_134 = None
        add_169 = torch.ops.aten.add.Tensor(view_368, add_165);  view_368 = add_165 = None
        mul_83 = torch.ops.aten.mul.Tensor(add_169, arg483_1);  add_169 = arg483_1 = None
        add_170 = torch.ops.aten.add.Tensor(mul_83, arg484_1);  mul_83 = arg484_1 = None
        view_369 = torch.ops.aten.reshape.default(add_170, [48, 128])
        permute_201 = self._frozen_param1278
        addmm_135 = torch.ops.aten.addmm.default(arg486_1, view_369, permute_201);  arg486_1 = view_369 = permute_201 = None
        view_370 = torch.ops.aten.reshape.default(addmm_135, [1, 48, 512]);  addmm_135 = None
        relu_40 = torch.ops.aten.relu.default(view_370);  view_370 = None
        view_371 = torch.ops.aten.reshape.default(relu_40, [48, 512]);  relu_40 = None
        permute_202 = self._frozen_param1279
        addmm_136 = torch.ops.aten.addmm.default(arg488_1, view_371, permute_202);  arg488_1 = view_371 = permute_202 = None
        view_372 = torch.ops.aten.reshape.default(addmm_136, [1, 48, 128]);  addmm_136 = None
        add_171 = torch.ops.aten.add.Tensor(view_372, add_170);  view_372 = add_170 = None
        mul_84 = torch.ops.aten.mul.Tensor(add_171, arg489_1);  add_171 = arg489_1 = None
        add_172 = torch.ops.aten.add.Tensor(mul_84, arg490_1);  mul_84 = arg490_1 = None
        view_373 = torch.ops.aten.reshape.default(add_172, [48, 128])
        permute_203 = self._frozen_param1280
        addmm_137 = torch.ops.aten.addmm.default(arg492_1, view_373, permute_203);  arg492_1 = view_373 = permute_203 = None
        view_374 = torch.ops.aten.reshape.default(addmm_137, [1, 48, 512]);  addmm_137 = None
        relu_41 = torch.ops.aten.relu.default(view_374);  view_374 = None
        view_375 = torch.ops.aten.reshape.default(relu_41, [48, 512]);  relu_41 = None
        permute_204 = self._frozen_param1281
        addmm_138 = torch.ops.aten.addmm.default(arg494_1, view_375, permute_204);  arg494_1 = view_375 = permute_204 = None
        view_376 = torch.ops.aten.reshape.default(addmm_138, [1, 48, 128]);  addmm_138 = None
        add_173 = torch.ops.aten.add.Tensor(view_376, add_172);  view_376 = add_172 = None
        mul_85 = torch.ops.aten.mul.Tensor(add_173, arg495_1);  add_173 = arg495_1 = None
        add_174 = torch.ops.aten.add.Tensor(mul_85, arg496_1);  mul_85 = arg496_1 = None
        view_377 = torch.ops.aten.reshape.default(add_174, [48, 128])
        permute_205 = self._frozen_param1282
        addmm_139 = torch.ops.aten.addmm.default(arg498_1, view_377, permute_205);  arg498_1 = view_377 = permute_205 = None
        view_378 = torch.ops.aten.reshape.default(addmm_139, [1, 48, 512]);  addmm_139 = None
        relu_42 = torch.ops.aten.relu.default(view_378);  view_378 = None
        view_379 = torch.ops.aten.reshape.default(relu_42, [48, 512]);  relu_42 = None
        permute_206 = self._frozen_param1283
        addmm_140 = torch.ops.aten.addmm.default(arg500_1, view_379, permute_206);  arg500_1 = view_379 = permute_206 = None
        view_380 = torch.ops.aten.reshape.default(addmm_140, [1, 48, 128]);  addmm_140 = None
        add_175 = torch.ops.aten.add.Tensor(view_380, add_174);  view_380 = add_174 = None
        mul_86 = torch.ops.aten.mul.Tensor(add_175, arg501_1);  add_175 = arg501_1 = None
        add_176 = torch.ops.aten.add.Tensor(mul_86, arg502_1);  mul_86 = arg502_1 = None
        view_381 = torch.ops.aten.reshape.default(add_176, [48, 128])
        permute_207 = self._frozen_param1284
        addmm_141 = torch.ops.aten.addmm.default(arg504_1, view_381, permute_207);  arg504_1 = view_381 = permute_207 = None
        view_382 = torch.ops.aten.reshape.default(addmm_141, [1, 48, 512]);  addmm_141 = None
        relu_43 = torch.ops.aten.relu.default(view_382);  view_382 = None
        view_383 = torch.ops.aten.reshape.default(relu_43, [48, 512]);  relu_43 = None
        permute_208 = self._frozen_param1285
        addmm_142 = torch.ops.aten.addmm.default(arg506_1, view_383, permute_208);  arg506_1 = view_383 = permute_208 = None
        view_384 = torch.ops.aten.reshape.default(addmm_142, [1, 48, 128]);  addmm_142 = None
        add_177 = torch.ops.aten.add.Tensor(view_384, add_176);  view_384 = add_176 = None
        mul_87 = torch.ops.aten.mul.Tensor(add_177, arg507_1);  add_177 = arg507_1 = None
        add_178 = torch.ops.aten.add.Tensor(mul_87, arg508_1);  mul_87 = arg508_1 = None
        view_385 = torch.ops.aten.reshape.default(add_178, [48, 128]);  add_178 = None
        permute_209 = self._frozen_param1286
        addmm_143 = torch.ops.aten.addmm.default(arg510_1, view_385, permute_209);  arg510_1 = view_385 = permute_209 = None
        view_386 = torch.ops.aten.reshape.default(addmm_143, [1, 48, 512]);  addmm_143 = None
        add_179 = torch.ops.aten.add.Tensor(view_386, add_164);  view_386 = add_164 = None
        mul_88 = torch.ops.aten.mul.Tensor(add_179, arg511_1);  add_179 = arg511_1 = None
        add_180 = torch.ops.aten.add.Tensor(mul_88, arg512_1);  mul_88 = arg512_1 = None
        view_387 = torch.ops.aten.reshape.default(add_180, [48, 512])
        cat_default_37 = self._frozen_param1518
        cat_default_38 = self._frozen_param1519
        cat_default_36 = self._frozen_param1520
        addmm_default_12 = torch.ops.aten.addmm.default(cat_default_37, view_387, cat_default_36);  cat_default_37 = view_387 = cat_default_36 = None
        split_with_sizes_default_24 = torch.ops.aten.split_with_sizes.default(addmm_default_12, [128, 128, 128], 1);  addmm_default_12 = None
        getitem_158 = split_with_sizes_default_24[0]
        getitem_159 = split_with_sizes_default_24[1]
        view_388 = torch.ops.aten.reshape.default(getitem_159, [1, 48, 128]);  getitem_159 = None
        mul_89 = torch.ops.aten.mul.Tensor(view_388, arg515_1);  view_388 = arg515_1 = None
        add_181 = torch.ops.aten.add.Tensor(mul_89, arg516_1);  mul_89 = arg516_1 = None
        getitem_160 = split_with_sizes_default_24[2];  split_with_sizes_default_24 = None
        view_390 = torch.ops.aten.reshape.default(getitem_160, [1, 48, 128]);  getitem_160 = None
        mul_90 = torch.ops.aten.mul.Tensor(view_390, arg519_1);  view_390 = arg519_1 = None
        add_182 = torch.ops.aten.add.Tensor(mul_90, arg520_1);  mul_90 = arg520_1 = None
        view_391 = torch.ops.aten.reshape.default(add_182, [-1, 128]);  add_182 = None
        mm_default_12 = torch.ops.aten.mm.default(view_391, cat_default_38);  view_391 = cat_default_38 = None
        split_with_sizes_default_25 = torch.ops.aten.split_with_sizes.default(mm_default_12, [128, 128], 1);  mm_default_12 = None
        getitem_161 = split_with_sizes_default_25[0]
        add_184 = torch.ops.aten.add.Tensor(getitem_161, arg524_1);  getitem_161 = arg524_1 = None
        view_395 = torch.ops.aten.reshape.default(add_184, [1, 48, 128]);  add_184 = None
        view_396 = torch.ops.aten.reshape.default(view_395, [1, 48, -1, 32]);  view_395 = None
        permute_215 = torch.ops.aten.permute.default(view_396, [0, 2, 1, 3]);  view_396 = None
        getitem_162 = split_with_sizes_default_25[1];  split_with_sizes_default_25 = None
        add_183 = torch.ops.aten.add.Tensor(getitem_162, arg522_1);  getitem_162 = arg522_1 = None
        view_392 = torch.ops.aten.reshape.default(add_183, [1, 48, 128]);  add_183 = None
        view_393 = torch.ops.aten.reshape.default(view_392, [1, 48, -1, 32]);  view_392 = None
        permute_213 = torch.ops.aten.permute.default(view_393, [0, 2, 1, 3]);  view_393 = None
        view_398 = torch.ops.aten.reshape.default(getitem_158, [1, 48, 128]);  getitem_158 = None
        view_399 = torch.ops.aten.reshape.default(view_398, [1, 48, -1, 32]);  view_398 = None
        permute_217 = torch.ops.aten.permute.default(view_399, [0, 2, 1, 3]);  view_399 = None
        _scaled_dot_product_efficient_attention_11 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_213, permute_215, permute_217, expand_1, False, scale = 0.1767766952966369);  permute_213 = permute_215 = permute_217 = None
        getitem_44 = _scaled_dot_product_efficient_attention_11[0];  _scaled_dot_product_efficient_attention_11 = None
        permute_218 = torch.ops.aten.permute.default(getitem_44, [0, 2, 1, 3]);  getitem_44 = None
        view_401 = torch.ops.aten.reshape.default(permute_218, [1, 48, -1]);  permute_218 = None
        view_402 = torch.ops.aten.reshape.default(view_401, [48, 128]);  view_401 = None
        permute_219 = self._frozen_param1292
        addmm_147 = torch.ops.aten.addmm.default(arg528_1, view_402, permute_219);  arg528_1 = view_402 = permute_219 = None
        view_403 = torch.ops.aten.reshape.default(addmm_147, [1, 48, 128]);  addmm_147 = None
        add_185 = torch.ops.aten.add.Tensor(view_403, add_181);  view_403 = add_181 = None
        mul_91 = torch.ops.aten.mul.Tensor(add_185, arg529_1);  add_185 = arg529_1 = None
        add_186 = torch.ops.aten.add.Tensor(mul_91, arg530_1);  mul_91 = arg530_1 = None
        view_404 = torch.ops.aten.reshape.default(add_186, [48, 128])
        permute_220 = self._frozen_param1293
        addmm_148 = torch.ops.aten.addmm.default(arg532_1, view_404, permute_220);  arg532_1 = view_404 = permute_220 = None
        view_405 = torch.ops.aten.reshape.default(addmm_148, [1, 48, 512]);  addmm_148 = None
        relu_44 = torch.ops.aten.relu.default(view_405);  view_405 = None
        view_406 = torch.ops.aten.reshape.default(relu_44, [48, 512]);  relu_44 = None
        permute_221 = self._frozen_param1294
        addmm_149 = torch.ops.aten.addmm.default(arg534_1, view_406, permute_221);  arg534_1 = view_406 = permute_221 = None
        view_407 = torch.ops.aten.reshape.default(addmm_149, [1, 48, 128]);  addmm_149 = None
        add_187 = torch.ops.aten.add.Tensor(view_407, add_186);  view_407 = add_186 = None
        mul_92 = torch.ops.aten.mul.Tensor(add_187, arg535_1);  add_187 = arg535_1 = None
        add_188 = torch.ops.aten.add.Tensor(mul_92, arg536_1);  mul_92 = arg536_1 = None
        view_408 = torch.ops.aten.reshape.default(add_188, [48, 128])
        permute_222 = self._frozen_param1295
        addmm_150 = torch.ops.aten.addmm.default(arg538_1, view_408, permute_222);  arg538_1 = view_408 = permute_222 = None
        view_409 = torch.ops.aten.reshape.default(addmm_150, [1, 48, 512]);  addmm_150 = None
        relu_45 = torch.ops.aten.relu.default(view_409);  view_409 = None
        view_410 = torch.ops.aten.reshape.default(relu_45, [48, 512]);  relu_45 = None
        permute_223 = self._frozen_param1296
        addmm_151 = torch.ops.aten.addmm.default(arg540_1, view_410, permute_223);  arg540_1 = view_410 = permute_223 = None
        view_411 = torch.ops.aten.reshape.default(addmm_151, [1, 48, 128]);  addmm_151 = None
        add_189 = torch.ops.aten.add.Tensor(view_411, add_188);  view_411 = add_188 = None
        mul_93 = torch.ops.aten.mul.Tensor(add_189, arg541_1);  add_189 = arg541_1 = None
        add_190 = torch.ops.aten.add.Tensor(mul_93, arg542_1);  mul_93 = arg542_1 = None
        view_412 = torch.ops.aten.reshape.default(add_190, [48, 128])
        permute_224 = self._frozen_param1297
        addmm_152 = torch.ops.aten.addmm.default(arg544_1, view_412, permute_224);  arg544_1 = view_412 = permute_224 = None
        view_413 = torch.ops.aten.reshape.default(addmm_152, [1, 48, 512]);  addmm_152 = None
        relu_46 = torch.ops.aten.relu.default(view_413);  view_413 = None
        view_414 = torch.ops.aten.reshape.default(relu_46, [48, 512]);  relu_46 = None
        permute_225 = self._frozen_param1298
        addmm_153 = torch.ops.aten.addmm.default(arg546_1, view_414, permute_225);  arg546_1 = view_414 = permute_225 = None
        view_415 = torch.ops.aten.reshape.default(addmm_153, [1, 48, 128]);  addmm_153 = None
        add_191 = torch.ops.aten.add.Tensor(view_415, add_190);  view_415 = add_190 = None
        mul_94 = torch.ops.aten.mul.Tensor(add_191, arg547_1);  add_191 = arg547_1 = None
        add_192 = torch.ops.aten.add.Tensor(mul_94, arg548_1);  mul_94 = arg548_1 = None
        view_416 = torch.ops.aten.reshape.default(add_192, [48, 128])
        permute_226 = self._frozen_param1299
        addmm_154 = torch.ops.aten.addmm.default(arg550_1, view_416, permute_226);  arg550_1 = view_416 = permute_226 = None
        view_417 = torch.ops.aten.reshape.default(addmm_154, [1, 48, 512]);  addmm_154 = None
        relu_47 = torch.ops.aten.relu.default(view_417);  view_417 = None
        view_418 = torch.ops.aten.reshape.default(relu_47, [48, 512]);  relu_47 = None
        permute_227 = self._frozen_param1300
        addmm_155 = torch.ops.aten.addmm.default(arg552_1, view_418, permute_227);  arg552_1 = view_418 = permute_227 = None
        view_419 = torch.ops.aten.reshape.default(addmm_155, [1, 48, 128]);  addmm_155 = None
        add_193 = torch.ops.aten.add.Tensor(view_419, add_192);  view_419 = add_192 = None
        mul_95 = torch.ops.aten.mul.Tensor(add_193, arg553_1);  add_193 = arg553_1 = None
        add_194 = torch.ops.aten.add.Tensor(mul_95, arg554_1);  mul_95 = arg554_1 = None
        view_420 = torch.ops.aten.reshape.default(add_194, [48, 128]);  add_194 = None
        permute_228 = self._frozen_param1301
        addmm_156 = torch.ops.aten.addmm.default(arg556_1, view_420, permute_228);  arg556_1 = view_420 = permute_228 = None
        view_421 = torch.ops.aten.reshape.default(addmm_156, [1, 48, 512]);  addmm_156 = None
        add_195 = torch.ops.aten.add.Tensor(view_421, add_180);  view_421 = add_180 = None
        mul_96 = torch.ops.aten.mul.Tensor(add_195, arg557_1);  add_195 = arg557_1 = None
        add_196 = torch.ops.aten.add.Tensor(mul_96, arg558_1);  mul_96 = arg558_1 = None
        view_422 = torch.ops.aten.reshape.default(add_196, [48, 512])
        cat_default_34 = self._frozen_param1521
        cat_default_35 = self._frozen_param1522
        cat_default_33 = self._frozen_param1523
        addmm_default_11 = torch.ops.aten.addmm.default(cat_default_34, view_422, cat_default_33);  cat_default_34 = view_422 = cat_default_33 = None
        split_with_sizes_default_22 = torch.ops.aten.split_with_sizes.default(addmm_default_11, [128, 128, 128], 1);  addmm_default_11 = None
        getitem_153 = split_with_sizes_default_22[0]
        getitem_154 = split_with_sizes_default_22[1]
        view_423 = torch.ops.aten.reshape.default(getitem_154, [1, 48, 128]);  getitem_154 = None
        mul_97 = torch.ops.aten.mul.Tensor(view_423, arg561_1);  view_423 = arg561_1 = None
        add_197 = torch.ops.aten.add.Tensor(mul_97, arg562_1);  mul_97 = arg562_1 = None
        getitem_155 = split_with_sizes_default_22[2];  split_with_sizes_default_22 = None
        view_425 = torch.ops.aten.reshape.default(getitem_155, [1, 48, 128]);  getitem_155 = None
        mul_98 = torch.ops.aten.mul.Tensor(view_425, arg565_1);  view_425 = arg565_1 = None
        add_198 = torch.ops.aten.add.Tensor(mul_98, arg566_1);  mul_98 = arg566_1 = None
        view_426 = torch.ops.aten.reshape.default(add_198, [-1, 128]);  add_198 = None
        mm_default_11 = torch.ops.aten.mm.default(view_426, cat_default_35);  view_426 = cat_default_35 = None
        split_with_sizes_default_23 = torch.ops.aten.split_with_sizes.default(mm_default_11, [128, 128], 1);  mm_default_11 = None
        getitem_156 = split_with_sizes_default_23[0]
        add_200 = torch.ops.aten.add.Tensor(getitem_156, arg570_1);  getitem_156 = arg570_1 = None
        view_430 = torch.ops.aten.reshape.default(add_200, [1, 48, 128]);  add_200 = None
        view_431 = torch.ops.aten.reshape.default(view_430, [1, 48, -1, 32]);  view_430 = None
        permute_234 = torch.ops.aten.permute.default(view_431, [0, 2, 1, 3]);  view_431 = None
        getitem_157 = split_with_sizes_default_23[1];  split_with_sizes_default_23 = None
        add_199 = torch.ops.aten.add.Tensor(getitem_157, arg568_1);  getitem_157 = arg568_1 = None
        view_427 = torch.ops.aten.reshape.default(add_199, [1, 48, 128]);  add_199 = None
        view_428 = torch.ops.aten.reshape.default(view_427, [1, 48, -1, 32]);  view_427 = None
        permute_232 = torch.ops.aten.permute.default(view_428, [0, 2, 1, 3]);  view_428 = None
        view_433 = torch.ops.aten.reshape.default(getitem_153, [1, 48, 128]);  getitem_153 = None
        view_434 = torch.ops.aten.reshape.default(view_433, [1, 48, -1, 32]);  view_433 = None
        permute_236 = torch.ops.aten.permute.default(view_434, [0, 2, 1, 3]);  view_434 = None
        _scaled_dot_product_efficient_attention_12 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_232, permute_234, permute_236, expand_1, False, scale = 0.1767766952966369);  permute_232 = permute_234 = permute_236 = None
        getitem_48 = _scaled_dot_product_efficient_attention_12[0];  _scaled_dot_product_efficient_attention_12 = None
        permute_237 = torch.ops.aten.permute.default(getitem_48, [0, 2, 1, 3]);  getitem_48 = None
        view_436 = torch.ops.aten.reshape.default(permute_237, [1, 48, -1]);  permute_237 = None
        view_437 = torch.ops.aten.reshape.default(view_436, [48, 128]);  view_436 = None
        permute_238 = self._frozen_param1307
        addmm_160 = torch.ops.aten.addmm.default(arg574_1, view_437, permute_238);  arg574_1 = view_437 = permute_238 = None
        view_438 = torch.ops.aten.reshape.default(addmm_160, [1, 48, 128]);  addmm_160 = None
        add_201 = torch.ops.aten.add.Tensor(view_438, add_197);  view_438 = add_197 = None
        mul_99 = torch.ops.aten.mul.Tensor(add_201, arg575_1);  add_201 = arg575_1 = None
        add_202 = torch.ops.aten.add.Tensor(mul_99, arg576_1);  mul_99 = arg576_1 = None
        view_439 = torch.ops.aten.reshape.default(add_202, [48, 128])
        permute_239 = self._frozen_param1308
        addmm_161 = torch.ops.aten.addmm.default(arg578_1, view_439, permute_239);  arg578_1 = view_439 = permute_239 = None
        view_440 = torch.ops.aten.reshape.default(addmm_161, [1, 48, 512]);  addmm_161 = None
        relu_48 = torch.ops.aten.relu.default(view_440);  view_440 = None
        view_441 = torch.ops.aten.reshape.default(relu_48, [48, 512]);  relu_48 = None
        permute_240 = self._frozen_param1309
        addmm_162 = torch.ops.aten.addmm.default(arg580_1, view_441, permute_240);  arg580_1 = view_441 = permute_240 = None
        view_442 = torch.ops.aten.reshape.default(addmm_162, [1, 48, 128]);  addmm_162 = None
        add_203 = torch.ops.aten.add.Tensor(view_442, add_202);  view_442 = add_202 = None
        mul_100 = torch.ops.aten.mul.Tensor(add_203, arg581_1);  add_203 = arg581_1 = None
        add_204 = torch.ops.aten.add.Tensor(mul_100, arg582_1);  mul_100 = arg582_1 = None
        view_443 = torch.ops.aten.reshape.default(add_204, [48, 128])
        permute_241 = self._frozen_param1310
        addmm_163 = torch.ops.aten.addmm.default(arg584_1, view_443, permute_241);  arg584_1 = view_443 = permute_241 = None
        view_444 = torch.ops.aten.reshape.default(addmm_163, [1, 48, 512]);  addmm_163 = None
        relu_49 = torch.ops.aten.relu.default(view_444);  view_444 = None
        view_445 = torch.ops.aten.reshape.default(relu_49, [48, 512]);  relu_49 = None
        permute_242 = self._frozen_param1311
        addmm_164 = torch.ops.aten.addmm.default(arg586_1, view_445, permute_242);  arg586_1 = view_445 = permute_242 = None
        view_446 = torch.ops.aten.reshape.default(addmm_164, [1, 48, 128]);  addmm_164 = None
        add_205 = torch.ops.aten.add.Tensor(view_446, add_204);  view_446 = add_204 = None
        mul_101 = torch.ops.aten.mul.Tensor(add_205, arg587_1);  add_205 = arg587_1 = None
        add_206 = torch.ops.aten.add.Tensor(mul_101, arg588_1);  mul_101 = arg588_1 = None
        view_447 = torch.ops.aten.reshape.default(add_206, [48, 128])
        permute_243 = self._frozen_param1312
        addmm_165 = torch.ops.aten.addmm.default(arg590_1, view_447, permute_243);  arg590_1 = view_447 = permute_243 = None
        view_448 = torch.ops.aten.reshape.default(addmm_165, [1, 48, 512]);  addmm_165 = None
        relu_50 = torch.ops.aten.relu.default(view_448);  view_448 = None
        view_449 = torch.ops.aten.reshape.default(relu_50, [48, 512]);  relu_50 = None
        permute_244 = self._frozen_param1313
        addmm_166 = torch.ops.aten.addmm.default(arg592_1, view_449, permute_244);  arg592_1 = view_449 = permute_244 = None
        view_450 = torch.ops.aten.reshape.default(addmm_166, [1, 48, 128]);  addmm_166 = None
        add_207 = torch.ops.aten.add.Tensor(view_450, add_206);  view_450 = add_206 = None
        mul_102 = torch.ops.aten.mul.Tensor(add_207, arg593_1);  add_207 = arg593_1 = None
        add_208 = torch.ops.aten.add.Tensor(mul_102, arg594_1);  mul_102 = arg594_1 = None
        view_451 = torch.ops.aten.reshape.default(add_208, [48, 128])
        permute_245 = self._frozen_param1314
        addmm_167 = torch.ops.aten.addmm.default(arg596_1, view_451, permute_245);  arg596_1 = view_451 = permute_245 = None
        view_452 = torch.ops.aten.reshape.default(addmm_167, [1, 48, 512]);  addmm_167 = None
        relu_51 = torch.ops.aten.relu.default(view_452);  view_452 = None
        view_453 = torch.ops.aten.reshape.default(relu_51, [48, 512]);  relu_51 = None
        permute_246 = self._frozen_param1315
        addmm_168 = torch.ops.aten.addmm.default(arg598_1, view_453, permute_246);  arg598_1 = view_453 = permute_246 = None
        view_454 = torch.ops.aten.reshape.default(addmm_168, [1, 48, 128]);  addmm_168 = None
        add_209 = torch.ops.aten.add.Tensor(view_454, add_208);  view_454 = add_208 = None
        mul_103 = torch.ops.aten.mul.Tensor(add_209, arg599_1);  add_209 = arg599_1 = None
        add_210 = torch.ops.aten.add.Tensor(mul_103, arg600_1);  mul_103 = arg600_1 = None
        view_455 = torch.ops.aten.reshape.default(add_210, [48, 128]);  add_210 = None
        permute_247 = self._frozen_param1316
        addmm_169 = torch.ops.aten.addmm.default(arg602_1, view_455, permute_247);  arg602_1 = view_455 = permute_247 = None
        view_456 = torch.ops.aten.reshape.default(addmm_169, [1, 48, 512]);  addmm_169 = None
        add_211 = torch.ops.aten.add.Tensor(view_456, add_196);  view_456 = add_196 = None
        mul_104 = torch.ops.aten.mul.Tensor(add_211, arg603_1);  add_211 = arg603_1 = None
        add_212 = torch.ops.aten.add.Tensor(mul_104, arg604_1);  mul_104 = arg604_1 = None
        view_457 = torch.ops.aten.reshape.default(add_212, [48, 512])
        cat_default_31 = self._frozen_param1524
        cat_default_32 = self._frozen_param1525
        cat_default_30 = self._frozen_param1526
        addmm_default_10 = torch.ops.aten.addmm.default(cat_default_31, view_457, cat_default_30);  cat_default_31 = view_457 = cat_default_30 = None
        split_with_sizes_default_20 = torch.ops.aten.split_with_sizes.default(addmm_default_10, [128, 128, 128], 1);  addmm_default_10 = None
        getitem_148 = split_with_sizes_default_20[0]
        getitem_149 = split_with_sizes_default_20[1]
        view_458 = torch.ops.aten.reshape.default(getitem_149, [1, 48, 128]);  getitem_149 = None
        mul_105 = torch.ops.aten.mul.Tensor(view_458, arg607_1);  view_458 = arg607_1 = None
        add_213 = torch.ops.aten.add.Tensor(mul_105, arg608_1);  mul_105 = arg608_1 = None
        getitem_150 = split_with_sizes_default_20[2];  split_with_sizes_default_20 = None
        view_460 = torch.ops.aten.reshape.default(getitem_150, [1, 48, 128]);  getitem_150 = None
        mul_106 = torch.ops.aten.mul.Tensor(view_460, arg611_1);  view_460 = arg611_1 = None
        add_214 = torch.ops.aten.add.Tensor(mul_106, arg612_1);  mul_106 = arg612_1 = None
        view_461 = torch.ops.aten.reshape.default(add_214, [-1, 128]);  add_214 = None
        mm_default_10 = torch.ops.aten.mm.default(view_461, cat_default_32);  view_461 = cat_default_32 = None
        split_with_sizes_default_21 = torch.ops.aten.split_with_sizes.default(mm_default_10, [128, 128], 1);  mm_default_10 = None
        getitem_151 = split_with_sizes_default_21[0]
        add_216 = torch.ops.aten.add.Tensor(getitem_151, arg616_1);  getitem_151 = arg616_1 = None
        view_465 = torch.ops.aten.reshape.default(add_216, [1, 48, 128]);  add_216 = None
        view_466 = torch.ops.aten.reshape.default(view_465, [1, 48, -1, 32]);  view_465 = None
        permute_253 = torch.ops.aten.permute.default(view_466, [0, 2, 1, 3]);  view_466 = None
        getitem_152 = split_with_sizes_default_21[1];  split_with_sizes_default_21 = None
        add_215 = torch.ops.aten.add.Tensor(getitem_152, arg614_1);  getitem_152 = arg614_1 = None
        view_462 = torch.ops.aten.reshape.default(add_215, [1, 48, 128]);  add_215 = None
        view_463 = torch.ops.aten.reshape.default(view_462, [1, 48, -1, 32]);  view_462 = None
        permute_251 = torch.ops.aten.permute.default(view_463, [0, 2, 1, 3]);  view_463 = None
        view_468 = torch.ops.aten.reshape.default(getitem_148, [1, 48, 128]);  getitem_148 = None
        view_469 = torch.ops.aten.reshape.default(view_468, [1, 48, -1, 32]);  view_468 = None
        permute_255 = torch.ops.aten.permute.default(view_469, [0, 2, 1, 3]);  view_469 = None
        _scaled_dot_product_efficient_attention_13 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_251, permute_253, permute_255, expand_1, False, scale = 0.1767766952966369);  permute_251 = permute_253 = permute_255 = None
        getitem_52 = _scaled_dot_product_efficient_attention_13[0];  _scaled_dot_product_efficient_attention_13 = None
        permute_256 = torch.ops.aten.permute.default(getitem_52, [0, 2, 1, 3]);  getitem_52 = None
        view_471 = torch.ops.aten.reshape.default(permute_256, [1, 48, -1]);  permute_256 = None
        view_472 = torch.ops.aten.reshape.default(view_471, [48, 128]);  view_471 = None
        permute_257 = self._frozen_param1322
        addmm_173 = torch.ops.aten.addmm.default(arg620_1, view_472, permute_257);  arg620_1 = view_472 = permute_257 = None
        view_473 = torch.ops.aten.reshape.default(addmm_173, [1, 48, 128]);  addmm_173 = None
        add_217 = torch.ops.aten.add.Tensor(view_473, add_213);  view_473 = add_213 = None
        mul_107 = torch.ops.aten.mul.Tensor(add_217, arg621_1);  add_217 = arg621_1 = None
        add_218 = torch.ops.aten.add.Tensor(mul_107, arg622_1);  mul_107 = arg622_1 = None
        view_474 = torch.ops.aten.reshape.default(add_218, [48, 128])
        permute_258 = self._frozen_param1323
        addmm_174 = torch.ops.aten.addmm.default(arg624_1, view_474, permute_258);  arg624_1 = view_474 = permute_258 = None
        view_475 = torch.ops.aten.reshape.default(addmm_174, [1, 48, 512]);  addmm_174 = None
        relu_52 = torch.ops.aten.relu.default(view_475);  view_475 = None
        view_476 = torch.ops.aten.reshape.default(relu_52, [48, 512]);  relu_52 = None
        permute_259 = self._frozen_param1324
        addmm_175 = torch.ops.aten.addmm.default(arg626_1, view_476, permute_259);  arg626_1 = view_476 = permute_259 = None
        view_477 = torch.ops.aten.reshape.default(addmm_175, [1, 48, 128]);  addmm_175 = None
        add_219 = torch.ops.aten.add.Tensor(view_477, add_218);  view_477 = add_218 = None
        mul_108 = torch.ops.aten.mul.Tensor(add_219, arg627_1);  add_219 = arg627_1 = None
        add_220 = torch.ops.aten.add.Tensor(mul_108, arg628_1);  mul_108 = arg628_1 = None
        view_478 = torch.ops.aten.reshape.default(add_220, [48, 128])
        permute_260 = self._frozen_param1325
        addmm_176 = torch.ops.aten.addmm.default(arg630_1, view_478, permute_260);  arg630_1 = view_478 = permute_260 = None
        view_479 = torch.ops.aten.reshape.default(addmm_176, [1, 48, 512]);  addmm_176 = None
        relu_53 = torch.ops.aten.relu.default(view_479);  view_479 = None
        view_480 = torch.ops.aten.reshape.default(relu_53, [48, 512]);  relu_53 = None
        permute_261 = self._frozen_param1326
        addmm_177 = torch.ops.aten.addmm.default(arg632_1, view_480, permute_261);  arg632_1 = view_480 = permute_261 = None
        view_481 = torch.ops.aten.reshape.default(addmm_177, [1, 48, 128]);  addmm_177 = None
        add_221 = torch.ops.aten.add.Tensor(view_481, add_220);  view_481 = add_220 = None
        mul_109 = torch.ops.aten.mul.Tensor(add_221, arg633_1);  add_221 = arg633_1 = None
        add_222 = torch.ops.aten.add.Tensor(mul_109, arg634_1);  mul_109 = arg634_1 = None
        view_482 = torch.ops.aten.reshape.default(add_222, [48, 128])
        permute_262 = self._frozen_param1327
        addmm_178 = torch.ops.aten.addmm.default(arg636_1, view_482, permute_262);  arg636_1 = view_482 = permute_262 = None
        view_483 = torch.ops.aten.reshape.default(addmm_178, [1, 48, 512]);  addmm_178 = None
        relu_54 = torch.ops.aten.relu.default(view_483);  view_483 = None
        view_484 = torch.ops.aten.reshape.default(relu_54, [48, 512]);  relu_54 = None
        permute_263 = self._frozen_param1328
        addmm_179 = torch.ops.aten.addmm.default(arg638_1, view_484, permute_263);  arg638_1 = view_484 = permute_263 = None
        view_485 = torch.ops.aten.reshape.default(addmm_179, [1, 48, 128]);  addmm_179 = None
        add_223 = torch.ops.aten.add.Tensor(view_485, add_222);  view_485 = add_222 = None
        mul_110 = torch.ops.aten.mul.Tensor(add_223, arg639_1);  add_223 = arg639_1 = None
        add_224 = torch.ops.aten.add.Tensor(mul_110, arg640_1);  mul_110 = arg640_1 = None
        view_486 = torch.ops.aten.reshape.default(add_224, [48, 128])
        permute_264 = self._frozen_param1329
        addmm_180 = torch.ops.aten.addmm.default(arg642_1, view_486, permute_264);  arg642_1 = view_486 = permute_264 = None
        view_487 = torch.ops.aten.reshape.default(addmm_180, [1, 48, 512]);  addmm_180 = None
        relu_55 = torch.ops.aten.relu.default(view_487);  view_487 = None
        view_488 = torch.ops.aten.reshape.default(relu_55, [48, 512]);  relu_55 = None
        permute_265 = self._frozen_param1330
        addmm_181 = torch.ops.aten.addmm.default(arg644_1, view_488, permute_265);  arg644_1 = view_488 = permute_265 = None
        view_489 = torch.ops.aten.reshape.default(addmm_181, [1, 48, 128]);  addmm_181 = None
        add_225 = torch.ops.aten.add.Tensor(view_489, add_224);  view_489 = add_224 = None
        mul_111 = torch.ops.aten.mul.Tensor(add_225, arg645_1);  add_225 = arg645_1 = None
        add_226 = torch.ops.aten.add.Tensor(mul_111, arg646_1);  mul_111 = arg646_1 = None
        view_490 = torch.ops.aten.reshape.default(add_226, [48, 128]);  add_226 = None
        permute_266 = self._frozen_param1331
        addmm_182 = torch.ops.aten.addmm.default(arg648_1, view_490, permute_266);  arg648_1 = view_490 = permute_266 = None
        view_491 = torch.ops.aten.reshape.default(addmm_182, [1, 48, 512]);  addmm_182 = None
        add_227 = torch.ops.aten.add.Tensor(view_491, add_212);  view_491 = add_212 = None
        mul_112 = torch.ops.aten.mul.Tensor(add_227, arg649_1);  add_227 = arg649_1 = None
        add_228 = torch.ops.aten.add.Tensor(mul_112, arg650_1);  mul_112 = arg650_1 = None
        view_492 = torch.ops.aten.reshape.default(add_228, [48, 512])
        cat_default_28 = self._frozen_param1527
        cat_default_29 = self._frozen_param1528
        cat_default_27 = self._frozen_param1529
        addmm_default_9 = torch.ops.aten.addmm.default(cat_default_28, view_492, cat_default_27);  cat_default_28 = view_492 = cat_default_27 = None
        split_with_sizes_default_18 = torch.ops.aten.split_with_sizes.default(addmm_default_9, [128, 128, 128], 1);  addmm_default_9 = None
        getitem_143 = split_with_sizes_default_18[0]
        getitem_144 = split_with_sizes_default_18[1]
        view_493 = torch.ops.aten.reshape.default(getitem_144, [1, 48, 128]);  getitem_144 = None
        mul_113 = torch.ops.aten.mul.Tensor(view_493, arg653_1);  view_493 = arg653_1 = None
        add_229 = torch.ops.aten.add.Tensor(mul_113, arg654_1);  mul_113 = arg654_1 = None
        getitem_145 = split_with_sizes_default_18[2];  split_with_sizes_default_18 = None
        view_495 = torch.ops.aten.reshape.default(getitem_145, [1, 48, 128]);  getitem_145 = None
        mul_114 = torch.ops.aten.mul.Tensor(view_495, arg657_1);  view_495 = arg657_1 = None
        add_230 = torch.ops.aten.add.Tensor(mul_114, arg658_1);  mul_114 = arg658_1 = None
        view_496 = torch.ops.aten.reshape.default(add_230, [-1, 128]);  add_230 = None
        mm_default_9 = torch.ops.aten.mm.default(view_496, cat_default_29);  view_496 = cat_default_29 = None
        split_with_sizes_default_19 = torch.ops.aten.split_with_sizes.default(mm_default_9, [128, 128], 1);  mm_default_9 = None
        getitem_146 = split_with_sizes_default_19[0]
        add_232 = torch.ops.aten.add.Tensor(getitem_146, arg662_1);  getitem_146 = arg662_1 = None
        view_500 = torch.ops.aten.reshape.default(add_232, [1, 48, 128]);  add_232 = None
        view_501 = torch.ops.aten.reshape.default(view_500, [1, 48, -1, 32]);  view_500 = None
        permute_272 = torch.ops.aten.permute.default(view_501, [0, 2, 1, 3]);  view_501 = None
        getitem_147 = split_with_sizes_default_19[1];  split_with_sizes_default_19 = None
        add_231 = torch.ops.aten.add.Tensor(getitem_147, arg660_1);  getitem_147 = arg660_1 = None
        view_497 = torch.ops.aten.reshape.default(add_231, [1, 48, 128]);  add_231 = None
        view_498 = torch.ops.aten.reshape.default(view_497, [1, 48, -1, 32]);  view_497 = None
        permute_270 = torch.ops.aten.permute.default(view_498, [0, 2, 1, 3]);  view_498 = None
        view_503 = torch.ops.aten.reshape.default(getitem_143, [1, 48, 128]);  getitem_143 = None
        view_504 = torch.ops.aten.reshape.default(view_503, [1, 48, -1, 32]);  view_503 = None
        permute_274 = torch.ops.aten.permute.default(view_504, [0, 2, 1, 3]);  view_504 = None
        _scaled_dot_product_efficient_attention_14 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_270, permute_272, permute_274, expand_1, False, scale = 0.1767766952966369);  permute_270 = permute_272 = permute_274 = None
        getitem_56 = _scaled_dot_product_efficient_attention_14[0];  _scaled_dot_product_efficient_attention_14 = None
        permute_275 = torch.ops.aten.permute.default(getitem_56, [0, 2, 1, 3]);  getitem_56 = None
        view_506 = torch.ops.aten.reshape.default(permute_275, [1, 48, -1]);  permute_275 = None
        view_507 = torch.ops.aten.reshape.default(view_506, [48, 128]);  view_506 = None
        permute_276 = self._frozen_param1337
        addmm_186 = torch.ops.aten.addmm.default(arg666_1, view_507, permute_276);  arg666_1 = view_507 = permute_276 = None
        view_508 = torch.ops.aten.reshape.default(addmm_186, [1, 48, 128]);  addmm_186 = None
        add_233 = torch.ops.aten.add.Tensor(view_508, add_229);  view_508 = add_229 = None
        mul_115 = torch.ops.aten.mul.Tensor(add_233, arg667_1);  add_233 = arg667_1 = None
        add_234 = torch.ops.aten.add.Tensor(mul_115, arg668_1);  mul_115 = arg668_1 = None
        view_509 = torch.ops.aten.reshape.default(add_234, [48, 128])
        permute_277 = self._frozen_param1338
        addmm_187 = torch.ops.aten.addmm.default(arg670_1, view_509, permute_277);  arg670_1 = view_509 = permute_277 = None
        view_510 = torch.ops.aten.reshape.default(addmm_187, [1, 48, 512]);  addmm_187 = None
        relu_56 = torch.ops.aten.relu.default(view_510);  view_510 = None
        view_511 = torch.ops.aten.reshape.default(relu_56, [48, 512]);  relu_56 = None
        permute_278 = self._frozen_param1339
        addmm_188 = torch.ops.aten.addmm.default(arg672_1, view_511, permute_278);  arg672_1 = view_511 = permute_278 = None
        view_512 = torch.ops.aten.reshape.default(addmm_188, [1, 48, 128]);  addmm_188 = None
        add_235 = torch.ops.aten.add.Tensor(view_512, add_234);  view_512 = add_234 = None
        mul_116 = torch.ops.aten.mul.Tensor(add_235, arg673_1);  add_235 = arg673_1 = None
        add_236 = torch.ops.aten.add.Tensor(mul_116, arg674_1);  mul_116 = arg674_1 = None
        view_513 = torch.ops.aten.reshape.default(add_236, [48, 128])
        permute_279 = self._frozen_param1340
        addmm_189 = torch.ops.aten.addmm.default(arg676_1, view_513, permute_279);  arg676_1 = view_513 = permute_279 = None
        view_514 = torch.ops.aten.reshape.default(addmm_189, [1, 48, 512]);  addmm_189 = None
        relu_57 = torch.ops.aten.relu.default(view_514);  view_514 = None
        view_515 = torch.ops.aten.reshape.default(relu_57, [48, 512]);  relu_57 = None
        permute_280 = self._frozen_param1341
        addmm_190 = torch.ops.aten.addmm.default(arg678_1, view_515, permute_280);  arg678_1 = view_515 = permute_280 = None
        view_516 = torch.ops.aten.reshape.default(addmm_190, [1, 48, 128]);  addmm_190 = None
        add_237 = torch.ops.aten.add.Tensor(view_516, add_236);  view_516 = add_236 = None
        mul_117 = torch.ops.aten.mul.Tensor(add_237, arg679_1);  add_237 = arg679_1 = None
        add_238 = torch.ops.aten.add.Tensor(mul_117, arg680_1);  mul_117 = arg680_1 = None
        view_517 = torch.ops.aten.reshape.default(add_238, [48, 128])
        permute_281 = self._frozen_param1342
        addmm_191 = torch.ops.aten.addmm.default(arg682_1, view_517, permute_281);  arg682_1 = view_517 = permute_281 = None
        view_518 = torch.ops.aten.reshape.default(addmm_191, [1, 48, 512]);  addmm_191 = None
        relu_58 = torch.ops.aten.relu.default(view_518);  view_518 = None
        view_519 = torch.ops.aten.reshape.default(relu_58, [48, 512]);  relu_58 = None
        permute_282 = self._frozen_param1343
        addmm_192 = torch.ops.aten.addmm.default(arg684_1, view_519, permute_282);  arg684_1 = view_519 = permute_282 = None
        view_520 = torch.ops.aten.reshape.default(addmm_192, [1, 48, 128]);  addmm_192 = None
        add_239 = torch.ops.aten.add.Tensor(view_520, add_238);  view_520 = add_238 = None
        mul_118 = torch.ops.aten.mul.Tensor(add_239, arg685_1);  add_239 = arg685_1 = None
        add_240 = torch.ops.aten.add.Tensor(mul_118, arg686_1);  mul_118 = arg686_1 = None
        view_521 = torch.ops.aten.reshape.default(add_240, [48, 128])
        permute_283 = self._frozen_param1344
        addmm_193 = torch.ops.aten.addmm.default(arg688_1, view_521, permute_283);  arg688_1 = view_521 = permute_283 = None
        view_522 = torch.ops.aten.reshape.default(addmm_193, [1, 48, 512]);  addmm_193 = None
        relu_59 = torch.ops.aten.relu.default(view_522);  view_522 = None
        view_523 = torch.ops.aten.reshape.default(relu_59, [48, 512]);  relu_59 = None
        permute_284 = self._frozen_param1345
        addmm_194 = torch.ops.aten.addmm.default(arg690_1, view_523, permute_284);  arg690_1 = view_523 = permute_284 = None
        view_524 = torch.ops.aten.reshape.default(addmm_194, [1, 48, 128]);  addmm_194 = None
        add_241 = torch.ops.aten.add.Tensor(view_524, add_240);  view_524 = add_240 = None
        mul_119 = torch.ops.aten.mul.Tensor(add_241, arg691_1);  add_241 = arg691_1 = None
        add_242 = torch.ops.aten.add.Tensor(mul_119, arg692_1);  mul_119 = arg692_1 = None
        view_525 = torch.ops.aten.reshape.default(add_242, [48, 128]);  add_242 = None
        permute_285 = self._frozen_param1346
        addmm_195 = torch.ops.aten.addmm.default(arg694_1, view_525, permute_285);  arg694_1 = view_525 = permute_285 = None
        view_526 = torch.ops.aten.reshape.default(addmm_195, [1, 48, 512]);  addmm_195 = None
        add_243 = torch.ops.aten.add.Tensor(view_526, add_228);  view_526 = add_228 = None
        mul_120 = torch.ops.aten.mul.Tensor(add_243, arg695_1);  add_243 = arg695_1 = None
        add_244 = torch.ops.aten.add.Tensor(mul_120, arg696_1);  mul_120 = arg696_1 = None
        view_527 = torch.ops.aten.reshape.default(add_244, [48, 512])
        cat_default_25 = self._frozen_param1530
        cat_default_26 = self._frozen_param1531
        cat_default_24 = self._frozen_param1532
        addmm_default_8 = torch.ops.aten.addmm.default(cat_default_25, view_527, cat_default_24);  cat_default_25 = view_527 = cat_default_24 = None
        split_with_sizes_default_16 = torch.ops.aten.split_with_sizes.default(addmm_default_8, [128, 128, 128], 1);  addmm_default_8 = None
        getitem_138 = split_with_sizes_default_16[0]
        getitem_139 = split_with_sizes_default_16[1]
        view_528 = torch.ops.aten.reshape.default(getitem_139, [1, 48, 128]);  getitem_139 = None
        mul_121 = torch.ops.aten.mul.Tensor(view_528, arg699_1);  view_528 = arg699_1 = None
        add_245 = torch.ops.aten.add.Tensor(mul_121, arg700_1);  mul_121 = arg700_1 = None
        getitem_140 = split_with_sizes_default_16[2];  split_with_sizes_default_16 = None
        view_530 = torch.ops.aten.reshape.default(getitem_140, [1, 48, 128]);  getitem_140 = None
        mul_122 = torch.ops.aten.mul.Tensor(view_530, arg703_1);  view_530 = arg703_1 = None
        add_246 = torch.ops.aten.add.Tensor(mul_122, arg704_1);  mul_122 = arg704_1 = None
        view_531 = torch.ops.aten.reshape.default(add_246, [-1, 128]);  add_246 = None
        mm_default_8 = torch.ops.aten.mm.default(view_531, cat_default_26);  view_531 = cat_default_26 = None
        split_with_sizes_default_17 = torch.ops.aten.split_with_sizes.default(mm_default_8, [128, 128], 1);  mm_default_8 = None
        getitem_141 = split_with_sizes_default_17[0]
        add_248 = torch.ops.aten.add.Tensor(getitem_141, arg708_1);  getitem_141 = arg708_1 = None
        view_535 = torch.ops.aten.reshape.default(add_248, [1, 48, 128]);  add_248 = None
        view_536 = torch.ops.aten.reshape.default(view_535, [1, 48, -1, 32]);  view_535 = None
        permute_291 = torch.ops.aten.permute.default(view_536, [0, 2, 1, 3]);  view_536 = None
        getitem_142 = split_with_sizes_default_17[1];  split_with_sizes_default_17 = None
        add_247 = torch.ops.aten.add.Tensor(getitem_142, arg706_1);  getitem_142 = arg706_1 = None
        view_532 = torch.ops.aten.reshape.default(add_247, [1, 48, 128]);  add_247 = None
        view_533 = torch.ops.aten.reshape.default(view_532, [1, 48, -1, 32]);  view_532 = None
        permute_289 = torch.ops.aten.permute.default(view_533, [0, 2, 1, 3]);  view_533 = None
        view_538 = torch.ops.aten.reshape.default(getitem_138, [1, 48, 128]);  getitem_138 = None
        view_539 = torch.ops.aten.reshape.default(view_538, [1, 48, -1, 32]);  view_538 = None
        permute_293 = torch.ops.aten.permute.default(view_539, [0, 2, 1, 3]);  view_539 = None
        _scaled_dot_product_efficient_attention_15 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_289, permute_291, permute_293, expand_1, False, scale = 0.1767766952966369);  permute_289 = permute_291 = permute_293 = None
        getitem_60 = _scaled_dot_product_efficient_attention_15[0];  _scaled_dot_product_efficient_attention_15 = None
        permute_294 = torch.ops.aten.permute.default(getitem_60, [0, 2, 1, 3]);  getitem_60 = None
        view_541 = torch.ops.aten.reshape.default(permute_294, [1, 48, -1]);  permute_294 = None
        view_542 = torch.ops.aten.reshape.default(view_541, [48, 128]);  view_541 = None
        permute_295 = self._frozen_param1352
        addmm_199 = torch.ops.aten.addmm.default(arg712_1, view_542, permute_295);  arg712_1 = view_542 = permute_295 = None
        view_543 = torch.ops.aten.reshape.default(addmm_199, [1, 48, 128]);  addmm_199 = None
        add_249 = torch.ops.aten.add.Tensor(view_543, add_245);  view_543 = add_245 = None
        mul_123 = torch.ops.aten.mul.Tensor(add_249, arg713_1);  add_249 = arg713_1 = None
        add_250 = torch.ops.aten.add.Tensor(mul_123, arg714_1);  mul_123 = arg714_1 = None
        view_544 = torch.ops.aten.reshape.default(add_250, [48, 128])
        permute_296 = self._frozen_param1353
        addmm_200 = torch.ops.aten.addmm.default(arg716_1, view_544, permute_296);  arg716_1 = view_544 = permute_296 = None
        view_545 = torch.ops.aten.reshape.default(addmm_200, [1, 48, 512]);  addmm_200 = None
        relu_60 = torch.ops.aten.relu.default(view_545);  view_545 = None
        view_546 = torch.ops.aten.reshape.default(relu_60, [48, 512]);  relu_60 = None
        permute_297 = self._frozen_param1354
        addmm_201 = torch.ops.aten.addmm.default(arg718_1, view_546, permute_297);  arg718_1 = view_546 = permute_297 = None
        view_547 = torch.ops.aten.reshape.default(addmm_201, [1, 48, 128]);  addmm_201 = None
        add_251 = torch.ops.aten.add.Tensor(view_547, add_250);  view_547 = add_250 = None
        mul_124 = torch.ops.aten.mul.Tensor(add_251, arg719_1);  add_251 = arg719_1 = None
        add_252 = torch.ops.aten.add.Tensor(mul_124, arg720_1);  mul_124 = arg720_1 = None
        view_548 = torch.ops.aten.reshape.default(add_252, [48, 128])
        permute_298 = self._frozen_param1355
        addmm_202 = torch.ops.aten.addmm.default(arg722_1, view_548, permute_298);  arg722_1 = view_548 = permute_298 = None
        view_549 = torch.ops.aten.reshape.default(addmm_202, [1, 48, 512]);  addmm_202 = None
        relu_61 = torch.ops.aten.relu.default(view_549);  view_549 = None
        view_550 = torch.ops.aten.reshape.default(relu_61, [48, 512]);  relu_61 = None
        permute_299 = self._frozen_param1356
        addmm_203 = torch.ops.aten.addmm.default(arg724_1, view_550, permute_299);  arg724_1 = view_550 = permute_299 = None
        view_551 = torch.ops.aten.reshape.default(addmm_203, [1, 48, 128]);  addmm_203 = None
        add_253 = torch.ops.aten.add.Tensor(view_551, add_252);  view_551 = add_252 = None
        mul_125 = torch.ops.aten.mul.Tensor(add_253, arg725_1);  add_253 = arg725_1 = None
        add_254 = torch.ops.aten.add.Tensor(mul_125, arg726_1);  mul_125 = arg726_1 = None
        view_552 = torch.ops.aten.reshape.default(add_254, [48, 128])
        permute_300 = self._frozen_param1357
        addmm_204 = torch.ops.aten.addmm.default(arg728_1, view_552, permute_300);  arg728_1 = view_552 = permute_300 = None
        view_553 = torch.ops.aten.reshape.default(addmm_204, [1, 48, 512]);  addmm_204 = None
        relu_62 = torch.ops.aten.relu.default(view_553);  view_553 = None
        view_554 = torch.ops.aten.reshape.default(relu_62, [48, 512]);  relu_62 = None
        permute_301 = self._frozen_param1358
        addmm_205 = torch.ops.aten.addmm.default(arg730_1, view_554, permute_301);  arg730_1 = view_554 = permute_301 = None
        view_555 = torch.ops.aten.reshape.default(addmm_205, [1, 48, 128]);  addmm_205 = None
        add_255 = torch.ops.aten.add.Tensor(view_555, add_254);  view_555 = add_254 = None
        mul_126 = torch.ops.aten.mul.Tensor(add_255, arg731_1);  add_255 = arg731_1 = None
        add_256 = torch.ops.aten.add.Tensor(mul_126, arg732_1);  mul_126 = arg732_1 = None
        view_556 = torch.ops.aten.reshape.default(add_256, [48, 128])
        permute_302 = self._frozen_param1359
        addmm_206 = torch.ops.aten.addmm.default(arg734_1, view_556, permute_302);  arg734_1 = view_556 = permute_302 = None
        view_557 = torch.ops.aten.reshape.default(addmm_206, [1, 48, 512]);  addmm_206 = None
        relu_63 = torch.ops.aten.relu.default(view_557);  view_557 = None
        view_558 = torch.ops.aten.reshape.default(relu_63, [48, 512]);  relu_63 = None
        permute_303 = self._frozen_param1360
        addmm_207 = torch.ops.aten.addmm.default(arg736_1, view_558, permute_303);  arg736_1 = view_558 = permute_303 = None
        view_559 = torch.ops.aten.reshape.default(addmm_207, [1, 48, 128]);  addmm_207 = None
        add_257 = torch.ops.aten.add.Tensor(view_559, add_256);  view_559 = add_256 = None
        mul_127 = torch.ops.aten.mul.Tensor(add_257, arg737_1);  add_257 = arg737_1 = None
        add_258 = torch.ops.aten.add.Tensor(mul_127, arg738_1);  mul_127 = arg738_1 = None
        view_560 = torch.ops.aten.reshape.default(add_258, [48, 128]);  add_258 = None
        permute_304 = self._frozen_param1361
        addmm_208 = torch.ops.aten.addmm.default(arg740_1, view_560, permute_304);  arg740_1 = view_560 = permute_304 = None
        view_561 = torch.ops.aten.reshape.default(addmm_208, [1, 48, 512]);  addmm_208 = None
        add_259 = torch.ops.aten.add.Tensor(view_561, add_244);  view_561 = add_244 = None
        mul_128 = torch.ops.aten.mul.Tensor(add_259, arg741_1);  add_259 = arg741_1 = None
        add_260 = torch.ops.aten.add.Tensor(mul_128, arg742_1);  mul_128 = arg742_1 = None
        view_562 = torch.ops.aten.reshape.default(add_260, [48, 512])
        cat_default_22 = self._frozen_param1533
        cat_default_23 = self._frozen_param1534
        cat_default_21 = self._frozen_param1535
        addmm_default_7 = torch.ops.aten.addmm.default(cat_default_22, view_562, cat_default_21);  cat_default_22 = view_562 = cat_default_21 = None
        split_with_sizes_default_14 = torch.ops.aten.split_with_sizes.default(addmm_default_7, [128, 128, 128], 1);  addmm_default_7 = None
        getitem_133 = split_with_sizes_default_14[0]
        getitem_134 = split_with_sizes_default_14[1]
        view_563 = torch.ops.aten.reshape.default(getitem_134, [1, 48, 128]);  getitem_134 = None
        mul_129 = torch.ops.aten.mul.Tensor(view_563, arg745_1);  view_563 = arg745_1 = None
        add_261 = torch.ops.aten.add.Tensor(mul_129, arg746_1);  mul_129 = arg746_1 = None
        getitem_135 = split_with_sizes_default_14[2];  split_with_sizes_default_14 = None
        view_565 = torch.ops.aten.reshape.default(getitem_135, [1, 48, 128]);  getitem_135 = None
        mul_130 = torch.ops.aten.mul.Tensor(view_565, arg749_1);  view_565 = arg749_1 = None
        add_262 = torch.ops.aten.add.Tensor(mul_130, arg750_1);  mul_130 = arg750_1 = None
        view_566 = torch.ops.aten.reshape.default(add_262, [-1, 128]);  add_262 = None
        mm_default_7 = torch.ops.aten.mm.default(view_566, cat_default_23);  view_566 = cat_default_23 = None
        split_with_sizes_default_15 = torch.ops.aten.split_with_sizes.default(mm_default_7, [128, 128], 1);  mm_default_7 = None
        getitem_136 = split_with_sizes_default_15[0]
        add_264 = torch.ops.aten.add.Tensor(getitem_136, arg754_1);  getitem_136 = arg754_1 = None
        view_570 = torch.ops.aten.reshape.default(add_264, [1, 48, 128]);  add_264 = None
        view_571 = torch.ops.aten.reshape.default(view_570, [1, 48, -1, 32]);  view_570 = None
        permute_310 = torch.ops.aten.permute.default(view_571, [0, 2, 1, 3]);  view_571 = None
        getitem_137 = split_with_sizes_default_15[1];  split_with_sizes_default_15 = None
        add_263 = torch.ops.aten.add.Tensor(getitem_137, arg752_1);  getitem_137 = arg752_1 = None
        view_567 = torch.ops.aten.reshape.default(add_263, [1, 48, 128]);  add_263 = None
        view_568 = torch.ops.aten.reshape.default(view_567, [1, 48, -1, 32]);  view_567 = None
        permute_308 = torch.ops.aten.permute.default(view_568, [0, 2, 1, 3]);  view_568 = None
        view_573 = torch.ops.aten.reshape.default(getitem_133, [1, 48, 128]);  getitem_133 = None
        view_574 = torch.ops.aten.reshape.default(view_573, [1, 48, -1, 32]);  view_573 = None
        permute_312 = torch.ops.aten.permute.default(view_574, [0, 2, 1, 3]);  view_574 = None
        _scaled_dot_product_efficient_attention_16 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_308, permute_310, permute_312, expand_1, False, scale = 0.1767766952966369);  permute_308 = permute_310 = permute_312 = None
        getitem_64 = _scaled_dot_product_efficient_attention_16[0];  _scaled_dot_product_efficient_attention_16 = None
        permute_313 = torch.ops.aten.permute.default(getitem_64, [0, 2, 1, 3]);  getitem_64 = None
        view_576 = torch.ops.aten.reshape.default(permute_313, [1, 48, -1]);  permute_313 = None
        view_577 = torch.ops.aten.reshape.default(view_576, [48, 128]);  view_576 = None
        permute_314 = self._frozen_param1367
        addmm_212 = torch.ops.aten.addmm.default(arg758_1, view_577, permute_314);  arg758_1 = view_577 = permute_314 = None
        view_578 = torch.ops.aten.reshape.default(addmm_212, [1, 48, 128]);  addmm_212 = None
        add_265 = torch.ops.aten.add.Tensor(view_578, add_261);  view_578 = add_261 = None
        mul_131 = torch.ops.aten.mul.Tensor(add_265, arg759_1);  add_265 = arg759_1 = None
        add_266 = torch.ops.aten.add.Tensor(mul_131, arg760_1);  mul_131 = arg760_1 = None
        view_579 = torch.ops.aten.reshape.default(add_266, [48, 128])
        permute_315 = self._frozen_param1368
        addmm_213 = torch.ops.aten.addmm.default(arg762_1, view_579, permute_315);  arg762_1 = view_579 = permute_315 = None
        view_580 = torch.ops.aten.reshape.default(addmm_213, [1, 48, 512]);  addmm_213 = None
        relu_64 = torch.ops.aten.relu.default(view_580);  view_580 = None
        view_581 = torch.ops.aten.reshape.default(relu_64, [48, 512]);  relu_64 = None
        permute_316 = self._frozen_param1369
        addmm_214 = torch.ops.aten.addmm.default(arg764_1, view_581, permute_316);  arg764_1 = view_581 = permute_316 = None
        view_582 = torch.ops.aten.reshape.default(addmm_214, [1, 48, 128]);  addmm_214 = None
        add_267 = torch.ops.aten.add.Tensor(view_582, add_266);  view_582 = add_266 = None
        mul_132 = torch.ops.aten.mul.Tensor(add_267, arg765_1);  add_267 = arg765_1 = None
        add_268 = torch.ops.aten.add.Tensor(mul_132, arg766_1);  mul_132 = arg766_1 = None
        view_583 = torch.ops.aten.reshape.default(add_268, [48, 128])
        permute_317 = self._frozen_param1370
        addmm_215 = torch.ops.aten.addmm.default(arg768_1, view_583, permute_317);  arg768_1 = view_583 = permute_317 = None
        view_584 = torch.ops.aten.reshape.default(addmm_215, [1, 48, 512]);  addmm_215 = None
        relu_65 = torch.ops.aten.relu.default(view_584);  view_584 = None
        view_585 = torch.ops.aten.reshape.default(relu_65, [48, 512]);  relu_65 = None
        permute_318 = self._frozen_param1371
        addmm_216 = torch.ops.aten.addmm.default(arg770_1, view_585, permute_318);  arg770_1 = view_585 = permute_318 = None
        view_586 = torch.ops.aten.reshape.default(addmm_216, [1, 48, 128]);  addmm_216 = None
        add_269 = torch.ops.aten.add.Tensor(view_586, add_268);  view_586 = add_268 = None
        mul_133 = torch.ops.aten.mul.Tensor(add_269, arg771_1);  add_269 = arg771_1 = None
        add_270 = torch.ops.aten.add.Tensor(mul_133, arg772_1);  mul_133 = arg772_1 = None
        view_587 = torch.ops.aten.reshape.default(add_270, [48, 128])
        permute_319 = self._frozen_param1372
        addmm_217 = torch.ops.aten.addmm.default(arg774_1, view_587, permute_319);  arg774_1 = view_587 = permute_319 = None
        view_588 = torch.ops.aten.reshape.default(addmm_217, [1, 48, 512]);  addmm_217 = None
        relu_66 = torch.ops.aten.relu.default(view_588);  view_588 = None
        view_589 = torch.ops.aten.reshape.default(relu_66, [48, 512]);  relu_66 = None
        permute_320 = self._frozen_param1373
        addmm_218 = torch.ops.aten.addmm.default(arg776_1, view_589, permute_320);  arg776_1 = view_589 = permute_320 = None
        view_590 = torch.ops.aten.reshape.default(addmm_218, [1, 48, 128]);  addmm_218 = None
        add_271 = torch.ops.aten.add.Tensor(view_590, add_270);  view_590 = add_270 = None
        mul_134 = torch.ops.aten.mul.Tensor(add_271, arg777_1);  add_271 = arg777_1 = None
        add_272 = torch.ops.aten.add.Tensor(mul_134, arg778_1);  mul_134 = arg778_1 = None
        view_591 = torch.ops.aten.reshape.default(add_272, [48, 128])
        permute_321 = self._frozen_param1374
        addmm_219 = torch.ops.aten.addmm.default(arg780_1, view_591, permute_321);  arg780_1 = view_591 = permute_321 = None
        view_592 = torch.ops.aten.reshape.default(addmm_219, [1, 48, 512]);  addmm_219 = None
        relu_67 = torch.ops.aten.relu.default(view_592);  view_592 = None
        view_593 = torch.ops.aten.reshape.default(relu_67, [48, 512]);  relu_67 = None
        permute_322 = self._frozen_param1375
        addmm_220 = torch.ops.aten.addmm.default(arg782_1, view_593, permute_322);  arg782_1 = view_593 = permute_322 = None
        view_594 = torch.ops.aten.reshape.default(addmm_220, [1, 48, 128]);  addmm_220 = None
        add_273 = torch.ops.aten.add.Tensor(view_594, add_272);  view_594 = add_272 = None
        mul_135 = torch.ops.aten.mul.Tensor(add_273, arg783_1);  add_273 = arg783_1 = None
        add_274 = torch.ops.aten.add.Tensor(mul_135, arg784_1);  mul_135 = arg784_1 = None
        view_595 = torch.ops.aten.reshape.default(add_274, [48, 128]);  add_274 = None
        permute_323 = self._frozen_param1376
        addmm_221 = torch.ops.aten.addmm.default(arg786_1, view_595, permute_323);  arg786_1 = view_595 = permute_323 = None
        view_596 = torch.ops.aten.reshape.default(addmm_221, [1, 48, 512]);  addmm_221 = None
        add_275 = torch.ops.aten.add.Tensor(view_596, add_260);  view_596 = add_260 = None
        mul_136 = torch.ops.aten.mul.Tensor(add_275, arg787_1);  add_275 = arg787_1 = None
        add_276 = torch.ops.aten.add.Tensor(mul_136, arg788_1);  mul_136 = arg788_1 = None
        view_597 = torch.ops.aten.reshape.default(add_276, [48, 512])
        cat_default_19 = self._frozen_param1536
        cat_default_20 = self._frozen_param1537
        cat_default_18 = self._frozen_param1538
        addmm_default_6 = torch.ops.aten.addmm.default(cat_default_19, view_597, cat_default_18);  cat_default_19 = view_597 = cat_default_18 = None
        split_with_sizes_default_12 = torch.ops.aten.split_with_sizes.default(addmm_default_6, [128, 128, 128], 1);  addmm_default_6 = None
        getitem_128 = split_with_sizes_default_12[0]
        getitem_129 = split_with_sizes_default_12[1]
        view_598 = torch.ops.aten.reshape.default(getitem_129, [1, 48, 128]);  getitem_129 = None
        mul_137 = torch.ops.aten.mul.Tensor(view_598, arg791_1);  view_598 = arg791_1 = None
        add_277 = torch.ops.aten.add.Tensor(mul_137, arg792_1);  mul_137 = arg792_1 = None
        getitem_130 = split_with_sizes_default_12[2];  split_with_sizes_default_12 = None
        view_600 = torch.ops.aten.reshape.default(getitem_130, [1, 48, 128]);  getitem_130 = None
        mul_138 = torch.ops.aten.mul.Tensor(view_600, arg795_1);  view_600 = arg795_1 = None
        add_278 = torch.ops.aten.add.Tensor(mul_138, arg796_1);  mul_138 = arg796_1 = None
        view_601 = torch.ops.aten.reshape.default(add_278, [-1, 128]);  add_278 = None
        mm_default_6 = torch.ops.aten.mm.default(view_601, cat_default_20);  view_601 = cat_default_20 = None
        split_with_sizes_default_13 = torch.ops.aten.split_with_sizes.default(mm_default_6, [128, 128], 1);  mm_default_6 = None
        getitem_131 = split_with_sizes_default_13[0]
        add_280 = torch.ops.aten.add.Tensor(getitem_131, arg800_1);  getitem_131 = arg800_1 = None
        view_605 = torch.ops.aten.reshape.default(add_280, [1, 48, 128]);  add_280 = None
        view_606 = torch.ops.aten.reshape.default(view_605, [1, 48, -1, 32]);  view_605 = None
        permute_329 = torch.ops.aten.permute.default(view_606, [0, 2, 1, 3]);  view_606 = None
        getitem_132 = split_with_sizes_default_13[1];  split_with_sizes_default_13 = None
        add_279 = torch.ops.aten.add.Tensor(getitem_132, arg798_1);  getitem_132 = arg798_1 = None
        view_602 = torch.ops.aten.reshape.default(add_279, [1, 48, 128]);  add_279 = None
        view_603 = torch.ops.aten.reshape.default(view_602, [1, 48, -1, 32]);  view_602 = None
        permute_327 = torch.ops.aten.permute.default(view_603, [0, 2, 1, 3]);  view_603 = None
        view_608 = torch.ops.aten.reshape.default(getitem_128, [1, 48, 128]);  getitem_128 = None
        view_609 = torch.ops.aten.reshape.default(view_608, [1, 48, -1, 32]);  view_608 = None
        permute_331 = torch.ops.aten.permute.default(view_609, [0, 2, 1, 3]);  view_609 = None
        _scaled_dot_product_efficient_attention_17 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_327, permute_329, permute_331, expand_1, False, scale = 0.1767766952966369);  permute_327 = permute_329 = permute_331 = None
        getitem_68 = _scaled_dot_product_efficient_attention_17[0];  _scaled_dot_product_efficient_attention_17 = None
        permute_332 = torch.ops.aten.permute.default(getitem_68, [0, 2, 1, 3]);  getitem_68 = None
        view_611 = torch.ops.aten.reshape.default(permute_332, [1, 48, -1]);  permute_332 = None
        view_612 = torch.ops.aten.reshape.default(view_611, [48, 128]);  view_611 = None
        permute_333 = self._frozen_param1382
        addmm_225 = torch.ops.aten.addmm.default(arg804_1, view_612, permute_333);  arg804_1 = view_612 = permute_333 = None
        view_613 = torch.ops.aten.reshape.default(addmm_225, [1, 48, 128]);  addmm_225 = None
        add_281 = torch.ops.aten.add.Tensor(view_613, add_277);  view_613 = add_277 = None
        mul_139 = torch.ops.aten.mul.Tensor(add_281, arg805_1);  add_281 = arg805_1 = None
        add_282 = torch.ops.aten.add.Tensor(mul_139, arg806_1);  mul_139 = arg806_1 = None
        view_614 = torch.ops.aten.reshape.default(add_282, [48, 128])
        permute_334 = self._frozen_param1383
        addmm_226 = torch.ops.aten.addmm.default(arg808_1, view_614, permute_334);  arg808_1 = view_614 = permute_334 = None
        view_615 = torch.ops.aten.reshape.default(addmm_226, [1, 48, 512]);  addmm_226 = None
        relu_68 = torch.ops.aten.relu.default(view_615);  view_615 = None
        view_616 = torch.ops.aten.reshape.default(relu_68, [48, 512]);  relu_68 = None
        permute_335 = self._frozen_param1384
        addmm_227 = torch.ops.aten.addmm.default(arg810_1, view_616, permute_335);  arg810_1 = view_616 = permute_335 = None
        view_617 = torch.ops.aten.reshape.default(addmm_227, [1, 48, 128]);  addmm_227 = None
        add_283 = torch.ops.aten.add.Tensor(view_617, add_282);  view_617 = add_282 = None
        mul_140 = torch.ops.aten.mul.Tensor(add_283, arg811_1);  add_283 = arg811_1 = None
        add_284 = torch.ops.aten.add.Tensor(mul_140, arg812_1);  mul_140 = arg812_1 = None
        view_618 = torch.ops.aten.reshape.default(add_284, [48, 128])
        permute_336 = self._frozen_param1385
        addmm_228 = torch.ops.aten.addmm.default(arg814_1, view_618, permute_336);  arg814_1 = view_618 = permute_336 = None
        view_619 = torch.ops.aten.reshape.default(addmm_228, [1, 48, 512]);  addmm_228 = None
        relu_69 = torch.ops.aten.relu.default(view_619);  view_619 = None
        view_620 = torch.ops.aten.reshape.default(relu_69, [48, 512]);  relu_69 = None
        permute_337 = self._frozen_param1386
        addmm_229 = torch.ops.aten.addmm.default(arg816_1, view_620, permute_337);  arg816_1 = view_620 = permute_337 = None
        view_621 = torch.ops.aten.reshape.default(addmm_229, [1, 48, 128]);  addmm_229 = None
        add_285 = torch.ops.aten.add.Tensor(view_621, add_284);  view_621 = add_284 = None
        mul_141 = torch.ops.aten.mul.Tensor(add_285, arg817_1);  add_285 = arg817_1 = None
        add_286 = torch.ops.aten.add.Tensor(mul_141, arg818_1);  mul_141 = arg818_1 = None
        view_622 = torch.ops.aten.reshape.default(add_286, [48, 128])
        permute_338 = self._frozen_param1387
        addmm_230 = torch.ops.aten.addmm.default(arg820_1, view_622, permute_338);  arg820_1 = view_622 = permute_338 = None
        view_623 = torch.ops.aten.reshape.default(addmm_230, [1, 48, 512]);  addmm_230 = None
        relu_70 = torch.ops.aten.relu.default(view_623);  view_623 = None
        view_624 = torch.ops.aten.reshape.default(relu_70, [48, 512]);  relu_70 = None
        permute_339 = self._frozen_param1388
        addmm_231 = torch.ops.aten.addmm.default(arg822_1, view_624, permute_339);  arg822_1 = view_624 = permute_339 = None
        view_625 = torch.ops.aten.reshape.default(addmm_231, [1, 48, 128]);  addmm_231 = None
        add_287 = torch.ops.aten.add.Tensor(view_625, add_286);  view_625 = add_286 = None
        mul_142 = torch.ops.aten.mul.Tensor(add_287, arg823_1);  add_287 = arg823_1 = None
        add_288 = torch.ops.aten.add.Tensor(mul_142, arg824_1);  mul_142 = arg824_1 = None
        view_626 = torch.ops.aten.reshape.default(add_288, [48, 128])
        permute_340 = self._frozen_param1389
        addmm_232 = torch.ops.aten.addmm.default(arg826_1, view_626, permute_340);  arg826_1 = view_626 = permute_340 = None
        view_627 = torch.ops.aten.reshape.default(addmm_232, [1, 48, 512]);  addmm_232 = None
        relu_71 = torch.ops.aten.relu.default(view_627);  view_627 = None
        view_628 = torch.ops.aten.reshape.default(relu_71, [48, 512]);  relu_71 = None
        permute_341 = self._frozen_param1390
        addmm_233 = torch.ops.aten.addmm.default(arg828_1, view_628, permute_341);  arg828_1 = view_628 = permute_341 = None
        view_629 = torch.ops.aten.reshape.default(addmm_233, [1, 48, 128]);  addmm_233 = None
        add_289 = torch.ops.aten.add.Tensor(view_629, add_288);  view_629 = add_288 = None
        mul_143 = torch.ops.aten.mul.Tensor(add_289, arg829_1);  add_289 = arg829_1 = None
        add_290 = torch.ops.aten.add.Tensor(mul_143, arg830_1);  mul_143 = arg830_1 = None
        view_630 = torch.ops.aten.reshape.default(add_290, [48, 128]);  add_290 = None
        permute_342 = self._frozen_param1391
        addmm_234 = torch.ops.aten.addmm.default(arg832_1, view_630, permute_342);  arg832_1 = view_630 = permute_342 = None
        view_631 = torch.ops.aten.reshape.default(addmm_234, [1, 48, 512]);  addmm_234 = None
        add_291 = torch.ops.aten.add.Tensor(view_631, add_276);  view_631 = add_276 = None
        mul_144 = torch.ops.aten.mul.Tensor(add_291, arg833_1);  add_291 = arg833_1 = None
        add_292 = torch.ops.aten.add.Tensor(mul_144, arg834_1);  mul_144 = arg834_1 = None
        view_632 = torch.ops.aten.reshape.default(add_292, [48, 512])
        cat_default_16 = self._frozen_param1539
        cat_default_17 = self._frozen_param1540
        cat_default_15 = self._frozen_param1541
        addmm_default_5 = torch.ops.aten.addmm.default(cat_default_16, view_632, cat_default_15);  cat_default_16 = view_632 = cat_default_15 = None
        split_with_sizes_default_10 = torch.ops.aten.split_with_sizes.default(addmm_default_5, [128, 128, 128], 1);  addmm_default_5 = None
        getitem_123 = split_with_sizes_default_10[0]
        getitem_124 = split_with_sizes_default_10[1]
        view_633 = torch.ops.aten.reshape.default(getitem_124, [1, 48, 128]);  getitem_124 = None
        mul_145 = torch.ops.aten.mul.Tensor(view_633, arg837_1);  view_633 = arg837_1 = None
        add_293 = torch.ops.aten.add.Tensor(mul_145, arg838_1);  mul_145 = arg838_1 = None
        getitem_125 = split_with_sizes_default_10[2];  split_with_sizes_default_10 = None
        view_635 = torch.ops.aten.reshape.default(getitem_125, [1, 48, 128]);  getitem_125 = None
        mul_146 = torch.ops.aten.mul.Tensor(view_635, arg841_1);  view_635 = arg841_1 = None
        add_294 = torch.ops.aten.add.Tensor(mul_146, arg842_1);  mul_146 = arg842_1 = None
        view_636 = torch.ops.aten.reshape.default(add_294, [-1, 128]);  add_294 = None
        mm_default_5 = torch.ops.aten.mm.default(view_636, cat_default_17);  view_636 = cat_default_17 = None
        split_with_sizes_default_11 = torch.ops.aten.split_with_sizes.default(mm_default_5, [128, 128], 1);  mm_default_5 = None
        getitem_126 = split_with_sizes_default_11[0]
        add_296 = torch.ops.aten.add.Tensor(getitem_126, arg846_1);  getitem_126 = arg846_1 = None
        view_640 = torch.ops.aten.reshape.default(add_296, [1, 48, 128]);  add_296 = None
        view_641 = torch.ops.aten.reshape.default(view_640, [1, 48, -1, 32]);  view_640 = None
        permute_348 = torch.ops.aten.permute.default(view_641, [0, 2, 1, 3]);  view_641 = None
        getitem_127 = split_with_sizes_default_11[1];  split_with_sizes_default_11 = None
        add_295 = torch.ops.aten.add.Tensor(getitem_127, arg844_1);  getitem_127 = arg844_1 = None
        view_637 = torch.ops.aten.reshape.default(add_295, [1, 48, 128]);  add_295 = None
        view_638 = torch.ops.aten.reshape.default(view_637, [1, 48, -1, 32]);  view_637 = None
        permute_346 = torch.ops.aten.permute.default(view_638, [0, 2, 1, 3]);  view_638 = None
        view_643 = torch.ops.aten.reshape.default(getitem_123, [1, 48, 128]);  getitem_123 = None
        view_644 = torch.ops.aten.reshape.default(view_643, [1, 48, -1, 32]);  view_643 = None
        permute_350 = torch.ops.aten.permute.default(view_644, [0, 2, 1, 3]);  view_644 = None
        _scaled_dot_product_efficient_attention_18 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_346, permute_348, permute_350, expand_1, False, scale = 0.1767766952966369);  permute_346 = permute_348 = permute_350 = None
        getitem_72 = _scaled_dot_product_efficient_attention_18[0];  _scaled_dot_product_efficient_attention_18 = None
        permute_351 = torch.ops.aten.permute.default(getitem_72, [0, 2, 1, 3]);  getitem_72 = None
        view_646 = torch.ops.aten.reshape.default(permute_351, [1, 48, -1]);  permute_351 = None
        view_647 = torch.ops.aten.reshape.default(view_646, [48, 128]);  view_646 = None
        permute_352 = self._frozen_param1397
        addmm_238 = torch.ops.aten.addmm.default(arg850_1, view_647, permute_352);  arg850_1 = view_647 = permute_352 = None
        view_648 = torch.ops.aten.reshape.default(addmm_238, [1, 48, 128]);  addmm_238 = None
        add_297 = torch.ops.aten.add.Tensor(view_648, add_293);  view_648 = add_293 = None
        mul_147 = torch.ops.aten.mul.Tensor(add_297, arg851_1);  add_297 = arg851_1 = None
        add_298 = torch.ops.aten.add.Tensor(mul_147, arg852_1);  mul_147 = arg852_1 = None
        view_649 = torch.ops.aten.reshape.default(add_298, [48, 128])
        permute_353 = self._frozen_param1398
        addmm_239 = torch.ops.aten.addmm.default(arg854_1, view_649, permute_353);  arg854_1 = view_649 = permute_353 = None
        view_650 = torch.ops.aten.reshape.default(addmm_239, [1, 48, 512]);  addmm_239 = None
        relu_72 = torch.ops.aten.relu.default(view_650);  view_650 = None
        view_651 = torch.ops.aten.reshape.default(relu_72, [48, 512]);  relu_72 = None
        permute_354 = self._frozen_param1399
        addmm_240 = torch.ops.aten.addmm.default(arg856_1, view_651, permute_354);  arg856_1 = view_651 = permute_354 = None
        view_652 = torch.ops.aten.reshape.default(addmm_240, [1, 48, 128]);  addmm_240 = None
        add_299 = torch.ops.aten.add.Tensor(view_652, add_298);  view_652 = add_298 = None
        mul_148 = torch.ops.aten.mul.Tensor(add_299, arg857_1);  add_299 = arg857_1 = None
        add_300 = torch.ops.aten.add.Tensor(mul_148, arg858_1);  mul_148 = arg858_1 = None
        view_653 = torch.ops.aten.reshape.default(add_300, [48, 128])
        permute_355 = self._frozen_param1400
        addmm_241 = torch.ops.aten.addmm.default(arg860_1, view_653, permute_355);  arg860_1 = view_653 = permute_355 = None
        view_654 = torch.ops.aten.reshape.default(addmm_241, [1, 48, 512]);  addmm_241 = None
        relu_73 = torch.ops.aten.relu.default(view_654);  view_654 = None
        view_655 = torch.ops.aten.reshape.default(relu_73, [48, 512]);  relu_73 = None
        permute_356 = self._frozen_param1401
        addmm_242 = torch.ops.aten.addmm.default(arg862_1, view_655, permute_356);  arg862_1 = view_655 = permute_356 = None
        view_656 = torch.ops.aten.reshape.default(addmm_242, [1, 48, 128]);  addmm_242 = None
        add_301 = torch.ops.aten.add.Tensor(view_656, add_300);  view_656 = add_300 = None
        mul_149 = torch.ops.aten.mul.Tensor(add_301, arg863_1);  add_301 = arg863_1 = None
        add_302 = torch.ops.aten.add.Tensor(mul_149, arg864_1);  mul_149 = arg864_1 = None
        view_657 = torch.ops.aten.reshape.default(add_302, [48, 128])
        permute_357 = self._frozen_param1402
        addmm_243 = torch.ops.aten.addmm.default(arg866_1, view_657, permute_357);  arg866_1 = view_657 = permute_357 = None
        view_658 = torch.ops.aten.reshape.default(addmm_243, [1, 48, 512]);  addmm_243 = None
        relu_74 = torch.ops.aten.relu.default(view_658);  view_658 = None
        view_659 = torch.ops.aten.reshape.default(relu_74, [48, 512]);  relu_74 = None
        permute_358 = self._frozen_param1403
        addmm_244 = torch.ops.aten.addmm.default(arg868_1, view_659, permute_358);  arg868_1 = view_659 = permute_358 = None
        view_660 = torch.ops.aten.reshape.default(addmm_244, [1, 48, 128]);  addmm_244 = None
        add_303 = torch.ops.aten.add.Tensor(view_660, add_302);  view_660 = add_302 = None
        mul_150 = torch.ops.aten.mul.Tensor(add_303, arg869_1);  add_303 = arg869_1 = None
        add_304 = torch.ops.aten.add.Tensor(mul_150, arg870_1);  mul_150 = arg870_1 = None
        view_661 = torch.ops.aten.reshape.default(add_304, [48, 128])
        permute_359 = self._frozen_param1404
        addmm_245 = torch.ops.aten.addmm.default(arg872_1, view_661, permute_359);  arg872_1 = view_661 = permute_359 = None
        view_662 = torch.ops.aten.reshape.default(addmm_245, [1, 48, 512]);  addmm_245 = None
        relu_75 = torch.ops.aten.relu.default(view_662);  view_662 = None
        view_663 = torch.ops.aten.reshape.default(relu_75, [48, 512]);  relu_75 = None
        permute_360 = self._frozen_param1405
        addmm_246 = torch.ops.aten.addmm.default(arg874_1, view_663, permute_360);  arg874_1 = view_663 = permute_360 = None
        view_664 = torch.ops.aten.reshape.default(addmm_246, [1, 48, 128]);  addmm_246 = None
        add_305 = torch.ops.aten.add.Tensor(view_664, add_304);  view_664 = add_304 = None
        mul_151 = torch.ops.aten.mul.Tensor(add_305, arg875_1);  add_305 = arg875_1 = None
        add_306 = torch.ops.aten.add.Tensor(mul_151, arg876_1);  mul_151 = arg876_1 = None
        view_665 = torch.ops.aten.reshape.default(add_306, [48, 128]);  add_306 = None
        permute_361 = self._frozen_param1406
        addmm_247 = torch.ops.aten.addmm.default(arg878_1, view_665, permute_361);  arg878_1 = view_665 = permute_361 = None
        view_666 = torch.ops.aten.reshape.default(addmm_247, [1, 48, 512]);  addmm_247 = None
        add_307 = torch.ops.aten.add.Tensor(view_666, add_292);  view_666 = add_292 = None
        mul_152 = torch.ops.aten.mul.Tensor(add_307, arg879_1);  add_307 = arg879_1 = None
        add_308 = torch.ops.aten.add.Tensor(mul_152, arg880_1);  mul_152 = arg880_1 = None
        view_667 = torch.ops.aten.reshape.default(add_308, [48, 512])
        cat_default_13 = self._frozen_param1542
        cat_default_14 = self._frozen_param1543
        cat_default_12 = self._frozen_param1544
        addmm_default_4 = torch.ops.aten.addmm.default(cat_default_13, view_667, cat_default_12);  cat_default_13 = view_667 = cat_default_12 = None
        split_with_sizes_default_8 = torch.ops.aten.split_with_sizes.default(addmm_default_4, [128, 128, 128], 1);  addmm_default_4 = None
        getitem_118 = split_with_sizes_default_8[0]
        getitem_119 = split_with_sizes_default_8[1]
        view_668 = torch.ops.aten.reshape.default(getitem_119, [1, 48, 128]);  getitem_119 = None
        mul_153 = torch.ops.aten.mul.Tensor(view_668, arg883_1);  view_668 = arg883_1 = None
        add_309 = torch.ops.aten.add.Tensor(mul_153, arg884_1);  mul_153 = arg884_1 = None
        getitem_120 = split_with_sizes_default_8[2];  split_with_sizes_default_8 = None
        view_670 = torch.ops.aten.reshape.default(getitem_120, [1, 48, 128]);  getitem_120 = None
        mul_154 = torch.ops.aten.mul.Tensor(view_670, arg887_1);  view_670 = arg887_1 = None
        add_310 = torch.ops.aten.add.Tensor(mul_154, arg888_1);  mul_154 = arg888_1 = None
        view_671 = torch.ops.aten.reshape.default(add_310, [-1, 128]);  add_310 = None
        mm_default_4 = torch.ops.aten.mm.default(view_671, cat_default_14);  view_671 = cat_default_14 = None
        split_with_sizes_default_9 = torch.ops.aten.split_with_sizes.default(mm_default_4, [128, 128], 1);  mm_default_4 = None
        getitem_121 = split_with_sizes_default_9[0]
        add_312 = torch.ops.aten.add.Tensor(getitem_121, arg892_1);  getitem_121 = arg892_1 = None
        view_675 = torch.ops.aten.reshape.default(add_312, [1, 48, 128]);  add_312 = None
        view_676 = torch.ops.aten.reshape.default(view_675, [1, 48, -1, 32]);  view_675 = None
        permute_367 = torch.ops.aten.permute.default(view_676, [0, 2, 1, 3]);  view_676 = None
        getitem_122 = split_with_sizes_default_9[1];  split_with_sizes_default_9 = None
        add_311 = torch.ops.aten.add.Tensor(getitem_122, arg890_1);  getitem_122 = arg890_1 = None
        view_672 = torch.ops.aten.reshape.default(add_311, [1, 48, 128]);  add_311 = None
        view_673 = torch.ops.aten.reshape.default(view_672, [1, 48, -1, 32]);  view_672 = None
        permute_365 = torch.ops.aten.permute.default(view_673, [0, 2, 1, 3]);  view_673 = None
        view_678 = torch.ops.aten.reshape.default(getitem_118, [1, 48, 128]);  getitem_118 = None
        view_679 = torch.ops.aten.reshape.default(view_678, [1, 48, -1, 32]);  view_678 = None
        permute_369 = torch.ops.aten.permute.default(view_679, [0, 2, 1, 3]);  view_679 = None
        _scaled_dot_product_efficient_attention_19 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_365, permute_367, permute_369, expand_1, False, scale = 0.1767766952966369);  permute_365 = permute_367 = permute_369 = None
        getitem_76 = _scaled_dot_product_efficient_attention_19[0];  _scaled_dot_product_efficient_attention_19 = None
        permute_370 = torch.ops.aten.permute.default(getitem_76, [0, 2, 1, 3]);  getitem_76 = None
        view_681 = torch.ops.aten.reshape.default(permute_370, [1, 48, -1]);  permute_370 = None
        view_682 = torch.ops.aten.reshape.default(view_681, [48, 128]);  view_681 = None
        permute_371 = self._frozen_param1412
        addmm_251 = torch.ops.aten.addmm.default(arg896_1, view_682, permute_371);  arg896_1 = view_682 = permute_371 = None
        view_683 = torch.ops.aten.reshape.default(addmm_251, [1, 48, 128]);  addmm_251 = None
        add_313 = torch.ops.aten.add.Tensor(view_683, add_309);  view_683 = add_309 = None
        mul_155 = torch.ops.aten.mul.Tensor(add_313, arg897_1);  add_313 = arg897_1 = None
        add_314 = torch.ops.aten.add.Tensor(mul_155, arg898_1);  mul_155 = arg898_1 = None
        view_684 = torch.ops.aten.reshape.default(add_314, [48, 128])
        permute_372 = self._frozen_param1413
        addmm_252 = torch.ops.aten.addmm.default(arg900_1, view_684, permute_372);  arg900_1 = view_684 = permute_372 = None
        view_685 = torch.ops.aten.reshape.default(addmm_252, [1, 48, 512]);  addmm_252 = None
        relu_76 = torch.ops.aten.relu.default(view_685);  view_685 = None
        view_686 = torch.ops.aten.reshape.default(relu_76, [48, 512]);  relu_76 = None
        permute_373 = self._frozen_param1414
        addmm_253 = torch.ops.aten.addmm.default(arg902_1, view_686, permute_373);  arg902_1 = view_686 = permute_373 = None
        view_687 = torch.ops.aten.reshape.default(addmm_253, [1, 48, 128]);  addmm_253 = None
        add_315 = torch.ops.aten.add.Tensor(view_687, add_314);  view_687 = add_314 = None
        mul_156 = torch.ops.aten.mul.Tensor(add_315, arg903_1);  add_315 = arg903_1 = None
        add_316 = torch.ops.aten.add.Tensor(mul_156, arg904_1);  mul_156 = arg904_1 = None
        view_688 = torch.ops.aten.reshape.default(add_316, [48, 128])
        permute_374 = self._frozen_param1415
        addmm_254 = torch.ops.aten.addmm.default(arg906_1, view_688, permute_374);  arg906_1 = view_688 = permute_374 = None
        view_689 = torch.ops.aten.reshape.default(addmm_254, [1, 48, 512]);  addmm_254 = None
        relu_77 = torch.ops.aten.relu.default(view_689);  view_689 = None
        view_690 = torch.ops.aten.reshape.default(relu_77, [48, 512]);  relu_77 = None
        permute_375 = self._frozen_param1416
        addmm_255 = torch.ops.aten.addmm.default(arg908_1, view_690, permute_375);  arg908_1 = view_690 = permute_375 = None
        view_691 = torch.ops.aten.reshape.default(addmm_255, [1, 48, 128]);  addmm_255 = None
        add_317 = torch.ops.aten.add.Tensor(view_691, add_316);  view_691 = add_316 = None
        mul_157 = torch.ops.aten.mul.Tensor(add_317, arg909_1);  add_317 = arg909_1 = None
        add_318 = torch.ops.aten.add.Tensor(mul_157, arg910_1);  mul_157 = arg910_1 = None
        view_692 = torch.ops.aten.reshape.default(add_318, [48, 128])
        permute_376 = self._frozen_param1417
        addmm_256 = torch.ops.aten.addmm.default(arg912_1, view_692, permute_376);  arg912_1 = view_692 = permute_376 = None
        view_693 = torch.ops.aten.reshape.default(addmm_256, [1, 48, 512]);  addmm_256 = None
        relu_78 = torch.ops.aten.relu.default(view_693);  view_693 = None
        view_694 = torch.ops.aten.reshape.default(relu_78, [48, 512]);  relu_78 = None
        permute_377 = self._frozen_param1418
        addmm_257 = torch.ops.aten.addmm.default(arg914_1, view_694, permute_377);  arg914_1 = view_694 = permute_377 = None
        view_695 = torch.ops.aten.reshape.default(addmm_257, [1, 48, 128]);  addmm_257 = None
        add_319 = torch.ops.aten.add.Tensor(view_695, add_318);  view_695 = add_318 = None
        mul_158 = torch.ops.aten.mul.Tensor(add_319, arg915_1);  add_319 = arg915_1 = None
        add_320 = torch.ops.aten.add.Tensor(mul_158, arg916_1);  mul_158 = arg916_1 = None
        view_696 = torch.ops.aten.reshape.default(add_320, [48, 128])
        permute_378 = self._frozen_param1419
        addmm_258 = torch.ops.aten.addmm.default(arg918_1, view_696, permute_378);  arg918_1 = view_696 = permute_378 = None
        view_697 = torch.ops.aten.reshape.default(addmm_258, [1, 48, 512]);  addmm_258 = None
        relu_79 = torch.ops.aten.relu.default(view_697);  view_697 = None
        view_698 = torch.ops.aten.reshape.default(relu_79, [48, 512]);  relu_79 = None
        permute_379 = self._frozen_param1420
        addmm_259 = torch.ops.aten.addmm.default(arg920_1, view_698, permute_379);  arg920_1 = view_698 = permute_379 = None
        view_699 = torch.ops.aten.reshape.default(addmm_259, [1, 48, 128]);  addmm_259 = None
        add_321 = torch.ops.aten.add.Tensor(view_699, add_320);  view_699 = add_320 = None
        mul_159 = torch.ops.aten.mul.Tensor(add_321, arg921_1);  add_321 = arg921_1 = None
        add_322 = torch.ops.aten.add.Tensor(mul_159, arg922_1);  mul_159 = arg922_1 = None
        view_700 = torch.ops.aten.reshape.default(add_322, [48, 128]);  add_322 = None
        permute_380 = self._frozen_param1421
        addmm_260 = torch.ops.aten.addmm.default(arg924_1, view_700, permute_380);  arg924_1 = view_700 = permute_380 = None
        view_701 = torch.ops.aten.reshape.default(addmm_260, [1, 48, 512]);  addmm_260 = None
        add_323 = torch.ops.aten.add.Tensor(view_701, add_308);  view_701 = add_308 = None
        mul_160 = torch.ops.aten.mul.Tensor(add_323, arg925_1);  add_323 = arg925_1 = None
        add_324 = torch.ops.aten.add.Tensor(mul_160, arg926_1);  mul_160 = arg926_1 = None
        view_702 = torch.ops.aten.reshape.default(add_324, [48, 512])
        cat_default_10 = self._frozen_param1545
        cat_default_11 = self._frozen_param1546
        cat_default_9 = self._frozen_param1547
        addmm_default_3 = torch.ops.aten.addmm.default(cat_default_10, view_702, cat_default_9);  cat_default_10 = view_702 = cat_default_9 = None
        split_with_sizes_default_6 = torch.ops.aten.split_with_sizes.default(addmm_default_3, [128, 128, 128], 1);  addmm_default_3 = None
        getitem_113 = split_with_sizes_default_6[0]
        getitem_114 = split_with_sizes_default_6[1]
        view_703 = torch.ops.aten.reshape.default(getitem_114, [1, 48, 128]);  getitem_114 = None
        mul_161 = torch.ops.aten.mul.Tensor(view_703, arg929_1);  view_703 = arg929_1 = None
        add_325 = torch.ops.aten.add.Tensor(mul_161, arg930_1);  mul_161 = arg930_1 = None
        getitem_115 = split_with_sizes_default_6[2];  split_with_sizes_default_6 = None
        view_705 = torch.ops.aten.reshape.default(getitem_115, [1, 48, 128]);  getitem_115 = None
        mul_162 = torch.ops.aten.mul.Tensor(view_705, arg933_1);  view_705 = arg933_1 = None
        add_326 = torch.ops.aten.add.Tensor(mul_162, arg934_1);  mul_162 = arg934_1 = None
        view_706 = torch.ops.aten.reshape.default(add_326, [-1, 128]);  add_326 = None
        mm_default_3 = torch.ops.aten.mm.default(view_706, cat_default_11);  view_706 = cat_default_11 = None
        split_with_sizes_default_7 = torch.ops.aten.split_with_sizes.default(mm_default_3, [128, 128], 1);  mm_default_3 = None
        getitem_116 = split_with_sizes_default_7[0]
        add_328 = torch.ops.aten.add.Tensor(getitem_116, arg938_1);  getitem_116 = arg938_1 = None
        view_710 = torch.ops.aten.reshape.default(add_328, [1, 48, 128]);  add_328 = None
        view_711 = torch.ops.aten.reshape.default(view_710, [1, 48, -1, 32]);  view_710 = None
        permute_386 = torch.ops.aten.permute.default(view_711, [0, 2, 1, 3]);  view_711 = None
        getitem_117 = split_with_sizes_default_7[1];  split_with_sizes_default_7 = None
        add_327 = torch.ops.aten.add.Tensor(getitem_117, arg936_1);  getitem_117 = arg936_1 = None
        view_707 = torch.ops.aten.reshape.default(add_327, [1, 48, 128]);  add_327 = None
        view_708 = torch.ops.aten.reshape.default(view_707, [1, 48, -1, 32]);  view_707 = None
        permute_384 = torch.ops.aten.permute.default(view_708, [0, 2, 1, 3]);  view_708 = None
        view_713 = torch.ops.aten.reshape.default(getitem_113, [1, 48, 128]);  getitem_113 = None
        view_714 = torch.ops.aten.reshape.default(view_713, [1, 48, -1, 32]);  view_713 = None
        permute_388 = torch.ops.aten.permute.default(view_714, [0, 2, 1, 3]);  view_714 = None
        _scaled_dot_product_efficient_attention_20 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_384, permute_386, permute_388, expand_1, False, scale = 0.1767766952966369);  permute_384 = permute_386 = permute_388 = None
        getitem_80 = _scaled_dot_product_efficient_attention_20[0];  _scaled_dot_product_efficient_attention_20 = None
        permute_389 = torch.ops.aten.permute.default(getitem_80, [0, 2, 1, 3]);  getitem_80 = None
        view_716 = torch.ops.aten.reshape.default(permute_389, [1, 48, -1]);  permute_389 = None
        view_717 = torch.ops.aten.reshape.default(view_716, [48, 128]);  view_716 = None
        permute_390 = self._frozen_param1427
        addmm_264 = torch.ops.aten.addmm.default(arg942_1, view_717, permute_390);  arg942_1 = view_717 = permute_390 = None
        view_718 = torch.ops.aten.reshape.default(addmm_264, [1, 48, 128]);  addmm_264 = None
        add_329 = torch.ops.aten.add.Tensor(view_718, add_325);  view_718 = add_325 = None
        mul_163 = torch.ops.aten.mul.Tensor(add_329, arg943_1);  add_329 = arg943_1 = None
        add_330 = torch.ops.aten.add.Tensor(mul_163, arg944_1);  mul_163 = arg944_1 = None
        view_719 = torch.ops.aten.reshape.default(add_330, [48, 128])
        permute_391 = self._frozen_param1428
        addmm_265 = torch.ops.aten.addmm.default(arg946_1, view_719, permute_391);  arg946_1 = view_719 = permute_391 = None
        view_720 = torch.ops.aten.reshape.default(addmm_265, [1, 48, 512]);  addmm_265 = None
        relu_80 = torch.ops.aten.relu.default(view_720);  view_720 = None
        view_721 = torch.ops.aten.reshape.default(relu_80, [48, 512]);  relu_80 = None
        permute_392 = self._frozen_param1429
        addmm_266 = torch.ops.aten.addmm.default(arg948_1, view_721, permute_392);  arg948_1 = view_721 = permute_392 = None
        view_722 = torch.ops.aten.reshape.default(addmm_266, [1, 48, 128]);  addmm_266 = None
        add_331 = torch.ops.aten.add.Tensor(view_722, add_330);  view_722 = add_330 = None
        mul_164 = torch.ops.aten.mul.Tensor(add_331, arg949_1);  add_331 = arg949_1 = None
        add_332 = torch.ops.aten.add.Tensor(mul_164, arg950_1);  mul_164 = arg950_1 = None
        view_723 = torch.ops.aten.reshape.default(add_332, [48, 128])
        permute_393 = self._frozen_param1430
        addmm_267 = torch.ops.aten.addmm.default(arg952_1, view_723, permute_393);  arg952_1 = view_723 = permute_393 = None
        view_724 = torch.ops.aten.reshape.default(addmm_267, [1, 48, 512]);  addmm_267 = None
        relu_81 = torch.ops.aten.relu.default(view_724);  view_724 = None
        view_725 = torch.ops.aten.reshape.default(relu_81, [48, 512]);  relu_81 = None
        permute_394 = self._frozen_param1431
        addmm_268 = torch.ops.aten.addmm.default(arg954_1, view_725, permute_394);  arg954_1 = view_725 = permute_394 = None
        view_726 = torch.ops.aten.reshape.default(addmm_268, [1, 48, 128]);  addmm_268 = None
        add_333 = torch.ops.aten.add.Tensor(view_726, add_332);  view_726 = add_332 = None
        mul_165 = torch.ops.aten.mul.Tensor(add_333, arg955_1);  add_333 = arg955_1 = None
        add_334 = torch.ops.aten.add.Tensor(mul_165, arg956_1);  mul_165 = arg956_1 = None
        view_727 = torch.ops.aten.reshape.default(add_334, [48, 128])
        permute_395 = self._frozen_param1432
        addmm_269 = torch.ops.aten.addmm.default(arg958_1, view_727, permute_395);  arg958_1 = view_727 = permute_395 = None
        view_728 = torch.ops.aten.reshape.default(addmm_269, [1, 48, 512]);  addmm_269 = None
        relu_82 = torch.ops.aten.relu.default(view_728);  view_728 = None
        view_729 = torch.ops.aten.reshape.default(relu_82, [48, 512]);  relu_82 = None
        permute_396 = self._frozen_param1433
        addmm_270 = torch.ops.aten.addmm.default(arg960_1, view_729, permute_396);  arg960_1 = view_729 = permute_396 = None
        view_730 = torch.ops.aten.reshape.default(addmm_270, [1, 48, 128]);  addmm_270 = None
        add_335 = torch.ops.aten.add.Tensor(view_730, add_334);  view_730 = add_334 = None
        mul_166 = torch.ops.aten.mul.Tensor(add_335, arg961_1);  add_335 = arg961_1 = None
        add_336 = torch.ops.aten.add.Tensor(mul_166, arg962_1);  mul_166 = arg962_1 = None
        view_731 = torch.ops.aten.reshape.default(add_336, [48, 128])
        permute_397 = self._frozen_param1434
        addmm_271 = torch.ops.aten.addmm.default(arg964_1, view_731, permute_397);  arg964_1 = view_731 = permute_397 = None
        view_732 = torch.ops.aten.reshape.default(addmm_271, [1, 48, 512]);  addmm_271 = None
        relu_83 = torch.ops.aten.relu.default(view_732);  view_732 = None
        view_733 = torch.ops.aten.reshape.default(relu_83, [48, 512]);  relu_83 = None
        permute_398 = self._frozen_param1435
        addmm_272 = torch.ops.aten.addmm.default(arg966_1, view_733, permute_398);  arg966_1 = view_733 = permute_398 = None
        view_734 = torch.ops.aten.reshape.default(addmm_272, [1, 48, 128]);  addmm_272 = None
        add_337 = torch.ops.aten.add.Tensor(view_734, add_336);  view_734 = add_336 = None
        mul_167 = torch.ops.aten.mul.Tensor(add_337, arg967_1);  add_337 = arg967_1 = None
        add_338 = torch.ops.aten.add.Tensor(mul_167, arg968_1);  mul_167 = arg968_1 = None
        view_735 = torch.ops.aten.reshape.default(add_338, [48, 128]);  add_338 = None
        permute_399 = self._frozen_param1436
        addmm_273 = torch.ops.aten.addmm.default(arg970_1, view_735, permute_399);  arg970_1 = view_735 = permute_399 = None
        view_736 = torch.ops.aten.reshape.default(addmm_273, [1, 48, 512]);  addmm_273 = None
        add_339 = torch.ops.aten.add.Tensor(view_736, add_324);  view_736 = add_324 = None
        mul_168 = torch.ops.aten.mul.Tensor(add_339, arg971_1);  add_339 = arg971_1 = None
        add_340 = torch.ops.aten.add.Tensor(mul_168, arg972_1);  mul_168 = arg972_1 = None
        view_737 = torch.ops.aten.reshape.default(add_340, [48, 512])
        cat_default_7 = self._frozen_param1548
        cat_default_8 = self._frozen_param1549
        cat_default_6 = self._frozen_param1550
        addmm_default_2 = torch.ops.aten.addmm.default(cat_default_7, view_737, cat_default_6);  cat_default_7 = view_737 = cat_default_6 = None
        split_with_sizes_default_4 = torch.ops.aten.split_with_sizes.default(addmm_default_2, [128, 128, 128], 1);  addmm_default_2 = None
        getitem_108 = split_with_sizes_default_4[0]
        getitem_109 = split_with_sizes_default_4[1]
        view_738 = torch.ops.aten.reshape.default(getitem_109, [1, 48, 128]);  getitem_109 = None
        mul_169 = torch.ops.aten.mul.Tensor(view_738, arg975_1);  view_738 = arg975_1 = None
        add_341 = torch.ops.aten.add.Tensor(mul_169, arg976_1);  mul_169 = arg976_1 = None
        getitem_110 = split_with_sizes_default_4[2];  split_with_sizes_default_4 = None
        view_740 = torch.ops.aten.reshape.default(getitem_110, [1, 48, 128]);  getitem_110 = None
        mul_170 = torch.ops.aten.mul.Tensor(view_740, arg979_1);  view_740 = arg979_1 = None
        add_342 = torch.ops.aten.add.Tensor(mul_170, arg980_1);  mul_170 = arg980_1 = None
        view_741 = torch.ops.aten.reshape.default(add_342, [-1, 128]);  add_342 = None
        mm_default_2 = torch.ops.aten.mm.default(view_741, cat_default_8);  view_741 = cat_default_8 = None
        split_with_sizes_default_5 = torch.ops.aten.split_with_sizes.default(mm_default_2, [128, 128], 1);  mm_default_2 = None
        getitem_111 = split_with_sizes_default_5[0]
        add_344 = torch.ops.aten.add.Tensor(getitem_111, arg984_1);  getitem_111 = arg984_1 = None
        view_745 = torch.ops.aten.reshape.default(add_344, [1, 48, 128]);  add_344 = None
        view_746 = torch.ops.aten.reshape.default(view_745, [1, 48, -1, 32]);  view_745 = None
        permute_405 = torch.ops.aten.permute.default(view_746, [0, 2, 1, 3]);  view_746 = None
        getitem_112 = split_with_sizes_default_5[1];  split_with_sizes_default_5 = None
        add_343 = torch.ops.aten.add.Tensor(getitem_112, arg982_1);  getitem_112 = arg982_1 = None
        view_742 = torch.ops.aten.reshape.default(add_343, [1, 48, 128]);  add_343 = None
        view_743 = torch.ops.aten.reshape.default(view_742, [1, 48, -1, 32]);  view_742 = None
        permute_403 = torch.ops.aten.permute.default(view_743, [0, 2, 1, 3]);  view_743 = None
        view_748 = torch.ops.aten.reshape.default(getitem_108, [1, 48, 128]);  getitem_108 = None
        view_749 = torch.ops.aten.reshape.default(view_748, [1, 48, -1, 32]);  view_748 = None
        permute_407 = torch.ops.aten.permute.default(view_749, [0, 2, 1, 3]);  view_749 = None
        _scaled_dot_product_efficient_attention_21 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_403, permute_405, permute_407, expand_1, False, scale = 0.1767766952966369);  permute_403 = permute_405 = permute_407 = None
        getitem_84 = _scaled_dot_product_efficient_attention_21[0];  _scaled_dot_product_efficient_attention_21 = None
        permute_408 = torch.ops.aten.permute.default(getitem_84, [0, 2, 1, 3]);  getitem_84 = None
        view_751 = torch.ops.aten.reshape.default(permute_408, [1, 48, -1]);  permute_408 = None
        view_752 = torch.ops.aten.reshape.default(view_751, [48, 128]);  view_751 = None
        permute_409 = self._frozen_param1442
        addmm_277 = torch.ops.aten.addmm.default(arg988_1, view_752, permute_409);  arg988_1 = view_752 = permute_409 = None
        view_753 = torch.ops.aten.reshape.default(addmm_277, [1, 48, 128]);  addmm_277 = None
        add_345 = torch.ops.aten.add.Tensor(view_753, add_341);  view_753 = add_341 = None
        mul_171 = torch.ops.aten.mul.Tensor(add_345, arg989_1);  add_345 = arg989_1 = None
        add_346 = torch.ops.aten.add.Tensor(mul_171, arg990_1);  mul_171 = arg990_1 = None
        view_754 = torch.ops.aten.reshape.default(add_346, [48, 128])
        permute_410 = self._frozen_param1443
        addmm_278 = torch.ops.aten.addmm.default(arg992_1, view_754, permute_410);  arg992_1 = view_754 = permute_410 = None
        view_755 = torch.ops.aten.reshape.default(addmm_278, [1, 48, 512]);  addmm_278 = None
        relu_84 = torch.ops.aten.relu.default(view_755);  view_755 = None
        view_756 = torch.ops.aten.reshape.default(relu_84, [48, 512]);  relu_84 = None
        permute_411 = self._frozen_param1444
        addmm_279 = torch.ops.aten.addmm.default(arg994_1, view_756, permute_411);  arg994_1 = view_756 = permute_411 = None
        view_757 = torch.ops.aten.reshape.default(addmm_279, [1, 48, 128]);  addmm_279 = None
        add_347 = torch.ops.aten.add.Tensor(view_757, add_346);  view_757 = add_346 = None
        mul_172 = torch.ops.aten.mul.Tensor(add_347, arg995_1);  add_347 = arg995_1 = None
        add_348 = torch.ops.aten.add.Tensor(mul_172, arg996_1);  mul_172 = arg996_1 = None
        view_758 = torch.ops.aten.reshape.default(add_348, [48, 128])
        permute_412 = self._frozen_param1445
        addmm_280 = torch.ops.aten.addmm.default(arg998_1, view_758, permute_412);  arg998_1 = view_758 = permute_412 = None
        view_759 = torch.ops.aten.reshape.default(addmm_280, [1, 48, 512]);  addmm_280 = None
        relu_85 = torch.ops.aten.relu.default(view_759);  view_759 = None
        view_760 = torch.ops.aten.reshape.default(relu_85, [48, 512]);  relu_85 = None
        permute_413 = self._frozen_param1446
        addmm_281 = torch.ops.aten.addmm.default(arg1000_1, view_760, permute_413);  arg1000_1 = view_760 = permute_413 = None
        view_761 = torch.ops.aten.reshape.default(addmm_281, [1, 48, 128]);  addmm_281 = None
        add_349 = torch.ops.aten.add.Tensor(view_761, add_348);  view_761 = add_348 = None
        mul_173 = torch.ops.aten.mul.Tensor(add_349, arg1001_1);  add_349 = arg1001_1 = None
        add_350 = torch.ops.aten.add.Tensor(mul_173, arg1002_1);  mul_173 = arg1002_1 = None
        view_762 = torch.ops.aten.reshape.default(add_350, [48, 128])
        permute_414 = self._frozen_param1447
        addmm_282 = torch.ops.aten.addmm.default(arg1004_1, view_762, permute_414);  arg1004_1 = view_762 = permute_414 = None
        view_763 = torch.ops.aten.reshape.default(addmm_282, [1, 48, 512]);  addmm_282 = None
        relu_86 = torch.ops.aten.relu.default(view_763);  view_763 = None
        view_764 = torch.ops.aten.reshape.default(relu_86, [48, 512]);  relu_86 = None
        permute_415 = self._frozen_param1448
        addmm_283 = torch.ops.aten.addmm.default(arg1006_1, view_764, permute_415);  arg1006_1 = view_764 = permute_415 = None
        view_765 = torch.ops.aten.reshape.default(addmm_283, [1, 48, 128]);  addmm_283 = None
        add_351 = torch.ops.aten.add.Tensor(view_765, add_350);  view_765 = add_350 = None
        mul_174 = torch.ops.aten.mul.Tensor(add_351, arg1007_1);  add_351 = arg1007_1 = None
        add_352 = torch.ops.aten.add.Tensor(mul_174, arg1008_1);  mul_174 = arg1008_1 = None
        view_766 = torch.ops.aten.reshape.default(add_352, [48, 128])
        permute_416 = self._frozen_param1449
        addmm_284 = torch.ops.aten.addmm.default(arg1010_1, view_766, permute_416);  arg1010_1 = view_766 = permute_416 = None
        view_767 = torch.ops.aten.reshape.default(addmm_284, [1, 48, 512]);  addmm_284 = None
        relu_87 = torch.ops.aten.relu.default(view_767);  view_767 = None
        view_768 = torch.ops.aten.reshape.default(relu_87, [48, 512]);  relu_87 = None
        permute_417 = self._frozen_param1450
        addmm_285 = torch.ops.aten.addmm.default(arg1012_1, view_768, permute_417);  arg1012_1 = view_768 = permute_417 = None
        view_769 = torch.ops.aten.reshape.default(addmm_285, [1, 48, 128]);  addmm_285 = None
        add_353 = torch.ops.aten.add.Tensor(view_769, add_352);  view_769 = add_352 = None
        mul_175 = torch.ops.aten.mul.Tensor(add_353, arg1013_1);  add_353 = arg1013_1 = None
        add_354 = torch.ops.aten.add.Tensor(mul_175, arg1014_1);  mul_175 = arg1014_1 = None
        view_770 = torch.ops.aten.reshape.default(add_354, [48, 128]);  add_354 = None
        permute_418 = self._frozen_param1451
        addmm_286 = torch.ops.aten.addmm.default(arg1016_1, view_770, permute_418);  arg1016_1 = view_770 = permute_418 = None
        view_771 = torch.ops.aten.reshape.default(addmm_286, [1, 48, 512]);  addmm_286 = None
        add_355 = torch.ops.aten.add.Tensor(view_771, add_340);  view_771 = add_340 = None
        mul_176 = torch.ops.aten.mul.Tensor(add_355, arg1017_1);  add_355 = arg1017_1 = None
        add_356 = torch.ops.aten.add.Tensor(mul_176, arg1018_1);  mul_176 = arg1018_1 = None
        view_772 = torch.ops.aten.reshape.default(add_356, [48, 512])
        cat_default_4 = self._frozen_param1551
        cat_default_5 = self._frozen_param1552
        cat_default_3 = self._frozen_param1553
        addmm_default_1 = torch.ops.aten.addmm.default(cat_default_4, view_772, cat_default_3);  cat_default_4 = view_772 = cat_default_3 = None
        split_with_sizes_default_2 = torch.ops.aten.split_with_sizes.default(addmm_default_1, [128, 128, 128], 1);  addmm_default_1 = None
        getitem_103 = split_with_sizes_default_2[0]
        getitem_104 = split_with_sizes_default_2[1]
        view_773 = torch.ops.aten.reshape.default(getitem_104, [1, 48, 128]);  getitem_104 = None
        mul_177 = torch.ops.aten.mul.Tensor(view_773, arg1021_1);  view_773 = arg1021_1 = None
        add_357 = torch.ops.aten.add.Tensor(mul_177, arg1022_1);  mul_177 = arg1022_1 = None
        getitem_105 = split_with_sizes_default_2[2];  split_with_sizes_default_2 = None
        view_775 = torch.ops.aten.reshape.default(getitem_105, [1, 48, 128]);  getitem_105 = None
        mul_178 = torch.ops.aten.mul.Tensor(view_775, arg1025_1);  view_775 = arg1025_1 = None
        add_358 = torch.ops.aten.add.Tensor(mul_178, arg1026_1);  mul_178 = arg1026_1 = None
        view_776 = torch.ops.aten.reshape.default(add_358, [-1, 128]);  add_358 = None
        mm_default_1 = torch.ops.aten.mm.default(view_776, cat_default_5);  view_776 = cat_default_5 = None
        split_with_sizes_default_3 = torch.ops.aten.split_with_sizes.default(mm_default_1, [128, 128], 1);  mm_default_1 = None
        getitem_106 = split_with_sizes_default_3[0]
        add_360 = torch.ops.aten.add.Tensor(getitem_106, arg1030_1);  getitem_106 = arg1030_1 = None
        view_780 = torch.ops.aten.reshape.default(add_360, [1, 48, 128]);  add_360 = None
        view_781 = torch.ops.aten.reshape.default(view_780, [1, 48, -1, 32]);  view_780 = None
        permute_424 = torch.ops.aten.permute.default(view_781, [0, 2, 1, 3]);  view_781 = None
        getitem_107 = split_with_sizes_default_3[1];  split_with_sizes_default_3 = None
        add_359 = torch.ops.aten.add.Tensor(getitem_107, arg1028_1);  getitem_107 = arg1028_1 = None
        view_777 = torch.ops.aten.reshape.default(add_359, [1, 48, 128]);  add_359 = None
        view_778 = torch.ops.aten.reshape.default(view_777, [1, 48, -1, 32]);  view_777 = None
        permute_422 = torch.ops.aten.permute.default(view_778, [0, 2, 1, 3]);  view_778 = None
        view_783 = torch.ops.aten.reshape.default(getitem_103, [1, 48, 128]);  getitem_103 = None
        view_784 = torch.ops.aten.reshape.default(view_783, [1, 48, -1, 32]);  view_783 = None
        permute_426 = torch.ops.aten.permute.default(view_784, [0, 2, 1, 3]);  view_784 = None
        _scaled_dot_product_efficient_attention_22 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_422, permute_424, permute_426, expand_1, False, scale = 0.1767766952966369);  permute_422 = permute_424 = permute_426 = None
        getitem_88 = _scaled_dot_product_efficient_attention_22[0];  _scaled_dot_product_efficient_attention_22 = None
        permute_427 = torch.ops.aten.permute.default(getitem_88, [0, 2, 1, 3]);  getitem_88 = None
        view_786 = torch.ops.aten.reshape.default(permute_427, [1, 48, -1]);  permute_427 = None
        view_787 = torch.ops.aten.reshape.default(view_786, [48, 128]);  view_786 = None
        permute_428 = self._frozen_param1457
        addmm_290 = torch.ops.aten.addmm.default(arg1034_1, view_787, permute_428);  arg1034_1 = view_787 = permute_428 = None
        view_788 = torch.ops.aten.reshape.default(addmm_290, [1, 48, 128]);  addmm_290 = None
        add_361 = torch.ops.aten.add.Tensor(view_788, add_357);  view_788 = add_357 = None
        mul_179 = torch.ops.aten.mul.Tensor(add_361, arg1035_1);  add_361 = arg1035_1 = None
        add_362 = torch.ops.aten.add.Tensor(mul_179, arg1036_1);  mul_179 = arg1036_1 = None
        view_789 = torch.ops.aten.reshape.default(add_362, [48, 128])
        permute_429 = self._frozen_param1458
        addmm_291 = torch.ops.aten.addmm.default(arg1038_1, view_789, permute_429);  arg1038_1 = view_789 = permute_429 = None
        view_790 = torch.ops.aten.reshape.default(addmm_291, [1, 48, 512]);  addmm_291 = None
        relu_88 = torch.ops.aten.relu.default(view_790);  view_790 = None
        view_791 = torch.ops.aten.reshape.default(relu_88, [48, 512]);  relu_88 = None
        permute_430 = self._frozen_param1459
        addmm_292 = torch.ops.aten.addmm.default(arg1040_1, view_791, permute_430);  arg1040_1 = view_791 = permute_430 = None
        view_792 = torch.ops.aten.reshape.default(addmm_292, [1, 48, 128]);  addmm_292 = None
        add_363 = torch.ops.aten.add.Tensor(view_792, add_362);  view_792 = add_362 = None
        mul_180 = torch.ops.aten.mul.Tensor(add_363, arg1041_1);  add_363 = arg1041_1 = None
        add_364 = torch.ops.aten.add.Tensor(mul_180, arg1042_1);  mul_180 = arg1042_1 = None
        view_793 = torch.ops.aten.reshape.default(add_364, [48, 128])
        permute_431 = self._frozen_param1460
        addmm_293 = torch.ops.aten.addmm.default(arg1044_1, view_793, permute_431);  arg1044_1 = view_793 = permute_431 = None
        view_794 = torch.ops.aten.reshape.default(addmm_293, [1, 48, 512]);  addmm_293 = None
        relu_89 = torch.ops.aten.relu.default(view_794);  view_794 = None
        view_795 = torch.ops.aten.reshape.default(relu_89, [48, 512]);  relu_89 = None
        permute_432 = self._frozen_param1461
        addmm_294 = torch.ops.aten.addmm.default(arg1046_1, view_795, permute_432);  arg1046_1 = view_795 = permute_432 = None
        view_796 = torch.ops.aten.reshape.default(addmm_294, [1, 48, 128]);  addmm_294 = None
        add_365 = torch.ops.aten.add.Tensor(view_796, add_364);  view_796 = add_364 = None
        mul_181 = torch.ops.aten.mul.Tensor(add_365, arg1047_1);  add_365 = arg1047_1 = None
        add_366 = torch.ops.aten.add.Tensor(mul_181, arg1048_1);  mul_181 = arg1048_1 = None
        view_797 = torch.ops.aten.reshape.default(add_366, [48, 128])
        permute_433 = self._frozen_param1462
        addmm_295 = torch.ops.aten.addmm.default(arg1050_1, view_797, permute_433);  arg1050_1 = view_797 = permute_433 = None
        view_798 = torch.ops.aten.reshape.default(addmm_295, [1, 48, 512]);  addmm_295 = None
        relu_90 = torch.ops.aten.relu.default(view_798);  view_798 = None
        view_799 = torch.ops.aten.reshape.default(relu_90, [48, 512]);  relu_90 = None
        permute_434 = self._frozen_param1463
        addmm_296 = torch.ops.aten.addmm.default(arg1052_1, view_799, permute_434);  arg1052_1 = view_799 = permute_434 = None
        view_800 = torch.ops.aten.reshape.default(addmm_296, [1, 48, 128]);  addmm_296 = None
        add_367 = torch.ops.aten.add.Tensor(view_800, add_366);  view_800 = add_366 = None
        mul_182 = torch.ops.aten.mul.Tensor(add_367, arg1053_1);  add_367 = arg1053_1 = None
        add_368 = torch.ops.aten.add.Tensor(mul_182, arg1054_1);  mul_182 = arg1054_1 = None
        view_801 = torch.ops.aten.reshape.default(add_368, [48, 128])
        permute_435 = self._frozen_param1464
        addmm_297 = torch.ops.aten.addmm.default(arg1056_1, view_801, permute_435);  arg1056_1 = view_801 = permute_435 = None
        view_802 = torch.ops.aten.reshape.default(addmm_297, [1, 48, 512]);  addmm_297 = None
        relu_91 = torch.ops.aten.relu.default(view_802);  view_802 = None
        view_803 = torch.ops.aten.reshape.default(relu_91, [48, 512]);  relu_91 = None
        permute_436 = self._frozen_param1465
        addmm_298 = torch.ops.aten.addmm.default(arg1058_1, view_803, permute_436);  arg1058_1 = view_803 = permute_436 = None
        view_804 = torch.ops.aten.reshape.default(addmm_298, [1, 48, 128]);  addmm_298 = None
        add_369 = torch.ops.aten.add.Tensor(view_804, add_368);  view_804 = add_368 = None
        mul_183 = torch.ops.aten.mul.Tensor(add_369, arg1059_1);  add_369 = arg1059_1 = None
        add_370 = torch.ops.aten.add.Tensor(mul_183, arg1060_1);  mul_183 = arg1060_1 = None
        view_805 = torch.ops.aten.reshape.default(add_370, [48, 128]);  add_370 = None
        permute_437 = self._frozen_param1466
        addmm_299 = torch.ops.aten.addmm.default(arg1062_1, view_805, permute_437);  arg1062_1 = view_805 = permute_437 = None
        view_806 = torch.ops.aten.reshape.default(addmm_299, [1, 48, 512]);  addmm_299 = None
        add_371 = torch.ops.aten.add.Tensor(view_806, add_356);  view_806 = add_356 = None
        mul_184 = torch.ops.aten.mul.Tensor(add_371, arg1063_1);  add_371 = arg1063_1 = None
        add_372 = torch.ops.aten.add.Tensor(mul_184, arg1064_1);  mul_184 = arg1064_1 = None
        view_807 = torch.ops.aten.reshape.default(add_372, [48, 512])
        cat_default_1 = self._frozen_param1554
        cat_default_2 = self._frozen_param1555
        cat_default = self._frozen_param1556
        addmm_default = torch.ops.aten.addmm.default(cat_default_1, view_807, cat_default);  cat_default_1 = view_807 = cat_default = None
        split_with_sizes_default = torch.ops.aten.split_with_sizes.default(addmm_default, [128, 128, 128], 1);  addmm_default = None
        getitem_98 = split_with_sizes_default[0]
        getitem_99 = split_with_sizes_default[1]
        view_808 = torch.ops.aten.reshape.default(getitem_99, [1, 48, 128]);  getitem_99 = None
        mul_185 = torch.ops.aten.mul.Tensor(view_808, arg1067_1);  view_808 = arg1067_1 = None
        add_373 = torch.ops.aten.add.Tensor(mul_185, arg1068_1);  mul_185 = arg1068_1 = None
        getitem_100 = split_with_sizes_default[2];  split_with_sizes_default = None
        view_810 = torch.ops.aten.reshape.default(getitem_100, [1, 48, 128]);  getitem_100 = None
        mul_186 = torch.ops.aten.mul.Tensor(view_810, arg1071_1);  view_810 = arg1071_1 = None
        add_374 = torch.ops.aten.add.Tensor(mul_186, arg1072_1);  mul_186 = arg1072_1 = None
        view_811 = torch.ops.aten.reshape.default(add_374, [-1, 128]);  add_374 = None
        mm_default = torch.ops.aten.mm.default(view_811, cat_default_2);  view_811 = cat_default_2 = None
        split_with_sizes_default_1 = torch.ops.aten.split_with_sizes.default(mm_default, [128, 128], 1);  mm_default = None
        getitem_101 = split_with_sizes_default_1[0]
        add_376 = torch.ops.aten.add.Tensor(getitem_101, arg1076_1);  getitem_101 = arg1076_1 = None
        view_815 = torch.ops.aten.reshape.default(add_376, [1, 48, 128]);  add_376 = None
        view_816 = torch.ops.aten.reshape.default(view_815, [1, 48, -1, 32]);  view_815 = None
        permute_443 = torch.ops.aten.permute.default(view_816, [0, 2, 1, 3]);  view_816 = None
        getitem_102 = split_with_sizes_default_1[1];  split_with_sizes_default_1 = None
        add_375 = torch.ops.aten.add.Tensor(getitem_102, arg1074_1);  getitem_102 = arg1074_1 = None
        view_812 = torch.ops.aten.reshape.default(add_375, [1, 48, 128]);  add_375 = None
        view_813 = torch.ops.aten.reshape.default(view_812, [1, 48, -1, 32]);  view_812 = None
        permute_441 = torch.ops.aten.permute.default(view_813, [0, 2, 1, 3]);  view_813 = None
        view_818 = torch.ops.aten.reshape.default(getitem_98, [1, 48, 128]);  getitem_98 = None
        view_819 = torch.ops.aten.reshape.default(view_818, [1, 48, -1, 32]);  view_818 = None
        permute_445 = torch.ops.aten.permute.default(view_819, [0, 2, 1, 3]);  view_819 = None
        _scaled_dot_product_efficient_attention_23 = torch.ops.aten._scaled_dot_product_efficient_attention.default(permute_441, permute_443, permute_445, expand_1, False, scale = 0.1767766952966369);  permute_441 = permute_443 = permute_445 = expand_1 = None
        getitem_92 = _scaled_dot_product_efficient_attention_23[0];  _scaled_dot_product_efficient_attention_23 = None
        permute_446 = torch.ops.aten.permute.default(getitem_92, [0, 2, 1, 3]);  getitem_92 = None
        view_821 = torch.ops.aten.reshape.default(permute_446, [1, 48, -1]);  permute_446 = None
        view_822 = torch.ops.aten.reshape.default(view_821, [48, 128]);  view_821 = None
        permute_447 = self._frozen_param1472
        addmm_303 = torch.ops.aten.addmm.default(arg1080_1, view_822, permute_447);  arg1080_1 = view_822 = permute_447 = None
        view_823 = torch.ops.aten.reshape.default(addmm_303, [1, 48, 128]);  addmm_303 = None
        add_377 = torch.ops.aten.add.Tensor(view_823, add_373);  view_823 = add_373 = None
        mul_187 = torch.ops.aten.mul.Tensor(add_377, arg1081_1);  add_377 = arg1081_1 = None
        add_378 = torch.ops.aten.add.Tensor(mul_187, arg1082_1);  mul_187 = arg1082_1 = None
        view_824 = torch.ops.aten.reshape.default(add_378, [48, 128])
        permute_448 = self._frozen_param1473
        addmm_304 = torch.ops.aten.addmm.default(arg1084_1, view_824, permute_448);  arg1084_1 = view_824 = permute_448 = None
        view_825 = torch.ops.aten.reshape.default(addmm_304, [1, 48, 512]);  addmm_304 = None
        relu_92 = torch.ops.aten.relu.default(view_825);  view_825 = None
        view_826 = torch.ops.aten.reshape.default(relu_92, [48, 512]);  relu_92 = None
        permute_449 = self._frozen_param1474
        addmm_305 = torch.ops.aten.addmm.default(arg1086_1, view_826, permute_449);  arg1086_1 = view_826 = permute_449 = None
        view_827 = torch.ops.aten.reshape.default(addmm_305, [1, 48, 128]);  addmm_305 = None
        add_379 = torch.ops.aten.add.Tensor(view_827, add_378);  view_827 = add_378 = None
        mul_188 = torch.ops.aten.mul.Tensor(add_379, arg1087_1);  add_379 = arg1087_1 = None
        add_380 = torch.ops.aten.add.Tensor(mul_188, arg1088_1);  mul_188 = arg1088_1 = None
        view_828 = torch.ops.aten.reshape.default(add_380, [48, 128])
        permute_450 = self._frozen_param1475
        addmm_306 = torch.ops.aten.addmm.default(arg1090_1, view_828, permute_450);  arg1090_1 = view_828 = permute_450 = None
        view_829 = torch.ops.aten.reshape.default(addmm_306, [1, 48, 512]);  addmm_306 = None
        relu_93 = torch.ops.aten.relu.default(view_829);  view_829 = None
        view_830 = torch.ops.aten.reshape.default(relu_93, [48, 512]);  relu_93 = None
        permute_451 = self._frozen_param1476
        addmm_307 = torch.ops.aten.addmm.default(arg1092_1, view_830, permute_451);  arg1092_1 = view_830 = permute_451 = None
        view_831 = torch.ops.aten.reshape.default(addmm_307, [1, 48, 128]);  addmm_307 = None
        add_381 = torch.ops.aten.add.Tensor(view_831, add_380);  view_831 = add_380 = None
        mul_189 = torch.ops.aten.mul.Tensor(add_381, arg1093_1);  add_381 = arg1093_1 = None
        add_382 = torch.ops.aten.add.Tensor(mul_189, arg1094_1);  mul_189 = arg1094_1 = None
        view_832 = torch.ops.aten.reshape.default(add_382, [48, 128])
        permute_452 = self._frozen_param1477
        addmm_308 = torch.ops.aten.addmm.default(arg1096_1, view_832, permute_452);  arg1096_1 = view_832 = permute_452 = None
        view_833 = torch.ops.aten.reshape.default(addmm_308, [1, 48, 512]);  addmm_308 = None
        relu_94 = torch.ops.aten.relu.default(view_833);  view_833 = None
        view_834 = torch.ops.aten.reshape.default(relu_94, [48, 512]);  relu_94 = None
        permute_453 = self._frozen_param1478
        addmm_309 = torch.ops.aten.addmm.default(arg1098_1, view_834, permute_453);  arg1098_1 = view_834 = permute_453 = None
        view_835 = torch.ops.aten.reshape.default(addmm_309, [1, 48, 128]);  addmm_309 = None
        add_383 = torch.ops.aten.add.Tensor(view_835, add_382);  view_835 = add_382 = None
        mul_190 = torch.ops.aten.mul.Tensor(add_383, arg1099_1);  add_383 = arg1099_1 = None
        add_384 = torch.ops.aten.add.Tensor(mul_190, arg1100_1);  mul_190 = arg1100_1 = None
        view_836 = torch.ops.aten.reshape.default(add_384, [48, 128])
        permute_454 = self._frozen_param1479
        addmm_310 = torch.ops.aten.addmm.default(arg1102_1, view_836, permute_454);  arg1102_1 = view_836 = permute_454 = None
        view_837 = torch.ops.aten.reshape.default(addmm_310, [1, 48, 512]);  addmm_310 = None
        relu_95 = torch.ops.aten.relu.default(view_837);  view_837 = None
        view_838 = torch.ops.aten.reshape.default(relu_95, [48, 512]);  relu_95 = None
        permute_455 = self._frozen_param1480
        addmm_311 = torch.ops.aten.addmm.default(arg1104_1, view_838, permute_455);  arg1104_1 = view_838 = permute_455 = None
        view_839 = torch.ops.aten.reshape.default(addmm_311, [1, 48, 128]);  addmm_311 = None
        add_385 = torch.ops.aten.add.Tensor(view_839, add_384);  view_839 = add_384 = None
        mul_191 = torch.ops.aten.mul.Tensor(add_385, arg1105_1);  add_385 = arg1105_1 = None
        add_386 = torch.ops.aten.add.Tensor(mul_191, arg1106_1);  mul_191 = arg1106_1 = None
        view_840 = torch.ops.aten.reshape.default(add_386, [48, 128]);  add_386 = None
        permute_456 = self._frozen_param1481
        addmm_312 = torch.ops.aten.addmm.default(arg1108_1, view_840, permute_456);  arg1108_1 = view_840 = permute_456 = None
        view_841 = torch.ops.aten.reshape.default(addmm_312, [1, 48, 512]);  addmm_312 = None
        add_387 = torch.ops.aten.add.Tensor(view_841, add_372);  view_841 = add_372 = None
        mul_192 = torch.ops.aten.mul.Tensor(add_387, arg1109_1);  add_387 = arg1109_1 = None
        add_388 = torch.ops.aten.add.Tensor(mul_192, arg1110_1);  mul_192 = arg1110_1 = None
        select = torch.ops.aten.select.int(add_388, 1, 0)
        view_842 = torch.ops.aten.reshape.default(add_388, [48, 512]);  add_388 = None
        permute_457 = self._frozen_param1482
        addmm_313 = torch.ops.aten.addmm.default(arg1112_1, view_842, permute_457);  arg1112_1 = view_842 = permute_457 = None
        view_843 = torch.ops.aten.reshape.default(addmm_313, [1, 48, 512]);  addmm_313 = None
        relu_96 = torch.ops.aten.relu.default(view_843);  view_843 = None
        var_mean = torch.ops.aten.var_mean.correction(relu_96, [2], correction = 0, keepdim = True)
        getitem_96 = var_mean[0]
        getitem_97 = var_mean[1];  var_mean = None
        add_389 = torch.ops.aten.add.Tensor(getitem_96, 1e-12);  getitem_96 = None
        rsqrt = torch.ops.aten.rsqrt.default(add_389);  add_389 = None
        sub = torch.ops.aten.sub.Tensor(relu_96, getitem_97);  relu_96 = getitem_97 = None
        mul_193 = torch.ops.aten.mul.Tensor(sub, rsqrt);  sub = rsqrt = None
        mul_194 = torch.ops.aten.mul.Tensor(mul_193, arg1113_1);  mul_193 = arg1113_1 = None
        add_390 = torch.ops.aten.add.Tensor(mul_194, arg1114_1);  mul_194 = arg1114_1 = None
        cat_1 = self._frozen_param1483
        view_844 = torch.ops.aten.reshape.default(add_390, [48, 512]);  add_390 = None
        mm_48 = torch.ops.aten.mm.default(view_844, cat_1);  view_844 = cat_1 = None
        view_845 = torch.ops.aten.reshape.default(mm_48, [1, 48, 30522]);  mm_48 = None
        add_391 = torch.ops.aten.add.Tensor(view_845, arg1116_1);  view_845 = arg1116_1 = None
        permute_459 = self._frozen_param1484
        addmm_314 = torch.ops.aten.addmm.default(arg1118_1, select, permute_459);  arg1118_1 = select = permute_459 = None
        return (add_391, addmm_314)

def load_args(reader):
    buf0 = reader.storage(None, 384, device=device(type='cuda', index=0), dtype_hint=torch.int64)
    reader.tensor(buf0, (1, 48), dtype=torch.int64, is_leaf=True)  # arg1120_1
load_args._version = 0
mod = Repro()
if __name__ == '__main__':
    from torch._dynamo.repro.after_aot import run_repro
    with torch.no_grad():
        run_repro(mod, load_args, accuracy=False, command='run', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # To run it separately, do 
        # mod, args = run_repro(mod, load_args, accuracy=False, command='get_args', save_dir=None, tracing_mode='real', check_str=None, is_inference=True)
        # mod(*args)