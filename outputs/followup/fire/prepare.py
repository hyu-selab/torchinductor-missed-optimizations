from pathlib import Path
import numpy as np
from PIL import Image
base=Path(__file__).resolve().parent/'input'
im=Image.open(base/'dog.jpg').convert('RGB')
for output in [224,192]:
    short=round(output*256/224)
    iw,ih=im.size
    resized=im.resize((short,int(ih*short/iw)) if iw<=ih else (int(iw*short/ih),short),Image.Resampling.BILINEAR)
    x=round((resized.width-output)/2); y=round((resized.height-output)/2)
    arr=np.asarray(resized.crop((x,y,x+output,y+output))).astype('float32')/np.float32(255)
    z=(arr-np.float32([.485,.456,.406]))/np.float32([.229,.224,.225])
    np.save(base/f'dog{output}.npy',np.ascontiguousarray(z.transpose(2,0,1)[None]))
