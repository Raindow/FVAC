import numpy as np
from pathlib import Path
from PIL import Image


# tt = ['origin', 'label', 'fedavg', 'fedprox', 'moon', 'feddyn', 'fedopt', 'fedproto', 'fedproc', 'fvac']
tt = ['origin', 'label', 'fedavg', 'fedprox', 'fedproc', 'fvac']


dt = [
    'vis/drive',
    # 'vis/stare',
    # 'vis/chasedb1',
    # 'vis/rs-s',
    'vis/rs-sd',
    # 'vis/oa-3',
    # 'vis/oa-6'
]

# res = []
# for d in dt:
#     dt_res = []
#     for t in tt:
#         img = Image.open(Path(d) / f'{t}.png').convert('RGB')
#         # resample = Image.Resampling.NEAREST
#         # if t == 'origin':
#         #     resample = Image.Resampling.LANCZOS
#         resample = Image.Resampling.LANCZOS
#         img = img.resize((1024, 1024), resample=resample)
#         img = np.array(img)
#         if t != 'origin':
#             img[img > 127] = 255
#             img[img <= 127] = 0
#         dt_res.append(img)
#     shape = (2,) + dt_res[0].shape[1:]
#     dt_res = [np.concatenate((v, np.ones(shape)*255), axis=0) for v in dt_res[:-1]] + [dt_res[-1]]
#     dt_res = np.concatenate(dt_res, axis=0)
#     res.append(dt_res)

# shape = (res[0].shape[0], 2, res[0].shape[2])
# res = [np.concatenate((v, np.ones(shape)*255), axis=1) for v in res[:-1]] + [res[-1]]
# res = np.concatenate(res, axis=1)

# res = Image.fromarray(res.astype(np.uint8))
# res.save('vis/vis_res.png')
# pass

res = []
for d in dt:
    dt_res = []
    for t in tt:
        img = Image.open(Path(d) / f'{t}.png').convert('RGB')
        resample = Image.Resampling.LANCZOS
        img = img.resize((1024, 1024), resample=resample)
        img = np.array(img)
        if t != 'origin':
            img[img > 127] = 255
            img[img <= 127] = 0
        dt_res.append(img)
    shape = (dt_res[0].shape[0], 2, dt_res[0].shape[2])
    dt_res = [np.concatenate((v, np.ones(shape)*255), axis=1) for v in dt_res[:-1]] + [dt_res[-1]]
    dt_res = np.concatenate(dt_res, axis=1)
    res.append(dt_res)

shape = (2,) + res[0].shape[1:]
res = [np.concatenate((v, np.ones(shape)*255), axis=0) for v in res[:-1]] + [res[-1]]
res = np.concatenate(res, axis=0)

res = Image.fromarray(res.astype(np.uint8))
res.save('vis/vis_res.png')
pass

