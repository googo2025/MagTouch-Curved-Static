from pathlib import Path
import numpy as np, json
from causal_receiver import StaticReceiver
ROOT=Path(__file__).resolve().parents[1]
def values(path):
    with np.load(path,allow_pickle=False)as f:
        return dict(f)
def load(folder=ROOT/'models'/'inverse'):
    cfg=json.loads((ROOT/'data/readout.json').read_text())
    src={name:ROOT/'src'/'operators'/(name+'.py') for name in ['adjust','risk','extend','joint','posterior','step','depth_features','depth']}
    a,b,fit,weak,depth=[values(Path(folder)/(n+'.npz'))for n in ['near','far','calibration','conditional','depth']]
    mag=values(ROOT/'data/geometry.npz')['centers_mm']
    assert np.allclose(a['grid'],b['grid'],atol=1e-10,rtol=0)
    rec=StaticReceiver(src,a['fields'].reshape(4,127,144,51),b['fields'].reshape(4,127,144,51),a['grid'],fit['xx'],fit['yy'],fit['noise2'],weak['centers'],weak['scale'],depth,mag)
    return rec,np.array(cfg['readout_sd_uT']),cfg['cutoff']
