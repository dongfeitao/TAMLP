import json
import uuid
from pathlib import Path

import numpy as np
from PIL import Image
from scipy import fft

from .common import CLASSES, digest, save_json

IMAGE_SIZE = 128
VERSION = 2


def read_raw(path, cfg):
    path = Path(path)
    with path.open(encoding='utf-8-sig') as f:
        meta = f.readline().strip().split(',')
    if int(meta[0]) != cfg['sample_rate'] or int(meta[1]) != cfg['sample_rate'] or int(meta[2]) < cfg['channels']:
        raise ValueError(f'Wrong sampling metadata: {path}')
    x = np.loadtxt(path, delimiter=',', skiprows=cfg['header_rows'], usecols=range(cfg['channels']), dtype=np.float32)
    if x.shape != (cfg['sample_rate'], cfg['channels']) or not np.isfinite(x).all():
        raise ValueError(f'Wrong number of samples or non-finite values: {path}, {x.shape}')
    return x


def fit_normalizer(rows, cfg):
    lo = np.full(cfg['channels'], np.inf)
    hi = np.full(cfg['channels'], -np.inf)
    for row in rows:
        x = read_raw(cfg['self_root']/row['path'],cfg)
        lo = np.minimum(lo,x.min(axis=0))
        hi = np.maximum(hi,x.max(axis=0))
    if not np.isfinite(lo).all() or not np.isfinite(hi).all():
        raise ValueError('Empty/invalid training partition.')
    return {'minimum':lo.tolist(),'maximum':hi.tolist(), 'training_digest':digest([r['path'] for r in rows])}


def normalize(x,stats):
    lo,hi = np.array(stats['minimum'],dtype=np.float32),np.array(stats['maximum'],dtype=np.float32)
    span = hi-lo
    z = (x-lo)/np.where(span>1e-10,span,1)
    z[:,span<=1e-10]=0
    return z.astype(np.float32)


def add_noise(x,kind,snr,acquisition_id,cfg):
    if kind == 'clean':
        return x.copy()
    seed = int(digest([cfg['noise_seed'],acquisition_id,kind])[:16],16)
    rng = np.random.default_rng(seed)
    if kind == 'gaussian':
        noise = rng.standard_normal(x.shape)
    elif kind == 'impulsive':
        noise = np.zeros(x.shape,dtype=np.float64)
        # Draw one to three physical disturbances per acquisition. The onset,
        # frequency and decay of each disturbance are shared by all channels.
        for _ in range(rng.integers(1,4)):
            onset=int(rng.integers(len(x)))
            t=np.arange(len(x)-onset)/cfg['sample_rate']
            frequency=rng.uniform(1000,4000)
            decay=rng.uniform(.001,.003)
            burst=np.exp(-t/decay)*np.cos(2*np.pi*frequency*t)
            signs=rng.choice([-1,1],size=x.shape[1])
            noise[onset:]+=burst[:,None]*signs
    else:
        raise ValueError(f'Unknown disturbance {kind}')
    power=np.mean(x.astype(np.float64)**2,axis=0)
    disturbance=np.mean(noise**2,axis=0)
    if np.any(disturbance<=0):
        raise ValueError('Disturbance power must be nonzero.')
    noise*=np.sqrt(power/(10**(snr/10)*disturbance))
    return (x+noise).astype(np.float32)


def resample(values):
    return np.interp(np.linspace(0,len(values)-1,IMAGE_SIZE),np.arange(len(values)),values)


def grayscale(x):
    low,high=float(x.min()),float(x.max())
    if high-low<=1e-12:
        return np.zeros_like(x,dtype=np.uint8)
    return ((x-low)/(high-low)*255).clip(0,255).astype(np.uint8)


def representations(window,cfg):
    """Return compact row vectors for repeated stripes and the Morlet image."""
    import pywt
    time=np.stack([(resample(ch)*255).clip(0,255).astype(np.uint8) for ch in window.T])
    freq=np.stack([grayscale(resample(np.log10(np.abs(fft.rfft(ch))+1e-12))) for ch in window.T])
    coeff,_=pywt.cwt(window[:,0],np.arange(1,129),'morl',sampling_period=1/cfg['sample_rate'])
    magnitude=grayscale(np.abs(coeff))
    tf=np.asarray(Image.fromarray(magnitude).resize((IMAGE_SIZE,IMAGE_SIZE),Image.Resampling.BILINEAR))
    return time,freq,tf


def prepare(rows,stats,cfg,kind='clean',snr=None):
    """Materialize a deterministic disk cache without copying raw acquisition files."""
    records=[(r['path'],r['class'],r['physical_id'],(cfg['self_root']/r['path']).stat().st_size,
              (cfg['self_root']/r['path']).stat().st_mtime_ns) for r in rows]
    key=digest([VERSION,records,stats,kind,snr,cfg['noise_seed'],cfg['window'],cfg['sample_rate'],cfg['channels'],cfg['header_rows']])
    root=cfg['cache']; root.mkdir(parents=True,exist_ok=True)
    target=root/key
    if (target/'manifest.json').is_file():
        return target
    temp=root/(key+'.partial-'+uuid.uuid4().hex[:8]);temp.mkdir()
    num_windows=cfg['sample_rate']//cfg['window']
    n=len(rows)*num_windows; ch=cfg['channels']; win=cfg['window']
    shapes={'raw':(n,ch,win),'time':(n,ch,128),'freq':(n,ch,128),'tf':(n,128,128),'labels':(n,)}
    arrays={k:np.lib.format.open_memmap(temp/(k+'.npy'),mode='w+',dtype=np.float32 if k=='raw' else np.uint8,shape=v) for k,v in shapes.items()}
    for i,row in enumerate(rows):
        data=read_raw(cfg['self_root']/row['path'],cfg)
        x=normalize(add_noise(data,kind,snr,row['acquisition_id'],cfg),stats)
        for j in range(num_windows):
            seq=x[j*win:(j+1)*win]; k=i*num_windows+j
            time,freq,tf=representations(seq,cfg)
            arrays['raw'][k]=seq.T;arrays['time'][k]=time;arrays['freq'][k]=freq;arrays['tf'][k]=tf
            arrays['labels'][k]=CLASSES.index(row['class'])
        if (i+1)%100==0 or i+1==len(rows):
            print(f'Preprocessing {kind} {i+1}/{len(rows)} acquisitions',flush=True)
    for arr in arrays.values():arr.flush()
    del arr,arrays
    save_json(temp/'manifest.json',{'rows':rows,'stats':stats,'windows_per_record':num_windows,'kind':kind,'snr':snr,'key':key})
    temp.rename(target)
    return target


class PackedDataset:
    def __init__(self,path,shifted=False):
        self.path=Path(path)
        self.manifest=json.loads((self.path/'manifest.json').read_text(encoding='utf-8'))
        self.windows=self.manifest['windows_per_record']
        self.shifted=shifted
        self.arrays={k:np.load(self.path/(k+'.npy'),mmap_mode='r') for k in ('raw','time','freq','tf','labels')}
        if len(self.arrays['labels'])!=len(self.manifest['rows'])*self.windows:
            raise ValueError('Incomplete cache.')

    def __len__(self):return len(self.arrays['labels'])

    @staticmethod
    def stripe(x):
        return np.broadcast_to(x[:,None,:],(x.shape[0],128,128)).astype(np.float32)/255

    def __getitem__(self,index):
        base,idx=divmod(index,self.windows)
        frequency=base*self.windows+(idx+3)%self.windows if self.shifted else index
        wavelet=base*self.windows+(idx+6)%self.windows if self.shifted else index
        a=self.arrays
        return (np.array(a['raw'][index],copy=True),self.stripe(a['time'][index]),
                self.stripe(a['freq'][frequency]),a['tf'][wavelet][None].astype(np.float32)/255,
                int(a['labels'][index]),index)
