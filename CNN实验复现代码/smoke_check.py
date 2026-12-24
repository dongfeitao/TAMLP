"""Small synthetic checks. Never publish these scores as experimental results."""
import argparse

import numpy as np

from tam.common import CLASSES,SETTINGS,BASELINES,VARIANTS,ROOT,config
from tam.manifest import splits


def check_splits(cfg):
    rows=[]
    for c in CLASSES:
        for s in ('01','02','03'):
            for rpm,brake in sorted(SETTINGS):
                identity=f'{c}/{s}/{rpm}-{brake}'
                rows.append({'class':c,'specimen_id':s,'speed':rpm,'brake':brake,'physical_id':f'{c}:{s}',
                             'acquisition_id':identity,'path':identity})
    for outer in (1,2,3):
        pairs,dev,test=splits(rows,outer,cfg)
        assert len(dev)==80 and len(test)==5 and len(pairs[0][0])==len(pairs[0][1])==40
        assert all(r['specimen_id']==f'{outer:02d}' for r in test)
        assert not ({r['physical_id'] for r in dev}&{r['physical_id'] for r in test})
    print('Specimen-group split checks passed.')


def check_signals(cfg):
    from tam.data import add_noise,normalize,representations,read_raw
    rng=np.random.default_rng(42);x=rng.normal(size=(10240,4)).astype(np.float32)
    for kind in ('gaussian','impulsive'):
        for snr in cfg['snr_db']:
            y=add_noise(x,kind,snr,'synthetic',cfg)
            actual=10*np.log10(np.mean(x*x,axis=0)/np.mean((y-x)**2,axis=0))
            assert np.allclose(actual,snr,atol=.0001)
            assert np.array_equal(y,add_noise(x,kind,snr,'synthetic',cfg))
    z=normalize(x,{'minimum':x.min(0).tolist(),'maximum':x.max(0).tolist()})
    t,f,tf=representations(z[:1024],cfg)
    assert t.shape==f.shape==(4,128) and tf.shape==(128,128)
    assert t.dtype==f.dtype==tf.dtype==np.uint8
    if cfg['self_root'].is_dir():
        p=next(cfg['self_root'].rglob('*.csv'));assert read_raw(p,cfg).shape==(10240,4)
    print('Raw-record, image and both disturbance SNR checks passed.')


def check_models(cfg):
    import torch
    from tam.models import build
    from tam.evolution import search,Evaluator
    from tam.training import metrics,train,evaluate,time_inference
    torch.set_num_threads(1);device=torch.device('cpu')
    batch=(torch.rand(1,4,1024),torch.rand(1,4,128,128),torch.rand(1,4,128,128),torch.rand(1,1,128,128))
    with torch.no_grad():
        for name in VARIANTS+BASELINES:
            model=build(name,cfg).eval();out=model(*batch)
            assert out.shape==(1,5) and torch.isfinite(out).all(),name
            del model,out
        assert metrics([0,1,2,3,4],[0,1,2,3,4])['macro_f1']==1
    class TinyData:
        def __len__(self):return 5
        def __getitem__(self,i):return (*[x[0].numpy().copy() for x in batch],i,i)
    hp=dict(cfg,batch_size=1,epochs=1,candidate_epochs=1,population=4,generations=1,candidate_evaluations=8)
    model=build('MLP',hp);train(model,TinyData(),hp,device,1,42)
    assert evaluate(model,TinyData(),hp,device)['samples']==5
    train_features=torch.rand(5,128);val_features=torch.rand(5,128);labels=torch.arange(5)
    for method in ('alpha','random'):
        folds=[(build('MLP',hp),train_features,labels,val_features,labels) for _ in range(2)]
        obj=Evaluator(folds,hp,device)
        fixed_hidden=[p.detach().clone() for p in folds[0][0].head.hidden.parameters()]
        x,report=search(obj,hp,method,None)
        assert report['complete_evaluations']==8 and report['fitness_100']<=report['fitness_25']
        assert np.max(np.abs(x[1:]))<=hp['bound']+1e-6
        assert all(torch.equal(p,saved) for p,saved in zip(folds[0][0].head.hidden.parameters(),fixed_hidden))
    benchmark_data=torch.utils.data.TensorDataset(torch.rand(1100,1),torch.zeros(1100),torch.arange(1100))
    first=time_inference(torch.nn.Identity(),benchmark_data,cfg,device)
    second=time_inference(torch.nn.Identity(),benchmark_data,cfg,device)
    assert first['n']==1024 and first['batches']==32
    assert first['window_indices']==second['window_indices']
    print('All 13 model forwards, training/prediction, and both finite-budget search paths passed.')


if __name__=='__main__':
    parser=argparse.ArgumentParser();parser.add_argument('--signals-only',action='store_true');parser.add_argument('--models-only',action='store_true')
    args=parser.parse_args();cfg=config(ROOT/'config'/'paper.json');check_splits(cfg)
    if not args.models_only:check_signals(cfg)
    if not args.signals_only:check_models(cfg)
