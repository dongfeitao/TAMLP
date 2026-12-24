import itertools
import json
import random
import shutil
import time
from copy import deepcopy

import numpy as np
import torch
from torch import nn
from torch.utils.data import DataLoader, Subset

from .common import BASELINES, VARIANTS, digest, save_json, slug, write_csv
from .data import PackedDataset, fit_normalizer, prepare
from .evolution import Evaluator, install, search, step_accumulated
from .manifest import splits
from .models import TAMLP, build, search_type


def seed_all(seed):
    random.seed(seed);np.random.seed(seed);torch.manual_seed(seed)
    if torch.cuda.is_available():torch.cuda.manual_seed_all(seed)
    torch.backends.cuda.matmul.allow_tf32=False
    torch.backends.cudnn.allow_tf32=False
    torch.backends.cudnn.benchmark=False;torch.backends.cudnn.deterministic=True


def device_for(name):
    if name=='cuda' and not torch.cuda.is_available():raise RuntimeError('CUDA requested but unavailable.')
    return torch.device('cuda' if name=='auto' and torch.cuda.is_available() else 'cpu' if name=='auto' else name)


def sync(device):
    if device.type=='cuda':torch.cuda.synchronize(device)


def loader(dataset,cfg,train=False,seed=42):
    return DataLoader(dataset,batch_size=cfg['batch_size'],shuffle=train,num_workers=cfg['workers'],
                      generator=torch.Generator().manual_seed(seed),pin_memory=False)


def state_cpu(model):return {k:v.detach().cpu().clone() for k,v in model.state_dict().items()}


def metrics(truth,pred):
    a=np.asarray(truth);b=np.asarray(pred);cm=np.zeros((5,5),dtype=np.int64)
    np.add.at(cm,(a,b),1)
    den=cm.sum(0)+cm.sum(1);f1=np.divide(2*cm.diagonal(),den,out=np.zeros(5),where=den!=0)
    return {'accuracy':float(np.trace(cm)/cm.sum()),'macro_f1':float(f1.mean()),'confusion_matrix':cm.tolist(),'samples':int(cm.sum())}


def train(model,dataset,cfg,device,epochs,seed,constrained=False):
    seed_all(seed);model.to(device)
    model.requires_grad_(True)
    head_params=[]
    other_params=[]
    for name,param in model.named_parameters():
        if param.requires_grad:
            if isinstance(model,TAMLP) and name.startswith('head.'):
                head_params.append(param)
            else:
                other_params.append(param)
    head_optimizer=torch.optim.Adam(head_params,lr=cfg['learning_rate'],weight_decay=cfg['weight_decay']) if head_params else None
    optimizer=torch.optim.Adam(other_params,lr=cfg['learning_rate'],weight_decay=cfg['weight_decay']) if other_params else None
    schedulers=[torch.optim.lr_scheduler.StepLR(opt,cfg['scheduler_step'],cfg['scheduler_gamma'])
                for opt in (optimizer,head_optimizer) if opt is not None]
    loss_fn=nn.CrossEntropyLoss();batches=loader(dataset,cfg,True,seed)
    def update_head(count):
        step_accumulated(head_optimizer,count)
        if constrained:
            with torch.no_grad():
                for p in model.head.input.parameters():p.clamp_(-cfg['bound'],cfg['bound'])
    sync(device);start=time.perf_counter()
    for epoch in range(epochs):
        model.train()
        accumulated=0
        if head_optimizer is not None:head_optimizer.zero_grad(set_to_none=True)
        for *inputs,y,_ in batches:
            inputs=[x.to(device) for x in inputs];y=y.to(device)
            factor=torch.empty((len(y),),device=device).uniform_(.9,1.1)
            inputs=[x*factor.reshape((len(y),)+(1,)*(x.ndim-1)) for x in inputs]
            if optimizer is not None:optimizer.zero_grad(set_to_none=True)
            logits=model(*inputs)
            loss=loss_fn(logits,y);loss.backward()
            if optimizer is not None:optimizer.step()
            if head_optimizer is not None:
                accumulated+=1
                if accumulated==cfg['mlp_update_frequency']:
                    update_head(accumulated)
                    accumulated=0
        if head_optimizer is not None and accumulated:
            update_head(accumulated)
        for scheduler in schedulers:scheduler.step()
        if (epoch+1)%10==0 or epoch+1==epochs:print(f'  epoch {epoch+1}/{epochs}; last loss={loss.item():.5f}',flush=True)
    sync(device);elapsed=time.perf_counter()-start
    model.eval()
    return elapsed


@torch.no_grad()
def evaluate(model,dataset,cfg,device,output=None):
    model.eval().to(device);truth=[];pred=[];ids=[]
    for *inputs,y,index in loader(dataset,cfg):
        p=model(*[x.to(device) for x in inputs]).argmax(dim=1).cpu()
        truth.extend(y.tolist());pred.extend(p.tolist());ids.extend(index.tolist())
    result=metrics(truth,pred)
    if output is not None:
        output.mkdir(parents=True,exist_ok=True)
        rows=[]
        for i,t,p in zip(ids,truth,pred):
            a,w=divmod(i,dataset.windows);rec=dataset.manifest['rows'][a]
            rows.append({'acquisition_id':rec['acquisition_id'],'physical_id':rec['physical_id'],'window':w,'true':t,'predicted':p})
        write_csv(output/'predictions.csv',rows);save_json(output/'metrics.json',result)
    return result


@torch.no_grad()
def extract(model,dataset,cfg,device):
    xs=[];ys=[];model.eval().to(device)
    for *inputs,y,_ in loader(dataset,cfg):
        xs.append(model.features(*[a.to(device) for a in inputs]).cpu());ys.append(y)
    return torch.cat(xs),torch.cat(ys)


def build_pretrained(name,train_data,cfg,device,seed):
    seed_all(seed);model=build(name,cfg)
    if isinstance(model,TAMLP):model.width=cfg['pretrain_width']
    elapsed=train(model,train_data,cfg,device,cfg['epochs'],seed)
    return model,elapsed


def make_partitions(rows,outer,cfg):
    pairs,dev,test=splits(rows,outer,cfg)
    data=[]
    for tr,va in pairs:
        stats=fit_normalizer(tr,cfg)
        data.append((PackedDataset(prepare(tr,stats,cfg)),PackedDataset(prepare(va,stats,cfg))))
    return data,dev,test


def configs(cfg,fixed):
    if fixed:raise ValueError('Paper runs require full inner selection.')
    grid=cfg['hyperparameter_grid'];keys=list(grid)
    candidates=[dict(cfg,**dict(zip(keys,values))) for values in itertools.product(*(grid[k] for k in keys))]
    if len(candidates)!=50:raise ValueError('Table S1 requires 50 hyperparameter settings')
    return candidates


def select(name,folds,cfg,device,folder,fixed):
    history=[];best=None;best_score=-1
    for i,hp in enumerate(configs(cfg,fixed),1):
        accuracy=[]
        for tr,va in folds:
            model,_=build_pretrained(name,tr,hp,device,cfg['seed'])
            accuracy.append(evaluate(model,va,hp,device)['accuracy'])
            del model
            if device.type=='cuda':torch.cuda.empty_cache()
        score=float(np.mean(accuracy))
        history.append({'candidate':i,'learning_rate':hp['learning_rate'],'batch_size':hp['batch_size'],
                        'weight_decay':hp['weight_decay'],'inner_A_accuracy':accuracy[0],'inner_B_accuracy':accuracy[1],'mean_accuracy':score})
        if score>best_score:best,best_score=hp,score
        print(f'{name} parameter candidate {i}: mean validation accuracy {score:.6f}',flush=True)
    write_csv(folder/'hyperparameter_selection.csv',history)
    return best


def fit_final(name,data,hp,device,candidate):
    seed_all(hp['seed'])
    model=build(name,hp)
    if candidate is not None:install(model,candidate,hp)
    elapsed=train(model,data,hp,device,hp['epochs'],hp['seed'],constrained=candidate is not None)
    return model,elapsed


def serial_cfg(cfg):return {k:str(v) if hasattr(v,'__fspath__') else v for k,v in cfg.items()}


def load_checkpoint(path):
    try:return torch.load(path,map_location='cpu',weights_only=True)
    except TypeError:return torch.load(path,map_location='cpu')


def train_round(rows,outer,name,cfg,device,fixed=False):
    folder=cfg['output']/f'outer{outer}'/slug(name);folder.mkdir(parents=True,exist_ok=True)
    run_key=digest([serial_cfg(cfg),rows,outer,name,fixed,str(device)])
    if (folder/'metrics.json').exists():
        old=json.loads((folder/'run.json').read_text(encoding='utf-8'))
        if old['key']!=run_key:raise ValueError(f'Run already exists with different settings: {folder}; choose another output directory.')
        print(f'Already completed: {folder}');return
    candidate=None;method=search_type(name)
    frozen=[]
    if name=='T-A-MLP-random':
        source=cfg['output']/f'outer{outer}'/'T-A-MLP'
        if not (source/'search_folds.pt').is_file() or not (source/'run.json').is_file():
            raise FileNotFoundError('Complete T-A-MLP first: equal-budget random search reuses its actual frozen validation features and heads.')
        prior=json.loads((source/'run.json').read_text(encoding='utf-8'))
        expected=digest([serial_cfg(cfg),rows,outer,'T-A-MLP',fixed,str(device)])
        if prior['key']!=expected:raise ValueError('Random search requires the same data, device and configuration as T-A-MLP.')
        hp=dict(cfg,**{k:v for k,v in prior['parameters'].items() if k not in ('self_root','paderborn_root','mapping','output','cache')})
        shutil.copyfile(source/'hyperparameter_selection.csv',folder/'hyperparameter_selection.csv')
        for item in load_checkpoint(source/'search_folds.pt'):
            model=build(name,hp);model.head.load_state_dict(item['head'])
            frozen.append((model,item['train_features'],item['train_labels'],
                           item['validation_features'],item['validation_labels']))
        _,dev,test=splits(rows,outer,cfg)
    else:
        folds,dev,test=make_partitions(rows,outer,cfg)
        hp=select(name,folds,cfg,device,folder,fixed)
        if method:
            for tr,va in folds:
                model,_=build_pretrained(name,tr,hp,device,cfg['seed'])
                train_x,train_y=extract(model,tr,hp,device)
                val_x,val_y=extract(model,va,hp,device)
                frozen.append((model.cpu(),train_x,train_y,val_x,val_y))
            if name=='T-A-MLP':
                torch.save([{'head':state_cpu(m.head),'train_features':tx,'train_labels':ty,
                             'validation_features':vx,'validation_labels':vy}
                            for m,tx,ty,vx,vy in frozen],folder/'search_folds.pt')
    if method:
        candidate,summary=search(Evaluator(frozen,hp,device),hp,method,folder)
        save_json(folder/'search_summary.json',summary)
        del frozen
        if device.type=='cuda':torch.cuda.empty_cache()
    stats=fit_normalizer(dev,cfg);train_data=PackedDataset(prepare(dev,stats,cfg))
    model,elapsed=fit_final(name,train_data,hp,device,candidate)
    torch.save({'state':state_cpu(model),'width':getattr(model,'width',None),'name':name},folder/'checkpoint.pt')
    save_json(folder/'run.json',{'key':run_key,'name':name,'outer':outer,'parameters':serial_cfg(hp),
                                'stats':stats,'final_training_seconds':elapsed,'device':str(device),
                                'torch':str(torch.__version__),'fixed_config':fixed,
                                'hardware':torch.cuda.get_device_name(device) if device.type=='cuda' else 'CPU'})
    # The target recordings are read only after the final model is frozen.
    test_data=PackedDataset(prepare(test,stats,cfg))
    result=evaluate(model,test_data,hp,device,folder)
    print(f'Outer {outer}, {name}: {result["accuracy"]:.2%}, Macro-F1 {result["macro_f1"]:.2%}',flush=True)


def load_frozen(cfg,outer,name,device):
    folder=cfg['output']/f'outer{outer}'/slug(name)
    run=json.loads((folder/'run.json').read_text(encoding='utf-8'))
    if run.get('fixed_config'):raise ValueError('Full inner selection required')
    if run['parameters'].get('protocol_version')!=cfg['protocol_version']:
        raise ValueError('Checkpoint was trained with a different experiment protocol. Retrain using the current configuration.')
    hp=dict(cfg,**{k:v for k,v in run['parameters'].items() if k not in ('self_root','paderborn_root','mapping','output','cache')})
    ckpt=load_checkpoint(folder/'checkpoint.pt')
    model=build(name,hp);model.load_state_dict(ckpt['state'])
    if ckpt['width'] is not None:model.width=ckpt['width']
    return model.eval().to(device),run,hp,folder


def alignment_noise(rows,rounds,cfg,device,task):
    for outer in rounds:
        _,_,test=splits(rows,outer,cfg)
        model,run,hp,folder=load_frozen(cfg,outer,'T-A-MLP',device)
        clean=prepare(test,run['stats'],cfg)
        base=cfg['output']/f'outer{outer}'/task
        if task=='alignment':
            evaluate(model,PackedDataset(clean),hp,device,base/'aligned')
            evaluate(model,PackedDataset(clean,shifted=True),hp,device,base/'shifted')
        else:
            evaluate(model,PackedDataset(clean),hp,device,base/'clean')
            for kind in ('gaussian','impulsive'):
                for level in cfg['snr_db']:
                    p=prepare(test,run['stats'],cfg,kind,level)
                    evaluate(model,PackedDataset(p),hp,device,base/f'{kind}_{level}dB')


@torch.no_grad()
def time_inference(model,dataset,cfg,device):
    model.eval().float().to(device);cfg=dict(cfg,batch_size=32)
    window_count=cfg['benchmark_windows']
    if window_count!=1024 or window_count>len(dataset) or window_count%cfg['batch_size']:
        raise ValueError('Benchmark requires enough test windows for complete batches.')
    rng=np.random.default_rng(cfg['seed'])
    indices=np.sort(rng.choice(len(dataset),size=window_count,replace=False)).tolist()
    timed_data=Subset(dataset,indices)
    for i,(*inputs,_,_) in enumerate(loader(timed_data,cfg)):
        if i>=cfg['warmup_batches']:break
        model(*[x.to(device) for x in inputs])
    sync(device);times=[];n=0
    for *inputs,labels,_ in loader(timed_data,cfg):
        prepared=[x.to(device) for x in inputs];sync(device);start=time.perf_counter()
        model(*prepared);sync(device);times.append(time.perf_counter()-start);n+=len(labels)
    total=sum(times)
    return {'per_batch_s':total/len(times),'total_inference_s':total,'per_sample_s':total/n,'samples_s':n/total,'n':n,'batches':len(times),'window_indices':indices,'batch_times_s':times,'batch_size':32,'warmup':cfg['warmup_batches']}


def cpu_name():
    import platform
    if platform.system()=='Windows':
        import winreg
        with winreg.OpenKey(winreg.HKEY_LOCAL_MACHINE,r'HARDWARE\DESCRIPTION\System\CentralProcessor\0') as k:
            return winreg.QueryValueEx(k,'ProcessorNameString')[0].strip()
    return platform.processor() or platform.machine()


def benchmark(rows,rounds,names,cfg,devices):
    for device_name in devices:
        device=device_for(device_name)
        if device.type=='cpu':torch.set_num_threads(1)
        else:
            torch.backends.cuda.matmul.allow_tf32=False
            torch.backends.cudnn.allow_tf32=False
        for outer in rounds:
            _,dev,test=splits(rows,outer,cfg)
            for name in names:
                model,run,hp,folder=load_frozen(cfg,outer,name,device)
                hp=dict(hp,batch_size=32)
                stats=run['stats'];train_data=PackedDataset(prepare(dev,stats,cfg));test_data=PackedDataset(prepare(test,stats,cfg))
                candidate=np.load(folder/'candidate.npy') if search_type(name) else None
                refit,elapsed=fit_final(name,train_data,hp,device,candidate)
                del refit
                timing=time_inference(model,test_data,hp,device);timing['training_h']=elapsed/3600
                timing.update(model=name,outer=outer,device=device.type,protocol_version=cfg['protocol_version'],
                              run_key=run['key'],precision='FP32',training_batch_size=hp['batch_size'],
                              test_key=digest([r['path'] for r in test]),training_epochs=hp['epochs'])
                timing['hardware']=torch.cuda.get_device_name(device) if device.type=='cuda' else cpu_name()+' (1 thread)'
                from .report import validate_timing
                validate_timing(timing,cfg,name,device_name,outer)
                save_json(cfg['output']/f'outer{outer}'/'benchmark'/slug(name)/(device_name+'.json'),timing)
