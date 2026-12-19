import json
import statistics

from .common import BASELINES,slug,write_csv


def read(path):return json.loads(path.read_text(encoding='utf-8'))


def meanstd(values):return statistics.mean(values),statistics.stdev(values)


def metric_row(label,paths):
    if not all(p.is_file() for p in paths):return None
    scores=[read(p) for p in paths]
    acc,acc_sd=meanstd([x['accuracy']*100 for x in scores]);f1,f1_sd=meanstd([x['macro_f1']*100 for x in scores])
    return dict(method=label,accuracy_mean=acc,accuracy_sd=acc_sd,macro_f1_mean=f1,macro_f1_sd=f1_sd,
                accuracy_outer1=scores[0]['accuracy']*100,accuracy_outer2=scores[1]['accuracy']*100,accuracy_outer3=scores[2]['accuracy']*100,
                macro_f1_outer1=scores[0]['macro_f1']*100,macro_f1_outer2=scores[1]['macro_f1']*100,macro_f1_outer3=scores[2]['macro_f1']*100)


def summarize(cfg):
    out=cfg['output'];target=out/'tables';target.mkdir(parents=True,exist_ok=True)
    outer=[out/f'outer{i}' for i in (1,2,3)]
    specs={'Table3':('T-A-MLP',)+BASELINES,'Table4':('T-A-MLP','T-MLP','A-MLP','MLP','T-A-MLP-random'),
           'Table6':('T-A-MLP','time-freq','time-tf','freq-tf')}
    for table,names in specs.items():
        rows=[]
        for name in names:
            row=metric_row(name,[p/slug(name)/'metrics.json' for p in outer])
            if row:rows.append(row)
            else:print(f'{table}: awaiting all three rounds of {name}')
        if rows:write_csv(target/f'{table}.csv',rows)
    for table,task,names in [('Table7','alignment',['aligned','shifted']),('Table8','noise',['clean']+[f'{k}_{s}dB' for k in ('gaussian','impulsive') for s in cfg['snr_db']])]:
        rows=[]
        for name in names:
            row=metric_row(name,[p/task/name/'metrics.json' for p in outer])
            if row:rows.append(row)
            else:print(f'{table}: awaiting {name}')
        if rows:write_csv(target/f'{table}.csv',rows)
    rows=[]
    for name in ('T-A-MLP','T-A-MLP-random'):
        paths=[p/name/'search_summary.json' for p in outer]
        if not all(p.is_file() for p in paths):
            print(f'Table5: awaiting {name}');continue
        runs=[read(p) for p in paths];r={'method':name,'complete_evaluations_per_round':runs[0]['complete_evaluations']}
        if any(x['complete_evaluations']!=r['complete_evaluations_per_round'] for x in runs):raise ValueError('Unequal search budgets across rounds.')
        for metric in ('fitness_25','fitness_50','fitness_75','fitness_100','search_seconds'):
            r[metric+'_mean'],r[metric+'_sd']=meanstd([x[metric] for x in runs])
        r['search_seconds_total_three_rounds']=sum(x['search_seconds'] for x in runs);rows.append(r)
    if rows:write_csv(target/'Table5.csv',rows)
    rows=[]
    for name in ('T-A-MLP',)+BASELINES:
        for dev in ('cuda','cpu'):
            paths=[p/'benchmark'/slug(name)/(dev+'.json') for p in outer]
            if not all(p.is_file() for p in paths):
                print(f'Table9: awaiting {name} on {dev}');continue
            runs=[read(p) for p in paths];r={'model':name,'device':dev,'hardware':runs[0]['hardware']}
            for metric in ('training_h','per_batch_s','total_inference_s','per_sample_s','samples_s'):
                r[metric+'_mean'],r[metric+'_sd']=meanstd([x[metric] for x in runs])
            rows.append(r)
    if rows:write_csv(target/'Table9.csv',rows)
