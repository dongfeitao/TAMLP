"""Unified command-line entry point for all manuscript experiments."""
import argparse
from pathlib import Path

from tam.common import ROOT,BASELINES,VARIANTS,config


def main():
    parser=argparse.ArgumentParser(description=__doc__)
    parser.add_argument('--config',type=Path,default=ROOT/'config'/'paper.json')
    parser.add_argument('--output',type=Path,help='Override generated output directory (prefer a D: path).')
    sub=parser.add_subparsers(dest='command',required=True)
    for name in ('template','check','experiment2','tables'):sub.add_parser(name)
    sp=sub.add_parser('spectra');sp.add_argument('--with-inputs',action='store_true');sp.add_argument('--outer',type=int,choices=(1,2,3),default=1)
    for name in ('train','alignment','noise','benchmark','all'):
        s=sub.add_parser(name)
        s.add_argument('--rounds',type=int,nargs='+',choices=(1,2,3),default=[1,2,3])
        if name!='benchmark':s.add_argument('--device',choices=('auto','cpu','cuda'),default='auto')
        if name in ('train','all'):
            s.add_argument('--models',nargs='+',choices=('all',)+VARIANTS+BASELINES,default=['all'])
            s.add_argument('--fixed-config',action='store_true',help='Use Table S1 settings without repeating the 50-configuration selection.')
        if name=='benchmark':
            s.add_argument('--models',nargs='+',choices=('T-A-MLP',)+BASELINES,default=['T-A-MLP',*BASELINES])
            s.add_argument('--devices',nargs='+',choices=('cpu','cuda'),default=['cuda','cpu'])
    a=parser.parse_args();cfg=config(a.config)
    if a.output:cfg['output']=a.output.resolve()
    if a.command=='template':
        from tam.manifest import template
        template(cfg);return
    if a.command=='check':
        from tam.manifest import export_splits
        export_splits(cfg);return
    if a.command=='experiment2':
        from tam.physical import paderborn
        paderborn(cfg);return
    if a.command=='spectra':
        from tam.physical import self_spectra
        self_spectra(cfg,a.with_inputs,a.outer);return
    if a.command=='tables':
        from tam.report import summarize
        summarize(cfg);return
    from tam.manifest import validated
    rows=validated(cfg)
    from tam.training import train_round,alignment_noise,benchmark,device_for
    if a.command=='benchmark':benchmark(rows,a.rounds,a.models,cfg,a.devices);return
    device=device_for(a.device)
    if a.command in ('train','all'):
        names=VARIANTS+BASELINES if 'all' in a.models else a.models
        for outer in a.rounds:
            for name in names:train_round(rows,outer,name,cfg,device,a.fixed_config)
    if a.command in ('alignment','noise'):alignment_noise(rows,a.rounds,cfg,device,a.command)
    if a.command=='all':
        if set(names)!=set(VARIANTS+BASELINES) or sorted(set(a.rounds))!=[1,2,3]:
            print('Partial train request: use standalone commands for remaining experiments.');return
        from tam.physical import self_spectra,paderborn
        self_spectra(cfg,True,1);paderborn(cfg)
        for name in ('alignment','noise'):alignment_noise(rows,a.rounds,cfg,device,name)
        # The GPU benchmark is required for the full paper; CPU-only systems still support separate CPU timing.
        benchmark(rows,a.rounds,('T-A-MLP',)+BASELINES,cfg,['cuda','cpu'] if device.type=='cuda' else ['cpu'])
        from tam.report import summarize
        summarize(cfg)


if __name__=='__main__':main()
