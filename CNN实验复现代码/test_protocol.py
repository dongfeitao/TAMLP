"""Protocol checks using generated tensors only."""
import contextlib
import io
from pathlib import Path
import uuid
import shutil

@contextlib.contextmanager
def scratch():
    folder=ROOT/uuid.uuid4().hex
    folder.mkdir()
    try:yield folder
    finally:shutil.rmtree(folder)

import torch
import numpy as np

from tam.common import config, ROOT, save_json
from tam.training import configs, fit_final, time_inference, cpu_name
from tam.report import validate_timing, summarize
from tam.evolution import SIZE, constrain, half_step, sample_diagonal


def main():
    torch.set_num_threads(1)
    cfg=config(ROOT/'config/paper.json')
    assert len(configs(cfg,False))==50
    assert np.allclose(half_step(np.array([-.7,0,.7]),.3),[-.5,0,.5])
    assert np.allclose(constrain([-.7,0,.7],.3),[-.3,0,.3])
    assert np.array_equal(sample_diagonal([np.arange(4)],np.random.default_rng(42)),np.arange(4))
    dev=torch.device('cpu')
    x=torch.rand(10,4,1024)
    y=torch.arange(10)%5
    data=torch.utils.data.TensorDataset(x,y,y,y,y,y)
    vector=np.full(SIZE,.3,dtype=np.float32)
    vector[0]=64
    model,_=fit_final('A-MLP',data,dict(cfg,epochs=1,batch_size=2),dev,vector)
    assert model.width==64 and all((p.abs()<=.3).all() for p in model.head.input.parameters())
    data=torch.utils.data.TensorDataset(torch.rand(1100,4),torch.zeros(1100),torch.arange(1100))
    with scratch() as temp:
        cfg['output']=Path(temp)
        for outer in (1,2,3):
            root=Path(temp)/f'outer{outer}'
            result=time_inference(torch.nn.Linear(4,5),data,cfg,dev)
            result.update(model='T-A-MLP',outer=outer,device='cpu',precision='FP32',hardware=cpu_name(),
                          protocol_version=cfg['protocol_version'],training_batch_size=32,training_epochs=100,
                          training_h=1.0,run_key=str(outer),test_key=str(outer))
            save_json(root/'benchmark/T-A-MLP/cpu.json',result)
            save_json(root/'T-A-MLP/run.json',{'key':str(outer)})
            validate_timing(result,cfg,'T-A-MLP','cpu',outer)
            try:
                validate_timing(dict(result,samples_s=result['samples_s']*1.01),cfg,'T-A-MLP','cpu',outer)
            except ValueError:pass
            else:raise AssertionError('Invalid throughput accepted')
        with contextlib.redirect_stdout(io.StringIO()):summarize(cfg)
        assert (Path(temp)/'tables/Table9.csv').is_file()
    print('Protocol checks passed.')


if __name__=='__main__':main()
