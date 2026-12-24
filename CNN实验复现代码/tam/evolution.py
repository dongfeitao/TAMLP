"""Offline input-layer search, adapted from the author's AlphaEvolutionFull."""
import time

import numpy as np
import torch

from .common import write_csv

SIZE=1+256*128+256


def decode(vector,widths):
    return min(widths,key=lambda n:abs(n-float(vector[0]))),vector[1:1+256*128].reshape(256,128),vector[1+256*128:]


def install(model,vector,cfg):
    width,w,b=decode(vector,cfg['widths'])
    model.width=width
    with torch.no_grad():
        model.head.input.weight.copy_(torch.as_tensor(w,device=model.head.input.weight.device))
        model.head.input.bias.copy_(torch.as_tensor(b,device=model.head.input.bias.device))


def half_step(x,bound):
    return np.where(x>bound,(x+bound)*.5,np.where(x<-bound,(x-bound)*.5,x))


def constrain(x,bound):
    # Eq. 6 converges to the boundary from outside. Stop at float32 precision.
    x=np.asarray(x,dtype=np.float32)
    if not np.isfinite(x).all() or bound<=0:raise ValueError('Invalid candidate')
    limit=np.float32(bound)
    while np.any(np.abs(x)>limit):
        y=half_step(x,limit)
        stalled=(x==y)&(np.abs(x)>limit)
        y[stalled]=np.copysign(limit,x[stalled])
        x=y
    return x


def sample_diagonal(members,rng):
    # Draw rows of A with replacement. Only the diagonal is needed.
    columns=np.arange(len(members[0]))
    rows=rng.integers(len(members),size=len(columns))
    return np.asarray(members)[rows,columns]


def step_accumulated(optimizer,batches,bound=None):
    """Average accumulated mini-batch gradients before an Adam update."""
    for group in optimizer.param_groups:
        for param in group['params']:
            if param.grad is not None:
                param.grad.div_(batches)
    optimizer.step()
    if bound is not None:
        with torch.no_grad():
            for group in optimizer.param_groups:
                for p in group['params']:
                    p.clamp_(-bound,bound)
    optimizer.zero_grad(set_to_none=True)


class Evaluator:
    """Train only the candidate input layer, then score on the held-out fold."""
    def __init__(self,folds,cfg,device):
        self.cfg=cfg
        self.folds=[]
        for model,train_x,train_y,val_x,val_y in folds:
            model.head.eval().to(device)
            for name,param in model.head.named_parameters():
                param.requires_grad_(name.startswith('input.'))
            self.folds.append((model,train_x.to(device),train_y.to(device),
                               val_x.to(device),val_y.to(device)))

    def fit_candidate(self,model,features,labels):
        optimizer=torch.optim.Adam(model.head.input.parameters(),lr=self.cfg['learning_rate'],
                                   weight_decay=self.cfg['weight_decay'])
        scheduler=torch.optim.lr_scheduler.StepLR(optimizer,self.cfg['scheduler_step'],
                                                   self.cfg['scheduler_gamma'])
        generator=torch.Generator().manual_seed(self.cfg['seed'])
        loss_fn=torch.nn.CrossEntropyLoss()
        update_frequency=self.cfg['mlp_update_frequency']
        for _ in range(self.cfg['candidate_epochs']):
            indices=torch.randperm(len(labels),generator=generator)
            optimizer.zero_grad(set_to_none=True)
            accumulated=0
            for batch in indices.split(self.cfg['batch_size']):
                batch=batch.to(labels.device)
                factors=torch.empty(len(batch),dtype=features.dtype).uniform_(.9,1.1,generator=generator)
                logits=model.head(features[batch]*factors.to(labels.device).unsqueeze(1),model.width)
                loss_fn(logits,labels[batch]).backward()
                accumulated+=1
                if accumulated==update_frequency:
                    step_accumulated(optimizer,accumulated,self.cfg['bound'])
                    accumulated=0
            if accumulated:
                step_accumulated(optimizer,accumulated,self.cfg['bound'])
            scheduler.step()

    def __call__(self,vector):
        acc=[]
        for model,train_x,train_y,val_x,val_y in self.folds:
            # Each candidate starts from its own input weights. Hidden/output
            # parameters and the two disjoint feature sets stay fixed.
            install(model,vector,self.cfg)
            self.fit_candidate(model,train_x,train_y)
            correct=0
            with torch.no_grad():
                for z,t in zip(val_x.split(2048),val_y.split(2048)):
                    correct+=int((model.head(z,model.width).argmax(1)==t).sum().item())
            acc.append(correct/len(val_y))
        accuracy=float(np.mean(acc))
        width=decode(vector,self.cfg['widths'])[0]
        return 1-accuracy+self.cfg['width_penalty']*width/256,accuracy


def search(evaluate,cfg,method,output):
    rng=np.random.default_rng(cfg['seed'])
    widths=cfg['widths'];bound=cfg['bound'];population=cfg['population'];budget=cfg['candidate_evaluations']
    if budget<population or population<2:raise ValueError('Search budget must cover initial population.')
    if budget!=population*(cfg['generations']+1):
        raise ValueError('Evaluation budget must equal the initial population plus all evolutionary generations.')
    def random_vector():
        x=rng.uniform(-bound,bound,SIZE).astype(np.float32)
        x[0]=rng.choice(widths)
        return x
    start=time.perf_counter();members=[random_vector() for _ in range(population)]
    scores=[];history=[];best=None;best_score=float('inf');best_acc=0
    def score(x):
        nonlocal best,best_score,best_acc
        fitness,accuracy=evaluate(x)
        if fitness<best_score:
            best=x.copy();best_score=float(fitness);best_acc=float(accuracy)
        history.append({'evaluation':len(history)+1,'fitness':fitness,'validation_accuracy':accuracy,
                        'best_fitness':best_score,'best_validation_accuracy':best_acc,'best_width':int(best[0])})
        return float(fitness)
    for member in members:scores.append(score(member))
    elites=[(members[i].copy(),scores[i]) for i in np.argsort(scores)[:min(cfg['elite_count'],population)]]
    qb=np.mean([x for x,_ in elites],axis=0)
    while len(history)<budget:
        count=min(population,budget-len(history))
        if method=='random':
            for _ in range(count):score(random_vector())
        elif method=='alpha':
            if rng.random()<.5:
                diagonal=sample_diagonal(members,rng)
                db=cfg['path_memory']
                qb=db*qb+(1-db)*diagonal
                q=qb
            else:
                # Eq. (5): normalize the fitness values themselves.
                weights=np.asarray([s for _,s in elites],dtype=np.float64)
                weights=weights/weights.sum() if weights.sum()>0 else np.full_like(weights,1/len(weights))
                q=np.sum(np.stack([x for x,_ in elites])*weights[:,None],axis=0)
            # Generate the entire offspring batch using the current population (Eq. 2).
            offspring=[]
            for _ in range(count):
                parent,z,u=rng.integers(0,population,size=3)
                candidate=q+cfg['alpha']*rng.standard_normal(SIZE)+cfg['theta']*(members[z]+members[parent]-q-members[u])
                candidate[0]=min(widths,key=lambda n:abs(n-candidate[0]))
                candidate[1:]=constrain(candidate[1:],bound)
                offspring.append((parent,candidate.astype(np.float32)))
            for parent,candidate in offspring:
                fit=score(candidate)
                if fit<=scores[parent]:members[parent],scores[parent]=candidate,fit
            elites=[(members[i].copy(),scores[i]) for i in np.argsort(scores)[:len(elites)]]
        else:raise ValueError(method)
        if len(history)%500==0 or len(history)==budget:
            print(f'{method}: {len(history)}/{budget}, best fitness {best_score:.6f}',flush=True)
    elapsed=time.perf_counter()-start
    if output is not None:
        output.mkdir(parents=True,exist_ok=True)
        write_csv(output/'search_history.csv',history)
        np.save(output/'candidate.npy',best)
    summary={'method':method,'complete_evaluations':budget,'search_seconds':elapsed,'best_width':int(best[0])}
    for fraction in (.25,.5,.75,1):
        i=max(0,int(np.ceil(budget*fraction))-1)
        summary[f'fitness_{int(fraction*100)}']=history[i]['best_fitness']
    return best,summary
