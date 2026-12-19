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


class Evaluator:
    def __init__(self,folds,cfg,device):
        self.cfg=cfg
        self.folds=[(model.eval().to(device),features.to(device),labels.to(device)) for model,features,labels in folds]

    @torch.no_grad()
    def __call__(self,vector):
        acc=[]
        for model,x,y in self.folds:
            install(model,vector,self.cfg)
            correct=0
            for z,t in zip(x.split(2048),y.split(2048)):
                correct+=int((model.head(z,model.width).argmax(1)==t).sum().item())
            acc.append(correct/len(y))
        accuracy=float(np.mean(acc))
        width=decode(vector,self.cfg['widths'])[0]
        return 1-accuracy+self.cfg['width_penalty']*width/256,accuracy


def search(evaluate,cfg,method,output):
    rng=np.random.default_rng(cfg['seed'])
    widths=cfg['widths'];bound=cfg['bound'];population=cfg['population'];budget=cfg['candidate_evaluations']
    if budget<population or population<2:raise ValueError('Search budget must cover initial population.')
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
    elites=[(members[i].copy(),scores[i]) for i in np.argsort(scores)[:min(5,population)]]
    q=np.mean([x for x,_ in elites],axis=0)
    while len(history)<budget:
        count=min(population,budget-len(history))
        if method=='random':
            for _ in range(count):score(random_vector())
        elif method=='alpha':
            if rng.random()<.5:
                diagonal=np.ones(SIZE,dtype=np.float32);diagonal[0]=128
                q=.6*q+.4*diagonal
            else:
                weights=1/(np.asarray([s for _,s in elites])+1e-8);weights/=weights.sum()
                q=np.sum(np.stack([x for x,_ in elites])*weights[:,None],axis=0)
            # Generate the entire offspring batch using the current population (Eq. 2).
            offspring=[]
            for _ in range(count):
                parent,z,u=rng.integers(0,population,size=3)
                candidate=q+cfg['alpha']*rng.standard_normal(SIZE)+cfg['theta']*(members[z]+members[parent]-q-members[u])
                candidate[0]=min(widths,key=lambda n:abs(n-candidate[0]))
                tail=candidate[1:]
                tail=np.where(tail>bound,(tail+bound)/2,tail)
                tail=np.where(tail<-bound,(tail-bound)/2,tail)
                candidate[1:]=np.clip(tail,-bound,bound)
                offspring.append((parent,candidate.astype(np.float32)))
            for parent,candidate in offspring:
                fit=score(candidate)
                if fit<=scores[parent]:members[parent],scores[parent]=candidate,fit
            i=int(np.argmin(scores));elites=elites[1:]+[(members[i].copy(),scores[i])]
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
