"""Isolated spatial five-fold TabPFN81 OOF for 414 excluded water units.

No administrative CV, feature explanation, grading or legacy-mainline writes.
"""
import argparse
import gc
import hashlib
import importlib.metadata
import json
import os
from pathlib import Path
import time

os.environ.setdefault('TABPFN_DISABLE_TELEMETRY','1')
import numpy as np
import pandas as pd

ROOT=Path(__file__).resolve().parents[2]
CHECKPOINT_SHA='cf8c519c01eaf1613ee91239006d57b1c806ff5f23ac1aeb1315ba1015210e49'


def sha(path):
    h=hashlib.sha256()
    with Path(path).open('rb') as f:
        for block in iter(lambda:f.read(1024*1024),b''):h.update(block)
    return h.hexdigest()


def write_json(path,value):
    Path(path).write_text(json.dumps(value,indent=2,ensure_ascii=False,allow_nan=False),encoding='utf-8')


def check(features):
    manifest=json.loads((features/'manifest.json').read_text(encoding='utf-8'))
    assert manifest['complete'] and manifest['ready_for_training'] and manifest['spatial_only']
    for name,digest in manifest['files'].items():
        if sha(features/name)!=digest:raise ValueError('Feature fingerprint differs: '+name)
    schema=json.loads((features/'schema.json').read_text(encoding='utf-8'))
    assert len(schema['features'])==81 and len(set(schema['features']))==81
    assert not set(['elevation_mean','slope_mean','area']) & set(schema['features'])
    assert {'mean_elevation','mean_slope','log1p_valid_pixels','has_valid_pixels'}.issubset(schema['features'])
    plans=json.loads((features/'contexts.json').read_text(encoding='utf-8'))
    packets={}
    for outer in range(5):
        with np.load(features/f'spatial/fold{outer}/features81.npz',allow_pickle=False) as z:
            d={k:z[k] for k in z.files}
        ids,y,fold=d['unit_id'],d['y'],d['fold']
        assert d['x'].shape==(25525,81) and len(np.unique(ids))==25525 and y.sum()==661
        assert set(np.unique(fold))==set(range(5)) and set(np.unique(y))=={0,1}
        assert np.isfinite(d['area']).all() and (d['area']>0).all() and not np.isinf(d['x']).any()
        ids_expected=np.array(plans[str(outer)],dtype=int)
        assert len(ids_expected)==4000 and len(np.unique(ids_expected))==4000
        keep=pd.Index(ids).get_indexer(ids_expected)
        assert (keep>=0).all() and (fold[keep]!=outer).all()
        assert set(ids[(fold!=outer)&(y==1)]).issubset(ids_expected)
        for k in packets:
            assert np.array_equal(ids,packets[k]['unit_id']) and np.array_equal(y,packets[k]['y'])
            assert np.array_equal(fold,packets[k]['fold'])
        d['keep']=keep;packets[outer]=d
        print('CHECK fold',outer,'test',int((fold==outer).sum()),'positive/context',int(y[keep].sum()),'background/member',int(y[keep].sum())*3,flush=True)
    return schema,packets


def preprocessing(x):
    finite=np.isfinite(x);count=finite.sum(axis=0)
    mean=np.divide(np.where(finite,x,0).sum(axis=0,dtype='float64'),count,out=np.zeros(x.shape[1]),where=count>0)
    filled=np.where(finite,x,mean)
    std=filled.std(axis=0);std[std<1e-6]=1
    return mean,std


def transformed(x,mean,std):
    return ((np.where(np.isfinite(x),x,mean)-mean)/std).astype('float32')


def subsets(y,fold):
    pos=np.flatnonzero(y==1);neg=np.flatnonzero(y==0)
    assert len(pos)>0 and len(neg)>=3*len(pos)
    rng=np.random.default_rng(42000+fold)
    plan=[np.sort(np.concatenate([pos,rng.choice(neg,3*len(pos),replace=False)])).tolist() for _ in range(8)]
    for indices in plan:
        assert int(y[indices].sum())==len(pos) and len(indices)==4*len(pos)
    return plan


def environment(args):
    versions={k:importlib.metadata.version(k) for k in ['numpy','pandas','scikit-learn','torch','tabpfn']}
    if versions['tabpfn']!='8.5.0':raise ValueError('Expected TabPFN 8.5.0, found '+versions['tabpfn'])
    if sha(args.model_path)!=CHECKPOINT_SHA:raise ValueError('Model checkpoint differs from original experiment')
    import torch
    if args.device=='cuda':
        if not torch.cuda.is_available():raise RuntimeError('CUDA unavailable; activate GPU environment')
        print('GPU',torch.cuda.get_device_name(0),'free/total bytes',torch.cuda.mem_get_info(),flush=True)
    print('ENV',versions,flush=True)
    return versions


def make_model(args,outer,y):
    from tabpfn import TabPFNClassifier
    return TabPFNClassifier(device=args.device,random_state=42+outer,
        model_path=str(args.model_path.resolve()),n_estimators=8,fit_mode='fit_preprocessors',
        balance_probabilities=False,ignore_pretraining_limits=True,
        inference_config={'SUBSAMPLE_SAMPLES':subsets(y,outer)})


def fold_metrics(frame):
    from sklearn.metrics import roc_auc_score,average_precision_score
    return {'units':len(frame),'positives':int(frame.label.sum()),
            'auc':float(roc_auc_score(frame.label,frame.score)),
            'ap':float(average_precision_score(frame.label,frame.score))}


def run(args,schema,packets):
    versions=environment(args)
    config={'version':'new95_spatial81_v1','feature_manifest_sha256':sha(args.features/'manifest.json'),
        'checkpoint_sha256':CHECKPOINT_SHA,'versions':versions,'device':args.device,'members':8,
        'ratio':'1:3','candidate_context':4000,'seed':42,'external_preprocessing':'4000 outer-training context only',
        'runner_sha256':sha(Path(__file__)),'predict_batch':args.predict_batch}
    if args.action=='run':
        if args.out.exists():
            if not args.resume or not (args.out/'config.json').exists() or json.loads((args.out/'config.json').read_text(encoding='utf-8'))!=config:
                raise ValueError('Existing output: --resume requires identical source/config/data/environment')
        else:
            args.out.mkdir(parents=True);write_json(args.out/'config.json',config)
    for outer in args.folds:
        d=packets[outer];keep=d['keep'];test=np.flatnonzero(d['fold']==outer)
        job=args.out/f'fold{outer}'
        if args.action=='run' and (job/'DONE.json').exists():
            done=json.loads((job/'DONE.json').read_text())
            for name,digest in done['files'].items():
                assert sha(job/name)==digest
            print('SKIP completed fold',outer,flush=True);continue
        mean,std=preprocessing(d['x'][keep])
        x=transformed(d['x'][keep],mean,std);tx=transformed(d['x'][test],mean,std)
        y=d['y'][keep]
        if args.action=='smoke':tx=tx[:min(8,len(tx))]
        model=make_model(args,outer,y)
        started=time.monotonic()
        try:
            print('FIT fold',outer,'context',len(y),'member positives/background',int(y.sum()),int(y.sum())*3,flush=True)
            model.fit(x,y)
            positive=np.flatnonzero(np.asarray(model.classes_)==1)
            assert len(positive)==1
            chunks=[]
            for start in range(0,len(tx),args.predict_batch):
                chunks.append(model.predict_proba(tx[start:start+args.predict_batch])[:,positive[0]])
                if start==0 or (start//args.predict_batch+1)%20==0:
                    print('PREDICT fold',outer,min(start+args.predict_batch,len(tx)),'/',len(tx),'seconds',round(time.monotonic()-started,1),flush=True)
            p=np.concatenate(chunks).astype(float)
            assert len(p)==len(tx) and np.isfinite(p).all() and ((p>=0)&(p<=1)).all()
        finally:
            del model;gc.collect()
            if args.device=='cuda':
                import torch
                torch.cuda.empty_cache()
        if args.action=='smoke':
            print('PASS native eight-member 1:3 GPU smoke; no OOF output generated',flush=True)
            return
        frame=pd.DataFrame({'unit_id':d['unit_id'][test],'score':p,'label':d['y'][test],
            'fold':outer,'area_m2':d['area'][test],'reference_month':d['reference_month'][test]})
        job.mkdir(exist_ok=True)
        frame.to_csv(job/'predictions.csv',index=False)
        np.savez_compressed(job/'preprocessing.npz',mean=mean,std=std)
        plan=subsets(y,outer)
        write_json(job/'context.json',{'candidate_ids':d['unit_id'][keep].tolist(),
            'member_ids':[d['unit_id'][keep][indices].tolist() for indices in plan]})
        metrics=fold_metrics(frame);metrics['elapsed_seconds']=time.monotonic()-started
        write_json(job/'metrics.json',metrics)
        write_json(job/'DONE.json',{'files':{name:sha(job/name) for name in ['predictions.csv','preprocessing.npz','context.json','metrics.json']}})
        print('DONE fold',outer,metrics,flush=True)
    if all((args.out/f'fold{f}/DONE.json').exists() for f in range(5)):
        frames=[]
        for f in range(5):
            job=args.out/f'fold{f}'
            done=json.loads((job/'DONE.json').read_text())
            for name,digest in done['files'].items():assert sha(job/name)==digest
            frames.append(pd.read_csv(job/'predictions.csv'))
        oof=pd.concat(frames).sort_values('unit_id').reset_index(drop=True)
        assert len(oof)==25525 and oof.unit_id.is_unique and oof.label.sum()==661
        assert np.array_equal(oof.unit_id.to_numpy(),packets[0]['unit_id'])
        assert np.array_equal(oof.fold.to_numpy(),packets[0]['fold'])
        oof.to_csv(args.out/'oof_scores.csv',index=False)
        write_json(args.out/'oof_metrics.json',fold_metrics(oof))
        population=pd.read_csv(args.features/'population_all.csv')
        full=population[['unit_id','station','new_excluded','change']].merge(oof,on='unit_id',how='left',validate='one_to_one')
        assert full.score.isna().sum()==414 and full.loc[full.new_excluded.eq(1),'score'].isna().all()
        full.to_csv(args.out/'full_population_scores.csv',index=False)
        write_json(args.out/'COMPLETE.json',{'modeled_units':25525,'excluded_null_scores':414,'positive_units':661,
            'oof_sha256':sha(args.out/'oof_scores.csv'),'metrics':fold_metrics(oof)})
        print('COMPLETE',args.out/'oof_scores.csv',flush=True)


def main():
    p=argparse.ArgumentParser(description=__doc__)
    p.add_argument('action',choices=['check','smoke','run'])
    p.add_argument('--features',type=Path,default=ROOT/'features/new95_spatial81_20261130')
    p.add_argument('--model-path',type=Path,default=ROOT/'models/tabpfn/tabpfn-v2-classifier-finetuned-zk73skhh.ckpt')
    p.add_argument('--out',type=Path,default=ROOT/'results/new95_spatial81_1to3_s42_20261130')
    p.add_argument('--device',choices=['cuda','cpu'],default='cuda')
    p.add_argument('--predict-batch',type=int,default=32)
    p.add_argument('--folds',type=int,nargs='+',default=[0,1,2,3,4])
    p.add_argument('--resume',action='store_true')
    args=p.parse_args()
    if not set(args.folds).issubset(range(5)) or len(set(args.folds))!=len(args.folds) or args.predict_batch<1:raise ValueError('Invalid folds/batch')
    schema,packets=check(args.features)
    if args.action!='check':run(args,schema,packets)
    else:print('PASS complete spatial81 input validation',flush=True)


if __name__=='__main__':main()
