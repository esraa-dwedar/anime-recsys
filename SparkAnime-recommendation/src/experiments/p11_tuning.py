def tuning_grid(name):
 b=BASE_CONFIG[name]
 if name=='Popularity': changes=[{'strategy':v} for v in ['mean','bayesian']]
 elif name=='Item CF': changes=[{'neighbors':v} for v in [10,20,100]]+[{'similarity':'pearson'},{'support':5},{'support':10},{'shrinkage':3.},{'shrinkage':25.}]
 elif name=='ALS':changes=[{'rank':v} for v in [10,20,50,100]]+[{'reg':v} for v in [.01,.05]]+[{'iterations':v} for v in [5,20]]
 else:changes=[{'features':v} for v in ['genre','genre_type']]+[{'dim':v} for v in [256,512]]+[{'weight':'uniform'}]
 if PROFILE=='smoke': changes=changes[:1]
 if PROFILE=='development': changes=changes[:3] if name in ['Item CF','ALS'] else changes[:3]
 return [b]+[dict(b,**x) for x in changes if dict(b,**x)!=b]

# Set RESUME_TUNING_IN_MEMORY=True only in the same, unchanged live session.
# A fresh notebook run recomputes every trial; a resumed run skips completed configurations only.
_previous_tune = list(globals().get('TUNE', [])) if globals().get('RESUME_TUNING_IN_MEMORY', False) else []
TUNE=[];SELECTED={}
RESUME_TUNING_IN_MEMORY=False
# Same deterministic tuning subset for all models; final refit always uses all train+validation.
tune_train=persist(sample_target(tr,TUNING_TRAIN_LIMIT if PROFILE=='full' else None,tr.count()))
tune_n=tune_train.count();print('Tuning training records:',tune_n)
for name in MODELS:
 trials=tuning_grid(name) if RUN_TUNING else [BASE_CONFIG[name]]
 best=None
 for i,cfg in enumerate(trials):
  previous=next((r for r in _previous_tune if r.get('status')=='ok' and r.get('model')==name and r.get('trial')==i and r.get('training_records')==tune_n and json.loads(r['config'])==cfg and math.isfinite(float(r['ndcg']))),None)
  if previous is not None:
   row=dict(previous); TUNE.append(row); print('Reusing completed validation trial:',name,i,row['ndcg'])
   if best is None or row['ndcg']>best[0]+1e-12: best=(row['ndcg'],cfg)
   records_table(TUNE,'tuning_results'); continue
  trialdir=OUT/'checkpoints'/f'tune_{name.replace(chr(32),chr(95))}_{i}';trialdir.mkdir(parents=True,exist_ok=True)
  spark.sparkContext.setCheckpointDir(str(trialdir))
  try:
   m,fit_s=fit(name,tune_train,cfg)
   sc,score_s=timed(lambda:stable(score(m,val_cand)))
   per,_=ranking_eval(sc); row=next(r for r in ranking_summary(per) if r['k']==10)
   row.update(model=name,trial=i,training_records=tune_n,config=json.dumps(cfg,sort_keys=True),fit_seconds=fit_s,score_seconds=score_s,status='ok')
   TUNE.append(row);print(name,i,row['ndcg'],cfg)
   if best is None or row['ndcg']>best[0]+1e-12: best=(row['ndcg'],cfg)
   del m,sc,per;gc.collect()
  except Exception as exc:
   error_file=OUT/'logs'/f'tuning_error_{name.replace(chr(32),chr(95))}_{i}.txt'
   error_file.write_text(traceback.format_exc())
   TUNE.append(dict(model=name,trial=i,training_records=tune_n,config=json.dumps(cfg),status='failed',error=str(exc)[:2000],error_log=str(error_file)));print('Trial failed:',name,i,str(exc)[:800])
  finally:
   spark.sparkContext.setCheckpointDir(str(OUT/'checkpoints'));shutil.rmtree(trialdir,ignore_errors=True)
  records_table(TUNE,'tuning_results')
 if best is None:
  errors=[r.get('error','unknown') for r in TUNE if r['model']==name and r['status']=='failed']
  first_error=errors[0] if errors else 'unknown'
  raise RuntimeError(f'All {name} validation trials failed. First error: {first_error}. See logs directory for full traces.')
 SELECTED[name]=best[1]
if tune_train is not tr:tune_train.unpersist()
jsonsave('models/selected_configs.json',SELECTED)
for name,fig in [('ALS','F15'),('Item CF','F16'),('Content','F17')]:
 rows=[r for r in TUNE if r['model']==name and r['status']=='ok'];bar(fig,[str(r['trial']) for r in rows],[r['ndcg'] for r in rows],'Validation NDCG@10',name+' tuning (trial IDs in CSV)')
event('P11','executed' if RUN_TUNING else 'baseline_only',trials=len(TUNE),failed=sum(r['status']=='failed' for r in TUNE))
