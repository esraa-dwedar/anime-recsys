# Extended learning curves: fresh refits, no invented epoch history. Validation only.
CURVE_ROWS=[]; ALS_CURVE=[]
if RUN_LEARNING_CURVES:
 # Fixed validation cohort and candidate pool; nested subsets of original training data.
 base_count=tr.count();curve_max=min(base_count,250000 if PROFILE=='full' else 100000 if PROFILE=='development' else 10000)
 curve_targets=sorted(set(max(1000,int(curve_max*f)) for f in [.2,.5,1.]))
 curve_users=cohort(va,min(CFG['tune_users'],100));curve_val=candidates(tr,va,curve_users,negatives=min(CFG['negatives'],150))
 # Train rating probe sampled deterministically; for CF/content it is in-sample fit, not holdout.
 train_probe_base=tr.join(curve_users,'user_id','left_semi');valid_probe=va.join(curve_users,'user_id','left_semi')
 def curve_eval(name,cfg,training,records,stage,coordinate):
  m,fit_s=fit(name,training,cfg)
  r=rating_eval(score(m,valid_probe));train_probe=train_probe_base.join(training.select(*KEY),KEY,'left_semi');r_train=rating_eval(score(m,train_probe))
  pp,_=ranking_eval(score(m,curve_val));rr=next(x for x in ranking_summary(pp) if x['k']==10)
  return dict(model=name,stage=stage,coordinate=coordinate,training_records=records,fit_seconds=fit_s,train_probe_n=r_train['rating_n'],train_rmse=r_train['rmse'],train_mae=r_train['mae'],validation_rmse=r['rmse'],validation_mae=r['mae'],validation_precision=rr['precision'],validation_recall=rr['recall'],validation_ndcg=rr['ndcg'],validation_coverage=r['native_rating_coverage'],status='ok')
 for target in curve_targets:
  subset=persist(sample_target(tr,target,base_count));n=subset.count()
  try:
   for name in MODELS:
    try:
     with checkpoint_scope(f'learning_{target}_{name.replace(" ","_")}'):
      CURVE_ROWS.append(curve_eval(name,SELECTED[name],subset,n,'data_size',target))
    except Exception as e:CURVE_ROWS.append(dict(model=name,coordinate=target,training_records=n,status='failed',error=str(e)[:600]))
    records_table(CURVE_ROWS,'learning_curves');gc.collect()
  finally:subset.unpersist()
 # Independently refit at each iteration limit on one fixed small subset; not online epoch logs.
 subset=persist(sample_target(tr,min(curve_max,100000),base_count));n=subset.count();cfg=SELECTED['ALS'];iters=sorted(set([1,3,5,cfg['iterations']]))
 try:
  for it in iters:
   try:
    with checkpoint_scope(f'als_iter_{it}'):
     ALS_CURVE.append(curve_eval('ALS',dict(cfg,iterations=it),subset,n,'iteration_budget',it))
   except Exception as e:ALS_CURVE.append(dict(model='ALS',coordinate=it,training_records=n,status='failed',error=str(e)[:600]))
   records_table(ALS_CURVE,'als_iteration_curves');gc.collect()
 finally:subset.unpersist()
