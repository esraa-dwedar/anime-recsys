# Comprehensive model-by-metric tables and research-style evaluation figures.
from IPython.display import display, Markdown
# Add MRR, F1, long-tail share, and per-rating residual diagnostics on the existing test outputs.
RANK_FULL=[];ERR_BINS=[];RESIDUAL=[];LONGTAIL=[]
for name in MODELS:
 per=FINAL_PER[name];top=FINAL_RANK[name];pred=FINAL_RATING[name]
 for k in KS:
  first=top.filter((F.col('position')<=k)&(F.col('relevant')==1)).groupBy('user_id').agg((1./F.min('position')).alias('rr'))
  p=per.filter(F.col('k')==k).join(first,'user_id','left').fillna(0,subset=['rr']).withColumn('f1',F.when(F.col('precision')+F.col('recall')>0,2*F.col('precision')*F.col('recall')/(F.col('precision')+F.col('recall'))).otherwise(0.))
  a=p.agg(F.avg('rr').alias('mrr'),F.avg('f1').alias('f1'),F.stddev('ndcg').alias('ndcg_std'),F.expr('percentile_approx(ndcg,0.5)').alias('ndcg_median')).first().asDict()
  RANK_FULL.append(dict(next(r for r in SUMMARY if r['model']==name and r['k']==k),**a))
 err=pred.withColumn('error',F.col('prediction')-F.col('rating'));bins=err.groupBy(F.round('rating').cast('int').alias('rating')).agg(F.count('*').alias('n'),F.avg('prediction').alias('mean_prediction'),F.avg('error').alias('bias'),F.avg(F.abs('error')).alias('mae'),F.sqrt(F.avg(F.col('error')**2)).alias('rmse'))
 ERR_BINS.extend(dict(model=name,**r.asDict()) for r in bins.collect());res=err.groupBy((F.floor(F.col('error')*2)/2).alias('bin')).count();RESIDUAL.extend(dict(model=name,**r.asDict()) for r in res.collect())
 stats=FINAL_MODELS['Popularity']['stats'];cut=stats.approxQuantile('pop_count',[.8],.01)[0];lt=top.filter('position<=10').select(*KEY,'position').join(stats.select('anime_id','pop_count'),'anime_id','left').fillna(0,subset=['pop_count']);a=lt.agg(F.avg((F.col('pop_count')<=cut).cast('double')).alias('tail_share'),F.avg('pop_count').alias('mean_popularity')).first().asDict();LONGTAIL.append(dict(model=name,tail_threshold=cut,**a))
records_table(RANK_FULL,'ranking_metrics_all_k');records_table(ERR_BINS,'rating_error_by_level');records_table(RESIDUAL,'residual_distribution');records_table(LONGTAIL,'long_tail_recommendations')
# Wide comparison includes every aggregate metric, preserving its scope in the column name.
ALL=[]
for name in MODELS:
 row={'model':name};reg=next(r for r in REG if r['model']==name);row.update({k:v for k,v in reg.items() if k!='model'});row.update({k:v for k,v in next(r for r in COMMON if r['model']==name).items() if k!='model'});row.update({k:v for k,v in next(r for r in PERF if r['model']==name).items() if k!='model'})
 for k in KS:
  r=next(r for r in RANK_FULL if r['model']==name and r['k']==k);row.update({f'{x}@{k}':v for x,v in r.items() if x not in ['model','k']})
 for group in [EXTRA,LONGTAIL]:
  for r in group:
   if r['model']==name:row.update({x:v for x,v in r.items() if x not in ['model','users','ndcg','hit_rate','map']})
 ALL.append(row)
records_table(ALL,'all_metrics_wide')
# Relative comparisons and winner per metric. Counts and dispersion are descriptive, not scored as "better".
LOWER={'rmse','mae','native_rmse','native_mae','common_rmse','common_mae','fit_seconds','ranking_score_seconds','rating_score_seconds'};HIGHER={'native_rating_coverage','catalog_coverage','intra_list_diversity','novelty','tail_share','mean_distinct_genres','unique_items'}|{f'{x}@{k}' for k in KS for x in ['precision','recall','ndcg','hit_rate','map','mrr','f1','list_fill','native_candidate_coverage','native_topk_coverage']}
COMPARISONS=[];WIN=[]
for metric in sorted(LOWER|HIGHER):
 vals=[(r['model'],r.get(metric)) for r in ALL if isinstance(r.get(metric),(float,int)) and math.isfinite(r[metric])]
 if not vals:continue
 ascending=metric in LOWER;base=next((v for m,v in vals if m=='Popularity'),None);ordered=sorted(vals,key=lambda x:x[1],reverse=not ascending);best=ordered[0][1]
 WIN.append(dict(metric=metric,direction='lower' if ascending else 'higher',winners=' | '.join(m for m,v in ordered if abs(v-best)<1e-12),value=best))
 for model,v in vals:
  delta=(base-v if ascending else v-base) if base is not None else None
  COMPARISONS.append(dict(metric=metric,model=model,value=v,baseline=base,improvement=delta,relative_improvement_pct=100*delta/abs(base) if base and delta is not None else None,rank=1+sum((a<v if ascending else a>v) for _,a in vals)))
records_table(COMPARISONS,'metric_by_metric_comparison');records_table(WIN,'metric_winners_all')
# Compare validation/test as separate stages (different training size and cohorts, not a generalization gap).
records_table([dict(model=m,validation_ndcg=max(r['ndcg'] for r in TUNE if r['model']==m and r['status']=='ok'),test_ndcg=next(r['ndcg'] for r in MAIN if r['model']==m)) for m in MODELS],'validation_test_stage_comparison')
# Grouped metric figures, all based on measured values.
def model_bars(name,keys,labels,title):
 x=np.arange(len(keys));plt.figure(figsize=(max(7,len(keys)*1.3),4.7));w=.18
 for j,m in enumerate(MODELS):
  r=next(r for r in ALL if r['model']==m);plt.bar(x+(j-1.5)*w,[r.get(key,float('nan')) if r.get(key) is not None else float('nan') for key in keys],w,label=m,color=COLORS[m])
 plt.xticks(x,labels,rotation=20,ha='right');plt.title(title);plt.legend(ncol=2);finish_fig(name)
model_bars('TR01_rating_errors',['rmse','mae','common_rmse','common_mae'],['RMSE','MAE','Common RMSE','Common MAE'],'Rating prediction comparison')
model_bars('TR02_ranking_at10',['precision@10','recall@10','ndcg@10','map@10','mrr@10','hit_rate@10','f1@10'],['P','R','NDCG','MAP','MRR','HR','F1'],'Ranking quality at K=10')
for key,i in [('precision',3),('recall',4),('ndcg',5),('map',6),('mrr',7),('hit_rate',8)]:
 plt.figure(figsize=(7,4.5))
 for m in MODELS:plt.plot(KS,[next(r[key] for r in RANK_FULL if r['model']==m and r['k']==k) for k in KS],marker='o',label=m,color=COLORS[m])
 plt.xlabel('K');plt.ylabel(key.upper());plt.xticks(KS);plt.title(f'{key.upper()} vs recommendation list length');plt.legend();finish_fig(f'TR{i:02}_{key}_vs_k')
model_bars('TR09_coverage',['native_rating_coverage','native_topk_coverage@10','catalog_coverage','tail_share'],['Native ratings','Native Top-10','Catalog','Long tail'],'Coverage and long-tail exposure')
plt.figure(figsize=(8,4.6))
for m in MODELS:
 rows=sorted([r for r in RESIDUAL if r['model']==m],key=lambda r:r['bin']);n=sum(r['count'] for r in rows);plt.plot([r['bin'] for r in rows],[r['count']/n for r in rows],label=m,color=COLORS[m])
plt.axvline(0,color='black',ls='--');plt.xlabel('Prediction minus rating (0.5-wide bins)');plt.ylabel('Fraction');plt.legend();plt.title('Held-out rating residual distributions');finish_fig('TR10_residual_distribution')
plt.figure(figsize=(8,4.6))
for m in MODELS:
 rows=sorted([r for r in ERR_BINS if r['model']==m],key=lambda r:r['rating']);plt.plot([r['rating'] for r in rows],[r['mean_prediction'] for r in rows],marker='o',label=m,color=COLORS[m])
plt.plot([1,10],[1,10],'--',color='black',label='Ideal');plt.xlabel('True rating (rounded)');plt.ylabel('Average predicted rating');plt.legend();plt.title('Rating calibration');finish_fig('TR11_rating_calibration')
plt.figure(figsize=(8,4.6))
for m in MODELS:
 rows=[r for r in TUNE if r['model']==m and r['status']=='ok'];plt.scatter([r['fit_seconds'] for r in rows],[r['ndcg'] for r in rows],label=m,color=COLORS[m])
plt.xscale('symlog',linthresh=1);plt.xlabel('Fit seconds');plt.ylabel('Validation NDCG@10');plt.legend();plt.title('Tuning quality–cost tradeoff');finish_fig('TR12_tuning_tradeoff')
# Plot measured data-size learning curves and ALS iteration-budget refits if available.
for key,number in [('validation_ndcg',13),('validation_rmse',14),('validation_mae',15),('fit_seconds',16)]:
 if any(r['status']=='ok' for r in CURVE_ROWS):
  plt.figure(figsize=(8,4.6))
  for m in MODELS:
   rows=sorted([r for r in CURVE_ROWS if r['status']=='ok' and r['model']==m],key=lambda r:r['training_records']);plt.plot([r['training_records'] for r in rows],[r[key] for r in rows],marker='o',label=m,color=COLORS[m])
  plt.xlabel('Training interactions');plt.ylabel(key.replace('_',' '));plt.legend();plt.title('Learning curve — nested training subsets');finish_fig(f'TR{number:02}_{key}_learning')
for metric,number in [('rmse',17),('mae',18)]:
 rows=sorted([r for r in ALS_CURVE if r['status']=='ok'],key=lambda r:r['coordinate'])
 if rows:
  plt.figure(figsize=(7,4.5));plt.plot([r['coordinate'] for r in rows],[r['train_'+metric] for r in rows],marker='o',label='In-sample train probe');plt.plot([r['coordinate'] for r in rows],[r['validation_'+metric] for r in rows],marker='s',label='Validation probe');plt.xlabel('ALS maxIter (independent refits)');plt.ylabel(metric.upper());plt.legend();plt.title('ALS iteration-budget learning curve');finish_fig(f'TR{number:02}_als_{metric}_iterations')
# Model runtime and confidence interval plots.
plt.figure(figsize=(8,4.6));x=np.arange(len(MODELS));w=.25
for j,(key,label) in enumerate([('fit_seconds','Fit'),('ranking_score_seconds','Ranking'),('rating_score_seconds','Rating scoring')]):plt.bar(x+(j-1)*w,[next(r[key] for r in PERF if r['model']==m) for m in MODELS],w,label=label)
plt.yscale('symlog',linthresh=1);plt.xticks(x,MODELS);plt.ylabel('Seconds (symlog)');plt.title('Measured computational cost');plt.legend();finish_fig('TR19_runtime')
if PAIRED:
 plt.figure(figsize=(7,4.5));ys=np.arange(len(PAIRED));d=[r['mean_delta'] for r in PAIRED];lo=[max(0,r['mean_delta']-r['ci95_low']) for r in PAIRED];hi=[max(0,r['ci95_high']-r['mean_delta']) for r in PAIRED];plt.errorbar(d,ys,xerr=[lo,hi],fmt='o',capsize=5);plt.axvline(0,ls='--',color='black');plt.yticks(ys,[r['model'] for r in PAIRED]);plt.xlabel('Paired NDCG@10 difference vs popularity');plt.title('95% user-bootstrap confidence intervals');finish_fig('TR20_paired_uncertainty')
# Print all primary/extended metrics in notebook without pandas, with full CSV available.
def display_csv_table(name):
 rows=readrows(name)
 if not rows:return
 keys=list(rows[0]);fmt=lambda x:str(x).replace('|','/').replace('\n',' ')
 display(Markdown('### '+name.replace('_',' ').title()+'\n\n| '+' | '.join(keys)+' |\n| '+' | '.join(['---']*len(keys))+' |\n'+'\n'.join('| '+' | '.join(fmt(r.get(k,'')) for k in keys)+' |' for r in rows)))
for name in ['main_comparison','ranking_metrics_all_k','rating_metrics','common_native_rating_metrics','additional_quality','long_tail_recommendations','model_runtime','metric_winners_all','paired_bootstrap','learning_curves','als_iteration_curves']:display_csv_table(name)
print('Research exports:',len(list((OUT/'figures').glob('*.png'))),'PNG figures;',len(list((OUT/'tables').glob('*.csv'))),'CSV tables')
