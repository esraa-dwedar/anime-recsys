train_final=persist(tr.unionByName(va));test_users=cohort(te,CFG['users']);test_cand=candidates(train_final,te,test_users)
assert test_cand.join(train_final,KEY,'inner').limit(1).count()==0
write_pq(test_cand,'splits/test_candidates');write_pq(val_cand,'splits/validation_candidates')
export(test_cand.groupBy('user_id').agg(F.count('*').alias('candidates'),F.sum('relevant').alias('relevant')).agg(F.count('*').alias('users'),F.avg('candidates').alias('avg_candidates'),F.min('candidates').alias('min_candidates'),F.max('candidates').alias('max_candidates')),'test_candidate_summary')

def save_model(m):
 name=m['name'];base='models/'+{'Popularity':'popularity','Item CF':'cf','ALS':'als','Content':'content'}[name]
 write_pq(m['stats'],base+'/stats');jsonsave(base+'/config.json',{'global':m['global'],'config':m['config']})
 if name=='Item CF':write_pq(m['edges'],base+'/neighbors')
 if name=='ALS':
  m['als'].write().overwrite().save(str(OUT/base/'spark_model'));write_pq(m['als'].userFactors,base+'/user_factors');write_pq(m['als'].itemFactors,base+'/item_factors')
 if name=='Content':
  write_pq(m['vectors'],base+'/vectors');write_pq(m['coords'],base+'/coords');write_pq(m['profiles'],base+'/profiles');write_pq(m['norms'],base+'/norms')
  m['idf'].write().overwrite().save(str(OUT/base/'idf'));m['hashing'].write().overwrite().save(str(OUT/base/'hashing'));m['normalizer'].write().overwrite().save(str(OUT/base/'normalizer'))

FINAL_MODELS={};FINAL_RANK={};FINAL_PER={};FINAL_RATING={};SUMMARY=[];REG=[];PERF=[]
for name in MODELS:
 print('Final fit:',name,SELECTED[name]);m,fit_s=fit(name,train_final,SELECTED[name]);FINAL_MODELS[name]=m
 sc,rank_s=timed(lambda:stable(score(m,test_cand)))
 per,top=ranking_eval(sc);top=stable(top);FINAL_RANK[name]=top;FINAL_PER[name]=per
 for row in ranking_summary(per):SUMMARY.append(dict(model=name,**row))
 rp,reg_s=timed(lambda:stable(score(m,te)));FINAL_RATING[name]=rp.select(*KEY,'rating','prediction','native_rating','native_rating_ok')
 REG.append(dict(model=name,**rating_eval(rp)))
 PERF.append(dict(model=name,fit_seconds=fit_s,ranking_score_seconds=rank_s,rating_score_seconds=reg_s,ranking_candidates=sc.count()))
 tag={'Popularity':'popularity','Item CF':'cf','ALS':'als','Content':'content'}[name]
 write_pq(top,'recommendations/'+tag);write_pq(per,'recommendations/'+tag+'_per_user');write_pq(FINAL_RATING[name],'recommendations/'+tag+'_rating_predictions')
 save_model(m);records_table(SUMMARY,'ranking_metrics');records_table(REG,'rating_metrics');records_table(PERF,'model_runtime')
 event({'Popularity':'P06','Item CF':'P07','ALS':'P08','Content':'P09'}[name],'executed',model=name)
 del sc,rp;gc.collect()
# Common-native subset prevents comparing different prediction populations.
common=te.select(*KEY)
for p in FINAL_RATING.values():common=common.join(p.filter('native_rating_ok').select(*KEY),KEY,'left_semi')
common=stable(common);cn=common.count();COMMON=[]
for name,p in FINAL_RATING.items():
 q=p.join(common,KEY,'left_semi');r=rating_eval(q);COMMON.append(dict(model=name,common_n=cn,common_rmse=r['rmse'],common_mae=r['mae']))
records_table(COMMON,'common_native_rating_metrics')
MAIN=[];base=next(r for r in SUMMARY if r['model']=='Popularity' and r['k']==10)
for name in MODELS:
 rank=next(r for r in SUMMARY if r['model']==name and r['k']==10);reg=next(r for r in REG if r['model']==name);com=next(r for r in COMMON if r['model']==name);perf=next(r for r in PERF if r['model']==name)
 MAIN.append(dict(model=name,**{k:reg[k] for k in ['rmse','mae','rating_n','native_rating_coverage']},**{k:rank[k] for k in ['precision','recall','ndcg','users','native_topk_coverage']},**{k:com[k] for k in ['common_n','common_rmse','common_mae']},ndcg_delta=rank['ndcg']-base['ndcg'],ndcg_relative_pct=(100*(rank['ndcg']-base['ndcg'])/base['ndcg'] if base['ndcg'] else None),fit_seconds=perf['fit_seconds'],ranking_score_seconds=perf['ranking_score_seconds']))
records_table(MAIN,'main_comparison')
for fig,key in [('F10','rmse'),('F11','mae'),('F12','precision'),('F13','recall'),('F14','ndcg'),('F18','fit_seconds'),('F19','ranking_score_seconds')]:bar(fig,MODELS,[r[key] for r in MAIN],key,key+' comparison')
for key in ['precision','recall','ndcg']:
 line('ranking_'+key,[(n,KS,[next(r[key] for r in SUMMARY if r['model']==n and r['k']==k) for k in KS]) for n in MODELS],'K',key,'Ranking quality at different K')
# Data-driven winners, not a fabricated interpretation of model superiority.
winners={k:(min if k in ['rmse','mae'] else max)(MAIN,key=lambda r:r[k])['model'] for k in ['rmse','mae','precision','recall','ndcg']}
jsonsave('report/winners.json',winners);print('Metric winners:',winners)
for r in MAIN:print(r)
event('P12','executed',common_native_n=cn)
