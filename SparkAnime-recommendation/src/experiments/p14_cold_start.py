COLD=[];SEGMENTS=[]
if RUN_ADVANCED:
 scenarios=['cold_user','cold_item','sparse_user']
 for scenario in scenarios:
  with checkpoint_scope('scenario_'+scenario):
   if scenario=='cold_user':
    cold_ids=train_final.select('user_id').distinct().orderBy(F.xxhash64('user_id',F.lit(SEED+5)),'user_id').limit(min(300,CFG['tune_users']))
    st=train_final.join(cold_ids,'user_id','left_anti');target=te.join(cold_ids,'user_id','left_semi')
   elif scenario=='cold_item':
    # Choose a deterministic cohort of items which have both train and relevant test interactions.
    # Do NOT select on test relevance: selection is solely from train; test determines evaluability.
    cold_ids=train_final.select('anime_id').distinct().orderBy(F.xxhash64('anime_id',F.lit(SEED+5)),'anime_id').limit(max(10,min(400,int(ni*.1))))
    st=train_final.join(cold_ids,'anime_id','left_anti');target=te.join(cold_ids,'anime_id','left_semi')
   else:
    # Use original test cohort and retain at most five interactions for each training user.
    sw=Window.partitionBy('user_id').orderBy(F.xxhash64('anime_id',F.lit(SEED+7)),'anime_id')
    st=train_final.withColumn('_rn',F.row_number().over(sw)).filter('_rn<=5').drop('_rn');target=te
   st=persist(st);su=cohort(target,min(CFG['tune_users'],300))
   if su.count()==0:
    COLD.append(dict(scenario=scenario,status='not_evaluable',reason='No relevant held-out users in deterministic scenario'));st.unpersist();continue
   # Removed historical ratings and other held-out explicit ratings must not become sampled negatives.
   sc=candidates(st,target,su,min(CFG['negatives'],200),exclude=train_final.select(*KEY).unionByName(te.select(*KEY)))
   # For cold-item test, candidate pool includes all held-out cold items for each selected user.
   for name in MODELS:
    m,_=fit(name,st,SELECTED[name]);pred=stable(score(m,sc));p,_=ranking_eval(pred);r=next(x for x in ranking_summary(p) if x['k']==10)
    # Native coverage on the held-out relevant items, not just candidates.
    native_rel=pred.filter('relevant=1').agg(F.avg(F.col('native_rank_ok').cast('double')).alias('v')).first()['v']
    COLD.append(dict(scenario=scenario,model=name,status='ok',training_records=st.count(),native_relevant_coverage=native_rel,fallback_list_coverage=r['list_fill'],**r));records_table(COLD,'cold_start');del m,p,pred;gc.collect()
   st.unpersist()
 # Main-test user activity segments (same ranking protocol, no refitting).
 hist=train_final.groupBy('user_id').count().withColumn('activity',F.when(F.col('count')<=5,'1-5').when(F.col('count')<=20,'6-20').when(F.col('count')<=100,'21-100').otherwise('101+'))
 for name,p in FINAL_PER.items():
  seg=p.filter('k=10').join(hist,'user_id','left').groupBy('activity').agg(F.count('*').alias('users'),F.avg('ndcg').alias('ndcg'),F.avg('recall').alias('recall'))
  SEGMENTS.extend(dict(model=name,**x.asDict()) for x in seg.collect())
 records_table(SEGMENTS,'user_activity_segments')
 # Long-tail relevant-item recall, defined by train-popularity bottom 80% including unseen items.
 ip=FINAL_MODELS['Popularity']['stats'];quant=ip.approxQuantile('pop_count',[.8],.01)[0]
 relevant=test_cand.filter('relevant=1').join(ip.select('anime_id','pop_count'),'anime_id','left').fillna(0,subset=['pop_count']).withColumn('segment',F.when(F.col('pop_count')<=quant,'long_tail_or_unseen').otherwise('head'))
 tail=[]
 for name,t in FINAL_RANK.items():
  h=t.filter('position<=10').select(*KEY).withColumn('retrieved',F.lit(1))
  q=relevant.join(h,KEY,'left').fillna(0,subset=['retrieved']).groupBy('segment').agg(F.count('*').alias('relevant_items'),F.avg('retrieved').alias('micro_recall'))
  tail.extend(dict(model=name,**r.asDict()) for r in q.collect())
 records_table(tail,'item_popularity_segments')
 # Strict warm-start comparison: restrict common main candidate pool to known train users/items.
 warm=test_cand.join(train_final.select('user_id').distinct(),'user_id','left_semi').join(ip.select('anime_id'),'anime_id','left_semi')
 for name in MODELS:
  r=next(r for r in MAIN if r['model']==name);COLD.append(dict(scenario='main_warm_user_mixed_item',model=name,status='ok',ndcg=r['ndcg'],recall=r['recall'],native_topk_coverage=r['native_topk_coverage']))
  wp,_=ranking_eval(stable(score(FINAL_MODELS[name],warm)));wr=next((z for z in ranking_summary(wp) if z['k']==10),None)
  if wr:COLD.append(dict(scenario='strict_warm_start',model=name,status='ok',**wr))
 records_table(COLD,'cold_start')
 labels=[];vals=[]
 for r in COLD:
  if r.get('status')=='ok':labels.append(r['scenario']+' / '+r['model']);vals.append(r['ndcg'])
 bar('F24',labels,vals,'NDCG@10','Cold-start and sparsity stress tests (different cohorts)')
 event('P14','executed')
else:event('P14','skipped')
