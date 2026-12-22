demo_users=train_final.groupBy('user_id').count().filter('count>=5').orderBy(F.xxhash64('user_id',F.lit(SEED+11)),'user_id').limit(12).select('user_id')
demo_pairs=stable(demo_users.crossJoin(meta.select('anime_id')).join(train_final.select(*KEY),KEY,'left_anti'))
demo_all=[]
for name in MODELS:
 d=topk(score(FINAL_MODELS[name],demo_pairs),20).join(meta.select('anime_id','name','genre','type'),'anime_id').select('user_id','anime_id','name','genre','type','position','rank_score','native_rank_ok').withColumn('model',F.lit(name));demo_all.append(stable(d))
demo=demo_all[0]
for d in demo_all[1:]:demo=demo.unionByName(d)
export(demo.orderBy('user_id','model','position'),'dashboard_recommendations')
DASH_CODE = """import csv, pathlib, os, math
import streamlit as st
root=pathlib.Path(os.getenv('ANIMESPARK_OUTPUT',str(pathlib.Path(__file__).resolve().parent.parent)))
st.set_page_config(page_title='AnimeSpark Analytics',layout='wide')
def rows(name):
 p=root/'tables'/f'{name}.csv'
 if not p.exists(): return []
 with p.open(newline='') as f: return list(csv.DictReader(f))
def table(name):
 data=rows(name)
 if data:st.dataframe(data,use_container_width=True,hide_index=True)
 else:st.info('No output for this experiment profile.')
def figures(*names):
 cols=st.columns(2)
 for i,n in enumerate(names):
  p=root/'figures'/f'{n}.png'
  if p.exists():cols[i%2].image(str(p),use_container_width=True)
st.title('AnimeSpark | Recommendation Laboratory')
st.caption('PySpark • shared sampled-candidate evaluation • four models')
page=st.sidebar.radio('Explore',['Overview','Data analytics','Model comparison','Personal recommendations','Scalability','Cold start & diversity'])
if page=='Overview':
 src=rows('dataset_source');clean=rows('dataset_profile')
 if src and clean:
  a,b,c,d=st.columns(4);a.metric('Raw interactions',src[0]['records']);b.metric('Profile interactions',clean[0]['records']);c.metric('Profile users',clean[0]['users']);d.metric('Profile items',clean[0]['items'])
 st.write('Raw CSV → Spark cleaning → Parquet → shared split → four models → evaluation → dashboard')
 st.subheader('Data cleaning');table('cleaning_audit');st.subheader('Split counts');table('split_counts')
elif page=='Data analytics':
 figures('PRE01_cleaning_funnel','PRE02_removed_by_stage','PRE03_missing_raw','PRE04_missing_clean','PRE05_rating_classes','PRE06_split','PRE07_rating_shift');figures('F01','F02','F03','F04','F05','F06','F07','F08','F09','EDA10_lorenz','EDA11_mean_rating_by_type','EDA12_genre_cooccurrence');table('top_anime');table('rating_by_genre')
elif page=='Model comparison':
 table('main_comparison');figures('F10','F11','F12','F13','F14','F15','F16','F17');table('ranking_metrics_all_k');table('all_metrics_wide');table('metric_by_metric_comparison');table('metric_winners_all');table('common_native_rating_metrics');table('paired_bootstrap');figures('TR01_rating_errors','TR02_ranking_at10','TR03_precision_vs_k','TR04_recall_vs_k','TR05_ndcg_vs_k','TR13_validation_ndcg_learning','TR14_validation_rmse_learning','TR17_als_rmse_iterations','TR18_als_mae_iterations')
 st.caption('Ranking metrics are measured on the common sampled candidate pools; RMSE/MAE include fallback. Common-native scores are separately reported.')
elif page=='Personal recommendations':
 d=rows('dashboard_recommendations')
 if not d:st.info('Run the demo recommendation export first.')
 else:
  user=st.selectbox('Precomputed demo user',sorted(set(x['user_id'] for x in d),key=int));model=st.selectbox('Model',['Popularity','Item CF','ALS','Content']);k=st.slider('Top K',5,20,10,5)
  r=sorted([x for x in d if x['user_id']==user and x['model']==model and int(x['position'])<=k],key=lambda x:int(x['position']))
  st.dataframe(r,use_container_width=True,hide_index=True);st.caption('Unseen catalog items only. These are full-catalog demo lists, not injected test candidates. Score scales differ by model; false native flag means fallback.')
elif page=='Scalability':
 table('scalability');table('storage_comparison');table('spark_optimization');figures('F18','F19','F20','F21','F22','F23','scalability_throughput')
else:
 table('cold_start');table('user_activity_segments');table('item_popularity_segments');table('additional_quality');figures('F24','F25')
"""
(OUT/'dashboard'/'app.py').write_text(DASH_CODE);compile(DASH_CODE,'dashboard/app.py','exec')
DASH_STATUS='source_compiled'
if RUN_DASHBOARD_TEST:
 try:
  if importlib.util.find_spec('streamlit') is None:subprocess.check_call([sys.executable,'-m','pip','install','-q','streamlit'])
  from streamlit.testing.v1 import AppTest
  os.environ['ANIMESPARK_OUTPUT']=str(OUT)
  app=AppTest.from_file(str(OUT/'dashboard'/'app.py'),default_timeout=60).run();assert not app.exception
  for page in ['Data analytics','Model comparison','Personal recommendations','Scalability','Cold start & diversity']:
   app.sidebar.radio[0].set_value(page).run();assert not app.exception
  DASH_STATUS='streamlit_apptest_passed'
 except Exception as e:DASH_STATUS='streamlit_test_failed';print(e)
(OUT/'dashboard'/'SCREENSHOTS.md').write_text('Run streamlit run dashboard/app.py locally. Capture Overview, Model comparison, Personalized recommendations and Scalability screenshots; add them to report before printing. No screenshots are fabricated.')
event('P17','executed',dashboard_test=DASH_STATUS)
