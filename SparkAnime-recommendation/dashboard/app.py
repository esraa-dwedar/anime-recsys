import csv, pathlib, os, math
import streamlit as st
from recommender import Recommender, MODELS
root=pathlib.Path(os.getenv('ANIMESPARK_OUTPUT',str(pathlib.Path(__file__).resolve().parent.parent / 'results')))
st.set_page_config(page_title='SparkAnime | Recommendations',layout='wide')
@st.cache_resource(show_spinner='Loading trained V2 model bundle...')
def load_engine(path, modified_ns):
 return Recommender.load(path)
def model_path():
 override=os.getenv('ANIMESPARK_MODEL_BUNDLE')
 if override: return pathlib.Path(override).expanduser()
 # Prefer the bundle belonging to a freshly generated run. For the archived
 # snapshot use the actual bundle in the repository's web/data directory.
 if os.getenv('ANIMESPARK_OUTPUT'):
  return root/'nextjs'/'data'/'model_bundle.json'
 return pathlib.Path(__file__).resolve().parent.parent/'web'/'data'/'model_bundle.json'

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
page=st.sidebar.radio('Explore',['Live recommendations','Overview','Data analytics','Model comparison','Personal recommendations','Scalability','Cold start & diversity','All experiment outputs'])
if page=='Live recommendations':
 st.header('Discover your next anime')
 st.caption('Live inference from the completed V2 training export, not precomputed demo lists. No model retraining is required.')
 path=model_path()
 if not path.is_file():
  st.error(f'Trained model bundle missing: {path}. Restore the Kaggle model export or set ANIMESPARK_MODEL_BUNDLE.')
  st.stop()
 try:
  engine=load_engine(str(path.resolve()),path.stat().st_mtime_ns)
 except (OSError, ValueError, KeyError) as e:
  st.error(f'Cannot load trained model: {e}')
  st.stop()
 st.caption(f"Model export: {engine.bundle.get('profile','unknown')} · {len(engine.items):,} catalog items · {engine.bundle.get('created','unknown date')}")
 chosen_model=st.selectbox('Recommendation method',MODELS,index=3)
 with st.expander('Selected trained configuration'):
  st.json(engine.configs[chosen_model])
 ids=st.multiselect('Anime you have watched (search by title)',options=sorted(engine.by_id,key=lambda i:engine.by_id[i]['name'].casefold()),format_func=lambda i:f"{engine.by_id[i]['name']} [#{i}]",max_selections=30)
 history=[]
 if ids:
  st.write('Your ratings')
  for i in ids:
   value=st.slider(engine.by_id[i]['name'],1,10,8,key=f'rating_{i}')
   history.append({'id':i,'rating':value})
 c1,c2=st.columns(2)
 with c1:
  selected_genres=st.multiselect('Genres (match all selected)',engine.genres)
  anime_type=st.selectbox('Anime type',['Any']+engine.types)
  episode_filter=st.checkbox('Limit episodes')
  max_episodes=int(st.number_input('Maximum episodes',min_value=1,max_value=100000,value=26)) if episode_filter else None
 with c2:
  use_min=st.checkbox('Filter by minimum training-set mean rating')
  min_rating=float(st.slider('Minimum rating',1.0,10.0,7.0,0.5)) if use_min else None
  k=st.select_slider('Number of recommendations',options=[5,10,20,50],value=10)
 if st.button('Generate live recommendations',type='primary'):
  try:
   with st.spinner('Scoring catalog with trained model...'):
    result=engine.recommend(chosen_model,history,selected_genres,'' if anime_type=='Any' else anime_type,max_episodes,min_rating,k)
   if result['notice']: st.info(result['notice'])
   st.metric('Matching unseen anime',result['total'])
   if not result['items']: st.warning('No matching anime. Try fewer filters.')
   else:
    out=[]
    for pos,item in enumerate(result['items'],1):
     out.append({'Rank':pos,'Anime':item['name'],'Genres':', '.join(item['genres']),'Type':item['type'],'Episodes':item['episodes'],'Training mean':None if item['mean'] is None else round(item['mean'],3),'Score':round(item['score'],6),'Source':item['source'],'Explanation':item['reason']})
    st.dataframe(out,use_container_width=True,hide_index=True)
    st.caption('Native scores rank above fallback scores, as in V2. Scores are model-specific and must not be compared across models. Previously rated items are excluded.')
  except (ValueError,KeyError) as e: st.error(str(e))
elif page=='Overview':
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
elif page=='All experiment outputs':
 st.header('Complete measured output archive')
 names=sorted(p.stem for p in (root/'tables').glob('*.csv'))
 if names:
  selected=st.selectbox('Results table',names);table(selected)
  st.download_button('Download original CSV',(root/'tables'/f'{selected}.csv').read_bytes(),file_name=f'{selected}.csv',mime='text/csv')
 images=sorted(p.stem for p in (root/'figures').glob('*.png'))
 if images:
  selected_fig=st.selectbox('Measured figure',images);figures(selected_fig)
else:
 table('cold_start');table('user_activity_segments');table('item_popularity_segments');table('additional_quality');figures('F24','F25')
