def locate(name):
 if (DATASET/name).is_file(): return DATASET/name
 candidates=[]
 for root in [DATASET.parent,Path('/kaggle/input')]:
  if root.exists(): candidates.extend(p for p in root.rglob(name) if 'anime-recommendations-database' in str(p).lower())
 if candidates: return sorted(set(candidates),key=lambda p:(len(str(p)),str(p)))[0]
 raise FileNotFoundError(f'{name} not found; attach the Anime Recommendations Database: {DATASET}')
RFILE,AFILE=locate('rating.csv'),locate('anime.csv')
rs=T.StructType([T.StructField('user_id',T.IntegerType()),T.StructField('anime_id',T.IntegerType()),T.StructField('rating',T.DoubleType())])
aschema=T.StructType([T.StructField('anime_id',T.IntegerType()),T.StructField('name',T.StringType()),T.StructField('genre',T.StringType()),T.StructField('type',T.StringType()),T.StructField('episodes',T.StringType()),T.StructField('published_rating',T.DoubleType()),T.StructField('members',T.LongType())])
def load_csv(path,schema): return spark.read.option('header',True).option('mode','PERMISSIVE').schema(schema).csv(str(path))
raw_r=load_csv(RFILE,rs);raw_a=load_csv(AFILE,aschema)
raw_n=raw_r.count(); raw_a_n=raw_a.count()
assert raw_n>=1000000,'The attached source does not meet course size requirement.'
source_summary=raw_r.agg(F.count('*').alias('records'),F.countDistinct('user_id').alias('users'),F.countDistinct('anime_id').alias('rated_items')).first().asDict()
source_summary.update(metadata_rows=raw_a_n,ratings_path=str(RFILE),metadata_path=str(AFILE),rating_csv_bytes=RFILE.stat().st_size,anime_csv_bytes=AFILE.stat().st_size)
records_table([source_summary],'dataset_source')
def filehash(p):
 h=hashlib.sha256()
 with p.open('rb') as f:
  for chunk in iter(lambda:f.read(2**20),b''): h.update(chunk)
 return h.hexdigest()
manifest['inputs']={str(p):{'sha256':filehash(p),'bytes':p.stat().st_size} for p in [RFILE,AFILE]}
manifest['dataset_version']='fingerprinted files; Kaggle version number not exposed by CSV';manifest['usage_conditions']='Verify Kaggle dataset license/terms on source page before redistribution; raw dataset not packaged.'
jsonsave('logs/manifest.json',manifest)
raw_r.printSchema();raw_a.printSchema();print(source_summary)
event('P01','executed',raw_records=raw_n)
