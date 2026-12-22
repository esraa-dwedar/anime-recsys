# Publication-ready preprocessing plots — measured from Spark aggregates only.
plt.rcParams.update({'font.size':10,'axes.spines.top':False,'axes.spines.right':False,'axes.grid':True,'grid.alpha':.16,'figure.dpi':120})
COLORS={'Popularity':'#465b73','Item CF':'#3678b5','ALS':'#d38737','Content':'#23877b'}
def finish_fig(name):
 plt.tight_layout();plt.savefig(OUT/'figures'/f'{name}.png',dpi=200,bbox_inches='tight');plt.savefig(OUT/'figures'/f'{name}.svg',bbox_inches='tight');plt.close()
def nice_bar(name,labels,vals,y,title,colors=None,log=False):
 plt.figure(figsize=(9,4.7));plt.bar(list(map(str,labels)),vals,color=colors or '#3678b5');plt.ylabel(y);plt.title(title);plt.xticks(rotation=30,ha='right');
 if log:plt.yscale('symlog',linthresh=1)
 finish_fig(name)
steps=[x[0] for x in audit];counts=[x[1] for x in audit]
nice_bar('PRE01_cleaning_funnel',steps,counts,'Records','Data cleaning: retained interactions')
nice_bar('PRE02_removed_by_stage',steps[1:],[a-b for a,b in zip(counts,counts[1:])],'Removed records','Records removed at each cleaning step',log=True)
miss=missing(raw_r,'ratings')+missing(raw_a,'anime');miss_clean=missing(clean,'ratings_clean')+missing(meta,'anime_clean')
records_table(miss+miss_clean,'preprocessing_missing_before_after')
nice_bar('PRE03_missing_raw',[r['table']+'.'+r['column'] for r in miss],[r['missing'] or 0 for r in miss],'Missing values','Missing values before cleaning',log=True)
nice_bar('PRE04_missing_clean',[r['table']+'.'+r['column'] for r in miss_clean],[r['missing'] or 0 for r in miss_clean],'Missing values','Missing values after cleaning',log=True)
# Explicit vs implicit vs invalid, mutually exclusive on raw rows.
explicit_n=explicit.count();implicit_raw_n=valid.filter('rating=-1').count();invalid_n=raw_n-explicit_n-implicit_raw_n
records_table([{'category':k,'records':v} for k,v in [('explicit valid',explicit_n),('unrated -1',implicit_raw_n),('invalid',invalid_n)]],'preprocessing_rating_classes')
nice_bar('PRE05_rating_classes',['Explicit valid','Unrated (-1)','Invalid'],[explicit_n,implicit_raw_n,invalid_n],'Records','Raw interaction status')
sp=assign.groupBy('split').agg(F.count('*').alias('records'),F.countDistinct('user_id').alias('users'),F.countDistinct('anime_id').alias('items')).collect();records_table([r.asDict() for r in sp],'split_detailed')
nice_bar('PRE06_split',[r['split'] for r in sp],[r['records'] for r in sp],'Records','Actual shared train/validation/test sizes')
bef=raw_r.filter(F.col('rating').between(1,10)).groupBy(F.round('rating').cast('int').alias('rating')).count();aft=clean.groupBy(F.round('rating').cast('int').alias('rating')).count();bd={r.rating:r['count'] for r in bef.collect()};ad={r.rating:r['count'] for r in aft.collect()};levels=list(range(1,11));records_table([{'rating':i,'before':bd.get(i,0),'after':ad.get(i,0)} for i in levels],'preprocessing_rating_before_after')
plt.figure(figsize=(8,4.5));plt.plot(levels,[bd.get(i,0)/sum(bd.values()) for i in levels],marker='o',label='Raw explicit');plt.plot(levels,[ad.get(i,0)/sum(ad.values()) for i in levels],marker='s',label='Cleaned');plt.xlabel('Rounded rating');plt.ylabel('Fraction');plt.title('Rating distribution before and after cleaning');plt.legend();finish_fig('PRE07_rating_shift')
store=readrows('storage_comparison');print('Storage table fields:',list(store[0]) if store else [])
# EDA extras: all original nine EDA figures remain; additionally report long-tail concentration.
poprows=[r['count'] for r in item_counts.select('count').collect()];p=np.sort(np.array(poprows,dtype=float));lorenz=np.r_[0,np.cumsum(p)/p.sum()];x=np.linspace(0,1,len(lorenz));gini=float(1-2*np.trapz(lorenz,x)) if hasattr(np,'trapz') else float(1-2*np.trapezoid(lorenz,x))
plt.figure(figsize=(6,5));plt.plot(x,lorenz,label=f'Item popularity (Gini={gini:.3f})');plt.plot([0,1],[0,1],'--',label='Equality');plt.xlabel('Cumulative fraction of items');plt.ylabel('Cumulative fraction of ratings');plt.legend();plt.title('Long-tail concentration');finish_fig('EDA10_lorenz')
records_table([{'gini':gini,'top_10pct_share':topshare}],'eda_concentration')
rt=readrows('rating_by_type');nice_bar('EDA11_mean_rating_by_type',[r['type'] for r in rt],[float(r['mean_rating']) for r in rt],'Mean rating','Mean rating by anime type')
# Genre co-occurrence matrix, catalog-level (bounded number of genres).
major=[r.genre for r in genres.limit(12).collect()];gidx={g:i for i,g in enumerate(major)};mat=np.zeros((len(major),len(major)))
gp=meta.select('anime_id',F.explode('genres').alias('g')).filter(F.col('g').isin(major));g1=gp.alias('a');g2=gp.alias('b')
for r in g1.join(g2,F.col('a.anime_id')==F.col('b.anime_id')).groupBy(F.col('a.g').alias('g1'),F.col('b.g').alias('g2')).count().collect():mat[gidx[r.g1],gidx[r.g2]]=r['count']
records_table([{'genre1':a,'genre2':b,'count':int(mat[i,j])} for i,a in enumerate(major) for j,b in enumerate(major)],'eda_genre_cooccurrence')
plt.figure(figsize=(8,6));plt.imshow(mat,cmap='Blues');plt.colorbar(label='Catalog items');plt.xticks(range(len(major)),major,rotation=45,ha='right');plt.yticks(range(len(major)),major);plt.title('Genre co-occurrence');finish_fig('EDA12_genre_cooccurrence')
