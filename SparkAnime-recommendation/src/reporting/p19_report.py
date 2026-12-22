import html

def markdown_table(rows,keys=None):
 if not rows:return '_Not run / no data._'
 keys=keys or list(rows[0]);fmt=lambda x: f'{x:.4f}' if isinstance(x,float) else ('N/A' if x is None else str(x).replace('|','/').replace(chr(10),' '))
 return '| '+' | '.join(keys)+' |\n| '+' | '.join(['---']*len(keys))+' |\n'+'\n'.join('| '+' | '.join(fmt(r.get(k)) for k in keys)+' |' for r in rows)
report_sections=[
 ('1. Introduction and problem statement','AnimeSpark compares four recommender families using Apache Spark. The objective is scalable ingestion, fair evaluation and practical recommendations rather than a single classification accuracy.'),
 ('2. Dataset description',f'Source: CooperUnion Anime Recommendations Database, Kaggle. Raw ratings: {raw_n:,}; cleaned explicit interactions: {clean_n:,}; active run: {active_n:,}. Source schema and fingerprints are in dataset_source.csv and logs/manifest.json. -1 is unrated, not a negative numerical rating.'),
 ('3. Architecture','Raw CSV → validated Spark DataFrames → Parquet → shared deterministic split → four models → unified metrics → dashboard. No pandas data processing.'),
 ('4. Preprocessing and EDA',markdown_table([{'stage':a,'records':b} for a,b in audit])+f'\n\nActive matrix sparsity: {sparsity:.6f}. See PRE01–PRE07, F01–F09 and EDA10–EDA12.'),
 ('5. Models','Popularity: training count / mean / Bayesian mean. CF: co-rated cosine or Pearson, shrinkage n/(n+λ), weighted neighbor rating. ALS: regularized matrix factorization r̂(u,i)=pᵤ·qᵢ. Content: HashingTF–IDF normalized vectors; cosine liked-item profile and weighted rating mean. Selected configurations: '+json.dumps(SELECTED)),
 ('6. Evaluation and comparison',markdown_table(MAIN,['model','rmse','mae','precision','recall','ndcg','native_rating_coverage','native_topk_coverage'])+'\n\nMetric winners: '+json.dumps(winners)+'. Ranking metrics use the same sampled candidate pools and relevant rating ≥8. The highest NDCG model is not necessarily the lowest RMSE model. See all_metrics_wide.csv, metric_by_metric_comparison.csv, ranking_metrics_all_k.csv, learning_curves.csv and als_iteration_curves.csv. Compare coverage, tuning and popularity tables before explaining the observed differences; the instructor expects a team-written interpretation.'),
 ('7. Performance analysis',markdown_table(PERF)+ '\n\nScalability: '+str(len(BENCH))+' measured benchmark rows. See scalability.csv, storage_comparison.csv, spark_optimization.csv and F18–F23. Failed trials are retained in CSV; no extrapolated measurements are invented.'),
 ('8. Dashboard screenshots','Streamlit app generated in dashboard/app.py. Next.js full-stack source and actual trained item representations are exported separately; see nextjs_model_export.csv and nextjs_integration_tests.csv. Screenshot capture is manual unless the user runs a browser capture separately. Add genuine screenshots before printing.'),
 ('9. Challenges, limitations and future work','No interaction timestamps; deterministic random split is not chronological. Sampled-candidate metrics and bounded cohorts are not full-catalog estimates. CF histories are capped for similarity estimation. Metadata genre/type/episodes are limited and popularity is skewed. Fallback makes total rating coverage high; native coverage and common-native metrics must also be shown. See cold-start and diversity tables if run.'),
 ('10. Team contributions','Complete TEAM_CONTRIBUTIONS.md with real names, IDs, work and individual commit links. Rehearse the end-to-end demo and ensure each member understands every model.')]
report='# AnimeSpark — AID 411 Big Data Project\n\nRun profile: '+PROFILE+'\n\n'+'\n\n'.join('## '+t+'\n\n'+b for t,b in report_sections)
(OUT/'report'/'final_report_draft.md').write_text(report)
# Printable HTML includes actual generated charts, no simulated dashboard screenshots.
html_parts=['<!doctype html><html><meta charset="utf-8"><title>AnimeSpark report</title><style>body{font:15px Arial;max-width:900px;margin:35px auto;color:#222} h1,h2{color:#17354b} pre{white-space:pre-wrap;overflow-wrap:anywhere} img{max-width:95%;page-break-inside:avoid} table{border-collapse:collapse;width:100%} td,th{border:1px solid #ccc;padding:5px;font-size:12px} @media print{body{margin:0}h2{page-break-after:avoid}}</style><h1>AnimeSpark — AID 411</h1><p>Run profile: '+html.escape(PROFILE)+'</p>']
for i,(title,body) in enumerate(report_sections,1):
 html_parts.append('<h2>'+html.escape(title)+'</h2><pre>'+html.escape(body)+'</pre>')
 for fig in ({4:['PRE01_cleaning_funnel','PRE05_rating_classes','F01','F04','F05','F09','EDA10_lorenz'],6:['F10','F12','F14','TR02_ranking_at10','TR10_residual_distribution','TR13_validation_ndcg_learning','TR17_als_rmse_iterations'],7:['F18','F20','F21','F23'],9:['F24','F25']}.get(i,[])):
  if (OUT/'figures'/f'{fig}.png').exists():html_parts.append(f'<img src="../figures/{fig}.png" alt="{fig}">')
html_parts.append('</html>');(OUT/'report'/'printable_report.html').write_text(''.join(html_parts))
slides=[('AnimeSpark | AID 411',['Four-model recommendation system','Apache Spark • Parquet • Streamlit',f'Profile: {PROFILE}']),('Problem & requirements',['Large-scale personalized recommendation','Fair comparison on one shared split','Scalability and live dashboard']),('Dataset',[f'{raw_n:,} raw interactions',f'{clean_n:,} usable explicit ratings',f'{active_n:,} active profile records','Genre, type, episode metadata']),('Architecture',['CSV → Spark cleaning → Parquet','Shared train/validation/test split','Four models → metrics → Streamlit']),('Four models',['Popularity baseline','Item-based CF','Spark MLlib ALS','TF-IDF content-based filtering']),('Evaluation',['Relevance ≥8; K=5,10,20','Validation-only tuning; held-out test','Sampled shared candidate pools','RMSE/MAE with fallback and native coverage']),('Main results',[f"{r['model']}: NDCG@10={r['ndcg']:.4f}; RMSE={r['rmse']:.4f}" for r in MAIN]),('Performance',[f"{r['model']}: fit {r['fit_seconds']:.2f}s; ranking {r['ranking_score_seconds']:.2f}s" for r in PERF]),('Dashboard & live demo',['Dataset analytics','Model comparison','Full-catalog demo recommendations','Scalability and robustness']),('Limitations & discussion',['No timestamps; sampled ranking evaluation','Bounded CF co-rating histories','Native versus fallback coverage','Add team names and actual screenshots'])]
(OUT/'report'/'slides_outline.md').write_text('\n\n'.join('## '+t+'\n'+'\n'.join('- '+x for x in lines) for t,lines in slides))
# Generate a real .pptx when python-pptx is available; markdown fallback always exists.
PPT_STATUS='outline_only'
try:
 from pptx import Presentation
 from pptx.util import Inches,Pt
 prs=Presentation();prs.slide_width=Inches(13.333);prs.slide_height=Inches(7.5)
 for title,items in slides:
  sl=prs.slides.add_slide(prs.slide_layouts[1]);sl.shapes.title.text=title;tf=sl.placeholders[1].text_frame;tf.clear()
  for i,item in enumerate(items):
   p=tf.paragraphs[0] if i==0 else tf.add_paragraph();p.text=item;p.font.size=Pt(24)
 prs.save(str(OUT/'report'/'presentation.pptx'));PPT_STATUS='pptx_generated'
except ImportError:print('python-pptx unavailable: slides_outline.md created. Install python-pptx to generate a PPTX.')
(OUT/'report'/'MANUAL_FINALIZATION.md').write_text("""- [ ] Confirm dataset license/terms and course execution platform approval.
- [ ] Review failed tuning/benchmark rows and pipeline tests.
- [ ] Add team interpretation of results; verify all claims.
- [ ] Capture actual Streamlit screenshots and add to report/slides.
- [ ] Add team members and contribution records; push authentic individual commits.
- [ ] Print final report and submit presentation file.
- [ ] Rehearse live pipeline and ensure everyone understands all parts.
""")
event('P19','generated_drafts',presentation=PPT_STATUS,manual_finalization=True)
manifest.update(end_utc=datetime.now(timezone.utc).isoformat(),elapsed_seconds=time.perf_counter()-START,phase_status=PHASE_STATUS,raw_records=raw_n,clean_records=clean_n,active_records=active_n)
jsonsave('logs/manifest.json',manifest)
print('Output root:',OUT,'elapsed hours:',manifest['elapsed_seconds']/3600)
