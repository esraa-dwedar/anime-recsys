# Checklist phase coverage and explicit manual tasks (not an automatic claim of task completion).
records_table([dict(phase=f'P{i:02}',status=PHASE_STATUS.get(f'P{i:02}','not_executed')) for i in range(20)],'phase_status')
import zipfile
ZIP=WORK/f'AnimeSpark_{PROFILE}_submission.zip'
include=['tables','figures','dashboard','report','logs','README.md','requirements.txt','TEAM_CONTRIBUTIONS.md','.gitignore','run_pipeline.py']
with zipfile.ZipFile(ZIP,'w',zipfile.ZIP_DEFLATED) as z:
 for entry in include:
  p=OUT/entry
  if p.is_file():z.write(p,p.relative_to(OUT))
  elif p.exists():
   for f in p.rglob('*'):
    if f.is_file():z.write(f,f.relative_to(OUT))
print('Submission ZIP:',ZIP, 'size MB:',ZIP.stat().st_size/2**20)
print('Next.js trained system:',webzip)
print('Saved models:',OUT/'models','Full recommendations:',OUT/'recommendations','Split data:',OUT/'splits')
print('Profile:',PROFILE,'| Pipeline test failures:',sum(x['status']=='fail' for x in TESTS),'| Phase status:',PHASE_STATUS)
if PROFILE!='full': print('This is not the final full-data run. Change PROFILE to full and rerun.')
if any(x['status']=='fail' for x in TESTS): print('Fix failed tests before submission.')
