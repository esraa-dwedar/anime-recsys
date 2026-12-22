# Publish to GitHub

1. Create an empty repository at https://github.com/new with owner `alihamdy135` and repository name `SparkAnime-recommendation`. Choose the visibility appropriate for the course and dataset terms. Do not initialize with a README if using the commands below.
2. Extract this ZIP and open the `SparkAnime-recommendation` directory.
3. Review dataset terms, report metadata, and `.gitignore` before publishing. The local bundle contains the actual trained model JSON and user-level demo tables. The ignore rules exclude these from the initial Git commit; they are not required for training from the source dataset.
4. Run the following using your own authenticated Git credentials:

```bash
git init -b main
git add .
git diff --cached --stat
git commit -m "Add completed SparkAnime V2 project"
git remote add origin https://github.com/alihamdy135/SparkAnime-recommendation.git
git push -u origin main
```

5. Each team member should make authentic individual commits. If you later deploy via Vercel, select `web` as root directory and arrange authorized server-side delivery of the trained bundle.

No remote repository or deployment was created by this archive.


## Updated handoff
Use `PUBLICATION_PROMPT.md` for the requested dual-repository publication and report completion. The team repository must use a new non-main branch, and must not overwrite, force-push or merge into main. Keep the existing V2 results unchanged.
