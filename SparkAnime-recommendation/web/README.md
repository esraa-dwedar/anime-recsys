# AnimeSpark — Next.js full-stack recommender

The Kaggle notebook trains four models in PySpark and exports a server-side JSON bundle. The local project distribution includes the real trained V2 model bundle. To regenerate it, run the root Python pipeline (P17B is included); the generated `AnimeSpark_full_nextjs.zip` contains `data/model_bundle.json`. Then run:

```sh
npm install
npm test
npm run dev
# visit http://localhost:3000
# production: npm run build && npm start
```

Node 20+ required. For source-only ZIP, copy the exported JSON to `data/model_bundle.json`. Do not put it in `public/`. No database or third-party API is required. API: GET `/api/health`, GET `/api/catalog?q=naruto`, POST `/api/recommend` with `{"model":"Content","genres":["action"],"type":"tv","history":[{"id":20,"rating":9}],"k":10}` (IDs must exist in the actual catalog). Search supplies real IDs. Preferences filter all models; no ratings means popularity fallback for personalized models. Scores are not comparable across model families. ALS uses ridge fold-in with fixed learned item factors, not re-training, and is not the same as known-user offline testing. CF and content use exported learned neighbors / TF-IDF coordinates. Training statistics only, no published ratings or raw user histories. Data is loaded once on the server. Actual snapshot is historical, not live. Review dataset license before distributing trained artifacts or deploying. The course-required Streamlit dashboard remains in the notebook. For deployment, run a Node server; Vercel is optional and deployment/bundle limits must be checked. No deployment is performed by this package.
