export const MODELS = ['Popularity','Item CF','ALS','Content'];
const dot=(a,b)=>a.reduce((s,v,i)=>s+v*b[i],0);
const finite=Number.isFinite;
export function validateBundle(b){
 if(!b||b.schema_version!==1||!Array.isArray(b.items)||!b.items.length||!b.configs)throw new Error('Invalid or missing model bundle; export from Kaggle.');
 if(!MODELS.every(m=>b.configs[m]))throw new Error('Model configurations missing.');
 if(!finite(b.global)||!Number.isInteger(b.configs.ALS.rank)||b.configs.ALS.rank<1||b.configs.ALS.rank>256)throw new Error('Invalid model metadata.');
 const ids=new Set();for(const x of b.items){if(!Number.isInteger(x.id)||ids.has(x.id)||typeof x.name!=='string'||!Array.isArray(x.genres)||!Array.isArray(x.vector)||!Array.isArray(x.neighbors)||!finite(x.count)||x.count<0)throw new Error('Invalid catalog item.');ids.add(x.id);if(x.factor!==null&&(!Array.isArray(x.factor)||x.factor.length!==b.configs.ALS.rank||!x.factor.every(finite)))throw new Error('Invalid ALS factor.');}
 return b;
}
export function solve(A,b){ // Pivoted Gaussian elimination; positive ridge makes system nonsingular.
 const n=b.length;A=A.map((r,i)=>[...r,b[i]]);
 for(let j=0;j<n;j++){let p=j;for(let i=j+1;i<n;i++)if(Math.abs(A[i][j])>Math.abs(A[p][j]))p=i;[A[p],A[j]]=[A[j],A[p]];if(Math.abs(A[j][j])<1e-12)return null;for(let i=j+1;i<n;i++){const k=A[i][j]/A[j][j];for(let l=j;l<=n;l++)A[i][l]-=k*A[j][l];}}
 const x=Array(n).fill(0);for(let i=n-1;i>=0;i--){let s=A[i][n];for(let j=i+1;j<n;j++)s-=A[i][j]*x[j];x[i]=s/A[i][i];}return x.every(finite)?x:null;
}
export function foldIn(history,byId,config){const pairs=history.map(h=>[byId.get(h.id)?.factor,h.rating]).filter(([v])=>v);if(!pairs.length)return null;const d=config.rank,reg=Math.max(1e-8,config.reg)*pairs.length;const A=Array.from({length:d},(_,i)=>Array.from({length:d},(_,j)=>i===j?reg:0)),b=Array(d).fill(0);for(const [v,r] of pairs){for(let i=0;i<d;i++){b[i]+=v[i]*r;for(let j=0;j<d;j++)A[i][j]+=v[i]*v[j];}}return solve(A,b);}
function popularity(x,b){if(x.mean===null||!x.count)return null;const s=b.configs.Popularity.strategy;return s==='count'?x.count:s==='mean'?x.mean:(x.count*x.mean+20*b.global)/(x.count+20);}
export function recommendations(b,request={}){
 const byId=new Map(b.items.map(x=>[x.id,x]));const model=MODELS.includes(request.model)?request.model:'Content';
 const list=Array.isArray(request.history)?request.history:[];if(list.length>30)throw new Error('At most 30 rated anime.');const hist=new Map();for(const h of list){if(!h||!Number.isInteger(h.id)||!byId.has(h.id)||!finite(h.rating)||h.rating<1||h.rating>10)throw new Error('Invalid anime ID or rating.');hist.set(h.id,h.rating);}const history=[...hist].map(([id,rating])=>({id,rating}));
 const genres=Array.isArray(request.genres)?[...new Set(request.genres.filter(x=>typeof x==='string').map(x=>x.toLowerCase().trim()).slice(0,30))]:[];const type=typeof request.type==='string'?request.type.toLowerCase().trim():'';const maxEpisodes=request.maxEpisodes==null||request.maxEpisodes===''?null:Number(request.maxEpisodes);if(maxEpisodes!==null&&(!Number.isInteger(maxEpisodes)||maxEpisodes<1||maxEpisodes>100000))throw new Error('Invalid episode limit.');const minRating=request.minRating==null||request.minRating===''?null:Number(request.minRating);if(minRating!==null&&(!finite(minRating)||minRating<1||minRating>10))throw new Error('Invalid minimum community rating.');const k=Math.max(1,Math.min(50,Math.floor(Number(request.k)||10)));
 const profile=new Map();const weight=b.configs.Content.weight;for(const h of history){for(const [i,v] of byId.get(h.id).vector)profile.set(i,(profile.get(i)||0)+(h.rating>=8?v*(weight==='uniform'?1:h.rating/10):0));}const norm=Math.hypot(...profile.values());const userFactor=model==='ALS'?foldIn(history,byId,b.configs.ALS):null;
 const scored=[];for(const x of b.items){if(hist.has(x.id)||(type&&x.type!==type)||(genres.length&&!genres.every(g=>x.genres.includes(g)))||(maxEpisodes!==null&&(x.episodes===null||x.episodes>maxEpisodes))||(minRating!==null&&(x.mean===null||x.mean<minRating)))continue;
 let native=null,reason='';if(model==='Popularity'){native=popularity(x,b);reason='Training-set popularity / rating';}
 if(model==='Item CF'){let num=0,den=0;for(const [j,s] of x.neighbors){if(hist.has(j)){num+=s*hist.get(j);den+=s;}}if(den>0){native=num/den;reason='Weighted ratings from learned item neighbors';}}
 if(model==='ALS'&&userFactor&&x.factor){native=dot(userFactor,x.factor);reason='ALS item factors with regularized new-user fold-in';}
 if(model==='Content'&&norm>0){let overlap=0,sum=0;for(const [i,v] of x.vector){if(profile.has(i)){sum+=profile.get(i)*v;overlap++;}}if(overlap){native=sum/norm;reason='Cosine similarity to your liked anime (rating ≥ 8)';}}
 const nativeScore=finite(native);const score=nativeScore?native:x.count;if(!nativeScore)reason='Popularity fallback: no native model score';
 scored.push({id:x.id,name:x.name,genres:x.genres,type:x.type,episodes:x.episodes,mean:x.mean,count:x.count,score,source:nativeScore?model:'Popularity fallback',reason,native:nativeScore});}
 scored.sort((a,c)=>Number(c.native)-Number(a.native)||c.score-a.score||c.count-a.count||a.id-c.id);
 return {model,total:scored.length,items:scored.slice(0,k),notice:history.length===0&&model!=='Popularity'?'No rating history: filtered popularity fallback. Add anime you have rated for personalization.':model==='Content'&&norm===0?'Content model needs at least one liked anime rated 8 or above.':model==='ALS'?'New-user fold-in uses trained ALS item factors; not the offline known-user evaluation.':null};
}
