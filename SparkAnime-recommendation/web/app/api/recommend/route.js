import {getBundle} from '../../../lib/bundle.mjs';import {recommendations} from '../../../lib/recommend.mjs';
export const runtime='nodejs';export const dynamic='force-dynamic';
export async function POST(req){let b;try{b=await getBundle()}catch{return Response.json({error:'Trained model bundle missing or invalid. Export it from the Kaggle notebook.'},{status:503})}try{const body=await req.text();if(body.length>20000)throw new Error('Request too large.');return Response.json(recommendations(b,JSON.parse(body)));}catch(e){return Response.json({error:e.message},{status:400});}}
