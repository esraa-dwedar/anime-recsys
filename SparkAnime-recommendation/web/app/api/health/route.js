import {getBundle} from '../../../lib/bundle.mjs';export const runtime='nodejs';export const dynamic='force-dynamic';
export async function GET(){try{const b=await getBundle();return Response.json({ready:true,items:b.items.length,profile:b.profile,created:b.created});}catch{return Response.json({ready:false,error:'Trained bundle unavailable'},{status:503});}}
