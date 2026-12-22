import {readFile} from 'node:fs/promises';import path from 'node:path';import {validateBundle} from './recommend.mjs';
let cached;
export async function getBundle(){if(!cached){cached=readFile(path.join(process.cwd(),'data','model_bundle.json'),'utf8').then(x=>validateBundle(JSON.parse(x))).catch(e=>{cached=null;throw e;});}return cached;}
