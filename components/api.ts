"use client";
import {createClient, SupabaseClient} from "@supabase/supabase-js";
import createFetchClient from "openapi-fetch";
import type {paths} from "../packages/api_client/schema";

type Connection = {apiOrigin?: string; supabaseUrl?: string; supabasePublishableKey?: string};
let connection:Connection = {};
let initialization:Promise<void>|undefined;
let auth:SupabaseClient|undefined;
let renewal:Promise<string|null>|undefined;

function publicOrigin(value:unknown){
 if(typeof value!=="string"||!value) return undefined;
 try{
   const url=new URL(value);
   const local=["localhost","127.0.0.1","[::1]"].includes(url.hostname);
   if(url.username||url.password||url.search||url.hash||url.pathname!=="/") return undefined;
   if(url.protocol==="https:"||local&&url.protocol==="http:")return url.origin;
 }catch{ return undefined; }
}

// This file accepts only public browser connection details. Database, broker, and
// object-store credentials belong exclusively to the backend environment.
export function initializeConnection(){
 if(typeof window==="undefined")return Promise.resolve();
 return initialization??=fetch("/spectralab-config.json",{cache:"no-store",signal:AbortSignal.timeout(4000)})
   .then(async r=>{
     if(!r.ok)return;
     const raw=await r.json();
     if(!raw||typeof raw!=="object")return;
     const key=raw.supabasePublishableKey;
     let publishable:string|undefined;
     if(typeof key==="string"&&key.startsWith("sb_publishable_")&&key.length<1024){publishable=key;}
     else if(typeof key==="string"&&key.length<2048){
       try{if(JSON.parse(atob(key.split(".")[1].replaceAll("-","+").replaceAll("_","/"))).role==="anon")publishable=key;}
       catch{/* Malformed keys cannot configure browser auth. */}
     }
     connection={apiOrigin:raw.apiOrigin==="same-origin"?raw.apiOrigin:publicOrigin(raw.apiOrigin),supabaseUrl:publicOrigin(raw.supabaseUrl),supabasePublishableKey:publishable};
   }).catch(()=>{});
}

const address=()=>{
 const value=connection.apiOrigin??process.env.NEXT_PUBLIC_SPECTRA_API;
 if(value==="same-origin")return typeof location==="undefined"?"":location.origin;
 return publicOrigin(value)||(typeof location!=="undefined"&&["localhost","127.0.0.1"].includes(location.hostname)?"http://"+location.hostname+":8000":"");
};
export function sessionClient(){
 const url=connection.supabaseUrl??process.env.NEXT_PUBLIC_SUPABASE_URL;
 const key=connection.supabasePublishableKey??process.env.NEXT_PUBLIC_SUPABASE_KEY;
 if(!url||!key)return null;
 return auth??=createClient(url,key);
}
function refreshToken(client:SupabaseClient,current:string){
 return renewal??=(async()=>{
   const session=(await client.auth.getSession()).data.session;
   if(session&&session.access_token!==current)return session.access_token;
   if(!session)return null;
   const result=await client.auth.refreshSession();
   return result.data.session?.access_token??null;
 })().catch(()=>null).finally(()=>{renewal=undefined;});
}
export const connected=()=>!!address();
async function request(path:string,init:RequestInit,hasBody=false){
 const outgoing=new Headers(init.headers);
 if(hasBody&&!outgoing.has("Content-Type"))outgoing.set("Content-Type","application/json");
 const client=sessionClient();
 const token=client?(await client.auth.getSession()).data.session?.access_token:null;
 if(token)outgoing.set("Authorization","Bearer "+token);
 let response=await fetch(path,{...init,headers:outgoing});
 // Authorization is checked by the API before mutations. Only retry reads
 // and submissions with their prior idempotency key after renewing a session.
 if(response.status===401&&client&&token&&((init.method??"GET")==="GET"||outgoing.has("Idempotency-Key"))){
   const fresh=await refreshToken(client,token);
   if(fresh){
     outgoing.set("Authorization","Bearer "+fresh);
     response=await fetch(path,{...init,headers:outgoing});
   }
 }
 return response;
}
export async function fetchApi(route:string,init:RequestInit={}){
 await initializeConnection();
 if(!address())throw Error("The hosted research API is unavailable. The evaluated pilot can still run in your browser.");
 const response=await request(address()+"/api/v1"+route,init,typeof init.body==="string");
 if(!response.ok){
   const body=await response.json().catch(()=>null);
   const value=body?.error?.message??body?.detail;
   const error=new Error(typeof value==="string"?value:Array.isArray(value)?value.map(x=>x.msg).join(" "):"Request failed ("+response.status+").");
   Object.assign(error,{status:response.status});throw error;
 }
 return response;
}
export async function api<T>(route:string,init?:RequestInit):Promise<T>{return (await fetchApi(route,init)).json();}
export async function launchRun(workspace:string,body:paths["/api/v1/workspaces/{workspace}/experiments/pilot/runs"]["post"]["requestBody"]["content"]["application/json"],key:string){
 await initializeConnection();
 if(!address())throw Error("The hosted research API is unavailable.");
 const client=createFetchClient<paths>({baseUrl:address(),fetch:req=>request(req.url,{method:req.method,body:JSON.stringify(body),headers:req.headers,signal:req.signal})});
 const result=await client.POST("/api/v1/workspaces/{workspace}/experiments/pilot/runs",{params:{path:{workspace},header:{"Idempotency-Key":key}},body});
 if(!result.data){const payload=result.error as {error?:{message:string};detail?:{msg:string}[]}|undefined;throw Error(payload?.error?.message??payload?.detail?.map(x=>x.msg).join(" ")??"Unable to launch the job.");}
 return result.data;
}
export async function watchEvents(root:string,id:string,last:number,signal:AbortSignal,onEvent:(data:JobEvent)=>void){
 const response=await fetchApi(root+"/runs/"+id+"/events",{headers:{Accept:"text/event-stream","Last-Event-ID":String(last)},signal});
 const reader=response.body?.pipeThrough(new TextDecoderStream()).getReader();
 if(!reader)return;
 let buffer="";
 try{for(;;){
   const {value,done}=await reader.read();if(done)break;buffer+=value;
   let end:number;
   while((end=buffer.indexOf("\n\n"))>=0){
     const packet=buffer.slice(0,end);buffer=buffer.slice(end+2);
     const payload=packet.split("\n").find(line=>line.startsWith("data: "));
     if(payload)onEvent(JSON.parse(payload.slice(6)));
   }
 }}finally{reader.releaseLock();}
}
export type JobEvent={id:number;stage:string;at:string;epoch?:number;epochs?:number;validation?:number;message?:string;reason?:string;attempt?:number};
