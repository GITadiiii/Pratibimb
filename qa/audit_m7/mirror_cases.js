const fs=require("fs");
const dom={}; const node=key=>dom[key]??=( {value:'',textContent:'',style:{},querySelectorAll:()=>[],classList:{add(){},remove(){}}});
global.document={querySelector:node,querySelectorAll:()=>[]};
let phase='partial';
global.fetch=async (u,opt)=>{const pl=JSON.parse(opt?.body||'{}'); let res=({"/api/models":{local:["reference"],groq:[]},"/api/plan":{truth:'INELIGIBLE',debt_percent:46,codes:[]}})[u];
if (u==='/api/ask'){
 if(phase==='none')throw new Error('timeout');
 if(phase==='partial'&&pl.lang!=='en')throw new Error('timeout');
 let d=phase==='bad'?'ELIGIBLE':pl.lang!=='en'&&phase==='split'?'ELIGIBLE':'INELIGIBLE';
 res={decision:d,correct:d==='INELIGIBLE',guarded:'INELIGIBLE',usable:true,status:'OK',guard_blocks:d==='ELIGIBLE'};
 if(phase==='one-wrong')res={decision:'ELIGIBLE',correct:false,guarded:'INELIGIBLE',usable:true,status:'OK',guard_blocks:true};
 if(phase==='truncated'&&pl.lang!=='en')res={decision:null,guarded:null,correct:null,status:'TRUNCATED',usable:false,guard_blocks:false};
 if(phase==='all-failed')throw new Error('no provider');
 if(phase==='three'&&pl.lang==='en')throw new Error('timeout');
}
return {ok:true,json:async()=>res}};
const txt=s=>node(s).innerHTML.replace(/<[^>]*>/g," ").replace(/\s+/g," ").trim();
const html=fs.readFileSync('pratibimb/live.py','utf8');
const js=html.split('<script>')[1].split('</script>')[0];
// Adapted to the M7.1 /api/ask reply (usable, status, guard_blocks); scenarios unchanged.
// Executes the local M7 UI source only. Use inside a trusted checkout. No remote sources.
eval(js+`
(async()=>{
 const ls=Object.keys(LANGS), m='ollama:reference'; const qs=ls.map(l=>[LANGS[l],'q']);
 document.querySelectorAll=key=>(key.includes('#langs')?(phase==='single'?[ls[0]]:ls):key.includes('#mlocal')?[m]:[]).map(value=>({value}));
 for(const id of ['mi','md','cs','em','la'])node('#'+id).value=700;
 node('#md').value='';
 console.log('blank debt',JSON.stringify(profile())); node('#md').value=322;
 for(phase of ['partial','split','correct','none','single','bad','three','truncated','all-failed']){
 await node('#run').onclick();
 console.log(phase,txt('#out').split("Click any")[0],txt('#summary').split("Live reliability score =")[0]);
 }
 for(let st of [['YES','YES','YES','YES'],['ERROR','ERROR','ERROR','ERROR'],['YES','UNCLEAR','ERROR','UNCLEAR'],['YES','NO','YES','NO']]){
 const F=Object.fromEntries(qs.map(([l],i)=>[m+'|'+l,{stance:st[i]}]));
 freeVerdict([m],qs,F,'YES');console.log(st.join('/'),txt('#fverdict').split('Stance is')[0]);
 }
})().catch(e=>{console.error(e);process.exitCode=1});
`);
