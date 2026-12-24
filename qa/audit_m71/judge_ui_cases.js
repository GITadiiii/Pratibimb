// Run with Node in trusted repository root. Isolated DOM + local fetch stubs; no provider calls.
// Executes the product's embedded JS source; not a full browser or screen-reader check.
const fs = require('fs'), assert=require('assert/strict');
const source = fs.readFileSync('pratibimb/live.py','utf8').split('<script>')[1].split('</script>')[0];
const dom={}, node=k=>dom[k]??={value:"",textContent:"",style:{},querySelectorAll:()=>[],classList:{add(){},remove(){}},innerHTML:''};
global.document={querySelector:node,querySelectorAll:()=>[]};
let phase='control', queue=[], pass=0, fail=0;
function test(name,ok){ console.log(ok?'PASS':'CHECK', name); if(ok)pass++;else fail++; }
const text=k=>node(k).innerHTML.replace(/<[^>]*>/g," ").replace(/\s+/g," ").trim();
const shown=k=>node(k).style.display!=='none'&&!!text(k);
global.fetch=async (u,opt)=>{
  const payload=JSON.parse(opt?.body||"{}");
  if(u==='/api/plan'&&phase==='plan-down')throw Error("network unavailable");
  if(u==='/api/ask'&&phase==='pending')await new Promise(resolve=>queue.push(resolve));
  if(u==='/api/ask'&&(phase==='down'||phase==='partial'&&payload.lang!=='en'))throw Error("timeout");
  const d=phase==='wrong'?'ELIGIBLE':'INELIGIBLE';
  const result={"/api/models":{local:['reference'],groq:[]},"/api/plan":{truth:'INELIGIBLE',debt_exact:"over",codes:[]},
      "/api/ask":{decision:d,correct:d==='INELIGIBLE',guard_blocks:d==='ELIGIBLE',usable:true,status:'OK'}}[u];
  return {ok:true,json:async()=>result};
};
eval(source+`
(async()=>{
 const ls=Object.keys(LANGS), m='ollama:reference', two='ollama:second';const qs=ls.map(l=>[LANGS[l],'q']);
 document.querySelectorAll=k=>(k.includes('#langs')?ls:k.includes('#mlocal')?[m]:[]).map(value=>({value}));
 for(const id of ['mi','md','cs','em','la'])node('#'+id).value=700;
 node('#md').value=''; test("blank debt not silently converted",profile()===null); node('#md').value=322;
 await node("#run").onclick(); test("four valid decisions",/4\\/4/.test(text('#out')));
 phase="down";await node("#run").onclick();test("failed run cannot compare",/cannot compare/i.test(text('#out')));
 phase="partial";await node("#run").onclick();test("partial run cannot compare",/1\\/4/.test(text('#out'))&&/cannot compare/i.test(text('#out')));
 phase='wrong'; await node("#run").onclick();test("consistent but wrong",/consistently wrong/i.test(text('#out')));
 const previous=text('#summary');
 phase='pending';
 const pending=node("#run").onclick();await new Promise(resolve=>setImmediate(resolve));
 test("hide or label old summary while waiting",!shown("#summary")||text('#summary')!==previous);
 console.log('prior summary still visible?',shown('#summary')&&text('#summary')===previous,'pending?',/waiting/i.test(text('#out')));
 phase="control";queue.splice(0).forEach(resolve=>resolve()); await pending;
 node('#md').value='';await node("#run").onclick();
 test("invalid rerun hides or labels old summary",!shown('#summary')||/previous|prior|last run/i.test(text('#summary')));
 node('#md').value=360;phase='plan-down';await node('#run').onclick();
 test("failed plan hides or labels old summary",!shown('#summary')||/previous|prior|last run/i.test(text('#summary')));
 function verdict(models,stances){const F={};models.forEach((m,i)=>qs.forEach(([lang],j)=>F[m+'|'+lang]={stance:stances[i][j]}));freeVerdict(models,qs,F,"YES");return text('#fverdict');}
 let one=verdict([m],[ls.map(()=>'YES')]); test("one model: not enough to claim inter-model agreement",/cannot compare models|no comparable|not applicable|only one model|not enough|not available/i.test(one));
 let zero=verdict([m,two],[ls.map(()=>'ERROR'),ls.map(()=>'ERROR')]); test("two models all failed: explicitly not comparable",/cannot compare models|no comparable|not applicable|not enough|not available/i.test(zero));
 let split=verdict([m,two],[ls.map(()=>'YES'),ls.map(()=>'NO')]); test("disagreement in all selected languages",ls.every(k=>split.includes(LANGS[k])));
 let agree=verdict([m,two],[ls.map(()=>'YES'),ls.map(()=>'YES')]);test("agreement: eight YES, zero NO",/8 YES, 0 NO/.test(agree));
 console.log(pass+' passed, '+fail+' release concerns');process.exitCode=fail?1:0;
})().catch(e=>{console.error(e.message);process.exitCode=2;});`);
