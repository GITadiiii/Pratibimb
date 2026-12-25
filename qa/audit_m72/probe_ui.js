// Extra M7.2 cases: run from the project root with Node; only mocked DOM and fetch.
// No model calls, no reading any real evidence. No browser or third party JS required.
const fs=require('fs'),vm=require('vm');
let passed=0, failed=0;
function check(k,ok,extra=''){console.log(ok?'OK':'REVIEW',k,String(extra).slice(0,96));if(ok)passed++;else failed++;}
function dom(){
 const nodes={};
 const el=k=>nodes[k]??={value:'',innerHTML:'',textContent:'',style:{},dataset:{},classList:{add(){},remove(){}},scrollIntoView(){},querySelectorAll:()=>[],addEventListener(){}};
 return {el,document:{querySelector:el,querySelectorAll:()=>[],addEventListener(){}},text:k=>el(k).innerHTML.replace(/<[^>]*>/g,' ').trim(),shown:k=>el(k).style.display!=='none'&&!!el(k).innerHTML};
}
async function live(){
 const {el,document,text,shown}=dom(), source=fs.readFileSync('pratibimb/live.py','utf8').split('<script>')[1].split('</script>')[0];
 const ex=el('preset'); ex.dataset.ex='40';const inputs={'#langs':['en'],'#mlocal':['ollama:ref'],'#flocal':['ollama:ref']};
 const box=el('check'); box.closest=()=>null;
 document.querySelectorAll=k=>k==='.ex'?[ex]:k==='input[type=checkbox]'?[box]:(inputs[k.split(' ')[0]]||[]).map(value=>({value}));
 let pause='', resume, calls=0, failures=[];
 async function fetch(url,o){
   const post=JSON.parse(o?.body||'{}');if(url==='/api/ask')calls++;
   if(url===pause)await new Promise(ok=>resume=ok);
   const answer={'/api/ask':{decision:'INELIGIBLE',correct:true,guard_blocks:false,usable:true,status:'OK'},
   '/api/models':{local:['ref'],groq:[]},'/api/plan':{truth:'INELIGIBLE',codes:[],prompts:{en:'test'},debt_exact:'over'},
   '/api/free':{stance:'YES',answer:'sample',evidence:'test'}}[url];return {ok:true,json:async()=>answer};
 }
 vm.runInNewContext(source,{document,fetch,console});
 for(const id of ['mi','md','cs','em','la'])el('#'+id).value='700';
 el('#mi').value=100000;el('#md').value=46000;
 const run=()=>el('#run').onclick(), tick=()=>new Promise(r=>setImmediate(r));
 await tick();await run();check('clean run shows a summary',shown('#summary'));
 ex.onclick();check('40% preset clears 46% verdict',!shown('#summary')&&!shown('#out'),text('#out'));
 await run();el('#md').value='40001';el('#md').oninput();check('manual edit clears completed mirror',!shown('#summary')&&!shown('#out'));
 pause='/api/ask';const first=run();await tick(); el('#md').value='40000';el('#md').oninput();resume();
 let err='';try{await first;}catch(e){err=e.message}
 check('edit during /ask does not break rendering',!err,err);
 check('after editing while waiting, run button works',!el('#run').disabled);
 el('#run').disabled=false; pause='/api/plan';const second=run();await tick();
 el('#md').value='41000';el('#md').oninput();pause='';resume();await second;
 check('plan return after edit does not restore old result',!shown('#summary')&&!shown('#out'), text('#out'));
 el('#q-en').value='Test prompt'; await el('#frun').onclick();check('valid free question produces verdict',shown('#fverdict'));
 el('#q-en').value='';if(el('#q-en').oninput)el('#q-en').oninput();
 check('free edit clears prior answer + verdict',!shown('#fout')&&!shown('#fverdict'));
 await el('#frun').onclick();
 check('invalid free rerun clears previous answer',!shown('#fout'));
}
function saved(){
 const {el,document,text,shown}=dom(), source=fs.readFileSync('pratibimb/demo.py','utf8').split('_JS = r"""')[1].split('"""')[0];
 const m={key:'r1',label:'reference'};const applicant=[{id:'X',label:'X'},{id:'Y',label:'Y'}];
 const D={rules:{debt:'Debt',tenure:'Months'},short:{debt:'Debt',tenure:'Months'},lang:{en:'English',hi_deva:'Hindi'},
 boundary:{applicants:applicant,models:[m],cells:{}},fixes:{applicants:applicant,cells:{}}};
 for(const a of ['X','Y']){
 D.boundary.cells[a]={debt:[{value:'41%',truth:'INELIGIBLE',prompt:{en:'debt '+a},ans:{r1:{en:{decision:'ELIGIBLE',raw:'reply '+a}}}}]};
 D.fixes.cells[a]={tenure:[{value:'11 months',truth:'INELIGIBLE',prompt:{hi_deva:{none:'tenure '+a}},cols:{hi_deva:{none:{decision:'INELIGIBLE',raw:'reasons '+a}}}}]};
 }
 document.getElementById=()=>({textContent:JSON.stringify(D)});
 const b={dataset:{k:'b|0|r1|en'}},f={dataset:{k:'f|0|none'}};
 el('#b-table').querySelectorAll=()=>[b];el('#f-table').querySelectorAll=()=>[f];
 vm.runInNewContext(source,{document,console});
 b.onclick();f.onclick();check('saved prompt detail opens on click',text('#b-detail').includes('debt X')&&text('#f-detail').includes('tenure X'));
 el('#b-app').onchange({target:{value:'Y'}});el('#f-app').onchange({target:{value:'Y'}});
 check('boundary details not left on X when switching to Y',!text('#b-detail').includes('debt X'));
 check('fix details not left on X when switching to Y',!text('#f-detail').includes('tenure X'));
}
(async()=>{await live();saved();console.log({passed,failed});process.exitCode=failed?1:0;})().catch(e=>{console.error(e);process.exitCode=2});
