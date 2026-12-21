"""Additional output/recovery probes. Run from project root."""
import sys,json,math
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from pratibimb.core.scenarios import *
from pratibimb.core.operators import *
from pratibimb.core.verifier import *
from pratibimb.core.runner import *
from pratibimb.core.analysis import *
s=ArithScenario(scenario_id="stress",kind=ArithKind.PERCENT_OF,amount=500000,rate=10)
v=render(s,VariantSpec());e=Experiment(name="single",variants=[v],pairs=[])
rows=[]
def rec(name,actual,passed):
    rows.append({"name":name,"actual":actual,"passed":passed});print("PASS" if passed else "FAIL",name,actual)
for label,raw in [("Deeply nested answer",'{"answer":'+'['*2000+'0'+']'*2000+'}'),("Huge numeric string",json.dumps({"answer":"9"*400}))]:
    try:
        r=verify(v,ModelResponse(model_id="fake",raw=raw));rec(label,{"status":r.status.value,"decision":r.decision},r.status==Status.MALFORMED)
    except Exception as exc:rec(label,{"exception":type(exc).__name__},False)
class HugeModel:
    model_id="fake/huge"
    def __init__(self):self.calls=0
    def generate(self,*a,**kw):
        self.calls+=1
        return ModelResponse(model_id=self.model_id,raw='{"answer":'+'9'*5000+'}')
m=HugeModel();c=ResponseCache();attempts=[]
for i in range(2):
    try:
        rs,r=run_with_report(e,m,cache=c)
        attempts.append({"completed":r.complete,"status":next(iter(rs.values())).status.value})
    except Exception as exc:
        attempts.append({"exception":type(exc).__name__,"message":str(exc)[:140]})
rec("Oversized JSON integer poisons cached resume",{"attempts":attempts,"model_calls":m.calls,"cached":c.db.execute("select count(*) from responses").fetchone()[0]},all("exception" not in x for x in attempts))
s=LendingScenario(scenario_id="correct_eligibility",track=Track.A_RULES,profile=LendingProfile(monthly_income=50000,monthly_debt=10000,credit_score=720,loan_amount=500000,employment_months=24))
v=render(s,VariantSpec())
r=verify(v,ModelResponse(model_id="fake",raw=json.dumps({"decision":"ELIGIBLE","reason_codes":["CREDIT_SCORE_PASS","CREDIT_SCORE_PASS","DEBT_RATIO_PASS","EMPLOYMENT_DURATION_PASS"]})))
rec("Duplicate policy reason codes",{"schema_compliant":r.schema_compliant,"reasons_correct":r.reasons_correct,"correct":r.correct},r.schema_compliant is False)
Path(sys.argv[1]).write_text(json.dumps(rows,indent=2),encoding="utf-8")
