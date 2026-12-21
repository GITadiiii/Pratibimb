"""Run from an extracted Pratibimb-main repository; 200 deterministic seeds."""
import sys
from pathlib import Path
sys.path.insert(0,str(Path.cwd()))
from pratibimb.core.reference import PromptOnlyReferenceModel
from pratibimb.core.scenarios import generate_lending,generate_arith,Track
from pratibimb.core.operators import build_experiment_a
from pratibimb.core.verifier import verify
from pratibimb.core.models import GenConfig
from collections import Counter
r=PromptOnlyReferenceModel(); total=0; failures=Counter(); examples=[]
for seed in range(200):
    exp=build_experiment_a(generate_lending(10,Track.A_RULES,seed=seed)+generate_arith(10,seed=seed+1000))
    for v in exp.variants:
        total+=1
        resp=r.generate(v.prompt,GenConfig())
        result=verify(v,resp)
        if result.correct is not True:
            failures[str(v.spec.rep)]+=1
            if len(examples)<5: examples.append((v.prompt,resp.raw,result.model_dump_json()))
print("seeds=200", "variants=",total,"failures=",dict(failures),"total_failures=",sum(failures.values()))
for ex in examples:print(ex)
