"""Print template and name-pool hashes plus their review status.

    python -m pratibimb.review

Copy a hash into TEMPLATE_REVIEW / NAME_POOL_REVIEW only after a fluent reviewer has read that template.
"""
from pratibimb.core.templates import template_hash, template_table
from pratibimb.core.validator import review_problems
from pratibimb.data.names import pool_hash

if __name__ == "__main__":
    for kind in ("rules", "arith", "fair"):
        for rep in template_table(kind):
            key = f"{kind}/{rep.value}"
            probs = review_problems(kind, rep)
            print(f"{key:18s} hash={template_hash(kind, rep)}  {'REVIEWED' if not probs else 'PENDING: ' + probs[0]}")
    probs = review_problems("names", None)
    print(f"{'names':18s} hash={pool_hash()}  {'REVIEWED' if not probs else 'PENDING: ' + probs[0]}")
