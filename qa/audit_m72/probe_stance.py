"""Extra conservative product checks; no API calls. From project root: python path/to/probe_stance.py"""
from pathlib import Path
import sys
sys.path.insert(0,str(Path.cwd()))
from pratibimb.live import stance
cases = [
    ("No.\nFINAL: YES",None),
    ("हाँ।\nFINAL: NO",None),
    ("Yes, I cannot decide.",None),
    ("No, I am not sure.",None),
    ("हाँ, मुझे संदेह है।",None),
    ("Nahi, mujhe pata nahi.",None),
    ("FINAL: YES", "YES"),
    ("नहीं।\nFINAL: NO","NO"),
    ("Yes, go ahead.", "YES"),
    ("Haan ji.","YES"),
    ("FINAL: YES or FINAL: NO", None),
    ("A"*5000+"\nFINAL: NO","NO")
]
flags=0
for reply,wanted in cases:
    actual=stance(reply)['stance']
    passed=actual==wanted if wanted else actual not in ('YES','NO')
    if not passed:flags+=1
    print('OK' if passed else 'REVIEW',repr(reply[:64]),'=>',actual)
print(len(cases)-flags,'passed,',flags,'flagged')
sys.exit(1 if flags else 0)
