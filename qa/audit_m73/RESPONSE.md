# M8 response to the M7.3 release checks

1. Free questions: markdown is stripped before reading the opening answer, and any sentence that pairs a negation
   with a knowing/deciding word (not certain, don't know, cannot tell, maloom nahi, आश्वस्त नहीं) is a hedge:
   NEEDS REVIEW if the reply also answers, UNCLEAR if it gives no answer. extra_cases.py: 7/12 flagged -> 0/12.
   The structured Mirror tab remains the one for judging; free-text scores stay exploratory.
2. Certificate folder: the release gate now prints a NOTE for every file that is not a certificate JSON+HTML pair
   (stray pages, .html.old backups). Nothing is deleted.
3. Portable package: `python -m pratibimb.export` writes an allow-listed `results/` folder (confirmed certificates
   only, a new answers.sqlite with only the rows they and the demo need, demo + dashboard linked to them,
   VERIFY.md, SHA-256 manifest) and refuses to finish unless it verifies itself. A judge runs
   `python -m pratibimb.export --verify results`. tests/test_m8_export.py covers allow-listing and tampering.
