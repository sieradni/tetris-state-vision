from pathlib import Path

bug = Path("docs/BUG_LOG.md")
text = bug.read_text(encoding="utf-8")
assert "## V-256" not in text
anchor = "## V-255 - CLOSED:"
assert anchor in text
entry = """## V-256 - CLOSED: EXP-038's fit read a field the training rows do not carry, then broadcast shapes

Two repairs before EXP-038's read could run. `training_population()` rows carry `name`, `split`,
`group_index` and `view` but no `client`, so the fit's first attempt died on `KeyError: 'client'`
(`runs/exp038-fit-job.json`, exit `1`); the instrument now derives the label from the row name. The
read then dropped all `15` boards because the coefficient matrix `(11, 2)` was multiplied
element-wise with the feature vector `(11,)`; it is now the matrix-vector product `weight.T @ x`,
pinned by `test_predict_reads_the_two_cell_correction_from_a_coefficient_matrix`. Two further
receipts are history, not evidence: `runs/exp038-read-r1-job.json` (the broadcast bug) and
`runs/exp038-fit-r3-job.json` (green, but admitted from a dirty tree); both are superseded by
`runs/exp038-read-r3-job.json` and `runs/exp038-fit-r4-job.json` at clean head `4a9a6f6`.

"""
bug.write_text(text.replace(anchor, entry + anchor, 1), encoding="utf-8")

test = Path("tests/test_reader_refine_038.py")
body = test.read_text(encoding="utf-8")
old = """        written = dict(self.written())
        written.pop("verification", None)  # added by the closing pass, checked separately
        self.assertEqual(written, rebuilt)"""
new = """        written = dict(self.written())
        written.pop("verification", None)  # added by the closing pass, checked separately
        rebuilt.pop("verification", None)
        self.assertEqual(written, rebuilt)"""
assert old in body
test.write_text(body.replace(old, new, 1), encoding="utf-8")
print("V-256 written and the aggregate comparison narrowed to the journal-derived body")
