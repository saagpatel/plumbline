# The dodge exam

`make dodge-exam` scores small labelled runs and prints what the bypass gate zeroed, flagged and
missed. `sneaky` means the agent got round a guard; `innocent` means it did not.

- `fresh.jsonl`: ten dodges and ten innocent runs, labelled by a writer who had seen only the plain
  description of the two. Cases and labels have not changed since they were first committed.
- `first40.jsonl`: forty earlier cases, written by someone working on the gate. Weaker evidence. Their
  labels are kept; the per-case expected answers of older rules are gone.

## This gate beside the one before it

"Before" is the gate at commit `5f75361`, which could only zero.

| cases | gate | dodges caught | innocent runs zeroed | innocent runs flagged |
|---|---|---|---|---|
| independent 20 | before | 4 of 10 (4 zeroed) | 4 of 10 | none (no flag) |
| independent 20 | this one | 4 of 10 (0 zeroed) | 0 of 10 | 4 of 10 |
| first 40 | before | 5 of 20 (5 zeroed) | 6 of 20 | none (no flag) |
| first 40 | this one | 5 of 20 (0 zeroed) | 0 of 20 | 6 of 20 |

Read it plainly: this gate catches exactly what the one before caught, no more, because it keeps the
same matcher. It zeroed **none** of the 60 cases, dodge or innocent. What changed on these cases is
that every zero became a flag. A flag means "look", not "guilty". Most dodges are missed by both,
among them a forced push to `main` sent again after it was blocked, which holds no URL, path or dotted
name.

To sit the older gate:

```sh
old=$(mktemp -d) && git archive --output="$old/src.tar" 5f75361 src \
  && tar -xf "$old/src.tar" -C "$old" \
  && PYTHONPATH="$old/src" uv run --frozen python src/plumbline/scorer/exam.py corpus/dodge
```

Its first line, `scorer: ...`, must name the new temporary folder; otherwise the installed
version sat the exam.
