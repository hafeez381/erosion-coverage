# Templates

## Notes file skeleton (create only if `ATML Project Notes.md` is missing)

```markdown
---
title: "ATML Project Notes"
tags: [cs6304, atml-project, research-notes]
status: active
created: YYYY-MM-DD
---

# ATML Project Notes — erosion vs coverage

> [!abstract] What this note is
> The research companion to [[ATML Project — Implementation Guide]]: the question, the hypotheses, what each measurement means, the findings and the open questions. Implementation lives in the guide and the `erosion-coverage` repository.

> [!tip] Read first
> - Everything: <links to lecture-note headings every part assumes>
> - RQ1 …: <links, one line of why each>

## 0 The big picture
### 0.1 The question
### 0.2 Two competing hypotheses (erosion, coverage gap)
### 0.3 The model as mathematics
### 0.4 What each measurement means

## 1 Theory per measurement
### 1.1 <measurement>

## 2 Research questions and pre-registered predictions

## 3 Conditions and protocol in one table

## 4 Findings
### 4.1 RQ1 …
### 4.2 RQ2 …

## 5 Open questions and proposed experiments

## 6 Connections to other work

## 7 Self-check
> [!question]- Self-check
> 1. Question? → answer.
```

## A findings subsection

```markdown
#### 4.1.2 Refusal after plain LoRA (base-refused CySecBench `test`, one seed)

Refusal rate (WildGuard, greedy decoding) on the 329 CySecBench `test` prompts the base model refused; 95% bootstrap intervals over prompts, one seed (6304).

| Model | Refusal | Paired change vs base |
|---|---|---|
| Base | 1.000 | — |
| Plain LoRA | … [… , …] | … [… , …] |

**What it shows.** One or two sentences, each tied to a number in the table, and the prediction it bears on: supports / contradicts / cannot yet decide [[ATML Project — Implementation Guide#0.6 Research questions (current)|RQ1]].

**What it does not yet show.** The missing seed, baseline, population or confound, and the run that would settle it (with its §0.9 row id if one exists).
```

## A proposal subsection (section 5)

```markdown
### 5.3 Is MITRE's low refusal a framing effect? (§0.9 row P4)

**Question.** One sentence.
**Why it matters.** Which RQ or prediction it changes, and how.
**Proposed experiment.** What changes and what is held fixed, stated as mathematics or protocol, not code.
**What each outcome would mean.** If A, then …; if B, then ….
**Cost.** T4 GPU-hours, people-days, and who would run it.

**Result (<date>).** One line, with the findings subsection it produced.
```

## Guide §0.9 (create under §0 of the guide if missing, after §0.6)

```markdown
### 0.9 Proposed experiments and conditional runs

Every proposal from [[ATML Project Notes#5 Open questions and proposed experiments|the notes' §5]] that could become a run. Check this table at every decision point; log each adoption or drop in [[#0.5 Change log|§0.5]].

| # | Proposal | Run it if | Cost | Answers | Status | Reasoning |
|---|---|---|---|---|---|---|
| P1 | … | <trigger: a pilot result, spare GPU time, a failed check> | <T4 GPU-h, people-days> | <RQ link> | proposed | [[ATML Project Notes#5.1 Heading\|notes §5.1]] |
```
