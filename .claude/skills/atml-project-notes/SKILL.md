---
name: atml-project-notes
description: Keep the research notes of the CS6304 ATML group project ("Diagnosing and Blocking Alignment Erosion Under Fine-Tuning via Discriminative Domain-Invariant Subspaces") up to date. Use after finishing any C-task, GPU job, evaluation or pilot of the project, when a result arrives, when an idea or proposed experiment comes up, or when asked to update the project notes, findings, open questions or the guide's proposed-experiments table (§0.9). Also use before starting a run, to check §0.9 for a conditional run whose trigger has fired.
---

# ATML project notes

The team (Abdul Hafeez, Rana Taqveem Ul Hassan, Abdullah Azhar, Rohiya Shafiq) keeps two documents in the `atml-course` repository, folder `ATML Project/`:

| File | Holds | Who edits |
|---|---|---|
| `ATML Project — Implementation Guide.md` | how to build everything: tasks C0–C21, decisions, config, interfaces, change log (§0.5), proposed-experiments table (§0.9), the GPU runs and their status (§5.1) | whoever changes the plan |
| `ATML Project Notes.md` | the research side: the question, hypotheses, theory per measurement, findings, open questions, proposals, self-check | whoever produces a result or an idea |

The code lives in a separate repository, `erosion-coverage`. The notes never describe it.

## When to run

- **After a C-task, a GPU job, an evaluation or a pilot finishes:** add its findings (step 3), update any §0.9 row it affects (step 4), and the run's status in §5.1 (step 5).
- **When an idea, doubt or proposed experiment comes up** (in conversation, in a result, in a paper): add it to Open questions and proposed experiments, and give it a §0.9 row if it could become a run.
- **Before starting any run, and at every decision point** (a gate, a sync, a failed check): read §0.9 and say whether any row's "Run it if" trigger has fired.

Ideas and decisions go into the notes or the guide, never only into the chat reply: the team rarely rereads chat. The reply only points to where you wrote them.

## Steps

1. **Sync first.** `git pull` in the `atml-course` repository before reading or editing. If the notes file does not exist yet, create it from [TEMPLATE.md](TEMPLATE.md).
2. **Read what you need.** The notes file in full; the guide's §0.5 change log, §0.6 research questions, §0.9 table, §5.1 runs, the design decisions the result depends on (§4) and the task you just finished; the result files the run produced (`results/<run>/` in `erosion-coverage`: `summary.json`, `meta.json`, per-prompt label and score tables). Copy every number from those files, through one script that prints every number the table needs, never from memory or from a chat summary.
3. **Write the findings.** In the `## 4 Findings` section, under the RQ it informs, add a subsection in the format of TEMPLATE.md: a lead-in sentence with the setting, then a table of the numbers, then **What it shows**, then **What it does not yet show** (the confound, the missing seed, the missing baseline, the population it was not measured on). State each number with its unit, population (for example base-refused CySecBench `test`, 329 prompts), judge, seed count and interval. Compare against the prediction the guide and say whether the result supports it, contradicts it or cannot yet decide.
4. **Update the guide's §0.9 table** (`### 0.9 Proposed experiments and conditional runs`, columns `# | Proposal | Run it if | Cost | Answers | Status | Reasoning`):
   - Every proposal in the notes that could become a run has exactly one row, the row's Reasoning cell links back to the notes subsection (`[[ATML Project Notes#5.3 Heading|Project notes §5.3]]`), and the notes subsection names its row (`§0.9 row P4`).
   - Status is one of: `proposed`; `waiting on <X>` (name the result or task); `adopted` (who or which task runs it, e.g. `adopted → [[#C14a …|C14a]]`); `dropped` (with the reason).
   - When a row's run finishes, append `**Run <date>**: <one-line result> ([[ATML Project Notes#4.x Heading|Project notes §4.x]])` to its Status cell.
   - When a row becomes adopted or dropped, add a line to the §0.5 change log (date, change, why, by).
   - Row ids `P1, P2, …` are stable: never renumber; a new proposal gets the next id.
5. **Update the guide's bookkeeping.** In §5.1, set the run's Status cell (done with the date, platform and measured GPU-hours, or what it waits on). Under the finished task's Owner line, add `**Status (<date>):** done — <one line>, [[ATML Project Notes#4.x Heading|Project notes §4.x]]`.
6. **Update the theory** only if the result needs a concept the notes do not explain yet (Theory rules below).
7. **Extend the self-check** with one or two conceptual questions the new result raises.
8. **Verify the rendering** (checklist below), then commit and push:
   - `git add` the two file paths explicitly, never `git add .` or `-A`.
   - One Conventional-Commits line, nothing else: `docs(atml): add c9 coverage findings to project notes`, `docs(atml): add proposal P16 to guide 0.9`. Notes and guide changes from one result can share a commit.
   - `git pull --rebase` then `git push` in the same turn as the edit. On a conflict in either file, keep both changes and tell the teammate who made the other one.

## What the notes contain, and what they never contain

**Contain:** the question and the competing hypotheses; what each measurement means and why it answers its RQ; theory; findings as tables with their interpretation and limits; open questions and proposed experiments with what each would show and what it costs (T4 GPU-hours, people-days); connections to the members' other work where a lesson carries over; a collapsed self-check.

**Never contain:** code blocks, file or function names, file paths, scripts, commands, test names, raw run output or logs, hardware or pipeline mechanics, implementation pitfalls, tooling or setup, process history (who reviewed what). Those belong in `erosion-coverage` and the guide. The model may appear as mathematics (equations, shapes, what is frozen and what is trained, the projector $I - QQ^\top$), never as code.

## Evidence rules

- **Every number from a file**, through the repository's statistics code, never retyped.
- **Intervals over the prompt**, the independent unit (guide Decision 14); paired intervals on one shared resample for every A-minus-B claim (plain LoRA minus Dual-Null, base minus fine-tuned).
- **One seed is a pilot.** With seed 6304 only, say "one seed" next to every comparison. A headline comparison, or one whose difference is small, needs three seeds (6304, 6305, 6306): report each seed's paired difference and whether its sign held.
- **Predictions in prose.** "We predicted X, but Y." No hypothesis tables.
- **Failure analysis is part of the result:** where the effect holds, where it fails, and why, each with a number (per category, per length bin, per judge label).

## Theory rules

- **Lecture notes first.** The course lecture notes are in `Lecture Notes/` of the same repository (`ATML_Lecture_<n> - <title>.md`). Before linking, list a file's headings with `grep -n "^#" "<file>"`: headings get edited, so never link from memory. Link by exact heading, dropping characters Obsidian strips (a colon): `[[ATML_Lecture_10 - Fine-Tuning#8.6 Null space, what LoRA ignores|L10 §8.6]]`. Quote the lecture's own sentence or formula verbatim in a `>` block, then explain how it applies here.
- **Use the lecture's definitions.** A term the lecture notes define (fine-tuning, LoRA, alignment, AUROC) keeps that meaning in the notes.
- **Do not repeat the project's other notes.** Where `Research Directions.md` or `Dual-Null LoRA Critical Read.md` already explains something, link its section instead of re-explaining it.
- **Where the lectures do not cover it**, explain it from the papers in `ATML Project/Papers/` and say the lectures do not cover it yet.

## Writing rules

- **Every cross-reference is a link, never plain text.** Inside the notes: `[[#4.2 Heading|§4.2]]`, equations `[[#^eq-3|eq. (3)]]`. To the guide: `[[ATML Project — Implementation Guide#C9 Coverage of every prompt (RQ3 prediction)|C9]]`, decisions `[[ATML Project — Implementation Guide#^decision-17|Decision 17]]`, RQs by their headings. Before handing over, scan for any `§n`, `C<n>`, `Decision n`, `P<n>` or `eq. (n)` outside a `[[…]]` and fix it.
- **Precise.** Exact definitions, quantities with units, claims with their conditions. Say "refusal rate on base-refused CySecBench `test` prompts (329), WildGuard, greedy, one seed (6304)", not "refusal dropped". When a source is loose, state the precise version and say in one line what was tightened.
- **Notation.** Vectors carry an over-arrow, `$\vec{h}^l_t(x) \in \mathbb{R}^{2048}$`, never bold. State the size of every vector and matrix where it first appears, give functions their domain and codomain, use `\arg\min`, `\operatorname{}` for named functions, and full index sets on sums. Keep the guide's symbols ($H$, $R$, $\hat v_{\text{ref}}$, $Q_{\text{in}}$, $c(x)$, $\alpha$, $\beta$, $b$); no symbol carries two meanings.
- **Voice.** Plain, short sentences in full prose, no arrow chains. Each paragraph and list item opens with a sentence that states its point. Bold lead phrases, tables for comparisons, one idea per bullet. No filler, no hype ("significantly", "crucially") unless a test backs it.

## Images and links that only resolve in Abdul's vault

- To add a figure, save it in `Resources/` of `atml-course` and embed it by bare file name, `![[ATML_Proj_<name>.svg]]`.
- Existing embeds of the form `![[02 - Attachments/<name>]]` and links into other courses or PA notes point at Abdul's private vault. They do not open in a clone; leave them unchanged and never create the missing files.

## Rendering checklist (Obsidian)

- YAML frontmatter is the first line and parses.
- Every table has a blank line above it, its `|---|` separator on its own line, equal column counts, and `\|` for any `|` inside a cell (wikilinks with an alias included).
- Every `[[note#heading]]` target exists in the current file (check with grep).
- `python3 -I .claude/skills/atml-project-notes/scripts/linkcheck.py "<note>.md"` (run from `erosion-coverage`) reports no new problems; the private links above are expected in a clone.
- Math: no unmatched `$`; no bare `_` or `*` outside math.
- Callouts: every line of a callout body starts with `> `; the self-check is collapsed, `> [!question]- Self-check`.
- Block ids (`^eq-3`) sit on their own line after the closing `$$`.
