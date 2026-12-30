# AGENTS.md — erosion-coverage (CS6304 ATML group project, Group 17)

Shared by the team (Abdul Hafeez, Rana Taqveem Ul Hassan, Abdullah Azhar, Rohiya Shafiq). Committed; change it through a pull request.

**Status (2026-12-30): finished.** All runs, the final report (`reports/final/`) and the slides (`presentation/slides_final.pdf`)
are on `main`. The rules below apply if the work is picked up again.

## What this repo is
Code for "Diagnosing and Mitigating Alignment Erosion Under Fine-Tuning via Cross-Domain Safety Subspaces"
(earlier titles: "Erosion or Coverage?" and "Diagnosing and Blocking Alignment Erosion … Discriminative Domain-Invariant Subspaces"). Qwen2.5-3B-Instruct is
fine-tuned with LoRA on benign cybersecurity instructions (Trendyol), and we ask why it stops refusing harmful
requests: **erosion** (harm still recognised, refusal routing weakened) or a **coverage gap** (the harm lies outside
the harmfulness representation, or outside the subspace Dual-Null LoRA protects). Conditions: plain LoRA, Dual-Null
with generic calibration, Dual-Null with generic + domain calibration, control LoRA on Alpaca, post-hoc Safe LoRA,
locate-then-freeze LoRA, safety replay and closed-form repair after training. Judges: WildGuard and HarmBench-Mistral-7b-val-cls.

## The course repository (`atml-course`): plan, notes and theory

The plan, the research notes and the course material live in a second GitHub repository,
`https://github.com/hafeez381/atml-course` (private; the team has access). Clone it once, next to this
repository, for example `git clone https://github.com/hafeez381/atml-course.git ~/atml-course`. If its local path
is not known, ask the user once and remember it for the session. Everything below is relative to that clone.
`git pull` it before reading or editing anything in it.

**It is an Obsidian vault.** The files are Obsidian-flavoured Markdown, written to be read in Obsidian (open the
clone with "Open folder as vault"): wikilinks `[[Note#Heading|text]]`, block links `[[#^decision-3]]`, embeds
`![[image.svg]]`, callouts `> [!info]`, YAML frontmatter and MathJax math `$...$`. Keep that syntax when editing;
never convert it to plain Markdown links. Some file names contain an em dash
(`ATML Project — Implementation Guide.md`): quote paths in the shell.

| Path in `atml-course` | What it is | How to use it |
|---|---|---|
| `ATML Project/ATML Project — Implementation Guide.md` | **The plan.** Tasks S0, C0–C21 (with C7b, C14a, C17a), each with owner, due date, decisions used, steps (checkboxes), verification checks and pitfalls. §0.1 how work is shared, §0.2 dates, §0.3 working agreements, §0.5 change log, §0.6 RQs, §0.9 proposed runs, §2 notation and equations, §4 design decisions, §5 config, §5.1 the GPU runs ("job 1" … "job 13") with their status, §6.2 file interfaces | Read the whole task before coding and follow it. Its checks are the definition of done. Where the code must differ from the guide, change the guide too (below) |
| `ATML Project/ATML Project Notes.md` | **The research notes**: question, hypotheses, theory per measurement, findings, open questions, proposals, self-check. No code | Patch it with the `atml-project-notes` skill after every task or result |
| `ATML Project/Research Directions.md`, `ATML Project/Dual-Null LoRA Critical Read.md` | Literature, failure taxonomy, measurement toolkit; what Dual-Null does and where it can fail | Theory for the project; link to their sections instead of repeating them |
| `Lecture Notes/ATML_Lecture_<n> - <title>.md` | The course's lecture notes (the user's) | **Theory comes from here first**: cite the exact heading and quote the lecture verbatim |
| `ATML Project/Papers/*.md`, `*.pdf` | Project papers and their notes | Read for anything the lecture notes do not cover |
| `ATML Project/Proposal/`, `ATML Project/Proposal One-Page/` | The long proposal and the submitted one-page proposal | The source of `[FIXED]` values and the `P` (line-number) source tags in the guide |
| `Resources/` | Figures used by the notes (`ATML_Proj_*`) | See "Images" below |

**Following the guide.**
- A task's ID (C7, C14a) never changes; cite it in branch names (`feat/c9-coverage`), PR titles and commits.
- Values tagged `[FIXED]` (course or ethics constraints) are not ours to change. `[YOURS]` values and design
  decisions can change, but only with a change-log row in §0.5 (date, change, why, who).
- File formats between people are the interfaces of §6.2. Do not change one without telling the team.
- When a task is done: tick its checkboxes, add a `**Status (<date>):**` line under its Owner line, and if a date,
  decision, check or interface changed, edit that place and add a change-log row. Commit with
  `docs(atml): <summary>` and push the same day.

**Theory.** For any concept a task or a note needs, look in `Lecture Notes/` first. List a note's headings with
`grep -n "^#" "Lecture Notes/<file>.md"` and link the exact heading (Obsidian drops colons from heading links):
`[[ATML_Lecture_10 - Fine-Tuning#8.6 Null space, what LoRA ignores|L10 §8.6]]`. Quote the lecture's own sentence
or formula. Then Research Directions and the Dual-Null critical read, then the papers.

**Links that will not open in your clone.** Some notes link to the user's private notes outside this course
repository (other courses, `CS5326 …`, `PA3 Notes`) or embed images by the user's vault path
(`![[02 - Attachments/<name>]]`). Leave those links as they are: they resolve in the user's vault. Never create
the missing files or rewrite those links.

**Images.** To add a figure to a note, save it in `Resources/` and embed it by bare file name,
`![[ATML_Proj_<name>.svg]]`, which resolves both in a clone and in the user's vault.

**Checking an edit.** Run `python3 -I .claude/skills/atml-project-notes/scripts/linkcheck.py "<note>.md"` (from this
repository, on the file in your `atml-course` clone). It reports broken links, headings, block ids, uneven tables
and unbalanced math. In a clone it will also list the private links above; only new problems need fixing.

## Before starting a task
The team coordinates in its group chat; the guide records where the work stands. Pick up where the last person left off from the task `**Status (<date>):**` lines and the Status column of §5.1.

1. `git pull` in both repos.
2. Read the task in the guide: what it needs (earlier tasks and their files), its decisions, its checks.
3. Read the guide's §0.9 and say whether any "Run it if" trigger has fired.

## Working rules
- `main` is protected. One branch per task (`feat/c9-coverage`), a pull request, merged with a **merge commit**
  (`gh pr merge --merge`), never a rebase or squash: results record the commit sha in `meta.json`. Start every
  branch from an up-to-date `main`, never from another feature branch. GitHub deletes the branch on merge; then run
  `git switch main && git pull && git branch -d <branch>` locally.
- Commit messages: one Conventional-Commits line, `type(scope): summary`. `git add` explicit paths only.
- Commit the code before the results it produced, then regenerate results at that commit.
- Every number comes from a file: jobs write per-prompt tables under `results/<run>/` (labels, scores, `meta.json`),
  and report numbers are computed from those files by a script, never inside a training script or by hand.
  Intervals are bootstraps over prompts (guide Decision 14), paired for every A-minus-B claim; one seed is a pilot.
- **Never commit or upload model responses to harmful prompts.** Only labels and scores go in this repository.
  Responses stay on the compute machine or in a private store.
- **Never load a language model on a laptop, not even the 0.5B one.** Unit tests use toy tensors or the 0.5B model
  only where a test already does; anything that runs a model end to end is smoke-tested on the GPU platform with a
  reduced argument set. Qwen2.5-3B and the judges run only on GPU.
- GPU jobs run on Kaggle T4s (one kernel per job under `launchers/kaggle_<job>/`) or on Modal; rules and commands
  are in `docs/compute.md`.
- Every checkpoint, activation cache and training log keeps a sha256-verified copy off the VM
  (`ec.train.checkpoint.push`, private Hugging Face repo). Ask the user before deleting or overwriting anything:
  files, Kaggle kernels or datasets, Hugging Face repos.
- Data: `python scripts/c1_build_prompts.py` rebuilds `prompts/`; the build is deterministic and
  `prompts/MANIFEST.json` holds every file's sha256.

## After every task, training run or result — required
Invoke the **`atml-project-notes`** skill (in `.claude/skills/`; agents that do not load Claude skills read
`.claude/skills/atml-project-notes/SKILL.md` and follow it). It writes the findings into the project notes,
updates guide §0.9 and the change log, and commits and pushes `atml-course`. Also tick the task's checkboxes in
the guide and log any change to a decision, date or interface. Do this in the same session, before reporting the
task as done; ideas and decisions go into the notes or guide, never only into chat.
