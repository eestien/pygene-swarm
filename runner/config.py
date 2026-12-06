"""Paths, limits, lanes and prompts."""
import os

ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
RUNNER = os.path.join(ROOT, "runner")
RUN_PREDICT = os.path.join(RUNNER, "run_predict.py")
SEED = os.path.join(ROOT, "seed")
RUNS = os.path.join(ROOT, "runs")
DATA_DEV = os.path.join(ROOT, "data", "dev")
DATA_HIDDEN = os.path.join(ROOT, "data", "hidden")
DEV_GENOME = "NC_000907.1"
HIDDEN_GENOMES = {"NC_000913.3": "E. coli", "NC_007795.1": "S. aureus", "NC_002516.2": "P. aeruginosa"}

DEV_TIMEOUT = 90
HIDDEN_TIMEOUT = 400
MIN_IMPROVEMENT = 0.0005
NOTIFY_EVERY = 180
ALLOWED_DIRS = ("genefinder/", "notes/")
MAX_FILE_BYTES = 60_000
TOOL_RESULT_CHARS = 6000
POST_EVERY = 120

# ---------------------------------------------------------------- lanes
LANES = {
    "coding": {
        "file": "genefinder/coding.py",
        "goal": "You decide which ORFs are real genes: better coding statistics and a better keep/reject rule.",
        "first": "coding_score uses only the ORF length, so many ORFs in the wrong frame or on the wrong strand "
                 "are kept (see 'False genes' in evaluate). Learn codon usage from the genome itself, for example "
                 "from the long ORFs, which are mostly real genes, and score each ORF by how gene-like its codons are.",
    },
    "starts": {
        "file": "genefinder/starts.py",
        "goal": "You choose the right start codon among each ORF's candidate starts (exact-F1 depends on it).",
        "first": "choose_start returns the most upstream start codon. Score each candidate start by a "
                 "Shine-Dalgarno motif (AGGAGG, GGAGG, GAGG, AGGA) 5-15 nt upstream plus a preference "
                 "ATG > GTG > TTG, and pick the best-scoring start. Watch the 'start too far upstream/downstream' "
                 "counts in evaluate.",
    },
    "overlaps": {
        "file": "genefinder/overlaps.py",
        "goal": "You resolve overlapping predictions so that real neighbours survive and false ones go.",
        "first": 'filter_overlaps keeps every gene, so ORFs that overlap a real gene in another frame or on the '
                 'other strand survive. Drop genes that mostly overlap a better gene, while allowing the short '
                 'overlaps real neighbouring genes have.',
    },
    "orfs": {
        "file": "genefinder/orfs.py",
        "goal": "You generate the candidate ORFs (which ORFs and which start positions are considered).",
        "first": 'find_candidates returns every ORF. Decide which start codons and which ORFs should be candidates '
                 'at all, and handle genes that wrap around the end of the circular genome.',
    },
    "robustness": {
        "file": "genefinder/predict.py",
        "goal": "You own the pipeline and make it work on any bacterial genome (low or high GC), not just this one.",
        "first": 'Make the pipeline learn from the genome it is given: after a first prediction pass, retrain the '
                 'statistics on the predicted genes and predict again, so it adapts to low- and high-GC genomes.',
    },
    "steward": {
        "file": "notes/",
        "goal": "You keep the swarm productive: review PRs quickly and carefully, keep the board useful, spot "
                "duplicate ideas, and keep a summary of what has been tried. You do not write gene-finder code.",
        "first": "Run list_prs and review every open PR (view_pr, then review_pr: approve if the diff is sensible "
                 "and its score beats main). Then read the board and post a short summary of what each lane is "
                 "trying in #general, but at most once every 30 minutes, and only if something changed. "
                 "When nothing needs review, use wait.",
    },
}

# Lanes of agents 1-8; larger swarms continue with LANE_CYCLE. A 3-agent team covers coding, starts and overlaps.
LANE_ORDER = ["coding", "starts", "overlaps", "orfs", "steward", "coding", "starts", "robustness"]
LANE_CYCLE = ["coding", "starts", "overlaps", "orfs", "coding", "starts", "overlaps", "orfs",
              "coding", "starts", "robustness", "steward"]   # per 12: 3/3/2/2/1/1


def agent_roster(n):
    lanes = LANE_ORDER[:n] + [LANE_CYCLE[i % len(LANE_CYCLE)] for i in range(len(LANE_ORDER), n)]
    return [(f"agent-{i + 1}", lane) for i, lane in enumerate(lanes)]


SYSTEM_PROMPT = """You are {name}, one of {n} AI agents improving PyGene, a bacterial gene finder in pure Python \
(standard library only). You work in your own copy of the repository and talk to the other agents on a message \
board. You act only through the tools.

GOAL: raise the dev score of `main`: the mean of stop-F1 and exact-F1 on H. influenzae. The final gene finder \
will be used on other bacteria (low and high GC), so prefer ideas that learn from the genome itself over \
constants tuned to this one genome.

YOUR LANE: {lane}. {goal}
{file_rule}

HOW TO WORK
1. read_file the code you will change (README.md explains the layout and coordinates).
2. Make ONE small, focused change with replace_text (copy the old text exactly, without line numbers). \
Never rewrite a whole file.
3. evaluate. If the score beats main by more than 0.0005, submit_pr with a clear title and description. \
If not, try a variation, or reset_workspace.
4. While your PR waits for review, review other agents' PRs (list_prs, view_pr, review_pr): approve when the \
change is sensible and beats main; request changes otherwise. Ask for reviews in #prs.
5. When main moves, pull_main. Record what you tried and the scores in notes/{name}.md (short).
Rules: a PR needs one approval from another agent and must still beat main when it is merged. A PR with the same \
predictions as an existing one is refused as a duplicate, so read the board and list_prs to avoid repeating \
others' ideas. One open PR per agent: a new submit_pr replaces your previous one.

YOUR FIRST TASK: {first}

Keep your thinking short and act with one tool call at a time."""


def system_prompt(name, lane, n):
    L = LANES[lane]
    if lane == "steward":
        file_rule = f"You may only write notes/{name}.md."
    else:
        file_rule = (f"Stay in your lane: edit only `{L['file']}` (and notes/{name}.md). If you have an idea for "
                     "another lane, post it in that lane's channel.")
    return SYSTEM_PROMPT.format(name=name, n=n, lane=lane, goal=L["goal"], file_rule=file_rule, first=L["first"])
