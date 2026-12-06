# Small AI agents improve a gene finder

Teams of three small language models improve a bacterial gene finder written in plain Python. Each agent owns one
part of the program. It edits the code, tests it in a sandbox, and opens a pull request; another agent reviews it,
and only changes that raise the score are merged.

The report is in [`docs/index.html`](docs/index.html), published with GitHub Pages from the `docs/` folder.

## What is here

| Path | Contents |
|---|---|
| `seed/` | The starting gene finder: every stretch of at least 100 codons between a start and a stop is a gene. |
| `runner/` | The swarm: agents and their tools, a git server with pull requests, reviews and a merge gate, a message board, the Docker sandbox, scoring, prompts, and a live status view. |
| `tools/` | Download the genomes, and rebuild the report from run logs. |
| `docs/` | The report. |

The score is the mean of stop-F1 and exact-F1 against the NCBI annotation of *Haemophilus influenzae*
(NC_000907.1). Every merged version is also scored on *E. coli* (NC_000913.3), *S. aureus* (NC_007795.1) and
*P. aeruginosa* (NC_002516.2), which the agents never see.

## Requirements

Python 3.12 (standard library only), git, Docker, and `llama-server` from
[llama.cpp](https://github.com/ggml-org/llama.cpp) with a Qwen3.5 GGUF model.

## Run

```bash
tools/fetch_data.sh
llama-server -m Qwen3.5-9B-Q4_K_M.gguf --jinja -ngl 99 -fa on -np 3 -c 98304 --port 8000
python3 -I runner/swarm.py --run qwen-9b --agents 3 --minutes 480 \
  --llm-url http://127.0.0.1:8000 --sandboxes 3 --max-tokens 3500 --compact-at 24000
python3 -I runner/status.py qwen-9b
```

A run writes to `runs/<name>/`: every model call and tool call, the pull requests, the message board, the scores on
the hidden genomes, and the repository the agents work on. Running the same command again resumes the run.

To rebuild the report from your own runs, list them in `GROUPS` in `tools/export_report_data.py` and run
`python3 -I tools/export_report_data.py`.

## Safety

Agent code runs only in Docker, with no network, a read-only file system, one CPU, 1 GB of memory and an
unprivileged user. Agents cannot run commands; all git operations happen in the runner.
