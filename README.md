# bc_data_pipeline — BrowseComp Data Synthesis Pipeline

Automatically synthesize BrowseComp-like QA pairs by **entity substitution + condition migration**.

Given 1266 seed entries from the BrowseComp dataset (complex multi-constraint factual questions), this pipeline finds similar entities, verifies corresponding conditions via web search, and generates new question-answer pairs that are structurally similar but semantically distinct.

## Quick Start

```bash
# 1. Install dependencies
pip install openai httpx requests pyyaml anthropic

# 2. Configure API keys in config/running.yaml
#    - LLM API (OpenAI-compatible or Anthropic)
#    - Serper API (web search)
#    - Jina API (web page reading)

# 3. Run
cd bc_data_pipeline
python main.py

# Optional overrides
python main.py --max-entry-concurrency 3 --max-llm-concurrency 10
```

## Workflow

```
Seed CSV (1266 entries)
    │
    ▼
┌─────────────────────────────────────────┐
│  Step 1: Find Similar Entities          │
│  Agent + search/visit tools             │
│  Output: 1~10 candidate entities        │
└────────────────┬────────────────────────┘
                 │  For each candidate:
                 ▼
┌─────────────────────────────────────────┐
│  Step 2: Find Corresponding Conditions  │
│  Agent + search/visit tools             │
│  Match ratio >= 80% → valid entity      │
└────────────────┬────────────────────────┘
                 │  For each valid entity:
                 ▼
┌─────────────────────────────────────────┐
│  Step 3: Generate New Question          │
│  Single LLM call                        │
│  Output: new BrowseComp-style QA pair   │
└────────────────┬────────────────────────┘
                 │
                 ▼
┌─────────────────────────────────────────┐
│  Step 4: Verify QA Pair                 │
│  Agent + search/visit tools             │
│  Cross-source fact-checking per cond.   │
└────────────────┬────────────────────────┘
                 │
          ┌──────┴──────┐
          ▼             ▼
  verified.jsonl  failed.jsonl
```

## Project Structure

```
bc_data_pipeline/
├── main.py                    # Entry point: argparse + asyncio.run
├── config/
│   ├── config_loader.py       # YAML config loader + prompt file resolver
│   └── running.yaml           # All configuration (API keys, concurrency, paths)
├── core/
│   ├── llm_client.py          # LLMClient — OpenAI/Anthropic dual backend, retry, timeout
│   ├── web_tools.py           # WebTools — Serper search + Jina Reader
│   ├── agent_loop.py          # Async multi-turn agent loop with <tool> protocol
│   └── json_utils.py          # JSON marker extraction + multi-level fallback parsing
├── pipeline/
│   ├── checkpoint.py          # Atomic checkpoint save/load + JSONL append
│   ├── orchestrator.py        # Pipeline coordinator: CSV loading, concurrency, progress
│   ├── step1_find_entities.py # Agent: find similar entities for seed answer
│   ├── step2_find_conditions.py # Agent: verify conditions for each candidate
│   ├── step3_generate_question.py # LLM: compose new BrowseComp-style question
│   └── step4_verify.py        # Agent: cross-source verification of generated QA
├── prompts/                   # Chinese prompt templates for each step
├── tests/                     # Connectivity tests (LLM, Serper, Jina)
└── CLAUDE.md                  # Development rules
```

## Key Design

### Agent Loop
- `<tool>{"name":"xxx","arguments":{...}}</tool>` tag protocol
- Async: `asyncio.to_thread` wraps sync SDK calls, `asyncio.gather` parallelizes tool execution
- Auto-compacts old tool results when context exceeds token limit
- JSON repair: state-machine fixes unescaped quotes in LLM tool call output

### Concurrency (4-layer asyncio.Semaphore)
| Layer | Default | Controls |
|-------|---------|----------|
| Entry | 5 | Seed entries processed in parallel |
| Search | 20 | Serper API calls |
| Visit | 8 | Jina Reader calls |
| LLM | 15 | All LLM API calls (including visit summarization) |

### Checkpoint & Resume
Each seed entry gets a subfolder in `OUTPUT_DIR`:
- `step1_entities.json` — skip Step 1 if exists
- `step2_XX.json` — skip entity XX's Step 2 if exists
- `step3_XX.json` — skip entity XX's Step 3 if exists
- `step4_XX.json` — skip entity XX's Step 4 if exists
- `done.marker` — skip entire entry if exists

Writes are atomic (`.tmp` → `os.replace`). Verified/failed QA pairs are appended to their respective JSONL files immediately.

### Visit Tool
Unlike typical web scraping tools that return raw markdown, this pipeline's `visit` tool takes `(url, question)` and uses an LLM call to summarize only the relevant content — dramatically reducing context size from ~15k chars to ~500 chars per visit.

## Output Format

```
output/
├── 0000_Art/
│   ├── seed.json                  # Original seed entry
│   ├── step1_entities.json        # Similar entities found
│   ├── step2_00.json              # Condition matching for entity 0
│   ├── step3_00.json              # Generated new question for entity 0
│   ├── step4_00.json              # Verification result for entity 0
│   ├── new_pairs_verified.jsonl   # Verified QA pairs
│   ├── new_pairs_failed.jsonl     # Failed QA pairs (with failure details)
│   └── done.marker                # Completion marker
├── pipeline_progress.json         # Global progress stats
├── all_new_pairs_verified.jsonl   # Aggregated verified output
└── all_new_pairs_failed.jsonl     # Aggregated failed output
```

Each line in `new_pairs_verified.jsonl`:
```json
{"problem": "...", "answer": "...", "problem_topic": "...", "source_seed_index": 0, "entity_index": 0}
```

Each line in `new_pairs_failed.jsonl` includes failure details:
```json
{"problem": "...", "answer": "...", ..., "verification_failures": [{"condition": "...", "reason": "...", "conflicting_urls": [...]}]}
```
