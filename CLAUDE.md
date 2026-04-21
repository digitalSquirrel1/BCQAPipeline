# bc_data_pipeline - BrowseComp Data Synthesis Pipeline

## Project Overview
Synthesize browsecomp-like QA pairs by entity substitution + condition migration.
- Step 1: Find similar entities for each seed answer
- Step 2: Find corresponding conditions for each candidate entity
- Step 3: Generate new browsecomp-style question
- Step 4: Verify generated QA pair via cross-source fact-checking

## Development Rules

1. **Design first, clarify, then implement**: If requirements are unclear during design, ask the user for clarification directly.
2. **Reuse first**: Check if there is reusable code in the project before writing new code.
3. **Explicit error handling**: Raise errors and abort. No silent degradation or error suppression unless explicitly stated otherwise.
4. **Relative path resolution**: All relative paths are resolved relative to `bc_data_pipeline/` (the project root, i.e., `Path(__file__).resolve().parent` from any top-level script).
5. **JSON output markers**: When prompting models to output JSON, use `<<<JSON_START>>>` and `<<<JSON_END>>>` markers.
5.1. **No `\u` escapes in JSON prompts**: Any prompt that asks the model to output JSON must explicitly forbid `\uXXXX` Unicode escapes and require non-ASCII characters (including Chinese) to be written as literal characters. Models often emit malformed half-escapes like `\u52勒芒` that break JSON parsing.
6. **Commit messages**: (1) Commit messages must be detailed and informative. New features should describe important implementation details. (2) Write commit messages in Chinese by default. (3) Add one of "feat/fix/docs/..." as prefix of commit message. (4)Root git directory is `bc_data_pipeline/`.
7. **Configuration priority**: `config/running.yaml` first, then argparse overrides.
8. **Incremental writes**: Write each result immediately. Maintain progress checkpoints for resumption.

## Project Structure
```
bc_data_pipeline/
├── main.py                    # Entry point
├── config/
│   ├── config_loader.py       # YAML config + prompt loader
│   └── running.yaml           # All configuration
├── core/
│   ├── llm_client.py          # LLMClient (OpenAI/Anthropic dual backend)
│   ├── web_tools.py           # WebTools (Serper + Jina)
│   ├── agent_loop.py          # Async multi-turn agent loop
│   └── json_utils.py          # JSON extraction + cleaning
├── pipeline/
│   ├── orchestrator.py        # Pipeline coordinator
│   ├── step1_find_entities.py
│   ├── step2_find_conditions.py
│   ├── step3_generate_question.py
│   └── step4_verify.py
└── prompts/                   # All prompt templates (.md)
```

## Key Patterns
- Async agent loop with `<tool>JSON</tool>` protocol
- 4-layer asyncio.Semaphore concurrency control (entry/search/visit/llm)
- Atomic checkpoint writes (write .tmp then os.replace)
- `done.marker` per seed entry to signal completion
