# Evidence Synthesis Pipeline

A tool for semi-automated systematic review using LLMs. Papers are processed through a configurable DAG of nodes that handle screening (criteria), data extraction, filtering, and output. Human review is integrated at each stage.

## Structure

The project has two main components:

### `ui/` - Django web application

The review interface, where human reviewers screen papers and verify LLM outputs. Also manages the pipeline configuration and paper database.

- `ui/core/models.py` - Data model (Pipeline, Node, Paper, PaperNodeResult, etc.)
- `ui/core/views.py` - Main views for reviewing papers, downloading PDFs, exporting CSV
- `ui/core/setup.py` - Creates the initial pipeline with its node graph and criteria
- `ui/ui/urls.py` - URL routing
- `ui/api/views.py` - JSON API used by the React frontend
- `ui/js/` - React frontend (pipeline DAG visualisation using ReactFlow)

Start with `ui/manage.py` (standard Django entry point).

### `processing/` - Pipeline runner

Runs the LLM processing. Operates independently from the Django app, sharing only the SQLite database.

- `processing/run_pipeline.py` - Main entry point. Supports `run`, `train`, `rank`, and `optimise` commands
- `processing/llms.py` - LLM client layer. Supports multiple providers (OpenRouter, OpenAI, local llama.cpp)
- `processing/prompts.py` - Prompt templates for criteria and extraction
- `processing/criteria/` - Criteria node processing, ranking, and few-shot optimisation
- `processing/extract/` - Data extraction node processing
- `processing/filter/` - Filter node processing
- `processing/papers.py` - Paper ingestion from OpenAlex and Crossref APIs
- `processing/utils/json_schema_to_grammar.py` - Converts JSON Schema to GBNF grammar for constrained generation with llama.cpp
