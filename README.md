# ML Customer Deduplication Pipeline

Probabilistic record linkage on **1M+ customer records** using Splink with tuned blocking rules and match thresholds — achieving **92% accuracy**. Results exposed via REST API consumed by CRM, analytics, and the retention email engine.

## Overview

This pipeline identifies duplicate customer records across large datasets using the Fellegi-Sunter probabilistic model (implemented via [Splink](https://github.com/moj-analytical-services/splink)). It handles name variations, address mismatches, and partial phone/email overlaps at scale.

## Features

- **Probabilistic record linkage** — Splink (Fellegi-Sunter model) with EM parameter estimation
- **Tuned blocking rules** — reduces comparison space from O(n²) to O(n·k)
- **92% match accuracy** — validated against labeled ground-truth pairs
- **Spark backend** — distributed execution for 1M+ records
- **REST API** — FastAPI endpoint for on-demand deduplication queries
- **CRM-ready output** — canonical ID mapping exported to PostgreSQL

## Tech Stack

- **Python** — Splink, PySpark, Pandas, FastAPI, SQLAlchemy
- **Splink** — probabilistic record linkage, EM training, comparison functions
- **Spark** — distributed processing backend
- **FastAPI** — REST API layer
- **PostgreSQL / SQL** — canonical ID storage and lookup

## Project Structure

```
ml-customer-deduplication-pipeline/
├── src/
│   ├── data_prep.py          # Input cleaning and blocking key generation
│   ├── linker.py             # Splink model configuration and training
│   ├── deduplicator.py       # End-to-end dedup orchestrator
│   └── evaluation.py         # Precision/recall against ground truth
├── api/
│   ├── main.py               # FastAPI app
│   └── schemas.py            # Pydantic request/response models
├── sql/
│   ├── canonical_ids.sql     # Canonical ID mapping table
│   └── dedup_queries.sql     # Lookup and reconciliation queries
├── tests/
│   └── test_linker.py
├── requirements.txt
└── README.md
```

## Key Results

| Metric | Value |
|--------|-------|
| Records processed | 1M+ |
| Match accuracy | 92% |
| Precision | 94% |
| Recall | 90% |
| Comparison pairs reduced | ~99.8% via blocking |
| API response time | <100ms (cached) |

## Setup

```bash
pip install -r requirements.txt

# Run full deduplication pipeline
python src/deduplicator.py --input data/customers.csv --output data/canonical_ids.csv

# Start REST API
uvicorn api.main:app --host 0.0.0.0 --port 8000
```

## API Usage

```bash
# Check if two records are duplicates
POST /api/v1/match
{
  "record_a": {"first_name": "John", "last_name": "Smith", "email": "jsmith@email.com"},
  "record_b": {"first_name": "Jon",  "last_name": "Smith", "email": "j.smith@email.com"}
}

# Response
{"match_probability": 0.94, "is_duplicate": true, "canonical_id": "CUST_00142"}
```
