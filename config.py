import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Model (the API key is read from the DEEPSEEK_API_KEY environment variable) ──
MODEL_NAME = "deepseek-flash"
REQUEST_TIMEOUT_SECONDS = 120  # without any data from DeepSeek; retried twice

# ── Agent ────────────────────────────────────────────────────────────────────
AGENT_MAX_ITERATIONS = 15
# Limits on what one SQL query returns, so that a query without LIMIT does not
# flood the context.
MAX_CELL_CHARS = 2000
MAX_RESULT_CHARS = 20_000
QUERY_TIMEOUT_SECONDS = 30
MAX_VALUE_BYTES = 50_000_000  # largest value SQLite may read or build

# ── Evaluation ───────────────────────────────────────────────────────────────
BIRD_DIR = os.path.join(BASE_DIR, "data", "bird")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
CONCURRENCY = 10
