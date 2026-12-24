import os

BASE_DIR = os.path.dirname(os.path.abspath(__file__))

# ── Model (the API key is read from the DEEPSEEK_API_KEY environment variable) ──
MODEL_NAME = "deepseek-flash"
REQUEST_TIMEOUT_SECONDS = 120  # without any data from DeepSeek; retried twice

# ── Agent ────────────────────────────────────────────────────────────────────
AGENT_MAX_ITERATIONS = 15
# Limits on what one SQL query returns.  A cell must fit the largest chunk (1000
# chars); the total keeps a query without LIMIT from flooding the context.
MAX_CELL_CHARS = 2000
MAX_RESULT_CHARS = 20_000
QUERY_TIMEOUT_SECONDS = 30
MAX_VALUE_BYTES = 50_000_000  # largest value SQLite may read or build

# ── Dataset paths ────────────────────────────────────────────────────────────
LOCOMO_DATA_PATH = "./datas/locomo/data/locomo10.json"
SYLLABUSQA_TEST_PATH = "./datas/SyllabusQA/data/dataset_split/"
SYLLABI_TEXT_DIR = "./datas/SyllabusQA/syllabi/syllabi_redacted/text"
SYLLABI_META_PATH = "./datas/SyllabusQA/syllabi/syllabi_meta_info.csv"

FINANCEBENCH_QA_PATH = "./datas/financebench/data/financebench_open_source.jsonl"
FINANCEBENCH_DOC_INFO_PATH = (
    "./datas/financebench/data/financebench_document_information.jsonl"
)
FINANCEBENCH_PDF_DIR = "./datas/financebench/pdfs"

QASPER_PATH = "./datas/qasper/"

CLAPNQ_DATA_DIR = "./datas/clapnq/annotated_data"

HOTPOTQA_QA_PATH = "./datas/HotpotQA_small/hotpot_qa_100.json"
HOTPOTQA_ARTICLES_PATH = "./datas/HotpotQA_small/hotpot_articles.json"

# ── Evaluation ───────────────────────────────────────────────────────────────
DATA_DIR = os.path.join(BASE_DIR, "data")
BIRD_DIR = os.path.join(DATA_DIR, "bird")
RESULTS_DIR = os.path.join(BASE_DIR, "results")
SMALL_SAMPLE_SIZE = 20
CONCURRENCY = 10

# LoCoMo category mapping (the numbering is not in the order the paper lists them)
LOCOMO_CATEGORIES = {
    1: "multi-hop",
    2: "temporal",
    3: "open-domain",
    4: "single-hop",
}
