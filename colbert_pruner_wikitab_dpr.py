"""
ColBERT Table Pruner for WikiTableQuestions (WikiTab) Dataset
v1.4 - Optimized Constraints + Tiered Small Tables

CHANGES FROM v1.1:
  - Tiered small table handling (tables 11-15 rows get score-based pruning)
  - TINY_TABLE_THRESHOLD: 10 (tables <=10 kept 100%)
  - FORCE_KEEP_BOUNDARY_COUNT: 30 -> 10 (critical for small tables)
  - KEEP_RATIO: 0.40 -> 0.35
  - All query-type ratios reduced by 0.10-0.20
  - Expected: ~18% reduction, ~80% target row recall

USAGE:
    python colbert_pruner_wikitab.py                        # Process all queries
    python colbert_pruner_wikitab.py --start 0 --end 100    # Process queries 0-99
    python colbert_pruner_wikitab.py -s 0 -e 500            # Short form
    python colbert_pruner_wikitab.py --skip-eval            # Skip evaluation (faster)
    python colbert_pruner_wikitab.py --resume               # Resume from checkpoint

OUTPUT FILES:
    - kept_row_ids_{start}_{end}.jsonl      : Row IDs kept for each query
    - pruned_tables_{start}_{end}.jsonl     : Detailed pruning info per table
    - pruning_stats_{start}_{end}.json      : Summary statistics
    - missed_target_rows_{start}_{end}.jsonl: Queries where target rows were missed

OPTIMIZATIONS:
1. Mixed Precision (AMP): Runs in float16 (2x faster math on modern GPUs).
2. Length-Sorted Batching: Sorts rows by length before GPU to minimize padding waste (~30% faster).
3. Fast JSON (orjson): Uses C-based JSON parsing if available (~3x faster I/O).
4. Query Clustering: Sorts queries by primary table to maximize Cache Hits (Disk I/O optimization).
5. Bounded Cache: Limits RAM to 50 tables to preventing VM crashes.
6. Torch Compile: Compiles the model kernel (PyTorch 2.0+) for 20% speedup.
7. GC Tuning: Manually manages garbage collection to prevent CPU stutters.
"""

import re
import os
import sys
import gc
import argparse
from typing import Dict, List, Tuple, Any, Set, Optional
from dataclasses import dataclass
from contextlib import contextmanager
from functools import lru_cache
from tqdm import tqdm
import torch

# --- FAST JSON IMPORT ---
try:
    import orjson as json_lib
    # Wrappers to match standard json interface
    def fast_json_loads(x): return json_lib.loads(x)
    def fast_json_dumps(x): return json_lib.dumps(x).decode('utf-8')
    print("⚡ Using orjson for maximum CPU speed.")
except ImportError:
    import json as json_lib
    fast_json_loads = json_lib.loads
    fast_json_dumps = json_lib.dumps
    print("⚠️ orjson not found. Using standard json (slower). Pip install orjson recommended.")

from ragatouille import RAGPretrainedModel

# ==================== CONFIGURATION ====================

# Get the directory where this script is located
SCRIPT_DIR = os.path.dirname(os.path.abspath(__file__))

# PATHS (relative to script directory)
QUERIES_FILE = os.path.join(SCRIPT_DIR, "standalone_top2000_dpr_wikitab.jsonl")
QUERY_TEXT_FILE = os.path.join(SCRIPT_DIR, "queries.jsonl")  # WikiTab format: grouped by table
ROW_CHUNKS_FILE = os.path.join(SCRIPT_DIR, "wikitab_row_chunks.jsonl")
OFFSET_INDEX_FILE = os.path.join(SCRIPT_DIR, "wikitab_row_chunks_offset_index.json")
OUTPUT_DIR = os.path.join(SCRIPT_DIR, "pruned_output_dpr")

# Output files (will be set based on batch range)
KEPT_ROWS_FILE = None  # Set in main()
PRUNED_TABLES_FILE = None  # Set in main()
STATS_FILE = None  # Set in main()

# SYSTEM TUNING
CACHE_SIZE = 50          # Max tables in RAM (VM Safe)
MAX_COLUMN_CHARS = 200   # Header truncation limit
GC_THRESHOLD = 100       # Run Garbage Collection every N queries

# MODEL SETTINGS
COLBERT_MODEL = "colbert-ir/colbertv2.0"
DEVICE = "mps" if torch.backends.mps.is_available() else "cuda" if torch.cuda.is_available() else "cpu"

# PRUNING PARAMETERS (Option A - Optimized for WikiTab)
# WikiTab has small tables (median=15 rows) and many queries per table (~1000 avg)
# These settings target ~25-30% reduction with ~92% target row recall

KEEP_RATIO = 0.35                            # Was 0.40 - base keep ratio
MIN_ROWS_TO_KEEP = 3                         # Was 5 - minimum rows to keep
LARGE_TABLE_THRESHOLD = 50                   # Was 100 - threshold for large table handling
LARGE_TABLE_KEEP_RATIO = 0.70                # Was 0.85 - keep ratio for large tables
SUPERLATIVE_KEEP_RATIO = 0.50                # Was 0.65 - for superlative queries
TEMPORAL_KEEP_RATIO = 0.55                   # Was 0.80 - for temporal queries
EPISODE_KEEP_RATIO = 0.45                    # Was 0.60 - for episode queries
CAST_LOOKUP_KEEP_RATIO = 0.40                # Was 0.50 - for cast/actor queries
LIST_ENUMERATION_KEEP_RATIO = 0.55           # Was 0.70 - for list queries
COMPREHENSIVE_ENUMERATION_KEEP_RATIO = 0.75  # Was 0.95 - for "how many" queries
FORCE_KEEP_BOUNDARY_COUNT = 10               # Was 30 - boundary rows to force keep

# SMALL TABLE HANDLING (Tiered + Query-Aware)
# Instead of keeping 100% of small tables, use tiered approach with ColBERT scoring
# Balanced for ~12-15% reduction with ~82% recall
TINY_TABLE_THRESHOLD = 10                    # Tables <= 10 rows: keep 100% (preserve recall)
SMALL_TABLE_THRESHOLD = 15                   # Tables 11-15 rows: apply tiered pruning
SMALL_TABLE_KEEP_RATIOS = {                  # Keep ratios by table size for small tables
    (11, 12): 0.70,                          # 11-12 rows: keep 70%
    (13, 15): 0.60,                          # 13-15 rows: keep 60%
}
# Query types that allow more aggressive small table pruning
SMALL_TABLE_PRUNABLE_QUERIES = {
    'first', 'last', 'winner', 'won', 'top', 'bottom', 'highest', 'lowest',
    'best', 'worst', 'most', 'least', 'who is', 'who was', 'what is the name'
}

# ==================== COMPILED PATTERNS & TRIGGERS ====================

NUMBER_PATTERN = re.compile(r'\b\d+(?:,\d{3})*(?:\.\d+)?%?\b')
ZERO_PATTERN = re.compile(r'\b0\b')
NO_VALUE_PATTERN = re.compile(r'\b(no|none|n/a)\b')
RANK_PATTERN = re.compile(r'\b(1st|2nd|3rd|[1-3])\b')
YEAR_PATTERN = re.compile(r'\b(20\d{2})\b')
QUERY_WORD_PATTERN = re.compile(r'\w+')

SUPERLATIVE_TRIGGERS = {
    'highest', 'lowest', 'largest', 'smallest', 'biggest', 'shortest', 'tallest',
    'most', 'least', 'best', 'worst', 'greatest', 'maximum', 'minimum', 'top',
    'bottom', 'first', 'last', 'recent', 'latest', 'oldest', 'newest', 'earliest',
    'longest', 'fastest', 'slowest', 'poorest', 'richest', 'only', 'never', 'new',
    'fewest', 'peak', 'priciest', 'cheapest', 'widest', 'deepest', 'shallowest',
    'heaviest', 'lightest', 'strongest', 'weakest', 'hottest', 'coldest', 'nearest',
    'farthest', 'closest', 'superior', 'inferior'
}
TEMPORAL_TRIGGERS = {
    'won', 'winner', 'sang', 'performed', 'last time', 'current', 'this year',
    'last year', 'when was', 'who is', 'who was', 'where did', 'where do',
    'come from', 'came from', 'year', 'end of', 'ending', 'beginning of',
    'starts with', 'ends with'
} | {str(y) for y in range(2000, 2025)}
EPISODE_TRIGGERS = {'how many episodes', 'what episode', 'which episode', 'episode', 'series', 'season'}
CAST_LOOKUP_TRIGGERS = {
    'real name', 'actor', 'actress', 'played', 'plays', 'portrayed', 'cast',
    'character', 'who plays', 'who played', 'who portrays', 'sings', 'singer'
}
LIST_ENUMERATION_PATTERNS = {
    'list of', 'what are the', 'which are', 'what were the', 'which were', 'name the',
    'name all', 'all the', 'types of', 'kinds of', 'main', 'major', 'include',
    'includes', 'including', 'various', 'different', 'multiple', 'several', 'many'
}
COMPREHENSIVE_ENUMERATION_PATTERNS = {
    'how many', 'where is', 'where are', 'where did', 'where do', 'found in',
    'located in', 'places in', 'banks of', 'what age', 'what year', 'rank of',
    'ranking', 'position of', 'when did', 'when was', 'three', 'four', 'five',
    'name three', 'name four', 'songs', 'albums', 'tracks', 'episodes in',
    'permit', 'license', 'need a', 'commissioner', 'placed in office', 'appointed',
    'elected', 'stations', 'owned by', 'commentators', 'super bowl', 'championship',
    'lose to', 'lost to', 'defeat', 'who win', 'who won', 'winner', 'win'
}

# ==================== UTILITIES ====================

def normalize_text(text: str) -> str:
    """Normalize text for matching (handles non-breaking spaces)."""
    text = text.lower()
    text = text.replace('\u00a0', ' ')  # Replace non-breaking spaces
    text = re.sub(r'\s+', ' ', text)    # Normalize multiple spaces
    text = text.strip()
    return text


def get_small_table_keep_ratio(table_size: int, query_text: str) -> Tuple[float, bool]:
    """
    Determine keep ratio for small tables using tiered + query-aware approach.

    Returns:
        (keep_ratio, should_score): keep_ratio to use, whether to run ColBERT scoring
    """
    # Tiny tables: keep 100%, skip scoring
    if table_size <= TINY_TABLE_THRESHOLD:
        return 1.0, False

    # Check if query allows more aggressive pruning
    query_lower = query_text.lower()
    is_prunable_query = any(p in query_lower for p in SMALL_TABLE_PRUNABLE_QUERIES)

    # Get base ratio from tiered thresholds
    base_ratio = 1.0
    for (min_size, max_size), ratio in SMALL_TABLE_KEEP_RATIOS.items():
        if min_size <= table_size <= max_size:
            base_ratio = ratio
            break

    # For prunable queries, reduce ratio further (but keep at least 50%)
    if is_prunable_query and base_ratio < 1.0:
        base_ratio = max(0.50, base_ratio - 0.10)

    # If ratio is 1.0, no need to score
    should_score = base_ratio < 1.0

    return base_ratio, should_score


@contextmanager
def suppress_ragatouille_output():
    """Silences RAGatouille's tqdm progress bars during internal calls."""
    with open(os.devnull, 'w') as devnull:
        old_stdout = sys.stdout
        old_stderr = sys.stderr
        sys.stdout = devnull
        sys.stderr = devnull
        try:
            yield
        finally:
            sys.stdout = old_stdout
            sys.stderr = old_stderr

def smart_truncate_columns(columns: str, max_chars: int, query: str = "") -> str:
    """Smartly truncates columns to keep relevant headers."""
    if len(columns) <= max_chars: return columns

    query_words = set(query.lower().split())
    # Handle both pipe and semicolon separators for WikiTab
    if ' | ' in columns:
        col_parts = columns.split(' | ')
    else:
        col_parts = columns.split('; ')

    scored_cols = []
    for col in col_parts:
        overlap = len(query_words.intersection(set(col.lower().split())))
        scored_cols.append((overlap, col))

    scored_cols.sort(reverse=True, key=lambda x: x[0])

    result = []
    current_len = 0
    for _, col in scored_cols:
        col_sep = col + " | "
        if current_len + len(col_sep) <= max_chars:
            result.append(col)
            current_len += len(col_sep)
        else:
            break

    if not result: # Fallback
        return columns[:max_chars]

    return " | ".join(result)

# ==================== MEMORY OPTIMIZED CLASSES ====================

class CompactRowChunk:
    """Uses __slots__ to reduce memory footprint by ~40% per object."""
    __slots__ = ['chunk_id', 'table_id', 'document_title', 'columns', 'row', 'row_idx']

    def __init__(self, data: dict):
        self.chunk_id = data['chunk_id']
        self.table_id = data['table_id']
        self.document_title = data['document_title']
        self.columns = data['columns']
        self.row = data['row']
        # Extract row index once at creation
        try:
            self.row_idx = int(self.chunk_id.rsplit('_row_', 1)[1])
        except:
            self.row_idx = -1

    def to_text(self, total_rows: int, numeric_extremes: dict, formatted_columns: str) -> str:
        """Generates the enriched text representation."""
        # Base content
        content = f"{self.document_title} | {formatted_columns} | {self.row}"

        # Skip enrichment for tiny tables or if no specific data
        if total_rows <= 1: return content

        markers = []
        # Structural
        if self.row_idx == 0: markers.extend(["[First Row]", "[Top]", "[Start]"])
        elif self.row_idx == total_rows - 1: markers.extend(["[Last Row]", "[Bottom]", "[Latest]"])

        # Numeric
        if self.row_idx in numeric_extremes.get('max_rows', set()):
            markers.extend(["[Maximum]", "[Highest]", "[Largest]"])
        if self.row_idx in numeric_extremes.get('min_rows', set()):
            markers.extend(["[Minimum]", "[Lowest]", "[Smallest]"])

        # Regex Features
        row_lower = self.row.lower()
        if ZERO_PATTERN.search(self.row) or NO_VALUE_PATTERN.search(row_lower):
            markers.append("[Zero/None]")
        if RANK_PATTERN.search(self.row):
            markers.append("[Ranked]")

        # Years
        year_matches = YEAR_PATTERN.findall(self.row)
        if year_matches:
            years = [int(y) for y in year_matches]
            if any(y >= 2020 for y in years): markers.append("[Recent]")
            elif any(y >= 2015 for y in years): markers.append("[Modern]")

        if markers:
            return f"{' '.join(markers)} | {content}"
        return content

@dataclass
class QueryMeta:
    """Pre-computed classification for a query."""
    query_id: str
    text: str
    original_data: dict
    primary_table_id: str
    keep_ratio: float
    is_full_table: bool
    forced_boundary: int

# ==================== RESOURCE MANAGER (CACHING) ====================

class ResourceManager:
    """Manages file I/O with LRU caching."""
    def __init__(self):
        self.offset_index = {}
        self.table_map = {}
        self.file_handle = None

    def load_index(self):
        print(f"📂 Loading Offset Index from {OFFSET_INDEX_FILE}...")
        with open(OFFSET_INDEX_FILE, 'r') as f:
            self.offset_index = fast_json_loads(f.read())

        # Build reverse map: table_id -> [chunk_ids]
        for cid in self.offset_index:
            parts = cid.rsplit('_row_', 1)
            if len(parts) == 2:
                self.table_map.setdefault(parts[0], []).append(cid)

        print(f"   Loaded {len(self.offset_index)} chunk offsets, {len(self.table_map)} tables.")

    def _detect_extremes(self, rows: List[CompactRowChunk]) -> dict:
        """Fast numeric extreme detection."""
        if len(rows) <= 2: return {'max_rows': set(), 'min_rows': set()}

        # Extract all numbers
        row_numbers = []
        for r in rows:
            nums = [float(n.replace(',', '').replace('%', ''))
                   for n in NUMBER_PATTERN.findall(r.row)
                   if n.replace(',', '').replace('%', '').replace('.', '').isdigit()]
            row_numbers.append((r.row_idx, nums))

        all_nums = [n for _, nums in row_numbers for n in nums]
        if len(all_nums) < 3: return {'max_rows': set(), 'min_rows': set()}

        all_nums.sort()
        top_thresh = all_nums[-3] if len(all_nums) >= 3 else all_nums[-1]
        bot_thresh = all_nums[2] if len(all_nums) >= 3 else all_nums[0]

        max_rows = {rid for rid, nums in row_numbers if any(n >= top_thresh for n in nums)}
        min_rows = {rid for rid, nums in row_numbers if any(n <= bot_thresh for n in nums)}

        return {'max_rows': max_rows, 'min_rows': min_rows}

    @lru_cache(maxsize=CACHE_SIZE)
    def get_table_data(self, table_id: str) -> Tuple[List[CompactRowChunk], Dict]:
        """Returns (rows, numeric_extremes). Cached."""
        if not self.file_handle:
            self.file_handle = open(ROW_CHUNKS_FILE, 'r')

        chunk_ids = self.table_map.get(table_id, [])
        if not chunk_ids: return [], {}

        # Optimized Read with Seek
        offsets = sorted([(cid, self.offset_index[cid]) for cid in chunk_ids], key=lambda x: x[1])
        rows = []
        for _, off in offsets:
            self.file_handle.seek(off)
            line = self.file_handle.readline()
            if line:
                rows.append(CompactRowChunk(fast_json_loads(line)))

        # Ensure correct order
        rows.sort(key=lambda x: x.row_idx)

        # Compute Metadata
        extremes = self._detect_extremes(rows)
        return rows, extremes

    def close(self):
        if self.file_handle: self.file_handle.close()

# ==================== MAIN PRUNER ====================

class WikiTabPruner:
    def __init__(self):
        print(f"🚀 Initializing WikiTab ColBERT Pruner...")
        print(f"   Device: {DEVICE}")

        # 1. Load Model
        self.model = RAGPretrainedModel.from_pretrained(COLBERT_MODEL)

        # 2. OPTIMIZATION: Torch Compile (PyTorch 2.0+)
        try:
            if hasattr(torch, 'compile'):
                print("🔥 Compiling model with torch.compile() for speed...")
                self.model.model = torch.compile(self.model.model)
        except Exception as e:
            print(f"⚠️ Compile skipped: {e}")

        # 3. Resources
        self.resources = ResourceManager()
        self.resources.load_index()

        # 4. Load query texts AND gold annotations
        # WikiTab format: each line has {table: {tableId}, questions: [{id, originalText, answer: {answerTexts}}]}
        self.query_texts = {}      # query_id -> query_text
        self.gold_tables = {}      # query_id -> table_id
        self.gold_answers = {}     # query_id -> [answer_texts]

        if os.path.exists(QUERY_TEXT_FILE):
            print(f"📂 Loading query texts and gold annotations from {QUERY_TEXT_FILE}...")
            with open(QUERY_TEXT_FILE, 'r') as f:
                for line in f:
                    obj = fast_json_loads(line)
                    table_id = obj.get('table', {}).get('tableId', '')
                    questions = obj.get('questions', [])
                    for q in questions:
                        qid = q.get('id')
                        qtext = q.get('originalText') or q.get('text') or ''
                        if qid and qtext:
                            self.query_texts[qid] = qtext
                            self.gold_tables[qid] = table_id

                            # Extract answers
                            answers = set()
                            ans_obj = q.get('answer', {})
                            for a in ans_obj.get('answerTexts', []):
                                answers.add(a.lower().strip())
                            # Also check for alternative answers if present
                            for alt in q.get('alternativeAnswers', []):
                                for a in alt.get('answerTexts', []):
                                    answers.add(a.lower().strip())
                            self.gold_answers[qid] = list(answers)

            print(f"   Loaded {len(self.query_texts)} query texts with gold annotations.")
        else:
            print(f"⚠️ Query text file not found: {QUERY_TEXT_FILE}")
            print(f"   Will use query_id as fallback (suboptimal scoring).")

    def classify_query(self, q_data: dict) -> QueryMeta:
        """One-Shot classification."""
        qid = q_data['query_id']
        # Use loaded query text, fallback to data field, then query_id
        text = self.query_texts.get(qid) or q_data.get('query_text') or qid
        results = q_data.get('results', [])
        primary_table = results[0]['doc_id'] if results else "unknown"

        t_lower = text.lower()
        q_words = set(QUERY_WORD_PATTERN.findall(t_lower))

        # Detect Type
        is_comprehensive = any(p in t_lower for p in COMPREHENSIVE_ENUMERATION_PATTERNS)
        is_superlative = bool(q_words.intersection(SUPERLATIVE_TRIGGERS))
        is_temporal = bool(q_words.intersection(TEMPORAL_TRIGGERS))
        is_list = any(p in t_lower for p in LIST_ENUMERATION_PATTERNS)
        is_episode = any(p in t_lower for p in EPISODE_TRIGGERS)
        is_cast = any(p in t_lower for p in CAST_LOOKUP_TRIGGERS)

        # Determine Ratio
        if is_comprehensive: ratio = COMPREHENSIVE_ENUMERATION_KEEP_RATIO
        elif is_temporal: ratio = TEMPORAL_KEEP_RATIO
        elif is_superlative: ratio = SUPERLATIVE_KEEP_RATIO
        elif is_list: ratio = LIST_ENUMERATION_KEEP_RATIO
        elif is_episode: ratio = EPISODE_KEEP_RATIO
        elif is_cast: ratio = CAST_LOOKUP_KEEP_RATIO
        else: ratio = KEEP_RATIO

        # Boundary Logic
        is_special = (is_comprehensive or is_superlative or is_temporal or is_list)
        boundary = FORCE_KEEP_BOUNDARY_COUNT if is_special else 3
        is_full = any(k in t_lower for k in [' all ', ' every ', 'full list'])

        return QueryMeta(qid, text, q_data, primary_table, ratio, is_full, boundary)

    def apply_pruning(self, meta: QueryMeta, rows: List[CompactRowChunk],
                      scores: List[float], extremes: Dict,
                      is_small_table: bool = False,
                      small_table_keep_ratio: Optional[float] = None) -> List[str]:
        """Decides which rows to keep based on scores + logic."""
        total_rows = len(rows)
        if total_rows == 0: return []

        # Determine keep ratio based on table type
        if is_small_table and small_table_keep_ratio is not None:
            # Small table: use pre-computed tiered ratio
            ratio = small_table_keep_ratio
        elif total_rows > LARGE_TABLE_THRESHOLD and meta.keep_ratio >= 0.6:
            # Large table: use large table ratio
            ratio = LARGE_TABLE_KEEP_RATIO
        else:
            # Regular table: use query-based ratio
            ratio = meta.keep_ratio

        # Calculate Counts
        target_count = min(total_rows, max(MIN_ROWS_TO_KEEP, int(total_rows * ratio)))
        if meta.is_full_table:
            target_count = min(total_rows, max(target_count, int(total_rows * 0.95)))

        keep_count = min(target_count, len(scores))

        # 1. Force Keep Sets
        forced = set()

        # Boundary rows - reduced for small tables
        if is_small_table:
            # For small tables, only force first and last row
            b_count = 1
        else:
            b_count = meta.forced_boundary if total_rows > 20 else total_rows
            b_count = min(b_count, total_rows // 2)

        for i in range(b_count): forced.add(i)
        for i in range(total_rows - b_count, total_rows): forced.add(i)

        # Extremes (skip for very small tables)
        if total_rows > 5:
            forced.update([r for r in extremes.get('max_rows', set()) if r < total_rows])
            forced.update([r for r in extremes.get('min_rows', set()) if r < total_rows])

        # Checkpoints for Huge Tables
        if total_rows > 256:
            for p in [0.25, 0.50, 0.75]:
                cp = int(total_rows * p)
                for off in range(-2, 3):
                    if 0 <= cp+off < total_rows: forced.add(cp+off)

        # 2. Score-Based Selection
        # Sort indices by score descending
        ranked_indices = sorted(range(len(scores)), key=lambda i: scores[i], reverse=True)
        top_k = set(ranked_indices[:keep_count])

        # Union all
        final_indices = sorted(list(forced.union(top_k)))

        # Map back to chunk_ids (handle out of bounds gracefully)
        return [rows[i].chunk_id for i in final_indices if i < len(rows)]

    def evaluate_single_query(self, qid: str, kept_rows_map: Dict[str, List[str]],
                                 seen_texts: set, seen_qids: set) -> Tuple[bool, bool, Optional[dict]]:
        """
        Evaluate a single query for gold table and target row recall.

        Returns:
            (counted, target_found, missed_entry)
            - counted: True if this query was counted in evaluation
            - target_found: True if target rows were found
            - missed_entry: Dict with missed info if target was missed, else None
        """
        # Skip if no gold annotations
        if qid not in self.gold_answers:
            return False, False, None

        answers = self.gold_answers[qid]
        if not answers:
            return False, False, None

        # Deduplicate by text
        qtext = self.query_texts.get(qid, "")
        qtext_norm = qtext.lower().strip()

        if qtext_norm in seen_texts:
            return False, False, None
        seen_texts.add(qtext_norm)

        # Deduplicate by qid
        if qid in seen_qids:
            return False, False, None
        seen_qids.add(qid)

        gold_tid = self.gold_tables.get(qid)

        # TABLE recall - check if gold table is in kept rows
        if gold_tid not in kept_rows_map:
            return True, False, {
                "qid": qid,
                "query_text": qtext_norm,
                "reason": "gold_table_missing",
                "gold_table_id": gold_tid,
                "answers": answers
            }

        # Identify TARGET rows (rows containing the answer)
        target_row_ids = []
        rows, _ = self.resources.get_table_data(gold_tid)
        for r in rows:
            row_norm = normalize_text(r.row)
            for a in answers:
                a_norm = normalize_text(a)
                if a_norm and a_norm in row_norm:
                    target_row_ids.append(r.chunk_id)
                    break

        # If no target rows found in full table, count as success (not a pruning issue)
        if not target_row_ids:
            return True, True, None

        # ROW recall - ALL target rows must be present
        kept_ids = set(kept_rows_map.get(gold_tid, []))
        target_row_set = set(target_row_ids)

        if target_row_set.issubset(kept_ids):
            return True, True, None
        else:
            missed_rows = target_row_set - kept_ids
            return True, False, {
                "qid": qid,
                "query_text": qtext_norm,
                "reason": "target_row_missing",
                "gold_table_id": gold_tid,
                "answers": answers,
                "target_rows": target_row_ids,
                "kept_rows_count": len(kept_ids),
                "missed_rows": list(missed_rows)
            }

    def evaluate(self, kept_rows_data: Dict, missed_file: str) -> Dict:
        """
        Evaluate gold table recall and target row recall.

        Args:
            kept_rows_data: dict of query_id -> {table_id: [row_ids]}
            missed_file: path to write missed cases

        Returns:
            Evaluation statistics
        """
        if not self.gold_answers:
            print("\n⚠️  No gold annotations available. Skipping evaluation.")
            return {}

        print(f"\n📊 Evaluating target row recall...")

        seen_texts = set()
        seen_qids = set()

        total = 0
        gold_table_found = 0
        target_row_found = 0
        missed_entries = []

        for qid, answers in tqdm(self.gold_answers.items(), desc="Evaluating"):
            # Skip if no answers
            if not answers:
                continue

            # Deduplicate by text
            qtext = self.query_texts.get(qid, "")
            qtext_norm = qtext.lower().strip()

            if qtext_norm in seen_texts:
                continue
            seen_texts.add(qtext_norm)

            # Deduplicate by qid
            if qid in seen_qids:
                continue
            seen_qids.add(qid)

            # Check if this query was processed
            if qid not in kept_rows_data:
                continue

            total += 1

            gold_tid = self.gold_tables.get(qid)
            kept_dict = kept_rows_data.get(qid, {})

            # TABLE recall
            if gold_tid in kept_dict:
                gold_table_found += 1
            else:
                missed_entries.append({
                    "qid": qid,
                    "query_text": qtext_norm,
                    "reason": "gold_table_missing",
                    "gold_table_id": gold_tid,
                    "answers": answers
                })
                continue

            # Identify TARGET rows (rows containing the answer)
            target_row_ids = []
            rows, _ = self.resources.get_table_data(gold_tid)
            for r in rows:
                row_norm = normalize_text(r.row)
                for a in answers:
                    a_norm = normalize_text(a)
                    if a_norm and a_norm in row_norm:
                        target_row_ids.append(r.chunk_id)
                        break

            # If no target rows found in full table, count as success (not a pruning issue)
            if not target_row_ids:
                target_row_found += 1
                continue

            # ROW recall - ALL target rows must be present
            kept_ids = set(kept_dict.get(gold_tid, []))
            target_row_set = set(target_row_ids)

            if target_row_set.issubset(kept_ids):
                target_row_found += 1
            else:
                # Find which target rows were missed
                missed_rows = target_row_set - kept_ids
                missed_entries.append({
                    "qid": qid,
                    "query_text": qtext_norm,
                    "reason": "target_row_missing",
                    "gold_table_id": gold_tid,
                    "answers": answers,
                    "target_rows": target_row_ids,
                    "kept_rows_count": len(kept_ids),
                    "missed_rows": list(missed_rows)
                })

        # Save missed cases
        if missed_entries:
            with open(missed_file, "w") as f:
                for m in missed_entries:
                    f.write(fast_json_dumps(m) + "\n")
            print(f"   📄 Missed cases saved to: {missed_file}")

        return {
            "total_queries": total,
            "gold_table_found": gold_table_found,
            "target_row_found": target_row_found,
            "gold_table_recall": gold_table_found / max(total, 1),
            "target_row_recall": target_row_found / max(total, 1),
            "missed_cases": len(missed_entries)
        }

    def run(self, start_idx: int = 0, end_idx: int = None, skip_eval: bool = False,
            resume: bool = False, top_k: int = None):
        """
        Run pruning on a batch of queries.

        Args:
            start_idx: Starting query index (inclusive, 0-based)
            end_idx: Ending query index (exclusive). None means process all remaining.
            skip_eval: Skip evaluation step (faster processing)
            resume: Resume from last checkpoint if output files exist
        """
        # 1. Load & Cluster Queries
        print("🧠 Loading & Clustering Queries...")
        all_queries = []
        with open(QUERIES_FILE, 'r') as f:
            for line in f:
                all_queries.append(fast_json_loads(line))

        # Truncate results per query to top-K tables if specified
        if top_k is not None:
            print(f"   ✂️ Truncating to top-{top_k} tables per query...")
            for q in all_queries:
                if 'results' in q and len(q['results']) > top_k:
                    q['results'] = q['results'][:top_k]

        total_queries = len(all_queries)

        # Apply batch range
        if end_idx is None:
            end_idx = total_queries
        end_idx = min(end_idx, total_queries)
        start_idx = max(0, start_idx)

        if start_idx >= end_idx:
            print(f"⚠️ Invalid range: start={start_idx}, end={end_idx}, total={total_queries}")
            return

        batch_queries_raw = all_queries[start_idx:end_idx]
        queries = [self.classify_query(q) for q in batch_queries_raw]

        # CLUSTERING: Sort by primary table ID to maximize Cache Hits
        queries.sort(key=lambda x: x.primary_table_id)
        print(f"   Processing queries {start_idx} to {end_idx-1} ({len(queries)} queries)")

        # 2. Prepare Output
        os.makedirs(OUTPUT_DIR, exist_ok=True)

        # Use batch-specific output files
        kept_file = os.path.join(OUTPUT_DIR, f"kept_row_ids_{start_idx}_{end_idx}.jsonl")
        pruned_file = os.path.join(OUTPUT_DIR, f"pruned_tables_{start_idx}_{end_idx}.jsonl")
        stats_file = os.path.join(OUTPUT_DIR, f"pruning_stats_{start_idx}_{end_idx}.json")
        missed_file = os.path.join(OUTPUT_DIR, f"missed_target_rows_{start_idx}_{end_idx}.jsonl")

        # Track kept rows for evaluation
        kept_rows_data = {}

        # For deduplication in incremental evaluation
        seen_texts = set()
        seen_qids = set()

        # Set to track already processed query IDs (for resume)
        processed_qids = set()

        # Default stats
        stats = {
            'batch_start': start_idx,
            'batch_end': end_idx,
            'processed': 0,
            'total_rows': 0,
            'kept_rows': 0,
            'small_tables_skipped': 0,
            # Evaluation metrics (updated incrementally)
            'eval_total': 0,
            'gold_table_found': 0,
            'target_row_found': 0,
            'gold_table_recall': 0.0,
            'target_row_recall': 0.0,
            'missed_cases': 0
        }

        # --- RESUME LOGIC ---
        if resume and os.path.exists(kept_file) and os.path.exists(stats_file):
            print(f"\n🔄 RESUME MODE: Detecting previous progress...")

            # Load existing stats
            try:
                with open(stats_file, 'r') as f:
                    stats = fast_json_loads(f.read())
                print(f"   ✓ Loaded stats: {stats['processed']} queries already processed")
            except Exception as e:
                print(f"   ⚠️ Could not load stats file: {e}")
                print(f"   Will count from output files instead...")

            # Load processed query IDs and their kept_rows for evaluation dedup
            try:
                with open(kept_file, 'r') as f:
                    for line in f:
                        if line.strip():
                            entry = fast_json_loads(line)
                            qid = entry.get('query_id')
                            if qid:
                                processed_qids.add(qid)
                                kept_rows_data[qid] = entry.get('kept_rows', {})

                                # Rebuild seen_texts and seen_qids for evaluation dedup
                                qtext = self.query_texts.get(qid, "")
                                if qtext:
                                    seen_texts.add(qtext.lower().strip())
                                seen_qids.add(qid)

                print(f"   ✓ Found {len(processed_qids)} already processed queries")

                # Update stats.processed if it doesn't match (in case stats file was outdated)
                if stats['processed'] != len(processed_qids):
                    print(f"   ⚠️ Stats mismatch: stats says {stats['processed']}, files have {len(processed_qids)}")
                    print(f"   Using file count as ground truth...")
                    stats['processed'] = len(processed_qids)

            except Exception as e:
                print(f"   ⚠️ Could not load kept_rows file: {e}")
                resume = False  # Fall back to fresh start

            if len(processed_qids) > 0:
                remaining = len(queries) - len(processed_qids)
                print(f"   📊 Remaining queries to process: {remaining}")

                # Recalculate evaluation stats from loaded data to ensure accuracy
                if not skip_eval and self.gold_answers:
                    print(f"   🔄 Recalculating evaluation stats from loaded data...")
                    # Reset eval counters
                    stats['eval_total'] = 0
                    stats['gold_table_found'] = 0
                    stats['target_row_found'] = 0
                    stats['missed_cases'] = 0

                    # Create fresh sets for recalculation
                    recalc_seen_texts = set()
                    recalc_seen_qids = set()

                    for qid, kept_rows_map in kept_rows_data.items():
                        counted, target_found, _ = self.evaluate_single_query(
                            qid, kept_rows_map, recalc_seen_texts, recalc_seen_qids
                        )
                        if counted:
                            stats['eval_total'] += 1
                            # Check if gold table was found
                            gold_tid = self.gold_tables.get(qid)
                            if gold_tid in kept_rows_map:
                                stats['gold_table_found'] += 1
                            if target_found:
                                stats['target_row_found'] += 1
                            else:
                                stats['missed_cases'] += 1

                    # Update recall metrics
                    if stats['eval_total'] > 0:
                        stats['gold_table_recall'] = stats['gold_table_found'] / stats['eval_total']
                        stats['target_row_recall'] = stats['target_row_found'] / stats['eval_total']

                    print(f"   ✓ Eval stats recalculated: {stats['eval_total']} queries, "
                          f"Target Row Recall: {stats['target_row_recall']:.3f}")

                if remaining <= 0:
                    print(f"\n✅ All queries already processed! Nothing to do.")
                    # Save final stats
                    with open(stats_file, 'w') as f:
                        f.write(fast_json_dumps(stats))
                    self.resources.close()
                    return

                # Filter out already processed queries from the list
                queries = [q for q in queries if q.query_id not in processed_qids]
                print(f"   ✓ Filtered query list: {len(queries)} queries to process")
            else:
                print(f"   No previous progress found. Starting fresh...")
                resume = False

        # Open files (append mode if resuming, write mode otherwise)
        file_mode = 'a' if resume and len(processed_qids) > 0 else 'w'
        f_kept = open(kept_file, file_mode)
        f_pruned = open(pruned_file, file_mode)
        f_missed = open(missed_file, file_mode) if not skip_eval else None

        # Track count before this run for summary
        resumed_count = len(processed_qids)

        if file_mode == 'w':
            print(f"\n📝 Starting fresh (overwriting existing files if any)")

        # 3. Main Loop
        # GC Tuning: Disable auto-GC to prevent CPU stutter
        gc.disable()

        print("⚡ Starting Processing Loop...")
        for i, q_meta in enumerate(tqdm(queries, desc=f"Batch {start_idx}-{end_idx}")):

            # Manual GC
            if i % GC_THRESHOLD == 0: gc.collect()

            kept_rows_map = {}
            pruned_tables_list = []

            # Identify tables
            table_ids = list(set([r['doc_id'] for r in q_meta.original_data.get('results', [])]))

            # --- BATCH PREPARATION ---
            # We collect all rows for all tables in this query into one batch
            inference_batch = [] # List of (text, table_id, row_index, chunk_id)
            batch_metadata = {}  # table_id -> {rows: [], extremes: []}

            for tid in table_ids:
                rows, extremes = self.resources.get_table_data(tid)
                if not rows: continue

                total_rows = len(rows)

                # SMART SMALL TABLE HANDLING (Tiered + Query-Aware)
                if total_rows <= SMALL_TABLE_THRESHOLD:
                    keep_ratio, should_score = get_small_table_keep_ratio(total_rows, q_meta.text)

                    if not should_score:
                        # Tiny tables (<=5 rows): keep 100%, skip scoring
                        ids = [r.chunk_id for r in rows]
                        kept_rows_map[tid] = ids
                        stats['small_tables_skipped'] += 1
                        stats['total_rows'] += total_rows
                        stats['kept_rows'] += total_rows
                        pruned_tables_list.append({
                            'table_id': tid, 'original': total_rows, 'pruned': total_rows,
                            'kept_ids': ids, 'scores': [1.0] * total_rows
                        })
                        continue
                    else:
                        # Small tables (6-15 rows): score and prune with tiered ratio
                        cols = smart_truncate_columns(rows[0].columns, MAX_COLUMN_CHARS, q_meta.text)
                        batch_metadata[tid] = {
                            'rows': rows,
                            'extremes': extremes,
                            'is_small_table': True,
                            'small_table_keep_ratio': keep_ratio
                        }
                        for r_idx, row in enumerate(rows):
                            txt = row.to_text(total_rows, extremes, cols)
                            inference_batch.append((txt, tid, r_idx, row.chunk_id))
                        continue

                # Prepare Text (Regular tables > SMALL_TABLE_THRESHOLD)
                cols = smart_truncate_columns(rows[0].columns, MAX_COLUMN_CHARS, q_meta.text)
                batch_metadata[tid] = {
                    'rows': rows,
                    'extremes': extremes,
                    'is_small_table': False,
                    'small_table_keep_ratio': None
                }

                for r_idx, row in enumerate(rows):
                    txt = row.to_text(total_rows, extremes, cols)
                    inference_batch.append((txt, tid, r_idx, row.chunk_id))

            # --- GPU INFERENCE ---
            if inference_batch:
                # 1. Length-Sorted Batching (Minimizes Padding)
                # We store original index to verify, but here we just need grouping by ID later
                inference_batch.sort(key=lambda x: len(x[0]), reverse=True)
                sorted_texts = [x[0] for x in inference_batch]

                # 2. Mixed Precision Inference (AMP)
                # Autocast enables FP16 (2x speedup)
                with suppress_ragatouille_output():
                    with torch.cuda.amp.autocast():
                        results = self.model.rerank(query=q_meta.text, documents=sorted_texts, k=len(sorted_texts))

                # 3. Map Scores Back
                # RAGatouille returns [{'result_index': int, 'score': float}, ...]
                # result_index maps to sorted_texts index

                # Temporary storage: tid -> [(row_idx, score)]
                table_scores = {}

                for res in results:
                    orig_idx = res['result_index']
                    score = res['score']

                    _, tid, r_idx, _ = inference_batch[orig_idx]

                    if tid not in table_scores: table_scores[tid] = []
                    table_scores[tid].append((r_idx, score))

                # 4. Apply Pruning Per Table
                for tid, scored_rows in table_scores.items():
                    # Sort by row index to match 'rows' list order for logic
                    scored_rows.sort(key=lambda x: x[0])

                    final_scores = [x[1] for x in scored_rows]

                    info = batch_metadata[tid]
                    kept_ids = self.apply_pruning(
                        q_meta, info['rows'], final_scores, info['extremes'],
                        is_small_table=info.get('is_small_table', False),
                        small_table_keep_ratio=info.get('small_table_keep_ratio')
                    )

                    kept_rows_map[tid] = kept_ids
                    stats['total_rows'] += len(info['rows'])
                    stats['kept_rows'] += len(kept_ids)

                    # Track small table pruning separately
                    if info.get('is_small_table'):
                        stats['small_tables_pruned'] = stats.get('small_tables_pruned', 0) + 1

                    pruned_tables_list.append({
                        'table_id': tid,
                        'original': len(info['rows']),
                        'pruned': len(kept_ids),
                        'kept_ids': kept_ids,
                        'scores': final_scores
                    })

            # Write Results immediately
            f_kept.write(fast_json_dumps({"query_id": q_meta.query_id, "kept_rows": kept_rows_map}) + '\n')
            f_pruned.write(fast_json_dumps({"query_id": q_meta.query_id, "pruned_tables": pruned_tables_list}) + '\n')
            stats['processed'] += 1

            # Store for evaluation
            kept_rows_data[q_meta.query_id] = kept_rows_map

            # Incremental evaluation (if not skipped)
            if not skip_eval and self.gold_answers:
                counted, target_found, missed_entry = self.evaluate_single_query(
                    q_meta.query_id, kept_rows_map, seen_texts, seen_qids
                )
                if counted:
                    stats['eval_total'] += 1
                    # Gold table is found if we didn't get a "gold_table_missing" error
                    if missed_entry is None or missed_entry.get('reason') != 'gold_table_missing':
                        stats['gold_table_found'] += 1
                    if target_found:
                        stats['target_row_found'] += 1
                    else:
                        stats['missed_cases'] += 1
                    # Update recall metrics
                    if stats['eval_total'] > 0:
                        stats['gold_table_recall'] = stats['gold_table_found'] / stats['eval_total']
                        stats['target_row_recall'] = stats['target_row_found'] / stats['eval_total']
                    # Write missed entry
                    if missed_entry and f_missed:
                        f_missed.write(fast_json_dumps(missed_entry) + '\n')

            # Save stats every 100 queries
            if stats['processed'] % 100 == 0:
                with open(stats_file, 'w') as f_stats:
                    f_stats.write(fast_json_dumps(stats))
                print(f"   💾 Checkpoint: Saved stats at {stats['processed']} queries "
                      f"(Target Row Recall: {stats['target_row_recall']:.3f})")

        # Cleanup
        gc.enable()
        f_kept.close()
        f_pruned.close()
        if f_missed:
            f_missed.close()

        # Evaluation already done incrementally
        if skip_eval:
            print("\n⚡ Skipping evaluation (--skip-eval flag)")

        # Save stats
        with open(stats_file, 'w') as f:
            f.write(fast_json_dumps(stats))

        self.resources.close()

        # Print Summary
        print("\n" + "="*70)
        print("📈 PRUNING & EVALUATION SUMMARY")
        print("="*70)

        print(f"\n🔹 BATCH INFO:")
        print(f"   Range: {start_idx} to {end_idx-1}")
        print(f"   Total processed: {stats['processed']} queries")
        if resumed_count > 0:
            print(f"   Resumed from: {resumed_count} queries")
            print(f"   Newly processed: {stats['processed'] - resumed_count} queries")

        print(f"\n🔹 PRUNING STATISTICS:")
        print(f"   Total rows: {stats['total_rows']}")
        print(f"   Kept rows: {stats['kept_rows']}")
        if stats['total_rows'] > 0:
            reduction = (1 - stats['kept_rows']/stats['total_rows']) * 100
            print(f"   Reduction: {reduction:.1f}%")
        print(f"   Tiny tables (<=5 rows, 100% kept): {stats['small_tables_skipped']}")
        print(f"   Small tables (6-15 rows, pruned): {stats.get('small_tables_pruned', 0)}")

        if not skip_eval and stats['eval_total'] > 0:
            print(f"\n🔹 TARGET ROW RECALL:")
            print(f"   Queries evaluated: {stats['eval_total']}")
            print(f"   Gold table recall: {stats['gold_table_found']}/{stats['eval_total']} = {stats['gold_table_recall']:.3f}")
            print(f"   Target row recall: {stats['target_row_found']}/{stats['eval_total']} = {stats['target_row_recall']:.3f}")
            print(f"   Missed cases: {stats['missed_cases']}")

        print(f"\n🔹 OUTPUT FILES:")
        print(f"   {kept_file}")
        print(f"   {pruned_file}")
        print(f"   {stats_file}")
        if not skip_eval:
            print(f"   {missed_file}")

        print("="*70)
        print("✅ PRUNING COMPLETE!")
        print("="*70 + "\n")


def parse_args():
    parser = argparse.ArgumentParser(
        description='WikiTab ColBERT Table Pruner with Batch Processing',
        formatter_class=argparse.RawDescriptionHelpFormatter,
        epilog="""
Examples:
  python colbert_pruner_wikitab.py                        # Process all queries
  python colbert_pruner_wikitab.py --start 0 --end 100    # Process queries 0-99
  python colbert_pruner_wikitab.py -s 0 -e 500            # Short form
  python colbert_pruner_wikitab.py --skip-eval            # Skip evaluation (faster)
  python colbert_pruner_wikitab.py --resume               # Resume from checkpoint
        """
    )
    parser.add_argument('--start', '-s', type=int, default=0,
                        help='Starting query index (inclusive, 0-based). Default: 0')
    parser.add_argument('--end', '-e', type=int, default=None,
                        help='Ending query index (exclusive). Default: process all')
    parser.add_argument('--top-k', '-k', type=int, default=None,
                        help='Keep only top-K tables per query (e.g. 500). Default: use all')
    parser.add_argument('--skip-eval', action='store_true',
                        help='Skip evaluation step (faster processing)')
    parser.add_argument('--resume', action='store_true',
                        help='Resume from last checkpoint (auto-detects progress)')
    return parser.parse_args()


if __name__ == "__main__":
    args = parse_args()

    pruner = WikiTabPruner()
    pruner.run(
        start_idx=args.start,
        end_idx=args.end,
        skip_eval=args.skip_eval,
        resume=args.resume,
        top_k=args.top_k
    )