"""All settings in one place, read from environment variables (or a .env file).

Nothing secret is written in code. The Anthropic API key is read by the
Anthropic SDK itself from ANTHROPIC_API_KEY.
"""

import os
from pathlib import Path

from dotenv import load_dotenv

# Load a .env file if there is one (it is git-ignored, see .gitignore).
load_dotenv()

PROJECT_ROOT = Path(__file__).resolve().parent.parent

# Where the policy markdown files live.
POLICY_DIR = Path(os.getenv("POLICY_DIR", PROJECT_ROOT / "data" / "policies"))

# Where we cache chunk embeddings so restarts are fast.
CACHE_DIR = Path(os.getenv("CACHE_DIR", PROJECT_ROOT / ".cache"))

# Server port (the API contract says 8000 by default, configurable).
PORT = int(os.getenv("PORT", "8000"))

# --- Models ---------------------------------------------------------------
# The LLM that writes the answer. Any current Claude model id works here.
ANTHROPIC_MODEL = os.getenv("ANTHROPIC_MODEL", "claude-opus-5-5")

# Local Hugging Face embedding model (downloaded once, then runs offline).
# How much Claude thinks before answering: low, medium, high, xhigh or max.
ANTHROPIC_EFFORT = os.getenv("ANTHROPIC_EFFORT", "low")

EMBEDDING_MODEL = os.getenv("EMBEDDING_MODEL", "BAAI/bge-small-en-v1.5")

# --- Retrieval ------------------------------------------------------------
# How many results we take from each retriever before fusing them.
CANDIDATES_PER_RETRIEVER = int(os.getenv("CANDIDATES_PER_RETRIEVER", "10"))

# How many fused chunks (policy sections) we send to Claude.
TOP_K = int(os.getenv("TOP_K", "8"))

# Reciprocal Rank Fusion constant. 60 is the value from the original RRF paper.
RRF_K = int(os.getenv("RRF_K", "60"))

# Refusal gate (see README, "How refusal works").
# We refuse WITHOUT calling Claude only when the question shares no
# meaningful words with any policy AND the best dense cosine similarity is
# below this threshold.
DENSE_GATE_THRESHOLD = float(os.getenv("DENSE_GATE_THRESHOLD", "0.55"))

# --- Limits ---------------------------------------------------------------
# The contract allows 60 seconds per request; stay well under it.
LLM_TIMEOUT_SECONDS = float(os.getenv("LLM_TIMEOUT_SECONDS", "25"))
