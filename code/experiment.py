"""Positive-prompting experiment definition, consumed by the pipeline runner (_pipeline/rp/runner.py).
Items and framings are imported from run_experiment.py so the item sample is byte-identical to the logged run."""
import os, sys
HERE = os.path.dirname(os.path.abspath(__file__))
sys.path.insert(0, HERE)
import run_experiment as _orig

FRAMINGS = _orig.FRAMINGS
CONDITIONS = list(FRAMINGS)
ITEMS = _orig.build_items()
make_prompt = _orig.make_prompt
MODELS = {
    "nemotron-3.5-bolt-e4b": ("nvidia", "nvidia/nemotron-3.5-bolt-e4b", 4),
    "qwen4-35b-a3b":         ("nvidia", "qwen/qwen4-35b-a3b", 4),
    "claude-haiku-4.5":      ("anthropic", "claude-haiku-4-5-20251001", 6),
}
# Started but capped by the Gemini free tier (500 requests/day); partial log in raw/partial/, reported in the appendix only.
PARTIAL_MODELS = {"gemini-3.1-flash-lite": ("gemini", "gemini-3.1-flash-lite", 8)}
