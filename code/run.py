#!/usr/bin/env python3
"""Run (or resume) the experiment through the shared pipeline runner.  Usage: python code/run.py [model ...]"""
import os, sys
ROOT = os.path.dirname(os.path.dirname(os.path.abspath(__file__)))
sys.path.insert(0, os.path.join(ROOT, "..", "_pipeline")); sys.path.insert(0, os.path.join(ROOT, "code"))
import experiment as exp
from rp import runner
runner.run(exp, os.path.join(ROOT, "raw"), sys.argv[1:] or None)
