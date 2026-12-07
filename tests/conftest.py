import os, sys
sys.path.insert(0, os.path.dirname(os.path.dirname(os.path.abspath(__file__))))
os.environ.setdefault("METACULUS_TOKEN", "test-token")
os.environ.setdefault("OPENROUTER_API_KEY", "test-key")
