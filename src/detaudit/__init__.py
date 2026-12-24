"""detaudit: a statistical audit of AI-text detectors.

Convention used everywhere: a detector returns a real-valued score where HIGHER means
"more likely AI-generated". Human-written text is the null hypothesis; flagging a human
essay is a false positive (a false accusation).
"""

__version__ = "0.1.0"
