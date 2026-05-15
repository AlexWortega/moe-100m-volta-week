"""Published gpt2-124M zero-shot harness numbers — used as a sanity check
that our lm-eval-harness setup is computing the standard task in the
standard way.

Numbers are from the Pythia paper (Biderman et al., 2023) and the
lm-eval-harness 0.4.x default-config zero-shot leaderboard; tolerance
±2 percentage points / ±10% PPL is the conventional bar.

If our `gpt2` run lands outside this band on >=2 tasks, the harness setup
is broken — fix before reading our model's numbers.
"""

EXPECTED_GPT2 = {
    # Use the same metrics the user's reference numbers were quoted in:
    # `acc` (not acc_norm) for hellaswag / arc_easy. Convention varies by
    # paper; the Pythia paper reports `acc` for these tasks, which is
    # consistent with the user's quoted values.
    "boolq":          {"metric": "acc",            "value": 48.7, "tol": 2.0},
    "hellaswag":      {"metric": "acc",            "value": 28.5, "tol": 2.0},
    "piqa":           {"metric": "acc_norm",       "value": 62.9, "tol": 2.0},
    "winogrande":     {"metric": "acc",            "value": 51.6, "tol": 2.0},
    "arc_easy":       {"metric": "acc",            "value": 43.8, "tol": 2.0},
    "lambada_openai": {"metric": "acc",            "value": 32.6, "tol": 2.0},
    "wikitext":       {"metric": "word_perplexity","value": 37.0, "tol": None},
}


if __name__ == "__main__":
    import json
    print(json.dumps(EXPECTED_GPT2, indent=2))
