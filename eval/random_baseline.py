"""Analytic random-chance baseline per task.

We compute the expected accuracy of picking uniformly at random among the
candidates the harness presents. For tasks with no `acc_norm`, the same
random number applies.
"""

# (task -> n_choices). All numbers from the lm-eval-harness task definitions.
RANDOM_BASELINES = {
    # binary yes/no
    "boolq":            {"acc": 100.0 / 2,    "n_choices": 2},
    # 4-way multiple choice
    "hellaswag":        {"acc": 100.0 / 4,    "n_choices": 4},
    "arc_easy":         {"acc": 100.0 / 4,    "n_choices": 4},
    # 2-way coreference
    "piqa":             {"acc": 100.0 / 2,    "n_choices": 2},
    "winogrande":       {"acc": 100.0 / 2,    "n_choices": 2},
    # next-token: random accuracy is 1 / |V| ≈ 0 for any reasonable vocab.
    "lambada_openai":   {"acc": 0.0,          "n_choices": 50257},
    # perplexity: random is uniform-distribution loss, e^log_vocab
    # Reported as PPL ≈ |V| for "raw" wikitext bytes; report as N/A
    "wikitext":         {"acc": None,         "n_choices": None},
}


def get(task: str):
    return RANDOM_BASELINES.get(task)


if __name__ == "__main__":
    import json
    print(json.dumps(RANDOM_BASELINES, indent=2))
