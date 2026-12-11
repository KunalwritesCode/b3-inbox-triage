# Saved models

The current branch ships `models/baseline.pkl`, used by `src/predict.py` and the DEC-014 baseline results. It contains the scikit-learn vectorizer and classifier together with the routing configuration. The setup is character 2–5-grams, C = 5, threshold 0.50, and `to_human` at 0.1. It was regenerated with `python src/baseline.py`; the validation and field A result JSONs record commit `0516186`.

The neural model and its artifacts exist on `feat/neural-model` but are not merged into this branch. It has not been scored on field B or the frozen test.

Commit the models your `predict` command and your final results use, so that anyone can route a message right after cloning, without training (demo step D1).

- Keep each file under 50 MiB. GitHub warns above 50 MiB and refuses files above 100 MiB.
- Save everything a model needs to run: the scikit-learn model and its vectoriser together, and for the PyTorch model the weights (the state dictionary) together with the vocabulary and the settings that rebuild the network.
- Name files by system and tag, for example `baseline_v1.joblib` or `neural_v1.pt` with `neural_v1_vocab.json`.
- For each model, write in `docs/DECISIONS.md` or the README the commit that trained it and the command that reproduces it.
- Load only model files your own team produced; a pickled file can run code when it is loaded.
