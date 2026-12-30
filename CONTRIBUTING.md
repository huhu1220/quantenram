# Contributing

The most useful thing you can add is **a trace of a model that is not in the list yet**.

## Add a trace (no programming)

```
pip install -e ".[trace]"
quantenram trace org/model-name -o traces/model-name.npz
```

- Add `--stream` if the model is larger than your free disk space. Files are then deleted as soon as they were used.
- 16 GB of RAM are enough for everything we tried so far. No GPU needed.
- Look at the accuracy that is printed. A working model gets well above 30 % of the next tokens right on Wikipedia text.
  If yours gets 2 %, the engine reads this model wrongly: please open an issue instead of a pull request.
- Run `python tools/make_curve.py`, then open a pull request with the trace and the changed JSON files.

Traces contain expert numbers only, no text.

## Add a model family

`read_spec` in `src/quantenram/engine.py` translates a `config.json` into about twenty settings. If your family
only differs in names, that is a five-line change. Every family needs a case in `tests/test_engine.py`, which
compares our output with the reference code in `transformers` on a tiny random model.

## Report a wrong number

If something here is wrong, please say so. An issue with the command and the output is enough.

## Rules for claims

- Say whether a number is measured, simulated or calculated.
- Compare with the best known method at the same amount of RAM.
- If the idea already exists, name who had it first.
- Failed experiments are welcome in `lab/`.
