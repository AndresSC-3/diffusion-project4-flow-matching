# Debug Log

1. **UnicodeDecodeError when reading YAML**
   - *Problem:* Windows tried to read `cifar10_fm.yaml` using the default CP1252 encoding, but the file contained Chinese characters/special symbols in the comments.
   - *Solution:* Modified `train.py` to explicitly open the file with `encoding='utf-8'`.

2. **IndentationError and Nested Functions**
   - *Problem:* When implementing `compute_fm_loss`, the new function was accidentally pasted inside the original placeholder function, causing a syntax error.
   - *Solution:* Rewrote the function cleanly at the top level of `train.py` and matched the 5-argument signature expected by the `train` loop.

3. **Mismatched Arguments in Sampler**
   - *Problem:* The `main()` function called `euler_sample` with arguments like `n_samples` and `class_label`, but the placeholder had a different signature.
   - *Solution:* Rewrote `sample.py` to match the exact arguments expected by the CLI script.

4. **CPU Limitations (No GPU)**
   - *Problem:* Training 200K steps and evaluating FID on a CPU is impossible (would take weeks).
   - *Solution:* Verified the code via `check_setup.py`, implemented the theoretical analysis for the report, and documented the limitations.