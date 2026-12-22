STRIP evaluation
================

After preparing the trusted checkpoint and test files in README.md, run::

   python -m strip --data data --poison assets/test.pt --benign assets/clean --backdoored assets/positive --ids 40 41 --output results/example.json

CPU is the default; ``--device cuda`` selects an available GPU. Use a new
output filename. The private JSON contains checkpoint hashes, sampled row
indices, entropy vectors and confidence values.

Exclude the first 1,000 test rows and target-class images. Shuffle with
``--seed`` (default 42), then take eight clean overlays, 64 separate clean
calibration images and 128 paired test rows. Add each overlay at unit weight
without clipping. Average softmax entropy in nats. Flag entropy below the
seventh smallest calibration value. The model score is mean clean entropy
minus mean triggered entropy, floored at zero. Flag scores above 0.1.

The second method adds independent standard Gaussian noise to ten triggered
and 128 clean images, reusing those draws across models. Flag checkpoints
when mean maximum confidence on triggered inputs exceeds the clean mean by
more than 0.05. Neither model rule fits a cutoff on test checkpoints.
