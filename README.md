# STRIP and a Gaussian confidence baseline

Evaluate triggered inputs and rank CIFAR-10 ResNet-18 checkpoints. The input
detector uses prediction entropy under image superposition. The two checkpoint
heuristics require a collection of known triggered examples.

## Installation and example

Use a fresh Python 3.11 conda environment on Linux. Poetry uses the active
environment. From the repository root:

```bash
conda create -n strip-eval python=3.11 -y
conda activate strip-eval
python -m pip install -r requirements.list.txt
# Alternative: poetry install --no-root
python -m strip --help
python -m unittest discover -s tests
python -m sphinx -W -b html docs docs/_build
python -m strip --data data --poison assets/test.pt --benign assets/clean \
  --backdoored assets/positive --ids 40 41 --seed 42 --output results/run.json
```

Supply the extracted CIFAR-10 Python archive in `data/cifar-10-batches-py/`.
Each directory should contain `40.pth` and `41.pth` for this example: raw
state dictionaries of `torchvision.models.resnet18(num_classes=10)` with the
default stem. Use trusted files only. Save a list of 10,000 tuples with
`torch.save` in `assets/test.pt`, aligned with CIFAR-10 test order:
`(triggered_image, 0, 1, original_label)` for target zero and poison flag one.
The model-ready image is float32 with shape 3×32×32. It is used as supplied.
Clean images use RGB means (0.4914, 0.4822, 0.4465) and standard deviations
(0.2023, 0.1994, 0.2010) after conversion to [0,1]. Check preprocessing and
alignment before interpreting any score. See [results](RESULTS.md).

## Provenance

Gao et al., *STRIP: A Defence Against Trojan Attacks on Deep Neural Networks*,
ACSAC 2019, [authors' code](https://github.com/garrisongys/STRIP). The local
GBD implementations also credit [Sleeper-Agent filtering defenses](https://github.com/hsouri/Sleeper-Agent/blob/master/forest/filtering_defenses.py).
This rewrite keeps the entropy gap from the local timing variant and the
Gaussian confidence difference from the separate GBD checkpoint evaluator.
The latter is an additional heuristic, distinct from STRIP. The sample sizes,
fixed overlays and aligned evaluation differ from earlier experiments.
The maintainer authorized publication of this standalone adaptation. The cited upstream code repositories did not provide explicit licenses when checked; no upstream license or additional licensing grant is asserted.
