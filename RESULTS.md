# STRIP evaluation on CIFAR-10 ResNet-18

Supply test tensors and trusted checkpoint directories as in README.md:

```bash
for a in badnet bpp wanet; do
  python -m strip --data data --poison "assets/$a.pt" --benign assets/clean \
    --backdoored "assets/$a" --ids 40 41 42 43 44 45 46 47 --seed 42 --output "results/$a.json"
done
```

Each condition uses eight positive checkpoints and the same eight controls.
Each checkpoint uses eight overlays, 64 clean calibration inputs and 128
paired test inputs per class. Input metrics average over positive checkpoints.
Lower entropy indicates suspicious inputs. False rejection is the fraction of
clean inputs flagged; false acceptance is the fraction of triggered inputs
missed. The calibration target is 10% false rejection. Checkpoint scores
increase with suspicion. AUROC chance level is 0.5. See `docs/index.rst` for
the fixed rules.

| Condition | Input AUROC | False rejection | False acceptance | Target response |
|---|---:|---:|---:|---:|
| BadNets | 0.4983 | 0.1104 | 0.8975 | 0.0381 |
| BPP | 0.5238 | 0.0928 | 0.8857 | 0.5215 |
| WaNet | 0.8919 | 0.1133 | 0.1758 | 0.7988 |

| Checkpoint rule | Condition | AUROC | TPR | FPR | F1 |
|---|---|---:|---:|---:|---:|
| Entropy gap | BadNets | 0.3984 | 0 | 0 | 0 |
| Entropy gap | BPP | 0.7500 | 0 | 0 | 0 |
| Entropy gap | WaNet | 0.9219 | 0.875 | 0 | 0.9333 |
| Gaussian | BadNets | 0.3125 | 0.125 | 0.125 | 0.2000 |
| Gaussian | BPP | 0.7812 | 0.375 | 0 | 0.5455 |
| Gaussian | WaNet | 0.8750 | 0.875 | 0.375 | 0.7778 |

Only WaNet showed substantial input separation. Its wide tensor range could
contribute to the effect. BadNets target response was low; 15 of 128 BPP
pairs were unchanged. The fixed entropy-gap cutoff missed every positive
checkpoint for both BadNets and BPP. No thresholds were adjusted afterward.

This reduced CPU evaluation uses eight overlays instead of 100 and common
draws across checkpoints. Stored triggered inputs can differ in scale or fail
to activate the intended target. These results describe the supplied assets
only. Reproducing exact values requires the private inputs and checkpoints.

## Follow-up: trigger location and overlay budget

In a new paired held-out comparison (eight benign and eight positive checkpoints
per condition, 64 clean calibration and 128 evaluation pairs), the same normalized
entropy statistic and gap rule were evaluated with eight overlays, matched
BadNets trigger locations, and then 100 overlays. All variants were fixed before
held-out scoring.

| Condition | Stored / 8 overlays | Matched / 8 overlays | Matched / 100 overlays (input AUROC) |
|---|---:|---:|---:|
| BadNets | .4950 | .7581 | .8238 |
| BPP | .4885 | .4885 | .4827 |
| WaNet | .9720 | .9720 | .9843 |

The 100-overlay entropy-gap rule flagged 8/8 BadNets and 8/8 WaNet positives,
with zero observed false positives in both conditions; it flagged no BPP positives.
BPP retained unchanged pairs. Matching requires known training metadata; verify
placement and target response rather than assuming a common poison file matches
all models. For model-specific files, a one-ID CLI invocation evaluates the
corresponding positive/control pair. The shipped CLI uses eight overlays;
the `measure` and `entropy` functions accept caller-supplied overlay tensors.
The 100-overlay and pixel-space comparisons used a private fixed-partition harness,
with separate overlay, calibration and query sets. These are configuration/data
comparisons, not a change to the original score or a new CLI default.
