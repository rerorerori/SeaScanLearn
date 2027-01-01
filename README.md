# SeaScanLearn

Learning seabed classes from sidescan sonar: training on simulated records from
[SeaScanSim](https://github.com/rerorerori/SeaScanSim), testing on real ones.

**Early development.** So far the repository holds only the checks that every experiment has to pass. There are no networks, weights,
data or results in it yet.

## What is here

| Module | Does |
|---|---|
| `splits` | keeps training and test ground a promised distance apart; draws an exact number of labels spread over spatial blocks |
| `pairs` | picks pairs of views for self-supervised learning and proves that the drawn pairs follow the requested rule |
| `labels` | maps raw habitat codes to training classes; a code without a rule is an error |
| `masks` | averages that ignore empty pixels |
| `metrics` | macro-F1, AUROC, average precision, log loss, with ties handled and undefined scores left undefined |
| `record` | experiment record with file checksums; a cache refuses to serve another experiment |

Every check raises an error instead of printing a warning.

```bash
pip install -e ".[test]"
pytest
```

## Planned

1. Segmentation network and training on data from SeaScanSim, as a dependency, without copied code
2. Evaluation on real recordings by area, with intervals from spatial blocks
3. Few real labels, uncertainty and ensembles
4. Experiment folders, each with its plan, its result and how strong the evidence is: confirmed, exploratory or not shown

Recordings are not redistributed here. Scripts will fetch public data from their source.

## License

MIT, see [LICENSE](LICENSE).
