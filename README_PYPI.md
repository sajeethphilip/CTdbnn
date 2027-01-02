# ctdbnn: CT-DBNN and adaptive CT-DBNN

CT-DBNN (Complex Tensor Difference Boosting Bayesian Neural Network) is a Bayesian classifier built from
pairwise feature likelihoods, with difference boosting of the weights and complex class vectors that make
the pairwise evidence orthogonal. Adaptive CT-DBNN grows the training set from the data itself: each round
adds the objects the current model gets wrong, and the rest are scored leave-one-out.

Author: Ninan Sajeeth Philip (nsp@airis4d.com), AIRIS4D.
Source, tutorials and manual: https://github.com/sajeethphilip/CTdbnn

## Install

```bash
pip install ctdbnn                 # everything: CT-DBNN, the window, monitor, plots, FITS/VOTable/Parquet/Excel tables,
                                   # TOPCAT, SDSS/Gaia/VizieR queries, the tutorials' datasets
pip install "ctdbnn[images]"       # + PyTorch, torchvision and image tools (image features, GPU backend)
```

Or in one step, with an environment of its own, PyTorch in the right build for the machine (CUDA with an
NVIDIA GPU, else the CPU build) and a menu entry: `python3 install_ctdbnn.py`
([install_ctdbnn.py](https://github.com/sajeethphilip/CTdbnn/blob/main/install_ctdbnn.py)).
Without PyTorch, the window installs it the first time a feature needs it.

The window needs Tk, which pip cannot install. It comes with Python on Windows and macOS (python.org
builds). On Linux: `sudo apt install python3-tk` (Debian, Ubuntu) or `sudo dnf install python3-tkinter`
(Fedora).

## In the application menu

```bash
ctdbnn-desktop install        # after pip install ctdbnn: CT-DBNN in the Linux menu, Windows Start menu or macOS Applications
ctdbnn-desktop uninstall
```

The entry opens the window (`ctdbnn-gui`) with the Python environment that ran the install, in the work folder
`~/CT-DBNN` (models, logs and outputs go there; `--workdir` for another). Or let
[install_ctdbnn.py](https://github.com/sajeethphilip/CTdbnn/blob/main/install_ctdbnn.py) do everything: it makes an
environment of its own, installs ctdbnn from PyPI into it and adds the menu entry (`python3 install_ctdbnn.py
--extras all`; run it again to update, `--uninstall` to remove).

## Use

```bash
adaptive-ctdbnn                                    # the window
adaptive-ctdbnn --csv data.csv --target class      # the command line (--help for every option)
ctdbnn-monitor logs/data_20270102-101500.log       # plots of a run, from its log (--window for the Tk window)
survey-workbench                                   # SDSS / Gaia / VizieR queries and cutouts
dbnn-env --check                                   # which packages this Python has, and what is missing
```

In Python:

```python
import adaptive_ctdbnn as A
model = A.AdaptiveCTDBNN("iris", {"file_path": "iris.csv", "target_column": "species"})
model.adaptive_learn()
```

The modules install top-level (<!-- modules:start -->`adaptive_ctdbnn`, `ct_dbnn`, `ct_dbnn_torch`, `convex_dbnn`, `ctdbnn_monitor`, `ctdbnn_topcat`, `ctdbnn_visuals`, `dbnn_browser`, `dbnn_env`, `dbnn_models`, `image_features`, `prediction_mosaic`, `candidate_selection`, `survey_query`, `survey_workbench`, `ctdbnn_desktop`, `ctdbnn_resources`, `run_adbnn`, `abraham_repro`, `theory_tools`, `tutorial_tools`<!-- modules:end -->), so code and notebooks written for the cloned GitHub folder
work unchanged.

Every run writes `logs/<data>_<date-time>.log` with per-epoch and per-round statistics (accuracy by class,
objects in training and remaining, orthogonality, memory, machine). A saved model keeps its label codes and,
optionally, its training and test objects, so a run can be rebuilt without the adaptive rounds
(`--from-split`).

## Licence

MIT
