# Conformal Cyberattack Localization under Voltage Measurement Errors

Code for the final report "Conformal Cyberattack Localization for Electric Vehicle Charging Networks under Voltage Measurement Errors" (Team 8: Nanhong Liu and Andrew Ma, MECH 6V95 Trustworthy AI, UT Dallas, Fall 2026).

A graph convolutional network (GCN) locates cyberattacks on electric vehicle charging stations (EVCSs) from the bus voltages of a distribution feeder. Split conformal prediction turns its scores into a set of EVCSs to inspect, which contains all attacked EVCSs with probability at least 1 − α. The code tests how large a voltage error this guarantee can tolerate on the IEEE 34-bus and 123-bus feeders of PowerBench. It compares random noise, a worst-case error found by projected gradient descent (PGD), and the errors that interval bound propagation (IBP) and CROWN can certify.

## Requirements

Two conda environments are needed, since installing auto_LiRPA can change the PyTorch version of the environment.

| Environment | Used by | Setup |
|---|---|---|
| main | every script except `crown_eval.py` | Python 3.10, CUDA 12.1, see `requirements.txt` |
| lirpa | `crown_eval.py` | Python 3.11, CUDA 12.1, see `requirements_lirpa.txt` |

The figures use Times New Roman, so the font must be installed for Matplotlib. Our runs used one RTX 4090 with 24 GB of memory.

## Inputs

The code imports the data loading and the GNN models of the localization code [GU_EV_localization](https://github.com/lnhfrank/GU_EV_localization) read-only, and reads its data cache and trained models.

1. Clone GU_EV_localization and set `source_root` in `config/robust.yaml` to the clone.
2. Download the EVCS cyberattack data of PowerBench from [Zenodo](https://zenodo.org/records/15401290) as described in the GU_EV_localization README. `extra.attack_figures.data` in the config points to the 34-bus file, which `plot_extra.py` reads.
3. Train the voltage-only models with `scripts/train.py` of GU_EV_localization. They are the `Retrain` models with the charging power of every EVCS withdrawn, which is scenario S3 on the 34-bus feeder and S5 on the 123-bus feeder. The clean-trained models use seeds 42 to 51, and the noise-trained models, trained on voltages with white noise at 10 dB, use seeds 42 to 46. In the GU_EV_localization folder:

   ```bash
   # clean-trained, one command per seed
   python scripts/train.py --bus 34bus --backbone GCN --seed 42 --scenario S3 --readout station --arms Retrain \
       --data-cache results/2026-10-01_E3/data_cache --out-dir results/2026-10-01_E3/main_34bus \
       --cache-dir results/2026-10-01_E3/cache_34bus_e3000
   # noise-trained
   python scripts/train.py --bus 34bus --backbone GCN --seeds 42 43 44 45 46 --scenario S3 --readout station \
       --voltage-noise-db 10 --arms Retrain --data-cache results/2026-10-01_E3/data_cache \
       --out-dir results/2026-10-06_E9/34bus_snr10 --cache-dir results/2026-10-06_E9/cache_34bus_snr10
   ```

   For the 123-bus feeder, use `--bus 123bus --scenario S5` and the folders named with `123bus`. `--data-cache` stores the loaded data, and `feeders.<bus>.data` in the config must name the cache file it writes.
4. `data/ieee123_bus_xy.csv` holds the bus positions of `BusCoords.dat` of the OpenDSS IEEE 123-bus test case. `plot_robust.py` uses them to lay out the 123-bus map.

## Configuration

All settings are in `config/robust.yaml`. Relative paths start at this folder.

| Key | Meaning |
|---|---|
| `source_root` | clone of GU_EV_localization |
| `feeders`, `arms` | data cache and model folders, relative to `source_root`, and the seeds |
| `error`, `pgd`, `single_bus` | error levels in dB, PGD settings, single-bus study |
| `conformal` | α values, number of random calibration and test cuts, seed of the cuts |
| `extra` | inspection rules, attack types and calibration sizes of `conformal_extra.py`, data of `plot_extra.py` |
| `out_dir` | score arrays and metrics, `results/robust` by default |
| `report_dir` | where `figures/` and `tables/` are written; `../Final_Report` is the report folder of our project, so set your own |
| `paper_dir` | optional second copy of the figures and tables in `paper_figures` and `paper_tables`, skipped if the folder does not exist |

## Reproducing the report

`run_all.sh` runs every step in order:

```bash
PY=/path/to/main/python LP=/path/to/lirpa/python GPU=0 bash run_all.sh
```

| Step | Script | Environment | Output | Run time on one RTX 4090 |
|---|---|---|---|---|
| 1 | `robust_eval.py` | main | `<bus>_<backbone>_<arm>_<seed>.npz` with the logits of the clean test graphs, under random noise and under the two PGD errors, and the IBP bounds, at 13 error levels; with `--single` the error sits on one bus at a time | about 30 min |
| 2 | `export_dense.py`, `crown_eval.py` | main, lirpa | `dense/*.pt` and `*_crown*.npz` with the CROWN bounds of the 34-bus GCNs | about 3 min per seed with the error on all buses, about 45 min per seed for the single-bus study, about 4 h in all |
| 3 | `timing.py` | main | `timing.csv`, run time of the forward pass, IBP and PGD | under 1 min |
| 4 | `robust_analysis.py` | main | `metrics_main.csv`, `metrics_single.csv`, conformal metrics over 100 random cuts of the test graphs into a calibration half and a test half | about 15 min |
| 5 | `conformal_extra.py` | main | `metrics_rules.csv`, `metrics_types.csv`, `metrics_evcs.csv`, `metrics_calib*.csv`, Tables III and IV | under 1 min |
| 6 | `make_tables.py`, `plot_robust.py`, `plot_power.py`, `plot_extra.py` | main | tables and figures in `report_dir` | under 1 min each |

Steps 1 to 5 write to `out_dir`, and the run times come from the logs of our runs. Steps 4 to 6 read the stored arrays and the data cache, and only `plot_power.py` runs a model again, for Fig. 2. `make_tables.py`, `conformal_extra.py` and `plot_extra.py` also print the numbers quoted in the text of the report.

The report uses the GCN. `robust_eval.py --backbone GIN` runs the same study for GIN, whose models GU_EV_localization trains with `--backbone GIN`.

### Figures and tables

| Report | Script | File |
|---|---|---|
| Fig. 1 | `plot_power.py` | `fig_overview` |
| Fig. 2 | `plot_power.py` | `fig_wave` |
| Figs. 3 and 4 | `plot_extra.py` | `fig_attack_types`, `fig_attack_voltage` |
| Fig. 5 | drawn in TikZ in the report source | |
| Fig. 6 | `plot_extra.py` | `fig_calib` |
| Figs. 7, 8, 9 | `plot_robust.py` | `fig_f1`, `fig_levels`, `fig_sets` |
| Fig. 10 | `plot_robust.py` | `fig_map` |
| Fig. 11 | `plot_power.py` | `fig_spread` |
| Fig. 12 | `plot_robust.py` | `fig_arms` |
| Tables I, II, V | `make_tables.py` | `tab_feeders`, `tab_clean`, `tab_tolerable` |
| Tables III, IV | `conformal_extra.py` | `tab_rules`, `tab_types` |

## Files

| File | Content |
|---|---|
| `dense.py` | dense form of the PyTorch Geometric GCN and GIN, with the same probabilities to within 2e-6, and IBP |
| `robust_eval.py` | logits under random noise and PGD, and IBP bounds, for one feeder, backbone and model type |
| `export_dense.py` | writes the dense model and the test inputs as plain tensors for the lirpa environment |
| `crown_eval.py` | CROWN bounds with auto_LiRPA |
| `robust_analysis.py` | conformal thresholds, coverage, set sizes, false alarms and certified coverage |
| `timing.py` | run time per graph of the forward pass, IBP and PGD |
| `conformal_extra.py` | other inspection rules, coverage by attack type and by EVCS, calibration size |
| `make_tables.py` | LaTeX table bodies of the report |
| `plot_robust.py`, `plot_power.py`, `plot_extra.py` | figures of the report |
| `grid_layout.py` | layouts of the feeder maps |
| `config/robust.yaml` | all settings |
| `data/ieee123_bus_xy.csv` | bus positions of the IEEE 123-bus feeder |
| `run_all.sh` | all steps in order |

## References

- M. J. Uddin, R. A. Jacob, D. R. Olojede, N. Liu, B. Coskunuzer, and J. Zhang. "PowerBench: A Benchmark Suite for Monitoring and Security in Distribution Systems." *Journal of Data-centric Machine Learning Research*, 2026. Dataset: [10.5281/zenodo.15401290](https://zenodo.org/records/15401290)
- K. Xu, Z. Shi, H. Zhang, Y. Wang, K.-W. Chang, M. Huang, B. Kailkhura, X. Lin, and C.-J. Hsieh. "Automatic Perturbation Analysis for Scalable Certified Robustness and Beyond." *NeurIPS 2020*. Code: [auto_LiRPA](https://github.com/Verified-Intelligence/auto_LiRPA)
