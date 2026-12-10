# Conformal Cyberattack Localization under Voltage Measurement Errors

Code for the final report "Conformal Cyberattack Localization for Electric Vehicle Charging Networks under Voltage Measurement Errors" by Team 8 (Nanhong Liu and Andrew Ma), MECH 6V95 Trustworthy AI, UT Dallas, Fall 2026.

A graph convolutional network (GCN) locates cyberattacks on electric vehicle charging stations (EVCSs) from bus voltages. Split conformal prediction turns its scores into a set of EVCSs to inspect, which holds every attacked EVCS with probability at least 1 − α. We test how large a voltage error this guarantee can tolerate on the IEEE 34-bus and 123-bus feeders of PowerBench.

<p align="center"><img src="figures/fig_overview.png" width="900" alt="Overview of the study"></p>
<p align="center"><em>The conformal set holds the EVCSs whose score is above a threshold τ set on clean calibration graphs. A worst-case error can push an attacked EVCS out of the set, while the bounds of interval bound propagation (IBP) or CROWN give a robust set.</em></p>

<p align="center"><img src="figures/fig_levels.png" width="520" alt="Coverage and false-alarm rate against the error level"></p>
<p align="center"><em>Random noise keeps the coverage at its target down to meter accuracy. A worst-case error found by projected gradient descent (PGD) at 40 dB, about 50 times smaller than meter accuracy, cuts it to 0.71 and 0.54. IBP and CROWN certify the coverage only for far smaller errors.</em></p>

<p align="center"><img src="figures/fig_map.png" width="900" alt="Coverage under a worst-case error on one bus"></p>
<p align="center"><em>A worst-case error at about meter accuracy on any single bus breaks the guarantee, and the substation and its neighbors do the most damage.</em></p>

## Setup

1. Create two conda environments with `requirements.txt` (Python 3.10, every script except `crown_eval.py`) and `requirements_lirpa.txt` (Python 3.11, `crown_eval.py`). auto_LiRPA gets its own environment because installing it can change the PyTorch version.
2. Clone [GU_EV_localization](https://github.com/lnhfrank/GU_EV_localization), which provides the data loading and the GNN models, and set `source_root` in `config/robust.yaml` to the clone. Download the PowerBench EVCS data from [Zenodo](https://zenodo.org/records/15401290) as its README describes.
3. Train the voltage-only models in the clone. They are the `Retrain` models of scenario S3 on the 34-bus feeder and S5 on the 123-bus feeder, clean-trained with seeds 42 to 51 (one command per seed) and noise-trained at 10 dB with seeds 42 to 46:

   ```bash
   python scripts/train.py --bus 34bus --backbone GCN --seed 42 --scenario S3 --readout station --arms Retrain \
       --data-cache results/2026-10-01_E3/data_cache --cache-dir results/2026-10-01_E3/cache_34bus_e3000 \
       --out-dir results/2026-10-01_E3/main_34bus
   python scripts/train.py --bus 34bus --backbone GCN --seeds 42 43 44 45 46 --scenario S3 --readout station \
       --voltage-noise-db 10 --arms Retrain --data-cache results/2026-10-01_E3/data_cache \
       --cache-dir results/2026-10-06_E9/cache_34bus_snr10 --out-dir results/2026-10-06_E9/34bus_snr10
   ```

   For the 123-bus feeder, use `--bus 123bus --scenario S5` and folders named with `123bus`.

## Run

```bash
PY=/path/to/main/python LP=/path/to/lirpa/python GPU=0 bash run_all.sh
```

`run_all.sh` runs the scripts in `scripts/` in six steps. They take about 5 h on one RTX 4090, mostly for CROWN with the error on one bus at a time.

1. `robust_eval.py`: logits under random noise and PGD, and IBP bounds
2. `export_dense.py`, `crown_eval.py`: CROWN bounds on the 34-bus feeder
3. `timing.py`: run times
4. `robust_analysis.py`: conformal metrics over 100 random cuts into calibration and test graphs
5. `conformal_extra.py`: other inspection rules, attack types, calibration size
6. `make_tables.py`, `plot_robust.py`, `plot_power.py`, `plot_extra.py`: tables and figures of the report

Paths in `config/robust.yaml` are relative to the repository root. Results go to `results/robust`, and the tables and figures to `report_dir`.

## References

- M. J. Uddin, R. A. Jacob, D. R. Olojede, N. Liu, B. Coskunuzer, and J. Zhang. "PowerBench: A Benchmark Suite for Monitoring and Security in Distribution Systems." *Journal of Data-centric Machine Learning Research*, 2026. Dataset: [10.5281/zenodo.15401290](https://zenodo.org/records/15401290)
- K. Xu et al. "Automatic Perturbation Analysis for Scalable Certified Robustness and Beyond." *NeurIPS 2020*. Code: [auto_LiRPA](https://github.com/Verified-Intelligence/auto_LiRPA)
