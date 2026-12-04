# Pins

- L0: Python 3 and numpy (`scripts/metrics.py` and `scripts/ws116_analyze.py` vendored from the research repository).
- L1 (`scripts/remote.sh`): Python 3.12, `lerobot[pi,dataset]==0.7.0`, `transformers==5.22.2`, torch from the lerobot pin.
- Checkpoints `fysical/so101ball_{act,smolvla,diffusion,diffusion_trimmed,pi05expert}_S*_seed*` at the `model_sha` of each row of `data/err_*.csv`; dataset at `dataset_sha`, `caef9392bdcdc71df61c880838d2feb94439015f` for all 76 rows.
- Paper success rates: arXiv 2610.37170 Table 6 (`data/paper_success.csv`).
