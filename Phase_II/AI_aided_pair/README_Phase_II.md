# Hourly TiRex-2 pipeline

## Requirements

- Python 3.11+
- `pandas`, `numpy`, `pyarrow`
- The TiRex-2 model environment (`tirex2`, `flashrnn`, PyTorch)
- For GPU runs: a CUDA-capable NVIDIA GPU and a working CUDA toolchain (`nvcc`, `ninja`, MSVC)

Install the article-only dependencies with:

```powershell
python -m pip install -r requirements-article.txt
```

Install the full pipeline dependencies with (the TiRex-2 runtime itself must come from its model environment):

```powershell
python -m pip install -r requirements-pipeline.txt
```

## Run the full pipeline (GPU core)

```powershell
$env:TORCHDYNAMO_DISABLE = "1"
python phase2_core_pipeline.py --device cuda
python phase2_deep_analysis.py --stage all
python phase1_visuals.py
python build_article.py
```

The core forecast stage runs on the GPU and regenerates all upstream forecasts and measurements from `capital_hourly.csv`. The measurement/deep-analysis stage runs on CPU by default; its IML stage accepts `--device cuda`. The core stage does not reuse cached results.

If CUDA is unavailable or the flashrnn CUDA toolchain cannot compile, use the same command sequence with `--device cpu`:

```powershell
python phase2_core_pipeline.py --device cpu
python phase2_deep_analysis.py --stage all
python phase1_visuals.py
python build_article.py
```

## Rebuild only the article

If the measurements already exist:

```powershell
python build_article.py
```

## Output

Open the generated HTML article in a browser. The page is self-contained: no server, CDN, analytics, or external data requests are required.

## Notes

- CPU runs are deterministic for a fixed environment and seed; GPU fast mode is not bitwise deterministic.
- GPU is used for the core forecast stage. The deep-analysis stages default to CPU; the IML stage can use `--device cuda`. The CPU core path is slower but portable.
- The article rebuild requires the generated measurements and profiles; run `python phase1_visuals.py` once if they are missing.
- The article/code does not include visualizations analyzing the rain covariate in isolation, as preliminary tests showed it had a negligible effect on the predictions.
