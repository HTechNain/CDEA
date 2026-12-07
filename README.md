# CDEA: Consistency Distance and Error Attribution for chest X-ray reports

Code for detecting **and classifying** report–image mismatches in chest X-ray
reports. Instead of a single correct/incorrect label, the model flags four
error types: **laterality**, **severity**, **fabrication**, and **missing** findings.

## Files

| File | What it does |
|---|---|
| `data_generation/` | `synthesizer.py` (entry point) builds the synthetic error dataset from MIMIC-CXR reports and CheXpert labels (one controlled error per report, patient-level split); `lexicon.py`, `report_text.py`, `errors.py`, `io_utils.py` hold the regex lexicon, report parsing, the four error generators and data loading |
| `cdea/` | Model code. `main.py` trains and evaluates all modes (`text`, `image_text`, `full`, `xattn`, `cdeav`); `cdeav.py` is CDEA-V, the proposed sentence-level verifier; `model.py`, `data.py`, `engine.py`, `metrics.py`, `config.py` hold the baseline model, data loading, training loop, metrics and defaults; `cdeav_text.py` has sentence/twin utilities (`python cdeav_text.py` runs a self-check) |

## Data access

The dataset is derived from **MIMIC-CXR**, which requires PhysioNet credentialed
access. It is **not** included in this repository. To rebuild it:

1. Get access to [MIMIC-CXR-JPG](https://physionet.org/content/mimic-cxr-jpg/) and the MIMIC-CXR reports.
2. Run a local LLM with [Ollama](https://ollama.com) (`ollama pull mistral`). This is only needed for LLM-written fabrication; the default is real donor sentences.
3. Build the dataset:

```bash
python data_generation/synthesizer.py --reports <mimic_reports_dir> \
    --chexpert mimic-cxr-2.0.0-chexpert.csv \
    --images <images_dir> --metadata mimic-cxr-2.0.0-metadata.csv \
    --out data/cdea_v4
```

## Training

```bash
pip install -r requirements.txt
python cdea/main.py --mode text --run_name text_only --data_dir data/cdea_v4 ...
python cdea/main.py --mode cdeav --bias_ckpt runs/text_only/best.pt --data_dir data/cdea_v4 ...
python cdea/main.py --mode cdeav --smoke ...        # quick end-to-end check
```

Pass `--data_dir`, `--chexpert`, `--images_dir`, `--metadata` and `--out_dir`
for your machine; the defaults in `main.py` are the author's paths.

## Citation

```bibtex
@misc{saeed2026cdea,
  title  = {TODO: paper title},
  author = {Saeed, Hussnain and TODO},
  year   = {2026},
  note   = {TODO: venue}
}
```

## License

Code: MIT (TODO: confirm). The data stays under the PhysioNet Credentialed Health Data Use Agreement.
