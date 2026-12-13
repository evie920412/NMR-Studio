# NMR Studio — V34

An educational application developed for CHE 534 for processing 1D Bruker NMR data, comparing experimental signals with ChemDraw predictions, and exporting PDF analysis reports.

## Getting started

Python 3.12 or 3.13 is recommended for local use.

```sh
python -m pip install -r requirements.txt
python -m streamlit run app.py
```

For Streamlit Community Cloud, select `app.py` as the main file and Python 3.12 if available.

## Workflow

1. Upload a Bruker experiment folder or ZIP containing `fid` and `acqus`, or select the synthetic Demo.
2. Process the spectrum using phase correction, referencing, peak picking and integration.
3. Review product signals and optionally import ChemDraw prediction text or PDF for comparison.
4. Export the PDF analysis report.

## Limitations

Only supported 1D Bruker acquisitions are intended for experimental import. JEOL and 2D data are not supported. Check phase, referencing and signal assignments against known references. Prediction agreement is not proof of molecular identity. This is an educational tool, not a validated quantitative analytical instrument.
