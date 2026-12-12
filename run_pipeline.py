"""Run the whole data pipeline with one command:

    python run_pipeline.py            # notebooks 02 -> 03 -> 04
    python run_pipeline.py 04         # only notebook 04 (e.g. after a change there)

Each notebook is executed and saved with its outputs, so you can open it afterwards in
VS Code and read every result. Stops at the first error and tells you which cell failed.
"""
import importlib.util
import sys
import time

NOTEBOOKS = {
    "02": "2_preprocessing/02_build_requirements.ipynb",   # job postings  -> data/processed/requirements.csv
    "03": "2_preprocessing/03_build_cv_sentences.ipynb",   # resumes       -> data/processed/cv_sentences.csv
    "04": "3_pairs_and_labeling/04_candidate_pairs.ipynb",      # pairs to label -> labeling/blind_*.xlsx, assisted_*.xlsx
}
NEEDED = {"nbclient": "nbclient", "nbformat": "nbformat", "ipykernel": "ipykernel",
          "pandas": "pandas", "bs4": "beautifulsoup4", "sklearn": "scikit-learn",
          "sentence_transformers": "sentence-transformers", "openpyxl": "openpyxl"}


def check_packages():
    missing = [pip for mod, pip in NEEDED.items() if importlib.util.find_spec(mod) is None]
    if missing:
        print("Missing packages. Run this first, then run this script again:\n")
        print("    pip install " + " ".join(missing) + "\n")
        sys.exit(1)


def run(path):
    import nbformat
    from nbclient import NotebookClient
    from nbclient.exceptions import CellExecutionError

    print(f"\n=== {path} ===")
    start = time.time()
    nb = nbformat.read(path, as_version=4)
    try:
        NotebookClient(nb, timeout=3600, kernel_name="python3", resources={"metadata": {"path": "."}}).execute()
    except CellExecutionError as e:
        nbformat.write(nb, path)          # keep outputs so the failing cell is visible
        print(f"FAILED in {path}. Open it in VS Code and look at the red cell.\n{str(e)[-800:]}")
        sys.exit(1)
    nbformat.write(nb, path)
    # print the last lines each notebook printed, as a short summary
    for cell in nb.cells:
        for out in cell.get("outputs", []):
            text = out.get("text", "")
            if text and any(k in text for k in ("saved", "unique", "pairs", "pilot", "sentences from")):
                print("  " + text.strip().splitlines()[-1][:150])
    print(f"done in {time.time() - start:.0f} s")


if __name__ == "__main__":
    check_packages()
    chosen = sys.argv[1:] or list(NOTEBOOKS)
    for key in chosen:
        run(NOTEBOOKS[key])
    print("\nAll done. Next: each of you labels your blind_*.xlsx alone (no AI), then the assisted_*.xlsx sheets.")
