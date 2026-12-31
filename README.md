# SRN and human sequence learning

Do people learn sequences the way a simple recurrent network (SRN) does? This project trains an
Elman SRN on the same trials that participants saw, and compares it with their reaction times.

**[Read the notebook online](https://mbontrid.github.io/SRN-statistical-learning-experimentation/)**:
all results, nothing to install. To change the settings, open the
[interactive version](https://mbontrid.github.io/SRN-statistical-learning-experimentation/interactive/),
which runs entirely in your browser and takes a minute or two to get ready.

Related paper: [Chunking or not chunking? How do we find words in artificial language learning?](https://psycnet.apa.org/record/2013-13580-007)

```mermaid
flowchart TB
input --w--> hidden
context --w--> hidden
hidden --w--> output
hidden --copy--> context
```

## Run it locally

Install [uv](https://docs.astral.sh/uv/getting-started/installation/), then from the project folder:

```bash
uv sync
uv run marimo edit notebooks/srn_human_comparison.py
```

| Command | What it does |
|---|---|
| `uv run marimo edit notebooks/srn_human_comparison.py` | Open the notebook to read or edit it |
| `uv run marimo run notebooks/srn_human_comparison.py` | Open it as a read-only app |
| `uv run pytest` | Check the data and the network |
| `uv run srn-data` | Rebuild the CSV files after changing the Excel files |
| `uv add <package>` | Add a dependency (see the note below) |

If the notebook itself needs a new package, also add it to the `# /// script` block at the top of
the notebook. The online version reads its packages from there.

## Folders

```
data/input/         the lab's original Excel files
src/srn/data.py     turns them into tidy CSV files
notebooks/          the notebook, with the network and the full analysis
notebooks/public/   the CSV files it reads (generated, do not edit by hand)
tests/              checks on the data and the network
archive/            earlier Jupyter notebooks and code, kept for reference; no longer maintained
```

The network is written in plain NumPy with its gradients spelled out, so that anyone can follow
exactly what it does.

## Publish

Every push to `main` runs the tests and publishes the notebook to GitHub Pages, using
[deploy.yml](.github/workflows/deploy.yml). This needs one setting, once: in the GitHub repository,
**Settings → Pages → Source** must be **GitHub Actions**.

To preview the site before pushing:

```bash
SRN_SAVE_RESULTS=1 uv run marimo export html notebooks/srn_human_comparison.py -o _site/index.html --force
uv run marimo export html-wasm notebooks/srn_human_comparison.py -o _site/interactive --mode run
uv run python -m http.server --directory _site
```

The first command also saves the results of the slowest section, which the interactive version loads
instead of recomputing. Run it first.

Then open <http://localhost:8000>. Opening `index.html` directly does not work.

## Authors

Arnaud Destrebecqz, Leonardo Pinto Arata, Anthony Cnudde, Milan Bontridder
