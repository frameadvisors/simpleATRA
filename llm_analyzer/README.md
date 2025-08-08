# LLM Analyzer

This project is a unified tool for analyzing and visualizing LLM data. It combines several sub-projects into a single, runnable Python application with a command-line interface.

## Installation

To install the dependencies, use poetry:

```bash
poetry install
```

## Usage

The main entry point is `main.py`. You can use it to run the different components of the project.

### Leaderboard

To run the Gradio leaderboard app:

```bash
python main.py leaderboard
```

### OPM Graph

To generate the OPM graph:

```bash
python main.py opm [INPUT_FILE] [--output OUTPUT_FILE]
```
The default input file is `data/llm_model.txt` and the default output is `llm_opm.gv`.

### DSM Plot

To generate the DSM plot:

```bash
python main.py dsm [--output OUTPUT_FILE]
```
The default output is `dsm_figure.png`.

### Vector Diagram

To generate the vector diagram:

```bash
python main.py vector [INPUT_FILE] [--output OUTPUT_FILE]
```
The default input file is `data/llms.xlsx` and the default output is `vector_figure.png`.
