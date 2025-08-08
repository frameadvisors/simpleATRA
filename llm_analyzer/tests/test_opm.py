import os
from click.testing import CliRunner
from llm_analyzer.src.opm.generate_opm import main as opm_main

def test_opm_graph_generation():
    runner = CliRunner()
    with runner.isolated_filesystem():
        # Create a dummy input file
        with open("test_input.txt", "w") as f:
            f.write("e1\to\tv\tr\te2\to\tv\n")

        result = runner.invoke(opm_main, ["test_input.txt", "--output", "test_opm.gv"])
        assert result.exit_code == 0
        assert os.path.exists("test_opm.gv.pdf")
