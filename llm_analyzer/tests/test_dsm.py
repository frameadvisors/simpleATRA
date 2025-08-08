import os
from click.testing import CliRunner
from llm_analyzer.src.dsm.generate_dsm import main as dsm_main

def test_dsm_plot_generation():
    runner = CliRunner()
    with runner.isolated_filesystem():
        result = runner.invoke(dsm_main, ["--output", "test_dsm.png"])
        assert result.exit_code == 0
        assert os.path.exists("test_dsm.png")
