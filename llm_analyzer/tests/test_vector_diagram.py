import os
import pandas as pd
from click.testing import CliRunner
from llm_analyzer.src.vector_diagram.generate_vector_diagram import main as vector_main

def test_vector_diagram_generation():
    runner = CliRunner()
    with runner.isolated_filesystem():
        # Create a dummy excel file
        data = {
            'model': ['claude-instant-1', 'claude-2'],
            'company/provider': ['anthropic', 'anthropic'],
            'cost per token (USD)': [0.00000357, 0.000016],
            'Arena Elo rating A': [1106, 1125]
        }
        df = pd.DataFrame(data)
        df.to_excel("test_llms.xlsx", index=False)

        result = runner.invoke(vector_main, ["test_llms.xlsx", "--output", "test_vector.png"])
        assert result.exit_code == 0
        assert os.path.exists("test_vector.png")
