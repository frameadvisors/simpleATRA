import click
import os
import sys

# Add the src directory to the Python path
sys.path.append(os.path.join(os.path.dirname(__file__), 'src'))

@click.group()
def cli():
    """A unified tool for analyzing and visualizing LLM data."""
    pass

@cli.command()
def leaderboard():
    """Runs the Gradio leaderboard app."""
    from leaderboard.__main__ import main as leaderboard_main
    leaderboard_main()

@cli.command()
@click.argument('input_file', type=click.Path(exists=True), default='data/llm_model.txt')
@click.option('--output', default='llm_opm.gv', help='Output file name.')
def opm(input_file, output):
    """Generates the OPM graph."""
    from opm.generate_opm import main as opm_main
    opm_main([input_file, '--output', output], standalone_mode=False)

@cli.command()
@click.option('--output', default='dsm_figure.png', help='Output file name.')
def dsm(output):
    """Generates the DSM plot."""
    from dsm.generate_dsm import main as dsm_main
    dsm_main(['--output', output], standalone_mode=False)

@cli.command()
@click.argument('input_file', type=click.Path(exists=True), default='data/llms.xlsx')
@click.option('--output', default='vector_figure.png', help='Output file name.')
def vector(input_file, output):
    """Generates the vector diagram."""
    from vector_diagram.generate_vector_diagram import main as vector_main
    vector_main([input_file, '--output', output], standalone_mode=False)

if __name__ == '__main__':
    cli()
