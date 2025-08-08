import matplotlib.pyplot as plt
import numpy as np
import pandas as pd
import click

def plot_points_and_arrows(data, arrows, output_file=None):
    colors = {'anthropic': 'tan', 'google': 'royalblue', 'mosaic': 'orangered', 'openai': 'mediumaquamarine'}
    fig, ax = plt.subplots()

    for old, new in arrows:
        if old not in data or new not in data:
            continue
        p1 = (data[old]['cost per token (USD)'], data[old]['Arena Elo rating A'])
        p2 = (data[new]['cost per token (USD)'], data[new]['Arena Elo rating A'])
        color = colors.get(data[old]['company/provider'], 'black')
        arrow = (p2[0] - p1[0], p2[1] - p1[1])
        ax.quiver(*p1, *arrow, color=color, scale=1, scale_units='xy', angles='xy', label=None,
                   width=0.005, headwidth=3, headlength=5)

    ax.spines['left'].set_position('center')
    ax.spines['bottom'].set_position('center')
    ax.spines['right'].set_color('none')
    ax.spines['top'].set_color('none')
    ax.xaxis.set_ticks_position('bottom')
    ax.yaxis.set_ticks_position('left')

    for key, entry in data.items():
        px = entry['cost per token (USD)']
        py = entry['Arena Elo rating A']
        color = colors.get(entry['company/provider'], 'black')
        label = key
        ax.scatter(px, py, color=color, label=entry['company/provider'])
        ax.text(px * 1.2, py, label, color=color, ha='left', va='center', fontsize=8)

    ax.set_xscale('log')
    ax.set_xlabel('cost per token (USD)')
    ax.set_ylabel('Arena Elo rating A', rotation=0, va='top')
    ax.set_ylim(900, 1250)
    ax.yaxis.set_label_coords(0.65, 1.0)
    ax.xaxis.set_label_coords(0.9, 0.55)
    ax.set_title('LLM vector chart', y=1.1)

    handles, labels = fig.gca().get_legend_handles_labels()
    unique_labels = set(labels)
    unique_handles = [handles[labels.index(label)] for label in unique_labels]
    ax.legend(unique_handles, unique_labels, bbox_to_anchor=(0.5, -0.15), loc="upper center", ncol=len(unique_labels))

    if output_file:
        plt.savefig(output_file)
        print(f"Vector diagram saved to {output_file}")
    else:
        plt.show()

@click.command()
@click.argument('input_file', type=click.Path(exists=True))
@click.option('--output', default='vector_figure.png', help='Output file name.')
def main(input_file, output):
    """Generates a vector diagram from an Excel file."""
    df = pd.read_excel(input_file, index_col=0)
    data = df.to_dict('index')

    arrows = [
        ['Claude-1', 'Claude-2'],
        ['Claude-1', 'Claude-instant-1'],
        ['GPT -3.5- turbo 16K', 'GPT -4 8K'],
        ['GPT -4 8K', 'GPT -4 -Turbo'],
        ['Llama-2-70b-chat', 'MPT-30B-chat'],
        ['MPT-30B-chat', 'MPT-7B-Chat'],
    ]

    plot_points_and_arrows(data, arrows, output)

if __name__ == '__main__':
    main()
