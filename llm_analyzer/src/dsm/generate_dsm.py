import numpy as np
import matplotlib.pyplot as plt
import matplotlib.patches as patches
import click

def generate_dependency_matrix(dependencies, item_order, highlight_ranges=None, output_file=None):
    item_indices = {item: i for i, item in enumerate(item_order)}
    num_items = len(item_order)
    matrix = np.zeros((num_items, num_items))

    for item, dependency in dependencies:
        if item not in item_indices:
            continue
        item_index = item_indices[item]
        dependency_indices = [item_indices[dep] for dep in dependency if dep in item_indices]
        matrix[item_index, dependency_indices] = 1
        matrix[dependency_indices, item_index] = 1

    fig, ax = plt.subplots()
    ax.imshow(matrix, cmap='Blues', interpolation='nearest')
    ax.set_xticks(np.arange(num_items))
    ax.set_yticks(np.arange(num_items))
    ax.set_xticklabels(item_order, rotation=90)
    ax.set_yticklabels(item_order)
    ax.xaxis.tick_top()
    plt.title('Dependency Matrix')

    if highlight_ranges:
        for highlight_range in highlight_ranges:
            rect = patches.Rectangle(
                (highlight_range[0] - 0.5, highlight_range[1] - 0.5),
                highlight_range[2], highlight_range[3],
                linewidth=2, edgecolor='red', facecolor='none'
            )
            ax.add_patch(rect)
            center_x = highlight_range[0] + highlight_range[2] / 2
            center_y = highlight_range[1] + highlight_range[3] / 2
            label_text = f'{highlight_range[4]}'
            ax.text(ax.get_xlim()[1] + 0.5, center_y - 0.5, label_text, ha='left', va='center', color='red')

    if output_file:
        plt.savefig(output_file)
        print(f"DSM plot saved to {output_file}")
    else:
        plt.show()

@click.command()
@click.option('--output', default='dsm_figure.png', help='Output file name.')
def main(output):
    """Generates a dependency matrix plot."""
    dependency_data = [
        ("1LLM", ["2ARCH", "2TDAT", "2INF", "2API", "2DEP"]),
        ("2ARCH", ["3TA", "3ATT", "3DLF", "3PARA"]),
        ("2TDAT", ["3CORP", "3PPT", "3DAT", "3FTS"]),
        ("2INF", ["3GTA", "3CCS", "3DCS"]),
        ("2API", ["3LMA", "3AM", "3RLQ"]),
        ("2DEP", ["3CON", "3ORCH", "3SER", "3MON"]),
        ("3TA", ["3ATT", "3PARA", "3DLF", "3CCS", "3GTA"]),
        ("3ATT", ["3PARA", "3DLF", "3CCS", "3GTA"]),
        ("3DLF", ["3TA", "3ATT", "3PARA", "3CCS", "3GTA"]),
        ("3PARA", ["3CORP", "3DAT", "3FTS", "3DLF", "3CCS", "3GTA"]),
        ("3CORP", ["3PPT", "3DAT", "3FTS", "3PARA", "3DLF", "3CCS", "3GTA"]),
        ("3PPT", ["3CORP", "3DAT", "3FTS", "3CCS", "3GTA"]),
        ("3DAT", ["3CORP", "3PPT", "3FTS", "3PARA", "3DLF", "3CCS", "3GTA"]),
        ("3FTS", ["3PARA", "3CORP", "3DAT", "3DLF", "3CCS", "3GTA"]),
        ("3GTA", ["3CCS", "3DCS", "3TA", "3ATT", "3DLF", "3PARA"]),
        ("3CCS", ["3GTA", "3DCS", "3AM", "3RLQ", "3CON", "3ORCH", "3SER", "3MON", "3ATT", "3DLF", "3PARA", "3TA"]),
        ("3DCS", ["3GTA", "3CCS"]),
        ("3LMA", ["3AM"]),
        ("3AM", ["3CCS", "3LMA"]),
        ("3RLQ", ["3CCS", "3AM"]),
        ("3CON", ["3ORCH", "3CCS", "3SER"]),
        ("3ORCH", ["3CCS", "3CON"]),
        ("3SER", ["3CCS", "3CON", "3DCS"]),
        ("3MON", ["3CCS", "3DCS"]),
        ("3RLQ", ["3CCS", "3AM"]),
        ("3SER", ["3AM", "3CON"]),
        ("3CON", ["3CCS", "3ORCH"]),
        ("3FTS", ["3DLF", "3TA"]),
        ("3SER", ["3CCS", "3CON", "3CCS"]),
    ]
    item_order = ["1LLM",
                  "2ARCH", "3TA", "3ATT", "3DLF", "3PARA",
                  "2TDAT", "3CORP", "3PPT", "3DAT", "3FTS",
                  "2INF", "3GTA", "3CCS", "3DCS",
                  "2API", "3LMA", "3AM", "3RLQ",
                  "2DEP", "3CON", "3ORCH", "3SER", "3MON",
                  ]
    highlight_ranges = [(1, 1, 5, 5, "Language Model Architecture"),
                        (6, 6, 5, 5, "Training Data"),
                        (11, 11, 4, 4, "Hardware/Infrastructure"),
                        (15, 15, 4, 4, "APIs"),
                        (19, 19, 5, 5, "Deployment Environment")]

    generate_dependency_matrix(dependency_data, item_order, highlight_ranges, output)

if __name__ == '__main__':
    main()
