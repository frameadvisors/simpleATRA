import graphviz
import click

def create_node(graph, node_id, label, node_type, width, height, border_width, shape='box', peripheries=1):
    colors = {'Process': '#0080ff', 'Object': '#00cc66'}
    graph.node(node_id, label=label, style='filled', peripheries=str(peripheries), color=f'{colors[node_type]}', fillcolor='white',
               shape=shape, width=str(width), height=str(height), penwidth=str(border_width))

def create_edge(graph, from_node, to_node, edge_type):
    arrowheads = {'relates to': 'normal', 'part of': 'normal', 'results in': "normal", "requires": 'normal', 'handles': 'normal',
                  'instrument handles': 'odot',
                  'agent handles': 'dot',
                  'consumes': 'empty',
                  }
    graph.edge(from_node, to_node, arrowhead=arrowheads[edge_type])

def add_object(graph, name, label, style, width=1.8, height=0.60, border_width=2.0):
    peripheries = {'physical': 2, 'virtual': 1}
    peripheries_count = peripheries[style]
    create_node(graph, name, label, "Object", width, height, border_width, shape="box", peripheries=peripheries_count)

def add_process(graph, name, label, style, width=1.8, height=0.60, border_width=2.0):
    peripheries = {'physical': 2, 'virtual': 1}
    peripheries_count = peripheries[style]
    create_node(graph, name, label, "Process", width, height, border_width, shape="ellipse", peripheries=peripheries_count)

def extract_input(input_file):
    node_dict = {}
    edge_set = []
    node_counter = 0
    flip_set = {'requires', }
    with open(input_file) as fh:
        for line in fh:
            if line.startswith('#'):
                continue
            entity1, entity1_type, entity1_state, relation, entity2, entity2_type, entity2_state = line.strip().split('\t')
            entity1 = entity1.strip()
            entity2 = entity2.strip()
            relation = relation.strip()
            for (entity, etype, estate) in ((entity1, entity1_type, entity1_state), (entity2, entity2_type, entity2_state)):
                estate = estate.strip()
                etype = etype.strip()
                if entity not in node_dict:
                    node_counter += 1
                    node_dict[entity] = {'short_name': f'A{node_counter}', 'type': None, 'state': None}
                if not node_dict[entity]['type'] and etype != '':
                    node_dict[entity]['type'] = etype
                elif node_dict[entity]['type'] and etype != '' and node_dict[entity]['type'] != etype:
                    print(f'Error: type for {entity} has been described as both "{etype}" and "{node_dict[entity]["type"]}"')
                if not node_dict[entity]['state'] and estate != '':
                    node_dict[entity]['state'] = estate
                elif node_dict[entity]['state'] and estate != '' and node_dict[entity]['state'] != estate:
                    print(f'Error: state for {entity} has been described as both "{estate}" and "{node_dict[entity]["state"]}"')

            entity1_sn = node_dict[entity1]['short_name']
            entity2_sn = node_dict[entity2]['short_name']
            if relation in flip_set:
                edge_set.append([entity2_sn, entity1_sn, relation])
            else:
                edge_set.append([entity1_sn, entity2_sn, relation])
    return node_dict, edge_set

def generate_graph(input_file):
    G = graphviz.Digraph(graph_attr={'fontname': 'Arial', 'splines': 'ortho', 'ratio': 'compress'},
                         node_attr={'fontname': 'Arial'}, edge_attr={'fontname': 'Arial'})
    node_dict, edge_set = extract_input(input_file)
    for node_name, node_info in node_dict.items():
        if node_info['type'] == 'object':
            add_object(G, node_info['short_name'], node_name, node_info['state'])
        elif node_info['type'] == 'process':
            add_process(G, node_info['short_name'], node_name, node_info['state'])
    for edge_info in edge_set:
        create_edge(G, *edge_info)
    return G

@click.command()
@click.argument('input_file', type=click.Path(exists=True))
@click.option('--output', default='llm_opm.gv', help='Output file name.')
def main(input_file, output):
    """Generates a Graphviz graph from a tab-separated file."""
    generated_graph = generate_graph(input_file)
    generated_graph.render(output, view=False)
    print(f"Graph saved to {output}.pdf")

if __name__ == '__main__':
    main()
