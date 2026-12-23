import torch
from collections import Counter

path = "results/04_graph_builder/tables/graph_dataset.pt"

dataset = torch.load(
    path,
    map_location="cpu",
    weights_only=False
)

print("===== LABEL DISTRIBUTION =====")

labels = [int(g.y.item()) for g in dataset]
print(Counter(labels))

print("\n===== FEATURE VALIDATION =====")

for i, g in enumerate(dataset):
    assert g.x.shape == (10, 23), f"Graph {i}: invalid x"
    assert g.edge_index.shape == (2, 24)
    assert g.y.numel() == 1

print("All graphs passed validation!")

print("\n===== FEATURE VALUES =====")
print(dataset[0].x)

print("\n===== LABEL EXAMPLES =====")
for i in range(10):
    print(i, dataset[i].y.item())

    # ===== GRAPH STRUCTURE INSPECTION =====

g = dataset[0]

print("\n===== GRAPH STRUCTURE =====")
print("Graph type:", type(g))
print(g)

print("\n===== GRAPH DETAILS =====")

if hasattr(g, "node_types"):
    # Trường hợp sử dụng HeteroData
    print("Node types:", g.node_types)
    print("Edge types:", g.edge_types)

    for node_type in g.node_types:
        print(f"\nNode type: {node_type}")
        print("Number of nodes:", g[node_type].num_nodes)

        if "x" in g[node_type]:
            print("Feature shape:", g[node_type].x.shape)

    for edge_type in g.edge_types:
        print(f"\nEdge type: {edge_type}")
        print("Edge index shape:",
              g[edge_type].edge_index.shape)

else:
    # Trường hợp sử dụng Data
    print("Number of nodes:", g.num_nodes)
    print("Number of edges:", g.num_edges)

    if g.x is not None:
        print("Node feature shape:", g.x.shape)

    if g.edge_index is not None:
        print("Edge index shape:", g.edge_index.shape)

print("\n===== LABEL =====")
print("Label:", g.y)

# ===== INSPECT GRAPH CONTENT =====

g = dataset[0]

print("\n===== EDGE INDEX =====")
print(g.edge_index)

print("\n===== NODE FEATURES =====")
for i in range(g.num_nodes):
    print(f"Node {i}: {g.x[i].tolist()}")

print("\n===== DATASET SUMMARY =====")
print("Dataset size:", len(dataset))

for i in range(min(5, len(dataset))):
    g = dataset[i]
    print(
        f"Graph {i}: "
        f"Nodes={g.num_nodes}, "
        f"Edges={g.num_edges}, "
        f"Label={g.y.tolist()}"
    )