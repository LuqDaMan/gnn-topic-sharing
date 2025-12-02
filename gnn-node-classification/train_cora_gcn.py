"""
Graph Neural Network for Multiclass Node Classification on CORA Dataset

This script demonstrates TRANSDUCTIVE learning for node classification using GCN.

Transductive Learning Key Characteristics:
- The entire graph structure (all nodes and edges) is available during training
- Only the node labels are split into train/val/test sets
- During training, we process the entire graph but compute loss only on labeled nodes
"""

import torch
import torch.nn as nn
import torch.nn.functional as F
from torch_geometric.datasets import Planetoid
from torch_geometric.nn import GCNConv
from torch_geometric.utils import to_networkx
import networkx as nx
import matplotlib.pyplot as plt
import os


# ============================================================================
# 1. DATA LOADING & STRUCTURE VERIFICATION (TRANSDUCTIVE SETTING)
# ============================================================================

def load_and_verify_data():
    """
    Load CORA dataset and verify transductive setting properties.

    In transductive learning:
    - We observe ALL nodes and edges during training
    - Only labels are masked (split into train/val/test)
    - The graph structure remains the same across all splits
    """
    print("=" * 70)
    print("LOADING CORA DATASET (Transductive Setting)")
    print("=" * 70)

    # Load CORA dataset
    dataset = Planetoid(root='./data/Cora', name='Cora')
    data = dataset[0]  # Single graph

    print(f"\nDataset: {dataset}")
    print(f"Number of graphs: {len(dataset)}")
    print(f"Number of classes: {dataset.num_classes}")
    print(f"Number of node features: {dataset.num_node_features}")

    # Print graph statistics
    print(f"\n{'Graph Structure (Observed in ALL splits)':-^70}")
    print(f"Number of nodes: {data.num_nodes}")
    print(f"Number of edges: {data.num_edges}")
    print(f"Average node degree: {data.num_edges / data.num_nodes:.2f}")
    print(f"Has isolated nodes: {data.has_isolated_nodes()}")
    print(f"Has self-loops: {data.has_self_loops()}")
    print(f"Is undirected: {data.is_undirected()}")

    # TRANSDUCTIVE SETTING: Show that graph structure is the same for all splits
    print(f"\n{'Label Splits (What differentiates train/val/test)':-^70}")
    print(f"Training nodes: {data.train_mask.sum().item()}")
    print(f"Validation nodes: {data.val_mask.sum().item()}")
    print(f"Test nodes: {data.test_mask.sum().item()}")
    print(f"Total labeled nodes: {data.train_mask.sum() + data.val_mask.sum() + data.test_mask.sum()}")

    # Verify all masks cover all nodes exactly once
    total_labeled = data.train_mask.sum() + data.val_mask.sum() + data.test_mask.sum()
    print(f"\nVerification: All nodes labeled? {total_labeled == data.num_nodes}")

    # NetworkX conversion for structural analysis
    print(f"\n{'NetworkX Integration (Graph Structure Analysis)':-^70}")
    G = to_networkx(data, to_undirected=True)
    print(f"NetworkX graph nodes: {G.number_of_nodes()}")
    print(f"NetworkX graph edges: {G.number_of_edges()}")
    print(f"Is connected: {nx.is_connected(G)}")

    # Show that the same graph is used for train/val/test
    print(f"\n{'TRANSDUCTIVE SETTING CONFIRMATION':-^70}")
    print("✓ Same graph structure (nodes + edges) used in train/val/test")
    print("✓ Only labels are masked differently for each split")
    print("✓ Model sees entire graph during forward pass")
    print("=" * 70)

    return data, dataset.num_classes, dataset.num_node_features


def visualize_graph(data, output_dir='pictures'):
    """
    Generate and save visualizations of the CORA graph.

    Creates three visualizations:
    1. Graph structure colored by ground truth labels
    2. Graph structure colored by train/val/test split
    3. Degree distribution of the graph

    Args:
        data: PyG Data object
        output_dir: Directory to save visualization images
    """
    print(f"\n{'GENERATING GRAPH VISUALIZATIONS':-^70}")

    # Create output directory if it doesn't exist
    os.makedirs(output_dir, exist_ok=True)

    # Convert to NetworkX graph
    G = to_networkx(data, to_undirected=True)

    # Use spring layout for consistent positioning across plots
    print("Computing graph layout (this may take a moment)...")
    pos = nx.spring_layout(G, k=0.5, iterations=50, seed=42)

    # Define color schemes
    class_names = ['Neural Networks', 'Rule Learning', 'Reinforcement Learning',
                   'Probabilistic Methods', 'Theory', 'Genetic Algorithms', 'Case Based']

    # ========================================================================
    # Visualization 1: Graph colored by ground truth labels
    # ========================================================================
    print("Creating visualization 1: Graph by class labels...")
    fig, ax = plt.subplots(figsize=(15, 15))

    # Get node labels
    node_labels = data.y.cpu().numpy()

    # Create color map for classes
    colors = plt.cm.tab10(node_labels)

    # Draw the graph
    nx.draw_networkx_nodes(G, pos, node_color=colors, node_size=30, alpha=0.8, ax=ax)
    nx.draw_networkx_edges(G, pos, alpha=0.1, width=0.5, ax=ax)

    # Create legend
    from matplotlib.patches import Patch
    legend_elements = [Patch(facecolor=plt.cm.tab10(i), label=class_names[i])
                       for i in range(len(class_names))]
    ax.legend(handles=legend_elements, loc='upper right', fontsize=10)

    ax.set_title('CORA Citation Network - Colored by Paper Category\n(Transductive Setting: All nodes visible)',
                 fontsize=14, fontweight='bold')
    ax.axis('off')

    filepath1 = os.path.join(output_dir, '1_graph_by_class.png')
    plt.tight_layout()
    plt.savefig(filepath1, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: {filepath1}")

    # ========================================================================
    # Visualization 2: Graph colored by train/val/test split
    # ========================================================================
    print("Creating visualization 2: Graph by train/val/test split...")
    fig, ax = plt.subplots(figsize=(15, 15))

    # Create color array for splits
    split_colors = []
    for i in range(data.num_nodes):
        if data.train_mask[i]:
            split_colors.append('red')
        elif data.val_mask[i]:
            split_colors.append('green')
        elif data.test_mask[i]:
            split_colors.append('blue')
        else:
            split_colors.append('gray')

    # Draw the graph
    nx.draw_networkx_nodes(G, pos, node_color=split_colors, node_size=30, alpha=0.8, ax=ax)
    nx.draw_networkx_edges(G, pos, alpha=0.1, width=0.5, ax=ax)

    # Create legend
    legend_elements = [
        Patch(facecolor='red', label=f'Train ({data.train_mask.sum()} nodes)'),
        Patch(facecolor='green', label=f'Validation ({data.val_mask.sum()} nodes)'),
        Patch(facecolor='blue', label=f'Test ({data.test_mask.sum()} nodes)')
    ]
    if 'gray' in split_colors:
        unlabeled = data.num_nodes - data.train_mask.sum() - data.val_mask.sum() - data.test_mask.sum()
        legend_elements.append(Patch(facecolor='gray', label=f'Unlabeled ({unlabeled} nodes)'))

    ax.legend(handles=legend_elements, loc='upper right', fontsize=10)

    ax.set_title('CORA Citation Network - Train/Val/Test Split\n(Transductive: Same graph, different label masks)',
                 fontsize=14, fontweight='bold')
    ax.axis('off')

    filepath2 = os.path.join(output_dir, '2_graph_by_split.png')
    plt.tight_layout()
    plt.savefig(filepath2, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: {filepath2}")

    # ========================================================================
    # Visualization 3: Degree distribution
    # ========================================================================
    print("Creating visualization 3: Degree distribution...")
    fig, (ax1, ax2) = plt.subplots(1, 2, figsize=(15, 5))

    # Calculate degree for each node
    degrees = [G.degree(n) for n in G.nodes()]

    # Histogram
    ax1.hist(degrees, bins=50, edgecolor='black', alpha=0.7, color='skyblue')
    ax1.set_xlabel('Node Degree', fontsize=12)
    ax1.set_ylabel('Frequency', fontsize=12)
    ax1.set_title('Degree Distribution (Histogram)', fontsize=14, fontweight='bold')
    ax1.grid(True, alpha=0.3)

    # Statistics
    import numpy as np
    mean_degree = np.mean(degrees)
    median_degree = np.median(degrees)
    max_degree = np.max(degrees)
    min_degree = np.min(degrees)

    stats_text = f'Mean: {mean_degree:.2f}\nMedian: {median_degree:.0f}\nMax: {max_degree}\nMin: {min_degree}'
    ax1.text(0.7, 0.95, stats_text, transform=ax1.transAxes,
             fontsize=11, verticalalignment='top',
             bbox=dict(boxstyle='round', facecolor='wheat', alpha=0.5))

    # Log-log plot for power-law analysis
    degree_counts = {}
    for d in degrees:
        degree_counts[d] = degree_counts.get(d, 0) + 1

    x = sorted(degree_counts.keys())
    y = [degree_counts[i] for i in x]

    ax2.loglog(x, y, 'o-', markersize=6, alpha=0.7, color='coral')
    ax2.set_xlabel('Degree (log scale)', fontsize=12)
    ax2.set_ylabel('Frequency (log scale)', fontsize=12)
    ax2.set_title('Degree Distribution (Log-Log Scale)', fontsize=14, fontweight='bold')
    ax2.grid(True, alpha=0.3, which="both")

    filepath3 = os.path.join(output_dir, '3_degree_distribution.png')
    plt.tight_layout()
    plt.savefig(filepath3, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: {filepath3}")

    # ========================================================================
    # Visualization 4: Class distribution
    # ========================================================================
    print("Creating visualization 4: Class distribution across splits...")
    fig, ax = plt.subplots(figsize=(12, 6))

    # Count classes in each split
    train_classes = data.y[data.train_mask].cpu().numpy()
    val_classes = data.y[data.val_mask].cpu().numpy()
    test_classes = data.y[data.test_mask].cpu().numpy()

    train_counts = [sum(train_classes == i) for i in range(len(class_names))]
    val_counts = [sum(val_classes == i) for i in range(len(class_names))]
    test_counts = [sum(test_classes == i) for i in range(len(class_names))]

    x = range(len(class_names))
    width = 0.25

    ax.bar([i - width for i in x], train_counts, width, label='Train', alpha=0.8, color='red')
    ax.bar(x, val_counts, width, label='Validation', alpha=0.8, color='green')
    ax.bar([i + width for i in x], test_counts, width, label='Test', alpha=0.8, color='blue')

    ax.set_xlabel('Paper Category', fontsize=12)
    ax.set_ylabel('Number of Nodes', fontsize=12)
    ax.set_title('Class Distribution Across Train/Val/Test Splits', fontsize=14, fontweight='bold')
    ax.set_xticks(x)
    ax.set_xticklabels(class_names, rotation=45, ha='right')
    ax.legend()
    ax.grid(True, alpha=0.3, axis='y')

    filepath4 = os.path.join(output_dir, '4_class_distribution.png')
    plt.tight_layout()
    plt.savefig(filepath4, dpi=300, bbox_inches='tight')
    plt.close()
    print(f"✓ Saved: {filepath4}")

    print(f"\n{'ALL VISUALIZATIONS SAVED TO: ' + output_dir:-^70}")
    print("=" * 70)


# ============================================================================
# 2. MODEL ARCHITECTURE (GCN)
# ============================================================================

class GCN(nn.Module):
    """
    Graph Convolutional Network for Node Classification

    Architecture:
    - Input: Node features (num_features dimension)
    - Hidden: GCN layer 1 → ReLU → Dropout
    - Output: GCN layer 2 → Log-Softmax
    """

    def __init__(self, num_features, hidden_channels, num_classes, dropout=0.5):
        super(GCN, self).__init__()

        # First GCN layer
        self.conv1 = GCNConv(num_features, hidden_channels)

        # Second GCN layer
        self.conv2 = GCNConv(hidden_channels, num_classes)

        self.dropout = dropout

    def forward(self, x, edge_index):
        """
        Forward pass through the GCN.

        TRANSDUCTIVE: This processes ALL nodes in the graph at once.

        Args:
            x: Node feature matrix [num_nodes, num_features]
            edge_index: Graph connectivity [2, num_edges]

        Returns:
            log_probs: Log-probabilities for all nodes [num_nodes, num_classes]
        """
        # First GCN layer + ReLU + Dropout
        x = self.conv1(x, edge_index)
        x = F.relu(x)
        x = F.dropout(x, p=self.dropout, training=self.training)

        # Second GCN layer
        x = self.conv2(x, edge_index)

        # Log-softmax for multiclass classification
        return F.log_softmax(x, dim=1)


# ============================================================================
# 3. TRAINING (TRANSDUCTIVE LOGIC)
# ============================================================================

def train(model, data, optimizer):
    """
    Training step for transductive learning.

    TRANSDUCTIVE KEY POINTS:
    1. Forward pass uses ENTIRE graph (all nodes and edges)
    2. Loss is computed ONLY on nodes where train_mask == True
    3. This simulates: "Train using Node 1&2's labels"
    """
    model.train()
    optimizer.zero_grad()

    # TRANSDUCTIVE: Pass entire graph through model
    # This computes embeddings for ALL nodes simultaneously
    out = model(data.x, data.edge_index)

    # TRANSDUCTIVE: Compute loss ONLY on training nodes
    # data.train_mask selects only the labeled training nodes
    loss = F.nll_loss(out[data.train_mask], data.y[data.train_mask])

    loss.backward()
    optimizer.step()

    return loss.item()


# ============================================================================
# 4. VALIDATION & TESTING
# ============================================================================

@torch.no_grad()
def evaluate(model, data, mask):
    """
    Evaluation for transductive learning.

    TRANSDUCTIVE KEY POINTS:
    1. Forward pass still uses ENTIRE graph
    2. Accuracy computed ONLY on nodes specified by mask
    3. For validation: uses val_mask (Node 3&4 in concept)
    4. For testing: uses test_mask (Node 5&6 in concept)
    """
    model.eval()

    # TRANSDUCTIVE: Pass entire graph through model
    out = model(data.x, data.edge_index)

    # Get predictions
    pred = out[mask].argmax(dim=1)

    # Calculate accuracy only on masked nodes
    correct = (pred == data.y[mask]).sum()
    accuracy = int(correct) / int(mask.sum())

    return accuracy


# ============================================================================
# 5. MAIN TRAINING LOOP
# ============================================================================

def main():
    """Main training loop for GCN on CORA dataset."""

    # Set device
    device = torch.device('cuda' if torch.cuda.is_available() else 'cpu')
    print(f"\nUsing device: {device}\n")

    # Load data
    data, num_classes, num_features = load_and_verify_data()

    # Generate visualizations before moving to device
    visualize_graph(data, output_dir='pictures')

    data = data.to(device)

    # Initialize model
    model = GCN(
        num_features=num_features,
        hidden_channels=16,
        num_classes=num_classes,
        dropout=0.5
    ).to(device)

    print(f"\n{'MODEL ARCHITECTURE':-^70}")
    print(model)
    print(f"Total parameters: {sum(p.numel() for p in model.parameters())}")

    # Optimizer
    optimizer = torch.optim.Adam(model.parameters(), lr=0.01, weight_decay=5e-4)

    # Training loop
    print(f"\n{'TRAINING (Transductive Setting)':-^70}")
    print(f"{'Epoch':<10} {'Train Loss':<15} {'Val Accuracy':<15}")
    print("-" * 70)

    num_epochs = 200
    best_val_acc = 0

    for epoch in range(1, num_epochs + 1):
        # TRANSDUCTIVE TRAINING: Process entire graph, compute loss on train_mask
        loss = train(model, data, optimizer)

        # TRANSDUCTIVE VALIDATION: Process entire graph, evaluate on val_mask
        val_acc = evaluate(model, data, data.val_mask)

        # Track best validation accuracy
        if val_acc > best_val_acc:
            best_val_acc = val_acc

        # Print progress every 10 epochs
        if epoch % 10 == 0:
            print(f"{epoch:<10} {loss:<15.4f} {val_acc:<15.4f}")

    print("-" * 70)
    print(f"Best validation accuracy: {best_val_acc:.4f}")

    # FINAL TESTING
    print(f"\n{'FINAL EVALUATION ON TEST SET':-^70}")

    # TRANSDUCTIVE TESTING: Process entire graph, evaluate on test_mask
    test_acc = evaluate(model, data, data.test_mask)

    print(f"Test Accuracy: {test_acc:.4f}")
    print("=" * 70)

    # Summary of transductive learning
    print(f"\n{'TRANSDUCTIVE LEARNING SUMMARY':-^70}")
    print("1. Graph Structure: Same for train/val/test (all 2708 nodes, 10556 edges)")
    print("2. Forward Pass: Always processes entire graph")
    print(f"3. Training: Loss computed on {data.train_mask.sum()} nodes")
    print(f"4. Validation: Accuracy computed on {data.val_mask.sum()} nodes")
    print(f"5. Testing: Accuracy computed on {data.test_mask.sum()} nodes")
    print("6. Key Insight: Model has access to full graph structure,")
    print("   but learns from limited labeled nodes")
    print("=" * 70)


if __name__ == "__main__":
    main()
