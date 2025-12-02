"""
Verify the train/val/test split configuration for CORA dataset.

This script investigates:
1. How masks are distributed across nodes
2. Whether all nodes have ground truth labels
3. If the split configuration is standard or problematic
"""

import torch
from torch_geometric.datasets import Planetoid

def verify_cora_split():
    """Detailed analysis of CORA dataset splits."""

    print("=" * 80)
    print("CORA DATASET SPLIT VERIFICATION")
    print("=" * 80)

    # Load dataset
    dataset = Planetoid(root='./data/Cora', name='Cora')
    data = dataset[0]

    # Basic stats
    print(f"\n{'BASIC STATISTICS':-^80}")
    print(f"Total nodes: {data.num_nodes}")
    print(f"Total edges: {data.num_edges}")
    print(f"Number of classes: {dataset.num_classes}")

    # Mask coverage
    print(f"\n{'MASK COVERAGE ANALYSIS':-^80}")
    train_count = data.train_mask.sum().item()
    val_count = data.val_mask.sum().item()
    test_count = data.test_mask.sum().item()

    print(f"Train mask: {train_count} nodes ({train_count/data.num_nodes*100:.1f}%)")
    print(f"Val mask: {val_count} nodes ({val_count/data.num_nodes*100:.1f}%)")
    print(f"Test mask: {test_count} nodes ({test_count/data.num_nodes*100:.1f}%)")
    print(f"Total masked: {train_count + val_count + test_count} nodes")

    # Check for overlaps
    print(f"\n{'CHECKING FOR MASK OVERLAPS':-^80}")
    train_val_overlap = (data.train_mask & data.val_mask).sum().item()
    train_test_overlap = (data.train_mask & data.test_mask).sum().item()
    val_test_overlap = (data.val_mask & data.test_mask).sum().item()

    print(f"Train ∩ Val: {train_val_overlap} nodes")
    print(f"Train ∩ Test: {train_test_overlap} nodes")
    print(f"Val ∩ Test: {val_test_overlap} nodes")

    if train_val_overlap + train_test_overlap + val_test_overlap == 0:
        print("✓ No overlaps - masks are mutually exclusive")
    else:
        print("✗ WARNING: Masks overlap!")

    # Check unlabeled nodes
    print(f"\n{'UNLABELED NODES ANALYSIS':-^80}")
    all_masked = data.train_mask | data.val_mask | data.test_mask
    unlabeled_mask = ~all_masked
    unlabeled_count = unlabeled_mask.sum().item()

    print(f"Unlabeled nodes (no mask): {unlabeled_count} nodes ({unlabeled_count/data.num_nodes*100:.1f}%)")

    # CRITICAL: Check if unlabeled nodes have ground truth labels
    print(f"\n{'GROUND TRUTH LABEL VERIFICATION':-^80}")
    print(f"data.y shape: {data.y.shape}")
    print(f"data.y contains labels for: {data.y.shape[0]} nodes")

    # Check if ALL nodes (including "unlabeled") have ground truth labels
    has_labels = data.y.shape[0] == data.num_nodes
    print(f"All nodes have ground truth labels: {has_labels}")

    if has_labels:
        print("\n⚠️  IMPORTANT FINDING:")
        print(f"   - All {data.num_nodes} nodes have ground truth labels in data.y")
        print(f"   - But only {train_count + val_count + test_count} nodes have masks")
        print(f"   - {unlabeled_count} nodes are 'semi-supervised' (labels exist but not used in train/val/test)")

    # Analyze class distribution
    print(f"\n{'CLASS DISTRIBUTION':-^80}")
    print(f"{'Split':<15} {'Count':<10} {'Class Breakdown'}")
    print("-" * 80)

    for split_name, mask in [('Train', data.train_mask),
                              ('Val', data.val_mask),
                              ('Test', data.test_mask),
                              ('Unlabeled', unlabeled_mask)]:
        labels = data.y[mask]
        count = labels.shape[0]
        class_counts = [(labels == i).sum().item() for i in range(dataset.num_classes)]
        print(f"{split_name:<15} {count:<10} {class_counts}")

    # All nodes (verify)
    all_labels = data.y
    all_class_counts = [(all_labels == i).sum().item() for i in range(dataset.num_classes)]
    print(f"{'All nodes':<15} {data.num_nodes:<10} {all_class_counts}")

    # Standard Planetoid split check
    print(f"\n{'STANDARD PLANETOID CORA SPLIT CHECK':-^80}")
    print("Standard Planetoid CORA split (from original GCN paper):")
    print("  - Train: 140 nodes (20 per class × 7 classes)")
    print("  - Val: 500 nodes")
    print("  - Test: 1000 nodes")
    print("  - Remaining: 1068 nodes (have labels but not in any split)")
    print()

    is_standard = (train_count == 140 and val_count == 500 and test_count == 1000)
    if is_standard:
        print("✓ This matches the STANDARD Planetoid CORA split")
        print("✓ The 1068 'unlabeled' nodes are INTENTIONAL for semi-supervised learning")
    else:
        print(f"✗ This does NOT match standard split:")
        print(f"  Current: Train={train_count}, Val={val_count}, Test={test_count}")

    # Transductive learning explanation
    print(f"\n{'TRANSDUCTIVE LEARNING IMPLICATIONS':-^80}")
    print("In the transductive setting for this dataset:")
    print("1. ✓ All 2708 nodes and edges are visible during training")
    print("2. ✓ All 2708 nodes have ground truth labels (in data.y)")
    print("3. ✓ Only 140 node labels are used for training (train_mask)")
    print("4. ✓ The model sees the graph structure of all nodes (including 'unlabeled')")
    print("5. ⚠️  The 1068 'unlabeled' nodes:")
    print("      - Have ground truth labels BUT masks exclude them")
    print("      - Their features and connections ARE used (structure)")
    print("      - Their labels are NOT used in loss calculation")
    print("      - This is SEMI-SUPERVISED learning (classic GCN setup)")

    # Recommendations
    print(f"\n{'RECOMMENDATIONS':-^80}")
    if unlabeled_count > 0:
        print("⚠️  POTENTIAL ISSUE DETECTED:")
        print()
        print(f"You have {unlabeled_count} nodes that are not in any split.")
        print("This is the STANDARD Planetoid setup, but may not be ideal depending on your goal:")
        print()
        print("OPTION 1: Keep Standard Split (Semi-Supervised)")
        print("  - Use the dataset as-is (140/500/1000 split)")
        print("  - This matches published GCN paper results")
        print("  - 1068 nodes provide structure but no labels for training")
        print()
        print("OPTION 2: Use ALL Labeled Nodes (Fully-Supervised)")
        print("  - Create custom split using all 2708 nodes")
        print("  - Example: 60% train / 20% val / 20% test")
        print("  - Better for maximizing label usage")
        print()
        print("For benchmarking GCN models, OPTION 1 (current) is standard.")
        print("For real applications, OPTION 2 might be more appropriate.")

    print("=" * 80)


if __name__ == "__main__":
    verify_cora_split()
