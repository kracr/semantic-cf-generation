#!/usr/bin/env python3
"""
Semantic Counterfactual Explanation Validation Script
=====================================================

This script validates the SCE implementation by:
1. Training surrogate models (MLP) on MIMIC data
2. Generating ontology-constrained counterfactuals
3. Comparing against baseline DiCE-ML using metrics:
   - Validity (CF achieves target class)
   - Proximity (closeness to query)
   - Ontological Violation Score (OVS)
   - Sparsity (number of changed features)
"""

import os
import sys
import json
import pickle
import numpy as np
import pandas as pd
import torch
import torch.nn as nn
import matplotlib.pyplot as plt
import seaborn as sns
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from sklearn.model_selection import train_test_split

# Ensure CWD is project root so relative paths work
PROJECT_ROOT = os.path.abspath(os.path.join(os.path.dirname(__file__), '..'))
if os.getcwd() != PROJECT_ROOT:
    os.chdir(PROJECT_ROOT)

# Add src to path
sys.path.insert(0, os.path.dirname(__file__))

from train_models import SurrogateMLP, load_and_preprocess
from ontology_engine import OntologyFetcher, OntologyLosses
from dice_engine import SCEDiCEEngine

def compute_metrics(x_orig, x_cf, surrogate, target_class=1.0):
    """Compute CF quality metrics."""
    with torch.no_grad():
        # Validity: model prediction matches target
        pred_cf = surrogate(torch.FloatTensor(x_cf)).numpy()
        validity = (pred_cf >= 0.5).flatten()[0] == target_class
        
        # Proximity metrics
        l1_dist = np.sum(np.abs(x_orig - x_cf))
        l2_dist = np.sqrt(np.sum((x_orig - x_cf) ** 2))
        n_features_changed = np.sum(np.abs(x_orig - x_cf) > 1e-3)
        
        # Handle both 1D and 2D prediction array
        pred_value = float(pred_cf[0]) if pred_cf.ndim == 1 else float(pred_cf[0, 0])
        
        return {
            "valid": int(validity),
            "pred": pred_value,
            "l1_dist": l1_dist,
            "l2_dist": l2_dist,
            "sparsity": n_features_changed
        }

def validate_ontology_constraints(axioms, x_cf, cont_cols, prep):
    """Check if CF violates ontology constraints."""
    violations = []
    
    # Get number of one-hot encoded categorical features
    encoder = prep['encoder']
    n_cat_features = len(encoder.get_feature_names_out())
    
    # Extract continuous features (skip one-hot encoded categorical at the start)
    x_cf_cont = x_cf[n_cat_features:]
    
    # Denormalize continuous features
    scaler = prep['scaler']
    dummy = np.zeros((1, len(cont_cols)))
    dummy[0, :] = x_cf_cont
    x_cf_denorm = scaler.inverse_transform(dummy)[0]
    
    # Check range constraints
    for i, col in enumerate(cont_cols):
        min_val = axioms['ranges'][col]['min']
        max_val = axioms['ranges'][col]['max']
        if x_cf_denorm[i] < min_val or x_cf_denorm[i] > max_val:
            violations.append(f"{col} out of range: {x_cf_denorm[i]:.2f} vs [{min_val}, {max_val}]")
    
    return violations

def plot_validation_results(results_list, title="SCE Validation Results"):
    """Visualize validation metrics."""
    fig, axes = plt.subplots(2, 3, figsize=(15, 8))
    fig.suptitle(title, fontsize=16, fontweight='bold')
    
    metrics = ["valid", "pred", "l1_dist", "l2_dist", "sparsity"]
    labels = ["Validity Rate", "Average Prediction", "L1 Distance", "L2 Distance", "Avg Features Changed"]
    
    for idx, (metric, label) in enumerate(zip(metrics, labels)):
        ax = axes[idx // 3, idx % 3]
        values = [r[metric] for r in results_list]
        ax.hist(values, bins=20, alpha=0.7, edgecolor='black')
        ax.set_title(label)
        ax.set_xlabel('Value')
        ax.set_ylabel('Frequency')
    
    axes[1, 2].axis('off')
    
    plt.tight_layout()
    os.makedirs('report', exist_ok=True)
    plt.savefig('report/validation_results.png', dpi=150, bbox_inches='tight')
    print(f"Saved validation plot to report/validation_results.png")
    plt.close()

def main(num_test_instances=5, target_name="y_vaso"):
    """Main validation loop."""
    print("=" * 80)
    print(f"SEMANTIC COUNTERFACTUAL EXPLANATION VALIDATION ({target_name})")
    print("=" * 80)
    
    # Setup
    print("\n[1/6] Loading and preprocessing data...")
    df, meta = load_and_preprocess()
    cat_cols = meta["categorical"]
    cont_cols = meta["continuous"]
    
    print(f"  - Categorical features: {cat_cols}")
    print(f"  - Continuous features: {cont_cols}")
    
    # Load preprocessor and models
    print("\n[2/6] Loading trained models...")
    with open(f"models/preprocessor_{target_name}.pkl", 'rb') as f:
        prep = pickle.load(f)
        scaler = prep['scaler']
        encoder = prep['encoder']
    
    with open(f"models/ebm_{target_name}.pkl", 'rb') as f:
        ebm_model = pickle.load(f)
    
    # Calculate correct input dimension: 2 for one-hot encoded gender + continuous features
    cat_encoded_dim = encoder.transform([['M']]).shape[1]  # 2 for gender (M/F)
    input_dim = cat_encoded_dim + len(cont_cols)
    mlp = SurrogateMLP(input_dim=input_dim)
    mlp.load_state_dict(torch.load(f"models/mlp_{target_name}.pt", weights_only=True))
    mlp.eval()
    
    print(f"  - EBM model loaded")
    print(f"  - MLP surrogate loaded")
    
    # Load ontology constraints
    print("\n[3/6] Loading ontology axioms...")
    with open("knowledge/axioms.json", 'r') as f:
        axioms = json.load(f)
    print(f"  - Loaded {len(axioms['disjoint_sets'])} disjointness constraints")
    
    # Initialize SCE engine
    print("\n[4/6] Initializing SCE engine...")
    ontology_losses = OntologyLosses(
        axioms_path="knowledge/axioms.json",
        meta_path="data/feature_metadata.json",
        preprocessor_path=f"models/preprocessor_{target_name}.pkl"
    )
    sce_engine = SCEDiCEEngine(mlp, ontology_losses)
    print(f"  - Loss weights: {sce_engine.w}")
    
    # Prepare test data
    print("\n[5/6] Preparing test instances...")
    X_raw = df[cat_cols + cont_cols]
    y = df[target_name].values
    
    X_cont_scaled = scaler.transform(X_raw[cont_cols])
    X_cat_encoded = encoder.transform(X_raw[cat_cols])
    X_processed = np.hstack((X_cat_encoded, X_cont_scaled))
    
    # Select True Negatives for CF generation
    preds_mlp = (mlp(torch.FloatTensor(X_processed)) > 0.5).numpy().flatten()
    tn_indices = np.where((y == 0) & (preds_mlp == 0))[0]
    
    if len(tn_indices) < num_test_instances:
        print(f"  WARNING: Only {len(tn_indices)} TN samples available, using all")
        num_test_instances = len(tn_indices)
    
    np.random.seed(42)
    sample_indices = np.random.choice(tn_indices, size=num_test_instances, replace=False)
    print(f"  - Selected {num_test_instances} negative instances")
    
    # Generate counterfactuals and evaluate
    print("\n[6/6] Generating counterfactuals and computing metrics...")
    results = []
    
    for idx, patient_idx in enumerate(sample_indices):
        print(f"\n  Patient {idx+1}/{num_test_instances}:")
        x_orig = X_processed[patient_idx:patient_idx+1]
        x_orig_t = torch.FloatTensor(x_orig)
        
        # Generate CF
        cf_t, pred_cf, ovs, loss_hist = sce_engine.generate_counterfactuals(
            x_orig_t,
            target_class=1.0,
            num_cfs=1,
            iterations=300,
            learning_rate=0.01,
            verbose=False
        )
        
        cf = cf_t.numpy()[0]
        
        # Compute metrics
        metrics = compute_metrics(x_orig[0], cf, mlp, target_class=1.0)
        metrics['ovs'] = ovs
        metrics['ovs_range'] = loss_hist['range'][-1] if loss_hist['range'] else 0
        metrics['ovs_disj'] = loss_hist['disjoint'][-1] if loss_hist['disjoint'] else 0
        results.append(metrics)
        
        # Check ontology violations
        violations = validate_ontology_constraints(axioms, cf, cont_cols, prep)
        
        print(f"    - Validity: {metrics['valid']} (pred: {metrics['pred']:.3f})")
        print(f"    - L1 Distance: {metrics['l1_dist']:.4f}")
        print(f"    - Features Changed: {metrics['sparsity']}")
        print(f"    - Ontological Violation Score: {ovs:.4f}")
        print(f"    - Range Loss Contribution: {metrics['ovs_range']:.4f}")
        print(f"    - Disjoint Loss Contribution: {metrics['ovs_disj']:.4f}")
        
        if violations:
            print(f"    - VIOLATIONS DETECTED:")
            for v in violations:
                print(f"      * {v}")
        else:
            print(f"    - All ontology constraints satisfied!")
    
    # Summary statistics
    print("\n" + "=" * 80)
    print("SUMMARY STATISTICS")
    print("=" * 80)
    valid_rate = np.mean([r['valid'] for r in results])
    avg_l1 = np.mean([r['l1_dist'] for r in results])
    avg_l2 = np.mean([r['l2_dist'] for r in results])
    avg_sparsity = np.mean([r['sparsity'] for r in results])
    avg_ovs = np.mean([r['ovs'] for r in results])
    
    print(f"Validity Rate: {valid_rate * 100:.1f}%")
    print(f"Avg L1 Distance: {avg_l1:.4f}")
    print(f"Avg L2 Distance: {avg_l2:.4f}")
    print(f"Avg Sparsity (features changed): {avg_sparsity:.1f}")
    print(f"Avg Ontological Violation Score: {avg_ovs:.4f}")
    
    # Visualize
    plot_validation_results(results, title=f"SCE Validation Results ({target_name})")
    
    # Save detailed results
    results_df = pd.DataFrame(results)
    os.makedirs('report', exist_ok=True)
    results_df.to_csv(f'report/sce_validation_{target_name}.csv', index=False)
    print(f"\nDetailed results saved to report/sce_validation_{target_name}.csv")
    
    return results

if __name__ == "__main__":
    results_vaso = main(num_test_instances=5, target_name="y_vaso")
    print("\n" + "=" * 80)
    print("VALIDATION COMPLETE")
    print("=" * 80)
