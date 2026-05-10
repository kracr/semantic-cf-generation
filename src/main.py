import pandas as pd
import numpy as np
import torch
import json
import pickle
import os
import matplotlib.pyplot as plt
import dice_ml
import time
from scipy.stats import gaussian_kde
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

from train_models import SurrogateMLP, load_and_preprocess
from ontology_engine import OntologyLosses
from dice_engine import SCEDiCEEngine
from cfvae import CFVAE, generate_counterfactual, generate_counterfactual_baseline

def setup_dice_ml(df, cont_cols, target_name, ebm_model):
    d = dice_ml.Data(dataframe=df, continuous_features=cont_cols, outcome_name=target_name)
    class EBMWrapper:
        def __init__(self, ebm):
            self.model = ebm
        def predict_proba(self, X):
            if isinstance(X, pd.DataFrame):
                X_vals = X.values
            else:
                X_vals = X
            return self.model.predict_proba(X_vals)
            
    m = dice_ml.Model(model=EBMWrapper(ebm_model), backend="sklearn")
    exp = dice_ml.Dice(d, m, method="random")
    return exp

def plot_loss_convergence(loss_history, target_name, patient_idx):
    plt.figure(figsize=(10, 6))
    for k, v in loss_history.items():
        if k != 'total':
            plt.plot(v, label=k)
    plt.title(f'Loss Convergence - Patient {patient_idx} ({target_name})')
    plt.xlabel('Iterations')
    plt.ylabel('Loss Value')
    plt.legend()
    os.makedirs('report', exist_ok=True)
    plt.savefig(f'report/loss_convergence_{target_name}_patient_{patient_idx}.png')
    plt.close()

def compute_distances(orig, cf):
    l1 = np.sum(np.abs(orig - cf))
    l2 = np.sqrt(np.sum((orig - cf)**2))
    sparsity = np.sum(np.abs(orig - cf) > 1e-4)
    return l1, l2, sparsity

def main(target_name="y_vaso"):
    print(f"\nEvaluating {target_name} on validation set...")
    
    df, meta = load_and_preprocess()
    cat_cols = meta["categorical"]
    cont_cols = meta["continuous"]
    
    with open(f"models/preprocessor_{target_name}.pkl", 'rb') as f:
        prep = pickle.load(f)
        scaler = prep['scaler']
        encoder = prep['encoder']
        inverse_mads = prep.get('inverse_mads', np.ones(len(cont_cols)))
        
    try:
        X_train_processed = np.load(f"models/X_train_processed_{target_name}.npy")
    except FileNotFoundError:
        print(f"Warning: X_train_processed_{target_name}.npy not found. Plausibility metric won't be calculated accurately.")
        X_train_processed = None
        
    with open(f"models/ebm_{target_name}.pkl", 'rb') as f:
        ebm = pickle.load(f)
        
    X_raw = df[cat_cols + cont_cols]
    y = df[target_name].values
    
    X_cont_scaled = scaler.transform(X_raw[cont_cols])
    X_cat_encoded = encoder.transform(X_raw[cat_cols])
    X_processed = np.hstack((X_cat_encoded, X_cont_scaled))
    
    input_dim = X_processed.shape[1]
    cat_dim = X_cat_encoded.shape[1]
    
    # Construct feature weights for SCEDiCEEngine
    # Weight 1.0 for categorical, inverse_mads for continuous
    feature_weights_np = np.concatenate([np.ones(cat_dim), inverse_mads])
    feature_weights_t = torch.FloatTensor(feature_weights_np)
    
    mlp = SurrogateMLP(input_dim)
    mlp.load_state_dict(torch.load(f"models/mlp_{target_name}.pt", weights_only=True))
    mlp.eval()
    
    # Fit KDE for Plausibility
    kde = None
    if X_train_processed is not None:
        X_train_cont = X_train_processed[:, cat_dim:]
        kde = gaussian_kde(X_train_cont.T)
    
    ontology_losses = OntologyLosses(preprocessor_path=f"models/preprocessor_{target_name}.pkl")
    sce = SCEDiCEEngine(mlp, ontology_losses, feature_weights=feature_weights_t)
    
    feature_names = list(encoder.get_feature_names_out(cat_cols)) + cont_cols
    
    # Identify immutable features to freeze
    immutable_indices = []
    for i, fname in enumerate(feature_names):
        if "gender" in fname or fname == "age":
            immutable_indices.append(i)
    sce.immutable_indices = immutable_indices
    
    features_to_vary = [f for f in feature_names if not ("gender" in f or f == "age")]

    
    preds_mlp = (mlp(torch.FloatTensor(X_processed)) > 0.5).numpy().flatten()
    tn_indices = np.where((y == 0) & (preds_mlp == 0))[0]
    np.random.seed(42)
    sample_indices = np.random.choice(tn_indices, size=4, replace=False)
    
    df_processed = pd.DataFrame(X_processed, columns=feature_names)
    df_processed[target_name] = y
    baseline_dice = setup_dice_ml(df_processed, feature_names, target_name, ebm)
    
    results = []
    feature_transitions = []
    
    for i, idx in enumerate(sample_indices):
        print(f"\nGenerating CF for Patient {idx}...")
        x_orig = X_processed[idx:idx+1]
        x_orig_t = torch.FloatTensor(x_orig)
        
        # SCE Generation
        start_time = time.time()
        cf_sce_t, pred_sce, sce_ovs, loss_hist = sce.generate_counterfactuals(x_orig_t, target_class=1.0, num_cfs=1, iterations=500, learning_rate=0.01)
        sce_time_ms = (time.time() - start_time) * 1000
        cf_sce = cf_sce_t.numpy()[0]
        
        # Save Loss Plot
        plot_loss_convergence(loss_hist, target_name, idx)
        
        # Baseline DiCE Generation
        query_df = df_processed.iloc[idx:idx+1].drop(columns=[target_name])
        start_time = time.time()
        try:
            dice_exp = baseline_dice.generate_counterfactuals(query_df, total_CFs=1, desired_class="opposite", features_to_vary=features_to_vary)
            dice_time_ms = (time.time() - start_time) * 1000
            cf_dice = dice_exp.cf_examples_list[0].final_cfs_df.drop(columns=[target_name]).values[0]
            
            l_range_baseline = ontology_losses.range_loss(torch.FloatTensor([cf_dice])).item()
            l_disjoint_val = ontology_losses.disjointness_loss(torch.FloatTensor([cf_dice]), 10.0)
            l_disjoint_baseline = l_disjoint_val.item() if isinstance(l_disjoint_val, torch.Tensor) else float(l_disjoint_val)
            baseline_ovs = l_range_baseline + l_disjoint_baseline
        except Exception as e:
            print(f"Baseline generation failed: {e}")
            dice_time_ms = (time.time() - start_time) * 1000
            cf_dice = np.zeros_like(cf_sce)
            baseline_ovs = float('inf')
            
        sce_l1, sce_l2, sce_sp = compute_distances(x_orig[0], cf_sce)
        dice_l1, dice_l2, dice_sp = compute_distances(x_orig[0], cf_dice)
        
        # Validity (Target class is 1.0)
        sce_validity = int(float(pred_sce[0][0]) >= 0.5)
        # DiCE Validity (query DiCE surrogate model)
        cf_dice_t = torch.FloatTensor([cf_dice])
        pred_dice = float(mlp(cf_dice_t)[0][0])
        dice_validity = int(pred_dice >= 0.5)
        
        # Plausibility (KDE Log Likelihood)
        sce_plausibility = None
        dice_plausibility = None
        if kde is not None:
            sce_plausibility = float(kde.logpdf(cf_sce[cat_dim:].T)[0])
            dice_plausibility = float(kde.logpdf(cf_dice[cat_dim:].T)[0])
        
        results.append({
            "target": target_name,
            "patient_idx": int(idx),
            "sce_validity": sce_validity,
            "dice_validity": dice_validity,
            "sce_plausibility": sce_plausibility,
            "dice_plausibility": dice_plausibility,
            "sce_time_ms": int(sce_time_ms),
            "dice_time_ms": int(dice_time_ms),
            "sce_ovs": float(sce_ovs),
            "baseline_ovs": float(baseline_ovs),
            "sce_l1": float(sce_l1),
            "dice_l1": float(dice_l1),
            "sce_l2": float(sce_l2),
            "dice_l2": float(dice_l2),
            "sce_sparsity": int(sce_sp),
            "dice_sparsity": int(dice_sp)
        })
        
        # Un-scale features to record real values in transitions table
        cat_dim = X_cat_encoded.shape[1]
        orig_cat = x_orig[0, 0:cat_dim]
        orig_cont = x_orig[0, cat_dim:]
        orig_cont_unscaled = scaler.inverse_transform([orig_cont])[0]
        orig_vals = np.concatenate([orig_cat, orig_cont_unscaled])
        
        sce_cat = cf_sce[0:cat_dim]
        sce_cont = cf_sce[cat_dim:]
        sce_cont_unscaled = scaler.inverse_transform([sce_cont])[0]
        sce_vals = np.concatenate([sce_cat, sce_cont_unscaled])
        
        # Round numericals for report readability
        orig_vals = [round(v, 2) for v in orig_vals]
        sce_vals = [round(v, 2) for v in sce_vals]
        
        feature_transitions.append({
            "patient_idx": int(idx),
            "feature": feature_names,
            "original": orig_vals,
            "sce_generated": sce_vals
        })

    os.makedirs('outputs', exist_ok=True)
    df_res = pd.DataFrame(results)
    
    csv_path = f'outputs/results_table_{target_name}.csv'
    df_res.to_csv(csv_path, index=False)
    
    os.makedirs('report', exist_ok=True)
    with open('report/report.md', 'a') as f:
        f.write(f"\n## Evaluation Metrics for {target_name}\n\n")
        f.write(df_res.to_markdown(index=False))
        f.write("\n\n### Feature Transitions (Original vs SCE)\n\n")
        for trans in feature_transitions:
            f.write(f"#### Patient {trans['patient_idx']}\n")
            df_trans = pd.DataFrame({
                "Feature": trans["feature"],
                "Original Value": trans["original"],
                "Generated Value": trans["sce_generated"]
            })
            f.write(df_trans.to_markdown(index=False))
            f.write("\n\n")

def cfvae_comparison(target_name="y_vaso"):
    """Compare CFVAE with ontology losses vs baseline CFVAE without them."""
    print(f"\nCFVAE Comparison for {target_name}...")
    
    df, meta = load_and_preprocess()
    cat_cols = meta["categorical"]
    cont_cols = meta["continuous"]
    
    with open(f"models/preprocessor_{target_name}.pkl", 'rb') as f:
        prep = pickle.load(f)
        scaler = prep['scaler']
        encoder = prep['encoder']
        inverse_mads = prep.get('inverse_mads', np.ones(len(cont_cols)))
    
    X_raw = df[cat_cols + cont_cols]
    y = df[target_name].values
    X_cont_scaled = scaler.transform(X_raw[cont_cols])
    X_cat_encoded = encoder.transform(X_raw[cat_cols])
    X_processed = np.hstack((X_cat_encoded, X_cont_scaled))
    
    input_dim = X_processed.shape[1]
    cat_dim = X_cat_encoded.shape[1]
    
    feature_names = list(encoder.get_feature_names_out(cat_cols)) + cont_cols
    
    # Identify immutable features
    immutable_indices = []
    for i, fname in enumerate(feature_names):
        if "gender" in fname or fname == "age":
            immutable_indices.append(i)
    
    mlp = SurrogateMLP(input_dim)
    mlp.load_state_dict(torch.load(f"models/mlp_{target_name}.pt", weights_only=True))
    mlp.eval()
    
    ontology_losses = OntologyLosses(preprocessor_path=f"models/preprocessor_{target_name}.pkl")
    
    # Load both CFVAEs
    cfvae_enhanced = CFVAE(input_dim)
    cfvae_enhanced.load_state_dict(torch.load(f"models/cfvae_{target_name}.pt", weights_only=True))
    
    cfvae_base = CFVAE(input_dim)
    cfvae_base.load_state_dict(torch.load(f"models/cfvae_baseline_{target_name}.pt", weights_only=True))
    
    # Pick same patients as the main evaluation
    preds_mlp = (mlp(torch.FloatTensor(X_processed)) > 0.5).numpy().flatten()
    tn_indices = np.where((y == 0) & (preds_mlp == 0))[0]
    np.random.seed(42)
    sample_indices = np.random.choice(tn_indices, size=4, replace=False)
    
    results = []
    for idx in sample_indices:
        print(f"  CFVAE comparison for Patient {idx}...")
        x_orig = torch.FloatTensor(X_processed[idx:idx+1])
        
        # Enhanced CFVAE (with ontology losses)
        cf_enh, pred_enh, ovs_enh = generate_counterfactual(
            cfvae_enhanced, mlp, ontology_losses, x_orig, immutable_indices=immutable_indices
        )
        
        # Baseline CFVAE (without ontology losses)
        cf_base, pred_base, ovs_base = generate_counterfactual_baseline(
            cfvae_base, mlp, ontology_losses, x_orig, immutable_indices=immutable_indices
        )
        
        enh_validity = int(float(pred_enh[0][0]) >= 0.5)
        base_validity = int(float(pred_base[0][0]) >= 0.5)
        
        orig_np = X_processed[idx]
        enh_l1 = float(np.sum(np.abs(orig_np - cf_enh.numpy()[0])))
        base_l1 = float(np.sum(np.abs(orig_np - cf_base.numpy()[0])))
        enh_sparsity = int(np.sum(np.abs(orig_np - cf_enh.numpy()[0]) > 1e-4))
        base_sparsity = int(np.sum(np.abs(orig_np - cf_base.numpy()[0]) > 1e-4))
        
        results.append({
            "target": target_name,
            "patient_idx": int(idx),
            "enhanced_validity": enh_validity,
            "baseline_validity": base_validity,
            "enhanced_ovs": float(ovs_enh),
            "baseline_ovs": float(ovs_base),
            "enhanced_l1": enh_l1,
            "baseline_l1": base_l1,
            "enhanced_sparsity": enh_sparsity,
            "baseline_sparsity": base_sparsity
        })
    
    df_res = pd.DataFrame(results)
    csv_path = f"outputs/cfvae_comparison_{target_name}.csv"
    df_res.to_csv(csv_path, index=False)
    print(f"  Saved CFVAE comparison to {csv_path}")
    
    with open('report/report.md', 'a') as f:
        f.write(f"\n## CFVAE Comparison for {target_name}\n\n")
        f.write("Enhanced CFVAE (with Range + Disjointness losses) vs Baseline CFVAE (without them):\n\n")
        f.write(df_res.to_markdown(index=False))
        f.write("\n\n")

if __name__ == "__main__":
    os.makedirs('report', exist_ok=True)
    with open('report/report.md', 'w') as f:
        f.write("# SCE Final Report: Validation Results\n\n")
        f.write("This report validates the SCE pipeline utilizing true `owlready2` parsing logic against medical disjointness bounds (e.g., Stable vs Septic Shock restrictions in OWL).\n\n")

    main("y_vaso")
    main("y_vent")
    cfvae_comparison("y_vaso")
    cfvae_comparison("y_vent")
