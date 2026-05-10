import pandas as pd
import numpy as np
import torch
import torch.nn as nn
import torch.optim as optim
from torch.utils.data import DataLoader, TensorDataset
from sklearn.model_selection import train_test_split
from sklearn.preprocessing import MinMaxScaler, OneHotEncoder
from interpret.glassbox import ExplainableBoostingClassifier
import pickle
import os
import json
import warnings
warnings.filterwarnings('ignore', category=UserWarning)

from ontology_engine import OntologyLosses
from cfvae import CFVAE, train_cfvae, train_cfvae_baseline

class SurrogateMLP(nn.Module):
    def __init__(self, input_dim):
        super(SurrogateMLP, self).__init__()
        # Standard MLP architecture
        self.net = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU(),
            nn.Linear(32, 1),
            nn.Sigmoid()
        )

    def forward(self, x):
        return self.net(x)

def load_and_preprocess(data_path="data/mimic_subset_all_63k.csv", meta_path="data/feature_metadata.json"):
    df = pd.read_csv(data_path)
    
    # Drop NaNs for simplicity, or impute. We'll impute with median for continuous and mode for categorical.
    with open(meta_path, 'r') as f:
        meta = json.load(f)
        
    for col in meta["continuous"]:
        df[col] = df[col].fillna(df[col].median())
    for col in meta["categorical"]:
        df[col] = df[col].fillna(df[col].mode()[0])
        
    return df, meta

def train_models(target_name):
    print(f"\n--- Training models for {target_name} ---")
    df, meta = load_and_preprocess()
    
    # Feature columns
    cat_cols = meta["categorical"]
    cont_cols = meta["continuous"]
    
    X_raw = df[cat_cols + cont_cols]
    y = df[target_name].values
    
    # EBM handles categorical features natively if passed as strings/categories
    # But for PyTorch we need numerical. We'll use one unified preprocessing pipeline for simplicity and comparability.
    # The blueprint states we must normalize continuous to [0, 1].
    
    scaler = MinMaxScaler()
    X_cont_scaled = scaler.fit_transform(X_raw[cont_cols])
    
    # Categorical: we have 'gender'. We'll use binary mapping M=1, F=0 (or one-hot)
    # The blueprint says "For categorical handling... use continuous relaxation" later.
    # We'll one-hot encode gender to ensure standard processing.
    encoder = OneHotEncoder(sparse_output=False, handle_unknown='ignore')
    X_cat_encoded = encoder.fit_transform(X_raw[cat_cols])
    
    # Combine features
    X_processed = np.hstack((X_cat_encoded, X_cont_scaled))
    
    # Compute Median Absolute Deviation (MAD) for continuous features
    # MAD = median(|X_i - median(X_i)|)
    # We will use this to weight the L1 proximity loss
    mads = np.median(np.abs(X_cont_scaled - np.median(X_cont_scaled, axis=0)), axis=0)
    # Prevent division by zero by setting a small floor
    mads = np.maximum(mads, 1e-4)
    inverse_mads = 1.0 / mads
    # Normalize inverse_mads so they sum to 1 (optional, but helps keep loss scale stable)
    inverse_mads = inverse_mads / np.sum(inverse_mads)
    
    # Split
    X_train, X_test, y_train, y_test = train_test_split(X_processed, y, test_size=0.2, random_state=42)
    
    # 1. Train EBM
    print("Training Explainable Boosting Classifier...")
    # EBM natively expects the features. Since we preprocessed, it will treat everything as continuous, which is fine, 
    # but to get true EBM behavior, we could pass X_raw and tell it which are categorical.
    # We will pass X_processed so that the input space matches exactly with the MLP for our counterfactuals.
    
    ebm = ExplainableBoostingClassifier(random_state=42, n_jobs=-1)
    ebm.fit(X_train, y_train)
    ebm_acc = ebm.score(X_test, y_test)
    print(f"EBM Test Accuracy: {ebm_acc:.4f}")
    
    # 2. Train Surrogate MLP
    print("Training Surrogate MLP...")
    input_dim = X_train.shape[1]
    mlp = SurrogateMLP(input_dim)
    criterion = nn.BCELoss()
    optimizer = optim.Adam(mlp.parameters(), lr=0.001)
    
    # To mimic EBM boundary, we could use EBM's predicted soft probabilities as target.
    # y_train_soft = ebm.predict_proba(X_train)[:, 1]
    # But standard is just train on hard labels:
    
    X_train_t = torch.FloatTensor(X_train)
    y_train_t = torch.FloatTensor(y_train).unsqueeze(1)
    
    dataset = TensorDataset(X_train_t, y_train_t)
    loader = DataLoader(dataset, batch_size=64, shuffle=True)
    
    mlp.train()
    epochs = 10
    for epoch in range(epochs):
        epoch_loss = 0
        for batch_X, batch_y in loader:
            optimizer.zero_grad()
            preds = mlp(batch_X)
            loss = criterion(preds, batch_y)
            loss.backward()
            optimizer.step()
            epoch_loss += loss.item()
        if (epoch+1) % 5 == 0:
            print(f"Epoch {epoch+1}/{epochs}, Loss: {epoch_loss/len(loader):.4f}")
            
    mlp.eval()
    with torch.no_grad():
        X_test_t = torch.FloatTensor(X_test)
        y_test_t = torch.FloatTensor(y_test).unsqueeze(1)
        preds = mlp(X_test_t)
        preds_cls = (preds > 0.5).float()
        mlp_acc = (preds_cls == y_test_t).float().mean().item()
        print(f"Surrogate MLP Test Accuracy: {mlp_acc:.4f}")
        
    # Save artifacts
    os.makedirs("models", exist_ok=True)
    
    with open(f"models/ebm_{target_name}.pkl", "wb") as f:
        pickle.dump(ebm, f)
        
    torch.save(mlp.state_dict(), f"models/mlp_{target_name}.pt")
    
    # 3. Train CFVAE Benchmark
    print("Training CFVAE Benchmark...")
    cfvae = CFVAE(input_dim)
    # We need to initialize OntologyLosses for the CFVAE training loop
    # We use a dummy preprocessor path just to init, but since preprocessor might not exist yet, 
    # we first save it, then init OntologyLosses, then train CFVAE.
    
    with open(f"models/preprocessor_{target_name}.pkl", "wb") as f:
        pickle.dump({
            "scaler": scaler, 
            "encoder": encoder, 
            "cat_cols": cat_cols, 
            "cont_cols": cont_cols,
            "inverse_mads": inverse_mads
        }, f)
        
    np.save(f"models/X_train_processed_{target_name}.npy", X_train)
    
    ontology_losses = OntologyLosses(preprocessor_path=f"models/preprocessor_{target_name}.pkl")
    train_cfvae(cfvae, loader, mlp, ontology_losses, target_class=1.0, epochs=20)
    torch.save(cfvae.state_dict(), f"models/cfvae_{target_name}.pt")

    # 4. Train Baseline CFVAE (without ontology losses, for comparison)
    print("Training Baseline CFVAE (no ontology losses)...")
    cfvae_baseline = CFVAE(input_dim)
    train_cfvae_baseline(cfvae_baseline, loader, mlp, target_class=1.0, epochs=20)
    torch.save(cfvae_baseline.state_dict(), f"models/cfvae_baseline_{target_name}.pt")

    print(f"Saved models and preprocessors to models/")

if __name__ == "__main__":
    train_models("y_vaso")
    train_models("y_vent")
