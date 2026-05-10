from fastapi import FastAPI, HTTPException
from pydantic import BaseModel
import torch
import numpy as np
import pickle
import sys
import os

# Add the src directory to the python path so it can find the other modules
sys.path.append(os.path.dirname(os.path.abspath(__file__)))

from train_models import SurrogateMLP
from ontology_engine import OntologyLosses
from dice_engine import SCEDiCEEngine

app = FastAPI(title="Semantic CF Generator API")

class PatientData(BaseModel):
    features: list[float]
    model_type: str = "SCEDiCE"
    target_name: str = "y_vent"

@app.post("/generate_cf")
def generate_cf(data: PatientData):
    try:
        # Load necessary objects
        target_name = data.target_name
        with open(f"models/preprocessor_{target_name}.pkl", 'rb') as f:
            prep = pickle.load(f)
            inverse_mads = prep.get('inverse_mads')
            
        input_dim = len(data.features)
        
        mlp = SurrogateMLP(input_dim)
        mlp.load_state_dict(torch.load(f"models/mlp_{target_name}.pt", weights_only=True))
        mlp.eval()
        
        ontology_losses = OntologyLosses(preprocessor_path=f"models/preprocessor_{target_name}.pkl")
        
        # Identify immutable features to freeze
        cat_cols = prep.get('cat_cols')
        cont_cols = prep.get('cont_cols')
        encoder = prep.get('encoder')
        feature_names = list(encoder.get_feature_names_out(cat_cols)) + cont_cols
        
        immutable_indices = []
        for i, fname in enumerate(feature_names):
            if "gender" in fname.lower() or fname.lower() == "age":
                immutable_indices.append(i)
        
        x_orig = torch.FloatTensor([data.features])
        
        if data.model_type == "CFVAE":
            from cfvae import CFVAE, generate_counterfactual
            cfvae = CFVAE(input_dim)
            cfvae.load_state_dict(torch.load(f"models/cfvae_{target_name}.pt", weights_only=True))
            cf_sce, pred_sce, ovs = generate_counterfactual(cfvae, mlp, ontology_losses, x_orig, immutable_indices=immutable_indices)
        else:
            # Determine categorical vs continuous weights based on length of input
            cat_dim = input_dim - len(inverse_mads)
            feature_weights = torch.FloatTensor(np.concatenate([np.ones(cat_dim), inverse_mads]))
            
            sce = SCEDiCEEngine(mlp, ontology_losses, feature_weights=feature_weights)
            sce.immutable_indices = immutable_indices
            cf_sce, pred_sce, ovs, loss_hist = sce.generate_counterfactuals(x_orig, target_class=1.0, num_cfs=1, iterations=100)
            
        return {
            "status": "success",
            "original_features": data.features,
            "generated_cf": cf_sce.tolist()[0],
            "prediction": float(pred_sce[0][0]),
            "ontological_violation_score": float(ovs)
        }
        
    except Exception as e:
        raise HTTPException(status_code=500, detail=str(e))
