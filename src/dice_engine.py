import torch
import torch.nn as nn
import torch.optim as optim
import numpy as np

class SCEDiCEEngine:
    """
    Semantic Counterfactual Explanations (SCE) Engine
    
    Generates diverse counterfactual explanations with medical ontology constraints.
    Loss components:
    - Validity: Target class prediction
    - Proximity: Closeness to query instance
    - Diversity: Spread between multiple CFs
    - Range: Feature bounds
    - Disjointness: Clinical state compatibility
    """
    def __init__(self, surrogate_model, ontology_losses, weights=None, feature_weights=None):
        """
        Args:
            surrogate_model: PyTorch neural network (EBM surrogate)
            ontology_losses: OntologyLosses instance with range and disjointness losses
            weights: [w_validity, w_proximity, w_diversity, w_range, w_disjoint]
            feature_weights: Optional tensor of shape (num_features,) for Inverse-MAD weighted L1 proximity
        """
        self.surrogate = surrogate_model
        self.surrogate.eval()
        self.ontology_losses = ontology_losses
        # Default weights - can be tuned for different objectives
        self.w = weights if weights else [1.0, 0.5, 0.1, 5.0, 5.0]
        self.feature_weights = feature_weights
        self.immutable_indices = None


    def _proximity_loss(self, x, x_prime):
        """Inverse-MAD weighted L1 distance: penalizes CFs far from query instance."""
        diff = torch.abs(x - x_prime)
        if self.feature_weights is not None:
            # feature_weights must be on the same device
            if self.feature_weights.device != x.device:
                self.feature_weights = self.feature_weights.to(x.device)
            diff = diff * self.feature_weights
        return torch.mean(diff)

    def _diversity_loss(self, x_prime):
        """Inverse distance diversity: penalizes similar CFs."""
        if x_prime.shape[0] <= 1:
            return torch.tensor(0.0, device=x_prime.device, dtype=x_prime.dtype)
        
        dist = 0.0
        n = x_prime.shape[0]
        for i in range(n):
            for j in range(i + 1, n):
                l1_dist = torch.sum(torch.abs(x_prime[i] - x_prime[j]))
                dist += 1.0 / (1.0 + l1_dist)
        return dist

    def _validity_loss(self, x_prime, target_class):
        """Binary cross-entropy: target_class = 1 for counterfactual."""
        preds = self.surrogate(x_prime)
        target = torch.full_like(preds, target_class, dtype=preds.dtype)
        bce = nn.BCELoss(reduction='mean')
        return bce(preds, target)

    def generate_counterfactuals(self, query_instance, target_class=1.0, num_cfs=1, 
                                 learning_rate=0.01, iterations=300, verbose=False):
        """
        Generate counterfactual explanations via gradient optimization.
        
        Args:
            query_instance: Tensor of shape (1, num_features)
            target_class: Desired prediction (1.0 for positive, 0.0 for negative)
            num_cfs: Number of diverse counterfactuals
            learning_rate: Adam learning rate
            iterations: Max gradient steps
            verbose: Print loss updates
            
        Returns:
            x_prime: Generated counterfactuals (num_cfs, num_features)
            final_preds: Model predictions on CFs
            ovs: Ontological Violation Score (range + disjoint loss at convergence)
            loss_history: Dict with per-component losses
        """
        x = query_instance.clone().detach().requires_grad_(False)
        
        # Initialize CFs near query instance with small noise
        noise = torch.randn((num_cfs, x.shape[1]), device=x.device) * 0.002
        x_prime = x.repeat(num_cfs, 1) + noise
        
        # Clamp to valid range [0, 1]
        with torch.no_grad():
            x_prime.clamp_(0.0, 1.0)
        
        x_prime.requires_grad_(True)
        
        optimizer = optim.Adam([x_prime], lr=learning_rate)
        cat_dim = self.ontology_losses.cat_dim
        
        loss_history = {
            "validity": [],
            "proximity": [],
            "diversity": [],
            "range": [],
            "disjoint": [],
            "total": []
        }
        
        best_loss = float('inf')
        convergence_count = 0
        
        for iteration in range(iterations):
            optimizer.zero_grad()
            
            # Clamp categorical features to [0, 1] to maintain softmax validity
            with torch.no_grad():
                if cat_dim > 0:
                    x_prime.data[:, :cat_dim] = torch.clamp(x_prime.data[:, :cat_dim], 0.0, 1.0)
                
                # Enforce immutability for strict features (e.g. age, gender)
                if self.immutable_indices is not None:
                    for idx in self.immutable_indices:
                        x_prime.data[:, idx] = x.data[0, idx]

            
            # Compute loss components
            l_val = self._validity_loss(x_prime, target_class)
            l_prox = self._proximity_loss(x.repeat(num_cfs, 1), x_prime)
            l_div = self._diversity_loss(x_prime)
            l_range = self.ontology_losses.range_loss(x_prime)
            
            # Ramp beta parameter to sharpen sigmoid membership progressively
            progress_ratio = min(iteration / max(1, iterations * 0.7), 1.0)
            beta = 1.0 + 9.0 * progress_ratio  # Ramp from 1.0 to 10.0
            l_disjoint = self.ontology_losses.disjointness_loss(x_prime, beta)
            
            # Ensure all losses are scalars
            if isinstance(l_disjoint, torch.Tensor):
                l_disjoint = torch.mean(l_disjoint) if l_disjoint.dim() > 0 else l_disjoint
            
            # Weighted combination
            loss = (self.w[0] * l_val + 
                    self.w[1] * l_prox + 
                    self.w[2] * l_div + 
                    self.w[3] * l_range + 
                    self.w[4] * l_disjoint)
            
            loss.backward()
            optimizer.step()
            
            # Clamp after step
            with torch.no_grad():
                x_prime.data.clamp_(0.0, 1.0)
                if self.immutable_indices is not None:
                    for idx in self.immutable_indices:
                        x_prime.data[:, idx] = x.data[0, idx]

            
            # Record history
            loss_history["validity"].append(float(l_val))
            loss_history["proximity"].append(float(l_prox))
            loss_history["diversity"].append(float(l_div))
            loss_history["range"].append(float(l_range))
            loss_history["disjoint"].append(float(l_disjoint) if isinstance(l_disjoint, torch.Tensor) else float(l_disjoint))
            loss_history["total"].append(float(loss))
            
            # Track convergence
            if loss < best_loss - 1e-4:
                best_loss = float(loss)
                convergence_count = 0
            else:
                convergence_count += 1
            
            if verbose and (iteration % 50 == 0 or convergence_count > 20):
                print(f"Iter {iteration}: loss={loss.item():.4f}, val={l_val.item():.4f}, "
                      f"prox={l_prox.item():.4f}, range={l_range.item():.4f}, disj={float(l_disjoint):.4f}")
            
            # Early stop if converged
            if convergence_count > 30:
                if verbose:
                    print(f"Early stop at iteration {iteration}")
                break

        # Final projections and OVS calculation
        with torch.no_grad():
            # Hard assignment for categorical
            if cat_dim > 1:
                max_idx = torch.argmax(x_prime[:, :cat_dim], dim=1)
                x_prime_cat = torch.zeros((num_cfs, cat_dim), device=x_prime.device)
                for c in range(cat_dim):
                    x_prime_cat[:, c] = (max_idx == c).float()
                x_prime[:, :cat_dim] = x_prime_cat
            
            # Compute final OVS
            l_range_final = self.ontology_losses.range_loss(x_prime).item()
            l_disjoint_final = self.ontology_losses.disjointness_loss(x_prime, 10.0)
            l_disjoint_final = float(l_disjoint_final) if isinstance(l_disjoint_final, torch.Tensor) else float(l_disjoint_final)
            ovs = l_range_final + l_disjoint_final
            
            # Final predictions
            final_preds = self.surrogate(x_prime)
            
        return x_prime.detach(), final_preds.detach(), ovs, loss_history

