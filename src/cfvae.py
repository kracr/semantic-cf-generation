import torch
import torch.nn as nn
import torch.optim as optim

class CFVAE(nn.Module):
    """
    Counterfactual Variational Autoencoder (CFVAE) based on Nagesh et al. 2023.
    This model encodes patient features into a latent space and decodes them,
    while being trained with the custom Ontology Losses (Range & Disjointness)
    to ensure it only generates medically realistic patients.
    """
    def __init__(self, input_dim, latent_dim=16):
        super(CFVAE, self).__init__()
        
        # Encoder
        self.encoder = nn.Sequential(
            nn.Linear(input_dim, 64),
            nn.ReLU(),
            nn.Linear(64, 32),
            nn.ReLU()
        )
        self.fc_mu = nn.Linear(32, latent_dim)
        self.fc_logvar = nn.Linear(32, latent_dim)
        
        # Decoder
        self.decoder = nn.Sequential(
            nn.Linear(latent_dim, 32),
            nn.ReLU(),
            nn.Linear(32, 64),
            nn.ReLU(),
            nn.Linear(64, input_dim),
            nn.Sigmoid() # Features are scaled [0, 1]
        )
        
    def encode(self, x):
        h = self.encoder(x)
        return self.fc_mu(h), self.fc_logvar(h)
    
    def reparameterize(self, mu, logvar):
        std = torch.exp(0.5 * logvar)
        eps = torch.randn_like(std)
        return mu + eps * std
        
    def decode(self, z):
        return self.decoder(z)
        
    def forward(self, x):
        mu, logvar = self.encode(x)
        z = self.reparameterize(mu, logvar)
        recon_x = self.decode(z)
        return recon_x, mu, logvar

def train_cfvae(cfvae, dataloader, surrogate_model, ontology_losses, target_class=1.0, epochs=50, lr=1e-3):
    """
    Training loop for CFVAE with Ontology Losses injected.
    """
    optimizer = optim.Adam(cfvae.parameters(), lr=lr)
    recon_loss_fn = nn.MSELoss(reduction='sum')
    bce_loss_fn = nn.BCELoss(reduction='sum')
    
    cfvae.train()
    surrogate_model.eval()
    
    for epoch in range(epochs):
        total_loss = 0
        for batch_X, _ in dataloader:
            optimizer.zero_grad()
            
            recon_x, mu, logvar = cfvae(batch_X)
            
            # 1. Standard VAE Losses
            recon_loss = recon_loss_fn(recon_x, batch_X)
            kld_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())
            
            # 2. Validity Loss (Does it predict the target class?)
            preds = surrogate_model(recon_x)
            targets = torch.full_like(preds, target_class)
            validity_loss = bce_loss_fn(preds, targets)
            
            # 3. Ontology Losses (The Professor's additions!)
            l_range = ontology_losses.range_loss(recon_x)
            l_disjoint = ontology_losses.disjointness_loss(recon_x, beta=10.0)
            if isinstance(l_disjoint, torch.Tensor) and l_disjoint.dim() > 0:
                l_disjoint = torch.sum(l_disjoint)
                
            # Combine all losses
            loss = recon_loss + kld_loss + validity_loss + (10.0 * l_range) + (10.0 * l_disjoint)
            
            loss.backward()
            optimizer.step()
            
            total_loss += loss.item()
            
        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss/len(dataloader.dataset):.4f}")

def generate_counterfactual(cfvae, surrogate_model, ontology_losses, x_orig, immutable_indices=None, target_class=1.0, lr=0.1, iterations=100):
    cfvae.eval()
    surrogate_model.eval()
    
    # Encode to latent space
    mu, logvar = cfvae.encode(x_orig)
    z = mu.clone().detach().requires_grad_(True)
    
    optimizer = optim.Adam([z], lr=lr)
    bce = nn.BCELoss()
    
    for _ in range(iterations):
        optimizer.zero_grad()
        recon = cfvae.decode(z)
        
        # Enforce immutability
        if immutable_indices:
            mask = torch.ones_like(recon)
            mask[:, immutable_indices] = 0.0
            recon = recon * mask + x_orig * (1.0 - mask)
        
        # Loss 1: validity
        pred = surrogate_model(recon)
        target = torch.full_like(pred, target_class)
        validity_loss = bce(pred, target)
        
        # Loss 2: proximity
        proximity_loss = nn.functional.mse_loss(recon, x_orig)
        
        # Loss 3: Ontology
        l_range = ontology_losses.range_loss(recon)
        l_disjoint = ontology_losses.disjointness_loss(recon, beta=10.0)
        if isinstance(l_disjoint, torch.Tensor) and l_disjoint.dim() > 0:
            l_disjoint = torch.sum(l_disjoint)
            
        loss = validity_loss + proximity_loss + (10.0 * l_range) + (10.0 * l_disjoint)
        loss.backward()
        optimizer.step()
        
    final_cf = cfvae.decode(z).detach()
    if immutable_indices:
        mask = torch.ones_like(final_cf)
        mask[:, immutable_indices] = 0.0
        final_cf = final_cf * mask + x_orig * (1.0 - mask)
        
    final_pred = surrogate_model(final_cf).detach()
    ovs = float(ontology_losses.range_loss(final_cf) + torch.sum(ontology_losses.disjointness_loss(final_cf)))
    
    return final_cf, final_pred, ovs

def train_cfvae_baseline(cfvae, dataloader, surrogate_model, target_class=1.0, epochs=50, lr=1e-3):
    """
    Baseline training loop for CFVAE WITHOUT ontology losses.
    Only uses reconstruction + KL divergence + validity.
    """
    optimizer = optim.Adam(cfvae.parameters(), lr=lr)
    recon_loss_fn = nn.MSELoss(reduction='sum')
    bce_loss_fn = nn.BCELoss(reduction='sum')

    cfvae.train()
    surrogate_model.eval()

    for epoch in range(epochs):
        total_loss = 0
        for batch_X, _ in dataloader:
            optimizer.zero_grad()

            recon_x, mu, logvar = cfvae(batch_X)

            # 1. Standard VAE Losses only
            recon_loss = recon_loss_fn(recon_x, batch_X)
            kld_loss = -0.5 * torch.sum(1 + logvar - mu.pow(2) - logvar.exp())

            # 2. Validity Loss
            preds = surrogate_model(recon_x)
            targets = torch.full_like(preds, target_class)
            validity_loss = bce_loss_fn(preds, targets)

            # No ontology losses here
            loss = recon_loss + kld_loss + validity_loss

            loss.backward()
            optimizer.step()

            total_loss += loss.item()

        if (epoch + 1) % 10 == 0:
            print(f"Epoch {epoch+1}/{epochs} | Loss: {total_loss/len(dataloader.dataset):.4f}")

def generate_counterfactual_baseline(cfvae, surrogate_model, ontology_losses, x_orig, immutable_indices=None, target_class=1.0, lr=0.1, iterations=100):
    """
    Generate CF from the baseline CFVAE without ontology losses during optimization.
    We still compute OVS at the end for evaluation purposes.
    """
    cfvae.eval()
    surrogate_model.eval()

    mu, logvar = cfvae.encode(x_orig)
    z = mu.clone().detach().requires_grad_(True)

    optimizer = optim.Adam([z], lr=lr)
    bce = nn.BCELoss()

    for _ in range(iterations):
        optimizer.zero_grad()
        recon = cfvae.decode(z)

        # Enforce immutability
        if immutable_indices:
            mask = torch.ones_like(recon)
            mask[:, immutable_indices] = 0.0
            recon = recon * mask + x_orig * (1.0 - mask)

        # Only validity + proximity, no ontology losses
        pred = surrogate_model(recon)
        target = torch.full_like(pred, target_class)
        validity_loss = bce(pred, target)
        proximity_loss = nn.functional.mse_loss(recon, x_orig)

        loss = validity_loss + proximity_loss
        loss.backward()
        optimizer.step()

    final_cf = cfvae.decode(z).detach()
    if immutable_indices:
        mask = torch.ones_like(final_cf)
        mask[:, immutable_indices] = 0.0
        final_cf = final_cf * mask + x_orig * (1.0 - mask)

    final_pred = surrogate_model(final_cf).detach()
    # We still compute OVS at the end to grade the baseline
    ovs = float(ontology_losses.range_loss(final_cf) + torch.sum(ontology_losses.disjointness_loss(final_cf)))

    return final_cf, final_pred, ovs
