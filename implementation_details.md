# Semantic Counterfactual Generation

## 1. Dataset and Model Overview

We used a subset of the MIMIC-IV dataset, the query used for the subset can be found in the folder `sources/subset_computation.sql` which was run on Google Big Query. This was used to train an Explainable Boosting Machine (EBM) to predict the need for vasopressors in ICU patients and if a patient needed a ventilator based on the observations for the past 48hrs. The trained EBM serves as our ground-truth model for generating counterfactual explanations. We then implemented the Semantic Counterfactual Explanation (SCE) framework, which consists of three main components: the surrogate model, the ontology engine, and the optimization loop. Finally, we evaluated our SCE framework against the baseline DiCE-ML library using a comprehensive set of metrics mentioned in [Nagesh et al. 2023 (*Explaining a machine learning decision to physicians via counterfactuals*)](http://proceedings.mlr.press/v209/nagesh23a/nagesh23a.pdf).

We extened the existing DiCE-ML framework by implementing a custom `SCEDiCEEngine` that incorporates the ontological constraints directly into the optimization process. The loss function for 2 of the axioms (Range and Disjointness) was implemented as differentiable functions. The surrogate model was trained to mimic the EBM's decision boundary, allowing us to utilize gradient-based optimization to find optimal counterfactual transitions.


---

## 2. Model Architecture: The Surrogate Approach
*(Implementation: `src/train_models.py`)*

The primary ground-truth classifier is an **Explainable Boosting Machine (EBM)**. EBMs are highly interpretable generalized additive models, making them ideal for healthcare. 

However, EBMs are tree-based and **non-differentiable**, making gradient-based counterfactual search impossible. To bridge this gap, we train an **MLP Surrogate Model**. The MLP is trained to closely mimic the EBM's decision boundary. Because the MLP is fully differentiable, we can pass gradients backward from the target class prediction all the way to the input patient features ($x'$), allowing us to utilize Adam optimization to find optimal counterfactual transitions.

---

## 3. The Ontology Engine: Encoding Clinical Axioms
*(Implementation: `src/ontology_engine.py`)*

We parsed medical ontologies (via owlready2 from SNOMED/CMO subsets) and stored the axioms related to range and disjointness and stored them in a json file using which we computed the loss functions. The loss functions are defined below. We wrote some of the disjointness properties manually as of now, we plan on making a pipeline in the near future.

### A. Range Loss ($L_{range}$)
Limits continuous features to absolute physiological bounds extracted from the ontology. It uses a piecewise ReLU formulation:
$$L_{range}(x') = \sum \left[ ReLU(l_i - x'_i)^2 + ReLU(x'_i - u_i)^2 \right]$$

### B. Disjointness Loss ($L_{disjoint}$)
This is the framework's primary defense against impossible states. If a patient cannot physiologically be in State A and State B simultaneously, we apply a penalty. 
First, we calculate a fuzzy **Membership Function** $\mu_C(x')$ for a clinical state using a scaled Sigmoid product:
$$\mu_C(x') = \prod_{k=1}^{K} \sigma(\beta \cdot s_k(x'_k - \theta_k))$$
*(Where $\theta$ is the threshold, $s_k$ is the direction, and $\beta$ controls sharpness).*

We then compute the disjointness penalty by measuring the overlap of mutually exclusive states:
$$L_{disjoint}(x') = \sum \mu_A(x') \cdot \mu_B(x')$$
If the optimizer pushes a patient into an intersection of incompatible states, the loss spikes, forcing the gradient back into realistic physiological bounds.

---

## 4. The SCE Optimization Loop
*(Implementation: `src/dice_engine.py`)*

The custom `SCEDiCEEngine` orchestrates the counterfactual generation using a multi-objective loss function:
$$Loss = w_1 L_{validity} + w_2 L_{proximity} + w_3 L_{diversity} + w_4 L_{range} + w_5 L_{disjoint}$$

### Intuition: Inverse MAD Proximity Weighting
In early iterations, the Proximity loss ($L_1$ distance) penalized all feature changes equally. We updated this to align with state-of-the-art methodology by introducing **Inverse Median Absolute Deviation (MAD) Weighting**. 

**Why?** Clinical features have drastically different variances. A shift of 0.5 in pH is massive, whereas a shift of 0.5 in Heart Rate is negligible. By weighting the $L_1$ distance penalty by the Inverse MAD of the training distribution, the engine aggressively penalizes changes to tightly bound features while allowing more flexible features to shift. This guarantees highly realistic and sparse perturbations.

### Loss Convergence
As seen in the convergence trace below, the optimizer successfully minimizes the ontological violations (range and disjointness) while driving the prediction toward the target class.

![Loss Convergence Example](report/loss_convergence_y_vaso_patient_30984.png)

---

## 5. Evaluation & Comparison Against DiCE
*(Implementation: `src/main.py` & `validate.py`)*

To rigorously evaluate our SCE framework against the baseline DiCE-ML library, we adopted the evaluation metrics laid out in **Nagesh et al. 2023** (*Explaining a machine learning decision to physicians via counterfactuals*).

### The Metrics
1. **Validity:** Did the counterfactual successfully cross the decision boundary?
2. **Plausibility (KDE Log-Likelihood):** We fit a Gaussian Kernel Density Estimator (KDE) to the training data. A higher log-likelihood means the generated CF resides closely on the true data manifold (i.e., it looks like a real patient).
3. **Proximity ($L_1$/$L_2$):** Total magnitude of physiological changes.
4. **Sparsity:** Total number of features altered.
5. **Ontological Violation Score (OVS):** The final cumulative sum of the Range and Disjointness losses. A score of 0 means the CF is perfectly compliant with all clinical axioms, while a higher score indicates more severe violations.

### Results
We generated a visual comparative analysis mapping out the superiority of the SCE framework:

![Comparative Output Table](report/comparison_table.png)

![Validation Distributions](report/validation_results.png)

Excluding the Ontological Validation score the rest of the metrics were taken from the paper. We further plan on
testing with the Variational Autoencoder model that is mentioned in the paper.
