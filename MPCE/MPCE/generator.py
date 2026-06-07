import numpy as np

class MultiPropertyCF:
    def __init__(self, model, autoencoder):
        self.model = model
        self.ae = autoencoder
        self.mutable_features = ['income', 'savings', 'debt']

    def manifold_constraint(self, x_prime):
        """Check if the counterfactual is realistic."""
        reconstruction = self.ae.predict(x_prime)
        error = np.linalg.norm(x_prime - reconstruction)
        return error < 0.1  # Threshold for 'realistic' data

    def generate_diverse_paths(self, original_data):
        paths = []
        
        # --- PATH A: Gradient-Based (Guided Perturbation) ---
        # Focuses on the mathematically 'closest' point
        path_a = self._run_gradient_search(original_data, sparsity_weight=0.1)
        if self.manifold_constraint(path_a):
            paths.append({"type": "Mathematical Shortest Path", "changes": path_a})

        # --- PATH B: RL Agent (Actionable Recourse) ---
        # Focuses on 'low-cost' human actions (e.g., small income boost)
        path_b = self._run_rl_agent(original_data, reward_type="low_effort")
        if self.manifold_constraint(path_b):
            paths.append({"type": "User-Friendly Path", "changes": path_b})

        return paths

    def _run_gradient_search(self, x, sparsity_weight):
        # Placeholder: logic to minimize L(x, x') using SGD
        return {"income": x['income'] + 5000}

    def _run_rl_agent(self, x, reward_type):
        # Placeholder: RL agent picks actions to maximize reward
        return {"debt": x['debt'] - 2000, "savings": x['savings'] + 1000}