import numpy as np

class CounterfactualGenerator:
    def __init__(self):
        # Define feature indices for the "Manifold"
        self.mutable_indices = ['income', 'savings', 'debt']
        self.immutable_indices = ['education_level', 'gender']

    def loss_function(self, original, perturbed, target_prob):
        """
        Guided Perturbation Loss: 
        L = Distance(x, x') + Validity(x') + Manifold_Penalty(x')
        """
        dist = np.linalg.norm(original - perturbed)
        # Simplified placeholder for manifold/validity
        return dist 

    def get_diverse_recourse(self, applicant_data):
        """
        Generates multiple paths (Sparsity Optimization)
        """
        paths = []
        
        # Path A: Focusing on Income (Sparsity = 1)
        paths.append({
            "path_type": "Income Increase",
            "changes": {"income": applicant_data['income'] * 1.25},
            "cost": 0.4
        })
        
        # Path B: Focusing on Debt Reduction (Sparsity = 1)
        paths.append({
            "path_type": "Debt Management",
            "changes": {"debt": applicant_data['debt'] * 0.7},
            "cost": 0.3
        })
        
        return paths



import numpy as np

class CreditRLAgent:
    def __init__(self, scorer, manifold_check, mutable_indices):
        self.scorer = scorer             # Pre-trained XGBoost/RF
        self.manifold = manifold_check   # KNN/LOF logic
        self.mutable_indices = mutable_indices
        self.step_size = 0.05            # Percentage to change a feature

    def get_reward(self, x_new, x_old, is_approved):
        """
        Reward Function:
        +100 for Approval
        -10 for being an outlier (Manifold)
        -1 for each step taken (Sparsity/Effort)
        """
        if not self.manifold.is_realistic(x_new):
            return -10 
        
        reward = -1 # Constant penalty for time/effort
        if is_approved:
            reward += 100
        return reward

    def step(self, state, action_idx, direction):
        """
        Action: (feature_index, direction [-1, 1])
        """
        new_state = state.copy()
        # Scale the change relative to the feature's range
        new_state[action_idx] += direction * self.step_size * state[action_idx]
        
        # Check Scorer
        pred = self.scorer.predict([new_state])[0]
        is_approved = (pred == "Approved")
        
        reward = self.get_reward(new_state, state, is_approved)
        return new_state, reward, is_approved

import numpy as np

class MultiPropertyGenerator:
    # This now correctly accepts: self, scorer, manifold, feature_names, and mutable_indices
    def __init__(self, scorer, manifold, feature_names=None, mutable_indices=[0, 1, 2]):
        self.scorer = scorer
        self.manifold = manifold
        self.feature_names = feature_names
        self.mutable_indices = mutable_indices

    def _is_approved(self, x):
        # Safety check for model loading
        if self.scorer is None: return False
        return self.scorer.predict(x.reshape(1, -1))[0] == 1

    def _is_realistic(self, x):
        # Safety check for manifold loading
        if self.manifold is None: return True 
        return self.manifold.predict(x.reshape(1, -1))[0] == 1

    def run_guided_perturbation(self, x_orig):
        """Algorithm 1: Greedy Search"""
        x_cf = x_orig.copy()
        for idx in self.mutable_indices:
            candidate = x_orig.copy()
            # Adjust based on feature type: Income/Savings up, Debt down
            modifier = 1.3 if idx != 1 else 0.7 
            candidate[idx] *= modifier
            
            if self._is_approved(candidate) and self._is_realistic(candidate):
                return candidate
        return x_orig

    def run_rl_agent(self, x_orig):
        """Algorithm 2: RL Agent"""
        x = x_orig.copy()
        for _ in range(50):
            if self._is_approved(x): break
            idx = np.random.choice(self.mutable_indices)
            step = x_orig[idx] * 0.05
            direction = 1 if idx != 1 else -1
            
            next_step = x.copy()
            next_step[idx] += direction * step
            if self._is_realistic(next_step):
                x = next_step
        return x