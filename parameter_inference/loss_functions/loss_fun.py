from library import *

"""
Define custom loss functions that can be used for training. However we used standard MSE for evaluation.
"""

class RMSLELoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()
        
    def forward(self, pred, actual):
        return torch.sqrt(self.mse(torch.log(pred + 1), torch.log(actual + 1)))

class LMSELoss(nn.Module):
    def __init__(self):
        super().__init__()
        self.mse = nn.MSELoss()
    def forward(self, pred, actual):
        return self.mse(torch.log(pred + 1), torch.log(actual + 1))
    
class MassRatioLoss(nn.Module):
    def __init__(self, alpha=0.5):
        super(MassRatioLoss, self).__init__()
        self.alpha = alpha
        self.mse = nn.MSELoss()
        
    def forward(self, y_pred, y_true):

        m1_pred, m2_pred = y_pred[:, 0], y_pred[:, 1]
        m1_true, m2_true = y_true[:, 0], y_true[:, 1]
        
        ratio_pred = torch.min(m1_pred, m2_pred) / torch.max(m1_pred, m2_pred)
        ratio_true = torch.min(m1_true, m2_true) / torch.max(m1_true, m2_true)
        
        mass_error = self.mse(y_pred, y_true)
        ratio_error = self.mse(ratio_pred, ratio_true)
        
        return self.alpha * mass_error + (1 - self.alpha) * ratio_error

class WeightedMSELoss(nn.Module):
    def __init__(self, weights = torch.tensor([1.0,1.0,2.0,2.0])):
        
        super().__init__()
        self.register_buffer('weights', weights)
        self.mse = nn.MSELoss(reduction='none')

    def forward(self, outputs, targets):

        elementwise_mse = self.mse(outputs, targets) # no reduction here!!
        weighted_mse = elementwise_mse * self.weights

        mean_batch_mse = torch.mean(elementwise_mse, dim=0) # Shape [num_params]
        loss = torch.sum(mean_batch_mse * self.weights)

        return loss

