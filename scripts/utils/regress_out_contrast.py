from sklearn.base import BaseEstimator, TransformerMixin
import numpy as np

class RegressOutContrast(BaseEstimator, TransformerMixin):

    def fit(self, X, y=None):   # we could not figure out where n_sensors fit and couldn't match it to our data.
                                # so we just defined it as meg = X[:, :-1] with the -1 in the end
                                # This is because the contrast is appended as the last column in our X matrices

        # Separate MEG and contrast
        meg = X[:, :-1]
        contrast = X[:, -1]

        # Design matrix
        self.X_design_ = np.column_stack([
            np.ones(len(contrast)),
            contrast
        ])

        # Fit regression using TRAINING data only
        self.beta_ = np.linalg.lstsq(
            self.X_design_,
            meg,
            rcond=None
        )[0]

        return self

    def transform(self, X):

        # Separate MEG and contrast
        meg = X[:, :-1]
        contrast = X[:, -1]

        # Design matrix for these trials
        X_design = np.column_stack([
            np.ones(len(contrast)),
            contrast
        ])

        # Predicted MEG using the training coefficients
        meg_hat = X_design @ self.beta_

        # Remove contrast-related activity
        meg_residuals = meg - meg_hat

        return meg_residuals


class PrintShape(BaseEstimator, TransformerMixin):

    def __init__(self, name=""):
        self.name = name
        self.print_indexes=[0]
        self.i = 0


    def fit(self, X, y=None):
        return self

    def transform(self, X):
        
        if self.i in self.print_indexes:
            print(f"{self.name}: X shape = {X.shape}")
        self.i += 1


        return X