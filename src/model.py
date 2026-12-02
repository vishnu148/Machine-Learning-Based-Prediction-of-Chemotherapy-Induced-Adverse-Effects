from pytorch_tabnet.tab_model import TabNetClassifier

def build_model():
    model = TabNetClassifier(
        n_d=16,
        n_a=16,
        n_steps=5,
        gamma=1.5,
        lambda_sparse=1e-4
    )
    return model
