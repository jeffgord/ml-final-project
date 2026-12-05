import torch

from models.dual_encoder import DualEncoder, load_salsa_checkpoint

# name -> model class; add each new model here.
MODELS = {
    'dual_encoder': DualEncoder,
}


def load_model(name, path):
    """Builds model `name` and loads a state dict saved with torch.save(model.state_dict(), path)."""
    model = MODELS[name]()
    model.load_state_dict(torch.load(path, map_location='cpu'))
    return model


def load_salsa(path):
    """salsa's released passt_roberta.ckpt, as a DualEncoder."""
    model = DualEncoder()
    load_salsa_checkpoint(model, path)
    return model
