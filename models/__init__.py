import torch

from models.beats import BeatsDual, CalvetBeats
from models.calvet import CalvetWindows
from models.calvet_fpasst import (CalvetFPaSST, CalvetFPaSSTNoTime, CalvetFPaSSTNoTime2Layer,
                                  CalvetFPaSSTNoTime5tps, CalvetFPaSSTNoTimeAug)
from models.fpasst_dual import FPaSSTDual, FPaSSTDualAug
from models.primus import Primus, load_salsa_checkpoint

# name -> model class; add each new model here.
MODELS = {
    'beats_dual': BeatsDual,
    'calvet_beats': CalvetBeats,
    'primus': Primus,
    'calvet_windows': CalvetWindows,
    'fpasst_dual': FPaSSTDual,
    'calvet_fpasst': CalvetFPaSST,
    'calvet_fpasst_notime': CalvetFPaSSTNoTime,
    'fpasst_dual_aug': FPaSSTDualAug,
    'calvet_fpasst_notime_aug': CalvetFPaSSTNoTimeAug,
    'calvet_fpasst_notime_5tps': CalvetFPaSSTNoTime5tps,
    'calvet_fpasst_notime_2layer': CalvetFPaSSTNoTime2Layer,
}


def load_model(name, path):
    """Builds model `name` and loads a state dict saved with torch.save(model.state_dict(), path)."""
    model = MODELS[name]()
    model.load_state_dict(torch.load(path, map_location='cpu'))
    return model


def load_salsa(path):
    """salsa's released passt_roberta.ckpt, as Primus (T1's architecture)."""
    model = Primus()
    load_salsa_checkpoint(model, path)
    return model
