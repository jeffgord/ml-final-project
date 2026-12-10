import torch

from models.beats2_cross import Beats2Cross
from models.beats2_dual import Beats2Dual
from models.beats_cross import BeatsCross
from models.beats_dual import BeatsDual
from models.calvet import CalvetWindows
from models.fpasst_cross import (FPaSSTCross, FPaSSTCrossNoTime, FPaSSTCrossNoTime2Layer,
                                  FPaSSTCrossNoTime5tps, FPaSSTCrossNoTimeAug)
from models.fpasst_dual import FPaSSTDual, FPaSSTDualAug
from models.passt_cross import PaSSTCross
from models.primus import Primus, load_salsa_checkpoint

# name -> model class; add each new model here.
MODELS = {
    'beats_dual': BeatsDual,
    'beats_cross': BeatsCross,
    'beats2_dual': Beats2Dual,
    'beats2_cross': Beats2Cross,
    'primus': Primus,
    'calvet_windows': CalvetWindows,
    'passt_cross': PaSSTCross,
    'fpasst_dual': FPaSSTDual,
    'fpasst_cross': FPaSSTCross,
    'fpasst_cross_notime': FPaSSTCrossNoTime,
    'fpasst_dual_aug': FPaSSTDualAug,
    'fpasst_cross_notime_aug': FPaSSTCrossNoTimeAug,
    'fpasst_cross_notime_5tps': FPaSSTCrossNoTime5tps,
    'fpasst_cross_notime_2layer': FPaSSTCrossNoTime2Layer,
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
