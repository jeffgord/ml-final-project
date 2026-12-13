import torch

from models.beats2_cross import Beats2Cross
from models.beats2_dual import Beats2Dual
from models.beats_cross import BeatsCross
from models.beats_dual import BeatsDual
from models.calvet import CalvetWindows
from models.fpasst_cross import (FPaSSTCross, FPaSSTCrossNoTime, FPaSSTCrossNoTime2Layer,
                                  FPaSSTCrossNoTime5tps, FPaSSTCrossNoTimeAug, FPaSSTCrossWeighted)
from models.fpasst_dual import FPaSSTDual, FPaSSTDualAug
from models.passt_cross import (PaSSTCross, PaSSTCross1Row, PaSSTCross2Layer, PaSSTCross2Rows, PaSSTCross2Tps,
                                 PaSSTCross4Heads, PaSSTCross8Rows, PaSSTCross16Heads, PaSSTCrossHalfTps,
                                 PaSSTCrossNoTime, PaSSTCrossWeighted, PaSSTCrossWindows)
from models.primus import Primus, PrimusPatchMean, load_salsa_checkpoint

# name -> model class; add each new model here.
MODELS = {
    'beats_dual': BeatsDual,
    'beats_cross': BeatsCross,
    'beats2_dual': Beats2Dual,
    'beats2_cross': Beats2Cross,
    'primus': Primus,
    'primus_patchmean': PrimusPatchMean,
    'calvet_windows': CalvetWindows,
    'passt_cross': PaSSTCross,
    'passt_cross_notime': PaSSTCrossNoTime,
    'passt_cross_1row': PaSSTCross1Row,
    'passt_cross_2rows': PaSSTCross2Rows,
    'passt_cross_8rows': PaSSTCross8Rows,
    'passt_cross_05tps': PaSSTCrossHalfTps,
    'passt_cross_2tps': PaSSTCross2Tps,
    'passt_cross_4heads': PaSSTCross4Heads,
    'passt_cross_16heads': PaSSTCross16Heads,
    'passt_cross_2layer': PaSSTCross2Layer,
    'passt_cross_windows': PaSSTCrossWindows,
    'passt_cross_weighted': PaSSTCrossWeighted,
    'fpasst_dual': FPaSSTDual,
    'fpasst_cross': FPaSSTCross,
    'fpasst_cross_weighted': FPaSSTCrossWeighted,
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

from models.fpasst_cross import FPaSSTCrossOrder  # noqa: E402  order-aware T5 head
MODELS['fpasst_cross_order'] = FPaSSTCrossOrder

from models.fpasst_cross import FPaSSTCrossSelfAttn  # noqa: E402  T5 with self-attention among audio-refined words
MODELS['fpasst_cross_selfattn'] = FPaSSTCrossSelfAttn
