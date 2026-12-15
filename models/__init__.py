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

# Token grid (docs/core-study.md, stage 1): encoder x tokens per second x pooling, everything else as the baseline.
# The baselines (1 token/s, average) are passt_cross, fpasst_cross and beats2_cross; e.g. fpasst_cross_02tps_max.
for _base, _cls in [('passt_cross', PaSSTCross), ('fpasst_cross', FPaSSTCross), ('beats2_cross', Beats2Cross)]:
    for _tps, _tps_name in [(0.2, '_02tps'), (1, ''), (4, '_4tps')]:
        for _pool in ('avg', 'max'):
            if (_tps, _pool) != (1, 'avg'):
                _name = _base + _tps_name + ('_max' if _pool == 'max' else '')
                MODELS[_name] = type(_name, (_cls,), {'tokens_per_second': _tps, 'pool': _pool})

from models.fpasst_cross import (FPaSSTCross2Layer, FPaSSTCross4Heads, FPaSSTCross16Heads,  # noqa: E402
                                  FPaSSTCrossAudioQuery, FPaSSTCrossMaxAgg, FPaSSTCrossSelfAttnNoSkip)
# Stage-2 head variants on T5 (docs/core-study.md)
MODELS.update({
    'fpasst_cross_4heads': FPaSSTCross4Heads,
    'fpasst_cross_16heads': FPaSSTCross16Heads,
    'fpasst_cross_2layer': FPaSSTCross2Layer,
    'fpasst_cross_maxagg': FPaSSTCrossMaxAgg,
    'fpasst_cross_audioq': FPaSSTCrossAudioQuery,
    'fpasst_cross_selfattn_noskip': FPaSSTCrossSelfAttnNoSkip,
})

# BEATs at 4 tokens/s ran out of memory on an L40S with 8 recomputed layers (t7b_4tps, Dec 14); 12 saves ~10 GB
# at about the same speed (docs/models/beats.md benchmark) and does not change the outputs.
MODELS['beats2_cross_4tps'].recompute_layers = MODELS['beats2_cross_4tps_max'].recompute_layers = 12

# Attention pooling (docs/core-study.md, after the grid) on each encoder's best token rate: PaSST 0.2/s, fPaSST 1/s.
MODELS['passt_cross_02tps_attn'] = type('passt_cross_02tps_attn', (PaSSTCross,), {'tokens_per_second': 0.2, 'pool': 'attn'})
MODELS['fpasst_cross_attn'] = type('fpasst_cross_attn', (FPaSSTCross,), {'pool': 'attn'})

# Stage-2 head variants repeated on PaSST's best stage-1 cell (0.2 tokens/s, max pooling; baseline t3_02tps_max),
# e.g. passt_cross_02tps_max_4heads. Same heads as the T5 variants above.
for _suffix in ('4heads', '16heads', '2layer', 'maxagg', 'audioq', 'selfattn_noskip', 'weighted'):
    _name = 'passt_cross_02tps_max_' + _suffix
    MODELS[_name] = type(_name, (PaSSTCross,), {'tokens_per_second': 0.2, 'pool': 'max',
                         'head_class': staticmethod(MODELS['fpasst_cross_' + _suffix].head_class)})
# Same for BEATs' best stage-1 cell (0.2 tokens/s, max pooling; baseline t7b_02tps_max), e.g. beats2_cross_02tps_max_4heads.
for _suffix in ('4heads', '16heads', '2layer', 'maxagg', 'audioq', 'selfattn_noskip', 'weighted'):
    _name = 'beats2_cross_02tps_max_' + _suffix
    MODELS[_name] = type(_name, (MODELS['beats2_cross_02tps_max'],),
                         {'head_class': staticmethod(MODELS['fpasst_cross_' + _suffix].head_class)})
