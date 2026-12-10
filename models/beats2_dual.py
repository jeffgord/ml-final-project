"""T6 with the faster BEATs encoder (models/beats2.py); otherwise identical to models/beats_dual.py."""
from models.beats2 import Beats2Encoder
from models.beats_dual import BeatsDual
from models.dual_encoder import DualEncoder


class Beats2Dual(BeatsDual):
    def __init__(self):
        DualEncoder.__init__(self, Beats2Encoder())  # skips BeatsDual.__init__, which would load the slow encoder
