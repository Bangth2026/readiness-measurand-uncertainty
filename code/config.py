"""Paths used by every analysis script. Set them with environment variables or edit the defaults below.
READINESS_DATA: folder holding raw/corr/skill_builder_data_corrected.csv (ASSISTments 2009 corrected),
                full/assist2017_full.csv and full/algebra2005_full.csv (see README for how these are obtained).
READINESS_OUT:  folder where intermediate results (*.npz, *.pkl) are written."""
import os
HERE = os.path.dirname(os.path.abspath(__file__))
DATA = os.environ.get('READINESS_DATA', os.path.join(HERE, '..', 'data'))
OUT = os.environ.get('READINESS_OUT', os.path.join(HERE, '..', 'out'))
FIG = os.environ.get('READINESS_FIG', os.path.join(HERE, '..', 'figures'))
os.makedirs(OUT, exist_ok=True)
