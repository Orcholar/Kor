"""claude fm's music: a dark orchestra and folk ensemble synthesised from scratch in numpy.

  core.py         DSP, the spectral-frame wavetable engine, ensemble players, compressor
  instruments.py  strings, choir, brass, organ, winds, low reeds, plucked strings, throat singing,
                  hurdy-gurdy, jaw harp, drums
  compose.py      modes, voice-led harmony, ostinati, motif melodies, grooves, four styles
  mix.py          stage, rooms, fire, master bus, and the bar-by-bar Composer used by the audio engine
"""

from .core import SR
from .mix import Composer

__all__ = ["SR", "Composer"]
