"""Signal generators."""

from .base import Signal
from .dow_theory import DowTheoryTrend
from .momentum import EWMACrossover, TimeSeriesMomentum

__all__ = ["Signal", "TimeSeriesMomentum", "EWMACrossover", "DowTheoryTrend"]
