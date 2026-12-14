"""The rupture a ShakeMap is made for."""

from __future__ import annotations

import math
from dataclasses import dataclass

import numpy as np

from oq_wrapper import constants
from qcore import grid

TECT_TYPES = {
    "Crustal": constants.TectType.ACTIVE_SHALLOW,
    "Undetermined": constants.TectType.ACTIVE_SHALLOW,
    "Interface": constants.TectType.SUBDUCTION_INTERFACE,
    "Slab": constants.TectType.SUBDUCTION_SLAB,
    "Outer-rise": constants.TectType.SUBDUCTION_SLAB,
}


@dataclass
class Source:
    """
    Rupture of the event, one or more planes.

    Attributes
    ----------
    mag : float
        Magnitude
    hyp_lat, hyp_lon, hyp_depth : float
        Hypocentre, degrees and km
    strike, dip, rake : float
        Orientation of the first plane, degrees
    length, width : float
        Total length along strike and width down dip of the first plane, km
    ztor, zbot : float
        Depth to the top and bottom of the rupture, km
    corners : np.ndarray
        (n planes, 4, 3) plane corners as lat, lon, depth (m), in the flatfile order
    tect_class : str
        NZGMDB tectonic class (Crustal, Interface, Slab, ...)
    """

    mag: float
    hyp_lat: float
    hyp_lon: float
    hyp_depth: float
    strike: float
    dip: float
    rake: float
    length: float
    width: float
    ztor: float
    zbot: float
    corners: np.ndarray
    tect_class: str

    @classmethod
    def from_hypocentre(
        cls,
        lat: float,
        lon: float,
        depth: float,
        mag: float,
        strike: float = 0.0,
        dip: float = 90.0,
        rake: float = 0.0,
        tect_class: str = "Crustal",
    ):
        """
        A single plane centred on the hypocentre, sized by Wells & Coppersmith (1994).

        For events without a finite fault: the subsurface rupture length and down-dip width
        come from the magnitude (all slip types), and the plane is kept below the surface.

        Parameters
        ----------
        lat, lon : float
            Hypocentre, degrees
        depth : float
            Hypocentre depth, km
        mag : float
            Magnitude
        strike, dip, rake : float, optional
            Plane orientation, degrees (vertical strike-slip by default)
        tect_class : str, optional
            NZGMDB tectonic class, by default Crustal

        Returns
        -------
        Source
            The rupture
        """
        length = 10 ** (-2.44 + 0.59 * mag)
        width = 10 ** (-1.01 + 0.32 * mag)
        sin_dip, cos_dip = math.sin(math.radians(dip)), math.cos(math.radians(dip))
        ztor = max(0.0, depth - width * sin_dip / 2)
        zbot = ztor + width * sin_dip
        corners = grid.grid_corners(
            np.array([lat, lon]),
            strike,
            (strike + 90) % 360,
            ztor,
            zbot,
            length,
            # Surface projected width, a small one for vertical planes
            max(width * cos_dip, 1e-4),
        )
        return cls(
            mag=mag,
            hyp_lat=lat,
            hyp_lon=lon,
            hyp_depth=depth,
            strike=strike,
            dip=dip,
            rake=rake,
            length=length,
            width=width,
            ztor=ztor,
            zbot=zbot,
            corners=np.asarray(corners, dtype=float)[None],
            tect_class=tect_class,
        )

    @property
    def tect_type(self):
        """
        OpenQuake tectonic type of the event (active shallow when unknown).

        Returns
        -------
        constants.TectType
            The tectonic type
        """
        return TECT_TYPES.get(self.tect_class, constants.TectType.ACTIVE_SHALLOW)
