"""
This module provides coordinate transformations relevant to geospace modeling.
Many of these transformations are wrappers to external C or Fortran libraries, 
using the NumPy vectorize() method to handle ndarray inputs when appropriate.

Note:
    This module is stripped down to only stuff that is currently used in kaipy.
    The few remaining routines only wrap spacepy.
    
    #K: Ripped out everything

Functions:
    x, y, z = SMtoGSM(x, y, z, dateTime)
        Convert from solar magnetic to geocentric solar magnetospheric coordinates.
        
    x, y, z = GSMtoSM(x, y, z, dateTime)
        Convert from geocentric solar magnetospheric to solar magnetic coordinates.
        
    x, y, z = GSEtoGSM(x, y, z, dateTime)
        Convert from geocentric solar ecliptic to geocentric magnetospheric coordinates.
"""

import os
import multiprocessing
from concurrent.futures import ProcessPoolExecutor
import numpy as np
import datetime
from spacepy.coordinates import Coords
from spacepy.time import Ticktock
from spacepy import ctrans

NPROC = 2  # max worker processes for TransformCache (capped by available CPUs)

def _build_matrices(dates):
    """[GSE_GSM, GSM_SM] matrices per date, built exactly as spacepy's Coords.convert does."""
    out = np.empty((len(dates), 2, 3, 3))
    ticks = Ticktock(list(dates))
    for i in range(len(dates)):
        ct = ctrans.CTrans(ticks[i])
        ct.calcCoreTransforms()
        ct.calcMagTransforms()
        ct.convert(np.zeros(3), 'GSE', 'GSM')  # composes and stores GSE_GSM
        out[i] = ct['Transform']['GSE_GSM'], ct['Transform']['GSM_SM']
    return out

class TransformCache(object):
    """Builds spacepy's per-time transforms (~10 ms each) once per timestamp and reuses them."""
    def __init__(self):
        self._mats = {}

    def rotate(self, dates, key, x, y, z, inverse=False):
        """Rotate (x,y,z) by the 'GSE_GSM' or 'GSM_SM' matrix at each date; returns 1-D arrays."""
        dates = [dates] if isinstance(dates, datetime.datetime) else list(dates)
        missing = list(dict.fromkeys(d for d in dates if d not in self._mats))
        if missing:
            nproc = min(NPROC, len(os.sched_getaffinity(0)), len(missing) // 100)
            if nproc > 1:
                chunks = [list(c) for c in np.array_split(np.array(missing, dtype=object), nproc * 4)]
                with ProcessPoolExecutor(nproc, mp_context=multiprocessing.get_context('fork')) as ex:
                    mats = np.concatenate(list(ex.map(_build_matrices, chunks)))
            else:
                mats = _build_matrices(missing)
            self._mats.update(zip(missing, mats))
        M = np.array([self._mats[d][0 if key == 'GSE_GSM' else 1] for d in dates])
        if inverse:
            M = M.transpose(0, 2, 1)
        v = np.column_stack((np.atleast_1d(x), np.atleast_1d(y), np.atleast_1d(z)))
        out = np.einsum('nij,nj->ni', M, v)
        return out[:, 0], out[:, 1], out[:, 2]

def SMtoGSM(x, y, z, ut):
    """
    Convert coordinates from Solar Magnetic (SM) system to Geocentric Solar Magnetospheric (GSM) system.

    Parameters:
        x (float): The x-coordinate in SM system.
        y (float): The y-coordinate in SM system.
        z (float): The z-coordinate in SM system.
        ut (datetime.datetime): The Universal Time (UT) for the conversion.

    Returns:
        tuple: A tuple containing the x, y, and z coordinates in GSM system.

    Examples:
        >>> SMtoGSM(1, 2, 3, datetime.datetime(2009, 1, 27, 0, 0, 0))
        (-0.126..., 2.0, 3.159...)
    """
    # Adapting code from scutils:convertGameraVec
    fromSys = 'SM'
    fromType = 'car'
    toSys = 'GSM'
    toType = 'car'

    invec = Coords(np.column_stack((x, y, z)), fromSys, fromType, use_irbem=False)
    invec.ticks = Ticktock(ut)
    outvec = invec.convert(toSys, toType)

    return outvec.x, outvec.y, outvec.z


def GSMtoSM(x, y, z, ut):
    """
    Convert coordinates from GSM (Geocentric Solar Magnetospheric) system to SM (Solar Magnetic) system.

    Parameters:
        x (float): The x-coordinate in GSM system.
        y (float): The y-coordinate in GSM system.
        z (float): The z-coordinate in GSM system.
        ut (datetime.datetime): The universal time.

    Returns:
        tuple: A tuple containing the converted x, y, and z coordinates in SM system.

    Examples:
        >>> GSMtoSM(1, 2, 3, datetime.datetime(2009, 1, 27, 0, 0, 0))
        (1.997..., 2.0, 2.451...)
    """
    # Adapting code from scutils:convertGameraVec
    fromSys = 'GSM'
    fromType = 'car'
    toSys = 'SM'
    toType = 'car'

    invec = Coords(np.column_stack((x, y, z)), fromSys, fromType, use_irbem=False)
    invec.ticks = Ticktock(ut)
    outvec = invec.convert(toSys, toType)

    return outvec.x, outvec.y, outvec.z



def GSEtoGSM(x, y, z, ut):
    """
    Convert coordinates from GSE (Geocentric Solar Ecliptic) to GSM (Geocentric Solar Magnetospheric) system.

    Args:
        x (float): X-coordinate in GSE system.
        y (float): Y-coordinate in GSE system.
        z (float): Z-coordinate in GSE system.
        ut (datetime.datetime): Universal Time (UT) for the conversion.

    Returns:
        tuple: A tuple containing the converted X, Y, and Z coordinates in GSM system.

    Examples:
        >>> GSEtoGSM(1, 2, 3, datetime.datetime(2009, 1, 27, 0, 0, 0))
        (0.9999999999999998, 0.5403023058681398, 3.564718122410546)

    Note:
        This function adapts code from scutils:convertGameraVec.
    """
    # Adapting code from scutils:convertGameraVec
    fromSys = 'GSE'
    fromType = 'car'
    toSys = 'GSM'
    toType = 'car'

    invec = Coords(np.column_stack((x, y, z)), fromSys, fromType, use_irbem=False)
    invec.ticks = Ticktock(ut)
    outvec = invec.convert(toSys, toType)

    if len(outvec.x) > 1:
        return outvec.x, outvec.y, outvec.z
    else:
        return outvec.x[0], outvec.y[0], outvec.z[0]



