
#Standard modules

# Third-party modules
import h5py as h5
import numpy as np
from typing import List
import scipy.special as sp
from dataclasses import dataclass
import datetime
import warnings

# Kaipy modules
import kaipy.kdefs as kd
import kaipy.kaiTools as kt
import kaipy.kaiH5 as kh5

import kaipy.raiju.lambdautils.AlamParams as aP

dim = {"THETA": 0,
       "PHI": 1}

topo = {"OPEN" : 0,
        "CLOSED" : 1}

domain = {"INACTIVE" : -1,
          "BUFFER" : 0,
          "ACTIVE" : 1}

flavs_s = {"PSPH" : 0,  # Flav dict, lookup by string name
           "HOTE" : 1,
           "HOTP" : 2}
#flavs_n = bidict(flavs_s).inv  # Flav dict, lookup by index
flavs_n = {0 : "PSPH",
           1 : "HOTE",
           2 : "HOTP"}

spcs_s = {"IDK": 0,
          "ELE": 1,
          "H+" : 2,
          "O+" : 3}
spcs_n = {0: "IDK",
          1: "ELE",
          2: "H+" ,
          3: "O+" }

#------
# Containers
#------

class SpeciesInfo(object):
    """Container for RAIJU species/flavor information
    """

    def __init__(self, grp: h5.Group):
        """
        Args:
            grp: .h5 "Species" group to read from
        """
        att = grp.attrs
        self.N        = att['N']
        self.flav     = att['flav']
        self.spcType  = att['spcType']
        self.kStart   = att['kStart']
        self.kEnd     = att['kEnd']+1
        self.numNuc_p = att['numNuc_p']
        self.numNuc_n = att['numNuc_n']
        self.amu      = att['amu']
        self.q        = att['q']
        self.alami    = grp['alami'][:]
        self.alamc    = 0.5*(self.alami[1:] + self.alami[:-1])

class RAIJUInfo(kh5.H5Info):
    """Extends H5Info to grab RAIJU-specific info
    """

    species: SpeciesInfo

    def __init__(self, h5fname, noSubsec=True, useTAC=True, useBars=True):
        super().__init__(h5fname, noSubsec, useTAC=useTAC, useBars=useBars)
        
        self.species = []
        with h5.File(h5fname) as f5:
            self.isRestart = self._checkIsRestart(f5)
            
            # Spatial info
            if not self.isRestart:
                Ni_corner, Nj_corner = getVar(f5, 'X').shape
                self.Ni = Ni_corner - 1
                self.Nj = Nj_corner - 1
            else:
                Ni_corner = getVar(f5, 'ShellGrid/theta').shape[0]
                Nj_corner = getVar(f5, 'ShellGrid/phi').shape[0]
                self.Ni = Ni_corner - 1
                self.Nj = Nj_corner - 1
                

            # Species things
            for spc_key in f5['Species'].keys():
                self.species.append(SpeciesInfo(f5['Species'][spc_key]))
            self.nSpc = len(self.species)
            self.Nk = 0
            for s in self.species: self.Nk += s.N
            
            # Planet info
            self.planetInfo = {}
            if 'Planet' in f5.keys():
                for k in f5['Planet'].attrs.keys():
                    v = f5['Planet'].attrs[k]
                    if isinstance(v, bytes):
                        v = v.decode('utf-8')
                    self.planetInfo[k] = v

    def getSpcFromFlav(self, flav: int) -> SpeciesInfo:
        """
        Retrieve SpeciesInfo from this RAIJUInfo object corresponding to provided flav value
        """
        idx = spcIdx(self.species, flav)
        if idx == None:
            return None
        return self.species[idx]
    

    def getStepIdxFromTime(self, time:float):
        return np.abs(time - self.times).argmin()
    

    def getStepIdxFromUT(self, UT:datetime.datetime):
        return np.abs(UT - self.UTs).argmin()
    

    def _checkIsRestart(self, f5: h5.File) -> bool:
        """
        Internal helper to determine if we are being asked to read a raiju restart file
        """
        return (self.Nt == 0 and 'State' in f5.keys())


class RAIGridData(object):
    """
    Container for RAIJU grid info
    """
    def __init__(self, raiI: RAIJUInfo, startStep=None):

        self.raiI = raiI
        
        self.getIonoGrid()
        
        if startStep == None:
            self.hasStepGrid = False
        else:
            self.getEqGrid(startStep)
            self.hasStepGrid = True

    def getIonoGrid(self):
        with h5.File(self.raiI.fname) as f5:
            self.nGhosts_n = f5['Grid/ShellGrid'].attrs['nGhosts_n']
            self.nGhosts_s = f5['Grid/ShellGrid'].attrs['nGhosts_s']
            self.nGhosts_e = f5['Grid/ShellGrid'].attrs['nGhosts_e']
            self.nGhosts_w = f5['Grid/ShellGrid'].attrs['nGhosts_w']
            self.ionoTh_ghosts = f5['Grid/ShellGrid']['theta'][:]
            self.ionoPh_ghosts = f5['Grid/ShellGrid']['phi'  ][:]
            self.ionoTh = self.ionoTh_ghosts[self.nGhosts_n:-self.nGhosts_s]
            self.ionoPh = self.ionoPh_ghosts[self.nGhosts_w:-self.nGhosts_e]
            self.ionoTh_cc = kt.to_center1D(self.ionoTh)
            self.ionoPh_cc = kt.to_center1D(self.ionoPh)
            self.ionoTh_deg = self.ionoTh*180/np.pi
            self.ionoPh_deg = self.ionoPh*180/np.pi
            self.ionoTh_deg_cc = kt.to_center1D(self.ionoTh_deg)
            self.ionoPh_deg_cc = kt.to_center1D(self.ionoPh_deg)

    def getEqGrid(self, stepIdx: int):
        self.eqStepIdx = stepIdx
        with h5.File(self.raiI.fname) as f5:
            s5 = f5[self.raiI.stepStrs[stepIdx]]
            self.xmin = getVar(s5, 'xmin')
            self.ymin = getVar(s5, 'ymin')
            self.zmin = getVar(s5, 'zmin')
            self.xmin_cc = kt.to_center2D(self.xmin)
            self.ymin_cc = kt.to_center2D(self.ymin)
            self.zmin_cc = kt.to_center2D(self.zmin)

    def wipeStepInfo(self):
        if not self.hasStepGrid:
            return
        else:
            self.hasStepGrid = False
            self.eqStepIdx = None
            self.xmin = None
            self.ymin = None
            self.zmin = None
            

@dataclass
class RAIInterpPntWgt:
    i0: int
    j0: int
    idxTh: np.ndarray  # 3-element
    idxPh: np.ndarray  # 3-element
    wgtTh: np.ndarray  # 3-element
    wgtPh: np.ndarray  # 3-element
        

#------
# Data handlers
#------

def getVar(grp: h5.File | h5.Group, varName: str, mask:bool=None, broadcast_dims=None, missing="raise",default=None) -> np.ndarray:
    """ Get vars from h5 file this way so that we're sure everyone agrees on type and shape

    Args:
        grp: file/group to get data from
        varName: variable name, can include group relative to grp, e.g. "Step#X/Pressure"
        mask: Mask to apply to variable. Expected to be same grid centering as var
        broadcast_dims: arg to np.broadcast_to to apply 2D max to >2D vars, e.g. (2,) for etas, Pressure, etc 

    Returns:
        np.ndarray: RAIJU var with mask applied if provided
    """
    try:
        var = grp[varName][:].T  # .T to go from Fortran to python indexing order
    except KeyError as exc:
        msg = f"Variable '{varName}' not found in group '{grp.name}'"
        if missing == "raise":
            raise KeyError(msg) from exc
        if missing == "warn":
            warnings.warn(msg, stacklevel=2)
            return default
        return default
    
    # If still here we got our variable, keep going
    if mask is not None:
        if broadcast_dims is not None:
            for d in broadcast_dims:
                mask = np.expand_dims(mask, axis=d)
            mask = np.broadcast_to(mask, var.shape)
        var = np.ma.masked_where(mask, var)
    return var
    


def getSpcMomentMaxes(raiI: RAIJUInfo) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Retrieve max moment values for each RAIJU species/flav across whole run 
    Don't worry its calculated for each time step already, we're just getting a couple values per step
    """
    maxDen   = np.zeros(raiI.nSpc)
    maxPress = np.zeros(raiI.nSpc)
    maxPress_step = np.zeros(raiI.nSpc,dtype=int)
    maxDen_step   = np.zeros(raiI.nSpc,dtype=int)

    with h5.File(raiI.fname, 'r') as f5:
        s0 = f5[raiI.stepStrs[0]]
        if 'spc_maxDen' not in s0.keys():
            maxDen[:] = -1
            maxPress[:] = -1
            maxDen_step[:] = -1
            maxPress_step[:] = -1
            return maxDen, maxPress, maxDen_step, maxPress_step
        for n in range(raiI.Nt):
            s5 = f5[raiI.stepStrs[n]]
            s_maxDen   = s5['spc_maxDen'  ][:]
            s_maxPress = s5['spc_maxPress'][:]
            for s in range(raiI.nSpc):
                if s_maxDen[s] > maxDen[s]: 
                    maxDen[s] = s_maxDen[s]
                    maxDen_step[s] = n
                if s_maxPress[s] > maxPress[s]:
                    maxPress[s] = s_maxPress[s]
                    maxPress_step[s] = n
    return maxDen, maxPress, maxDen_step, maxPress_step


def getSpcMomentMaxes(raiI: RAIJUInfo) -> tuple[np.ndarray, np.ndarray, np.ndarray, np.ndarray]:
    """
    Retrieve max moment values for each RAIJU species/flav across whole run 
    Don't worry its calculated for each time step already, we're just getting a couple values per step
    """
    maxDen   = np.zeros(raiI.nSpc)
    maxPress = np.zeros(raiI.nSpc)
    maxPress_step = np.zeros(raiI.nSpc,dtype=int)
    maxDen_step   = np.zeros(raiI.nSpc,dtype=int)

    with h5.File(raiI.fname, 'r') as f5:
        s0 = f5[raiI.stepStrs[0]]
        if 'spc_maxDen' not in s0.keys():
            maxDen[:] = -1
            maxPress[:] = -1
            maxDen_step[:] = -1
            maxPress_step[:] = -1
            return maxDen, maxPress, maxDen_step, maxPress_step
        for n in range(raiI.Nt):
            s5 = f5[raiI.stepStrs[n]]
            s_maxDen   = s5['spc_maxDen'  ][:]
            s_maxPress = s5['spc_maxPress'][:]
            for s in range(raiI.nSpc):
                if s_maxDen[s] > maxDen[s]: 
                    maxDen[s] = s_maxDen[s]
                    maxDen_step[s] = n
                if s_maxPress[s] > maxPress[s]:
                    maxPress[s] = s_maxPress[s]
                    maxPress_step[s] = n
    return maxDen, maxPress, maxDen_step, maxPress_step

#------
# Species helpers
#------

def spcIdx(spcList, flav, missing="raise"):
    """
    Get index of a certain species from spcList based on its flavor
    spcList: list of SpeciesInfo
    """
    for idx, s in enumerate(spcList):
        if s.flav == flav:
            return idx

    # If still here we didn't find the flavor we were looking for, complain
    msg = f"Flavor {flav} not found in species list"
    if missing == "raise":
        raise ValueError(msg)
    if missing == "warn":
        warnings.warn(msg, stacklevel=2)
    return None


def getMask(s5: h5.Group, dom="INACTIVE"):
    """
    Return mask for given step that hides provided dom criteria
    Cell-centered options: [INACTIVE, BUFFEr, ACTIVE]
    corner-centered options: [OPEN, CLOSED]
    """
    # s5 = step#X group object

    if dom in domain:
        return getVar(s5, 'active') != domain[dom]
    elif dom in topo:
        return getVar(s5, 'topo') != topo[dom]
    raise ValueError(f"Unknown mask domain '{dom}'. Expected one of {list(domain) + list(topo)}")


def getMask_cornerByCellCondition(condition):
    """
    condition: cell-centered boolean array (shape Ni,Nj) marking which
        cells are "good". The corner grid is one bigger in each direction
        (Ni+1,Nj+1); its shape is derived from `condition`'s own shape
        instead of a redundant disk read of the grid.
    """
    Ni, Nj = condition.shape[0] + 1, condition.shape[1] + 1
    is_active = condition
    # True = good point while we do our operations, convert to true np.mask meaning on return
    mask_corner = np.full((Ni,Nj),False)

    # Any corner bordering an active cell is a good point
    mask_corner[:-1,:-1] = is_active
    mask_corner[1:,:-1] = np.logical_or(mask_corner[1:,:-1], is_active)
    mask_corner[:-1,1:] = np.logical_or(mask_corner[:-1,1:], is_active)
    mask_corner[1:,1:]  = np.logical_or(mask_corner[1:,1:] , is_active)

    return ~mask_corner


#------
# Some analytic stuff
#------

def intensity_maxwell(n, mass, E, kT):
    """ Intensity for energy E in an analytic Maxwellian profile
        n: density in #/cc
        mass: mass in kg
        E: energy in keV
        kT: temp in keV
        j: Intensity [1/(s*sr*keV*cm^2)]
    """
    f = n * (mass/(2*np.pi*kT))**(3/2) * np.exp(-E/kT)
    j = 2*E/mass**2 * f  * 1e2 * np.sqrt(kd.kev2J)
    return j

def intensity_kappa(n, mass, E, kT, kappa=6):
    """ Intensity for energy E in an analytic Maxwellian profile
        n: density in #/cc
        mass: mass in kg
        E: energy in keV
        kT: temp in keV
        j: Intensity [1/(s*sr*keV*cm^2)]
    """
    gamfac = sp.gamma(kappa+1)/sp.gamma(kappa-0.5)

    #f = n * (mass/(2*np.pi*kappa*kT))**(3/2) * gamfac * (1+(E/kappa/kT))**(-kappa-1)  # From Baumjohann & Treumann
    kap15 = kappa-1.5
    E0 = kT*kap15/kappa
    kArg = 1 + (E/E0)/kap15
    f = n * (mass/(2*np.pi*E0*kap15))**(3/2) * gamfac * kArg**(-kappa-1)

    j = 2*E/mass**2 * f  * 1e2 * np.sqrt(kd.kev2J)
    return j

#------
# Conversions
#------

def lambda2Energy(lambdas, bvol):
    """
    lambdas = [eV*(Rx/nT)^(2/3)]
    bVol = [Rx/nT]
    return: energy [keV]
    """

    return lambdas*bvol**(-2/3)*1e-3

def etak2Press(etak, alamc, bVol):
    """
    etak [#/cc * Rx/T]
    alamc: [eV*(Rx/nT)^(2/3)]
    bVol [Rx/nT]

    Returns: pressure [nPa]
    """
    return 2./3.*etak*alamc*bVol**(-5./3.) * kd.ev2J * 1.e6

def etak2Den(etak, bVol):
    """
    etak [#/cc * Rx/T]
    bVol [Rx/nT]

    Returns: density [#/cc]
    """

    return (etak*1.0E-9)/bVol  # [#/cc]


def intensity2eta(intensity: np.ndarray, bvol: np.ndarray, spc: SpeciesInfo):
    """
    Converts intensity to RAIJU eta values

    Args:
        intensity: [1/(s*sr*keV*cm^2)]
        bvol: Flux tube volume [Rp/nT]
        spc: Species corresponding to provided intensity

    Returns:
        eta: [#/cc * Rp/T]
    """
    sclIntens = 1.e-4*np.sqrt(kd.ev2J/(8.0*kd.dalton))/np.pi
    alamc   = np.abs(spc.alami[:-1] + spc.alami[1:])/2.0
    lamdiff = np.abs(spc.alami[:-1] - spc.alami[1:])

    # Sizing
    if isinstance(bvol,(np.ndarray, np.ma.MaskedArray)) and bvol.ndim==2:
        bvol3D = np.expand_dims(bvol, axis=2)
        bvol3D = np.broadcast_to(bvol3D, intensity.shape)
    else:
        bvol3D = bvol

    eta = intensity/sclIntens*np.sqrt(spc.amu)/np.sqrt(alamc)*lamdiff*bvol3D**(2./3.)
    return eta


def eta2intensity(eta: np.ndarray, bvol_in: np.ndarray, spc: SpeciesInfo):
    """
    Converts RAIJU eta to intensity

    Args:
        eta: [#/cc * Rp/T]
        bvol: Flux tube volume [Rp/nT]
        spc: Species corresponding to provided intensity

    Returns:
        intensity: [1/(s*sr*keV*cm^2)]
    """

    sclIntens = 1.e-4*np.sqrt(kd.ev2J/(8.0*kd.dalton))/np.pi
    alamc   = np.abs(spc.alami[:-1] + spc.alami[1:])/2.0
    lamdiff = np.abs(spc.alami[:-1] - spc.alami[1:])

    # Sizing
    if isinstance(bvol_in,(np.ndarray, np.ma.MaskedArray)) and bvol_in.ndim==2:
        bvol = np.expand_dims(bvol_in, axis=2)
        bvol = np.broadcast_to(bvol, eta.shape)
    else:
        bvol = bvol_in

    intensity = eta*sclIntens/np.sqrt(spc.amu)*np.sqrt(alamc)/lamdiff*bvol**(-2./3.)
    return intensity


def calcDPS(press, bvol, brCC, areaCC, rp_m, ri_m):
    """
    Calculate DPS-Dst

    Args:
        press: Pressure [nPa]
        bvol: flux tube volume [Rp/nT]
        brCC: Cell-centered radial component of magnetic field at ionosphere/RAIJU altitude [nT]
        areaCC: Cell-centered cell area [Rp^2]
        rp_m: Planet's surface radius [m]
        ri_m: Planet's ionosphere radius [m]
    energyDen = (press*1.0D-9) * (bVol_cc(i,j)*Model%planet%rp_m*1.0D9) * (Grid%Brcc(i,j)*1.0D-9)/kev2J  ! p[J/m^3] * bVol[m/T] * B[T]  = [J/m^2] * keV/J = [keV/m^2]
    energy = energyDen*(Grid%areaCC(i,j)*Model%planet%ri_m**2) !  [keV/m^2]* Re^2[m^2] = [keV]
    dpsdst = dpsdst - 4.2*(1.0D-30)*energy  ! [nT]
    """

    energyDen = (press*1e-9) * (bvol*rp_m*1e9) * (brCC*1e-9)/kd.kev2J  # p[J/m^3] * bVol[m/T] * B[T]  = [J/m^2] * keV/J = [keV/m^2]
    energy = energyDen*areaCC*ri_m**2  # [keV/m^2]* Re^2[m^2] = [keV]
    dpsdst = -4.2*(1e-30)*energy  # [nT]
    return dpsdst

# TODO:
#   Calc vcorot, vgc, veffective


def calcVeff(potE, potCorot, bVol, alamc):
    """
    Calculate effective potential for given lambda channel

    Args:
        potE: Ionospheric potential [kV]
        potCorot: corotation potential [kV]
        bVol: Flux tube volume [nT/Rp]
        alamc: Lambda channel [eV*(Rx/nT)^(2/3)]

    Returns:
        np.ndarray/float, up to you: effective potential [kV]
    """
    return potE + potCorot + alamc*1e-3*bVol**(-2./3.)  # [kV]


def calcFTE(s5: h5.Group, mask=None) -> np.ndarray:
    """
    Calculate flux tube entropy [nPa * (Rp/nT))**(5/3)] for given step
    """
    press_all = getVar(s5, 'Pressure', mask=mask, broadcast_dims=(2,))
    bvol_cc   = kt.to_center2D(getVar(s5, 'bVol'))

    entropy = press_all[:,:,0]*bvol_cc**(5./3.)
    return entropy


def mltSliceVar_iono(ionoPhi, var, mlt1, mlt2):
    """
    Slice given var between provided MLTs in ionosphere projection
    ionoPhi should be same dimensions as var
    """

    if (np.max(ionoPhi) < 2.2*np.pi):
        angleUnit = np.pi
    else:
        angleUnit = 180
        

    phi1 = ((mlt1 + 12)%24) *angleUnit/12
    phi2 = ((mlt2 + 12)%24) *angleUnit/12
    i1 = int(np.abs(ionoPhi - phi1).argmin())
    i2 = int(np.abs(ionoPhi - phi2).argmin())
    if (i2 >= i1):
        return var[:,i1:i2+1]
    else:
        # Then we are going across the periodic boundary, gotta wrap
        Ni, Nj = var.shape
        # https://stackoverflow.com/questions/17739543/wrapping-around-slices-in-python-numpy
        indices = range(i1,Nj+i2)
        var_out = var.take(indices, axis=1, mode='wrap')

        return var_out


def mltAvg_eq(xmin, ymin, ionoPh, var, mlt1=18, mlt2=6, rMin=1.5, rMax=10, dR = 0.5, nGoodMin=5):
    """
        MLT-average variable as a function of equatorial radius between mlt1 and mlt2
        xmin, ymin, var expected to be the same size
        var assumed to already be masked to remove bad cells
        nGoodMin is minimum number of cells for given bin to be considered valid
    """
    assert xmin.shape==ymin.shape, "grid arrays are not the same shape"
    assert xmin.shape==var.shape , "var array is not the same shape as grid"

    var_slc  = mltSliceVar_iono(ionoPh, var, mlt1, mlt2)
    xmin_slc = mltSliceVar_iono(ionoPh, xmin, mlt1, mlt2)
    ymin_slc = mltSliceVar_iono(ionoPh, ymin, mlt1, mlt2)
    rmin_slc = np.sqrt(xmin_slc**2+ymin_slc**2)
    # Make our radius grid and mltavg output
    rCorners = np.arange(rMin, rMax+dR, dR)
    rCenters = kt.to_center1D(rCorners)
    nCells = len(rCorners)-1
    avg_var = np.ma.zeros(nCells)
    #avg_var.mask=True
    nGood = np.zeros(nCells)

    if np.all(var_slc.mask):
        return avg_var, rCorners

    Ni, Nj = var_slc.shape
    for i in range(Ni):
        for j in range(Nj):
            if isinstance(var_slc.mask, np.bool):  # Optimization since whole array has same value, cand index
                isMasked = var_slc.mask
            else:
                isMasked = var_slc.mask[i,j]
            if isMasked:
                continue
            
            r_pnt = rmin_slc[i,j]
            if r_pnt >= rMin and r_pnt <= rMax:
                #iBin = int((r_pnt - rMin)/dR)
                iBin = np.abs(rCenters - r_pnt).argmin()
                nGood[iBin] += 1
                avg_var.data[iBin] += var_slc[i,j]
    for n in range(nCells):
        if nGood[n] >= nGoodMin:
            avg_var[n] = avg_var[n]/float(nGood[n])
        else:
            avg_var[n] = np.ma.masked

    return avg_var, rCorners


def interpRAIpnt_wgt_iono(gridData: RAIGridData, th: float, ph: float) -> RAIInterpPntWgt | None:
    """
    Collect all location and weighting info needed to to TSC interp of raiju data from ionosphere grid
    
    Args:
        gridData: RAIGridData object
        th: theta coord [rad]
        ph: phi coord [rad]
        
    """
    
    thetaArr = gridData.ionoTh_cc
    phiArr   = gridData.ionoPh_cc

    i0 = np.searchsorted(thetaArr, th)
    j0 = np.searchsorted(phiArr  , ph)

    # Only return points bounded by our non-ghost grid, anything outside of that we have nothing to say
    if th < thetaArr[0] or th > thetaArr[-1] or ph < phiArr[0] or ph > phiArr[-1]:
        return None
        #return (th < thetaArr[0], th > thetaArr[-1], ph < phiArr[0], ph > phiArr[-1])
        #return th, [thetaArr[0],thetaArr[-1]], ph, [phiArr[0], phiArr[-1]]

    # searchsorted returns index th/ph would be inserted, doesn't actually tell us the closest value
    # closest value is either i0/j0 or i0-1/j0-1, gotta check ourselves
    i0 = i0-1 if np.abs(th - thetaArr[i0-1]) <= np.abs(th - thetaArr[i0]) else i0
    j0 = j0-1 if np.abs(ph -   phiArr[j0-1]) <= np.abs(ph -   phiArr[j0]) else j0

    def getLocs(dimArr, ij0, Nij):
        if ij0 == 0:
            loc3 = [0,0,1]
            dDim = np.abs(dimArr[1] - dimArr[0])
        elif ij0 >= Nij-1:
            loc3 = [-2,-1,-1]
            dDim = np.abs(dimArr[-1] - dimArr[-2])
        else:
            loc3 = [ij0-1, ij0, ij0+1]
            dDim = np.abs(dimArr[ij0+1] - dimArr[ij0])
        return loc3, dDim
    
    thetaLocs3, dTheta = getLocs(thetaArr, i0, gridData.raiI.Ni)
    phiLocs3  , dPhi   = getLocs(phiArr  , j0, gridData.raiI.Nj)

    eta  = (th - thetaArr[thetaLocs3[1]])/dTheta
    zeta = (ph - phiArr  [phiLocs3[1]  ])/dPhi

    wgtTheta = kt.TSCweight1D(eta)
    wgtPhi   = kt.TSCweight1D(zeta)

    return RAIInterpPntWgt(i0, j0, thetaLocs3, phiLocs3, wgtTheta, wgtPhi)


def evalInterpRAIpnt(pnt: RAIInterpPntWgt, var: np.ndarray) -> float:
    """
    Use interp info produced by interpRAIpnt_wgt to return interp of variable var
    """
    result = 0
    for i in range(3):
        for j in range(3):
            result += pnt.wgtTh[i]*pnt.wgtPh[j]*var[pnt.idxTh[i], pnt.idxPh[j]]
    return result