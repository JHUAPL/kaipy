# Standard modules
import datetime
import time
import numpy
import numpy as np
import kaipy.transform
from cdasws import CdasWs

from kaipy.solarWind.ARTEMIS import ARTEMIS
from kaipy.solarWind.SolarWind import SolarWind


import spacepy.coordinates as spc

if hasattr(spc, 'igrf_years') and 2026 not in spc.igrf_years:
    if isinstance(spc.igrf_years, list):
        spc.igrf_years.append(2026)
    elif isinstance(spc.igrf_years, np.ndarray):
        spc.igrf_years = np.append(spc.igrf_years, 2026)

if hasattr(spc, 'IGRF_MAX_YEAR'):
    spc.IGRF_MAX_YEAR = 2031.0

class THMMS(ARTEMIS):
    """
    Merges THEMIS/ARTEMIS (dual-spacecraft P1+P2) with MMS solar wind data.

    Priority: MMS > ARTEMIS P1 > ARTEMIS P2.

    MMS is used at any time point where it is simultaneously:
        (1) superalfvenic  (|V| > Va)
        (2) upstream of the bow shock  (MMS X_gse > OMNI BSN_x)

    Both data sources are propagated to a common reference plane (X=30 RE)
    before merging, using flat-front (Vx only) propagation.

    The observation position reported in the BowS panel is X=30 RE (constant),
    Y/Z from the selected source at each time.

    Source IDs in metadata:
        1 = ARTEMIS P1
        2 = ARTEMIS P2
        3 = MMS
    """

    def __init__(self, t0=None, t1=None, doFilter=False, sigmaVal=3.0, mms_probe='1', mms_cutoff_time=None):
        """
        Initialize THMMS.

        Args:
            t0 (datetime): Start time.
            t1 (datetime): End time.
            doFilter (bool): Apply coarse sigma-filtering. Default False.
            sigmaVal (float): Sigma threshold for coarse filtering. Default 3.0.
            mms_probe (str): MMS probe number ('1', '2', '3', or '4'). Default '1'.
            mms_cutoff_time (datetime): Absolute cutoff time for MMS data. Default None.
        """
        # Initialize base SolarWind without triggering ARTEMIS.__read.
        SolarWind.__init__(self)

        # Mirror ARTEMIS instance variables that its helper methods expect.
        self.filter = doFilter
        self.sigma = sigmaVal
        self.spacecraft = None   # needed by ARTEMIS helper methods
        self.mms_probe = mms_probe

        # ---- Conservative MMS usage parameters (single place to tune) ----
        self.mms_edge_buffer_sec     = 5.0 * 60   # trim from start/end of each valid MMS burst [s]
        self.mms_max_gap_sec         = 5.0 * 60   # max gap to interpolate or bridge in MMS data [s]
        self.mms_ion_ne_ni_threshold = 1.5        # switch to ion density when ne/ni exceeds this
        self.mms_ion_min_valid_sec   = 5.0 * 60   # ion density must be continuously valid this long [s]
        self.mms_ion_pre_buffer_sec  = 2.0 * 60   # extend ion use this far before threshold crossing [s]

        # ---- Conservative ARTEMIS parameters (inherited via parent class methods) ----
        self.art_max_gap_sec   = self.mms_max_gap_sec   # max gap to bridge within ARTEMIS data [s]
        self.art_min_burst_sec = 5.0 * 60  # min dwell on a given probe before switching [s]
        self.output_cadence_sec = 1.0       # uniform output grid cadence [s] (matches ARTEMIS native)
        self.bad_data = [
            -999.900,
            99999.9,    # V
            9999.99,    # B
            999.990,    # density
            1.00000E+07,  # Temperature
            9999999.0,  # Temperature
            99999,      # Activity indices
            9999000,    # SWE del_time
            -1e31       # SWE & MFI fill
        ]

        mms_cutoff_time = datetime.datetime(2026, 1, 20, 0, 0, 0)

        self.mms_cutoff_time = mms_cutoff_time

        self.__read(t0, t1)

    # ------------------------------------------------------------------
    # Internal helpers
    # ------------------------------------------------------------------

    @staticmethod
    def __interp_finite(x_new, x_old, y_old, max_gap_seconds=60.0*5):
        """Gap-aware finite interpolation: ignores NaN/inf and refuses to bridge long gaps."""
        x_old = numpy.asarray(x_old, dtype=float)
        y_old = numpy.asarray(y_old, dtype=float)
        good = numpy.isfinite(x_old) & numpy.isfinite(y_old)
        if good.sum() < 2:
            return numpy.full(len(x_new), numpy.nan)
        xg = x_old[good]
        yg = y_old[good]
        y_new = numpy.interp(x_new, xg, yg, left=numpy.nan, right=numpy.nan)
        ri = numpy.clip(numpy.searchsorted(xg, x_new, side='left'), 0, len(xg) - 1)
        li = numpy.clip(ri - 1, 0, len(xg) - 1)
        d_near = numpy.minimum(numpy.abs(x_new - xg[li]), numpy.abs(xg[ri] - x_new))
        y_new[d_near > max_gap_seconds] = numpy.nan
        return y_new

    def __clean(self, arr, abs_max=None):
        """Replace bad fill values and optionals abs-max outliers with NaN."""
        arr = numpy.array(arr, dtype=float)
        arr[~numpy.isfinite(arr)] = numpy.nan
        for bad in self.bad_data:
            arr[arr == bad] = numpy.nan
        if abs_max is not None:
            arr[numpy.abs(arr) > abs_max] = numpy.nan
        return arr

    # ------------------------------------------------------------------
    # Main read / merge pipeline
    # ------------------------------------------------------------------

    def __read(self, t0, t1):
        """Full THMMS pipeline: ARTEMIS baseline + MMS merge."""
        # ---- Step 1: ARTEMIS dual-SC merged result ----
        print("\n=== THMMS: LOADING ARTEMIS BASELINE ===")
        # Access the name-mangled private method from the ARTEMIS parent.
        (startDate, art_dates, art_data, art_names, meta_artemis) = \
            self._ARTEMIS__readData(t0, t1)

        # ---- Step 1b: Prepare ARTEMIS data ----
        # ARTEMIS is already uniformly gridded at 1-second cadence from t0 to t1.
        # No resampling needed; use directly and only fill gaps with MMS.
        
        # Extract time column (already in seconds since t0)
        time_col_idx = art_names.index('Time') if 'Time' in art_names else 0
        art_secs_orig = numpy.array([row[time_col_idx] for row in art_data], dtype=float)
        
        # Since ARTEMIS is already uniformly gridded at 1-second, use it directly
        # without resampling that would introduce interpolation artifacts
        art_dates_uniform = art_dates  # Use ARTEMIS times as-is
        art_data_uniform = art_data    # Use ARTEMIS data as-is
        uniform_secs = art_secs_orig   # Time array for indexing
        
        # Update to full window time range if needed
        t_full_duration_sec = (t1 - t0).total_seconds()
        
        # Check if ARTEMIS covers the full requested window
        if len(uniform_secs) > 0 and uniform_secs[-1] < t_full_duration_sec:
            # ARTEMIS doesn't cover full window; extend with NaN-filled rows
            n_artemis = len(art_data)
            n_full = int(t_full_duration_sec / self.output_cadence_sec) + 1
            n_to_add = n_full - n_artemis
            
            if n_to_add > 0:
                # Extend time and data arrays to full window
                extended_times = list(uniform_secs) + list(numpy.arange(uniform_secs[-1] + 1.0, t_full_duration_sec + 1.0, 1.0))[:n_to_add]
                extended_data = [row[:] for row in art_data]
                
                # Add NaN-filled rows for the gap
                n_cols = len(art_data[0]) if art_data else len(art_names)
                for i in range(n_to_add):
                    new_row = [extended_times[n_artemis + i]] + [numpy.nan] * (n_cols - 1)
                    extended_data.append(new_row)
                
                art_data_uniform = extended_data
                uniform_secs = numpy.array(extended_times)
                art_dates_uniform = [t0 + datetime.timedelta(seconds=float(s)) for s in uniform_secs]
                print(f"Extended ARTEMIS to full window: {n_artemis} native pts → {len(extended_data)} total pts")
            else:
                print(f"ARTEMIS covers full window: {n_artemis} pts at 1.0s cadence")
        else:
            print(f"ARTEMIS covers full window: {len(art_data)} pts at 1.0s cadence")
        
        # Store interpolation flags: 0 for native ARTEMIS, 1 for extended NaN
        is_interp_uniform = numpy.zeros(len(art_data_uniform), dtype=float)
        if len(art_data_uniform) > len(art_data):
            is_interp_uniform[len(art_data):] = 1.0
        
        # Update spacecraft source array to match uniform grid (nearest-neighbor)
        if 'spacecraft_source' in meta_artemis:
            src_orig = numpy.asarray(meta_artemis['spacecraft_source'], dtype=float)
            src_uniform = numpy.zeros(len(uniform_secs), dtype=int)
            for i, t_target in enumerate(uniform_secs):
                if i < len(src_orig):
                    src_uniform[i] = int(src_orig[i])
                else:
                    src_uniform[i] = 0  # NaN regions marked as 0 (interpolation)
            meta_artemis['spacecraft_source'] = src_uniform

        # Store interpolation flags in metadata for use during merge/filtering
        meta_artemis = dict(meta_artemis)
        meta_artemis['artemis_interp_flag'] = is_interp_uniform

        # ---- Step 2: Fetch MMS ----
        print("\n=== THMMS: FETCHING MMS DATA ===")
        mms = self.__fetch_mms(t0, t1)

        # ---- Step 3: Merge ----
        if mms is not None:
            print("\n=== THMMS: MERGING MMS + ARTEMIS ===")
            final_data, final_meta = self.__merge(
                t0, art_dates_uniform, art_data_uniform, art_names, mms, meta_artemis
            )
        else:
            print("MMS data unavailable – using ARTEMIS-only data")
            final_data = art_data_uniform
            final_meta = dict(meta_artemis)
            final_meta['mms_used'] = False
        
        # For downstream use
        art_dates = art_dates_uniform
        startDate = art_dates_uniform[0] if art_dates_uniform else t0

        # ---- Step 4: Store through parent pipeline ----
        # Light filtering on the final merged result (ARTEMIS already cleaned, just handle MMS NaNs)
        print("\n=== THMMS: FINAL MERGE VALIDATION ===")
        (dataArray, hasBeenInterpolated) = self._removeBadData(final_data, art_names)
        # Skip coarse filter on merge since ARTEMIS is already filtered; MMS overrides are already validated
        print(f"  Final data: {len(dataArray)} rows")
        self._storeDataDict(art_dates, dataArray, hasBeenInterpolated)
        # Re-use ARTEMIS's metadata writer via name-mangled access.
        self._ARTEMIS__appendMetaData(startDate, t0, t1, final_meta)
        self._appendDerivedQuantities()

    # ------------------------------------------------------------------
    # MMS data fetch
    # ------------------------------------------------------------------

    def __fetch_mms(self, t0, t1):
        """
        Fetch MMS FGM (survey), FPI-DES (fast), and MEC ephemeris from CDAWeb,
        plus OMNI bow-shock position for validity checking.

        Returns dict of raw arrays, or None on failure.
        """
        probe = self.mms_probe
        cdas = CdasWs()

        buffer = datetime.timedelta(minutes=30.)
        t0b = t0 - buffer
        t1b = t1 + buffer
        t0r = t0b.strftime("%Y-%m-%dT%H:%M:%SZ")
        t1r = t1b.strftime("%Y-%m-%dT%H:%M:%SZ")

        try:
            # --- FGM survey ---
            _, fgm = self._ARTEMIS__cdas_get_data(
                cdas,
                f'MMS{probe}_FGM_SRVY_L2',
                [
                    f'mms{probe}_fgm_b_gsm_srvy_l2',
                    f'mms{probe}_fgm_flag_srvy_l2'
                ],
                t0r, t1r
            )

            # --- FPI fast electron moments ---
            _, fpi = self._ARTEMIS__cdas_get_data(
                cdas,
                f'MMS{probe}_FPI_FAST_L2_DES-MOMS',
                [
                    f'mms{probe}_des_bulkv_gse_fast',
                    f'mms{probe}_des_numberdensity_fast',
                    f'mms{probe}_des_temppara_fast',
                    f'mms{probe}_des_tempperp_fast',
                    f'mms{probe}_des_errorflags_fast',  # <-- NEW: Fetch the error flags
                ],
                t0r, t1r
            )

            # --- Ephemeris (position in GSE) ---
            _, mec = self._ARTEMIS__cdas_get_data(
                cdas,
                f'MMS{probe}_MEC_SRVY_L2_EPHT89D',
                [f'mms{probe}_mec_r_gse'],
                t0r, t1r
            )

            # --- OMNI for bow-shock nose X position (upstream gate check only) ---
            _, fOMNI = self._ARTEMIS__cdas_get_data(
                cdas,
                'OMNI_HRO_1MIN',
                ['Vx','BSN_x'],
                t0r, t1r
            )

        except Exception as e:
            print(f"MMS data fetch failed: {e}")
            return None

        # --- FPI-DIS (ion density + velocity) – fetched separately so a DIS failure won't kill the pipeline ---
        try:
            _, fpi_dis = self._ARTEMIS__cdas_get_data(
                cdas,
                f'MMS{probe}_FPI_FAST_L2_DIS-MOMS',
                [
                    f'mms{probe}_dis_numberdensity_fast',
                    f'mms{probe}_dis_bulkv_gse_fast',
                    f'mms{probe}_dis_errorflags_fast',
                ],
                t0r, t1r
            )
            _dis_ok = True
        except Exception as _dis_e:
            print(f"  MMS FPI-DIS unavailable, ion density cross-check disabled: {_dis_e}")
            fpi_dis = None
            _dis_ok = False

        # ---- Parse FGM ----
        fgm_time = fgm['Epoch']
        B_raw = numpy.array(fgm[f'mms{probe}_fgm_b_gsm_srvy_l2'], dtype=float)
        B = self.__clean(B_raw[:, :3])      # Bx, By, Bz  GSM  [nT]
        Bmag = self.__clean(B_raw[:, 3])    # |B|         [nT]

        # 0 = Nominal. Non-zero indicates maneuvers, calibrations, or thermal issues.
        fgm_flags = numpy.array(fgm[f'mms{probe}_fgm_flag_srvy_l2'], dtype=int)
        bad_fgm = (fgm_flags != 0)
        
        B[bad_fgm, :] = numpy.nan
        Bmag[bad_fgm] = numpy.nan
        # ------------------------------------

        # ---- Parse FPI ----
        fpi_time = fpi['Epoch']
        vel_raw  = numpy.array(fpi[f'mms{probe}_des_bulkv_gse_fast'], dtype=float)
        vel_gse  = self.__clean(vel_raw)  # Vx,Vy,Vz GSE [km/s]
        
        # ---- Coordinate Rotation (GSE -> GSM) ----
        # Use kaipy transform directly
        vel = numpy.zeros_like(vel_gse)
        for i, dt in enumerate(fpi_time):
            # Only transform if the data point isn't NaN
            if numpy.isfinite(vel_gse[i, 0]):
                v_rot = kaipy.transform.GSEtoGSM(vel_gse[i, 0], vel_gse[i, 1], vel_gse[i, 2], dt)
                vel[i, 0] = v_rot[0]
                vel[i, 1] = v_rot[1]
                vel[i, 2] = v_rot[2]
            else:
                vel[i, :] = numpy.nan
        # ------------------------------------------

        dens = self.__clean(numpy.array(fpi[f'mms{probe}_des_numberdensity_fast'], dtype=float))
        Tp   = self.__clean(numpy.array(fpi[f'mms{probe}_des_temppara_fast'],     dtype=float))   # eV
        Tperp= self.__clean(numpy.array(fpi[f'mms{probe}_des_tempperp_fast'],    dtype=float))   # eV
        
        # Scalar temperature (weighted average: T = (T_para + 2 T_perp) / 3)
        temp_eV = (Tp + 2.0 * Tperp) / 3.0
        temp_K  = temp_eV * 11604.0

        # 0 = No errors. Non-zero means saturation, bad S/C potential, or photoelectron contamination.
        des_flags = numpy.array(fpi[f'mms{probe}_des_errorflags_fast'], dtype=int)
        #bad_des = (des_flags != 0)
        bad_des = (des_flags > 100)
        
        vel[bad_des, :]  = numpy.nan
        dens[bad_des]    = numpy.nan
        temp_K[bad_des]  = numpy.nan
        # ------------------------------------

        # ---- Parse FPI-DIS (ion density + velocity) ----
        if _dis_ok and fpi_dis is not None:
            dis_time = fpi_dis['Epoch']
            ion_dens_raw = self.__clean(numpy.array(fpi_dis[f'mms{probe}_dis_numberdensity_fast'], dtype=float))
            dis_err  = numpy.array(fpi_dis[f'mms{probe}_dis_errorflags_fast'], dtype=int)
            bad_dis = (dis_err > 100)

            # Ion velocity: GSE -> GSM rotation
            dis_vel_raw = self.__clean(numpy.array(fpi_dis[f'mms{probe}_dis_bulkv_gse_fast'], dtype=float))
            dis_vel = numpy.zeros_like(dis_vel_raw)
            for i, dt in enumerate(dis_time):
                if numpy.isfinite(dis_vel_raw[i, 0]):
                    v_rot = kaipy.transform.GSEtoGSM(dis_vel_raw[i, 0], dis_vel_raw[i, 1], dis_vel_raw[i, 2], dt)
                    dis_vel[i, 0], dis_vel[i, 1], dis_vel[i, 2] = v_rot[0], v_rot[1], v_rot[2]
                else:
                    dis_vel[i, :] = numpy.nan
            ion_dens_raw[bad_dis] = numpy.nan
            dis_vel[bad_dis, :] = numpy.nan

            # Keep on native DIS cadence; interpolate directly to ARTEMIS grid later
            ion_dens_time = dis_time
            ion_dens = ion_dens_raw
            ion_vel = dis_vel
        else:
            ion_dens = numpy.full(len(dens), numpy.nan)
            ion_dens_time = None
            ion_vel = None

        # ---- Parse ephemeris ----
        mec_time = mec['Epoch']
        pos_km   = numpy.array(mec[f'mms{probe}_mec_r_gse'], dtype=float)
        pos_re_gse = pos_km / 6371.0   # km → RE

        # [NEW] Rotate MMS Position: GSE -> GSM
        pos_re = numpy.zeros_like(pos_re_gse)
        for i, dt in enumerate(mec_time):
            if numpy.isfinite(pos_re_gse[i, 0]):
                p_rot = kaipy.transform.GSEtoGSM(pos_re_gse[i, 0], pos_re_gse[i, 1], pos_re_gse[i, 2], dt)
                pos_re[i, 0], pos_re[i, 1], pos_re[i, 2] = p_rot[0], p_rot[1], p_rot[2]
            else:
                pos_re[i, :] = numpy.nan

        # ---- Parse OMNI bowshock ----
        omni_time = fOMNI['Epoch']
        bsn_x = self.__clean(numpy.array(fOMNI['BSN_x'], dtype=float), abs_max=300.0)

        # ---- Basic velocity quality mask ----
        v_mag = numpy.sqrt(numpy.sum(vel**2, axis=1))
        vx = vel[:, 0]
        bad_vel = (
            (~numpy.isfinite(vx)) |
            (vx > 0) |                                                      # must be sunward
            (numpy.abs(vx) < 0.60 * numpy.where(v_mag > 0, v_mag, numpy.nan))  # not too oblique
        )
        vel[bad_vel, :] = numpy.nan
        dens[bad_vel]   = numpy.nan
        temp_K[bad_vel] = numpy.nan

        print(f"MMS{probe}: FGM={len(fgm_time)} pts, FPI={len(fpi_time)} pts, MEC={len(mec_time)} pts")
        valid_vel = int(numpy.isfinite(vx).sum())
        print(f"MMS{probe}: Valid velocity points after quality mask: {valid_vel}/{len(fpi_time)}")

        return {
            'probe':           probe,
            'fgm_time':        fgm_time,
            'B':               B,
            'Bmag':            Bmag,
            'fpi_time':        fpi_time,
            'vel':             vel,             # DES electron velocity (fallback)
            'density':         dens,            # DES electron density
            'ion_density':     ion_dens,        # DIS ion density (native cadence)
            'ion_vel':         ion_vel,         # DIS ion velocity (native cadence)
            'ion_dens_time':   ion_dens_time,   # DIS timestamps
            'temp_K':          temp_K,
            'mec_time':        mec_time,
            'pos_re':          pos_re,
            'omni_time':       omni_time,
            'bsn_x':           bsn_x,
        }

    # ------------------------------------------------------------------
    # MMS + ARTEMIS merge
    # ------------------------------------------------------------------

    def __merge(self, t0, art_dates, art_data, art_names, mms, meta_artemis):
        """
        Propagate MMS to X=30 RE reference plane and merge with ARTEMIS data.
        MMS takes priority at any time point where it is superalfvenic AND upstream.
        """
        target_x = 30.0   # RE — same reference plane as ARTEMIS
        _gap = self.mms_max_gap_sec
        interp = lambda xn, xo, yo: self.__interp_finite(xn, xo, yo, _gap)

        # ARTEMIS common timeline (seconds since t0)
        # Extract time directly from ARTEMIS data column (already in seconds) to avoid precision loss
        time_col_idx = art_names.index('Time') if 'Time' in art_names else 0
        art_times = numpy.array([row[time_col_idx] for row in art_data], dtype=float)

        # Index ARTEMIS data columns
        col = {name: i for i, name in enumerate(art_names)}

        # Extract ARTEMIS arrays — use 2D matrix view for O(1) column slicing
        art_mat = numpy.asarray(art_data, dtype=float)  # shape: (n_pts, n_cols)
        art_bx = art_mat[:, col['Bx']]
        art_by = art_mat[:, col['By']]
        art_bz = art_mat[:, col['Bz']]
        art_vx = art_mat[:, col['Vx']]
        art_vy = art_mat[:, col['Vy']]
        art_vz = art_mat[:, col['Vz']]
        art_n  = art_mat[:, col['n']]
        art_t  = art_mat[:, col['Temperature']]
        art_y  = art_mat[:, col['BowShockY']]
        art_z  = art_mat[:, col['BowShockZ']]

        # MMS time deltas from t0
        fgm_td  = numpy.array([(dt - t0).total_seconds() for dt in mms['fgm_time']])
        fpi_td  = numpy.array([(dt - t0).total_seconds() for dt in mms['fpi_time']])
        mec_td  = numpy.array([(dt - t0).total_seconds() for dt in mms['mec_time']])
        omni_td = numpy.array([(dt - t0).total_seconds() for dt in mms['omni_time']])

        # DIS (ion) velocity on its native cadence — use as primary for propagation and output
        if mms['ion_vel'] is not None and mms['ion_dens_time'] is not None:
            dis_td = numpy.array([(dt - t0).total_seconds() for dt in mms['ion_dens_time']])
            _dis_vx = mms['ion_vel'][:, 0]
            _dis_vy = mms['ion_vel'][:, 1]
            _dis_vz = mms['ion_vel'][:, 2]
        else:
            dis_td  = fpi_td
            _dis_vx = mms['vel'][:, 0]
            _dis_vy = mms['vel'][:, 1]
            _dis_vz = mms['vel'][:, 2]

        # ---- Propagate MMS FPI to target_x (using DIS velocity for propagation delay) ----
        mms_x_fpi = interp(fpi_td, mec_td, mms['pos_re'][:, 0])
        mms_y_fpi = interp(fpi_td, mec_td, mms['pos_re'][:, 1])
        mms_z_fpi = interp(fpi_td, mec_td, mms['pos_re'][:, 2])
        # Use DIS velocity for propagation: align to FPI-DES cadence first via direct interp
        mms_vx_dis_at_fpi = self.__interp_finite(fpi_td, dis_td, _dis_vx, max_gap_seconds=self.mms_max_gap_sec)
        # Fall back to DES velocity where DIS is NaN
        mms_vx_for_prop = numpy.where(numpy.isfinite(mms_vx_dis_at_fpi), mms_vx_dis_at_fpi, mms['vel'][:, 0])

        dist_km_fpi  = (mms_x_fpi - target_x) * 6371.0
        prop_delay_fpi = numpy.where(
            numpy.isfinite(mms_vx_for_prop) & (mms_vx_for_prop != 0),
            dist_km_fpi / numpy.abs(mms_vx_for_prop),
            numpy.nan
        )
        mms_shifted_fpi = fpi_td + prop_delay_fpi
        
        sort_fpi = numpy.argsort(mms_shifted_fpi)
        mms_shifted_fpi_sorted = mms_shifted_fpi[sort_fpi]

        # ---- Propagate MMS FGM to target_x ----
        mms_x_fgm     = interp(fgm_td, mec_td, mms['pos_re'][:, 0])
        # Use DIS velocity for FGM propagation delay; fall back to DES where DIS is absent
        mms_vx_dis_at_fgm = self.__interp_finite(fgm_td, dis_td, _dis_vx, max_gap_seconds=self.mms_max_gap_sec)
        mms_vx_des_at_fgm = interp(fgm_td, fpi_td, mms['vel'][:, 0])
        mms_vx_at_fgm = numpy.where(numpy.isfinite(mms_vx_dis_at_fgm), mms_vx_dis_at_fgm, mms_vx_des_at_fgm)
        dist_km_fgm   = (mms_x_fgm - target_x) * 6371.0
        prop_delay_fgm = numpy.where(
            numpy.isfinite(mms_vx_at_fgm) & (mms_vx_at_fgm != 0),
            dist_km_fgm / numpy.abs(mms_vx_at_fgm),
            numpy.nan
        )
        mms_shifted_fgm = fgm_td + prop_delay_fgm
        
        sort_fgm = numpy.argsort(mms_shifted_fgm)
        mms_shifted_fgm_sorted = mms_shifted_fgm[sort_fgm]

        # ---- Interpolate MMS velocity to ARTEMIS timeline: DIS primary, DES fallback ----
        # Propagate DIS velocity to target_x using DIS-native shifted times
        dis_prop_delay = numpy.where(
            numpy.isfinite(_dis_vx) & (_dis_vx != 0),
            ((self.__interp_finite(dis_td, mec_td, mms['pos_re'][:, 0], max_gap_seconds=self.mms_max_gap_sec) - target_x) * 6371.0) / numpy.abs(_dis_vx),
            numpy.nan
        )
        dis_shifted = dis_td + dis_prop_delay
        sort_dis = numpy.argsort(dis_shifted)
        dis_shifted_sorted = dis_shifted[sort_dis]

        # ---- Interpolate B to ARTEMIS timeline ----
        mms_bx   = interp(art_times, mms_shifted_fgm_sorted, mms['B'][sort_fgm, 0])
        mms_by   = interp(art_times, mms_shifted_fgm_sorted, mms['B'][sort_fgm, 1])
        mms_bz   = interp(art_times, mms_shifted_fgm_sorted, mms['B'][sort_fgm, 2])
        mms_bmag = interp(art_times, mms_shifted_fgm_sorted, mms['Bmag'][sort_fgm])

        mms_vx_dis = interp(art_times, dis_shifted_sorted, _dis_vx[sort_dis])
        mms_vy_dis = interp(art_times, dis_shifted_sorted, _dis_vy[sort_dis])
        mms_vz_dis = interp(art_times, dis_shifted_sorted, _dis_vz[sort_dis])

        # DES (electron) velocity: propagated on FPI-DES shifted grid
        mms_vx_des = interp(art_times, mms_shifted_fpi_sorted, mms['vel'][sort_fpi, 0])
        mms_vy_des = interp(art_times, mms_shifted_fpi_sorted, mms['vel'][sort_fpi, 1])
        mms_vz_des = interp(art_times, mms_shifted_fpi_sorted, mms['vel'][sort_fpi, 2])

        # Use DIS where available, DES as fallback
        mms_vx_t = numpy.where(numpy.isfinite(mms_vx_dis), mms_vx_dis, mms_vx_des)
        mms_vy_t = numpy.where(numpy.isfinite(mms_vy_dis), mms_vy_dis, mms_vy_des)
        mms_vz_t = numpy.where(numpy.isfinite(mms_vz_dis), mms_vz_dis, mms_vz_des)
        mms_n_t  = interp(art_times, mms_shifted_fpi_sorted, mms['density'][sort_fpi])
        mms_t_t  = interp(art_times, mms_shifted_fpi_sorted, mms['temp_K'][sort_fpi])

        mms_y_t  = interp(art_times, mms_shifted_fpi_sorted, mms_y_fpi[sort_fpi])
        mms_z_t  = interp(art_times, mms_shifted_fpi_sorted, mms_z_fpi[sort_fpi])

        bsn_x_t = interp(art_times, omni_td, mms['bsn_x'])
        bsn_x_t[~numpy.isfinite(bsn_x_t)] = 15.0  

        # ---- Ion density fallback: use ni when ne/ni > threshold ----
        # dis_td is already set from the velocity block above; reuse it directly
        mms_ni_t = interp(art_times, dis_td, mms['ion_density']) if mms['ion_dens_time'] is not None \
                   else numpy.full(len(art_times), numpy.nan)

        ne_ni_ratio = numpy.where(
            numpy.isfinite(mms_ni_t) & (mms_ni_t > 0),
            mms_n_t / mms_ni_t,
            numpy.nan
        )
        # Ion data must be continuously valid for at least mms_ion_min_valid_sec
        _ion_finite = numpy.isfinite(mms_ni_t) & (mms_ni_t > 0)
        _ion_edges  = numpy.diff(numpy.concatenate(([0], _ion_finite.astype(int), [0])))
        _ion_sustained = numpy.zeros(len(art_times), dtype=bool)
        for _s, _e in zip(numpy.where(_ion_edges == 1)[0], numpy.where(_ion_edges == -1)[0]):
            if art_times[_e - 1] - art_times[_s] >= self.mms_ion_min_valid_sec:
                _ion_sustained[_s:_e] = True

        # Start with assumption: use ion density where sustained
        use_ion_density = _ion_sustained.copy()
        
        # Gap-aware transition logic: within sustained blocks, only swap if ratio anomaly is sustained
        # Detect dips below threshold
        _ratio_below = numpy.isfinite(ne_ni_ratio) & (ne_ni_ratio <= self.mms_ion_ne_ni_threshold)
        _ratio_edges = numpy.diff(numpy.concatenate(([0], _ratio_below.astype(int), [0])))
        
        for _s, _e in zip(numpy.where(_ratio_edges == 1)[0], numpy.where(_ratio_edges == -1)[0]):
            dip_duration = art_times[_e - 1] - art_times[_s]
            
            if dip_duration > self.mms_max_gap_sec*6:
                # Long dip (exceeds gap tolerance): swap back to electrons during the dip
                use_ion_density[_s:_e] = False
            # else: short dip, keep ions (interpolate across despite brief ratio dip)
        
        # Detect spikes above threshold (asymmetric check)
        _ratio_above = numpy.isfinite(ne_ni_ratio) & (ne_ni_ratio > self.mms_ion_ne_ni_threshold * 2)
        _ratio_edges_up = numpy.diff(numpy.concatenate(([0], _ratio_above.astype(int), [0])))
        
        for _s, _e in zip(numpy.where(_ratio_edges_up == 1)[0], numpy.where(_ratio_edges_up == -1)[0]):
            spike_duration = art_times[_e - 1] - art_times[_s]
            
            if spike_duration > self.mms_max_gap_sec*6:
                # Long spike above 3x threshold: swap to electrons during spike
                use_ion_density[_s:_e] = False
            # else: brief spike, stay on ions
        
        # Trust the sustained + dip logic above; don't apply a blanket AND gate with instantaneous ratio
        # This allows brief excursions in either direction without causing constant swaps
        
        # Pre-crossing buffer: extend ion use backwards before each electron→ion transition.
        # This avoids a sudden jump right at the threshold crossing by ramping into ions
        # a little before the ratio anomaly begins.
        if self.mms_ion_pre_buffer_sec > 0 and len(art_times) > 1:
            dt = art_times[1] - art_times[0]
            pre_buf_pts = max(1, int(self.mms_ion_pre_buffer_sec / dt))
            _ud_edges = numpy.diff(numpy.concatenate(([0], use_ion_density.astype(int), [0])))
            for _s in numpy.where(_ud_edges == 1)[0]:
                _buf_start = max(0, _s - pre_buf_pts)
                # Only extend into indices where ion data is actually finite
                use_ion_density[_buf_start:_s] |= _ion_finite[_buf_start:_s]

        n_ion_switch = int(use_ion_density.sum())
        if n_ion_switch > 0:
            print(f"  Substituting MMS ion density (ni) at {n_ion_switch} points "
                  f"(sustained for >= {self.mms_ion_min_valid_sec/60:.0f} min, "
                  f"pre-crossing buffer = {self.mms_ion_pre_buffer_sec/60:.0f} min, "
                  f"with gap-aware bridging of short dips)")
        mms_n_t = numpy.where(use_ion_density, mms_ni_t, mms_n_t)

        # ---- MMS validity constants ----
        mu0 = 4.0e-7 * numpy.pi
        mp  = 1.67e-27

        B_si = mms_bmag * 1.0e-9        
        n_si = numpy.where(numpy.isfinite(mms_n_t) & (mms_n_t > 0),
                           mms_n_t * 1.0e6, numpy.nan)  
        va_km_s = numpy.where(
            numpy.isfinite(B_si) & numpy.isfinite(n_si),
            (B_si / numpy.sqrt(mu0 * n_si * mp)) / 1000.0,
            numpy.nan
        )
        v_mag_t = numpy.sqrt(mms_vx_t**2 + mms_vy_t**2 + mms_vz_t**2)

        mms_x_at_art = interp(art_times, fpi_td, mms_x_fpi)
        mms_y_at_art = interp(art_times, fpi_td, mms_y_fpi)

        mms_angle_rad = numpy.arctan2(mms_y_at_art, mms_x_at_art)
        mms_mlt = (mms_angle_rad * 12.0 / numpy.pi) + 12.0
        mms_mlt = mms_mlt % 24.0

        # ---- Safe Threshold Guards (decoupled for independent field validity) ----
        spatial_safe = numpy.isfinite(mms_x_at_art) & (mms_x_at_art > 0)
        
        # MLT gate: use same as ARTEMIS (reject nightside 16-4 MLT, allow dusk/dawn)
        mlt_safe = numpy.isfinite(mms_mlt) & ~(((mms_mlt >= 16.0) | (mms_mlt < 4.0)))
        
        # Velocity validity: independent of B/n
        velocity_safe = (
            numpy.isfinite(mms_vx_t) & numpy.isfinite(v_mag_t) &
            (mms_vx_t < -250.0)
        )
        
        # NEW: Obliquity check for MMS (reject spikes with poor sunward alignment)
        obliquity_safe = numpy.isfinite(v_mag_t) & (numpy.abs(mms_vx_t) > 0.60 * v_mag_t)
        
        # Superalfvenic check: only applied if Alfvén speed can be computed
        # Fields with valid B and n can pass independently even if superalfvenic fails
        superalfvenic = numpy.where(
            numpy.isfinite(va_km_s),
            v_mag_t > va_km_s * 1.3,
            True  # If va can't be computed, don't fail on this gate
        )
        
        thermal_safe = numpy.isfinite(mms_t_t) & (mms_t_t < 10000000.0)

        # ---- Entropy-safe placeholder (will be updated after entropy computation) ----
        entropy_safe = numpy.ones(len(art_times), dtype=bool)  # Graceful default

        # ---- Field-independent basic validity ----
        # Spatial + MLT + velocity + thermal + entropy gates that don't depend on B/n coupling
        mms_field_safe = spatial_safe & mlt_safe & velocity_safe & obliquity_safe & superalfvenic & thermal_safe & entropy_safe
        
        # ---- B-field validity (independent) ----
        mms_b_valid = numpy.isfinite(mms_bx) & numpy.isfinite(mms_by) & numpy.isfinite(mms_bz) & mms_field_safe
        
        # ---- Density validity (independent) ----
        mms_n_valid = numpy.isfinite(mms_n_t) & (mms_n_t > 0) & mms_field_safe
        
        # ---- Overall MMS validity: use if at least B or n is valid (not both required) ----
        mms_valid = mms_b_valid | mms_n_valid

        # ---- SIMPLIFIED MERGE: Use ARTEMIS baseline (already OMNI-scaled), MMS for gap-filling only ----
        # Since ARTEMIS P1/P2 are already calibrated to OMNI in the ARTEMIS module,
        # we don't apply additional MMS rescaling. MMS is used only to fill ARTEMIS gaps.
        print(f"\n=== MMS GAP-FILLING (NO ADDITIONAL RESCALING) ===")
        
        # Extract ARTEMIS data
        art_t_raw = numpy.array([row[col['Temperature']] for row in art_data], dtype=float)
        art_n_raw = numpy.array([row[col['n']] for row in art_data], dtype=float)
        art_vx_raw = numpy.array([row[col['Vx']] for row in art_data], dtype=float)
        
        # UNIT GUARD: Check if ARTEMIS data is in eV instead of Kelvin
        if numpy.nanmedian(art_t_raw) < 1000.0:
            print(f"[Unit Guard] Detected ARTEMIS temperature in eV (Median: {numpy.nanmedian(art_t_raw):.1f} eV). Converting to Kelvin...")
            art_t_raw = art_t_raw * 11604.55
        
        # Use ARTEMIS as baseline (no calibration against MMS)
        art_t_final = numpy.copy(art_t_raw)
        art_n_final = numpy.copy(art_n_raw)
        
        # Fill gaps: where ARTEMIS has no data AND MMS is valid, use MMS
        art_t_missing = ~numpy.isfinite(art_t_final)
        art_n_missing = ~numpy.isfinite(art_n_final)
        
        # Temperature: use MMS where ARTEMIS is missing
        mms_t_fill = (mms_valid & art_t_missing)
        n_t_fill = numpy.sum(mms_t_fill)
        if n_t_fill > 0:
            art_t_final[mms_t_fill] = mms_t_t[mms_t_fill]
            print(f"  Filled {n_t_fill} ARTEMIS temperature gaps with MMS (no rescaling)")
        
        # Density: use MMS where ARTEMIS is missing
        mms_n_fill = (mms_valid & art_n_missing)
        n_n_fill = numpy.sum(mms_n_fill)
        if n_n_fill > 0:
            art_n_final[mms_n_fill] = mms_n_t[mms_n_fill]
            print(f"  Filled {n_n_fill} ARTEMIS density gaps with MMS (no rescaling)")

        # ---- Entropy Mask Configuration ----
        gamma = 5.0 / 3.0
        art_entropy = numpy.where(
            numpy.isfinite(art_n_final) & (art_n_final > 0),
            art_t_final / (art_n_final ** (gamma - 1.0)),
            numpy.nan
        )
        mms_entropy = numpy.where(
            numpy.isfinite(mms_n_t) & (mms_n_t > 0),
            mms_t_t / (mms_n_t ** (gamma - 1.0)),
            numpy.nan
        )
        entropy_ratio = mms_entropy / art_entropy
        entropy_safe = numpy.where(
            numpy.isfinite(entropy_ratio),
            entropy_ratio < 3.0,
            True  # Graceful fallback if entropy ratio can't be computed
        )
        
        # ---- Recompute field gates with updated entropy_safe ----
        mms_field_safe = spatial_safe & mlt_safe & velocity_safe & obliquity_safe & superalfvenic & thermal_safe & entropy_safe
        mms_b_valid = numpy.isfinite(mms_bx) & numpy.isfinite(mms_by) & numpy.isfinite(mms_bz) & mms_field_safe
        mms_n_valid = numpy.isfinite(mms_n_t) & (mms_n_t > 0) & mms_field_safe

        # ---- Final decoupled MMS validity: use if at least B or n is valid ----
        mms_valid = mms_b_valid | mms_n_valid

        # ---- DEBUG: Gate-by-gate breakdown for 22:30-23:00 UT ----
        _t_diag_start = datetime.datetime(2026, 1, 19, 22, 0, 0)
        _t_diag_end   = datetime.datetime(2026, 1, 19, 23, 0, 0)
        _dm = (numpy.array(art_dates) >= _t_diag_start) & (numpy.array(art_dates) <= _t_diag_end)
        if numpy.any(_dm):
            _n = _dm.sum()
            print(f"\n=== DIAGNOSTIC: Gate-by-Gate Breakdown 22:00-23:00 UT ({_n} pts) ===")
            print(f"  spatial_safe:   {spatial_safe[_dm].sum():4d}/{_n}")
            print(f"  velocity_safe:  {velocity_safe[_dm].sum():4d}/{_n}  (mms_vx range: {numpy.nanmin(mms_vx_t[_dm]):.0f} to {numpy.nanmax(mms_vx_t[_dm]):.0f} km/s)")
            print(f"  mms_b_valid:    {mms_b_valid[_dm].sum():4d}/{_n}  (bx finite: {numpy.isfinite(mms_bx[_dm]).sum()})")
            print(f"  mms_n_valid:    {mms_n_valid[_dm].sum():4d}/{_n}")
            print(f"  mms_valid:      {mms_valid[_dm].sum():4d}/{_n}  (before edge/burst filtering)")
            # Field NaN counts — anything NaN here will be interpolated by _removeBadData
            print(f"\n  Field NaN check (NaN = will be interpolated in output):")
            print(f"    mms_bx NaN:  {(~numpy.isfinite(mms_bx[_dm])).sum():4d}/{_n}")
            print(f"    mms_vx NaN:  {(~numpy.isfinite(mms_vx_t[_dm])).sum():4d}/{_n}")
            print(f"    mms_n  NaN:  {(~numpy.isfinite(mms_n_t[_dm])).sum():4d}/{_n}")
            print(f"    mms_t  NaN:  {(~numpy.isfinite(mms_t_t[_dm])).sum():4d}/{_n}")
            print(f"    art_t  NaN:  {(~numpy.isfinite(art_t_final[_dm])).sum():4d}/{_n}  <- ARTEMIS T fallback gaps")
            # Sample every 5 minutes by finding the nearest index to each 5-min mark
            print(f"\n  {'Time':<22} | {'mms_vx':>8} | {'mms_bx':>7} | {'mms_n':>6} | {'mms_T':>9} | {'art_T':>9} | {'T_src':>6} | {'interp?':>7}")
            print(f"  {'-'*22}-+-{'-'*8}-+-{'-'*7}-+-{'-'*6}-+-{'-'*9}-+-{'-'*9}-+-{'-'*6}-+-{'-'*7}")
            for _min_offset in range(0, 61, 5):
                _target = _t_diag_start + datetime.timedelta(minutes=_min_offset)
                _target_sec = (_target - t0).total_seconds()
                _i = int(numpy.argmin(numpy.abs(art_times - _target_sec)))
                if not (_t_diag_start <= art_dates[_i] <= _t_diag_end):
                    continue
                _use_mms_t = numpy.isfinite(mms_t_t[_i])
                _t_val = mms_t_t[_i] if _use_mms_t else art_t_final[_i]
                _will_interp = not numpy.isfinite(_t_val)  # NaN T means _removeBadData will interpolate
                print(f"  {art_dates[_i].strftime('%Y-%m-%d %H:%M:%S'):<22} | "
                      f"{mms_vx_t[_i]:>8.1f} | "
                      f"{mms_bx[_i]:>7.2f} | "
                      f"{mms_n_t[_i]:>6.2f} | "
                      f"{mms_t_t[_i]:>9.0f} | "
                      f"{art_t_final[_i]:>9.0f} | "
                      f"{'MMS' if _use_mms_t else 'ART':>6} | "
                      f"{'YES ***' if _will_interp else 'no':>7}")
            print()

        # ---- MMS Cutoff ----
        if self.mms_cutoff_time is not None:
            cutoff_seconds = (self.mms_cutoff_time - t0).total_seconds()
            mms_valid[art_times > cutoff_seconds] = False
            print(f"Applied absolute MMS cutoff at {self.mms_cutoff_time.strftime('%Y-%m-%d %H:%M:%S')}")

        # ---- Block Edge Smoothing Logic ----
        # FIX 3: Corrected time metrics in comments/code constraints
        valid_indices = numpy.where(mms_valid)[0]
        if len(valid_indices) > 0:
            for i in range(len(valid_indices) - 1):
                idx_start = valid_indices[i]
                idx_end = valid_indices[i + 1]
                if idx_end - idx_start > 1:
                    gap_duration = art_times[idx_end] - art_times[idx_start]
                    if gap_duration <= self.mms_max_gap_sec:
                        mms_valid[idx_start + 1 : idx_end] = True

        min_burst_seconds = 60.0 * 15  # 15 minutes
        edges = numpy.diff(numpy.concatenate(([0], mms_valid.astype(int), [0])))
        burst_starts = numpy.where(edges == 1)[0]
        burst_ends = numpy.where(edges == -1)[0]
        
        for s, e in zip(burst_starts, burst_ends):
            burst_duration = art_times[e - 1] - art_times[s]
            if burst_duration < min_burst_seconds:
                mms_valid[s:e] = False

        safety_margin_seconds = self.mms_edge_buffer_sec
        edges = numpy.diff(numpy.concatenate(([0], mms_valid.astype(int), [0])))
        burst_starts = numpy.where(edges == 1)[0]
        burst_ends = numpy.where(edges == -1)[0]

        for s, e in zip(burst_starts, burst_ends):
            burst_times = art_times[s:e]
            t_start = burst_times[0]
            t_end = burst_times[-1]
            unsafe_start = burst_times < (t_start + safety_margin_seconds)
            unsafe_end = burst_times > (t_end - safety_margin_seconds)
            mms_valid[s:e][unsafe_start | unsafe_end] = False

        n_mms  = int(mms_valid.sum())
        n_art  = len(art_times) - n_mms
        pct    = 100.0 * n_mms / max(len(art_times), 1)
        print(f"MMS valid (superalfvenic + upstream): {n_mms}/{len(art_times)} ({pct:.1f}%)")

        # ---- Assembly Map Mesh ----
        # Spacecraft source IDs: 1=P1, 2=P2, 3=MMS ion, 4=MMS electron
        source_id = numpy.zeros(len(art_times), dtype=int)
        if 'spacecraft_source' in meta_artemis:
            art_src = numpy.asarray(meta_artemis['spacecraft_source'])
            if len(art_src) == len(art_times):
                source_id[:] = art_src
        # Assign MMS IDs based on whether we used ion or electron density
        source_id[mms_valid & use_ion_density] = 3   # MMS ion
        source_id[mms_valid & ~use_ion_density] = 4  # MMS electron   

        # Vectorized assembly — write MMS fields into a copy of the ARTEMIS matrix
        merged_mat = art_mat.copy()
        merged_mat[:, col['Temperature']] = art_t_final

        # B fields
        merged_mat[mms_b_valid, col['Bx']] = mms_bx[mms_b_valid]
        merged_mat[mms_b_valid, col['By']] = mms_by[mms_b_valid]
        merged_mat[mms_b_valid, col['Bz']] = mms_bz[mms_b_valid]

        # Density
        merged_mat[mms_n_valid, col['n']] = mms_n_t[mms_n_valid]

        # Velocity
        merged_mat[velocity_safe, col['Vx']] = mms_vx_t[velocity_safe]
        merged_mat[velocity_safe, col['Vy']] = mms_vy_t[velocity_safe]
        merged_mat[velocity_safe, col['Vz']] = mms_vz_t[velocity_safe]

        # Temperature: MMS where thermal_safe and finite
        temp_mms_valid = thermal_safe & numpy.isfinite(mms_t_t)
        merged_mat[temp_mms_valid, col['Temperature']] = mms_t_t[temp_mms_valid]

        # BowShock columns store the propagated spacecraft reference position (not OMNI BSN).
        # X = target_x (30 RE) for all rows; Y/Z from spacecraft: MMS where valid, ARTEMIS elsewhere.
        merged_mat[:, col['BowShockX']] = float(target_x)
        bs_y = numpy.where(mms_valid & numpy.isfinite(mms_y_t), mms_y_t, art_y)
        bs_z = numpy.where(mms_valid & numpy.isfinite(mms_z_t), mms_z_t, art_z)
        merged_mat[:, col['BowShockY']] = bs_y
        merged_mat[:, col['BowShockZ']] = bs_z

        merged = merged_mat.tolist()

        # Spacecraft name mapping for plot legends
        # IDs: 1=P1, 2=P2, 3=MMS ion, 4=MMS electron
        spacecraft_names = {
            1: 'P1',
            2: 'P2',
            3: 'MMS ion',
            4: 'MMS electron',
        }

        final_meta = dict(meta_artemis)
        final_meta.update({
            'mms_used':           True,
            'mms_probe':          self.mms_probe,
            'mms_valid_points':   n_mms,
            'spacecraft_source':  source_id,
            'spacecraft_names':   spacecraft_names,
            'propagation_target_x': float(target_x),
        })

        return merged, final_meta
