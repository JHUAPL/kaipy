# Standard modules
import collections
import datetime
import numpy
import kaipy.transform
from cdasws import CdasWs

from kaipy.solarWind.ARTEMIS import ARTEMIS
from kaipy.solarWind.SolarWind import SolarWind

RE_KM = 6371.0
MU0 = 4.0e-7 * numpy.pi
MP = 1.67e-27


class ARTMMS(ARTEMIS):
    """
    Merges THEMIS/ARTEMIS (dual-spacecraft P1+P2) with MMS and OMNI solar wind data.

    Priority per data class (B, V, n, T), independently: MMS > ARTEMIS P1/P2 > OMNI >
    interpolate. MMS is the most restrictive tier -- it is only used where a configurable
    set of "is MMS actually in the solar wind" gates all pass, and its valid intervals are
    trimmed on both edges to avoid the bow-shock/magnetosheath transition region. Small gaps
    within a tier are bridged by interpolation rather than triggering a tier switch. All three
    sources are propagated to the same X reference plane before merging.

    Within the MMS density class, electron density (DES) is primary; ion density (DIS) is
    substituted only where the electron/ion ratio is large and sustained.

    Every threshold governing MMS gating/edge-trimming/gap-bridging is a constructor
    parameter -- there is no validated "MMS is in the solar wind" criterion yet, so these are
    meant to be experimented with.

    Source IDs in metadata (`spacecraft_source`):
        1 = ARTEMIS P1
        2 = ARTEMIS P2
        3 = MMS ion
        4 = MMS electron
        5 = OMNI
        0 = ARTEMIS-interpolated / probe unclear
    """

    def __init__(self, t0=None, t1=None, doFilter=False, sigmaVal=3.0, mms_probe='1',
                 mms_cutoff_time=None, output_cadence_sec=1.0, target_x_re=30.0,
                 debug_window=None,
                 # MMS solar-wind gate: per-gate enable flags
                 mms_enable_spatial_gate=True, mms_enable_mlt_gate=True,
                 mms_enable_velocity_gate=True, mms_enable_obliquity_gate=True,
                 mms_enable_superalfvenic_gate=True, mms_enable_thermal_gate=False,
                 mms_enable_entropy_gate=False, mms_enable_jump_gate=True,
                 # MMS solar-wind gate: thresholds
                 mms_mlt_min=4.0, mms_mlt_max=16.0,
                 mms_min_sunward_vx=-200.0, mms_obliquity_ratio=0.9,
                 # Obliquity/deflection gate: |Vx|/|V| > mms_obliquity_ratio is a flow-deflection
                 # check -- Earth's magnetosheath deflects flow around the magnetopause, while
                 # every heliospheric solar-wind structure (CME, magnetic cloud, IP shock, SIR)
                 # stays quasi-radial, so this gate is structurally immune to the false-positive
                 # failure mode the other gates share (a genuine shock/CME jump in Vx/B/T can be
                 # mistaken for a bow-shock crossing; a deflected flow direction cannot be
                 # produced by a heliospheric structure at all). mms_obliquity_window_sec=0.0
                 # (default) evaluates it instantaneously per sample, same as before; set > 0 to
                 # instead gate on a causal trailing median of |Vx|/|V| over that many seconds,
                 # which stops an isolated, momentarily-radial sample from passing in the middle
                 # of an otherwise deflected/unsettled interval (the exact leak the jump/
                 # pass-fraction gates were papering over from the other direction).
                 mms_obliquity_window_sec=0.0,
                 mms_superalfvenic_factor=0.9, mms_thermal_max_K=1.0e7,
                 mms_entropy_ratio_max=15.0,
                 # MMS jump gate: causal, MMS-only shock/sheath detector. Maintains a trailing
                 # median baseline of |Vx|/|B|/Te over the preceding mms_jump_baseline_window_sec;
                 # trips when the baseline shows a simultaneous Vx reduction > mms_jump_dvx, B
                 # enhancement > mms_jump_db, and Te enhancement > mms_jump_dt_K, all at once.
                 # Once tripped, the baseline freezes permanently (no more trailing updates) so
                 # a sustained sheath dwell can't renormalize its own reference and silently
                 # stop looking anomalous -- a plain (non-freezing) rolling baseline was tested
                 # and does exactly that once the dwell outlasts the window.
                 mms_jump_baseline_window_sec=1800.0,
                 mms_jump_dvx=400.0, mms_jump_db=40.0, mms_jump_dt_K=9.28e5,
                 # MMS transition-region edge trimming + minimum dwell
                 mms_edge_buffer_start_sec=300.0, mms_edge_buffer_end_sec=300.0,
                 mms_min_burst_sec=900.0,
                 # MMS: close short gaps in the solar-wind validity mask itself before edge-trim
                 # /min-burst run, so brief flickering near a gate threshold doesn't fragment a
                 # genuinely long interval into many short, individually-discarded bursts.
                 mms_sw_close_gap_sec=180.0,
                 # MMS: mms_sw_close_gap_sec bridges any individual False-run shorter than its
                 # tolerance, which is right for a single genuine blip in an otherwise-settled
                 # interval -- but a plasma state that's rapidly, repeatedly flickering (many
                 # short raw-rejections back to back) gets stitched into one long "mostly True"
                 # run the same way, even though it was never actually settled. This gate rejects
                 # (bypassing mms_sw_close_gap_sec's bridging, same as the jump gate) wherever the
                 # RAW (pre-bridging) pass fraction over a centered mms_pass_fraction_window_sec
                 # window falls below mms_min_pass_fraction.
                 mms_enable_pass_fraction_gate=True,
                 mms_pass_fraction_window_sec=1800.0, mms_min_pass_fraction=0.6,
                 # MMS per-data-class gap-bridging tolerance (bridge small gaps, don't switch)
                 mms_max_gap_sec_b=600.0, mms_max_gap_sec_v=600.0,
                 mms_max_gap_sec_n=600.0, mms_max_gap_sec_t=600.0,
                 # MMS: for a rejected run wider than mms_reject_run_sec, exclude it from
                 # bridging entirely (falls straight through to ARTEMIS/OMNI) instead of
                 # partially bridging its two edges the way mms_max_gap_sec_* alone would --
                 # see __wide_gap_mask. Independent of mms_max_gap_sec_*, which still governs
                 # ordinary short/benign gaps.
                 mms_enable_full_reject_gap=True, mms_reject_run_sec=300.0,
                 # MMS ion/electron density sub-priority (electrons primary)
                 mms_ion_ne_ni_threshold=1.5, mms_ion_min_valid_sec=600.0,
                 mms_ion_pre_buffer_sec=120.0, mms_ion_dip_tolerance_sec=600.0,
                 mms_des_error_flag_max=0, mms_dis_error_flag_max=100,
                 # mms_max_gap_sec_n (used to bridge mms_ni's *value* across brief benign gaps)
                 # is far too generous a tolerance to also gate whether a stretch of ion data is
                 # trustworthy ENOUGH to justify switching to it in the first place -- e.g. if
                 # only ~2% of raw DIS samples in a window pass mms_dis_error_flag_max (a real
                 # case: DIS flagged "high sonic Mach number" on 98% of samples for two straight
                 # hours), those surviving samples are typically still close enough together
                 # that mms_max_gap_sec_n's bridging interpolates a "finite" mms_ni value
                 # everywhere anyway, silently erasing the rejection before __select_mms_density
                 # ever sees it -- the same category of bug as the jump/pass-fraction gates
                 # (a bridging tolerance meant for brief benign gaps defeats a gate meant to
                 # catch something sustained). mms_ion_raw_valid_gap_sec is a separate, much
                 # tighter tolerance used only to decide whether a genuinely fresh (unbridged)
                 # raw DIS sample exists near a given point, and that raw-freshness check (not
                 # mms_ni's bridged finiteness) is what actually gates the ne/ni ratio and
                 # sustained-switch detection -- mms_max_gap_sec_n still governs the VALUE once
                 # a switch is already legitimately established.
                 mms_ion_raw_valid_gap_sec=15.0,
                 # ARTEMIS tier: tolerance for regridding its (irregular) native timeline
                 art_regrid_gap_sec=30.0,
                 # Which value ARTMMS's own outer tier-priority merge uses for 'Temperature':
                 # 'omni': raw OMNI T for the entire run (bypasses tiering with ARTEMIS/MMS
                 # entirely -- see __merge). 'instrument': MMS(DES electron) > ARTEMIS(calibrated
                 # instrument) > OMNI(floor), tiered like B/V/n. 'artemis': ARTEMIS(calibrated
                 # instrument) > OMNI(floor), same as 'instrument' but with MMS excluded --
                 # MMS's DES-derived electron temperature is NOT a reliable solar-wind boundary
                 # value (FPI-DES truncates the ~10 eV solar-wind electron core at spacecraft
                 # potential, biasing the moment temperature up by 1-2 orders of magnitude in
                 # tenuous solar wind -- readings of several MK are this artifact, not real
                 # electron heating; see Rice et al. 2021, JGR 126, e2021JA029784), so this is
                 # the recommended option for anything downstream that actually uses Temperature.
                 # 'instrument'/'omni' also still separately select what value populates
                 # ARTEMIS's OWN 'Temperature'/'Temperature_Instrument' columns before this outer
                 # merge -- see ARTEMIS.__init__'s temperature_source ('artemis' maps to the same
                 # ARTEMIS-internal choice as 'instrument').
                 temperature_source='artemis',
                 # ARTEMIS tier: how the raw instrument temperature is calibrated against OMNI
                 # before it's used -- see ARTEMIS.__init__'s temperature_fit_method.
                 # 'linear': per-probe T_omni ~= a + b*T_instrument.
                 # 'velocity': Artemyev et al. (2018) T_omni ~= a*W + (b0+b1*W)*T_instrument,
                 # W = (|v_instrument|/400 km/s)^2.
                 temperature_fit_method='velocity',
                 # ARTEMIS tier: only affects temperature_fit_method='velocity' -- see
                 # ARTEMIS.__init__'s temperature_fit_robust. A handful of genuinely very fast
                 # (quality-passing) velocity samples give W values many times the typical
                 # magnitude, which are large-leverage points in the fit's design matrix and can
                 # drag the fitted coefficients for the ENTIRE probe/window (e.g. a fast
                 # shock/CME-front cluster early in the window corrupting the calibrated
                 # temperature everywhere else in that window). Default False (plain OLS,
                 # unchanged behavior); True fits with Huber-loss IRLS instead.
                 temperature_fit_robust=True,
                 # ARTEMIS tier: which propagated reference the per-probe calibration fit trains
                 # against -- see ARTEMIS.__init__'s temperature_fit_target. 'wind' (default
                 # here) fetches WI_H1_SWE's proton thermal speed (converted to temperature),
                 # filtered to fit_flag in {10, 11} (empirically the only values not concentrated
                 # on spurious alpha-contingency-driven spikes -- see fit_flag's docstring in
                 # ARTEMIS.py), and propagates it from WIND's own measured position -- bypassing
                 # OMNI's real-time T, which can carry substantial gaps (its own 9999999 K fill
                 # value) during exactly the dynamic events (shocks, CMEs) where the calibration
                 # target matters most. Validated against a real shock event: this recovers the
                 # true multi-MK proton heating (confirmed by WIND's own V/Np jumping in step)
                 # that an OMNI-calibrated fit missed entirely, staying flat throughout. 'omni'
                 # reverts to OMNI_HRO_1MIN's own T.
                 temperature_fit_target='wind',
                 # ARTEMIS tier: cross-check each probe's Vx against OMNI's own -- see
                 # ARTEMIS.__init__'s omni_velocity_consistency_check. Default False; deliberately
                 # narrow (only invalidates a probe at the specific instants it disagrees with
                 # OMNI by more than omni_velocity_max_deviation_kms, not for its whole session).
                 omni_velocity_consistency_check=False, omni_velocity_max_deviation_kms=200.0,
                 # ARTEMIS tier: internal (no OMNI/WIND dependency) P1-vs-P2 mutual-consistency
                 # check -- see ARTEMIS.__init__'s p1p2_disagreement_check. Default True: where
                 # P1 and P2 are both otherwise valid but sustainedly disagree on Vx, prefer P2
                 # (confirmed chronically cleaner) instead of deferring purely to the geometric
                 # r_perp_sse score.
                 p1p2_disagreement_check=True, p1p2_disagreement_max_kms=150.0,
                 p1p2_disagreement_min_sustained_sec=600.0,
                 # ARTEMIS tier: what Vx drives each P1/P2 sample's ballistic propagation delay
                 # -- see ARTEMIS.__init__'s propagation_velocity_mode. 'instantaneous' (default)
                 # uses each sample's own Vx (can stagger the shifted timeline unevenly when Vx
                 # is changing quickly); 'bulk' uses one median Vx for the whole probe/window;
                 # 'sliding' uses a centered rolling median over art_propagation_smooth_window_sec.
                 art_propagation_velocity_mode='sliding',
                 art_propagation_smooth_window_sec=1800.0,
                 # OMNI fallback tier
                 omni_max_gap_sec=21600.0, omni_fetch_buffer_min=30.0,
                 # Top-level toggle: also flag points where the *value* used came from
                 # mms_bridge()'s internal gap-fill (linear interpolation across a stretch
                 # where the MMS solar-wind mask was False), not a raw MMS sample. Without
                 # this, such points can read back as clean "MMS ion"/"MMS electron" --
                 # _removeBadData only ever sees a finite number and has no way to tell a
                 # genuine sample from an interpolated bridge. Default on since it reflects
                 # real data provenance; turn off if it shades too much of the plot for
                 # runs with frequent short mask dropouts.
                 mms_flag_gap_bridge_as_interp=True,
                 # Diagnostic toggle: the ballistic propagation delay (distance/Vx) normally
                 # divides by each sample's own instantaneous electron Vx, which can inject
                 # high-frequency timeline jitter if Vx is noisy on short timescales -- a
                 # turbulent solar wind sample right next to a much calmer one gets shifted by
                 # a visibly different amount even though the underlying flow is steady. Set
                 # True to instead drive every MMS propagation delay off one representative
                 # (median) electron Vx for the whole fetch window, isolating whether that
                 # per-point noise is contributing to variability seen downstream. Default
                 # False (unchanged, per-point behavior).
                 mms_propagation_use_mean_vx=True,
                 # Toggle: when True (default), reported V switches to DIS (ion) alongside n
                 # wherever use_ion_density is True, so a "MMS ion" row's B/V/n all come from
                 # the same instrument. Set False to always report DES (electron) velocity
                 # regardless of which density won, e.g. to check whether the DIS velocity
                 # substitution itself is contributing to variability/noise seen downstream.
                 mms_velocity_tracks_density=True):
        """
        Initialize ARTMMS.

        Args:
            t0 (datetime): Start time.
            t1 (datetime): End time.
            doFilter (bool): Apply coarse sigma-filtering. Default False.
            sigmaVal (float): Sigma threshold for coarse filtering. Default 3.0.
            mms_probe (str): MMS probe number ('1', '2', '3', or '4'). Default '1'.
            mms_cutoff_time (datetime): Absolute cutoff time for MMS data. Default None (no cutoff).
            output_cadence_sec (float): Cadence of the canonical output grid. Default 1.0.
            target_x_re (float): Common X (RE, GSM) reference plane all sources are propagated to.
            debug_window (tuple[datetime, datetime]): If given, print a gate-by-gate diagnostic
                table for this window. Default None (no diagnostic output).
            mms_enable_jump_gate (bool): Causal, MMS-only shock/sheath detector -- trips when a
                trailing-median baseline of |Vx|/|B|/Te shows a simultaneous Vx reduction,
                B enhancement, and Te enhancement (mms_jump_dvx/mms_jump_db/mms_jump_dt_K),
                then freezes its baseline permanently so a sustained sheath dwell can't
                renormalize its own reference. Default False (untested against events other
                than the one it was tuned against).
            mms_obliquity_window_sec (float): Default 0.0 (instantaneous per-sample check,
                unchanged behavior). When > 0, the obliquity/deflection gate
                (mms_enable_obliquity_gate) instead compares a causal trailing median of
                |Vx|/|V| over this many seconds against mms_obliquity_ratio, so an isolated
                momentarily-radial sample can't pass in the middle of an otherwise deflected
                interval. Recommended over leaning on mms_enable_jump_gate/
                mms_enable_pass_fraction_gate alone: flow deflection is a discriminator a
                heliospheric structure (CME, magnetic cloud, IP shock, SIR) cannot produce,
                whereas a Vx/B/T jump or an unsteady interval can.
            mms_enable_pass_fraction_gate (bool): Default False. Rejects (bypassing
                mms_sw_close_gap_sec's bridging) wherever the raw, pre-bridging gate pass
                fraction over a centered mms_pass_fraction_window_sec window is below
                mms_min_pass_fraction -- catches a rapidly, repeatedly flickering interval
                that mms_sw_close_gap_sec would otherwise stitch into one long "mostly
                True" run even though it was never actually settled.
            mms_pass_fraction_window_sec (float): Centered window width (seconds) for
                mms_enable_pass_fraction_gate. Default 1800.0 (30 min).
            mms_min_pass_fraction (float): Minimum raw pass fraction required within that
                window. Default 0.6.
            temperature_source (str): Which value ARTMMS's own outer merge uses for the final
                'Temperature' column -- 'omni', 'instrument' (default), or 'artemis'. 'omni'
                uses raw OMNI T for the whole run with no tiering. 'instrument' tiers
                MMS(DES electron) > ARTEMIS(calibrated instrument) > OMNI(floor). 'artemis' is
                the same tiering with MMS excluded -- recommended, since MMS's DES-derived
                electron temperature runs 1-2 orders of magnitude too hot in tenuous solar wind
                (FPI-DES core truncation at spacecraft potential, not real heating; Rice et al.
                2021). Independently of this outer choice, 'omni'/'instrument' (and 'artemis',
                which maps to 'instrument' here) also select what value populates ARTEMIS's own
                'Temperature' column before this merge -- see ARTEMIS.__init__. The other raw
                value is always still available in 'Temperature_Instrument'.
            temperature_fit_method (str): How the ARTEMIS tier's raw instrument temperature is
                calibrated against OMNI -- 'linear' (default) or 'velocity'. See
                ARTEMIS.__init__.
            temperature_fit_robust (bool): Default False. Only affects
                temperature_fit_method='velocity' -- fits with Huber-loss IRLS instead of plain
                OLS, so a few high-leverage fast-velocity samples can't drag the fitted
                calibration coefficients for the whole probe/window. See ARTEMIS.__init__'s
                temperature_fit_robust.
            temperature_fit_target (str): Default 'wind' -- calibrates the fit against WIND H1
                SWE proton thermal speed (quality-filtered to fit_flag in {10, 11}) instead of
                OMNI's own T, which can be substantially gap-filled during shocks/CMEs. 'omni'
                reverts to the OMNI-only behavior. See ARTEMIS.__init__'s temperature_fit_target.
            p1p2_disagreement_check (bool): Default True. Internal (no OMNI/WIND dependency)
                P1-vs-P2 mutual-consistency check -- where both probes are otherwise valid but
                sustainedly disagree on Vx by more than p1p2_disagreement_max_kms for at least
                p1p2_disagreement_min_sustained_sec, prefer P2 instead of the geometric
                r_perp_sse score. See ARTEMIS.__init__'s p1p2_disagreement_check.
            p1p2_disagreement_max_kms (float): Default 150.0. See ARTEMIS.__init__.
            p1p2_disagreement_min_sustained_sec (float): Default 600.0 (10 min). See
                ARTEMIS.__init__.
            art_propagation_velocity_mode (str): What Vx drives each ARTEMIS P1/P2 sample's
                ballistic propagation delay -- 'instantaneous' (default), 'bulk', or 'sliding'.
                See ARTEMIS.__init__'s propagation_velocity_mode.
            art_propagation_smooth_window_sec (float): Centered window width (seconds) for
                art_propagation_velocity_mode='sliding'. Default 1800.0 (30 min).
            mms_enable_full_reject_gap (bool): Default False. When True, an MMS-rejected run
                wider than mms_reject_run_sec is excluded from bridging across its entire
                width (falls straight through to ARTEMIS/OMNI), instead of mms_max_gap_sec_*
                partially bridging its two edges regardless of how small it's set -- for a
                run known to be untrustworthy for its full duration (e.g. MMS sitting in the
                magnetosheath for 15+ minutes), a sliver of MMS-sourced value at each edge is
                misleading, not a reasonable approximation.
            mms_reject_run_sec (float): Width (seconds) above which a rejected run triggers
                mms_enable_full_reject_gap. Default 1200.0 (20 min). Independent of
                mms_max_gap_sec_*, which still governs ordinary short/benign gaps.
            mms_flag_gap_bridge_as_interp (bool): Also mark points as interpolated where the
                value used came from mms_bridge()'s internal gap-fill (a real MMS-mask
                dropout bridged by linear interpolation) rather than a raw MMS sample --
                otherwise such points read back as clean "MMS ion"/"MMS electron" since
                _removeBadData only sees a finite number, not its provenance. Default True;
                set False if it shades too much of the plot for a run with many short mask
                dropouts.
            mms_propagation_use_mean_vx (bool): Diagnostic toggle. Default False uses each
                sample's own instantaneous electron Vx to compute its ballistic propagation
                delay (distance/Vx), same as before. True instead uses a single median
                electron Vx over the whole fetch window for every MMS propagation delay, to
                check whether per-point Vx noise is amplified into timeline jitter/variability
                by the per-sample division.
            mms_velocity_tracks_density (bool): Default True switches reported V to DIS
                (ion) alongside n wherever use_ion_density is True, so a "MMS ion" row's
                B/V/n all come from one instrument. Set False to always report DES
                (electron) velocity regardless of which density won.

            All `mms_*`/`art_*`/`omni_*` arguments tune the tiered-merge behavior described in
            the class docstring; every one has a default matching prior behavior where a prior
            value existed, but none of them are validated -- they are meant to be tuned.
        """
        # Initialize base SolarWind without triggering ARTEMIS.__read.
        SolarWind.__init__(self)

        self.filter = doFilter
        self.sigma = sigmaVal
        self.spacecraft = None   # needed by ARTEMIS helper methods
        self.mms_probe = mms_probe
        self.mms_cutoff_time = mms_cutoff_time
        self.output_cadence_sec = output_cadence_sec
        self.target_x_re = target_x_re
        self.debug_window = debug_window

        self.mms_enable_spatial_gate = mms_enable_spatial_gate
        self.mms_enable_mlt_gate = mms_enable_mlt_gate
        self.mms_enable_velocity_gate = mms_enable_velocity_gate
        self.mms_enable_obliquity_gate = mms_enable_obliquity_gate
        self.mms_enable_superalfvenic_gate = mms_enable_superalfvenic_gate
        self.mms_enable_thermal_gate = mms_enable_thermal_gate
        self.mms_enable_entropy_gate = mms_enable_entropy_gate
        self.mms_enable_jump_gate = mms_enable_jump_gate

        self.mms_mlt_min = mms_mlt_min
        self.mms_mlt_max = mms_mlt_max
        self.mms_min_sunward_vx = mms_min_sunward_vx
        self.mms_obliquity_ratio = mms_obliquity_ratio
        self.mms_obliquity_window_sec = mms_obliquity_window_sec
        self.mms_superalfvenic_factor = mms_superalfvenic_factor
        self.mms_thermal_max_K = mms_thermal_max_K
        self.mms_entropy_ratio_max = mms_entropy_ratio_max
        self.mms_jump_baseline_window_sec = mms_jump_baseline_window_sec
        self.mms_jump_dvx = mms_jump_dvx
        self.mms_jump_db = mms_jump_db
        self.mms_jump_dt_K = mms_jump_dt_K

        self.mms_edge_buffer_start_sec = mms_edge_buffer_start_sec
        self.mms_edge_buffer_end_sec = mms_edge_buffer_end_sec
        self.mms_min_burst_sec = mms_min_burst_sec
        self.mms_sw_close_gap_sec = mms_sw_close_gap_sec
        self.mms_enable_pass_fraction_gate = mms_enable_pass_fraction_gate
        self.mms_pass_fraction_window_sec = mms_pass_fraction_window_sec
        self.mms_min_pass_fraction = mms_min_pass_fraction

        self.mms_max_gap_sec_b = mms_max_gap_sec_b
        self.mms_max_gap_sec_v = mms_max_gap_sec_v
        self.mms_max_gap_sec_n = mms_max_gap_sec_n
        self.mms_max_gap_sec_t = mms_max_gap_sec_t
        self.mms_enable_full_reject_gap = mms_enable_full_reject_gap
        self.mms_reject_run_sec = mms_reject_run_sec

        self.mms_ion_ne_ni_threshold = mms_ion_ne_ni_threshold
        self.mms_ion_min_valid_sec = mms_ion_min_valid_sec
        self.mms_ion_pre_buffer_sec = mms_ion_pre_buffer_sec
        self.mms_ion_dip_tolerance_sec = mms_ion_dip_tolerance_sec
        self.mms_des_error_flag_max = mms_des_error_flag_max
        self.mms_dis_error_flag_max = mms_dis_error_flag_max
        self.mms_ion_raw_valid_gap_sec = mms_ion_raw_valid_gap_sec

        self.art_regrid_gap_sec = art_regrid_gap_sec
        if temperature_source not in ('omni', 'instrument', 'artemis'):
            raise ValueError(
                f"temperature_source must be 'omni', 'instrument', or 'artemis', got {temperature_source!r}"
            )
        # ARTMMS's own outer tier-priority merge (see __merge) reads the original value, kept
        # here; ARTEMIS.__readData (inherited -- ARTMMS never calls ARTEMIS.__init__, so it reads
        # self.temperature_source directly) only understands 'omni'/'instrument', so translate
        # 'artemis' to 'instrument' before it's set -- 'artemis' still wants ARTEMIS's own
        # column to be the calibrated instrument value, it only additionally excludes MMS from
        # the outer merge.
        self.temperature_tier = temperature_source
        self.temperature_source = 'instrument' if temperature_source == 'artemis' else temperature_source
        if temperature_fit_method not in ('linear', 'velocity'):
            raise ValueError(f"temperature_fit_method must be 'linear' or 'velocity', got {temperature_fit_method!r}")
        self.temperature_fit_method = temperature_fit_method
        self.temperature_fit_robust = temperature_fit_robust
        if temperature_fit_target not in ('omni', 'wind'):
            raise ValueError(f"temperature_fit_target must be 'omni' or 'wind', got {temperature_fit_target!r}")
        self.temperature_fit_target = temperature_fit_target
        self.omni_velocity_consistency_check = omni_velocity_consistency_check
        self.omni_velocity_max_deviation_kms = omni_velocity_max_deviation_kms
        self.p1p2_disagreement_check = p1p2_disagreement_check
        self.p1p2_disagreement_max_kms = p1p2_disagreement_max_kms
        self.p1p2_disagreement_min_sustained_sec = p1p2_disagreement_min_sustained_sec
        if art_propagation_velocity_mode not in ('instantaneous', 'bulk', 'sliding'):
            raise ValueError(
                f"art_propagation_velocity_mode must be 'instantaneous', 'bulk', or 'sliding', "
                f"got {art_propagation_velocity_mode!r}"
            )
        # Names match ARTEMIS's own attributes (no 'art_' prefix) since _ARTEMIS__readData reads
        # self.propagation_velocity_mode/self.propagation_smooth_window_sec directly -- ARTMMS
        # never calls ARTEMIS.__init__, so these have to be set here too, same as
        # temperature_source/temperature_fit_method above.
        self.propagation_velocity_mode = art_propagation_velocity_mode
        self.propagation_smooth_window_sec = art_propagation_smooth_window_sec

        self.omni_max_gap_sec = omni_max_gap_sec
        self.omni_fetch_buffer_min = omni_fetch_buffer_min

        self.mms_flag_gap_bridge_as_interp = mms_flag_gap_bridge_as_interp
        self.mms_propagation_use_mean_vx = mms_propagation_use_mean_vx
        self.mms_velocity_tracks_density = mms_velocity_tracks_density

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

        self.__read(t0, t1)

    # ------------------------------------------------------------------
    # Generic helpers shared by every tier / data class
    # ------------------------------------------------------------------

    @staticmethod
    def __interp_finite(x_new, x_old, y_old, max_gap_seconds=300.0):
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

    @staticmethod
    def __nearest_categorical(x_new, x_old, y_old, max_gap_seconds=numpy.inf):
        """Nearest-neighbor regrid for discrete/categorical values (e.g. spacecraft source id)."""
        x_old = numpy.asarray(x_old, dtype=float)
        y_old = numpy.asarray(y_old, dtype=float)
        good = numpy.isfinite(x_old)
        if good.sum() == 0:
            return numpy.zeros(len(x_new), dtype=int)
        xg, yg = x_old[good], y_old[good]
        ri = numpy.clip(numpy.searchsorted(xg, x_new, side='left'), 0, len(xg) - 1)
        li = numpy.clip(ri - 1, 0, len(xg) - 1)
        use_left = numpy.abs(x_new - xg[li]) <= numpy.abs(xg[ri] - x_new)
        nearest = numpy.where(use_left, li, ri)
        d = numpy.abs(x_new - xg[nearest])
        out = numpy.where(d <= max_gap_seconds, yg[nearest], 0)
        return out.astype(int)

    @staticmethod
    def __trim_edges(valid_mask, times, start_buffer_sec, end_buffer_sec):
        """Shrink each contiguous True run by `start_buffer_sec`/`end_buffer_sec` on its edges."""
        valid_mask = numpy.asarray(valid_mask, dtype=bool).copy()
        edges = numpy.diff(numpy.concatenate(([0], valid_mask.astype(int), [0])))
        starts = numpy.where(edges == 1)[0]
        ends = numpy.where(edges == -1)[0]
        for s, e in zip(starts, ends):
            seg_times = times[s:e]
            keep = (seg_times >= seg_times[0] + start_buffer_sec) & \
                   (seg_times <= seg_times[-1] - end_buffer_sec)
            valid_mask[s:e] = keep
        return valid_mask

    @staticmethod
    def __enforce_min_burst(valid_mask, times, min_burst_sec):
        """Drop contiguous True runs shorter than `min_burst_sec`."""
        valid_mask = numpy.asarray(valid_mask, dtype=bool).copy()
        edges = numpy.diff(numpy.concatenate(([0], valid_mask.astype(int), [0])))
        starts = numpy.where(edges == 1)[0]
        ends = numpy.where(edges == -1)[0]
        for s, e in zip(starts, ends):
            if times[e - 1] - times[s] < min_burst_sec:
                valid_mask[s:e] = False
        return valid_mask

    @staticmethod
    def __close_gaps(valid_mask, times, max_gap_sec):
        """
        Fill interior False runs no longer than `max_gap_sec`, bounded by True on both sides.
        Applied to the validity *mask* itself (before burst-length/edge-trim logic runs), so a
        real long solar-wind interval isn't fragmented into hundreds of short, individually
        untrustworthy bursts just because the underlying gate condition (e.g. vx < threshold)
        flickers briefly near its boundary. Leading/trailing False runs are left alone -- only
        gaps genuinely bounded by valid data on both sides are bridged.
        """
        valid_mask = numpy.asarray(valid_mask, dtype=bool).copy()
        inv_edges = numpy.diff(numpy.concatenate(([0], (~valid_mask).astype(int), [0])))
        starts = numpy.where(inv_edges == 1)[0]
        ends = numpy.where(inv_edges == -1)[0]
        for s, e in zip(starts, ends):
            if s == 0 or e == len(valid_mask):
                continue
            if times[e - 1] - times[s] <= max_gap_sec:
                valid_mask[s:e] = True
        return valid_mask

    @staticmethod
    def __close_gaps_where(valid_mask, times, max_gap_sec, allowed_gap_mask):
        """
        Like `__close_gaps`, but a False run is only bridged if every point within it also
        satisfies `allowed_gap_mask` -- lets a specific, known-benign cause of a gap (e.g. one
        channel missing while a related one stays valid) be bridged with its own, more
        generous tolerance, without also bridging gaps caused by something else entirely
        (e.g. a genuinely measured low value) that happen to pass through the same stretch.
        """
        valid_mask = numpy.asarray(valid_mask, dtype=bool).copy()
        inv_edges = numpy.diff(numpy.concatenate(([0], (~valid_mask).astype(int), [0])))
        starts = numpy.where(inv_edges == 1)[0]
        ends = numpy.where(inv_edges == -1)[0]
        for s, e in zip(starts, ends):
            if s == 0 or e == len(valid_mask):
                continue
            if not allowed_gap_mask[s:e].all():
                continue
            if times[e - 1] - times[s] <= max_gap_sec:
                valid_mask[s:e] = True
        return valid_mask

    @staticmethod
    def __wide_gap_mask(valid_mask, times, reject_run_sec):
        """
        True wherever `valid_mask` is False AND that specific False-run's total width exceeds
        `reject_run_sec`. Used to force such a run to NaN across its *entire* width when
        bridging values (as opposed to the mask itself) -- __interp_finite's edge-distance gap
        check will otherwise partially bridge a run this wide from both ends regardless of how
        small max_gap_sec is set (the point immediately next to the boundary is always only
        ~one sample from a valid neighbor), leaving a misleading MMS-sourced sliver at each edge
        of a run that's supposed to be rejected outright. This is a separate, independent
        concept from max_gap_sec: max_gap_sec governs how far a *short, benign* gap can be
        smoothly bridged; this governs whether a *long, untrustworthy* run should contribute
        any bridged value at all.
        """
        valid_mask = numpy.asarray(valid_mask, dtype=bool)
        times = numpy.asarray(times, dtype=float)
        out = numpy.zeros(len(valid_mask), dtype=bool)
        inv_edges = numpy.diff(numpy.concatenate(([0], (~valid_mask).astype(int), [0])))
        starts = numpy.where(inv_edges == 1)[0]
        ends = numpy.where(inv_edges == -1)[0]
        for s, e in zip(starts, ends):
            if e > s and (times[e - 1] - times[s]) > reject_run_sec:
                out[s:e] = True
        return out

    @staticmethod
    def __rolling_pass_fraction_mask(raw_mask, times, window_sec, min_fraction):
        """
        True ("safe") wherever the RAW (pre-__close_gaps) pass fraction of `raw_mask` over a
        window of width `window_sec` centered on that point is >= `min_fraction`. Computed
        from the raw mask specifically so a rapidly, repeatedly flickering interval -- many
        short raw-rejections back to back, which __close_gaps would otherwise stitch into one
        long "mostly True" run even though the underlying state was never actually settled --
        gets caught, unlike a single genuine short blip inside an otherwise consistently-
        passing interval (which keeps a high local pass fraction and stays unaffected).
        """
        raw_mask = numpy.asarray(raw_mask, dtype=bool)
        times = numpy.asarray(times, dtype=float)
        n = len(raw_mask)
        out = numpy.zeros(n, dtype=bool)
        if n == 0:
            return out
        cum = numpy.concatenate(([0], numpy.cumsum(raw_mask.astype(int))))
        half = window_sec / 2.0
        j0 = j1 = 0
        for i in range(n):
            while j0 < n and times[j0] < times[i] - half:
                j0 += 1
            if j1 < j0:
                j1 = j0
            while j1 < n and times[j1] <= times[i] + half:
                j1 += 1
            count = j1 - j0
            if count > 0:
                out[i] = (cum[j1] - cum[j0]) / count >= min_fraction
        return out

    @staticmethod
    def __causal_trailing_median(times, values, window_sec):
        """
        Causal trailing median of `values` over the preceding `window_sec` (inclusive of the
        current point), recomputed fresh at every step -- unlike __mms_jump_gate, there is no
        permanent-freeze state here, since this tracks a continuously-fluctuating quantity
        (e.g. flow deflection) rather than detecting and remembering a one-time departure.
        """
        times = numpy.asarray(times, dtype=float)
        values = numpy.asarray(values, dtype=float)
        n = len(times)
        out = numpy.full(n, numpy.nan)
        hist_t = collections.deque()
        hist_v = collections.deque()
        for i in range(n):
            while hist_t and hist_t[0] < times[i] - window_sec:
                hist_t.popleft(); hist_v.popleft()
            if numpy.isfinite(values[i]):
                hist_t.append(times[i]); hist_v.append(values[i])
            if hist_v:
                out[i] = numpy.median(hist_v)
        return out

    @staticmethod
    def __propagate_to_x(x_re, t_sec, vx_kms, target_x_re):
        """Flat-front ballistic propagation delay, same convention as ARTEMIS's own (signed, no abs)."""
        dist_km = (target_x_re - x_re) * RE_KM
        with numpy.errstate(divide='ignore', invalid='ignore'):
            delay = numpy.where(numpy.isfinite(vx_kms) & (vx_kms != 0), dist_km / vx_kms, numpy.nan)
        return t_sec + delay

    def __clean(self, arr, abs_max=None):
        """Replace bad fill values and optional abs-max outliers with NaN."""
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
        """Full ARTMMS pipeline: canonical grid + ARTEMIS/MMS/OMNI tiered merge."""
        print("\n=== ARTMMS: LOADING ARTEMIS BASELINE ===")
        (startDate, art_dates_native, art_data_native, art_names, meta_artemis) = \
            self._ARTEMIS__readData(t0, t1)

        n_pts = int(round((t1 - t0).total_seconds() / self.output_cadence_sec)) + 1
        art_times_sec = numpy.arange(n_pts) * self.output_cadence_sec
        art_dates = [t0 + datetime.timedelta(seconds=float(s)) for s in art_times_sec]

        col = {name: i for i, name in enumerate(art_names)}
        art_mat_native = numpy.asarray(art_data_native, dtype=float)
        art_native_sec = art_mat_native[:, col['Time']] * 60.0   # ARTEMIS's Time column is minutes

        art_grid = {}
        for name in art_names:
            if name == 'Time':
                continue
            art_grid[name] = self.__interp_finite(
                art_times_sec, art_native_sec, art_mat_native[:, col[name]], self.art_regrid_gap_sec
            )

        art_src_native = numpy.asarray(
            meta_artemis.get('spacecraft_source', numpy.zeros(len(art_native_sec))), dtype=float
        )
        art_source = self.__nearest_categorical(art_times_sec, art_native_sec, art_src_native)

        if numpy.isfinite(art_grid['Temperature']).any() and \
                numpy.nanmedian(art_grid['Temperature']) < 1000.0:
            print(f"[Unit Guard] Detected ARTEMIS temperature in eV "
                  f"(median: {numpy.nanmedian(art_grid['Temperature']):.1f} eV). Converting to Kelvin...")
            art_grid['Temperature'] = art_grid['Temperature'] * 11604.55

        print("\n=== ARTMMS: FETCHING MMS DATA ===")
        mms = self.__fetch_mms(t0, t1)

        print("\n=== ARTMMS: FETCHING OMNI DATA ===")
        omni = self.__fetch_omni(t0, t1, art_times_sec)

        print("\n=== ARTMMS: MERGING MMS + ARTEMIS + OMNI ===")
        final_mat, final_meta, mms_bridge_used = self.__merge(
            t0, art_times_sec, art_dates, art_grid, art_names, art_source, mms, omni, meta_artemis
        )

        print("\n=== ARTMMS: FINAL MERGE VALIDATION ===")
        final_data = final_mat.tolist()
        (dataArray, hasBeenInterpolated) = self._removeBadData(final_data, art_names)
        print(f"  Final data: {len(dataArray)} rows")

        if self.mms_flag_gap_bridge_as_interp and mms_bridge_used:
            # `_removeBadData` above only ever sees finite-vs-NaN, so a value that mms_bridge()
            # linearly filled across a real gap in the MMS solar-wind mask reads back as clean
            # -- flag it here explicitly instead, using art_names' column order (offset by one
            # since hasBeenInterpolated has no 'Time' column).
            col = {name: i for i, name in enumerate(art_names)}
            n_flagged = 0
            for name, was_bridged in mms_bridge_used.items():
                if name not in col:
                    continue
                idx = col[name] - 1
                already = hasBeenInterpolated[:, idx].astype(bool)
                n_flagged += int((was_bridged & ~already).sum())
                hasBeenInterpolated[:, idx] = already | was_bridged
            if n_flagged > 0:
                print(f"  Flagging {n_flagged} additional point(s) as interpolated "
                      f"(MMS gap-bridged, not a raw sample -- mms_flag_gap_bridge_as_interp=True)")

        self._storeDataDict(art_dates, dataArray, hasBeenInterpolated)
        self._ARTEMIS__appendMetaData(startDate, t0, t1, final_meta)
        self._appendDerivedQuantities()

    # ------------------------------------------------------------------
    # MMS data fetch (no OMNI here -- OMNI is fetched/handled independently
    # so an MMS outage never takes the OMNI fallback tier down with it)
    # ------------------------------------------------------------------

    def __fetch_mms(self, t0, t1):
        """
        Fetch MMS FGM (survey), FPI-DES (fast), FPI-DIS (fast), and MEC ephemeris from CDAWeb.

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
            _, fgm = self._ARTEMIS__cdas_get_data(
                cdas, f'MMS{probe}_FGM_SRVY_L2',
                [f'mms{probe}_fgm_b_gsm_srvy_l2', f'mms{probe}_fgm_flag_srvy_l2'],
                t0r, t1r
            )

            _, fpi = self._ARTEMIS__cdas_get_data(
                cdas, f'MMS{probe}_FPI_FAST_L2_DES-MOMS',
                [
                    f'mms{probe}_des_bulkv_gse_fast',
                    f'mms{probe}_des_numberdensity_fast',
                    f'mms{probe}_des_temppara_fast',
                    f'mms{probe}_des_tempperp_fast',
                    f'mms{probe}_des_errorflags_fast',
                ],
                t0r, t1r
            )

            _, mec = self._ARTEMIS__cdas_get_data(
                cdas, f'MMS{probe}_MEC_SRVY_L2_EPHT89D',
                [f'mms{probe}_mec_r_gse'],
                t0r, t1r
            )
        except Exception as e:
            print(f"MMS data fetch failed: {e}")
            return None

        try:
            _, fpi_dis = self._ARTEMIS__cdas_get_data(
                cdas, f'MMS{probe}_FPI_FAST_L2_DIS-MOMS',
                [
                    f'mms{probe}_dis_numberdensity_fast',
                    f'mms{probe}_dis_bulkv_gse_fast',
                    f'mms{probe}_dis_errorflags_fast',
                ],
                t0r, t1r
            )
        except Exception as e:
            print(f"  MMS FPI-DIS unavailable, ion density substitution disabled: {e}")
            fpi_dis = None

        fgm_time = fgm['Epoch']
        B_raw = numpy.array(fgm[f'mms{probe}_fgm_b_gsm_srvy_l2'], dtype=float)
        B = self.__clean(B_raw[:, :3])
        Bmag = self.__clean(B_raw[:, 3])
        fgm_flags = numpy.array(fgm[f'mms{probe}_fgm_flag_srvy_l2'], dtype=int)
        bad_fgm = (fgm_flags != 0)
        B[bad_fgm, :] = numpy.nan
        Bmag[bad_fgm] = numpy.nan

        fpi_time = fpi['Epoch']
        vel_gse = self.__clean(numpy.array(fpi[f'mms{probe}_des_bulkv_gse_fast'], dtype=float))
        vel = numpy.full_like(vel_gse, numpy.nan)
        for i, dt in enumerate(fpi_time):
            if numpy.isfinite(vel_gse[i, 0]):
                v_rot = kaipy.transform.GSEtoGSM(vel_gse[i, 0], vel_gse[i, 1], vel_gse[i, 2], dt)
                vel[i, 0], vel[i, 1], vel[i, 2] = v_rot[0], v_rot[1], v_rot[2]

        dens = self.__clean(numpy.array(fpi[f'mms{probe}_des_numberdensity_fast'], dtype=float))
        Tp = self.__clean(numpy.array(fpi[f'mms{probe}_des_temppara_fast'], dtype=float))
        Tperp = self.__clean(numpy.array(fpi[f'mms{probe}_des_tempperp_fast'], dtype=float))
        temp_eV = (Tp + 2.0 * Tperp) / 3.0
        temp_K = temp_eV * 11604.0

        des_flags = numpy.array(fpi[f'mms{probe}_des_errorflags_fast'], dtype=int)
        bad_des = (des_flags > self.mms_des_error_flag_max)
        vel[bad_des, :] = numpy.nan
        dens[bad_des] = numpy.nan
        temp_K[bad_des] = numpy.nan

        if fpi_dis is not None:
            dis_time = fpi_dis['Epoch']
            ion_dens = self.__clean(numpy.array(fpi_dis[f'mms{probe}_dis_numberdensity_fast'], dtype=float))
            dis_err = numpy.array(fpi_dis[f'mms{probe}_dis_errorflags_fast'], dtype=int)
            bad_dis = (dis_err > self.mms_dis_error_flag_max)

            dis_vel_gse = self.__clean(numpy.array(fpi_dis[f'mms{probe}_dis_bulkv_gse_fast'], dtype=float))
            ion_vel = numpy.full_like(dis_vel_gse, numpy.nan)
            for i, dt in enumerate(dis_time):
                if numpy.isfinite(dis_vel_gse[i, 0]):
                    v_rot = kaipy.transform.GSEtoGSM(dis_vel_gse[i, 0], dis_vel_gse[i, 1], dis_vel_gse[i, 2], dt)
                    ion_vel[i, 0], ion_vel[i, 1], ion_vel[i, 2] = v_rot[0], v_rot[1], v_rot[2]
            ion_dens[bad_dis] = numpy.nan
            ion_vel[bad_dis, :] = numpy.nan
        else:
            dis_time, ion_dens, ion_vel = None, None, None

        mec_time = mec['Epoch']
        pos_re_gse = numpy.array(mec[f'mms{probe}_mec_r_gse'], dtype=float) / RE_KM
        pos_re = numpy.full_like(pos_re_gse, numpy.nan)
        for i, dt in enumerate(mec_time):
            if numpy.isfinite(pos_re_gse[i, 0]):
                p_rot = kaipy.transform.GSEtoGSM(pos_re_gse[i, 0], pos_re_gse[i, 1], pos_re_gse[i, 2], dt)
                pos_re[i, 0], pos_re[i, 1], pos_re[i, 2] = p_rot[0], p_rot[1], p_rot[2]

        v_mag = numpy.sqrt(numpy.sum(vel ** 2, axis=1))
        vx = vel[:, 0]
        bad_vel = (
            (~numpy.isfinite(vx)) |
            (vx > 0) |
            (numpy.abs(vx) < 0.60 * numpy.where(v_mag > 0, v_mag, numpy.nan))
        )
        vel[bad_vel, :] = numpy.nan
        dens[bad_vel] = numpy.nan
        temp_K[bad_vel] = numpy.nan

        print(f"MMS{probe}: FGM={len(fgm_time)} pts, FPI={len(fpi_time)} pts, MEC={len(mec_time)} pts, "
              f"valid velocity: {int(numpy.isfinite(vx).sum())}/{len(fpi_time)}")

        return {
            'fgm_time': fgm_time, 'B': B, 'Bmag': Bmag,
            'fpi_time': fpi_time, 'vel': vel, 'density': dens, 'temp_K': temp_K,
            'dis_time': dis_time, 'ion_density': ion_dens, 'ion_vel': ion_vel,
            'mec_time': mec_time, 'pos_re': pos_re,
        }

    # ------------------------------------------------------------------
    # OMNI fallback tier
    # ------------------------------------------------------------------

    def __fetch_omni(self, t0, t1, art_times_sec):
        """
        Fetch OMNI HRO 1-min B/V/n/T, propagate from BSN_x to `target_x_re`, and grid onto
        `art_times_sec`. Returns dict of canonical-grid arrays, or None on failure.
        """
        cdas = CdasWs()
        buffer = datetime.timedelta(minutes=self.omni_fetch_buffer_min)
        t0b, t1b = t0 - buffer, t1 + buffer
        t0r, t1r = t0b.strftime("%Y-%m-%dT%H:%M:%SZ"), t1b.strftime("%Y-%m-%dT%H:%M:%SZ")

        try:
            _, fOMNI = self._ARTEMIS__cdas_get_data(
                cdas, 'OMNI_HRO_1MIN',
                ['BX_GSE', 'BY_GSE', 'BZ_GSE', 'Vx', 'Vy', 'Vz', 'proton_density', 'T', 'BSN_x'],
                t0r, t1r
            )
        except Exception as e:
            print(f"OMNI data fetch failed: {e}")
            return None

        omni_time = fOMNI['Epoch']
        omni_td = numpy.array([(dt - t0).total_seconds() for dt in omni_time])

        B_gse = self.__clean(numpy.column_stack([fOMNI['BX_GSE'], fOMNI['BY_GSE'], fOMNI['BZ_GSE']]))
        V_gse = self.__clean(numpy.column_stack([fOMNI['Vx'], fOMNI['Vy'], fOMNI['Vz']]), abs_max=2000.0)
        n = self.__clean(numpy.array(fOMNI['proton_density'], dtype=float), abs_max=10000.0)
        T = self.__clean(numpy.array(fOMNI['T'], dtype=float))
        bsn_x = self.__clean(numpy.array(fOMNI['BSN_x'], dtype=float), abs_max=300.0)

        B_gsm = numpy.full_like(B_gse, numpy.nan)
        V_gsm = numpy.full_like(V_gse, numpy.nan)
        for i, dt in enumerate(omni_time):
            if numpy.isfinite(B_gse[i, 0]):
                b_rot = kaipy.transform.GSEtoGSM(B_gse[i, 0], B_gse[i, 1], B_gse[i, 2], dt)
                B_gsm[i, 0], B_gsm[i, 1], B_gsm[i, 2] = b_rot[0], b_rot[1], b_rot[2]
            if numpy.isfinite(V_gse[i, 0]):
                v_rot = kaipy.transform.GSEtoGSM(V_gse[i, 0], V_gse[i, 1], V_gse[i, 2], dt)
                V_gsm[i, 0], V_gsm[i, 1], V_gsm[i, 2] = v_rot[0], v_rot[1], v_rot[2]

        vx = V_gsm[:, 0]
        shifted_td = self.__propagate_to_x(bsn_x, omni_td, vx, self.target_x_re)
        sort_idx = numpy.argsort(shifted_td)
        shifted_td_sorted = shifted_td[sort_idx]

        def grid(col):
            return self.__interp_finite(art_times_sec, shifted_td_sorted, col[sort_idx], self.omni_max_gap_sec)

        result = {
            'bx': grid(B_gsm[:, 0]), 'by': grid(B_gsm[:, 1]), 'bz': grid(B_gsm[:, 2]),
            'vx': grid(V_gsm[:, 0]), 'vy': grid(V_gsm[:, 1]), 'vz': grid(V_gsm[:, 2]),
            'n': grid(n), 't': grid(T),
        }
        n_used = int(numpy.isfinite(result['bx']).sum())
        print(f"OMNI: {len(omni_time)} native pts, {n_used}/{len(art_times_sec)} gridded pts finite for B")
        return result

    # ------------------------------------------------------------------
    # MMS solar-wind gate
    # ------------------------------------------------------------------

    @staticmethod
    def __mms_jump_gate(times, vx_abs, bmag, temp_K, window_sec, d_vx, d_b, d_t):
        """
        Causal, MMS-only shock/sheath detector, no external reference needed. Maintains a
        trailing median baseline of |Vx|/|B|/Te over the preceding `window_sec`; trips when
        the baseline shows a simultaneous Vx reduction > d_vx, B enhancement > d_b, and Te
        enhancement > d_t. Once tripped, the baseline freezes permanently -- a plain
        (non-freezing) rolling baseline was tested and re-normalizes to the new (sheath) state
        once the dwell outlasts the window, silently going quiet for the remainder of a long
        sheath encounter; freezing avoids that.

        Returns a bool array, True where a jump has been detected (i.e. NOT solar wind).
        """
        n_pts = len(times)
        flagged = numpy.zeros(n_pts, dtype=bool)
        hist_t = collections.deque()
        hist_vx = collections.deque()
        hist_b = collections.deque()
        hist_temp = collections.deque()
        frozen = False
        frozen_vals = (numpy.nan, numpy.nan, numpy.nan)
        for i in range(n_pts):
            while hist_t and hist_t[0] < times[i] - window_sec:
                hist_t.popleft(); hist_vx.popleft(); hist_b.popleft(); hist_temp.popleft()
            if frozen:
                base_vx, base_b, base_t = frozen_vals
            elif len(hist_vx) >= 5:
                base_vx, base_b, base_t = numpy.median(hist_vx), numpy.median(hist_b), numpy.median(hist_temp)
            else:
                base_vx, base_b, base_t = numpy.nan, numpy.nan, numpy.nan

            point_finite = numpy.isfinite(vx_abs[i]) and numpy.isfinite(bmag[i]) and numpy.isfinite(temp_K[i])
            if point_finite and numpy.isfinite(base_vx):
                is_jump = ((base_vx - vx_abs[i]) > d_vx) and ((bmag[i] - base_b) > d_b) and ((temp_K[i] - base_t) > d_t)
            else:
                is_jump = False
            flagged[i] = is_jump

            if is_jump and not frozen:
                frozen = True
                frozen_vals = (base_vx, base_b, base_t)
            if not frozen and point_finite:
                hist_t.append(times[i]); hist_vx.append(vx_abs[i]); hist_b.append(bmag[i]); hist_temp.append(temp_K[i])
        return flagged

    def __mms_solar_wind_gates(self, times, mms_x, mms_mlt, vx, vy, vz, bmag, n, temp_K, art_entropy):
        """
        Combine every (independently togglable) MMS-in-the-solar-wind gate into one mask, EXCEPT
        the jump gate, which is returned separately (see mms_enable_jump_gate). The jump gate's
        rejections must not be run through __close_gaps downstream -- that step exists to bridge
        brief threshold-flicker in the other gates, but the jump gate's False stretches mean an
        actual departure was detected, and a short one getting silently bridged away by a tool
        meant for unrelated noise would defeat the point of adding it.
        """
        n_pts = len(mms_x)
        true_arr = numpy.ones(n_pts, dtype=bool)
        v_mag = numpy.sqrt(vx ** 2 + vy ** 2 + vz ** 2)

        spatial_safe = (numpy.isfinite(mms_x) & (mms_x > 8)) if self.mms_enable_spatial_gate else true_arr

        if self.mms_enable_mlt_gate:
            mlt_safe = numpy.isfinite(mms_mlt) & (mms_mlt >= self.mms_mlt_min) & (mms_mlt < self.mms_mlt_max)
        else:
            mlt_safe = true_arr

        if self.mms_enable_velocity_gate:
            velocity_safe = numpy.isfinite(vx) & numpy.isfinite(v_mag) & (vx < self.mms_min_sunward_vx)
        else:
            velocity_safe = true_arr

        if self.mms_enable_obliquity_gate:
            deflection_ratio = numpy.where(numpy.isfinite(v_mag) & (v_mag > 0), numpy.abs(vx) / v_mag, numpy.nan)
            if self.mms_obliquity_window_sec > 0:
                deflection_ratio = self.__causal_trailing_median(times, deflection_ratio, self.mms_obliquity_window_sec)
            obliquity_safe = (
                numpy.isfinite(deflection_ratio) & (deflection_ratio > self.mms_obliquity_ratio) &
                (numpy.abs(vy) <= numpy.abs(vx)) & (numpy.abs(vz) <= numpy.abs(vx))
            )
        else:
            obliquity_safe = true_arr

        B_si = bmag * 1.0e-9
        n_si = numpy.where(numpy.isfinite(n) & (n > 0), n * 1.0e6, numpy.nan)
        va_km_s = numpy.where(
            numpy.isfinite(B_si) & numpy.isfinite(n_si),
            (B_si / numpy.sqrt(MU0 * n_si * MP)) / 1000.0, numpy.nan
        )
        if self.mms_enable_superalfvenic_gate:
            superalfvenic = numpy.where(numpy.isfinite(va_km_s), v_mag > va_km_s * self.mms_superalfvenic_factor, True)
        else:
            superalfvenic = true_arr

        thermal_safe = (numpy.isfinite(temp_K) & (temp_K < self.mms_thermal_max_K)) \
            if self.mms_enable_thermal_gate else true_arr

        if self.mms_enable_entropy_gate:
            gamma = 5.0 / 3.0
            mms_entropy = numpy.where(numpy.isfinite(n) & (n > 0), temp_K / (n ** (gamma - 1.0)), numpy.nan)
            entropy_ratio = mms_entropy / art_entropy
            entropy_safe = numpy.where(numpy.isfinite(entropy_ratio), entropy_ratio < self.mms_entropy_ratio_max, True)
        else:
            entropy_safe = true_arr

        if self.mms_enable_jump_gate:
            jumped = self.__mms_jump_gate(
                times, numpy.abs(vx), bmag, temp_K, self.mms_jump_baseline_window_sec,
                self.mms_jump_dvx, self.mms_jump_db, self.mms_jump_dt_K
            )
            jump_safe = ~jumped
        else:
            jump_safe = true_arr

        return (spatial_safe & mlt_safe & velocity_safe & obliquity_safe & superalfvenic &
                thermal_safe & entropy_safe), jump_safe

    # ------------------------------------------------------------------
    # MMS ion/electron density sub-priority
    # ------------------------------------------------------------------

    def __select_mms_density(self, times, ne, ni, ni_raw_valid):
        """Electron density primary; substitute ion density where ne/ni is large and sustained."""
        ion_finite = numpy.isfinite(ni) & (ni > 0)
        # ion_finite alone reflects mms_ni AFTER mms_max_gap_sec_n's generous value-bridging --
        # a sparse handful of raw-valid DIS samples scattered through an otherwise-rejected
        # stretch can make ion_finite True almost everywhere via interpolation. ion_finite_raw
        # additionally requires a genuinely fresh (mms_ion_raw_valid_gap_sec) raw sample nearby,
        # and is what actually gates whether ion is trusted ENOUGH to switch to -- see
        # mms_ion_raw_valid_gap_sec's docstring. ion_finite (bridged) is still used below for
        # filling brief benign gaps once a switch is already legitimately established.
        ion_finite_raw = ion_finite & ni_raw_valid
        ne_finite = numpy.isfinite(ne)
        ratio = numpy.where(ne_finite & ion_finite_raw, ne / ni, numpy.nan)

        # Switch to ion only where the ratio genuinely exceeds threshold. mms_ion_dip_tolerance_sec
        # bridges only sub-minute instrument noise *within* an otherwise continuous high-ratio
        # interval -- it must stay small, because this same closing step will just as happily
        # stitch together separate, unrelated noise spikes (isolated ni dropouts scattered tens
        # of minutes apart) into one fake "sustained" run if given a large tolerance. The
        # (gap-bridged) high-ratio condition must then itself sustain for mms_ion_min_valid_sec
        # before it takes effect, so a momentary crossing doesn't trigger a switch.
        ratio_high = numpy.isfinite(ratio) & (ratio > self.mms_ion_ne_ni_threshold)
        ratio_high_closed = self.__close_gaps(ratio_high, times, self.mms_ion_dip_tolerance_sec)
        ratio_high_sustained = self.__enforce_min_burst(ratio_high_closed, times, self.mms_ion_min_valid_sec)

        # A gap where only the electron channel is missing (ion stayed valid throughout) is a
        # data-availability issue, not a physics signal that the ratio actually dropped -- an
        # already-established sustained ion-preferred regime shouldn't revert just because
        # electrons briefly weren't measured. Bridge that specific case with the tolerance
        # already trusted for density gap-bridging generally (mms_max_gap_sec_n), rather than
        # the tight dip tolerance meant to guard against unrelated noise spikes. A gap that
        # includes even one genuinely measured low-ratio point is not touched here.
        ne_missing_ion_present = ~ne_finite & ion_finite_raw
        ratio_high_sustained = self.__close_gaps_where(
            ratio_high_sustained, times, self.mms_max_gap_sec_n, ne_missing_ion_present
        )
        use_ion = ratio_high_sustained & ion_finite

        if self.mms_ion_pre_buffer_sec > 0 and len(times) > 1:
            dt = times[1] - times[0]
            pre_buf_pts = max(1, int(self.mms_ion_pre_buffer_sec / dt)) if dt > 0 else 0
            edges = numpy.diff(numpy.concatenate(([0], use_ion.astype(int), [0])))
            for s in numpy.where(edges == 1)[0]:
                buf_start = max(0, s - pre_buf_pts)
                use_ion[buf_start:s] |= ion_finite[buf_start:s]

        # Within a sustained high-ratio regime the electrons are the ones deemed untrustworthy
        # -- if the ions are ALSO unusable at a given instant (error-flagged or missing), don't
        # fall back to the very electron density that triggered the distrust. Report no MMS
        # density there instead, so the tiered merge in __merge() drops through to ARTEMIS/OMNI
        # rather than silently reusing a value we've already judged bad.
        electrons_untrusted_no_ion = ratio_high_sustained & ~ion_finite

        density = numpy.where(use_ion, ni, ne)
        density = numpy.where(electrons_untrusted_no_ion, numpy.nan, density)

        n_ion = int(use_ion.sum())
        n_dropped = int(electrons_untrusted_no_ion.sum())
        if n_ion > 0:
            print(f"  Substituting MMS ion density at {n_ion} points "
                  f"(sustained >= {self.mms_ion_min_valid_sec/60:.0f} min, "
                  f"pre-buffer = {self.mms_ion_pre_buffer_sec/60:.0f} min)")
        if n_dropped > 0:
            print(f"  Dropping MMS density at {n_dropped} points (sustained high Ne/Ni but ion "
                  f"density also unusable there) -- falling through to ARTEMIS/OMNI")

        diag = {
            'ratio': ratio, 'ion_finite': ion_finite,
            'ratio_high': ratio_high, 'ratio_high_closed': ratio_high_closed,
            'ratio_high_sustained': ratio_high_sustained,
        }
        return density, use_ion, diag

    # ------------------------------------------------------------------
    # MMS + ARTEMIS + OMNI merge
    # ------------------------------------------------------------------

    def __merge(self, t0, art_times_sec, art_dates, art_grid, art_names, art_source,
                mms, omni, meta_artemis):
        target_x = self.target_x_re
        n_pts = len(art_times_sec)

        # ---- MMS: propagate everything to target_x and grid onto the canonical timeline ----
        if mms is not None:
            fgm_td = numpy.array([(dt - t0).total_seconds() for dt in mms['fgm_time']])
            fpi_td = numpy.array([(dt - t0).total_seconds() for dt in mms['fpi_time']])
            mec_td = numpy.array([(dt - t0).total_seconds() for dt in mms['mec_time']])

            if mms['dis_time'] is not None:
                dis_td = numpy.array([(dt - t0).total_seconds() for dt in mms['dis_time']])
                dis_vx, dis_vy, dis_vz = mms['ion_vel'][:, 0], mms['ion_vel'][:, 1], mms['ion_vel'][:, 2]
            else:
                dis_td = fpi_td
                dis_vx, dis_vy, dis_vz = mms['vel'][:, 0], mms['vel'][:, 1], mms['vel'][:, 2]

            mms_x_at_mec = mms['pos_re'][:, 0]
            mms_y_at_mec = mms['pos_re'][:, 1]

            if self.mms_propagation_use_mean_vx:
                # Diagnostic mode: replace every per-sample electron Vx below with one
                # window-wide median, so the propagation delay = distance / (fixed Vx) --
                # only the (still per-point) x position drives delay variation. If this
                # visibly smooths out timeline jitter compared to the default, the
                # instantaneous-Vx division was the source of it.
                global_prop_vx = numpy.nanmedian(mms['vel'][:, 0])
                if not numpy.isfinite(global_prop_vx):
                    global_prop_vx = self.mms_min_sunward_vx
                print(f"  mms_propagation_use_mean_vx=True: driving all MMS propagation "
                      f"delays with a single Vx={global_prop_vx:.1f} km/s "
                      f"(median electron Vx over the fetch window), not per-sample Vx")

            # Propagation delay uses DES velocity where available, DIS as fallback -- DIS bulk
            # velocity is systematically unreliable for the solar wind in fast-survey mode (see
            # note above), so DES is the trustworthy default for every propagation delay, not
            # just the ion-density one.
            mms_x_at_fpi = self.__interp_finite(fpi_td, mec_td, mms_x_at_mec, self.mms_max_gap_sec_v)
            mms_y_at_fpi = self.__interp_finite(fpi_td, mec_td, mms_y_at_mec, self.mms_max_gap_sec_v)
            vx_dis_at_fpi = self.__interp_finite(fpi_td, dis_td, dis_vx, self.mms_max_gap_sec_v)
            if self.mms_propagation_use_mean_vx:
                vx_for_prop_fpi = numpy.full(len(fpi_td), global_prop_vx)
            else:
                vx_for_prop_fpi = numpy.where(numpy.isfinite(mms['vel'][:, 0]), mms['vel'][:, 0], vx_dis_at_fpi)
            shifted_fpi = self.__propagate_to_x(mms_x_at_fpi, fpi_td, vx_for_prop_fpi, target_x)
            sort_fpi = numpy.argsort(shifted_fpi)
            shifted_fpi_sorted = shifted_fpi[sort_fpi]

            mms_x_at_fgm = self.__interp_finite(fgm_td, mec_td, mms_x_at_mec, self.mms_max_gap_sec_b)
            vx_dis_at_fgm = self.__interp_finite(fgm_td, dis_td, dis_vx, self.mms_max_gap_sec_b)
            vx_des_at_fgm = self.__interp_finite(fgm_td, fpi_td, mms['vel'][:, 0], self.mms_max_gap_sec_b)
            if self.mms_propagation_use_mean_vx:
                vx_for_prop_fgm = numpy.full(len(fgm_td), global_prop_vx)
            else:
                vx_for_prop_fgm = numpy.where(numpy.isfinite(vx_des_at_fgm), vx_des_at_fgm, vx_dis_at_fgm)
            shifted_fgm = self.__propagate_to_x(mms_x_at_fgm, fgm_td, vx_for_prop_fgm, target_x)
            sort_fgm = numpy.argsort(shifted_fgm)
            shifted_fgm_sorted = shifted_fgm[sort_fgm]

            # Propagate DIS samples using DES velocity, not DIS's own -- DIS bulk velocity can
            # be significantly (systematically) underestimated relative to DES for the solar
            # wind (see the DIS-vs-DES velocity comparison), so using it for DIS's own
            # propagation delay skews *when* a given ion-density sample lands on the canonical
            # grid relative to the (correctly-propagated) electron density it's compared
            # against -- misaligning the two by several minutes and corrupting the Ne/Ni ratio.
            mms_x_at_dis = self.__interp_finite(dis_td, mec_td, mms_x_at_mec, self.mms_max_gap_sec_n)
            vx_des_at_dis = self.__interp_finite(dis_td, fpi_td, mms['vel'][:, 0], self.mms_max_gap_sec_n)
            if self.mms_propagation_use_mean_vx:
                vx_for_prop_dis = numpy.full(len(dis_td), global_prop_vx)
            else:
                vx_for_prop_dis = numpy.where(numpy.isfinite(vx_des_at_dis), vx_des_at_dis, dis_vx)
            shifted_dis = self.__propagate_to_x(mms_x_at_dis, dis_td, vx_for_prop_dis, target_x)
            sort_dis = numpy.argsort(shifted_dis)
            shifted_dis_sorted = shifted_dis[sort_dis]

            mms_bx = self.__interp_finite(art_times_sec, shifted_fgm_sorted, mms['B'][sort_fgm, 0], self.mms_max_gap_sec_b)
            mms_by = self.__interp_finite(art_times_sec, shifted_fgm_sorted, mms['B'][sort_fgm, 1], self.mms_max_gap_sec_b)
            mms_bz = self.__interp_finite(art_times_sec, shifted_fgm_sorted, mms['B'][sort_fgm, 2], self.mms_max_gap_sec_b)
            mms_bmag = self.__interp_finite(art_times_sec, shifted_fgm_sorted, mms['Bmag'][sort_fgm], self.mms_max_gap_sec_b)

            mms_vx_dis = self.__interp_finite(art_times_sec, shifted_dis_sorted, dis_vx[sort_dis], self.mms_max_gap_sec_v)
            mms_vy_dis = self.__interp_finite(art_times_sec, shifted_dis_sorted, dis_vy[sort_dis], self.mms_max_gap_sec_v)
            mms_vz_dis = self.__interp_finite(art_times_sec, shifted_dis_sorted, dis_vz[sort_dis], self.mms_max_gap_sec_v)
            mms_vx_des = self.__interp_finite(art_times_sec, shifted_fpi_sorted, mms['vel'][sort_fpi, 0], self.mms_max_gap_sec_v)
            mms_vy_des = self.__interp_finite(art_times_sec, shifted_fpi_sorted, mms['vel'][sort_fpi, 1], self.mms_max_gap_sec_v)
            mms_vz_des = self.__interp_finite(art_times_sec, shifted_fpi_sorted, mms['vel'][sort_fpi, 2], self.mms_max_gap_sec_v)

            density_sorted = mms['density'][sort_fpi]
            mms_ne = self.__interp_finite(art_times_sec, shifted_fpi_sorted, density_sorted, self.mms_max_gap_sec_n)
            # Same raw-freshness concept as mms_ni_raw_valid below, for the electron channel --
            # needed for density_wide_reject further down (see its comment for why this exists).
            ne_raw_valid_native = (numpy.isfinite(density_sorted) & (density_sorted > 0)).astype(int)
            mms_ne_raw_valid = self.__nearest_categorical(
                art_times_sec, shifted_fpi_sorted, ne_raw_valid_native, self.mms_ion_raw_valid_gap_sec
            ).astype(bool)
            if mms['ion_density'] is not None:
                ion_density_sorted = mms['ion_density'][sort_dis]
                mms_ni = self.__interp_finite(art_times_sec, shifted_dis_sorted, ion_density_sorted, self.mms_max_gap_sec_n)
                # See mms_ion_raw_valid_gap_sec: whether a genuinely fresh (not gap-bridged) raw
                # DIS sample exists near each grid point, independent of mms_ni's own value
                # bridging tolerance (mms_max_gap_sec_n) -- used to gate the ion-switch decision
                # itself in __select_mms_density, not the ion density value.
                dis_raw_valid_native = (numpy.isfinite(ion_density_sorted) & (ion_density_sorted > 0)).astype(int)
                mms_ni_raw_valid = self.__nearest_categorical(
                    art_times_sec, shifted_dis_sorted, dis_raw_valid_native, self.mms_ion_raw_valid_gap_sec
                ).astype(bool)
            else:
                mms_ni = numpy.full(n_pts, numpy.nan)
                mms_ni_raw_valid = numpy.zeros(n_pts, dtype=bool)
            mms_t = self.__interp_finite(art_times_sec, shifted_fpi_sorted, mms['temp_K'][sort_fpi], self.mms_max_gap_sec_t)

            mms_n_selected, use_ion_density, density_diag = self.__select_mms_density(
                art_times_sec, mms_ne, mms_ni, mms_ni_raw_valid
            )

            if self.mms_velocity_tracks_density:
                # Velocity tracks the same density decision -- if we're reporting ion (DIS)
                # density for this point, report DIS velocity too, and vice versa for electron
                # (DES), so a given row's fields all come from one instrument, matching the
                # source_id label ('MMS ion' / 'MMS electron'). Fall back to the other
                # instrument only where the preferred one is itself missing, rather than
                # leaving a new gap.
                mms_vx_pref = numpy.where(use_ion_density, mms_vx_dis, mms_vx_des)
                mms_vy_pref = numpy.where(use_ion_density, mms_vy_dis, mms_vy_des)
                mms_vz_pref = numpy.where(use_ion_density, mms_vz_dis, mms_vz_des)
                mms_vx_fallback = numpy.where(use_ion_density, mms_vx_des, mms_vx_dis)
                mms_vy_fallback = numpy.where(use_ion_density, mms_vy_des, mms_vy_dis)
                mms_vz_fallback = numpy.where(use_ion_density, mms_vz_des, mms_vz_dis)
                mms_vx = numpy.where(numpy.isfinite(mms_vx_pref), mms_vx_pref, mms_vx_fallback)
                mms_vy = numpy.where(numpy.isfinite(mms_vy_pref), mms_vy_pref, mms_vy_fallback)
                mms_vz = numpy.where(numpy.isfinite(mms_vz_pref), mms_vz_pref, mms_vz_fallback)
            else:
                # Always report DES (electron) velocity, regardless of which density won --
                # DIS as fallback only where DES itself is missing, same as everywhere else.
                mms_vx = numpy.where(numpy.isfinite(mms_vx_des), mms_vx_des, mms_vx_dis)
                mms_vy = numpy.where(numpy.isfinite(mms_vy_des), mms_vy_des, mms_vy_dis)
                mms_vz = numpy.where(numpy.isfinite(mms_vz_des), mms_vz_des, mms_vz_dis)

            mms_x_at_art = self.__interp_finite(art_times_sec, shifted_fpi_sorted, mms_x_at_fpi[sort_fpi], self.mms_max_gap_sec_v)
            mms_y_at_art = self.__interp_finite(art_times_sec, shifted_fpi_sorted, mms_y_at_fpi[sort_fpi], self.mms_max_gap_sec_v)
            mms_angle = numpy.arctan2(mms_y_at_art, mms_x_at_art)
            mms_mlt = ((mms_angle * 12.0 / numpy.pi) + 12.0) % 24.0
            mms_r_at_art = numpy.sqrt(mms_x_at_art**2. + mms_y_at_art**2.) 

            gamma = 5.0 / 3.0
            art_entropy = numpy.where(
                numpy.isfinite(art_grid['n']) & (art_grid['n'] > 0),
                art_grid['Temperature'] / (art_grid['n'] ** (gamma - 1.0)), numpy.nan
            )
            mms_sw_mask, jump_safe = self.__mms_solar_wind_gates(
                art_times_sec, mms_r_at_art, mms_mlt, mms_vx, mms_vy, mms_vz, mms_bmag, mms_n_selected, mms_t, art_entropy
            )

            n_raw = int((mms_sw_mask & jump_safe).sum())

            if self.mms_enable_pass_fraction_gate:
                pass_fraction_safe = self.__rolling_pass_fraction_mask(
                    mms_sw_mask & jump_safe, art_times_sec,
                    self.mms_pass_fraction_window_sec, self.mms_min_pass_fraction
                )
                n_low_fraction = int((~pass_fraction_safe).sum())
                if n_low_fraction > 0:
                    print(f"  mms_enable_pass_fraction_gate: {n_low_fraction} pt(s) in a window with "
                          f"raw pass fraction < {self.mms_min_pass_fraction:.2f} -- rejected regardless of bridging")
            else:
                pass_fraction_safe = numpy.ones(n_pts, dtype=bool)

            # Close short False-runs in the mask itself before computing burst lengths -- a
            # gate condition (e.g. vx < threshold) can flicker on a timescale of seconds near
            # its own boundary, which would otherwise fragment one genuinely long solar-wind
            # interval into many short bursts that edge-trim/min-burst then correctly (but
            # needlessly) discard as individually untrustworthy. The jump gate and the
            # pass-fraction gate are ANDed in AFTER this step, not before -- their False
            # stretches mean an actual departure/unsettled state was detected, and letting
            # this same flicker-tolerance bridge over them would defeat the point of adding
            # them.
            mms_sw_mask = self.__close_gaps(mms_sw_mask, art_times_sec, self.mms_sw_close_gap_sec)
            mms_sw_mask = mms_sw_mask & jump_safe & pass_fraction_safe
            n_closed = int(mms_sw_mask.sum())

            if self.mms_cutoff_time is not None:
                cutoff_sec = (self.mms_cutoff_time - t0).total_seconds()
                mms_sw_mask[art_times_sec > cutoff_sec] = False
                print(f"Applied MMS cutoff at {self.mms_cutoff_time.strftime('%Y-%m-%d %H:%M:%S')}")

            mms_sw_mask = self.__trim_edges(
                mms_sw_mask, art_times_sec, self.mms_edge_buffer_start_sec, self.mms_edge_buffer_end_sec
            )
            n_trimmed = int(mms_sw_mask.sum())
            mms_sw_mask = self.__enforce_min_burst(mms_sw_mask, art_times_sec, self.mms_min_burst_sec)
            n_mms = int(mms_sw_mask.sum())

            print(f"MMS solar-wind mask funnel (of {n_pts} pts): "
                  f"raw gates={n_raw} -> gap-closed(<={self.mms_sw_close_gap_sec:.0f}s)={n_closed} "
                  f"-> edge-trimmed({self.mms_edge_buffer_start_sec:.0f}/{self.mms_edge_buffer_end_sec:.0f}s)={n_trimmed} "
                  f"-> min-burst({self.mms_min_burst_sec:.0f}s)={n_mms}")
            print(f"MMS solar-wind-usable: {n_mms}/{n_pts} ({100.0*n_mms/max(n_pts,1):.1f}%)")

            if self.mms_enable_full_reject_gap:
                wide_reject = self.__wide_gap_mask(mms_sw_mask, art_times_sec, self.mms_reject_run_sec)
                n_wide = int(wide_reject.sum())
                if n_wide > 0:
                    print(f"  mms_enable_full_reject_gap: {n_wide} pt(s) inside rejected run(s) "
                          f"wider than {self.mms_reject_run_sec:.0f}s -- excluded from bridging entirely")
            else:
                wide_reject = numpy.zeros(n_pts, dtype=bool)

            # Density-specific double-bridging guard. mms_n_selected already had mms_ne/mms_ni's
            # OWN mms_max_gap_sec_n-tolerance bridging applied once (inside __select_mms_density's
            # inputs, above); mms_bridge() below applies the SAME tolerance a second time on top
            # of that. For a genuine raw outage wider than 2*mms_max_gap_sec_n (confirmed real
            # case: a 32-minute DES dropout with mms_max_gap_sec_n=600s), the first pass already
            # leaves an interior NaN run of only ~(gap - 2*max_gap_sec_n) -- here ~12 min, which
            # is then SHORT ENOUGH for the second pass to bridge entirely on its own, producing a
            # value that is neither a real Ne nor Ni sample but a straight line between two
            # already-once-extrapolated anchors. density_wide_reject is computed from genuine raw
            # (unbridged) freshness in EITHER channel, so it catches the true total gap width
            # once, rather than letting two independent 600s tolerances compound.
            density_raw_available = mms_ne_raw_valid | mms_ni_raw_valid
            density_wide_reject = self.__wide_gap_mask(density_raw_available, art_times_sec, self.mms_reject_run_sec)
            n_density_wide = int(density_wide_reject.sum())
            if n_density_wide > 0:
                print(f"  density double-bridging guard: {n_density_wide} pt(s) with no genuinely "
                      f"fresh Ne or Ni sample within {self.mms_reject_run_sec:.0f}s -- density "
                      f"forced through to ARTEMIS/OMNI instead of being re-bridged")

            def mms_bridge(value, max_gap, extra_reject=None):
                """
                Bridge `value` across stretches where `mms_sw_mask` is False (up to `max_gap`
                seconds), same as before -- but also report, per point, whether the returned
                value is a real MMS sample or a linear fill across such a stretch. That
                distinction is invisible to `_removeBadData` (it only ever sees a finite
                number), so it has to be tracked here and folded into the interpolated-flag
                bookkeeping explicitly -- see mms_flag_gap_bridge_as_interp in __read.

                `wide_reject` (see mms_enable_full_reject_gap) forces NaN across the entire
                width of any rejected run wider than mms_reject_run_sec, overriding whatever
                partial bridge __interp_finite would otherwise fill in from each edge.
                `extra_reject`, if given, is ANDed in on top (see density_wide_reject above --
                a per-channel version of the same idea, for a gap this bridging call's own
                max_gap tolerance wouldn't otherwise know is really twice as wide as it looks).
                """
                masked = numpy.where(mms_sw_mask, value, numpy.nan)
                bridged = self.__interp_finite(art_times_sec, art_times_sec, masked, max_gap)
                bridged[wide_reject] = numpy.nan
                if extra_reject is not None:
                    bridged[extra_reject] = numpy.nan
                gap_filled = numpy.isnan(masked) & numpy.isfinite(bridged)
                return bridged, gap_filled

            mms_bx_f, bx_gap_filled = mms_bridge(mms_bx, self.mms_max_gap_sec_b)
            mms_by_f, by_gap_filled = mms_bridge(mms_by, self.mms_max_gap_sec_b)
            mms_bz_f, bz_gap_filled = mms_bridge(mms_bz, self.mms_max_gap_sec_b)
            mms_vx_f, vx_gap_filled = mms_bridge(mms_vx, self.mms_max_gap_sec_v)
            mms_vy_f, vy_gap_filled = mms_bridge(mms_vy, self.mms_max_gap_sec_v)
            mms_vz_f, vz_gap_filled = mms_bridge(mms_vz, self.mms_max_gap_sec_v)
            mms_n_f, n_gap_filled = mms_bridge(mms_n_selected, self.mms_max_gap_sec_n, extra_reject=density_wide_reject)
            mms_t_f, t_gap_filled = mms_bridge(mms_t, self.mms_max_gap_sec_t)

            mms_ok_b = numpy.isfinite(mms_bx_f) & numpy.isfinite(mms_by_f) & numpy.isfinite(mms_bz_f)
            mms_ok_v = numpy.isfinite(mms_vx_f) & numpy.isfinite(mms_vy_f) & numpy.isfinite(mms_vz_f)
            mms_ok_n = numpy.isfinite(mms_n_f)
            mms_ok_t = numpy.isfinite(mms_t_f)
            mms_y_f, y_gap_filled = mms_bridge(mms_y_at_art, self.mms_max_gap_sec_v)
            mms_z_f = numpy.full(n_pts, numpy.nan)  # MMS z (GSM) not needed beyond BowShockY today

            # Per-output-column "the value actually used here was a gap-bridged fill, not a
            # raw MMS sample" -- gated on mms_ok_* (the same mask `tiered()` below uses to
            # decide MMS actually won the tier-priority pick for that column), so a bridge
            # fill that ultimately lost out to ARTEMIS/OMNI isn't flagged here.
            mms_bridge_used = {
                'Bx': mms_ok_b & bx_gap_filled, 'By': mms_ok_b & by_gap_filled, 'Bz': mms_ok_b & bz_gap_filled,
                'Vx': mms_ok_v & vx_gap_filled, 'Vy': mms_ok_v & vy_gap_filled, 'Vz': mms_ok_v & vz_gap_filled,
                'n': mms_ok_n & n_gap_filled,
                'BowShockY': mms_ok_v & y_gap_filled,
            }
        else:
            print("MMS data unavailable for this window.")
            mms_bx_f = mms_by_f = mms_bz_f = numpy.full(n_pts, numpy.nan)
            mms_vx_f = mms_vy_f = mms_vz_f = numpy.full(n_pts, numpy.nan)
            mms_n_f = mms_t_f = numpy.full(n_pts, numpy.nan)
            mms_y_f = numpy.full(n_pts, numpy.nan)
            mms_ok_b = mms_ok_v = mms_ok_n = mms_ok_t = numpy.zeros(n_pts, dtype=bool)
            use_ion_density = numpy.zeros(n_pts, dtype=bool)
            mms_ne = mms_ni = numpy.full(n_pts, numpy.nan)
            density_diag = None
            mms_bridge_used = {}

        # ---- OMNI floor + ARTEMIS + MMS, per data class ----
        def tiered(art_col, omni_col, mms_col, mms_ok):
            out = omni_col if omni_col is not None else numpy.full(n_pts, numpy.nan)
            art_ok = numpy.isfinite(art_col)
            out = numpy.where(art_ok, art_col, out)
            out = numpy.where(mms_ok, mms_col, out)
            omni_ok = numpy.isfinite(omni_col) if omni_col is not None else numpy.zeros(n_pts, dtype=bool)
            return out, art_ok, omni_ok

        bx, art_ok_bx, omni_ok_bx = tiered(art_grid['Bx'], omni['bx'] if omni else None, mms_bx_f, mms_ok_b)
        by, art_ok_by, omni_ok_by = tiered(art_grid['By'], omni['by'] if omni else None, mms_by_f, mms_ok_b)
        bz, art_ok_bz, omni_ok_bz = tiered(art_grid['Bz'], omni['bz'] if omni else None, mms_bz_f, mms_ok_b)
        vx, art_ok_vx, omni_ok_vx = tiered(art_grid['Vx'], omni['vx'] if omni else None, mms_vx_f, mms_ok_v)
        vy, art_ok_vy, omni_ok_vy = tiered(art_grid['Vy'], omni['vy'] if omni else None, mms_vy_f, mms_ok_v)
        vz, art_ok_vz, omni_ok_vz = tiered(art_grid['Vz'], omni['vz'] if omni else None, mms_vz_f, mms_ok_v)
        n, art_ok_n, omni_ok_n = tiered(art_grid['n'], omni['n'] if omni else None, mms_n_f, mms_ok_n)

        # Temperature source follows self.temperature_tier (the original, untranslated value --
        # see __init__ -- self.temperature_source itself only governs what ARTEMIS.__readData
        # already put in art_grid['Temperature']). 'omni': OMNI for the entire run, not
        # tier-priority like B/V/n -- MMS/ARTEMIS would otherwise dominate the usual
        # MMS>ARTEMIS>OMNI merge for T (98%+ of points in test runs), defeating the point of
        # asking for OMNI. 'instrument': full MMS>ARTEMIS>OMNI(floor) tiered merge, matching
        # B/V/n. 'artemis': the same ARTEMIS>OMNI(floor) tiering with MMS excluded entirely --
        # MMS's DES-derived electron temperature is not a reliable solar-wind boundary value
        # (see temperature_source docstring), so this is the recommended choice.
        if self.temperature_tier == 'omni':
            temp = omni['t'] if omni is not None else numpy.full(n_pts, numpy.nan)
        elif self.temperature_tier == 'artemis':
            temp, art_ok_t, omni_ok_t = tiered(
                art_grid['Temperature'], omni['t'] if omni else None,
                numpy.full(n_pts, numpy.nan), numpy.zeros(n_pts, dtype=bool)
            )
        else:
            temp, art_ok_t, omni_ok_t = tiered(art_grid['Temperature'], omni['t'] if omni else None, mms_t_f, mms_ok_t)

        art_used = art_ok_bx | art_ok_vx | art_ok_n
        omni_used = omni_ok_bx | omni_ok_vx | omni_ok_n
        mms_used = mms_ok_b | mms_ok_v | mms_ok_n

        source_id = numpy.zeros(n_pts, dtype=int)
        source_id[omni_used] = 5
        source_id[art_used] = art_source[art_used]
        source_id[mms_used] = numpy.where(use_ion_density[mms_used], 3, 4)

        bs_y = numpy.where(mms_ok_v, mms_y_f, art_grid['BowShockY'])
        bs_z = art_grid['BowShockZ']

        # NOTE: these three counts are per-tier *availability* ("does this tier have a finite
        # value here"), not final usage -- they are not mutually exclusive and will not sum to
        # n_pts. OMNI/ARTEMIS both being available almost everywhere is expected (that's the
        # point of a floor tier); it says nothing about how often they were actually the
        # highest-priority tier chosen. See the "final source" line below for that breakdown.
        n_art = int(art_used.sum())
        n_omni = int(omni_used.sum())
        n_mms_final = int(mms_used.sum())
        print(f"Tier availability (not mutually exclusive): MMS={n_mms_final} ARTEMIS={n_art} OMNI={n_omni} / {n_pts}")

        n_mms_src = int(numpy.isin(source_id, [3, 4]).sum())
        n_art_src = int(numpy.isin(source_id, [1, 2]).sum())
        n_omni_src = int((source_id == 5).sum())
        n_none_src = int((source_id == 0).sum())
        print(f"Final source actually used (mutually exclusive): "
              f"MMS={n_mms_src} ARTEMIS={n_art_src} OMNI={n_omni_src} none/unclear={n_none_src} / {n_pts}")

        if self.debug_window is not None:
            self.__print_debug_window(art_dates, art_times_sec, self.debug_window,
                                       bx, vx, n, temp, mms_sw_mask if mms is not None else None,
                                       mms_ne, mms_ni, use_ion_density, density_diag)

        col = {name: i for i, name in enumerate(art_names)}
        merged = numpy.zeros((n_pts, len(art_names)), dtype=float)
        for name in art_names:
            if name in ('Time', 'Bx', 'By', 'Bz', 'Vx', 'Vy', 'Vz', 'n', 'Temperature',
                        'BowShockX', 'BowShockY', 'BowShockZ'):
                continue
            merged[:, col[name]] = art_grid[name]
        merged[:, col['Time']] = art_times_sec / 60.0
        merged[:, col['Bx']] = bx
        merged[:, col['By']] = by
        merged[:, col['Bz']] = bz
        merged[:, col['Vx']] = vx
        merged[:, col['Vy']] = vy
        merged[:, col['Vz']] = vz
        merged[:, col['n']] = n
        merged[:, col['Temperature']] = temp
        merged[:, col['BowShockX']] = float(target_x)
        merged[:, col['BowShockY']] = bs_y
        merged[:, col['BowShockZ']] = bs_z

        spacecraft_names = {1: 'P1', 2: 'P2', 3: 'MMS ion', 4: 'MMS electron', 5: 'OMNI'}
        final_meta = dict(meta_artemis)
        final_meta.update({
            'mms_used': mms is not None,
            'omni_used': omni is not None,
            'mms_probe': self.mms_probe,
            'mms_valid_points': n_mms_final,
            'spacecraft_source': source_id,
            'spacecraft_names': spacecraft_names,
            'propagation_target_x': float(target_x),
        })

        return merged, final_meta, mms_bridge_used

    # ------------------------------------------------------------------
    # Optional diagnostic table for a user-specified window
    # ------------------------------------------------------------------

    def __print_debug_window(self, art_dates, art_times_sec, window, bx, vx, n, temp, mms_sw_mask,
                              mms_ne=None, mms_ni=None, use_ion_density=None, density_diag=None):
        t_start, t_end = window
        dm = (numpy.array(art_dates) >= t_start) & (numpy.array(art_dates) <= t_end)
        if not numpy.any(dm):
            print(f"[debug_window] {t_start} - {t_end} does not overlap this run's output.")
            return
        print(f"\n=== DEBUG WINDOW {t_start} - {t_end} ({dm.sum()} pts) ===")
        idxs = numpy.where(dm)[0]
        step = max(1, len(idxs) // 20)
        for i in idxs[::step]:
            mms_flag = 'MMS-usable' if (mms_sw_mask is not None and mms_sw_mask[i]) else 'no'
            line = (f"  {art_dates[i].strftime('%Y-%m-%d %H:%M:%S')} | "
                    f"Bx={bx[i]:8.2f} Vx={vx[i]:8.1f} n={n[i]:7.2f} T={temp[i]:10.0f} | {mms_flag}")
            if density_diag is not None:
                ratio = density_diag['ratio'][i]
                line += (f" | Ne={mms_ne[i]:7.3f} Ni={mms_ni[i]:7.3f} Ne/Ni={ratio:6.2f} "
                         f"ion_finite={bool(density_diag['ion_finite'][i])!s:5} "
                         f"raw_high={bool(density_diag['ratio_high'][i])!s:5} "
                         f"gap_closed={bool(density_diag['ratio_high_closed'][i])!s:5} "
                         f"sustained={bool(density_diag['ratio_high_sustained'][i])!s:5} "
                         f"use_ion={bool(use_ion_density[i])!s:5}")
            print(line)
