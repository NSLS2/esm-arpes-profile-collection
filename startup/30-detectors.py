import re
import threading
from pathlib import Path
from typing import Optional
import time as ttime
from itertools import count as ccount

import numpy as np
from bluesky.protocols import Readable, WritesExternalAssets
from bluesky.utils import SyncOrAsyncIterator, Asset
from event_model import DataKey, compose_resource
from ophyd import Kind
from ophyd.quadem import QuadEM  # , QuadEMPort  # TODO in the future once it's in ophyd
from ophyd import (
    Device,
    EpicsSignalRO,
    EpicsSignal,
    Component as Cpt,
    DynamicDeviceComponent as DDCpt,
    Signal,
    Staged,
)
from ophyd import AreaDetector, SingleTrigger, HDF5Plugin, TIFFPlugin
from ophyd.status import Status
from ophyd.areadetector.filestore_mixins import FileStoreHDF5IterativeWrite
from ophyd.areadetector.filestore_mixins import FileStoreTIFFIterativeWrite
from ophyd.areadetector import (
    ADComponent as ADCpt,
    EpicsSignalWithRBV,
    ImagePlugin,
    StatsPlugin,
    DetectorBase,
    ADBase,
    SingleTrigger,
    ROIPlugin,
    ProcessPlugin,
    TransformPlugin,
)
from ophyd.areadetector.plugins import ImagePlugin_V33, StatsPlugin_V33


class HDF5PluginWithFileStore(HDF5Plugin, FileStoreHDF5IterativeWrite):
    def get_frames_per_point(self):
        # return self.num_capture.get()
        return 1

    def collect_asset_docs(self):
        items = list(self._asset_docs_cache)
        self._asset_docs_cache.clear()
        for item in items:
            if item[0] == "resource":
                root = item[1]["root"]
                resource_path = item[1]["resource_path"]
                if not resource_path.startswith(root):
                    item[1]["resource_path"] = os.path.join(root, resource_path)
                item[1]["root"] = ""
                item[1]["resource_kwargs"].update(
                    {"dataset": "entry/instrument/detector/data"}
                )
            yield item

    # AD v2.2.0 (at least) does not have this. It is present in v1.9.1.
    # file_number_sync = None


class TIFFPluginWithFileStore(TIFFPlugin, FileStoreTIFFIterativeWrite):
    pass


# TODO: replace from one in the future ophyd
class QuadEMPort(ADBase):
    port_name = Cpt(Signal, value="")

    def __init__(self, port_name, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.port_name.put(port_name)


class ESMQuadEM(QuadEM):
    conf = Cpt(QuadEMPort, port_name="NSLS_EM")
    em_range = Cpt(EpicsSignalWithRBV, "Range", string=True)

    image = Cpt(ImagePlugin_V33, "image1:")
    current1 = Cpt(StatsPlugin_V33, "Current1:")
    current2 = Cpt(StatsPlugin_V33, "Current2:")
    current3 = Cpt(StatsPlugin_V33, "Current3:")
    current4 = Cpt(StatsPlugin_V33, "Current4:")

    sum_all = Cpt(StatsPlugin_V33, "SumAll:")

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self.stage_sigs.update([(self.acquire_mode, "Single")])  # single mode
        self.configuration_attrs = [
            "integration_time",
            "averaging_time",
            "em_range",
            "num_averaged",
            "values_per_read",
        ]

    def set_primary(self, n, value=None):
        name_list = []
        if "All" in n:
            for k in self.read_attrs:
                getattr(self, k).kind = "normal"
            return

        for channel in n:
            cur = getattr(self, f"current{channel}")
            cur.kind |= Kind.normal
            cur.mean_value = Kind.hinted


class ESMbpm(ESMQuadEM):
    conf = Cpt(QuadEMPort, port_name="NSLS2_EM")


try:
    qem01 = ESMQuadEM("XF:21IDA-BI{EM:1}EM180:", name="qem01")
except Exception as e:
    print(e)
try:
    qem02 = ESMQuadEM("XF:21IDB-BI{EM:2}EM180:", name="qem02")
except Exception as e:
    print(e)
try:
    qem03 = ESMQuadEM("XF:21IDB-BI{EM:3}EM180:", name="qem03")
except Exception as e:
    print(e)
try:
    qem04 = ESMQuadEM("XF:21IDB-BI{EM:4}EM180:", name="qem04")
except Exception as e:
    print(e)
try:
    qem05 = ESMQuadEM("XF:21IDB-BI{EM:5}EM180:", name="qem05")
except Exception as e:
    print(e)
try:
    qem06 = ESMQuadEM("XF:21IDC-BI{EM:6}EM180:", name="qem06")
except Exception as e:
    print(e)

try:
    qem07 = ESMQuadEM("XF:21IDC-BI{EM:7}", name="qem07")
except Exception as e:
    print(e)

try:
    qem08 = ESMQuadEM("XF:21IDC-BI{EM:8}EM180:", name="qem08")
except Exception as e:
    print(e)

# qem09 not connected as of May 24, 2018
# qem09 = ESMQuadEM('XF:21IDC-BI{EM:9}EM180:', name='qem09')
##qem10 = ESMQuadEM("XF:21IDC-BI{EM:10}EM180:", name="qem10")
# qem11 not connected as of May 24, 2018
# qem11 = ESMQuadEM('XF:21IDC-BI{EM:11}EM180:', name='qem11')

try:
    qem12 = ESMQuadEM("XF:21IDC-BI{EM:12}EM180:", name="qem12")
except Exception as e:
    print(e)
try:
    qem13 = ESMQuadEM("XF:21IDC-BI{EM:13}EM180:", name="qem13")
except Exception as e:
    print(e)
# qem15 = ESMQuadEM("XF:21IDC-BI{EM:15}EM180:", name="qem15")
# qem16 = ESMQuadEM("XF:21IDC-BI{EM:16}EM180:", name="qem16")

from ophyd import Kind
xqem01 = ESMbpm("XF:21IDA-BI{EM:BPM01}", name="xqem01")

xqem01.kind = Kind.hinted

def hint_cpts(dev=xqem01, nums=(1, 3,)):
    for num in range(1, len(list(dev.current_names.get()))+1):
        getattr(dev, f"current{num}").mean_value.kind = Kind.normal
    for num in nums:
        getattr(dev, f"current{num}").mean_value.kind = Kind.hinted


def count_with_hinted_cpts(dev=xqem01, nums=(1, 3,)):
    for num in range(1, len(list(dev.current_names.get()))+1):
        getattr(dev, f"current{num}").mean_value.kind = Kind.normal
    for num in nums:
        getattr(dev, f"current{num}").mean_value.kind = Kind.hinted
    yield from bp.count([dev], num=5)


class MyDetector(SingleTrigger, AreaDetector):
    #    tiff = Cpt(TIFFPluginWithFileStore,
    #               suffix='TIFF1:',
    #               write_path_template='/nsls2/data/esm/legacy/image_files/',  # trailing slash!
    #               read_path_template='/nsls2/data/esm/legacy/image_files/',
    #               root='/direct'    )
    image = Cpt(ImagePlugin_V33, "image1:")
    stats1 = Cpt(StatsPlugin_V33, "Stats1:")
    stats2 = Cpt(StatsPlugin_V33, "Stats2:")
    stats3 = Cpt(StatsPlugin_V33, "Stats3:")
    stats4 = Cpt(StatsPlugin_V33, "Stats4:")
    stats5 = Cpt(StatsPlugin_V33, "Stats5:")
    trans1 = Cpt(TransformPlugin, "Trans1:")
    roi1 = Cpt(ROIPlugin, "ROI1:")
    roi2 = Cpt(ROIPlugin, "ROI2:")
    roi3 = Cpt(ROIPlugin, "ROI3:")
    roi4 = Cpt(ROIPlugin, "ROI4:")
    proc1 = Cpt(ProcessPlugin, "Proc1:")

    # Overwritten in factory function
    hdf5 = Cpt(
        HDF5PluginWithFileStore,
        suffix="HDF1:",
        write_path_template=f"{proposal_path_template()}/assets/default/",  # trailing slash!
        root="/nsls2/data/esm/proposals",
    )

    def stage(self):
        self.hdf5.write_path_template = self.hdf5.write_path_template.format(
            cycle=RE.md["cycle"], data_session=RE.md["data_session"]
        )
        # FIXME: private member access
        if self.hdf5._read_path_template is not None:
            self.hdf5.read_path_template = self.hdf5.read_path_template.format(
                cycle=RE.md["cycle"], data_session=RE.md["data_session"]
            )
        return super().stage()

    def describe(self):
        ret = super().describe()
        ret[f"{self.name}_image"]["dtype_numpy"] = numpy.dtype(
            self.cam.data_type.get(as_string=True).lower()
        ).str
        return ret

    def set_primary(self, n, value=None):
        if "All" in n:
            for channel in range(1, 5):
                stats = getattr(self, f"stats{channel}")
                stats.kind |= Kind.normal
                stats.total.kind = "hinted"
                stats.min_value.kind = "hinted"
                stats.max_value.kind = "hinted"
            return

        if value is None:
            value = [["total"]] * len(n)

        if len(value) != len(n):
            raise ValueError(
                f'The length of "n" list ({len(n)}) must be equal to'
                'the length of "value" list ({len{value}})'
            )

        for value_list, channel in zip(value, n):
            stats = getattr(self, f"stats{channel}")
            stats.kind |= Kind.normal
            for val in value_list:
                if val in ["max", "min"]:
                    val = f"{val}_value"
                    getattr(stats, val).kind = "hinted"


def create_detector(prefix, write_path_suffix, template_suffix="%Y/%m/%d", **kwargs):
    class MyDetectorSubclass(MyDetector):
        hdf5 = Cpt(
            HDF5PluginWithFileStore,
            suffix="HDF1:",
            write_path_template=f"{proposal_path_template()}/assets/{write_path_suffix}/{template_suffix}",
            root="/nsls2/data/esm/proposals",
        )

    return MyDetectorSubclass(prefix, **kwargs)


def _convert_path_to_posix(path: Path) -> Path:
    """Assumes that the path is on a Windows machine with Y: drive."""
    # Convert to string to manipulate
    path_str = str(path)

    # Replace Y: with the target directory
    if path_str.startswith("Y:"):
        path_str = path_str.replace("Y:", "/nsls2/data/esm/proposals", 1)
    else:
        return path

    # Convert backslashes to forward slashes for POSIX compatibility
    path_str = path_str.replace("\\", "/")

    return Path(path_str)


class SpectrumAnalyzer(Device, Readable):
    # Acquisition control
    # Put completion: writes wait for the IOC putter (e.g. a stop waits for STANDBY)
    acquire = Cpt(EpicsSignal, "ACQUIRE", put_complete=True)
    acquisition_status = Cpt(EpicsSignalRO, "ACQ:STATUS")

    # Detector control
    det_off = Cpt(EpicsSignal, "DET:OFF")

    # Live data monitoring
    live_monitoring = Cpt(EpicsSignal, "LIVE:MONITORING")
    live_max_count = Cpt(EpicsSignalRO, "LIVE:MAX_COUNT")
    live_last_update = Cpt(EpicsSignalRO, "LIVE:LAST_UPDATE")
    live_max_count_threshold = Cpt(EpicsSignal, "LIVE:MAX_COUNT_THRESH", kind="config")
    live_max_count_exceeded = Cpt(EpicsSignal, "LIVE:MAX_COUNT_EXCEEDED")
    live_max_count_avg_n = Cpt(EpicsSignal, "LIVE:MAX_COUNT_AVG_N", kind="config")

    # Status and info
    connection_status = Cpt(EpicsSignalRO, "SYS:CONNECTED")
    last_sync = Cpt(EpicsSignalRO, "SYS:LAST_SYNC")
    sync = Cpt(EpicsSignal, "SYS:SYNC")

    # File writing
    file_capture = Cpt(EpicsSignal, "FILE:CAPTURE")
    file_prefix = Cpt(EpicsSignal, "FILE:PREFIX", string=True)
    file_name = Cpt(EpicsSignalRO, "FILE:NAME", string=True, kind="config")
    file_path = Cpt(EpicsSignal, "FILE:PATH", string=True, kind="config")
    file_mode = Cpt(EpicsSignal, "FILE:MODE", string=True, kind="config")
    file_aggregate_precision = Cpt(EpicsSignal, "FILE:AGG_PRECISION", kind="config")
    num_captured = Cpt(EpicsSignalRO, "FILE:NUM_CAPTURED")
    num_processed = Cpt(EpicsSignalRO, "FILE:NUM_PROCESSED")
    total_intensity = Cpt(EpicsSignalRO, "TOTAL_INTENSITY", kind="hinted")

    # Detector parameters
    state = Cpt(EpicsSignalRO, "STATE", string=True)
    endX = Cpt(EpicsSignal, "ENDX")
    startY = Cpt(EpicsSignal, "STARTY")
    num_slice = Cpt(EpicsSignal, "NUM_SLICE", kind="config")
    endY = Cpt(EpicsSignal, "ENDY")
    startX = Cpt(EpicsSignal, "STARTX")
    frames = Cpt(EpicsSignal, "FRAMES", kind="config")
    num_steps = Cpt(EpicsSignal, "NUM_STEPS", kind="config")
    pass_energy = Cpt(EpicsSignal, "PASS_ENERGY", string=True, kind="config")
    lens_mode = Cpt(EpicsSignal, "LENS_MODE", string=True, kind="config")
    num_scans = Cpt(EpicsSignal, "NUM_SCANS", kind="config")
    reg_num = Cpt(EpicsSignal, "REG_NUM")
    tot_steps = Cpt(EpicsSignal, "TOT_STEPS", kind="config")
    add_fms = Cpt(EpicsSignal, "ADD_FMS")
    act_scans = Cpt(EpicsSignalRO, "ACT_SCANS")
    dith_steps = Cpt(EpicsSignal, "DITH_STEPS")
    start_ke = Cpt(EpicsSignal, "START_KE", kind="config")
    step_size = Cpt(EpicsSignal, "STEP_SIZE", kind="config")
    end_ke = Cpt(EpicsSignal, "END_KE", kind="config")
    spin_offs = Cpt(EpicsSignal, "SPIN_OFFS")
    width = Cpt(EpicsSignal, "WIDTH", kind="config")
    center_ke = Cpt(EpicsSignal, "CENTER_KE", kind="config")
    first_energy = Cpt(EpicsSignal, "FIRST_ENERGY")
    deflX = Cpt(EpicsSignal, "DEFLX")
    deflY = Cpt(EpicsSignal, "DEFLY")
    dbl10 = Cpt(EpicsSignal, "DBL10")
    acq_mode = Cpt(EpicsSignal, "ACQ_MODE", string=True, kind="config")
    date_number = Cpt(EpicsSignal, "DATE_NUMBER")
    loc_det = Cpt(EpicsSignal, "LOC_DET")
    xtab = Cpt(EpicsSignal, "XTAB")
    spin = Cpt(EpicsSignal, "SPIN")
    reg_name = Cpt(EpicsSignal, "REG_NAME")
    name_string = Cpt(EpicsSignal, "NAME_STRING")
    generated_name = Cpt(EpicsSignal, "GENERATED_NAME")
    comment1 = Cpt(EpicsSignal, "COMMENT1")
    start_time = Cpt(EpicsSignal, "START_TIME")
    discr = Cpt(EpicsSignal, "DISCR")
    adc_mask = Cpt(EpicsSignal, "ADC_MASK")
    adc_offset = Cpt(EpicsSignal, "ADC_OFFSET")
    p_cnt_type = Cpt(EpicsSignal, "P_CNT_TYPE")
    pc_mask = Cpt(EpicsSignal, "PC_MASK")
    soft_bin_x = Cpt(EpicsSignal, "SOFT_BIN_X")
    soft_bin_y = Cpt(EpicsSignal, "SOFT_BIN_Y")
    escale_mult = Cpt(EpicsSignal, "ESCALE_MULT", kind="config")
    escale_max = Cpt(EpicsSignal, "ESCALE_MAX", kind="config")
    escale_min = Cpt(EpicsSignal, "ESCALE_MIN", kind="config")
    yscale_mult = Cpt(EpicsSignal, "YSCALE_MULT", kind="config")
    yscale_max = Cpt(EpicsSignal, "YSCALE_MAX", kind="config")
    yscale_min = Cpt(EpicsSignal, "YSCALE_MIN", kind="config")
    yscale_name = Cpt(EpicsSignal, "YSCALE_NAME")
    xscale_mult = Cpt(EpicsSignal, "XSCALE_MULT", kind="config")
    xscale_max = Cpt(EpicsSignal, "XSCALE_MAX", kind="config")
    xscale_min = Cpt(EpicsSignal, "XSCALE_MIN", kind="config")
    xscale_name = Cpt(EpicsSignal, "XSCALE_NAME")
    psu_mode = Cpt(EpicsSignal, "PSU_MODE", kind="config")
    over_r_arr = Cpt(EpicsSignal, "OVER_R_ARR")
    # over_range = Cpt(EpicsSignal, "OVER_RANGE")
    slit_no = Cpt(EpicsSignal, "SLIT_NO", kind="config")
    connection_type = Cpt(EpicsSignal, "CONNECTION", kind="config")

    _min_frames = 100
    """TCP server can't keep up with frame rate faster than this value in non-swept mode"""

    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._status = None
        self._status_lock = threading.Lock()
        self._expected_captured = 0
        self._acquisition_started = False
        self._subscriptions = []
        self._index = 0
        self._last_emitted_index = 0
        self._composer = None
        self._full_path = None

    def stage(self):
        if self.file_capture.get(as_string=True) == "On":
            raise RuntimeError(
                "File capture must be off to stage the detector, otherwise the file will be corrupted"
            )

        # Must be in standby to start. The IOC asks the detector for its state, so this
        # also stops an acquisition started from GATE; the put completes once the
        # detector is in STANDBY (or after 5 s).
        self.acquire.set(0).wait(10.0)

        # Must be live monitoring to start
        if self.live_monitoring.get(as_string=True) == "Off":
            self.live_monitoring.put("On", use_complete=True)

        # File capture must be on and then turned off at unstage
        self.stage_sigs.update(
            [
                (self.file_capture, 1),
            ]
        )

        # Frame rate can't be faster than 200ms in any mode except swept
        if (
            self.frames.get() < self._min_frames
            and self.acq_mode.get(as_string=True) != "Swept"
        ):
            self.stage_sigs.update(
                [(self.frames, self._min_frames)],
            )

        # Rebase the path to the assets directory of the current cycle & data session
        date_string = RE.md.get(
            "sample_date", datetime.datetime.now().strftime("%Y_%m_%d")
        )
        if not re.fullmatch(r"^[\w/-]+$", date_string):
            raise ValueError(
                f"Date string is not valid as a path. Got: {date_string}. "
                "Only characters, underscores, forward slashes, or dashes are valid."
            )
        sample_name = RE.md.get("sample_name", "no-sample")
        if not re.fullmatch(r"^[\w-]+$", sample_name):
            raise ValueError(
                f"Sample name is not valid as a directory. Got: {sample_name}. "
                "Only characters, underscores, or dashes are valid."
            )

        full_path = f"Y:\\{RE.md['cycle']}\\{RE.md['data_session']}\\assets\\mbs\\{date_string}\\{sample_name}"
        self.file_path.put(full_path, use_complete=True)
        path = _convert_path_to_posix(Path(self.file_path.get()))
        # A trigger completes when no acquisition is running any more (ACQ:STATUS is 0)
        # and fails if no frame was committed or the max count limit trips
        self._subscriptions = [
            (
                self.acquisition_status,
                self.acquisition_status.subscribe(
                    self._acquisition_status_changed, run=False
                ),
            ),
            (
                self.live_max_count_exceeded,
                self.live_max_count_exceeded.subscribe(
                    self._live_max_count_exceeded_monitor, run=False
                ),
            ),
        ]

        # Stage-sigs
        ret = super().stage()

        # Get actual file name
        file_name = Path(self.file_name.get())
        self._full_path = str(path / file_name)
        self._index = 0
        self._last_emitted_index = 0

        return ret

    def _complete_trigger(self, status, exc=None):
        """Finish ``status`` if it is still the pending trigger."""
        with self._status_lock:
            if status is None or status is not self._status:
                return
            self._status = None
            if exc is None:
                self._index += 1
        if exc is None:
            status.set_finished()
        else:
            status.set_exception(exc)

    def _acquisition_status_changed(self, value=None, **kwargs):
        with self._status_lock:
            status = self._status
            if status is None:
                return
            if value:
                self._acquisition_started = True
                return
            if not self._acquisition_started:
                # A 0 published before this trigger's ACQUIRE=1 was handled, e.g. by
                # the stop in stage() or when the monitor was created
                return
        self._acquisition_ended(
            status,
            "The acquisition ended without the A1Soft IOC saving a frame; "
            "see the IOC log",
        )

    def _acquisition_ended(self, status, failure):
        """Finish ``status`` now that no acquisition is running: it succeeded if the
        IOC committed a frame for it, otherwise it fails with ``failure``."""
        if status is None:
            return
        # The IOC publishes NUM_CAPTURED before resetting ACQ:STATUS
        if self.num_captured.get(use_monitor=False) >= self._expected_captured:
            self._complete_trigger(status)
        else:
            self._complete_trigger(status, RuntimeError(failure))

    def _live_max_count_exceeded_monitor(self, value=None, **kwargs):
        status = self._status
        # Only read the counts for a pending trigger: CA reads block this monitor
        # callback thread, which also delivers the ACQ:STATUS updates
        if value and status is not None:
            self._complete_trigger(
                status,
                RuntimeError(
                    f"Max count safety limit exceeded: {self.live_max_count.get()} > {self.live_max_count_threshold.get()}"
                ),
            )

    def trigger(self):
        if self._staged != Staged.yes:
            raise RuntimeError(
                "This detector is not ready to trigger."
                "Call the stage() method before triggering."
            )
        status = Status()
        with self._status_lock:
            self._expected_captured = self.num_captured.get(use_monitor=False) + 1
            self._acquisition_started = False
            self._status = status

        def acquire_put_done(**kwargs):
            # The IOC rejects ACQUIRE=1 (e.g. max count flag still set, detector not in
            # STANDBY) by raising in its putter, which Channel Access put callbacks do
            # not report. Once the putter is done, ACQ:STATUS is 1 unless the
            # acquisition was rejected or has already ended.
            if self.acquisition_status.get(use_monitor=False) != 1:
                self._acquisition_ended(
                    status,
                    "The A1Soft IOC did not start the acquisition; see the IOC log",
                )

        self.acquire.put(1, callback=acquire_put_done)
        return status

    def unstage(self):
        try:
            # Wait for the stop so DET_OFF reaches a detector in STANDBY
            self.acquire.set(0).wait(10.0)
            self.det_off.put(1, use_complete=True)
        finally:
            super().unstage()
            for signal, cid in self._subscriptions:
                signal.unsubscribe(cid)
            self._subscriptions = []
            self._composer = None

    @property
    def index(self) -> int:
        return self._index


class SpectrumAnalyzerFileStore(SpectrumAnalyzer, WritesExternalAssets):
    def __init__(self, *args, **kwargs):
        super().__init__(*args, **kwargs)
        self._datum_uids = []
        self._asset_docs_cache = []
        self._point_counter = None

    def _generate_resource(self):
        self._composer = compose_resource(
            spec="A1_HDF5",
            root="",
            resource_path=self._full_path,
            resource_kwargs={
                "frame_per_point": 1,
                "dataset": "entry/instrument/analyzer/data",
            },
            path_semantics="posix",
        )
        self._asset_docs_cache.append(("resource", self._composer.resource_doc))

    def generate_datum(self):
        timestamp = time.time()
        i = next(self._point_counter)
        datum = self._composer.compose_datum({"point_number": i})
        self._datum_uids.append({"value": datum["datum_id"], "timestamp": timestamp})
        self._asset_docs_cache.append(("datum", datum))

    def stage(self):
        self._asset_docs_cache.clear()
        self._datum_uids.clear()
        ret = super().stage()
        self._generate_resource()
        self._point_counter = ccount()
        return ret

    def trigger(self):
        s = super().trigger()
        self.generate_datum()
        return s

    def unstage(self):
        self._asset_docs_cache.clear()
        self._datum_uids.clear()
        self._point_counter = None
        return super().unstage()

    def describe(self) -> dict[str, DataKey]:
        describe = super().describe()
        describe.update(
            {
                f"{self.name}_image": DataKey(
                    source=f"{self._full_path}",
                    shape=(1, self.num_slice.get(), self.num_steps.get()),
                    dtype="array",
                    dtype_numpy=np.dtype(np.uint32).str,
                    external="FILESTORE:",
                ),
            }
        )
        return describe

    def read(self):
        res = super().read()
        res[f"{self.name}_image"] = self._datum_uids[-1]
        return res

    def collect_asset_docs(self) -> SyncOrAsyncIterator[Asset]:
        items = list(self._asset_docs_cache)
        self._asset_docs_cache = []
        yield from items


mbs = SpectrumAnalyzerFileStore("XF:21ID1-ES{A1Soft}", name="mbs")

Diag1_CamH = create_detector("XF:21IDA-BI{Diag:1-Cam:H}", "cam01", name="Diag1_CamH")
# Diag1_CamV = create_detector("XF:21IDA-BI{Diag:1-Cam:V}", "cam02", name="Diag1_CamV")
Lock23A_CamEA3_1 = create_detector(
    "XF:21IDD-BI{ES-Cam:3}", "cam03", name="Lock23A_CamEA3_1"
)
# Lock14A_CamEA4_1 = create_detector("XF:21IDD-BI{Lock1:4A-Cam:EA4_1}", "cam04", name="Lock14A_CamEA4_1")
# Prep2A_CamEA2_1 = create_detector("XF:21IDD-BI{Prep:2A-Cam:EA2_1}", "cam05", name="Prep2A_CamEA2_1")
Mir3_Cam10_U_1 = create_detector(
    "XF:21IDB-BI{Mir:3-Cam:6}", "cam06", name="Mir3_Cam10_U_1"
)
Cam5 = create_detector("XF:21IDD-BI{ES-Cam:5}", "cam05", name="Cam5")


# BC1_Diag1_U_1 = create_detector("XF:21IDA-BI{BC:1-Diag:1_U_1}", "cam07", name="BC1_Diag1_U_1")
# Anal1A_Camlens = create_detector("XF:21IDD-BI{Anal:1A-Cam:lens}", "cam07", name="Anal1A_Camlens")
# Anal1A_Cambeam = create_detector("XF:21IDD-BI{Anal:1A-Cam:beam}", "cam08", name="Anal1A_Cambeam")
Prep2A_CamLEED = create_detector(
    "XF:21IDD-BI{ES-Cam:9}", "cam09", name="Prep2A_CamLEED"
)
# Prep2A_Camevap1 = create_detector("XF:21IDD-BI{Prep:2A-Cam:evap1}", "cam10", name="Prep2A_Camevap1")
# Prep2A_Camevap2 = create_detector("XF:21IDD-BI{Prep:2A-Cam:evap2}", "cam11", name="Prep2A_Camevap2")
LOWT_5A_Cam1 = create_detector("XF:21IDD-OP{ES-Cam:16}", "cam14", name="LOWT_5A_Cam1")
# LOWT_5A_Cam2 = create_detector("XF:21IDD-OP{LOWT:5A-Cam:2}", "cam15", name="LOWT_5A_Cam2")
# BTA2_Cam1 = create_detector("XF:21IDD-OP{BT:A2-Cam:1}", "cam16", name="BTA2_Cam1")
# BTB2_Cam1 = create_detector("XF:21IDD-OP{BT:B2-Cam:1}", "cam17", name="BTB2_Cam1")
# PEEM1B_Cam1 = create_detector("XF:21IDD-OP{PEEM:1B-Cam:1}", "cam18", name="PEEM1B_Cam1")
# BTB5_Cam1 = create_detector("XF:21IDD-OP{BT:B5-Cam:1}", "cam19", name="BTB5_Cam1")

all_standard_pros = [
    Diag1_CamH,
    #    Diag1_CamV,
    #    Lock23A_CamEA3_1,
    #    Lock14A_CamEA4_1,
    #    Prep2A_CamEA2_1,
    Mir3_Cam10_U_1,
    Cam5,
    #    Anal1A_Camlens,
    #    Anal1A_Cambeam,
    Prep2A_CamLEED,
    #    Prep2A_Camevap1,
    #    Prep2A_Camevap2,
    LOWT_5A_Cam1,
    #    LOWT_5A_Cam2,
    #    BTA2_Cam1,
    #    BTB2_Cam1,
    #    PEEM1B_Cam1,
    #    BTB5_Cam1,
]

for camera in all_standard_pros:
    camera.read_attrs = ["stats1", "stats2", "stats3", "stats4", "stats5", "hdf5"]
    camera.hdf5.read_attrs = []
    # camera.tiff.read_attrs = []  # leaving just the 'image'
    for stats_name in ["stats1", "stats2", "stats3", "stats4", "stats5"]:
        stats_plugin = getattr(camera, stats_name)
        stats_plugin.read_attrs = ["total", "min_value", "max_value"]
        camera.stage_sigs[stats_plugin.blocking_callbacks] = 1

    camera.stage_sigs[camera.roi1.blocking_callbacks] = 1
    camera.stage_sigs[camera.trans1.blocking_callbacks] = 1
    camera.stage_sigs[camera.cam.trigger_mode] = "Fixed Rate"
    camera.set_primary(["All"])


class flowmeter(Device):
    value = Cpt(EpicsSignal, "XF:21ID1-ES{IOLogik:1}AI:1-I")


flowm = flowmeter(name="flowm")
