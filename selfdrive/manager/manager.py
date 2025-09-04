#!/usr/bin/env python3
import datetime
import os
import signal
import subprocess
import sys
import threading
import traceback
from multiprocessing import Process
from typing import List, Tuple, Union

import cereal.messaging as messaging
import selfdrive.sentry as sentry
from common.basedir import BASEDIR
from common.params import Params, ParamKeyType
from common.text_window import TextWindow
from selfdrive.boardd.set_time import set_time
from selfdrive.hardware import HARDWARE, PC, EON
from selfdrive.manager.helpers import unblock_stdout
from selfdrive.manager.process import ensure_running, launcher
from selfdrive.manager.process_config import managed_processes
from selfdrive.athena.registration import register, UNREGISTERED_DONGLE_ID
from selfdrive.swaglog import cloudlog, add_file_handler
from selfdrive.version import is_dirty, get_commit, get_version, get_origin, get_short_branch, \
                              terms_version, training_version
from selfdrive.hardware.eon.apk import system

sys.path.append(os.path.join(BASEDIR, "pyextra"))

# global lock for messaging
pm_lock = threading.Lock()
pm = None  # PubMaster will be created once


def manager_init() -> None:
    # update system time from panda
    set_time(cloudlog)

    params = Params()
    params.clear_all(ParamKeyType.CLEAR_ON_MANAGER_START)

    default_params: List[Tuple[str, Union[str, bytes]]] = [
        ("CompletedTrainingVersion", "0"),
        ("DisengageOnAccelerator", "0"),
        ("HasAcceptedTerms", "0"),
        ("OpenpilotEnabledToggle", "1"),
        ("IsMetric", "1"),
        # HKG
        ("EndToEndToggle", "0"),
        ("UseClusterSpeed", "0"),
        ("LongControlEnabled", "0"),
        ("MadModeEnabled", "1"),
        ("IsLdwsCar", "0"),
        ("LaneChangeEnabled", "1"),
        ("AutoLaneChangeEnabled", "1"),
        ("SccSmootherSlowOnCurves", "1"),
        ("SccSmootherSyncGasPressed", "0"),
        ("StockNaviDecelEnabled", "0"),
        ("KeepSteeringTurnSignals", "0"),
        ("HapticFeedbackWhenSpeedCamera", "0"),
        ("DisableOpFcw", "0"),
        ("ShowDebugUI", "0"),
        ("NewRadarInterface", "0"),
        ("SafeDistanceSpeed", "1"),
        ("IsLiveTorque", "1"),
        ("IsLowSpeedFactor", "1"),
        ("E2ELong", "0"),
        ("TorqueFriction", "120"),
        ("TorqueMaxLatAccel", "30"),
        # Dynamic TR
        ("CustomTREnabled", "1"),
        ("DynamicTRGap", "long"),
        ("minTR", "0.9"),
        ("globalDfMod", "1.0"),
        ("AccelControl", "eco"),
        # Temp
        ("CruiseGap1", "11"),
        ("CruiseGap2", "13"),
        ("CruiseGap3", "15"),
        ("CruiseGap4", "17"),
        ("DynamicTRSpd", "0,20,40,60,110"),
        ("DynamicTRSet", "1.2,1.3,1.4,1.5,1.6"),
        ("cruiseGap", "4"),
        # Driving Close to RoadEdge
        ("CloseToRoadEdge", "1"),
        ("LeftEdgeOffset", "15"),
        ("RightEdgeOffset", "-15"),
    ]
    if not PC:
        default_params.append(("LastUpdateTime", datetime.datetime.utcnow().isoformat().encode('utf8')))

    if params.get_bool("RecordFrontLock"):
        params.put_bool("RecordFront", True)

    if not params.get_bool("DisableRadar_Allow"):
        params.delete("DisableRadar")

    for k, v in default_params:
        if params.get(k) is None:
            params.put(k, v)

    if os.getenv("PASSIVE") is not None:
        params.put_bool("Passive", bool(int(os.getenv("PASSIVE", "0"))))

    if params.get("Passive") is None:
        raise Exception("Passive must be set to continue")

    # Create folders needed for msgq
    try:
        os.mkdir("/dev/shm")
    except FileExistsError:
        pass
    except PermissionError:
        print("WARNING: failed to make /dev/shm")

    # set version params
    params.put("Version", get_version())
    params.put("TermsVersion", terms_version)
    params.put("TrainingVersion", training_version)
    params.put("GitCommit", get_commit(default=""))
    params.put("GitBranch", get_short_branch(default=""))
    params.put("GitRemote", get_origin(default=""))

    # set dongle id
    reg_res = register(show_spinner=True)
    if reg_res:
        dongle_id = reg_res
    else:
        serial = params.get("HardwareSerial")
        raise Exception(f"Registration failed for device {serial}")
    os.environ['DONGLE_ID'] = dongle_id  # Needed for swaglog

    if not is_dirty():
        os.environ['CLEAN'] = '1'

    # init logging
    sentry.init(sentry.SentryProject.SELFDRIVE)
    cloudlog.bind_global(dongle_id=dongle_id, version=get_version(), dirty=is_dirty(),
                         device=HARDWARE.get_device_type())


def manager_prepare() -> None:
    for p in managed_processes.values():
        p.prepare()


def manager_cleanup() -> None:
    for p in managed_processes.values():
        p.stop(block=False)
    for p in managed_processes.values():
        p.stop(block=True)
    cloudlog.info("everything is dead")


def manager_thread() -> None:
    global pm

    if EON:
        Process(name="autoshutdownd", target=launcher, args=("selfdrive.autoshutdownd", "autoshutdownd")).start()
        system("am startservice com.neokii.optool/.MainService")

    Process(name="road_speed_limiter", target=launcher, args=("selfdrive.road_speed_limiter", "road_speed_limiter")).start()
    cloudlog.bind(daemon="manager")
    cloudlog.info("manager start")
    cloudlog.info({"environ": os.environ})

    params = Params()
    ignore: List[str] = []
    if params.get("DongleId", encoding='utf8') in (None, UNREGISTERED_DONGLE_ID):
        ignore += ["manage_athenad", "uploader"]
    if os.getenv("NOBOARD") is not None:
        ignore.append("pandad")
    ignore += [x for x in os.getenv("BLOCK", "").split(",") if len(x) > 0]

    ensure_running(managed_processes.values(), started=False, not_run=ignore)

    if "controlweb" in managed_processes:
        managed_processes["controlweb"].start()

    ensure_running(managed_processes.values(), started=False, not_run=ignore)

    started_prev = False
    sm = messaging.SubMaster(['deviceState'])
    if pm is None:
        pm = messaging.PubMaster(['managerState'])

    while True:
        sm.update()
        not_run = ignore[:]

        started = sm['deviceState'].started
        driverview = params.get_bool("IsDriverViewEnabled")
        ensure_running(managed_processes.values(), started, driverview, not_run)

        if started_prev and not started and 'updated' in managed_processes:
            os.sync()
            managed_processes['updated'].signal(signal.SIGHUP)

        started_prev = started

        running = ' '.join("%s%s\u001b[0m" % ("\u001b[32m" if p.proc.is_alive() else "\u001b[31m", p.name)
                           for p in managed_processes.values() if p.proc)
        print(running)
        cloudlog.debug(running)

        # send managerState safely
        msg = messaging.new_message('managerState')
        msg.managerState.processes = [p.get_process_state_msg() for p in managed_processes.values()]
        with pm_lock:
            try:
                pm.send('managerState', msg)
            except messaging.messaging_pyx.MultiplePublishersError:
                cloudlog.warning("⚠️ managerState publish failed: Multiple publishers")

        # Exit main loop on shutdown
        shutdown = any(params.get_bool(param) for param in ("DoUninstall", "DoShutdown", "DoReboot"))
        if shutdown:
            for param in ("DoUninstall", "DoShutdown", "DoReboot"):
                if params.get_bool(param):
                    params.put("LastManagerExitReason", param)
                    cloudlog.warning(f"Shutting down manager - {param} set")
            break


def main() -> None:
    prepare_only = os.getenv("PREPAREONLY") is not None

    manager_init()

    if not prepare_only:
        managed_processes['ui'].start()

    manager_prepare()

    if prepare_only:
        return

    signal.signal(signal.SIGTERM, lambda signum, frame: sys.exit(1))

    try:
        manager_thread()
    except Exception:
        traceback.print_exc()
        sentry.capture_exception()
    finally:
        manager_cleanup()

    params = Params()
    if params.get_bool("DoUninstall"):
        cloudlog.warning("uninstalling")
        HARDWARE.uninstall()
    elif params.get_bool("DoReboot"):
        cloudlog.warning("reboot")
        HARDWARE.reboot()
    elif params.get_bool("DoShutdown"):
        cloudlog.warning("shutdown")
        HARDWARE.shutdown()


if __name__ == "__main__":
    unblock_stdout()

    try:
        main()
    except Exception:
        add_file_handler(cloudlog)
        cloudlog.exception("Manager failed to start")

        try:
            managed_processes['ui'].stop()
        except Exception:
            pass

        error = traceback.format_exc(-3)
        error = "Manager failed to start\n\n" + error
        with TextWindow(error) as t:
            t.wait_for_exit()

        raise

    sys.exit(0)
