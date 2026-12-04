import csv
import functools
from collections.abc import Sequence
import itertools
import threading
import time

import numpy as np
import pandas as pd
import matplotlib.pyplot as plt
from scipy.interpolate import interp1d
import scipy.optimize as opt
import os
import bluesky.plans as bp
from bluesky.plans import scan, adaptive_scan, spiral_fermat, spiral,scan_nd
from bluesky.plan_stubs import abs_set, mv, caching_repeater, unstage_all
from bluesky.preprocessors import baseline_decorator, subs_decorator, run_decorator, stub_wrapper, plan_mutator, finalize_wrapper
from bluesky.utils import plan, make_decorator, root_ancestor, Msg
import bluesky.plan_stubs as bps
import bluesky.preprocessors as bpp
from bluesky.protocols import Readable, NamedMovable
from bluesky import RunEngine
from ophyd.sim import NullStatus, SynAxis, SynSignal
from ophyd.status import StatusBase
# from bluesky.callbacks import LiveTable, LivePlot, CallbackBase
###from pyOlog.SimpleOlogClient import SimpleOlogClient
from esm import ss_csv
from cycler import cycler
from collections import ChainMap
import math
import re
from boltons.iterutils import chunked

# ================================================================================================================
# TODO: Remove if this PR is merged and released: https://github.com/bluesky/bluesky/pull/1976 
# ================================================================================================================
def fixed_lazily_stage_wrapper(plan):
    """
    This is a preprocessor that inserts 'stage' messages and appends 'unstage'.

    The first time an object is seen in `plan`, it is staged. To avoid
    redundant staging we actually stage the object's ultimate parent.

    At the end, in a `finally` block, an 'unstage' Message issued for every
    'stage' Message.

    Parameters
    ----------
    plan : iterable or iterator
        a generator, list, or similar containing `Msg` objects

    Yields
    ------
    msg : Msg
        messages from plan with 'stage' messages inserted and 'unstage'
        messages appended
    """
    COMMANDS = set(["read", "set", "trigger", "kickoff"])  # noqa: C405
    # Cache devices in the order they are staged; then unstage in reverse.
    devices_staged = []

    def inner(msg):
        if msg.command in COMMANDS:
            root = root_ancestor(msg.obj)
            if root not in devices_staged:

                def new_gen():
                    # Here we insert a 'stage' message
                    ret = yield Msg("stage", root)
                    # and cache the result
                    if ret is None:
                        # The generator may be being list-ified.
                        # This is a hack to make that possible.
                        ret = [root]
                    devices_staged.extend(ret)
                    # and then proceed with our regularly scheduled programming
                    yield msg

                return new_gen(), None
        return None, None

    def inner_unstage_all():
        yield from unstage_all(*reversed(devices_staged))

    return (yield from finalize_wrapper(plan_mutator(plan, inner), inner_unstage_all()))

fixed_lazily_stage_decorator = make_decorator(fixed_lazily_stage_wrapper)
# ================================================================================================================
# ================================================================================================================
# TODO: Remove if this PR is merged and released: https://github.com/bluesky/bluesky/pull/1974
# ================================================================================================================
def single_run_repeat_wrapper(plan, num_repeats=1, md=None):
    """
    Wrap a plan to repeat it a given number of times and wrap it in a single run.

    Lazy staging so that the devices are only staged/unstaged once for the entire plan.

    Parameters
    ----------
    plan : MsgGenerator
        The plan to wrap as a generator.
    num_repeats : int, optional
        Number of times to repeat the plan. Default is 1.
    md : dict, optional
        Metadata to add to the wrapped plan.
    """

    # Extract the metadata from the plan and cache it
    cached_plan = list(plan)
    _md = md or {}
    for msg in cached_plan:
        if msg.command == "open_run":
            _md.update(msg.kwargs)
            break
    _md.update(
        {
            "num_repeats": num_repeats,
        }
    )

    @fixed_lazily_stage_decorator()
    @run_decorator(md=_md)
    def inner():
        return (yield from caching_repeater(num_repeats, stub_wrapper(msg for msg in cached_plan)))

    return (yield from inner())
# ================================================================================================================


@plan
def repeat_scan(*args, num_repeats=1, md=None, **kwargs):
    """
    Repeat a scan a given number of times. Stages/unstages the devices only once for the entire plan
    and keeps all data within a single Bluesky run.

    Parameters
    ----------
    *args : Any
        Positional arguments to pass to the scan plan.
    num_repeats : int, optional
        Number of times to repeat the scan. Default is 1.
    md : dict, optional
        Additional metadata to add to the wrapped plan.
    **kwargs : Any
        Keyword arguments to pass to the scan plan.

    Returns
    -------
    uid : str
        The unique identifier of the run.
    """
    return (yield from single_run_repeat_wrapper(scan(*args, **kwargs), num_repeats=num_repeats, md=md))


###COLLECTING DATA
###   The following set of "plans" is used to run different types of scans at 21-ID. Using these plan
###   instead of the in-built bluesky scans simply allows for customization of the OLOG entries, the
###   metadata and for easier inclusion of the plotting routines. The system for naming scans (which
###   is used to create an easy to follow process) is:
###
###          'scan'_('non standard scan identifier'_)'scan dimension'
###
###          With the components:
###
###              'scan' : used to indicate that a scan is to be performed.
###
###              'non standard scan identifier' : This is an optional inclusion to define
###                                               non-standard scan, the list of options include:
###
###                  'multi_' : To define a plan that executes a series of scans, each saved as
###                             seperate files.
###
###
###              'scan dimension' : This defines the number of scan axes that the scan should step
###                                 through, options include:
###
###                   'time' : for time axis scans.
###                   '1D'   : for 1 dimensional motor scans
###                   '2D'   : for 2 dimensional motor scans
###                   'ND'   : for N dimensional motor scans
###
###Important Definitions:
###        motor: Any variable that can be "set" by bluesky including:
###                   motors, temperatures (if controlled by a temperature controller),
###                   pressures (if controlled by a leak valve), voltages, photon energy, etc
###
###    detectors: Any device in bluesky that provides readback including:
###                   Analyzers, cameras, pico-ammeters, currents, pressures, temperatures, etc.



###
###TIME SCANS
###These scans are used to scan over time.


def scan_time(DETS_str,num=1,delay=0,scan_type=None):
    '''
    Scan over time

    This scan provides a time measurement of a list of detectors, including live plotting and a live
    table.
    PARAMETERS
    ----------
    DETS_str : str
        The input string that is to be "unpacked" into a channel list. This needs to have the
                format definitions:
                    - DETX is the name of 'Xth' detector.
                    - every '@' symbol defines a new channel number for the preceeding detector.
                    - ChX is the channel number of the 'Xth' channel.
                    -    if ChX is 0 then it returns no channels for this detector.
                    -    if ChX is -1 then it returns all channels for this detector.
                    - every '-' symbol defines a new value for the preceeding channel number.
                    - ValX is the name of the 'Xth' value, and can be 'total', 'max' or 'min'.

                format1:  'DET1@Ch1-Val1-Val2-...@Ch2-Val1-...., DET2@Ch1-Val1-...@.... ,....'
                    If no '@' is present for a detector then it reverts to the default of channel 1.
                    If no '-' is present it reverts to the default 'Total'.

                format2: 'DET1,    DET2    ,......,   @Ch1-val1-val2-...@Ch2-val2-...@...'
                    This returns The channels and values defined by the last list entry for all
                    detectors.
                    If no '-' is present it reverts to the default 'Total'.

    num : number, optional
        Optional input of the number of points to take, default is 1. To capture until stopped using
        'ctrl-C' set 'num = None'

    delay : number, optional
        Optional delay time between succesive readings, default is 0.

    scan_type : string, optional
        Optional definition of the scan type to include in the metadata, correct use of this will
        allow searching the database to be easier (for instance, if all XPS data is given the
        scan_type 'XPS' then searching the database based on the keyword scan_type = 'XPS' will
        return all XPS scans).
     '''


    #change the "hints" on the detectors so that only the relevant info is included in LivePlot
    #and LiveTable via the builtin bec functionality.
    DETS=ESM_setup_hints(DETS_str)
    detectors=[]
    for DET in DETS.split(','): detectors.append(ip.user_ns[DET])

    #This section determines the Y axis variable to plot for the scan
    Y_axis = []

    for DET in DETS.split(','):   Y_axis+=ip.user_ns[DET].hints['fields']



    #Setup metadata
    #This section sets up the metadata that should be included in the experiment file.
    #Users can add/or change the metadata using the md={'keyword1':'value1',
    #'keyword2':'value2',..... } argument. For instance using md={'scan_type':'measurement type'}

    #setup standard metadata
    _md = {'scan_name':'scan_time','plot_Xaxis':'time','plot_Yaxis':Y_axis,
           'scan_type':scan_type,'delay':delay}


    uid=yield from count(detectors,num,delay,md=_md)

    #change the "hints" on the detectors back to the default
    DETS=ESM_setup_hints(DETS+',@-1')

    return uid


###
###1D SCANS
###   These scans are used to scan over 1 "motor" axis, the motor can be any variable that can be "set"
###   via bluesky.


def scan_1D(DETS_str, scan_motor, start, end ,step_size,scan_type=None,adaptive=None):

    '''
    scan over a single axis taking a list of detectors at each point.
    This scan provides a 1D scan using a list of detectors, including a live plot and a live table.


    PARAMETERS
    ----------
    DETS_str : str
        The input string that is to be "unpacked" into a channel list. This needs to have the
                format definitions:
                    - DETX is the name of 'Xth' detector.
                    - every '@' symbol defines a new channel number for the preceeding detector.
                    - ChX is the channel number of the 'Xth' channel.
                    -    if ChX is 0 then it returns no channels for this detector.
                    -    if ChX is -1 then it returns all channels for this detector.
                    - every '-' symbol defines a new value for the preceeding channel number.
                    - ValX is the name of the 'Xth' value, and can be 'total', 'max' or 'min'.

                format1:  'DET1@Ch1-Val1-Val2-...@Ch2-Val1-...., DET2@Ch1-Val1-...@.... ,....'
                    If no '@' is present for a detector then it reverts to the default of channel 1.
                    If no '-' is present it reverts to the default 'Total'.

                format2: 'DET1,    DET2    ,......,   @Ch1-val1-val2-...@Ch2-val2-...@...'
                    This returns The channels and values defined by the last list entry for all
                    detectors.
                    If no '-' is present it reverts to the default 'Total'.

    scan_motor : motor
        The "motor" to scan which has the form Device.motor (eg. M1D_slit.inboard)
    start : number
        The start value for the scan axis
    end : number
        The end value for the scan axis, the actual end value will be determined from the start and
        step size.
    step_size : number
        The step size for the scan axis
    scan_type : string, optional
        Optional definition of the scan type to include in the metadata, correct use of this will
        allow searching the database to be easier (for instance, if all XPS data is given the
        scan_type 'XPS' then searching the database based on the keyword scan_type = 'XPS' will
        return all XPS scans).

    Adaptive scan : list, optional
        This is a scan where the step size is adaptively set based on a target slope. For instance the
        step size starts off at steps_max, if the slope between the current point and the preceeding
        point is greater/smaller than a target slope then it decreases/increases the step size to
        achieve the desired slope. Addtionally 'backstep=True' can be used to allow for the scan to
        go back and add more points between preceding points.

        To use this feature include ', adaptive = [steps_min,steps_max,target_slope,backstep,
        threshold] after step_size in the call.

            NOTE: In this case step_size is not used, but a value must be included.

                 REQUIRED PARAMETERS FOR THIS OPTION
                     steps_min, steps_max  : Are the minimum and maximum step sizes to use in the
                     adaptive scan.

                     target slope            : Is a target slope to aim for in the scan
                     backstep                : Is a boolean (either 'True' or 'False') which
                                               determines if the scan is allowed to back step to
                                               aquire more data in a region of large change.
                     threshold               : Is a threshold for going back and rescanning a region
                                               (default is 0.8).

     '''

    #change the "hints" on the detectors so that only the relevant info is included in LivePlot
    #and LiveTable
    DETS=ESM_setup_hints(DETS_str)
    detectors=[]
    for DET in DETS.split(','): detectors.append(ip.user_ns[DET])

    # This section determines the no of steps to include in order to get as close as possible to
    #the endpoint specified.
    if(  ( start<end and step_size<0 ) or ( start>end and step_size>0 )   ):
        step_size*=-1

    steps=abs(round((end-start)/step_size))
    stop=start+step_size*steps

    #This section determines the Y axis and X axis variable names to plot for the scan, this is
    #done to allow for them to be saved to the metadata
    Y_axis = []
    for DET in DETS.split(','):   Y_axis+=ip.user_ns[DET].hints['fields']
    X_axis = scan_motor.hints['fields']
    motors_list=[X_axis]

    #Setup metadata
    #This section sets up the metadata that should be included in the experiment file. Users can
    #add/or change the metadata using the md={'keyword1':'value1','keyword2':'value2',..... }
    #argument. For instance using md={'scan_type':'measurement type'} will define the scan_type as
    #a particular measurement type.

    #setup standard metadata
    _md = {'scan_name':'scan_1D','plot_Xaxis':X_axis,'plot_Yaxis':Y_axis,'scan_type':scan_type,
           'delta':step_size}


    #Define the scan
    def inner():
        if adaptive is None:
            print (str(detectors)+","+str(scan_motor)+","+ str(start)+","+str(stop)+","+str(_md))
            return ( yield from scan(detectors,scan_motor,start,stop,steps+1,md=_md))
        else:
            return ( yield from adaptive_scan(detectors,Y_axis,scan_motor,start,stop,adaptive[0],
                                           adaptive[1],adaptive[2],adaptive[3],adaptive[4],md=_md))
        return uid


    #run the scan
    uid=yield from inner()

    #change the "hints" on the detectors back to the default
    DETS=ESM_setup_hints(DETS+',@-1')
    return uid



###
###2D SCANS
###   These scans are used to scan over 2 "motor" axes, the motors can be any variable that can be
###   "set" via bluesky.


def scan_multi_1D(DETS_str, scan_motor1, start1, end1, step_size1,scan_motor2, start2, end2,
                  step_size2,snake=False,scan_type=None,adaptive=None):
    '''
    Run a series of 1D scans over a second motor (each line saved seperately).

    Run a 2D scan using a list of detectors, having each step as a new file.
    PARAMETERS
    ----------
    DETS_str : str
        The input string that is to be "unpacked" into a channel list. This needs to have the
                format definitions:
                    - DETX is the name of 'Xth' detector.
                    - every '@' symbol defines a new channel number for the preceeding detector.
                    - ChX is the channel number of the 'Xth' channel.
                    -    if ChX is 0 then it returns no channels for this detector.
                    -    if ChX is -1 then it returns all channels for this detector.
                    - every '-' symbol defines a new value for the preceeding channel number.
                    - ValX is the name of the 'Xth' value, and can be 'total', 'max' or 'min'.

                format1:  'DET1@Ch1-Val1-Val2-...@Ch2-Val1-...., DET2@Ch1-Val1-...@.... ,....'
                    If no '@' is present for a detector then it reverts to the default of channel 1.
                    If no '-' is present it reverts to the default 'Total'.

                format2: 'DET1,    DET2    ,......,   @Ch1-val1-val2-...@Ch2-val2-...@...'
                    This returns The channels and values defined by the last list entry for all
                    detectors.
                    If no '-' is present it reverts to the default 'Total'.

    scan_motor1 : motor
        The outer "motor" to scan (which is different for each file) which has the form Device.motor
        (eg. M1D_slit.inboard)

    scan_motor2 : motor
        The inner "motor" to scan (x axis for each file) which has the form Device.motor
        (eg. M1D_slit.inboard)

    start1,start2 : numbers
        The start values for axis 1 and axis 2 respectively

    end1,end2 : numbers
        The end values axis 1 and axis 2 respectively (this is a suggested value only, real value will
        be determined  using start and step_size.

    steps1,steps2 : numbers
        The number of steps for axis 1 and axis 2 respectively.

    snake : boolean, optional
        Optional snake value (ie. have the scan move the scan_motor2 from start2 to end2 on even runs
        and from end2 to start2 on odd runs.
                To use this option in the scan you need to place ',snake=True' after steps in the scan
                call.

    scan_type : string, optional
        Optional definition of the scan type to include in the metadata, correct use of this will
        allow searching the database to be easier (for instance, if all XPS data is given the
        scan_type 'XPS' then searching the database based on the keyword scan_type = 'XPS' will
        return all XPS scans).


    Adaptive scan : boolean, True
       This is a scan where the step size is adaptively set based on a target slope. For instance the
       step size starts off at steps_max, if the slope between the current point and the preceeding
       point is greater/smaller than a target slope then it decreases/increases the step size to
       achieve the desired slope. Addtionally 'backstep=True' can be used to allow for the scan to go
       back and add more points between preceding points.

       To use this feature include ',
          adaptive = [steps2_min,steps2_max,target_slope,backstep,threshold] after step_size in the
          call.
                           NOTE: In this case step_size is not used, but a value must be included.

                           REQUIRED PARAMETERS FOR THIS OPTION
                               steps2_min, steps2_max  : Are the minimum and maximum step sizes to use
                                                         in the adaptive scan.
                               target slope            : Is a target slope to aim for in the scan
                               backstep                : Is a boolean (either 'True' or 'False') which
                                                         determines if the scan is allowed to back step
                                                         to aquire more data in a region of large
                                                         change.
                               threshold               : Is a threshold for going back and rescanning
                                                         a region (default is 0.8).
        '''

    #change the "hints" on the detectors so that only the relevant info is included
    DETS=ESM_setup_hints(DETS_str)
    detectors=[]
    for DET in DETS.split(','): detectors.append(ip.user_ns[DET])

    # This section determines the no of steps to include in order to get as close as possible to the
    #endpoint specified.
    if(  ( start1<end1 and step_size1<0 ) or ( start1>end1 and step_size1>0 )   ):
        step_size1*=-1

    steps1=abs(round((end1-start1)/step_size1))
    stop1=start1+step_size1*steps1

    if(  ( start2<end2 and step_size2<0 ) or ( start2>end2 and step_size2>0 )   ):
        step_size2*=-1

    if adaptive is None:
        steps2=abs(round((end2-start2)/step_size2))
        stop2=start2+step_size2*steps2
    else:
        steps2=adaptive[1]
        stop2=end2

    initial_uid = 'current uid'
    #This value holds the intial uid for the scan.

    #This section determines the Y axis variable to plot for the scan defined by the optional input
    #DET_channel (channel 1 is plotted if DET_channel is not specified.)
    Y_axis = []
    for DET in DETS.split(','):   Y_axis+=ip.user_ns[DET].hints['fields']
    X_axis = scan_motor2.hints['fields']
    motors_list=[X_axis]

    #Setup metadata
    #This section sets up the metadata that should be included in the experiment file. Users can
    #add/or change the metadata using the md={'keyword1':'value1','keyword2':'value2',..... }
    #argument. For instance using md={'scan_name':'measurement type'} will define the scan_name as
    #a particular measurement type.

    _md = {'scan_name':'scan_multi_1D','plot_Xaxis':X_axis,'plot_Yaxis':Y_axis,'scan_type':scan_type,
           'delta':step_size2,'multi_axis':scan_motor1.name,'multi_start':start1,'multi_stop':stop1,
           'multi_num':steps1+1, 'multi_delta':step_size1}


    for i,c_val in enumerate(np.linspace(start1, stop1, num=(steps1+1))):
    # Step through each of the outer motor values
       yield from abs_set(scan_motor1, c_val, wait=True )

       #add the location of this scan in the multi scan, and the intial uid.

       _md.update ( {'multi_pos':i+1 , 'initial_uid': initial_uid } )



       def inner_forward():
           if adaptive is None:
               return(yield from scan(detectors,scan_motor2,start2,stop2,steps2+1,md=_md))
           else:
              return( yield from adaptive_scan(detectors,Y_axis,scan_motor2.name,start2,stop2,
                                               adaptive[0],adaptive[1], adaptive[2],adaptive[3],
                                               adaptive[4],md=_md))

       def inner_backward():
           if adaptive is None:
               return (yield from scan(detectors,scan_motor2,stop2,start2,steps2+1,md=_md))
           else:
              return( yield from adaptive_scan(detectors,Y_axis,scan_motor2,stop2,start2,
                                               -1*adaptive[0],-1*adaptive[1], adaptive[2],
                                               adaptive[3],adaptive[4],md=_md))

       # performs the next step in the scan
       if snake:
           if i%2==1:
               uid=yield from inner_backward()
           else:
               uid=yield from inner_forward()
       else:
          uid= yield from inner_forward()

       if initial_uid == 'current uid':
           initial_uid = uid

    #change the "hints" on the detectors back to the default
    DETS=ESM_setup_hints(DETS+',@-1')

    return initial_uid


def scan_2D(DETS_str, scan_motor1, start1, end1, step_size1,scan_motor2, start2, end2, step_size2,
            snake=False,concurrent=False,normal_spiral=False,fermat_spiral=False,
            square_spiral=False,scan_type=None):
    '''
    Run a 2D scan using a list of detectors.

    PARAMETERS
    ----------

    DETS_str : str
        The input string that is to be "unpacked" into a channel list. This needs to have the
                format definitions:
                    - DETX is the name of 'Xth' detector.
                    - every '@' symbol defines a new channel number for the preceeding detector.
                    - ChX is the channel number of the 'Xth' channel.
                    -    if ChX is 0 then it returns no channels for this detector.
                    -    if ChX is -1 then it returns all channels for this detector.
                    - every '-' symbol defines a new value for the preceeding channel number.
                    - ValX is the name of the 'Xth' value, and can be 'total', 'max' or 'min'.

                format1:  'DET1@Ch1-Val1-Val2-...@Ch2-Val1-...., DET2@Ch1-Val1-...@.... ,....'
                    If no '@' is present for a detector then it reverts to the default of channel 1.
                    If no '-' is present it reverts to the default 'Total'.

                format2: 'DET1,    DET2    ,......,   @Ch1-val1-val2-...@Ch2-val2-...@...'
                    This returns The channels and values defined by the last list entry for all
                    detectors.
                    If no '-' is present it reverts to the default 'Total'.       detectors : list
        A list of detectors to record at each step

    scan_motor1 : motor
        The outer "motor" to scan (which is different for each file) which has the form Device.motor
        (eg. M1D_slit.inboard)

    scan_motor2 : motor
        The inner "motor" to scan (x axis for each file) which has the form Device.motor
        (eg. M1D_slit.inboard)

    start1,start2 : numbers
        The start values for axis 1 and axis 2 respectively

    end1,end2 : numbers
        The end values axis 1 and axis 2 respectively (this is a suggested value only, real value will
        be deteremind using start and step_size.

    steps1,steps2 : numbers
        The number of steps for axis 1 and axis 2 respectively.

    snake : boolean, optional
        Optional snake value (ie. have the scan move the scan_motor2 from start2 to end2 on even runs
        and from end2 to start2 on odd runs.
            To use this option in the scan you need to place ',snake=True' after steps in the scan call.

    scan_type : string, optional
        Optional definition of the scan type to include in the metadata, correct use of this will
        allow searching the database to be easier (for instance, if all XPS data is given the
        scan_type 'XPS' then searching the database based on the keyword scan_type = 'XPS' will
        return all XPS scans).


    Concurrent motion : boolean, optional
        This allows for the motion of the first and second motors to occur concurrently. This will
        map out a 1D line though 2D space, with even spaced steps for both axes.
            To use this feature include 'concurrent=True ' after step_size2 in the call.

            NOTE: In this case step_size2 is not used, but a value must be included. the step size
            of the second motor will be determined from the calucalted number of steps for motor
            one and the range of motor 2.


    spiral : boolean, optional
        Optional indicator that the scan should follow a spiral pattern, centered in the middle of
        the x and y ranges defined.

            To use this feature include ' normal_spiral = True' after step_size2 in the call

                NOTE: The radius delta is determined from the first motor step size and the number
                      of theta steps is determined from the radius delta and the motor 2 step size.
                      The pattern for the spiral is a series of expanding "rings", according to the
                      following relationships:

                                 Parameters:

                                 1. range1 = end1-start1, range2 = end2-start2

                                 2. centre1 = start1+range1/2, centre2=start2+range2/2

                                 3. delta_radius = step_size2

                                 4. num_theta = round( (4*pi*delta_radius) /
                                                             ( range2*atan(2*step_size1) )   )

                                 note: this equation ensures that the y axis step size for the
                                 largest circle is ~ step_size1

                                 5. num_rings = 1+int( ( ((range1/2)**2+(range2/2)**2)**(1/2) /
                                                                                 (delta_radius)  )**2 )

                                 6. n = the 'nth' ring in the spiral, i = the 'ith' angle for the
                                        'nth'ring

                                 Path equations:

                                 1. radius = n**(1/2) * delta_radius * num_theta/2

                                 2. delta_angle = 2*pi/( n*num_theta )

                                 3. angle  = i * delta_angle

                                 4. x = centre2 + radius*cos(angle)

                                 5. y = centre1 + radius*sin(angle)

                          REQUIRED PARAMETERS FOR THIS OPTION
                               no extra parameters are required.


    fermat spiral : boolean, optional
        Optional indicator that the scan should follow a fermat spiral pattern, centered in the
        middle of the x and y ranges, defined.

            To use this feature include ' fermat_spiral = True' after step_size2 in the call.

                NOTE: The radius delta is determined from the first motor step size and the number
                      of theta steps is determined from the radius delta and the motor2 step size.
                      The pattern for the spiral maps out a fermat spiral, according to the
                      following relationships:

                                 Parameters:

                                 1. range1 = end1-start1, range2 = end2-start2

                                 2. centre1 = start1+range1/2, centre2=start2+range2/2

                                 3. delta_radius = step_size2

                                 4. num_theta = round( (4*pi*delta_radius) /
                                                               ( range2*atan(2*step_size1) )   )
                                         note: this equation ensures that the y axis step size for
                                         the largest circle is ~ stepsize1

                                 5. num_rings = int((1.5*((range1/2)**2+(range2/2)**2)**(1/2) *
                                                                       num_theta/(2*delta_radius))**2)

                                 6. phi = 137.508 * pi/180

                                 7. n = the 'nth' ring in the spiral

                                 Path equations:

                                 1. radius = n**(1/2) * delta_radius * num_theta/2

                                 2. angle  = phi * n

                                 3. x = centre2 + radius*cos(angle)

                                 4. y = centre1 + radius*sin(angle)

                           REQUIRED PARAMETERS FOR THIS OPTION
                               no extra parameters are required.



    square spiral : boolean, optional
        Optional indicator that the scan should follow a square spiral pattern, centered in the middle
        of the x and y ranges defined.

            To use this feature include ' square_spiral = True' after step_size2 in the call

                NOTE:  The pattern for the square spiral is a series of expanding square "rings",
                the number of points in both the x and y ranges needs to be both even or both odd,
                this will be set in the plan if it is not already true.


        '''

    #change the "hints" on the detectors so that only the relevant info is included
    DETS=ESM_setup_hints(DETS_str)
    detectors=[]
    for DET in DETS.split(','): detectors.append(ip.user_ns[DET])

    # This section determines the no of steps to include in order to get as close as possible to the
    #endpoint specified.
    if(  ( start1<end1 and step_size1<0 ) or ( start1>end1 and step_size1>0 )   ):
        step_size1*=-1

    if(  ( start2<end2 and step_size2<0 ) or ( start2>end2 and step_size2>0 )   ):
        step_size2*=-1

    if concurrent is True:
        steps1=abs(round((end1-start1)/step_size1))
        stop1=start1+step_size1*steps1

        steps2=steps1
        stop2=end2
        step_size2=(stop2-start2)/steps2

    elif normal_spiral is True or fermat_spiral is True:
        range2=end2-start2
        centre2=start2+(range2)/2

        range1=end1-start1
        centre1=start1+(range1)/2

        delta_radius=step_size2
        num_theta=round( (4*math.pi*delta_radius)/( math.atan(2*step_size1)*range2) )

    elif square_spiral is True:
        range2=end2-start2
        centre2=start2+(range2)/2

        range1=end1-start1
        centre1=start1+(range1)/2

        steps2=round((end2-start2)/step_size2)
        steps1=round((end1-start1)/step_size1)


        if ( (steps2%2==1) and (steps1%2!=1) ) or ( (steps2%2!=1) and (steps1%2==1) ) :
            steps1+=1


    else:
        steps1=abs(round((end1-start1)/step_size1))
        stop1=start1+step_size1*steps1

        steps2=abs(round((end2-start2)/step_size2))
        stop2=start2+step_size2*steps2



    #This section determines the Z axis variable to plot for the scan.
    Z_axis = []
    for DET in DETS.split(','):   Z_axis+=ip.user_ns[DET].hints['fields']
    X_axis = scan_motor2.hints['fields']
    Y_axis = scan_motor1.hints['fields']

    #Setup metadata
    #This section sets up the metadata that should be included in the experiment file. Users can
    #add/or change the metadata using the md={'keyword1':'value1','keyword2':'value2',..... }
    #argument. For instance using md={'scan_name':'measurement type'} will define the scan_name
    #as a particular measurement type.

    if concurrent is True:
        _md = {'scan_name':'scan_2D','plot_Xaxis':X_axis,'plot_Yaxis':Y_axis,'plot_Zaxis':Z_axis,
               'scan_type':scan_type,'X_axis':X_axis,'X_start':start2,'X_stop':stop2,
               'X_num':steps2+1,'X_delta':step_size2,'Y_axis':Y_axis,'Y_start':start1,
               'Y_stop':stop1,'Y_num':steps1+1,'Y_delta':step_size1}

        def inner_prod():
            return(yield from inner_product_scan(detectors,steps1+1,scan_motor1,start1,stop1,
                                                 scan_motor2,start2,stop2,md=_md))

        uid= yield from inner_prod()

    elif normal_spiral is True:
         _md = {'scan_name':'scan_2D','plot_Xaxis':X_axis,'plot_Yaxis':Y_axis,'plot_Zaxis':Z_axis,
                'scan_type':scan_type, 'X_axis':X_axis,'X_start':start2,'X_end':end2,
                'X_centre':centre2,'X_range':range2,'delta_radius':delta_radius,
                'Y_axis':Y_axis,'Y_start':start1,'Y_end':end1,'Y_centre':centre1,
                'Y_range':range1,'num_theta':num_theta}


         # Define some decorators to perform at each step (table update, plot update etc.)
#         mesh = LiveMesh(X_axis,Y_axis,Z_axis, xlim=(start2-step_size2,end2+step_size2), ylim=(start1-step_size1,
#                                                                                             end1+step_size1) )

#         @subs_decorator(mesh)



         def spiral_scan():
             return(yield from spiral(detectors,scan_motor2,scan_motor1,centre2,centre1,range2,
                                      range1,delta_radius,num_theta,md=_md))

         uid= yield from spiral_scan()


    elif fermat_spiral is True:
        _md = {'scan_name':'scan_2D','plot_Xaxis':X_axis,'plot_Yaxis':Y_axis,'plot_Zaxis':Z_axis,
               'scan_type':scan_type, 'X_axis':X_axis,'X_start':start2,'X_end':end2,
               'X_centre':centre2,'X_range':range2,'delta_radius':delta_radius,'Y_axis':Y_axis,
               'Y_start':start1,'Y_end':end1,'Y_centre':centre1,'Y_range':range1,
               'num_theta':num_theta}



#        mesh = LiveMesh(X_axis,Y_axis,Z_axis, xlim=(start2-step_size2,end2+step_size2), ylim=(start1-step_size1,
#                                                                                             end1+step_size1) )

#        @subs_decorator(mesh)


        def fermat_scan():
            return(yield from spiral_fermat(detectors,scan_motor2,scan_motor1,centre2,centre1,range2,
                                            range1,delta_radius, num_theta/2,md=_md))

        uid= yield from fermat_scan()


    elif square_spiral is True:
        _md = {'scan_name':'scan_2D','plot_Xaxis':X_axis,'plot_Yaxis':Y_axis,'plot_Zaxis':Z_axis,
               'scan_type':scan_type, 'X_axis':X_axis,'X_start':start2,'X_end':end2,
               'X_centre':centre2,'X_range':range2,'x_num':steps2, 'Y_axis':Y_axis,'Y_start':start1,
               'Y_end':end1,'Y_centre':centre1,'Y_range':range1,'y_num':steps1}


#        mesh = LiveMesh(X_axis,Y_axis,Z_axis, xlim=(start2-step_size2,end2+step_size2), ylim=(start1-step_size1,
#                                                                                              end1+step_size1) )

#        @subs_decorator(mesh)


        def square_scan():
            return(yield from spiral_square(detectors,scan_motor2,scan_motor1,centre2,centre1,
                                            range2,range1, steps2+1,steps1+1,md=_md))

        uid= yield from square_scan()



    else:
        _md = {'scan_name':'scan_2D','plot_Xaxis':X_axis,'plot_Yaxis':Y_axis,'plot_Zaxis':Z_axis,
               'scan_type':scan_type, 'X_axis':X_axis,'X_start':start2,'X_stop':stop2,
               'X_num':steps2+1,'X_delta':step_size2, 'Y_axis':Y_axis,'Y_start':start1,
               'Y_stop':stop1,'Y_num':steps1+1,'Y_delta':step_size1}

#        grid = LiveGrid( (steps1+1,steps2+1) , Z_axis , ylabel= Y_axis, xlabel= X_axis, extent=(start2-step_size2/2,                                                                                                stop2+step_size2/2,start1-step_size1/2,stop1+step_size1/2),
#                         aspect=(abs( (stop2-start2)/(stop1-start1) ) ) )

#        @subs_decorator(grid)
        # Define some decorators to perform at each step (table update, plot update etc.)

        def outer_prod():
            return(yield from outer_product_scan(detectors,scan_motor1,start1,stop1,steps1+1,
                                                 scan_motor2,start2,stop2, steps2+1,snake,md=_md))

        uid=yield from outer_prod()


    #change the "hints" on the detectors back to the default
    DETS=ESM_setup_hints(DETS+",@-1")

    return uid



def scan_ND(DETS_str, *args,concurrent=False,scan_type=None):
    ''' Run an ND scan using a list of detectors.



        PARAMETERS
        ----------

    DETS_str : str
        The input string that is to be "unpacked" into a channel list. This needs to have the
                format definitions:
                    - DETX is the name of 'Xth' detector.
                    - every '@' symbol defines a new channel number for the preceeding detector.
                    - ChX is the channel number of the 'Xth' channel.
                    -    if ChX is 0 then it returns no channels for this detector.
                    -    if ChX is -1 then it returns all channels for this detector.
                    - every '-' symbol defines a new value for the preceeding channel number.
                    - ValX is the name of the 'Xth' value, and can be 'total', 'max' or 'min'.

                format1:  'DET1@Ch1-Val1-Val2-...@Ch2-Val1-...., DET2@Ch1-Val1-...@.... ,....'
                    If no '@' is present for a detector then it reverts to the default of channel 1.
                    If no '-' is present it reverts to the default 'Total'.

                format2: 'DET1,    DET2    ,......,   @Ch1-val1-val2-...@Ch2-val2-...@...'
                    This returns The channels and values defined by the last list entry for all
                    detectors.
                    If no '-' is present it reverts to the default 'Total'.
        *args : -
            This is a patterned like;
              ( ''scan_motor1, start1,end1,step_size1,  scan_motor2, start2,end2,

            step_size2,snake2    .......    scan_motorN, startN,endN,step_sizeN,snake3)

            scan_motorX  --  The Xth "motor" to scan which has the form Device.motor
                               (eg. M1D_slit.inboard), the first motor is the outer most (slowest)
                               motor and the last is the inner (fastest) motor.
            startX,endX,step_sizeX  -- The start value, end value and number of steps for the Xth
                                       motor, the end value will actually be >= to endX, to ensure
                                       that the step_size is correct.
            snakeX  -- For all motors but the first motor there is this 'snake' argument that defines
                       if a winding trajectory (min -> max, max -> min, ....) or a left-right
                       trajectory (min -> max, min -> max, ....) is to be used. This is 'True' for
                       a winding trajectory and 'False' for a left-right trajectory.

    scan_type : string optional.
            Optional definition of the scan type to include in the metadata, correct use of this
            will allow searching the database to be easier (for instance, if all XPS data is given
            the scan_type 'XPS' then searching the database based on the keyword scan_type = 'XPS'
            will return all XPS scans).

    Concurrent motion : Boolean, optional
                Optional boolean that allows for the motion of the first and second motors to occur
                concurrently. This will map out a 1D line though ND space, with even spaced steps
                for all axes.

                    To use this feature include 'concurrent=True ' after step_size2 in the call.
                        NOTE: In this case step_size2 is not used, but a value must be included.
                        The step size of the second motor will be determined from the calculated
                        number of steps for motor one and the range of motor 2.

                           REQUIRED PARAMETERS FOR THIS OPTION
                               no extra parameters are required.
        '''

    #change the "hints" on the detectors so that only the relevant info is included
    DETS=ESM_setup_hints(DETS_str)
    detectors=[]
    for DET in DETS.split(','): detectors.append(ip.user_ns[DET])

    args = list(args)
    #turn the *args entry itno a list
    args.insert(4,False)
    #insert "False" as the snake value for the first argument to make it easy to seperate the axes.
    if len(args) %5 !=0:
        raise ValueError("wrong number of positional arguments")

    chunk_args= chunked(args,5)


    Dim = len(chunk_args)
    #define the number of motor axes in the scan
    new_args = []
    #define the new args list to be sent to the scan plan.
    motors_list = []

    # This section determines the no of steps to include in order to get as close as possible to the endpoint specified.

    _md = {'scan_name':'scan_ND','scan_type':scan_type}

    # for each motor axis in the scan.
    for i,motor_list in enumerate(chunk_args):

        motor=[motor_list[0]]
        motors_list.append(list(motor)[0].hints['fields'])

        if (  (motor_list[1]<motor_list[2] and motor_list[3]<0) or
              ( motor_list[1]>motor_list[2] and motor_list[3]>0 )   ):
            motor_list[3]*=-1
        # ensure that the direction defined by the step_size matches that defined by start and stop.



        if concurrent is True:
        #if the scan is an inner product scan.
            for DET in DETS.split(','):   Y_axis+=ip.user_ns[DET].hints['fields']
            new_args.append(motor_list[0])
            new_args.append(motor_list[1])
            if i == 0:
                steps=abs(round((motor_list[2]-motor_list[1])/motor_list[3]))+1
                stop=motor_list[1]+motor_list[3]*(steps-1)
                new_args.append(stop)
                _md.update({'steps':steps,'axis'+str(Dim-i): motor_list[0].name,
                            'start'+str(Dim-i): motor_list[1],'stop'+str(Dim-i):motor_list[2],
                            'delta'+str(Dim-i):motor_list[3]})
                X_motors = [motor_list[0]]
            else:
                step_size=(motor_list[2]-motor_list[1])/(steps-1)
                new_args.append(motor_list[2])
                _md.update({'axis'+str(Dim-i): motor_list[0].name,'start'+str(Dim-i): motor_list[1],
                            'stop'+str(Dim-i):motor_list[2],'delta'+str(Dim-i):step_size})


        else:
        # if the scan is a normal outer product scan
            #define the number of steps and the new stop value based on the step_size.
            steps=abs(round((motor_list[2]-motor_list[1])/motor_list[3]))
            stop=motor_list[1]+motor_list[3]*steps

            #add the new values to the new_args list
            new_args.append(motor_list[0])
            new_args.append(motor_list[1])
            new_args.append(stop)
            new_args.append(steps+1)

            if i != 0:
                new_args.append(motor_list[4])




    #Setup metadata
    #This section sets up the metadata that should be included in the experiment file. Users can
    #add/or change the metadata using the md={'keyword1':'value1','keyword2':'value2',..... }
    #argument. For instance using md={'scan_name':'measurement type'} will define the scan_name
    #as a particular measurement type.
    _md.update({'axis'+str(Dim-i): motor_list[0].name,'start'+str(Dim-i): motor_list[1],
                'stop'+str(Dim-i):motor_list[2],'num'+str(Dim-i):steps,
                'delta'+str(Dim-i):motor_list[3]})



    #This section sets up the rest of the info and performs the correct scan.
    if concurrent is True:
    #if the scan is an inner product scan.

        #setup the table, plotting and the metadata.

        def inner_prod():
            return(yield from inner_product_scan(detectors,steps,*new_args,md=_md))

        uid= yield from inner_prod()

    else:
    # if the scan is a normal outer product scan


        #re-cast the new_args list to a tuple
        new_args = tuple(new_args)

        # Define some decorators to perform at each step (table update, plot update etc.)


        def outer_prod():
            return(yield from outer_product_scan(detectors,*new_args,md=_md))


        uid=yield from outer_prod()

    #change the "hints" on the detectors back to the default
    DETS=ESM_setup_hints(DETS+',@-1')

    return uid





###
###Alignment scans
###These are scans specifically written for beamline alignment.

def M3_pitch_alignment(Branch="A",adaptive=False):
    '''
    Runs a scan of the M3 mirror pitch to the exit slit to find the maximum and then sets the pitch to this value.

    This scan is used to find the optimal location of either the M3 mirror pitch. It runs a 1D scan over a
    pre-determined range for the M3 Pitch and then determines the intensity maxima position. The range of the scan is
    different if the scan is for the B branch or the A branch.

    PARAMETERS
    ----------

    Branch : string, optional
        This allows for the selection of the Branch line for the scan to use.
                    Allowed values are: A - use the "A" branch.
                                        B - use the "B" branch.

    adaptive : Boolean, optional
        This allows for the scan to be run as an adaptive scan or not.

    '''

    x_axis = M3.Ry                 # The x axis of the scan

    FE_hgap_axis = FEslit.h_gap     # The front end horizontal gap motor
    FE_hgap_pos  = 1.0               # The front end horizontal gap value
    FE_vgap_axis = FEslit.v_gap     # The front end vertical gap motor
    FE_vgap_pos  = 1.0               # The front end vertical gap value

    scan_type_str='M3_pitch_alignment_'+Branch

    if Branch == "A":
        x_start = -0.718              # The x_axis start value of the scan
        x_end   = -0.705              # The x_axis end value of the scan
        stepsize_min = 0.0001        # The minimum x_axis step size of the scan
        stepsize_max = 0.002         # The maximum x_axis step size of the scan
        target_delta = 5E-9          # The target delta between each step in the scan
        backstep = True               # Allow backsteps to complete the peak or not
        threshold =  0.8              # The threshold for the adaptive scan

        detector = qem07      # The detector to use for the scan.
        det_range = '350 pC'     # The range to use for the scan
        det_vals_reading = 5  # The values per reading to use.
        det_avg_time = 1    # The averaging time to use.
        det_int_time = 0.0004 # The integration time to use.

        Exit_Slit_hgap_motor = ExitSlitA.h_gap # The motor required to move the horizontal exit slit
        Exit_Slit_hgap_pos = 5                # The horizontal gap opening to use
        Exit_Slit_vgap_motor = ExitSlitA.v_gap # THe motor required to move the vertical exit slit
        Exit_Slit_vgap_pos = 5                # The vertical gap opening to use


        Diode_motor = BTA2diag.trans    #The motor to move the diode into position.
        Diode_pos = -63                  #The position of the diode motor to be used during the scan



    elif Branch == "B":
        x_start = -0.75              # The x_axis start value of the scan
        x_end   = -0.725             # The x_axis end value of the scan
        stepsize_min = 0.0001        # The minimum x_axis step size of the scan
        stepsize_max = 0.002         # The maximum x_axis step size of the scan
        target_delta = 5E-9          # The target delta between each step in the adaptive scan
        backstep = True               # Allow backsteps to complete the peak or not in the adative scan
        threshold = 0.8               # the threshold for the adaptive scan


        detector = qem12      # The detector to use for the scan.
        det_range = '350 pC'     # The range to use for the scan
        det_vals_reading = 5  # The values per reading to use.
        det_avg_time = 1      # The averaging time to use.
        det_int_time = 0.0004 # The integration time to use.

        Exit_Slit_hgap_motor = ExitSlitB.h_gap # The motor required to move the horizontal exit slit
        Exit_Slit_hgap_pos = 5                 # The horizontal gap opening to use
        Exit_Slit_vgap_motor = ExitSlitB.v_gap # The motor required to move the vertical exit slit
        Exit_Slit_vgap_pos = 5                  # The vertical gap opening to use

        Diode_motor = BTB2diag.trans    #The motor to move the diode into position.
        Diode_pos = -63                  #The position of the diode motor to be used during the scan


    # Read the intial values for each motor that is to be moved.
    initial_x_pos  =x_axis.position

    initial_FE_hgap_pos = FE_hgap_axis.position
    initial_FE_vgap_pos = FE_vgap_axis.position

    initial_det_range = detector.em_range.get()               # The initial detector range
    initial_det_vals_reading = detector.values_per_read.get() # The initial values per reading.
    initial_det_avg_time = detector.averaging_time.get()      # The initial averaging time.
    initial_det_int_time = detector.integration_time.get()    # The initial integration time.

    initial_Exit_Slit_hgap_pos = Exit_Slit_hgap_motor.position # The initial horizontal gap opening
    initial_Exit_Slit_vgap_pos = Exit_Slit_vgap_motor.position # The initial vertical gap opening

    initial_diode_pos = Diode_motor.position                   # The initial location of the diode motor.

    #Move the values to the starting positions for the scan.

    yield from mv( x_axis,x_start, #FE_hgap_axis,FE_hgap_pos, FE_vgap_axis,FE_vgap_pos,
                   Diode_motor,Diode_pos, Exit_Slit_hgap_motor,Exit_Slit_hgap_pos,
                   Exit_Slit_vgap_motor,Exit_Slit_vgap_pos)

    detector.em_range.put(det_range)                    # The range to use for the scan
    detector.values_per_read.put(det_vals_reading)      # The values per reading to use.
    detector.averaging_time.put(det_avg_time)           # The averaging time to use.
    detector.integration_time.put(det_int_time)         # The integration time to use.

    #Run the scan
    if adaptive is False:
        uid= yield from scan_1D(detector.name,x_axis,x_start,x_end,stepsize_min,
                                scan_type=scan_type_str)
    elif adaptive is True:
        uid= yield from scan_1D(detector.name,x_axis,x_start,x_end,stepsize_min,
                                scan_type=scan_type_str,
                                adaptive=[stepsize_min,stepsize_max, target_delta,backstep,threshold])


    #move everything to the initial positions
    yield from mv( Diode_motor,initial_diode_pos, Exit_Slit_hgap_motor,initial_Exit_Slit_hgap_pos,
                   Exit_Slit_vgap_motor,initial_Exit_Slit_vgap_pos)
                  #FE_hgap_axis,initial_FE_hgap_pos, FE_vgap_axis,initial_FE_vgap_pos


    detector.em_range.put(initial_det_range)                    # The range to use for the scan
    detector.values_per_read.put(initial_det_vals_reading)      # The values per reading to use.
    detector.averaging_time.put(initial_det_avg_time)           # The averaging time to use.
    detector.integration_time.put(initial_det_int_time)         # The integration time to use

    #Determine the location of the maximum intensity.

    if uid is not None:
        flush_tiled()
        output=max_in_1D(uid)
        yield from mv( x_axis,initial_x_pos ) # this move helps with the backlash issue I have noticed
        yield from mv( x_axis,output[0] )
        #set the scan axis to the new value.
    else:
        yield from mv( x_axis,initial_x_pos )
        output=None

    return output


def FE_slits_alignment(detector_location="Diagon",mv_center=False,return_all=False):
    '''
    Take an image of the beam relative to the Bremstrahlung collimator using the diagon or using either branches
    gas cell diode.

    This scan is used to check the location of the X-ray's relative to the Bremstrahlung collimator,
    which is the first apperture downstream of the ratchet wall. The centre value is then compared to
    an expected value which indicates if the 'bumps' need to be corrected.

    PARAMETERS
    ----------
    detector_location : string, optional
        This allows for the selection of the Diagon (default selection) or the gas cell qem as the detector
        that is used to take the scan. Allowed values are: Diagon - use the Diagon.
                                                           Gas_cellA - use the A branch gas cell qem.
                                                           Gas_cellB - use the B branch gas cell qem.

    mv_center : Boolean, optional
        This allows for the routine to move the exit slits to the "fitted" beam center.


    return_all : Boolean, optional
        This allows for the routine to return all motors moved during the scan to their original locations.
        To use this set return_all = True.

    '''
    # Define some parameters that are to be used in the scan, these are designed to be 'preset' and hence are not
    #'inputted' into the scan.
    Und = EPU1.gap
    Und_gap = 35.5  #The gap to use for the undulator, together with the photon energy they ensure that the 'image' is of
               # a 2D 'peak' to allow for ease of calculations in the routine.

    x_axis = FEslit.h_center # The x axis of the scan
    x_start = -5              # The x_axis start value of the scan
    x_end   = 5               # The x_axis end value of the scan
    x_stepsize = .5          # The x_axis step size of the scan

    y_axis = FEslit.v_center # The y axis of the scan
    y_start = -5              # The y_axis start value of the scan
    y_end   = 5              # The y_axis end value of the scan
    y_stepsize = .5         # The y_axis step size of the scan


    FE_hgap_axis = FEslit.h_gap     # The front end horizontal gap motor
    FE_hgap_pos  = 0.75              # The front end horizontal gap value
    FE_vgap_axis = FEslit.v_gap     # The front end vertical gap motor
    FE_vgap_pos  = 0.75              # The front end vertical gap value

    accuracy_level = 0.2    #Used to compare the old and new "center" positions, if the difference is larger
                            #than this it sends out a warning and does not update


    if detector_location == 'Diagon':
        detector = Diag1_CamH # The detector to use for the scan.
        det_exp_time = 0.5    # The exposure time to use for the scan.
        det_aqu_period = 0.5  # The aquire period for the detector.
        det_num_images = 1    # The number of images to aquire at each step.
        det_exp_image = 1     # The number of exposures per image to aquire at each step.

        det_Mir_motor = Diagon.H_mirror # The motor axis associated with the mirror for the diagon detector
        det_Mir_pos = -55               # The value the Mirror motor should be at during the measurement
        det_Yag_motor = Diagon.H_Yag    # The motor axis associated with the Yag for the diagon detector
        det_Yag_pos = 0                 # The value the Yag motor should be during the measurement

        det_Mir2nd_motor = Diagon.V_mirror # The motor axis associated with the mirror for the diagon detector
        det_Mir2nd_pos = 0                 # The value the Mirror motor should be at during the measurement
                                           # (indicating that it is retracted).

        det_ROI1_Xstart = 300 # The starting point for ROI1.
        det_ROI1_Xsize  = 780 # The size, in points, for ROI1.
        det_ROI1_Ystart = 85  # The starting point for ROI1.
        det_ROI1_Ysize  = 780 # The size, in points, for ROI1.

        scan_type_str='FE_slit_alignment_Diagon'

    elif detector_location == 'Gas_cellA':
        detector = qem07      # The detector to use for the scan.
        det_range = '50 pC'     # The range to use for the scan
        det_vals_reading = 5  # The values per reading to use.
        det_avg_time = 0.1    # The averaging time to use.
        det_int_time = 0.0004 # The integration time to use.

        Exit_Slit_hgap_motor = ExitSlitA.h_gap # THe motor required to move the horizontal exit slit
        Exit_Slit_hgap_pos = 500                # The horizontal gap opening to use
        Exit_Slit_vgap_motor = ExitSlitA.v_gap # THe motor required to move the vertical exit slit
        Exit_Slit_vgap_pos = 500                # The vertical gap opening to use

        PGM_Energy_motor = PGM.Energy    #The motor required to move the PGM energy.
        PGM_Energy_pos = 662             #THe energy at which to perform the scan.


        Diode_motor = BTA2diag.trans    #The motor to move the diode into position.
        Diode_pos = -63                  #The position of the diode motor to be used during the scan

        scan_type_str='FE_slit_alignment_Gas_cellA'


    elif detector_location == 'Gas_cellB':
        detector = qem12      # The detector to use for the scan.
        det_range = '50 pC'     # The range to use for the scan
        det_vals_reading = 5  # The values per reading to use.
        det_avg_time = 0.1    # The averaging time to use.
        det_int_time = 0.0004 # The integration time to use.

        Exit_Slit_hgap_motor = ExitSlitB.h_gap # The motor required to move the horizontal exit slit
        Exit_Slit_hgap_pos = 500                # The horizontal gap opening to use
        Exit_Slit_vgap_motor = ExitSlitB.v_gap # The motor required to move the vertical exit slit
        Exit_Slit_vgap_pos = 500                # The vertical gap opening to use

        PGM_Energy_motor = PGM.Energy    #The motor required to move the PGM energy.
        PGM_Energy_pos = 662             #THe energy at which to perform the scan.


        Diode_motor = BTB2diag.trans    #The motor to move the diode into position.
        Diode_pos = -63                  #The position of the diode motor to be used during the scan

        scan_type_str='FE_slit_alignment_Gas_cellB'


    else:
        return None

    # Read the intial values for each motor that is to be moved.
    initial_Und_gap =Und.position
    initial_x_axis  =x_axis.position
    initial_y_axis  =y_axis.position

    initial_FE_hgap_pos = FE_hgap_axis.position
    initial_FE_vgap_pos = FE_vgap_axis.position

    if detector_location == 'Diagon':

        initial_det_exp_time = detector.cam.acquire_time.value
        initial_det_aqu_period = detector.cam.acquire_period.value
        initial_det_num_images = detector.cam.num_images.value
        initial_det_exp_image = detector.cam.num_exposures.value

        initial_det_ROI_Xstart = detector.roi1.min_xyz.min_x.value
        initial_det_ROI_Xsize = detector.roi1.size.x.value
        initial_det_ROI_Ystart = detector.roi1.min_xyz.min_y.value
        initial_det_ROI_Ysize = detector.roi1.size.y.value

        initial_det_Mir_pos = det_Mir_motor.position
        initial_det_Yag_pos = det_Yag_motor.position

    elif 'Gas_cell' in detector_location:

        initial_det_range = detector.em_range.get()               # The initial detector range
        initial_det_vals_reading = detector.values_per_read.get() # The initial values per reading.
        initial_det_avg_time = detector.averaging_time.get()      # The initial averaging time.
        initial_det_int_time = detector.integration_time.get()    # The initial integration time.

        initial_Exit_Slit_hgap_pos = Exit_Slit_hgap_motor.position # The initial horizontal gap opening
        initial_Exit_Slit_vgap_pos = Exit_Slit_vgap_motor.position # The initial vertical gap opening

        initial_PGM_Energy_pos = PGM_Energy_motor.position         #The initial photon energy.
        initial_diode_pos = diode_motor.position                   # The initial location of the diode motor.

    #ADD A CLOSE SHUTTER CALL HERE




    #Move the values to the starting positions for the scan.

    yield from mv( Und,Und_gap,  x_axis,x_start,  y_axis, y_start,
                  FE_hgap_axis,FE_hgap_pos,  FE_vgap_axis,FE_vgap_pos)

    if detector_location == 'Diagon':
        yield from mv (det_Mir_motor,det_Mir_pos,  det_Yag_motor,det_Yag_pos)

        detector.cam.acquire_time.put(det_exp_time)
        detector.cam.acquire_period.put(det_aqu_period)
        detector.cam.num_images.put(det_num_images)
        detector.cam.num_exposures.put(det_exp_image)

        detector.roi1.min_xyz.min_x.put(det_ROI1_Xstart)
        detector.roi1.size.x.put(det_ROI1_Xsize)
        detector.roi1.min_xyz.min_y.put(det_ROI1_Ystart)
        detector.roi1.size.y.put(det_ROI1_Ysize)
    elif 'Gas_cell' in detector_location:
        yield from mv(Exit_Slit_hgap_motor,Exit_Slit_hgap_pos,  Exit_Slit_vgap_motor,Exit_Slit_vgap_pos,
                      PGM_Energy_motor,PGM_Energy_pos,   diode_motor,Diode_pos)

        detector.em_range.put(det_range)                    # The range to use for the scan
        detector.values_per_read.put(det_vals_reading)      # The values per reading to use.
        detector.averaging_time.put(det_avg_time)           # The averaging time to use.
        detector.integration_time.put(det_int_time)         # The integration time to use.



    #ADD AN OPEN SHUTTER CALL HERE

    uid=yield from (scan_2D([detector],y_axis,y_start,y_end,y_stepsize,x_axis,x_start,x_end,x_stepsize,snake=True,
                                scan_type=scan_type_str))


    if uid is not None:
        flush_tiled()
        hdr=db[uid]
        output=max_in_2D(uid)

        max_y=output[1]
        max_x=output[2]

        if (abs(max_x/initial_x_axis-1) <= accuracy_level) and (abs(max_y/initial_y_axis-1) <= accuracy_level):
            print ("The fitted FE slit position at the ",str(detector_location),
                   " detector is: FE_slit_h_center = ",max_x," FE_slit_v_center = ", max_y)
        else:
            mv_center=False
            print ("WARNING:: THE NEW FITTED POSITION IS DIFFERENT FROM THE NEW POSITION BY ",
                   max(abs(max_x-initial_x_axis),abs(max_y-initial_y_axis) ),
                   " (The fitted FE slit position at the ",detector_location,
                   " detector is: FE_slit_h_center = ",max_x," FE_slit_v_center = ", max_y,
                   ", the new position has not been set)")

    else:
        max_x=None
        max_y=None


    # Reset the values to the original position if 'return_all = True'
    #ADD A CLOSE PHOTON SHUTTER LINE HERE.
    if return_all is True:


        yield from mv( Und,initial_Und_gap,  x_axis,initial_x_axis,  y_axis, initial_y_axis)

        if detector_location == 'Diagon':
            yield from mv(det_Mir_motor,initial_det_Mir_pos,  det_Yag_motor,initial_det_Yag_pos)

            detector.cam.acquire_time.put(initial_det_exp_time)
            detector.cam.acquire_period.put(initial_det_aqu_period)
            detector.cam.num_images.put(initial_det_num_images)
            detector.cam.num_exposures.put(initial_det_exp_image)

            detector.roi1.min_xyz.min_x.put(initial_det_ROI_Xstart)
            detector.roi1.size.x.put(initial_det_ROI_Xsize)
            detector.roi1.min_xyz.min_y.put(initial_det_ROI_Ystart)
            detector.roi1.size.y.put(initial_det_ROI_Ysize)

        elif 'Gas_cell' in detector_location:
            yield from mv(Exit_Slit_hgap_motor,initial_Exit_Slit_hgap_pos,
                          Exit_Slit_vgap_motor,initial_Exit_Slit_vgap_pos,
                          PGM_Energy_motor,initial_PGM_Energy_pos,
                          diode_motor,initial_diode_pos)

            detector.em_range.put(initial_det_range)                    # The range to use for the scan
            detector.values_per_read.put(initial_det_vals_reading)      # The values per reading to use.
            detector.averaging_time.put(initial_det_avg_time)           # The averaging time to use.
            detector.integration_time.put(initial_det_int_time)         # The integration time to use.



    if mv_center is True:
        yield from mv(FE_hgap_axis,max_x,  FE_vgap_axis,max_y)
    elif return_all is True:
        yield from mv (FE_hgap_axis,initial_FE_hgap_pos,  FE_vgap_axis,initial_FE_vgap_pos)


    #ADD AN OPEN SHUTTER CALL HERE

    return [max_x,max_y]


def Mirror_alignment(axes='M1_Ry_M3_Ry',Branch='A',mv_optimum=True,return_all=True):
    '''
    Aligns the M1 and/or M3 mirrors to the exit slit but looking at the intensity and/or linewidth after
    the exit slit.

    This scan is used to find the optimal location of either the M1 or M3 mirror axes. It runs a 2D scan over a
    pre-determined range for the 2 axes and then determines the intensity maxima position.

    PARAMETERS
    ----------
    axes : string, optional
        This allows for the selection of the 2 axes to be used in the scan.
                    Allowed values are: M1_Ry_M3_Ry - scan over the pitch of both mirrors.
                                        M3_X_M3_Ry  - scan the M3 mirror in-out and pitch.
                                        M3_Z_M3_Ry  - scan the M3 mirror along the beam and pitch.
                                        M3_Rz_M3_Ry  - scan the M3 mirror along the beam and pitch.
                                        OTHERS TO BE ADDED.

    Branch : string, optional
        This allows for the selection of the Branch line for the scan to use.
                    Allowed values are: A - use the "A" branch.
                                        B - use the "B" branch.

    mv_optimal : Boolean, optional
        This allows for the routine to move the mirror axes to the "fitted" position at the end of the scan.


    return_all : Boolean, optional
        This allows for the routine to return all motors moved during the scan to their original locations.
        To use this set return_all = True.

    '''
    # Define some parameters that are to be used in the scan, these are designed to be 'preset' and hence are not
    #'inputted' into the scan.
    Und = EPU1.gap
    Und_gap = 35.5  #The gap to use for the undulator, together with the photon energy they ensure that the 'correct' detector
                    #settings are used

    FE_hgap_axis = FEslit.h_gap     # The front end horizontal gap motor
    FE_hgap_pos  = 0.75              # The front end horizontal gap value
    FE_vgap_axis = FEslit.v_gap     # The front end vertical gap motor
    FE_vgap_pos  = 0.75              # The front end vertical gap value

    PGM_Energy_motor = PGM.Energy    #The motor required to move the PGM energy.
    PGM_Energy_pos = 662             #The photon energy at which to perform the scan.


    det_range = '350 pC'     # The range to use for the scan
    det_vals_reading = 5  # The values per reading to use.
    det_avg_time = 0.1    # The averaging time to use.
    det_int_time = 0.0004 # The integration time to use.

    accuracy_level = 0.1    #Used to compare the old and new "center" positions, if the difference is larger
                            #than this it sends out a warning and does not update

    if Branch == "A":
        Exit_Slit_hgap_motor = ExitSlitA.h_gap # The motor required to move the horizontal exit slit
        Exit_Slit_hgap_pos = 0                  # The horizontal gap opening to use
        Exit_Slit_vgap_motor = ExitSlitA.v_gap # The motor required to move the vertical exit slit
        Exit_Slit_vgap_pos = 5                  # The vertical gap opening to use

        Diode_motor = BTA2diag.trans    #The motor to move the diode into position.
        Diode_pos = -63                  #The position of the diode motor to be used during the scan

        detector = qem07      # The detector to use for the scan.


    elif Branch == "B":
        Exit_Slit_hgap_motor = ExitSlitB.h_gap # The motor required to move the horizontal exit slit
        Exit_Slit_hgap_pos = 10                 # The horizontal gap opening to use
        Exit_Slit_vgap_motor = ExitSlitB.v_gap # The motor required to move the vertical exit slit
        Exit_Slit_vgap_pos = 10                 # The vertical gap opening to use

        Diode_motor = BTB2diag.trans    #The motor to move the diode into position.
        Diode_pos = -63                  #The position of the diode motor to be used during the scan

        detector = qem12      # The detector to use for the scan.

    else:
        return None


    if axes == "M1_Ry_M3_Ry":
        if Branch == "A":
            x_axis = M3.Ry                 # The x axis of the scan
            x_start = -0.7085              # The x_axis start value of the scan
            x_end   = -0.7035              # The x_axis end value of the scan
            x_stepsize = -0.00002          # The x_axis step size of the scan

            y_axis = M1.Ry               # The y axis of the scan
            y_start = -3660              # The y_axis start value of the scan
            y_end   = -3620              # The y_axis end value of the scan
            y_stepsize =  2              # The y_axis step size of the scan

        elif Branch == "B":
            x_axis = M3.Ry                # The x axis of the scan
            x_start = -0.719              # The x_axis start value of the scan
            x_end   = -0.714              # The x_axis end value of the scan
            x_stepsize = -0.00002         # The x_axis step size of the scan

            y_axis = M1.Ry               # The y axis of the scan
            y_start = -3640              # The y_axis start value of the scan
            y_end   = -3600              # The y_axis end value of the scan
            y_stepsize =  2              # The y_axis step size of the scan


        scan_type_str='Mirror_alignment_M1_RY_M3_RY_Branch_'+Branch


    elif axes == "M3_X_M3_Ry":
        if Branch == "A":
            x_axis = M3.Ry # The x axis of the scan
            x_start = -0.71              # The x_axis start value of the scan
            x_end   = -0.695              # The x_axis end value of the scan
            x_stepsize = -0.00002           # The x_axis step size of the scan

            y_axis = M3.X # The y axis of the scan
            y_start = -0.3              # The y_axis start value of the scan
            y_end   = 1.5               # The y_axis end value of the scan
            y_stepsize = 0.1            # The y_axis step size of the scan

        elif Branch == "B":
            x_axis = M3.Ry # The x axis of the scan
            x_start = -0.726               # The x_axis start value of the scan
            x_end   = -0.71                # The x_axis end value of the scan
            x_stepsize = -0.0001           # The x_axis step size of the scan

            y_axis = M3.X # The y axis of the scan
            y_start = 1.1                # The y_axis start value of the scan
            y_end   = 3                  # The y_axis end value of the scan
            y_stepsize = 0.05            # The y_axis step size of the scan

        scan_type_str='Mirror_alignment_M3_X_M3_RY_Branch_'+Branch

    elif axes == "M3_Z_M3_Ry":
        if Branch == "A":
            x_axis = M3.Ry # The x axis of the scan
            x_start = -0.7085              # The x_axis start value of the scan
            x_end   = -0.7035             # The x_axis end value of the scan
            x_stepsize = -0.00002           # The x_axis step size of the scan

            y_axis = M3.Z # The y axis of the scan
            y_start = -2.5              # The y_axis start value of the scan
            y_end   = 2.5               # The y_axis end value of the scan
            y_stepsize = 0.25            # The y_axis step size of the scan

        elif Branch == "B":
            x_axis = M3.Ry # The x axis of the scan
            x_start = -0.7085              # The x_axis start value of the scan
            x_end   = -0.7035             # The x_axis end value of the scan
            x_stepsize = -0.00002           # The x_axis step size of the scan

            y_axis = M3.Z # The y axis of the scan
            y_start = -2.5              # The y_axis start value of the scan
            y_end   = 2.5               # The y_axis end value of the scan
            y_stepsize = 0.25            # The y_axis step size of the scan

        scan_type_str='Mirror_alignment_M3_Z_M3_RY_Branch_'+Branch


    elif axes == "M3_Rz_M3_Ry":
        if Branch == "A":
            x_axis = M3.Ry # The x axis of the scan
            x_start = -0.7085              # The x_axis start value of the scan
            x_end   = -0.7035              # The x_axis end value of the scan
            x_stepsize = -0.00002           # The x_axis step size of the scan

            y_axis = M3.Rz               # The y axis of the scan
            y_start = -1.5              # The y_axis start value of the scan
            y_end   = 0.75               # The y_axis end value of the scan
            y_stepsize = 0.25            # The y_axis step size of the scan

        elif Branch == "B":
            x_axis = M3.Ry # The x axis of the scan
            x_start = -0.735              # The x_axis start value of the scan
            x_end   = -0.70              # The x_axis end value of the scan
            x_stepsize = -0.0005           # The x_axis step size of the scan

            y_axis = M3.Rz               # The y axis of the scan
            y_start = -1.5              # The y_axis start value of the scan
            y_end   = 1.5               # The y_axis end value of the scan
            y_stepsize = 0.25            # The y_axis step size of the scan

        scan_type_str='Mirror_alignment_M3_Rz_M3_Ry_Branch_'+Branch


    else:
        return None


    #Save the initial values of all moved motors so that they can be reset.
    initial_Und_gap = Und.position                             # The initial Undulator position.
    initial_PGM_Energy_pos = PGM_Energy_motor.position         # The initial PGM energy.
    initial_det_range = detector.em_range.get()               # The initial detector range.
    initial_det_vals_reading = detector.values_per_read.get() # The initial values per reading.
    initial_det_avg_time = detector.averaging_time.get()      # The initial averaging time.
    initial_det_int_time = detector.integration_time.get()    # The initial integration time.
    initial_x_axis_pos = x_axis.position                       # The initial x_axis position.
    initial_y_axis_pos = y_axis.position                       # The initial y_axis position.
    initial_Exit_Slit_vgap_pos = Exit_Slit_vgap_motor.position # The initial vertical gap for the exit slit.
    initial_Exit_Slit_hgap_pos = Exit_Slit_hgap_motor.position # The initial horizontal gap for the exit slit.
    initial_FE_hgap_pos  = FE_hgap_axis.position              # The initial front end horizontal gap value.
    initial_FE_vgap_pos  = FE_vgap_axis.position              # The initial front end vertical gap value.
    initial_Diode_pos = Diode_motor.position                   # The initial location of the diode motor.

    #Set the values to the correct initial states here.

    #ADD A CLOSE SHUTTER CALL HERE.
    yield from mv( Und,Und_gap,  x_axis,x_start,  y_axis, y_start, Exit_Slit_vgap_motor,Exit_Slit_vgap_pos,
                   Exit_Slit_hgap_motor,Exit_Slit_hgap_pos,  PGM_Energy_motor,PGM_Energy_pos,
                   FE_hgap_axis,FE_hgap_pos,    FE_vgap_axis,FE_vgap_pos,   Diode_motor,Diode_pos)

    detector.em_range.put(det_range)                    # The range to use for the scan
    detector.values_per_read.put(det_vals_reading)      # The values per reading to use.
    detector.averaging_time.put(det_avg_time)           # The averaging time to use.
    detector.integration_time.put(det_int_time)         # The integration time to use.

    #ADD AN OPEN SHUTTER CALL HERE.

    # Run the scan
    uid=yield from (scan_2D([detector],y_axis,y_start,y_end,y_stepsize,x_axis,x_start,x_end,x_stepsize,snake=False,
                                scan_type=scan_type_str))


    if uid is not None:
        flush_tiled()
        output=max_in_2D(uid)
        print (output)

        max_y=output[0]
        max_x=output[1]


        if abs(max_x/initial_x_axis_pos-1) <= accuracy_level and abs(max_y/initial_y_axis_pos-1) <= accuracy_level:
            print ("The fitted x axis positions at the ",Branch," ",x_axis_motor.name, " motor are: ",max_x,
                   ". The fitted y axis positions at the ",Branch," ",y_axis_motor.name, " motor are: ",max_y)

        else:
            mv_optimum=False
            print ("WARNING:: THE NEW FITTED POSITION IS DIFFERENT FROM THE OLD POSITION BY ",max(abs(max_x-initial_x_axis_pos),
                    abs(max_y-initial_y_axis_pos) ),"(The fitted x axis positions at the ",Branch," ",x_axis_motor.name, " motor are: ",max_x,
                   ". The fitted y axis positions at the ",Branch," ",y_axis_motor.name, " motor are: ",max_y,". The new position has not been set")

    else:
       output=None
       max_x=None
       max_y=None



    # Reset the values to the original position if 'return_all = True'
    #ADD A CLOSE PHOTON SHUTTER LINE HERE.
    if return_all is True:
        yield from mv( Und,initial_Und_gap,   Exit_Slit_vgap_motor,initial_Exit_Slit_vgap_pos,
                       Exit_Slit_hgap_motor,initial_Exit_Slit_hgap_pos,  PGM_Energy_motor,initial_PGM_Energy_pos,
                       FE_hgap_axis,initial_FE_hgap_pos,    FE_vgap_axis,initial_FE_vgap_pos,   Diode_motor,initial_Diode_pos   )

        detector.em_range.put(initial_det_range)                    # The range to use for the scan
        detector.values_per_read.put(initial_det_vals_reading)      # The values per reading to use.
        detector.averaging_time.put(initial_det_avg_time)           # The averaging time to use.
        detector.integration_time.put(initial_det_int_time)         # The integration time to use.



    if mv_optimum is True:
        yield from mv( x_axis,max_x,  y_axis, max_y)
    elif return_all is True:
        yield from mv ( x_axis,initial_x_axis_pos,  y_axis, initial_y_axis_pos)


    #ADD AN OPEN SHUTTER CALL HERE

    return output



def M1_M3_alignment(Branch='A',mv_optimum=False,return_all=True):
    '''
    Aligns the M1 and M3 mirrorsby stepping through the combinations possible with Mirror_alignment.

    This scan is used to find the optimal location of bpth M1 and M3, it runs a series of Mirror_Alignment scans over
    all combinations of axes that regisater a difference in the intensity for the branch specfied by the Branch variable.
     Branch : string, optional
        This allows for the selection of the Branch line for the scan to use.
                    Allowed values are: A - use the "A" branch.
                                        B - use the "B" branch.

    mv_optimal : Boolean, optional
        This allows for the routine to move the mirror axes to the "fitted" position at the end of the scan.


    return_all : Boolean, optional
        This allows for the routine to return all motors moved during the scan to their original locations.
        To use this set return_all = True.

    '''

    output_M1_Ry=yield from Mirror_alignment(axes='M1_Ry_M3_Ry',Branch=Branch,mv_optimum=mv_optimum,return_all=return_all)
    output_M3_X=yield from Mirror_alignment(axes='M3_X_M3_Ry',Branch=Branch,mv_optimum=mv_optimum,return_all=return_all)
    output_M3_Z=yield from Mirror_alignment(axes='M3_Z_M3_Ry',Branch=Branch,mv_optimum=mv_optimum,return_all=return_all)
    output_M3_Rz=yield from Mirror_alignment(axes='M3_Rz_M3_Ry',Branch=Branch,mv_optimum=mv_optimum,return_all=return_all)

    print("M1_Ry, M3_Ry results are: ",output_M1_Ry," ([[amp pos M3_Ry,amp pos M1_Ry],[LW pos M3_Ry,LW pos M1_Ry])")
    print("M3_X, M3_Ry results are: ",output_M3_X," ([[amp pos M3_Ry,amp pos M3_X],[LW pos M3_Ry,LW pos M3_X])")
    print("M3_Z, M3_Ry results are: ",output_M3_Z," ([[amp pos M3_Ry,amp pos M3_Z],[LW pos M3_Ry,LW pos M3_Z])")
    print("M3_Rz, M3_Ry results are: ",output_M3_Rz," ([[amp pos M3_Ry,amp pos M3_Rz],[LW pos M3_Ry,LW pos M3_Rz])")

###
###UTILITY FUNCTIONS
### These are functions that are used in the scan plans above, but are not independent scan plans themselves.


def ESM_setup_hints(DETS_str):
    '''
    This function is used to set the hints to a sub-set of the total value of possible attributes.

    This function uses the 'set_primary' attribute of our detectors in order to change the list of
    attributes in the .hints attribute.

    PARAMETERS:
    -----------
     DETS_str : str
            The input string that is to be "unpacked" into a channel list. This needs to have the
                format definitions:
                    - DETX is the name of 'Xth' detector.
                    - every '@' symbol defines a new channel number for the preceeding detector.
                    - ChX is the channel number of the 'Xth' channel.
                    -    if ChX is 0 then it returns no channels for this detector.
                    -    if ChX is -1 then it returns all channels for this detector.
                    - every '-' symbol defines a new value for the preceeding channel number.
                    - ValX is the name of the 'Xth' value, and can be 'total', 'max' or 'min'.

                format1:  'DET1@Ch1-Val1-Val2-...@Ch2-Val1-...., DET2@Ch1-Val1-...@.... ,....'
                    If no '@' is present for a detector then it reverts to the default of channel 1.
                    If no '-' is present it reverts to the default 'Total'.

                format2: 'DET1,    DET2    ,......,   @Ch1-val1-val2-...@Ch2-val2-...@...'
                    This returns The channels and values defined by the last list entry for all
                    detectors.
                    If no '-' is present it reverts to the default 'Total'.


    DETS : Str, output
        An output string that returns a list of detectors from the list
    '''
    #create the empty DETS list.
    DETS=""

    #split the detectors str into a list of detector strs
    DET_list=DETS_str.split(',')

    if DET_list[-1].startswith('@'):
        #if the detector list is of format 2 type.
        Channel_list=DET_list[-1]
        DET_list=DET_list[:-1]

        #set the hints to the unpacked detector list.
        for i, DET_str in enumerate(DET_list):
            if i > 0:
                DETS += ','
            DETS += DET_str.partition('@')[0]
            # DAMA (mrakitin) 20180606: channel_list_unpack() returns
            # a list of values, e.g:
            #   ['qem12.current1.mean_value',
            #    'qem12.current2.mean_value',
            #    'qem12.current3.mean_value',
            #    'qem12.current4.mean_value']
            # that's why we need to loop through them.
            # Also, we need to cut the name of the device
            # ('qem12' in the example) from the string.
            for channel in channel_list_unpack(DET_str + Channel_list, dot=True):
                getattr(ip.user_ns[DET_str], channel.partition('.')[-1]).kind = 'hinted'

    else:
        #if the detector list is of format 1 type.

        #set the hints to the unpacked detector list.
        for i, DET_str in enumerate(DET_list):
            if i > 0:
                DETS += ','
            DETS += DET_str.partition('@')[0]
            det = ip.user_ns[DET_str.partition('@')[0]]
            # set everytrhing unhinted
            for c in det.read_attrs:
                getattr(det, c).kind = 'normal'
            # hint what we asked for
            for c in channel_list_unpack(DET_str, dot=True):
                getattr(det, c.partition('.')[-1]).kind = 'hinted'

    return DETS



def _get_obj_fields(fields):
    """
    If fields includes any objects, get their field names using obj.describe()
    ['det1', det_obj] -> ['det1, 'det_obj_field1, 'det_obj_field2']"
    """
    string_fields = []
    for field in fields:
        if isinstance(field, str):
            string_fields.append(field)
        else:
            try:
                field_list = sorted(field.describe().keys())
            except AttributeError:
                raise ValueError("Fields must be strings or objects with a "
                                 "'describe' method that return a dict.")
            string_fields.extend(field_list)
    return string_fields




def spiral_square_pattern(x_motor, y_motor, x_centre, y_centre, x_range, y_range, x_num,y_num):
    '''Square spiral scan, centered around (x_start, y_start)
    Parameters
    ----------
    x_motor : object, optional
        any 'setable' object (motor, temp controller, etc.)
    y_motor : object, optional
        any 'setable' object (motor, temp controller, etc.)
    x_centre : float
        x center
    y_centre : float
        y center
    x_range : float
        x width of spiral
    y_range : float
        y width of spiral
    x_num : float
        number of x axis points
    y_num : float (must be even if x_num is even and must be odd if x_num is odd, if not it is increased by 1 to ensure this)
        number of y axis points
    Returns
    -------
    cyc : cycler
    '''


    x_points, y_points = [], []

    if x_num%2==0:
        num_st= 2
        if y_num%2==1:
           y_num+=1

        offset=0.5

    else:
        num_st=1
        if y_num%2==0:
            y_num+=1

        offset=0

        x_points.append(x_centre)
        y_points.append(y_centre)

    #print( 'x_range = '+str(x_range)+', x_num = '+str(x_num)  )
    #print( 'y_range = '+str(y_range)+', y_num = '+str(y_num)  )

    delta_x = x_range/(x_num-1)
    delta_y = y_range/(y_num-1)



    num_ring = max(x_num,y_num)

    x_max=x_centre + delta_x * (x_num-1)/2
    x_min=x_centre - delta_x * (x_num-1)/2

    y_max=y_centre + delta_y * (y_num-1)/2
    y_min=y_centre - delta_y * (y_num-1)/2




    #print ( 'num_ring = '+str(num_ring)  )
    for n,i_ring in enumerate(range(num_st, num_ring+1,2)):
        #print ('x_centre: '+str(x_centre)+', delta_x: '+str(delta_x))
        #print ('y_centre: '+str(y_centre)+', delta_y: '+str(delta_y))
        x_ring_max=x_centre + delta_x * (n+offset)
        y_ring_max=y_centre + delta_y * (n+offset)
        x_ring_min=x_centre - delta_x * (n+offset)
        y_ring_min=y_centre - delta_y * (n+offset)
        #print('i_ring = '+str(i_ring)+', x_ring_min= '+str(x_ring_min)+', y_ring_min= '+str(y_ring_min)  )

        for n in range(1, i_ring):
            x = x_ring_min+delta_x*(n-1)
            y = y_ring_min

            if ( (x <= x_max) and (x>= x_min) and (y<=y_max) and (y>=y_min)     ):
                x_points.append(x)
                y_points.append(y)

        for n in range(1, i_ring):
            y = y_ring_min+delta_y*(n-1)
            x = x_ring_max

            if ( (x <= x_max) and (x>= x_min) and (y<=y_max) and (y>=y_min)     ):
                x_points.append(x)
                y_points.append(y)


        for n in range(1, i_ring):
            x = x_ring_max-delta_x*(n-1)
            y = y_ring_max

            if ( (x <= x_max) and (x>= x_min) and (y<=y_max) and (y>=y_min)     ):
                x_points.append(x)
                y_points.append(y)

        for n in range(1, i_ring):
            y = y_ring_max-delta_y*(n-1)
            x = x_ring_min

            if ( (x <= x_max) and (x>= x_min) and (y<=y_max) and (y>=y_min)     ):
                x_points.append(x)
                y_points.append(y)



    cyc = cycler(x_motor, x_points)
    cyc += cycler(y_motor, y_points)
    return cyc

def spiral_square(detectors, x_motor, y_motor, x_centre, y_centre, x_range,
                  y_range, x_num, y_num, *, per_step=None, md=None):
    '''Absolute square spiral scan, centered around (x_centre, y_centre)
    Parameters
    ----------
    detectors : list
        list of 'readable' objects
    x_motor : object
        any 'setable' object (motor, temp controller, etc.)
    y_motor : object
        any 'setable' object (motor, temp controller, etc.)
    x_centre : float
        x center
    y_centre : float
        y center
    x_range : float
        x width of spiral
    y_range : float
        y width of spiral
    x_num : float
        number of x axis points
    y_num : float (must be even if x_num is even and must be odd if x_num is odd, if not it is increased by 1 to ensure this)
        number of y axis points
    per_step : callable, optional
        hook for cutomizing action of inner loop (messages per step)
        See docstring of bluesky.plans.one_nd_step (the default) for
        details.
    md : dict, optional
        metadata
    See Also
    --------
    :func:`bluesky.plans.spiral`
    :func:`bluesky.plans.relative_spiral`
    :func:`bluesky.plans.spiral_fermat`
    :func:`bluesky.plans.relative_spiral_fermat`
    '''
    pattern_args = dict(x_motor=x_motor, y_motor=y_motor, x_centre=x_centre,
                        y_centre=y_centre, x_range=x_range, y_range=y_range,
                        x_num = x_num, y_num = y_num)
    cyc = spiral_square_pattern(**pattern_args)

    # Before including pattern_args in metadata, replace objects with reprs.
    pattern_args['x_motor'] = repr(x_motor)
    pattern_args['y_motor'] = repr(y_motor)
    _md = {'plan_args': {'detectors': list(map(repr, detectors)),
                         'x_motor': repr(x_motor), 'y_motor': repr(y_motor),
                         'x_centre': x_centre, 'y_centre': y_centre,
                         'x_range': x_range, 'y_range': y_range,
                         'x_num': x_num, 'y_num': y_num,
                         'per_step': repr(per_step)},
           'plan_name': 'spiral_square',
           'plan_pattern': 'spiral_square',
          }
    _md.update(md or {})

    return (yield from scan_nd(detectors, cyc, per_step=per_step, md=_md))


def _sample(signal, n, delay):
    """Read ``signal`` ``n`` times spaced by ``delay``.

    Returns ``(mean, std)``. Plan-message generator.
    """
    vals = np.empty(n)
    for i in range(n):
        yield from bps.sleep(delay)
        vals[i] = yield from bps.rd(signal)
    return float(np.mean(vals)), float(np.std(vals))


def _step_and_sample(motor, target, signal, settle, n, delay):
    """Move ``motor`` to ``target``, settle, then sample.

    Returns ``(mean, std)``.
    """
    yield from bps.mv(motor, target)
    yield from bps.sleep(settle)
    avg, std = yield from _sample(signal, n, delay)
    return avg, std


def m3_adjust_hillclimb(
    *,
    motor=M3.Ry,
#    signal=xqem01.current3.mean_value,
    signal=qem08.current3.mean_value,
    diag=M4AUdiag.trans,
    diag_in=-6,
    diag_out=2,
    step=5e-5,
    n_samples=10,
    sample_delay=0.1,
    settle_time=3.0,
    max_insignificant=5,
    csv_path=None,
    eng=None,
    pgm_energy=None,
    pgm_focus=None,
):
    """Hill-climb ``motor`` to maximize ``signal``.

    Parameters
    ----------
    motor : ophyd motor-like (e.g. ``M3.Ry``)
    signal : ophyd Signal-like (e.g. ``qem08.current1.mean_value``)
    diag   : ophyd motor-like (e.g. ``M4AUdiag.trans``)
    diag_in, diag_out : float
        Diagnostic insert/retract positions.
    step : float
        motor step size.
    n_samples, sample_delay : int, float
        Per-measurement read count and inter-read delay.
    settle_time : float
        Sleep after each motor move before sampling.
    max_insignificant : int
        Number of insignificant direction-search steps before giving up.
    csv_path : str or None
        If set, append one row at completion (success or give-up).
    eng, pgm_energy, pgm_focus : float or None
        Pass-through values for the CSV row.

    Returns
    -------
    (float, float)
        ``(final_motor_position, final_signal_average)``. The signal
        average is the last ``Au1_avg`` value computed by the algorithm
        (matching the value written to ``csv_path``'s 4th column).
    """

    # final_pos and final_au are populated by _body() and consumed by the
    # CSV-write tail after finalize_wrapper completes.
    final = {"pos": None, "au": None}

    def _retract_diag():
        yield from bps.mv(diag, diag_out)

    def _body():
        # --- backlash unwind ---
        m3 = yield from bps.rd(motor)
        print("M3_Ry start (pre-backlash) = {}".format(m3))
        yield from bps.mv(motor, m3 - 2 * step)
        yield from bps.mv(motor, m3 + 2 * step)
        yield from bps.sleep(settle_time)
        m3_0 = yield from bps.rd(motor)
        print("M3_Ry_0 (after backlash unwind) = {}".format(m3_0))
        m3 = m3_0

        # --- insert diag, baseline sample ---
        yield from bps.mv(diag, diag_in)
        au0_avg, au0_std = yield from _sample(signal, n_samples, sample_delay)
        if au0_avg < 10e-12:
            print(f"No detectable current: {au0_avg:.4e} {au0_std:.4e}")
            raise ValueError(f"No detectable current: {au0_avg:.4e} {au0_std:.4e}")

        # --- first +step probe ---
        m3 = m3 + step
        au1_avg, au1_std = yield from _step_and_sample(
            motor, m3, signal, settle_time, n_samples, sample_delay
        )
        print("M3_Ry after first +step probe = {}".format((yield from bps.rd(motor))))

        # --- direction search loop ---
        direction = 0.0
        dir_found = False
        insignificant = 0
        gave_up = False

        while not dir_found:
            threshold = (au0_std + au1_std) / 2
            print(
                    "direction-search: M3_Ry={M3_Ry}  Au0_avg={Au0_avg:.4e} +/- {Au0_std:.4e}  "
                "Au1_avg={Au1_avg:.4e} +/- {Au1_std:.4e}  diff={diff:.4e}  threshold={threshold:.4e}".format(
                    M3_Ry=(yield from bps.rd(motor)),
                    Au0_avg=au0_avg,
                    Au0_std=au0_std,
                    Au1_avg=au1_avg,
                    Au1_std=au1_std,
                    diff=(au1_avg - au0_avg),
                    threshold=threshold,
                )
            )
            if abs(au1_avg - au0_avg) > threshold:
                direction = +1.0 if (au1_avg - au0_avg) > 0 else -1.0
                dir_found = True
            else:
                m3 = m3 + step
                au0_avg, au0_std = au1_avg, au1_std
                # NOTE: original sleeps BEFORE the move inside this branch
                # (line 160-161). Preserved literally.
                yield from bps.sleep(settle_time)
                yield from bps.mv(motor, m3)
                print(
                    "M3_Ry after insignificant-step move = {}".format(
                        (yield from bps.rd(motor))
                    )
                )
                au1_avg, au1_std = yield from _sample(signal, n_samples, sample_delay)
                insignificant += 1
                print(
                    "one more insignificant step during direction search, tot: ",
                    insignificant,
                )
                if insignificant == max_insignificant:
                    # FIX vs. original: genuine restore + early return.
                    yield from bps.mv(motor, m3_0)
                    print("could not adjust M3")
                    gave_up = True
                    dir_found = True

        if gave_up:
            final["pos"] = yield from bps.rd(motor)
            final["au"] = au1_avg
            return  # diag retract happens in finalize_wrapper

        print("determined direction: ", direction)

        # --- seed sample after direction is known ---
        au0_avg, au0_std = yield from _sample(signal, n_samples, sample_delay)

        # --- asymmetric extra step (lines 188-192) ---
        if direction == 1.0:
            m3 = m3 + direction * step
        else:
            m3 = m3 + 2 * direction * step
        au1_avg, au1_std = yield from _step_and_sample(
            motor, m3, signal, settle_time, n_samples, sample_delay
        )
        print(
            "M3_Ry after extra step (direction known) = {}".format(
                (yield from bps.rd(motor))
            )
        )
        print("extra step in the direction of increased signal")
        print(
            "climb-loop seed: M3_Ry={M3_Ry}  Au0_avg={Au0_avg:.4e} +/- {Au0_std:.4e}  "
            "Au1_avg={Au1_avg:.4e} +/- {Au1_std:.4e}  diff={diff:.4e}  threshold={threshold:.4e}".format(
                M3_Ry=(yield from bps.rd(motor)),
                Au0_avg=au0_avg,
                Au0_std=au0_std,
                Au1_avg=au1_avg,
                Au1_std=au1_std,
                diff=(au1_avg - au0_avg),
                threshold=(au0_std + au1_std) / 2,
            )
        )

        # --- climb loop ---
        max_found = False
        while not max_found:
            threshold = (au0_std + au1_std) / 2
            if abs(au1_avg - au0_avg) > threshold:
                print(
                    "climb-loop: M3_Ry={M3_Ry}  Au0_avg={Au0_avg:.4e} +/- {Au0_std:.4e}  "
                    "Au1_avg={Au1_avg:.4e} +/- {Au1_std:.4e}  diff={diff:.4e}  threshold={threshold:.4e}".format(
                        M3_Ry=(yield from bps.rd(motor)),
                        Au0_avg=au0_avg,
                        Au0_std=au0_std,
                        Au1_avg=au1_avg,
                        Au1_std=au1_std,
                        diff=(au1_avg - au0_avg),
                        threshold=threshold,
                    )
                )
                if (au1_avg - au0_avg) > 0:
                    print("significant, positive step, continue")
                    m3 = m3 + direction * step
                    au0_avg, au0_std = au1_avg, au1_std
                    au1_avg, au1_std = yield from _step_and_sample(
                        motor, m3, signal, settle_time, n_samples, sample_delay
                    )
                else:
                    print("significant, negative step, reached max: step back")
                    max_found = True
                    double_back = m3 - direction * 2 * step
                    m3 = m3 - direction * step
                    yield from bps.mv(motor, double_back)
                    yield from bps.mv(motor, m3)
            else:
                print("insignificant, do nothing, go out")
                max_found = True

        au0_avg, au0_std = yield from _sample(signal, n_samples, sample_delay)
        pos = yield from bps.rd(motor)
        final["pos"] = pos
        final["au"] = au0_avg
        print(
            "FINAL: M3_Ry={M3_Ry}  Au_final_avg={Au0_avg:.4e} +/- {Au0_std:.4e}  ".format(
                M3_Ry=pos,
                Au0_avg=au0_avg,
                Au0_std=au0_std,
            )
        )

    yield from bpp.finalize_wrapper(_body(), _retract_diag())

    # --- CSV log: append one row on completion (success or give-up) ---
    if csv_path is not None and final["pos"] is not None:
        with open(csv_path, mode="a") as f:
            csv.writer(f, delimiter=",").writerow(
                [
                    eng,
                    None if pgm_energy is None else float("{:.2f}".format(pgm_energy)),
                    None if pgm_focus is None else float("{:.2f}".format(pgm_focus)),
                    final["au"],
                    float("{:.5f}".format(final["pos"])),
                ]
            )

    return final["pos"], final["au"]


def _tune_core(
    detectors: Sequence[Readable],
    signal: str,
    motor: NamedMovable,
    start: float,
    stop: float,
    min_step: float,
    num: int = 10,
    step_factor: float = 3.0,
    stream: str = "m3_optimization",
    baseline_subtract: bool = True,
    backlash_distance: float = 2e-4,
):
    """Iterative centroid search for the peak of ``signal`` vs. ``motor``.

    Sweeps ``motor`` from ``start`` to ``stop`` in ``num`` points, reading
    ``signal`` at each step. After each sweep, computes the
    intensity-weighted centroid of the just-completed pass (with the
    per-pass minimum optionally subtracted) and re-centers a shrunken
    bracket on it for the next pass. Terminates when ``abs(step) <
    min_step`` or ``next_pos`` would leave the original ``[start, stop]``
    window.

    To eliminate hysteresis bias, every "first sample of a pass" is
    preceded by a backlash unwind: the motor is first moved to
    ``next_pos - backlash_distance`` and then to ``next_pos`` itself, so
    the measurement is taken in the same positive-loaded mechanical state
    as the subsequent positive-direction-step samples within the pass.
    The final move to the converged ``peak_position`` uses the same
    unwind pattern. Set ``backlash_distance=0`` to disable.

    Returns
    -------
    (peak_position, max_I, max_I_pos)
        ``peak_position`` is the final centroid the motor was moved to
        (``None`` if the search aborted on a degenerate pass).
        ``max_I`` is the highest single-read intensity observed at any
        scan point during the entire search, and ``max_I_pos`` is the
        motor position where it occurred. Both are ``None`` if no
        samples were taken.
    """
    if min_step <= 0:
        raise ValueError("min_step must be positive")
    if step_factor <= 1.0:
        raise ValueError("step_factor must be greater than 1.0")
    if backlash_distance < 0:
        raise ValueError("backlash_distance must be >= 0")
    try:
        (motor_name,) = motor.hints["fields"]
    except (AttributeError, ValueError):
        motor_name = motor.name
    low_limit = min(start, stop)
    high_limit = max(start, stop)

    next_pos = start
    step = (stop - start) / (num - 1)
    peak_position = None
    cur_I = None
    max_I = None  # highest single-read intensity observed during the search
    max_I_pos = None  # motor position where max_I occurred
    new_pass = True  # True => next sample is the first of a pass; do unwind
    sum_I = 0  # for peak centroid calculation, I(x)
    sum_xI = 0
    # Per-pass collectors used only when ``baseline_subtract=True``
    positions: list = []
    intensities: list = []
    while abs(step) >= min_step and low_limit <= next_pos <= high_limit:
        yield Msg("checkpoint")

        # --- per-pass backlash unwind ---
        # On the first sample of each pass, drop below next_pos by
        # backlash_distance and then approach next_pos from below. This
        # guarantees the first sample of the pass is in the same
        # positive-loaded mechanical state as the subsequent
        # positive-direction-step samples within the pass, which
        # otherwise would carry a hysteresis bias toward the bracket
        # center.
        if new_pass and backlash_distance > 0:
            yield from bps.mv(motor, next_pos - backlash_distance)  # type: ignore
        new_pass = False

        yield from bps.mv(motor, next_pos)  # type: ignore      # Movable
        ret = yield from bps.trigger_and_read(list(detectors) + [motor], name=stream)  # type: ignore
        cur_I = ret[signal]["value"]
        position = ret[motor_name]["value"]

        # track max intensity across the entire search
        if max_I is None or cur_I > max_I:
            max_I = float(cur_I)
            max_I_pos = float(position)

        if baseline_subtract:
            positions.append(float(position))
            intensities.append(float(cur_I))
        else:
            sum_I += cur_I
            sum_xI += position * cur_I

        next_pos += step
        in_range = min(start, stop) <= next_pos <= max(start, stop)

        if not in_range:
            if baseline_subtract:
                # Subtract the per-pass minimum so the floor of I(x) over
                # the current bracket contributes zero weight.  This
                # eliminates the bracket-center bias that a constant
                # dark-current pedestal would otherwise introduce.  Clip
                # to non-negative for numerical safety.
                I_arr = np.asarray(intensities, dtype=float)
                x_arr = np.asarray(positions, dtype=float)
                weights = np.clip(I_arr - I_arr.min(), 0.0, None)
                sum_w = float(weights.sum())
                if sum_w == 0.0:
                    # degenerate pass (perfectly flat); abandon
                    return (None, max_I, max_I_pos)
                peak_position = float((x_arr * weights).sum() / sum_w)
                positions = []  # reset for next pass
                intensities = []
            else:
                if sum_I == 0:
                    return (None, max_I, max_I_pos)
                peak_position = sum_xI / sum_I  # centroid
                sum_I, sum_xI = 0, 0  # reset for next pass
            new_scan_range = (stop - start) / step_factor
            start = np.clip(peak_position - new_scan_range / 2, low_limit, high_limit)
            stop = np.clip(peak_position + new_scan_range / 2, low_limit, high_limit)
            step = (stop - start) / (num - 1)
            next_pos = start
            new_pass = True  # arm unwind for the start of the next pass

    # --- final move to peak position, with the same unwind pattern as
    # every per-pass first sample so the resting position has the same
    # mechanical state (positive-loaded) as every measured point.
    if peak_position is not None:
        if backlash_distance > 0:
            yield from bps.mv(motor, peak_position - backlash_distance)  # type: ignore
        yield from bps.mv(motor, peak_position)  # type: ignore

    return (peak_position, max_I, max_I_pos)


def m3_adjust_centroid(
    *,
    motor=M3.Ry,
    signal=qem08.current1.mean_value,
    diag=M4AUdiag.trans,
    diag_in=-6,
    diag_out=2,
    tune_range=5e-4,
    min_step=5e-5,
    num_points=10,
    step_factor=3.0,
    n_samples=5,
    sample_delay=0.05,
    baseline_subtract=True,
    backlash_distance=2e-4,
    csv_path=None,
    eng=None,
    pgm_energy=None,
    pgm_focus=None,
):
    """Centroid-based alternative to :func:`m3_adjust`.

    Inserts the diagnostic, delegates peak-finding to the local
    :func:`_tune_core`, then takes a final ``n_samples``
    measurement at the centroid for the CSV row. Finally, it
    retracts the diagnostic.

    Parameters
    ----------
    motor : ophyd motor-like (e.g. ``M3.Ry``)
    signal : ophyd Readable (e.g. ``qem08.current1.mean_value``)
    diag   : ophyd motor-like (e.g. ``M4AUdiag.trans``)
    diag_in, diag_out : float
        Diagnostic insert/retract positions.
    tune_range : float
        Half-range of the initial centroid scan. ``_tune_core`` is
        called with ``start = m3_initial - tune_range`` and
        ``stop = m3_initial + tune_range``, where ``m3_initial`` is
        the motor position when the plan is invoked.
    min_step : float
        Smallest step size for the centroid refinement.
    num_points : int
        Points per traversal in each centroid pass.
    step_factor : float
        Range-shrink factor between successive centroid passes
        (``step_factor > 1.0``).
    n_samples, sample_delay : int, float
        After the centroid search converges, the plan takes one final
        ``n_samples``-read measurement to populate the CSV row's ``Au``
        column.
    baseline_subtract : bool, default True
        If ``True``, subtract the per-pass minimum intensity before
        computing the centroid (so the floor of ``I(x)`` over the
        bracket contributes zero weight).
    backlash_distance : float, default 2e-4
        Distance (in motor units) to back off below each target position
        before approaching it. Applied at the start of every centroid
        pass and on the final move to the peak, so every measurement and
        the final resting position are reached from below in the same
        positive-loaded mechanical state. Set to ``0`` to disable
        backlash compensation entirely.
    csv_path : str or None
        If set, append one row at completion (success or exception-free
        early exit).
    eng, pgm_energy, pgm_focus : float or None
        Pass-through values for the CSV row.

    Returns
    -------
    (float, float)
        ``(final_motor_position, final_signal_average)``
    """

    signal_field = signal.name

    final = {"pos": None, "au": None}

    def _retract_diag():
        yield from bps.mv(diag, diag_out)

    def _body():
        # --- read initial motor position ---
        m3_initial = yield from bps.rd(motor)
        print("M3_Ry initial = {}".format(m3_initial))

        # --- insert diag ---
        yield from bps.mv(diag, diag_in)

        # --- centroid search ---
        start = m3_initial - tune_range
        stop = m3_initial + tune_range
        print(
            "tune_centroid: bracket=[{}, {}]  min_step={}  num={}  "
            "baseline_subtract={}  backlash_distance={}".format(
                start, stop, min_step, num_points,
                baseline_subtract, backlash_distance,
            )
        )
        peak_pos, I_peak_scan, x_peak_scan = yield from _tune_core(
            [signal],
            signal_field,
            motor,
            start,
            stop,
            min_step,
            num=num_points,
            step_factor=step_factor,
            baseline_subtract=baseline_subtract,
            backlash_distance=backlash_distance,
        )

        # --- final sample for the CSV row ---
        au_avg, _au_std = yield from _sample(signal, n_samples, sample_delay)
        final["pos"] = yield from bps.rd(motor)
        final["au"] = au_avg
        print("final: M3_Ry={}  Au_avg={:.4e}".format(final["pos"], final["au"]))

        # --- hysteresis check: scan peak vs. final read ---
        # Compares the highest single-read intensity observed during the
        # centroid search to the n_samples-averaged intensity at the
        # parked position. A large positive delta indicates the optical
        # system did not return to the brightest sampled state and that
        # backlash_distance may need to be increased.
        if I_peak_scan is not None and I_peak_scan != 0:
            delta_abs = I_peak_scan - au_avg
            delta_pct = 100.0 * delta_abs / I_peak_scan
            print(
                "hysteresis check:\n"
                "  scan peak  : I={:.6g}  at M3_Ry={:.6f}\n"
                "  centroid   :              at M3_Ry={:.6f}\n"
                "  final read : I={:.6g}    at M3_Ry={:.6f}\n"
                "  delta      : I_peak_scan - I_final = {:+.6g}"
                "  ({:+.3f}% of peak)".format(
                    I_peak_scan, x_peak_scan, peak_pos,
                    au_avg, final["pos"], delta_abs, delta_pct,
                )
            )
        elif I_peak_scan is None:
            print("hysteresis check: no scan samples recorded; skipped.")
        else:
            print(
                "hysteresis check: I_peak_scan == 0; cannot compute "
                "fractional delta. abs delta = {:+.6g}".format(
                    I_peak_scan - au_avg
                )
            )

    yield from bpp.finalize_wrapper(_body(), _retract_diag())

    # --- CSV log: append one row on completion ---
    if csv_path is not None and final["pos"] is not None:
        with open(csv_path, mode="a") as f:
            csv.writer(f, delimiter=",").writerow(
                [
                    eng,
                    None if pgm_energy is None else float("{:.2f}".format(pgm_energy)),
                    None if pgm_focus is None else float("{:.2f}".format(pgm_focus)),
                    final["au"],
                    float("{:.5f}".format(final["pos"])),
                ]
            )

    return final["pos"], final["au"]

"""Run ordinary scans while an endless snake trajectory jogs in the background.

The trajectory is no longer embedded in the acquisition plan. It is a
*Flyable device*: an object owning a background thread that walks the
waypoint stream, plus the standard kickoff/complete/collect lifecycle so
the RunEngine starts and stops it around every run.

Consequences:

  - The beamline's 2D / 3D / XAS plans run UNMODIFIED. Attaching the
    trajectory is one line: ``sd.flyers.append(snake)``.
  - The snake continues across runs: the waypoint generator is created
    once and consumed lazily, so each run resumes where the last stopped.
  - Motor positions reached during each run are emitted into a separate
    "snake" event stream of that run -- uncorrelated by design, but
    timestamped, so correlation is available after the fact for free.
  - The snake motors MUST be disjoint from every device the scans touch.

This is the fly-scan *interface* without hardware fly-scanning: no
triggers, no external buffering hardware -- just a managed lifecycle for
asynchronous motion.
"""


def _bouncing_odometer(nums):
    """Endless N-D grid walk: axis 0 advances every step; axis j+1 advances
    one step whenever axis j bounces off an end."""
    idx = [0] * len(nums)
    dirs = [1] * len(nums)
    while True:
        yield tuple(idx)
        for j in range(len(nums)):
            nxt = idx[j] + dirs[j]
            if 0 <= nxt < nums[j]:
                idx[j] = nxt
                break
            dirs[j] = -dirs[j]  # bounce; carry the advance to the next axis


def snake_forever(fast, slows):
    """Yield waypoints ``(fast, slow0, slow1, ...)`` of an endless snake.

    fast : (lo, hi) -- swept fully on every segment, alternating direction.
    slows : [(lo, hi, num), ...] -- stepped axes, fastest-to-slowest; each
    bounces at its ends.
    """
    points = [np.linspace(lo, hi, num) for lo, hi, num in slows]
    lo, hi = fast
    fast_pos = lo
    for idx in _bouncing_odometer([num for _, _, num in slows]):
        slow_pos = tuple(p[i] for p, i in zip(points, idx))
        yield (fast_pos, *slow_pos)  # step slow axes at the turnaround
        fast_pos = hi if fast_pos == lo else lo
        yield (fast_pos, *slow_pos)  # sweep the fast axis


class TrajectoryFlyer:
    """Jog ``motors`` along ``waypoints`` on a background thread.

    kickoff(): start (or resume) walking the waypoint stream.
    complete(): stop the motors now; finishes once the walk has ended.
    pause() / resume(): stop the motors when the RunEngine pauses or
    suspends; continue the walk when it resumes.
    collect(): one event per waypoint reached or halt, into stream ``name``.
    stop(): stop the motors now and end the walk.

    The RunEngine only stops devices it moved with ``set``, never a flyer's
    motors, so this class halts them itself. ``fly_during_wrapper`` calls
    complete() before every ``close_run``, including on abort, stop, or
    plan failure. ``RE.halt()`` skips that ``close_run``; the plan running
    the flyer must call stop() itself (``fly_during_speed`` does). A
    waypoint cut short by a stop or pause is commanded again when the walk
    continues, so the trajectory has no gaps. No method blocks on the
    motors, which keeps the RunEngine event loop responsive.
    """

    parent = None

    def __init__(self, name, motors, waypoints):
        self.name = name
        self._motors = list(motors)
        self._waypoints = iter(waypoints)  # shared across runs: snake resumes
        self._pending = None  # waypoint commanded but not yet reached
        self._last = (None,) * len(self._motors)
        self._halts = 0  # bumped by every halt; marks moves cut short
        self._stop_requested = threading.Event()
        self._unpaused = threading.Event()
        self._thread = None
        self._done = None
        self._buffer = []
        self._motion_lock = threading.Lock()

    # -- Flyable interface --------------------------------------------------

    def kickoff(self):
        if self._thread is not None and self._thread.is_alive():
            raise RuntimeError(f"{self.name} is already flying")
        self._buffer = []
        self._stop_requested.clear()
        self._unpaused.set()
        self._done = StatusBase()
        self._thread = threading.Thread(
            target=self._jog, daemon=True, name=f"{self.name}-jog"
        )
        self._thread.start()
        return NullStatus()

    def complete(self):
        if self._done is None:
            raise RuntimeError(f"complete() before kickoff() on {self.name}")
        self._end_walk()
        return self._done  # finishes once the motors report done

    def describe_collect(self):
        keys = {
            m.name: {"source": f"flyer:{self.name}:{m.name}", "dtype": "number", "shape": []}
            for m in self._motors
        }
        return {self.name: keys}

    def collect(self):
        buffer, self._buffer = self._buffer, []
        yield from buffer

    def stop(self, *, success=False):
        self._end_walk(success=success)

    def pause(self):
        self._unpaused.clear()
        self._halt()

    def resume(self):
        self._unpaused.set()

    def read_configuration(self):
        return {}

    def describe_configuration(self):
        return {}

    # -- background thread ---------------------------------------------------

    def _end_walk(self, success=True):
        self._stop_requested.set()
        self._unpaused.set()  # a paused walk must wake up to exit
        self._halt(success=success)

    def _halt(self, success=True):
        """Stop the motors without waiting for them to come to rest."""
        with self._motion_lock:
            self._halts += 1
            for m in self._motors:
                m.stop(success=success)

    def _jog(self):
        try:
            while True:
                self._unpaused.wait()
                with self._motion_lock:
                    if self._stop_requested.is_set():
                        break
                    if not self._unpaused.is_set():
                        continue  # paused while waiting for the lock
                    if self._pending is None:
                        self._pending = next(self._waypoints)
                    statuses = [
                        m.set(target)
                        for m, target, prev in zip(
                            self._motors, self._pending, self._last
                        )
                        if target != prev
                    ]
                    # Positions are unknown until the move ends unhalted.
                    self._last = (None,) * len(self._motors)
                    halts = self._halts

                for st in statuses:
                    st.wait()
                now = time.time()
                self._buffer.append(
                    {
                        "time": now,
                        "data": {m.name: m.user_readback.get() for m in self._motors},
                        "timestamps": {m.name: now for m in self._motors},
                    }
                )
                if self._halts == halts:
                    self._last, self._pending = self._pending, None
        except Exception as exc:
            self._done.set_exception(exc)
        else:
            self._done.set_finished()

# ---------------------------------------------------------------------------
# Implementation of flying with speed adjustment to motors
# ---------------------------------------------------------------------------

def fly_during_speed(plan, trajectory, motor_speeds):
    """
    Fly during a plan while temporarily adjusting motor speeds.

    The motors stop as soon as ``plan`` finishes, fails, is aborted, or is
    halted, and stay stopped while the RunEngine is paused or suspended.

    Parameters
    ----------
    plan : generator
        The plan to execute while flying. Example: RE.count(det)
    trajectory : tuple
        A tuple containing the motors and their respective ranges.
        The first range corresponds to the fast axis, followed by slow axes.
    motor_speeds : dict
        A mapping of motors to their temporary speed settings.

    Yields
    ------
    dict
        The result of the plan execution.
    """
    motors, ranges = trajectory
    fast, *slows = ranges
    slows = [(lo, hi, int((hi - lo) / step)) for lo, hi, step in slows]
    if len(motors) != len(ranges):
        raise ValueError(
            "trajectory must provide one range for each motor "
            "(fast range first, then slow-axis ranges)"
        )

    flyer = TrajectoryFlyer(
        "trajectory",
        motors,
        snake_forever(fast, slows),
    )

    # motor_speeds maps each motor to its temporary speed setting
    original_speeds = {}
    for motor in motor_speeds:
        signal = motor.velocity
        reading = yield from bps.read(signal)
        original_speeds[motor] = reading[signal.name]["value"]

    def run():
        set_args = [
            item
            for motor, speed in motor_speeds.items()
            for item in (motor.velocity, speed)
        ]
        yield from bps.mv(*set_args)
        try:
            yield from bpp.fly_during_wrapper(plan, [flyer])
        except GeneratorExit:
            # RE.halt() closes the plan without the close_run that triggers
            # complete(), and the RunEngine never stops a flyer itself.
            # Nothing may be yielded here, so stop the motors directly.
            flyer.stop()
            raise

    def restore():
        restore_args = [
            item
            for motor, speed in original_speeds.items()
            for item in (motor.velocity, speed)
        ]
        yield from bps.mv(*restore_args)

    yield from bpp.finalize_wrapper(run(), restore())
