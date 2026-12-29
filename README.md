# GEM e2: Autonomous Driving & Perception

A ROS 2 autonomy stack for a low-speed GEM e2 electric vehicle. The vehicle follows marked lanes through straights and tight curves, comes to a full stop at stop signs, yields to pedestrians, and resumes driving once the path is clear.

## My contribution

I owned the project codebase and integrated the full perception-to-control pipeline, including camera calibration and lane tracking, YOLOv8n detection and range estimation, map-assisted guidance, steering and speed control, and the stop/yield state machine. I validated the pipeline with ROS bag replay, Gazebo simulation, and closed-course GEM e2 testing.

## How it works

| Component | Implementation |
| --- | --- |
| Lane perception | Calibrated camera projection and OpenCV lane extraction feed a circular-arc tracker that estimates the lane centerline. GNSS/INS-based map guidance can assist on sharp turns and through gaps in the markings. |
| Object perception | YOLOv8n detects stop signs and pedestrians. Image geometry, size checks, and depth when available help estimate each object's position relative to the vehicle. |
| Driving behavior | A state machine handles stop-sign holds, pedestrian crossing occupancy, and when to resume driving. |
| Vehicle control | Pure Pursuit tracks the centerline, a PID loop regulates speed, and ROS 2 integrates the controller with PACMod drive-by-wire. |

Closed-course testing demonstrated lane following on straight and curved sections, an automatic stop and restart at a stop sign, and pedestrian yielding. The evaluation also included a two-lap, 375 m Gazebo run and regression scenarios for lane loss, stale inputs, and intermittently missed detections.

## Repository layout

- [`GEM_demo_2026-12-08/code/`](GEM_demo_2026-12-08/code) contains the autonomy node, perception and control modules, calibration, and map data.
- [`simulation/`](GEM_demo_2026-12-08/code/simulation) contains course and Gazebo simulation tools.
- [`test_tools/`](GEM_demo_2026-12-08/code/test_tools) contains regression tests, bag replay harnesses, and simulated PACMod inputs.
- [`basic_launch/`](basic_launch), [`vehicle_drivers/`](vehicle_drivers), and [`hardware_drivers/`](hardware_drivers) contain ROS 2 launch files, platform packages, and upstream integrations. Bundled drivers retain their own license notices.

## Offline replay

With Python, NumPy, OpenCV, and a ROS 2 camera recording in SQLite (`.db3`) format, run the lane tracker and write a steering trace:

```bash
python -m pip install numpy opencv-python
cd GEM_demo_2026-12-08/code
python run_on_bag.py --bag /path/to/rosbag --out replay-output --no-video
```

For object inference, install `ultralytics` and place the [`yolov8n.pt` checkpoint](https://docs.ultralytics.com/models/yolov8/) in the `code/` directory. Vehicle and Gazebo runs use additional ROS 2 packages and platform assets. See the [vehicle launch packages](basic_launch/launch) and [hardware integration notes](basic_launch/docs) for the platform setup.
