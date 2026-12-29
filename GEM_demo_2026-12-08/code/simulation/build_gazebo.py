"""Export the measured course and the course GEM e2 model to Gazebo Harmonic."""

import argparse
import json
import math
from pathlib import Path
from xml.etree import ElementTree as ET

import numpy as np

ROOT = Path(__file__).resolve().parents[2]
ASSET_ROOT = ROOT if (ROOT / "reference").is_dir() else ROOT.parent
MESHES = ASSET_ROOT / "reference/gem_ws/src/vehicle_drivers/gem_description/meshes/e2"


def element(parent, tag, value=None, **attributes):
    node = ET.SubElement(parent, tag, attributes)
    if value is not None:
        node.text = str(value)
    return node


def pose(parent, position, angles=(0, 0, 0)):
    element(parent, "pose", " ".join(f"{value:.8g}" for value in (*position, *angles)))


def plugin(parent, name, filename):
    return element(parent, "plugin", name=f"gz::sim::systems::{name}", filename=f"gz-sim-{filename}-system")


def inertia(link, mass, diagonal, center=(0, 0, 0)):
    inertial = element(link, "inertial")
    pose(inertial, center)
    element(inertial, "mass", mass)
    tensor = element(inertial, "inertia")
    for axis, value in zip(("ixx", "iyy", "izz"), diagonal):
        element(tensor, axis, value)


def material(visual, color):
    mat = element(visual, "material")
    element(mat, "ambient", color)
    element(mat, "diffuse", color)
    return mat


def mesh(visual, path):
    geometry = element(element(visual, "geometry"), "mesh")
    element(geometry, "uri", path.resolve().as_uri())


def box(link, name, position, size, collision=False):
    shape = element(link, "collision" if collision else "visual", name=name)
    pose(shape, position)
    element(element(element(shape, "geometry"), "box"), "size", " ".join(map(str, size)))
    return shape


def joint(model, name, parent, child, axis, limits=None):
    j = element(model, "joint", name=name, type="revolute")
    element(j, "parent", parent)
    element(j, "child", child)
    a = element(j, "axis")
    element(a, "xyz", axis)
    if limits is not None:
        limit = element(a, "limit")
        element(limit, "lower", limits[0])
        element(limit, "upper", limits[1])
        element(limit, "effort", 1e6)
    return j


def add_ground(world, metadata, output, texture):
    x0, y1 = metadata["origin_enu_m"]
    size = metadata["image_size"]
    width, height = (v * metadata["map_resolution_m"] for v in size)
    x1, y0 = x0 + width, y1 - height
    road = output / "course_surface.obj"
    # Explicit UV coordinates put the north edge of the photo at world +y.
    road.write_text(
        f"v {x0} {y0} 0\nv {x1} {y0} 0\nv {x1} {y1} 0\nv {x0} {y1} 0\n"
        "vt 0 0\nvt 1 0\nvt 1 1\nvt 0 1\nvn 0 0 1\nf 1/1/1 2/2/1 3/3/1\nf 1/1/1 3/3/1 4/4/1\n",
        encoding="utf-8",
    )
    ground = element(world, "model", name="measured_course")
    element(ground, "static", "true")
    link = element(ground, "link", name="ground")
    box(link, "pavement_collision", ((x0+x1)/2, (y0+y1)/2, -.10), (width, height, .20), collision=True)
    appearance = element(link, "visual", name="road_texture")
    mesh(appearance, road)
    appearance_material = material(appearance, "1 1 1 1")
    pbr = element(element(appearance_material, "pbr"), "metal")
    element(pbr, "albedo_map", texture.resolve().as_uri())
    element(pbr, "metalness", 0)
    element(pbr, "roughness", 1)


def add_camera(chassis, settings, rate):
    sensor = element(chassis, "sensor", name="zed_left", type="camera")
    angles = tuple(math.radians(settings[name]) for name in ("roll_deg", "pitch_deg", "yaw_deg"))
    pose(sensor, (settings["cam_x"], settings["cam_y"], settings["cam_height"]), angles)
    element(sensor, "topic", "/gem_sim/image_rect_color")
    element(sensor, "update_rate", rate)
    element(sensor, "always_on", "true")
    camera = element(sensor, "camera")
    element(camera, "camera_info_topic", "/gem_sim/camera_info")
    element(camera, "horizontal_fov", 2 * math.atan2(settings["width"], 2 * settings["fx"]))
    image = element(camera, "image")
    element(image, "width", settings["width"])
    element(image, "height", settings["height"])
    element(image, "format", "R8G8B8")
    clip = element(camera, "clip")
    element(clip, "near", .10)
    element(clip, "far", 120)
    intrinsics = element(element(camera, "lens"), "intrinsics")
    for field in ("fx", "fy", "cx", "cy"):
        element(intrinsics, field, settings[field])
    element(intrinsics, "s", 0)


def add_vehicle(world, vehicle, camera, start, heading, rate):
    wheelbase = vehicle["wheelbase"]
    # Tire geometry and inertias are from gem_description's e2 model.
    radius, axle_track = .295, 1.2
    gem = element(world, "model", name="gem_e2")
    pose(gem, (*start, .025), (0, 0, heading))
    body = element(gem, "link", name="rear_axle_frame")
    chassis_x = -vehicle["rear_axle_x_in_base_link"]
    inertia(body, 686, (325, 597, 465), (chassis_x, 0, .446))
    visual = element(body, "visual", name="gem_e2_chassis")
    pose(visual, (chassis_x, 0, .446))
    mesh(visual, MESHES / "base_link.STL")
    material(visual, "0.55 0.6 0.64 1")
    # Nominal stock body envelope, with a flat underbody collision.
    box(body, "chassis", (chassis_x, 0, 1.14), (2.62, 1.41, 1.44), collision=True)
    add_camera(body, camera, rate)

    for side, y in (("left", axle_track/2), ("right", -axle_track/2)):
        hinge = element(gem, "link", name=f"{side}_kingpin")
        pose(hinge, (wheelbase, y, radius))
        inertia(hinge, 1, (.004, .004, .004))
        joint(gem, f"{side}_steer", "rear_axle_frame", f"{side}_kingpin", "0 0 1", (-.8, .8))
        for axle, x, parent in (("front", wheelbase, f"{side}_kingpin"), ("rear", 0., "rear_axle_frame")):
            name = f"{axle}_{side}_wheel"
            wheel = element(gem, "link", name=name)
            pose(wheel, (x, y, radius))
            inertia(wheel, 11, (.38291, .38291, .38291))
            visual = element(wheel, "visual", name="tire")
            mesh(visual, MESHES / f"{name}_link.STL")
            material(visual, ".08 .08 .08 1")
            # A cylinder leaves the tires flat across their contact patch.
            collision = element(wheel, "collision", name="tire_contact")
            pose(collision, (0, 0, 0), (math.pi/2, 0, 0))
            shape = element(element(collision, "geometry"), "cylinder")
            element(shape, "radius", radius)
            element(shape, "length", .155)
            friction = element(element(element(collision, "surface"), "friction"), "ode")
            element(friction, "mu", .85)
            element(friction, "mu2", .85)
            joint(gem, f"{name}_spin", parent, name, "0 1 0")

    drive = plugin(gem, "AckermannSteering", "ackermann-steering")
    for name, value in {
        "left_joint": "rear_left_wheel_spin", "right_joint": "rear_right_wheel_spin",
        "left_steering_joint": "left_steer", "right_steering_joint": "right_steer",
        "wheel_base": wheelbase, "wheel_separation": axle_track, "kingpin_width": axle_track,
        "wheel_radius": radius, "steering_limit": .61, "steer_p_gain": 4,
        "max_velocity": 2.6, "min_velocity": -2.6, "min_acceleration": -1.8,
        "max_acceleration": .9, "topic": "/gem_sim/cmd_vel", "odom_topic": "/gem_sim/wheel_odom",
    }.items():
        element(drive, name, value)
    truth = plugin(gem, "OdometryPublisher", "odometry-publisher")
    element(truth, "odom_topic", "/gem_sim/pose")
    element(truth, "odom_publish_frequency", 30)
    element(truth, "dimensions", 3)


def main():
    parser = argparse.ArgumentParser(description=__doc__)
    parser.add_argument("--track", type=Path, default=ASSET_ROOT / "results/simulation")
    parser.add_argument("--out", type=Path, default=ROOT / "results/gazebo")
    parser.add_argument("--surface", choices=("photo", "ideal"), default="photo")
    parser.add_argument("--start-m", type=float, default=0)
    parser.add_argument("--offset", type=float, default=.15)
    parser.add_argument("--camera-rate", type=float, default=15)
    args = parser.parse_args()
    if not all(math.isfinite(v) for v in (args.start_m, args.offset, args.camera_rate)) or args.camera_rate <= 0:
        parser.error("start, offset and camera rate must be finite, with a positive camera rate")
    metadata = json.loads((args.track / "track_metadata.json").read_text())
    calibration = json.loads((ROOT / "code/calibration.json").read_text())
    texture = args.track / f"track_{args.surface}.png"
    if not texture.is_file() or not MESHES.is_dir():
        parser.error("course texture or reference GEM meshes are missing")
    with np.load(args.track / "track_geometry.npz") as geometry:
        route, station = geometry["route"], geometry["station"]
    i = int(np.searchsorted(station[:-1], args.start_m % station[-1])) % len(route)
    heading = math.atan2(*(route[(i+1) % len(route)] - route[i-1])[::-1])
    start = route[i] + args.offset * np.array([-math.sin(heading), math.cos(heading)])
    args.out.mkdir(parents=True, exist_ok=True)

    sdf = ET.Element("sdf", version="1.10")
    world = element(sdf, "world", name="gem_course")
    element(world, "gravity", "0 0 -9.81")
    physics = element(world, "physics", name="physics", type="ignored")
    element(physics, "max_step_size", .002)
    element(physics, "real_time_factor", 1)
    plugin(world, "Physics", "physics")
    plugin(world, "SceneBroadcaster", "scene-broadcaster")
    plugin(world, "UserCommands", "user-commands")
    sensors = plugin(world, "Sensors", "sensors")
    element(sensors, "render_engine", "ogre2")
    scene = element(world, "scene")
    element(scene, "ambient", ".9 .9 .9 1")
    element(scene, "background", ".55 .65 .72 1")
    light = element(world, "light", name="daylight", type="directional")
    element(light, "direction", "-0.4 0.2 -0.9")
    element(light, "diffuse", ".6 .6 .6 1")
    element(light, "cast_shadows", "false")
    add_ground(world, metadata, args.out, texture)
    add_vehicle(world, calibration["vehicle"], calibration["camera"], start, heading, args.camera_rate)
    ET.indent(sdf)
    path = args.out / "course.sdf"
    ET.ElementTree(sdf).write(path, encoding="utf-8", xml_declaration=True)
    print(path, flush=True)


if __name__ == "__main__":
    main()
