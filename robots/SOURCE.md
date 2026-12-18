# Robot Model Source & Attribution

- **Robot**: Leju Kuavo 4 Pro (`biped_s45`) Humanoid Robot
- **Official Source**: [LejuRobotics/kuavo-ros-opensource](https://github.com/LejuRobotics/kuavo-ros-opensource) (`src/kuavo_assets/models/biped_s45/`)
- **Locomotion Reference**: [Roboparty/I-BFM-Code](https://github.com/Roboparty/I-BFM-Code) (Interaction Behavioral Foundation Model: Forward-Backward Representation + `sphere_log_map` Residual Actor + Zero-Shot Reward Inference)
- **Official Ecosystem Docs**: https://www.kdc.docs.lejurobot.com/leju_ecosystem/
- **Local Directory**:
  - `robots/biped_s45/xml/`, `robots/biped_s45/meshes/`, and `robots/biped_s45/urdf/biped_s45.urdf`: Official XML, URDF, and 54 STL mesh files downloaded from `LejuRobotics/kuavo-ros-opensource`.
  - `robots/biped_s45/urdf/biped_s45_ibfm.urdf`: IsaacGym GPU RL training URDF keeping all official link inertias, meshes, joint axes, limits, and effort ratings while normalizing left/right foot soles (`0.19 x 0.10 x 0.016 m`).
  - `robots/kuavo_s45_free.xml`: Project A free-floating `<freejoint name="root_freejoint" />` MJCF model (zero artificial planar base actuators) adding:
    1. True 6-DOF floating base actuated purely through 12 torque-controlled leg joints driven by the 50 Hz Kuavo I-BFM RL locomotion policy (`contype=2, conaffinity=1` flat foot soles matching `biped_s45_ibfm.urdf`).
    2. Head RGB-D camera (`head_camera`) mounted at the official `camera.STL` location on `zhead_2_link`, plus an auxiliary chest camera (`chest_camera`).
    3. Shoulder visual localization beacons (`loc_beacon_left`, `loc_beacon_right`) for pure RGB-D global tracking and high-friction rubber palm pads (`l_palm_pad`, `r_palm_pad`) on `zarm_l7_link` and `zarm_r7_link`.
