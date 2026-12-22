# Autonomous Warehouse Robot with Adaptive Collision Avoidance

A 2D differential-drive warehouse robot simulation in Python 3.11+ with modular autonomy (`sim`, `sensors`, `estimation`, `planning`, `control`, `safety`, `tasks`, `ui`) designed so hardware drivers can replace simulated sensors and motors via abstract interfaces.

## Architecture

- `warehouse_robot/interfaces/` — Abstract `MotorDriver` and `SensorSuite` interfaces.
- `warehouse_robot/sim/` — 2D YAML grid world, differential-drive kinematics, moving/unmapped obstacles, first-order motor lag & mismatch.
- `warehouse_robot/sensors/` — Simulated 2D lidar, ultrasonic array, wheel encoders, IMU, and floor-marker detector with configurable noise & dropouts.
- `warehouse_robot/estimation/` — Odometry + IMU fusion with floor-marker drift correction.
- `warehouse_robot/planning/` — A* global planner with obstacle inflation & dynamic replanning + DWA local collision avoidance.
- `warehouse_robot/control/` — `(v, ω)` to `(ω_L, ω_R)` kinematics and per-wheel PID with anti-windup.
- `warehouse_robot/safety/` — Adaptive stopping distance (`v·latency + v²/(2·max_decel) + margin`), sensor-health watchdog, and E-stop override.
- `warehouse_robot/tasks/` — State machine (`IDLE`, `TO_PICKUP`, `LOADING`, `TO_DROP`, `AVOIDING`, `RECOVERY`, `CHARGING`, `E_STOP`) and battery model.
- `warehouse_robot/ui/` — Pygame visualizer with click-to-add obstacle, pause (`Space`), reset (`R`), and E-stop (`E`).
- `warehouse_robot/scenarios/` — Headless 100-trial seeded benchmark runner.

## Usage

```bash
# Interactive Pygame UI
python main.py

# Headless 100-trial benchmark across all 5 scenarios
python main.py --headless --trials 100

# Run full test suite
pytest -v
```
