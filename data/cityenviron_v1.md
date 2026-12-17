# CityEnviron V1 flight tasks

[DowntownWest V4 tasks](downtownwest_v4.md) · [Simulator setup](../README.md#fly-in-cityenviron)

Start the [CityEnviron scene](../scripts/open_cityenviron.bat) and wait for the map to load. Run the [experiment launcher](../scripts/run_cityenviron.bat), select method `A` or `D`, enter a task ID and confirm with `y`. The runner reads this table and sets the start pose automatically.

Each pair uses the same start and yaw. Coordinates are in AirSim meters, ordered north, east, down (NED). Yaw is in degrees. Directions refer to the heading at takeoff.

## First and second objects

Count objects by horizontal distance from the takeoff point. IDs 01 and 05 use the same instruction at different start positions. Select by ID to load the intended pose.

| ID | Start | Yaw | Instruction | Start NED (m) |
| --- | --- | ---: | --- | --- |
| 01 | A | -110 | Fly to the first streetlight straight ahead, counting from the takeoff point, and stop nearby. | [180, -695, 1.8] |
| 02 | A | -110 | Fly to the second streetlight straight ahead, counting from the takeoff point, and stop nearby. | [180, -695, 1.8] |
| 03 | B | -160 | Fly to the first tree straight ahead, counting from the takeoff point, and stop nearby. | [295, -660, 1.79] |
| 04 | B | -160 | Fly to the second tree straight ahead, counting from the takeoff point, and stop nearby. | [295, -660, 1.79] |
| 05 | C | -170 | Fly to the first streetlight straight ahead, counting from the takeoff point, and stop nearby. | [0, -255, 1.8] |
| 06 | C | -170 | Fly to the second streetlight straight ahead, counting from the takeoff point, and stop nearby. | [0, -255, 1.8] |

## Stopping distance

Each pair uses one target. The first instruction asks the drone to stop nearby (10 m). The second specifies a horizontal distance of 5 m.

| ID | Start | Yaw | Instruction | Start NED (m) |
| --- | --- | ---: | --- | --- |
| 07 | D | 10 | Fly to the nearest bench straight ahead relative to the takeoff heading and stop nearby. | [30, -80, 1.78] |
| 08 | D | 10 | Fly to the nearest bench straight ahead relative to the takeoff heading and stop within 5 m horizontally. | [30, -80, 1.78] |
| 09 | E | -20 | Fly to the nearest fountain straight ahead relative to the takeoff heading and stop nearby. | [-25, -175, 1.49] |
| 10 | E | -20 | Fly to the nearest fountain straight ahead relative to the takeoff heading and stop within 5 m horizontally. | [-25, -175, 1.49] |
| 11 | F | -20 | Fly to the nearest bus shelter straight ahead relative to the takeoff heading and stop nearby. | [-35, 17, 1.9] |
| 12 | F | -20 | Fly to the nearest bus shelter straight ahead relative to the takeoff heading and stop within 5 m horizontally. | [-35, 17, 1.9] |

## Evaluation

The controller receives the task instruction. The evaluator reads [target annotations](../configs/cityenviron_truth.json) after the flight. See the [scoring rules](../README.md#evaluation) for target identity, horizontal error and collisions.
