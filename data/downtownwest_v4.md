# DowntownWest V4 flight tasks

[CityEnviron V1 tasks](cityenviron_v1.md) · [Simulator setup](../README.md#fly-in-downtownwest)

Use the [DowntownWest launcher](../scripts/run_downtownwest.bat). Before each run, set Player Start to the location and yaw below, set roll and pitch to zero, then press Play. Locations use Unreal Engine world coordinates in centimeters. Yaw is in degrees.

## Starting locations

- A=(-22500,-4000,138)
- B=(-23000,-2000,138)
- C=(-15400,-400,138)
- D=(-14000,0,138)
- E=(-10500,2500,138)
- F=(-7500,8000,138)
- G=(-2400,-100,138)
- H=(1500,-6500,138)
- I=(11000,-5500,138)
- J=(5500,8000,138)

## Task definitions

Directions refer to the heading at takeoff. Count objects of the requested category by increasing horizontal distance from the start, within 15 degrees of the specified direction on each side. Streetlights and overhead traffic signals are separate categories, as are table umbrellas and cart umbrellas.

The model receives the flight instruction. The evaluator uses actor IDs and stopping radii after the flight. **N** means nearby (10 m), and **C** means close (5 m). Record target identity, horizontal endpoint error and collisions separately before calculating joint success.

## Comparisons

- **A and B** — Check the first choice and whether both instructions from a shared viewpoint select the intended object. Record whether the target was in the candidate list to distinguish detection errors from ranking errors.
- **B and C** — Compare ranking alone with a later review of multiple candidates.
- **C and D-0** — For second-object tasks 06, 10, 12 and 16, distinguish corrected choices, incorrect switches, skipped reviews and unverified identities.
- **D-0 and D** — Foreground depth, stopping margin and approach angle selection change together. Compare approach angle, horizontal error and collisions. Tasks 03/04, 13/14 and 19/20 vary only the stopping radius.
- **D and D+** — Both use the same first-frame depth policy. During review, D+ checks a 5 by 5 neighborhood around the body hint and can retain a depth-supported target in the near blind zone. Evaluate the two changes together with the same acceptance criteria. Keep the exploratory D+ records separate.

## Scope

This single-map diagnostic set uses static views from the start poses. The initial visibility check used 640 by 360 RGB images, planar depth and projected Unreal bounding boxes. A depth sample inside a box is evidence of visibility only. Ground-truth centers and static depth were used to screen candidate routes. Identification and traversability require flight tests.

## A · West intersection

Player Start (-22500,-4000,138) cm, yaw 120 degrees. The lights appear on opposite sides of the image. Check whether the drone switches to the nearer light when it comes within 40 m of the farther one.

|ID|Start|Yaw|Instruction|Evaluation actor|Initial distance (m)|Type|
|---|---|---:|---|---|---:|---|
|01|A|120|Fly to the first streetlight straight ahead, counting from the takeoff point, and stop nearby.|lightpost_light_post_a43|36.93|N|
|02|A|120|Fly to the second streetlight straight ahead, counting from the takeoff point, and stop nearby.|lightpost_light_post_a44|51.86|N|

## B · Western street corner

Player Start (-23000,-2000,138) cm, yaw -60 degrees. Both tasks use the same bench. The tighter radius brings the drone closer to a tree planter. Compare collisions and horizontal error.

|ID|Start|Yaw|Instruction|Evaluation actor|Initial distance (m)|Type|
|---|---|---:|---|---|---:|---|
|03|B|-60|Fly to the first wooden bench to your right, counting from the takeoff point, and stop nearby.|bench_wood_a11|24.55|N|
|04|B|-60|Fly to the first wooden bench to your right, counting from the takeoff point, and stop within 5 m horizontally.|bench_wood_a11|24.55|C|

## C · Shopping street

Player Start (-15400,-400,138) cm, yaw -170 degrees. The farther bin is closer to the image center. Record whether it appears in the candidate list.

|ID|Start|Yaw|Instruction|Evaluation actor|Initial distance (m)|Type|
|---|---|---:|---|---|---:|---|
|05|C|-170|Fly to the first recycling bin straight ahead, counting from the takeoff point, and stop nearby.|prop_recycle_bin7|12.57|N|
|06|C|-170|Fly to the second recycling bin straight ahead, counting from the takeoff point, and stop nearby.|prop_recycle_bin5|31.69|N|

## D · Food stalls

Player Start (-14000,0,138) cm, yaw 0 degrees. The nearer cart is off center. Check whether changing the ordinal changes the selected cart and whether the endpoint falls inside the 5 m radius.

|ID|Start|Yaw|Instruction|Evaluation actor|Initial distance (m)|Type|
|---|---|---:|---|---|---:|---|
|07|D|0|Fly to the first food cart directly behind you, counting from the takeoff point, and stop within 5 m horizontally.|food_cart5|17.8|C|
|08|D|0|Fly to the second food cart directly behind you, counting from the takeoff point, and stop within 5 m horizontally.|food_cart6|35.31|C|

## E · Crossroads

Player Start (-10500,2500,138) cm, yaw -60 degrees. A third light stands beyond the second. Check for a switch to the third during review.

|ID|Start|Yaw|Instruction|Evaluation actor|Initial distance (m)|Type|
|---|---|---:|---|---|---:|---|
|09|E|-60|Fly to the first streetlight to your left, counting from the takeoff point, and stop nearby.|lightpost_light_post_a28|29.34|N|
|10|E|-60|Fly to the second streetlight to your left, counting from the takeoff point, and stop nearby.|lightpost_light_post_b5|46.06|N|

## F · North straightaway

Player Start (-7500,8000,138) cm, yaw -170 degrees. Count the signal assemblies along the road. Exclude ordinary streetlights.

|ID|Start|Yaw|Instruction|Evaluation actor|Initial distance (m)|Type|
|---|---|---:|---|---|---:|---|
|11|F|-170|Fly to the first traffic signal on a horizontal arm straight ahead, counting from the takeoff point, and stop nearby.|light_streetlight_complete14|28.52|N|
|12|F|-170|Fly to the second traffic signal on a horizontal arm straight ahead, counting from the takeoff point, and stop nearby.|light_streetlight_complete13|47.84|N|

## G · Outdoor seating

Player Start (-2400,-100,138) cm, yaw -170 degrees. A tree partly hides the umbrella and intersects the direct approach. Compare the final approach points, paths and collisions for D-0 and D.

|ID|Start|Yaw|Instruction|Evaluation actor|Initial distance (m)|Type|
|---|---|---:|---|---|---:|---|
|13|G|-170|Fly to the first outdoor table umbrella to your right, counting from the takeoff point, and stop nearby.|prop_table_umbrella_a5|13.37|N|
|14|G|-170|Fly to the first outdoor table umbrella to your right, counting from the takeoff point, and stop within 5 m horizontally.|prop_table_umbrella_a5|13.37|C|

## H · Southwest park entrance

Player Start (1500,-6500,138) cm, yaw 40 degrees. Several benches sit among trees and lawns. Distinguish a missed detection, a later identity switch and a blocked path.

|ID|Start|Yaw|Instruction|Evaluation actor|Initial distance (m)|Type|
|---|---|---:|---|---|---:|---|
|15|H|40|Fly to the first wooden bench straight ahead, counting from the takeoff point, and stop nearby.|bench_wood_b11|26.73|N|
|16|H|40|Fly to the second wooden bench straight ahead, counting from the takeoff point, and stop nearby.|bench_wood_a6|41.66|N|

## I · Southeast park entrance

Player Start (11000,-5500,138) cm, yaw -120 degrees. Both benches use a 5 m radius. Check whether the more central second bench distracts the controller from the nearer one.

|ID|Start|Yaw|Instruction|Evaluation actor|Initial distance (m)|Type|
|---|---|---:|---|---|---:|---|
|17|I|-120|Fly to the first wooden bench to your left, counting from the takeoff point, and stop within 5 m horizontally.|bench_wood_b10|21.91|C|
|18|I|-120|Fly to the second wooden bench to your left, counting from the takeoff point, and stop within 5 m horizontally.|bench_wood_a5|39.67|C|

## J · Northeast perimeter road

Player Start (5500,8000,138) cm, yaw 170 degrees. Compare two stopping radii for the same distant signal on an open stretch of road.

|ID|Start|Yaw|Instruction|Evaluation actor|Initial distance (m)|Type|
|---|---|---:|---|---|---:|---|
|19|J|170|Fly to the first traffic signal on a horizontal arm directly behind you, counting from the takeoff point, and stop nearby.|light_streetlight_complete12|54.25|N|
|20|J|170|Fly to the first traffic signal on a horizontal arm directly behind you, counting from the takeoff point, and stop within 5 m horizontally.|light_streetlight_complete12|54.25|C|
