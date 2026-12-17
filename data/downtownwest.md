# DowntownWest tasks

[CityEnviron tasks](cityenviron.md) · [Simulator setup](../README.md#fly-in-downtownwest)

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

**N** means nearby (10 m). **C** means close (5 m). Actor IDs are used only for [evaluation](../README.md#evaluation).

## A · West intersection

Player Start (-22500,-4000,138) cm, yaw 120 degrees.

|ID|Start|Yaw|Instruction|Evaluation actor|Initial distance (m)|Type|
|---|---|---:|---|---|---:|---|
|01|A|120|Fly to the first streetlight straight ahead, counting from the takeoff point, and stop nearby.|lightpost_light_post_a43|36.93|N|
|02|A|120|Fly to the second streetlight straight ahead, counting from the takeoff point, and stop nearby.|lightpost_light_post_a44|51.86|N|

## B · Western street corner

Player Start (-23000,-2000,138) cm, yaw -60 degrees.

|ID|Start|Yaw|Instruction|Evaluation actor|Initial distance (m)|Type|
|---|---|---:|---|---|---:|---|
|03|B|-60|Fly to the first wooden bench to your right, counting from the takeoff point, and stop nearby.|bench_wood_a11|24.55|N|
|04|B|-60|Fly to the first wooden bench to your right, counting from the takeoff point, and stop within 5 m horizontally.|bench_wood_a11|24.55|C|

## C · Shopping street

Player Start (-15400,-400,138) cm, yaw -170 degrees.

|ID|Start|Yaw|Instruction|Evaluation actor|Initial distance (m)|Type|
|---|---|---:|---|---|---:|---|
|05|C|-170|Fly to the first recycling bin straight ahead, counting from the takeoff point, and stop nearby.|prop_recycle_bin7|12.57|N|
|06|C|-170|Fly to the second recycling bin straight ahead, counting from the takeoff point, and stop nearby.|prop_recycle_bin5|31.69|N|

## D · Food stalls

Player Start (-14000,0,138) cm, yaw 0 degrees.

|ID|Start|Yaw|Instruction|Evaluation actor|Initial distance (m)|Type|
|---|---|---:|---|---|---:|---|
|07|D|0|Fly to the first food cart directly behind you, counting from the takeoff point, and stop within 5 m horizontally.|food_cart5|17.8|C|
|08|D|0|Fly to the second food cart directly behind you, counting from the takeoff point, and stop within 5 m horizontally.|food_cart6|35.31|C|

## E · Crossroads

Player Start (-10500,2500,138) cm, yaw -60 degrees.

|ID|Start|Yaw|Instruction|Evaluation actor|Initial distance (m)|Type|
|---|---|---:|---|---|---:|---|
|09|E|-60|Fly to the first streetlight to your left, counting from the takeoff point, and stop nearby.|lightpost_light_post_a28|29.34|N|
|10|E|-60|Fly to the second streetlight to your left, counting from the takeoff point, and stop nearby.|lightpost_light_post_b5|46.06|N|

## F · North straightaway

Player Start (-7500,8000,138) cm, yaw -170 degrees.

|ID|Start|Yaw|Instruction|Evaluation actor|Initial distance (m)|Type|
|---|---|---:|---|---|---:|---|
|11|F|-170|Fly to the first traffic signal on a horizontal arm straight ahead, counting from the takeoff point, and stop nearby.|light_streetlight_complete14|28.52|N|
|12|F|-170|Fly to the second traffic signal on a horizontal arm straight ahead, counting from the takeoff point, and stop nearby.|light_streetlight_complete13|47.84|N|

## G · Outdoor seating

Player Start (-2400,-100,138) cm, yaw -170 degrees.

|ID|Start|Yaw|Instruction|Evaluation actor|Initial distance (m)|Type|
|---|---|---:|---|---|---:|---|
|13|G|-170|Fly to the first outdoor table umbrella to your right, counting from the takeoff point, and stop nearby.|prop_table_umbrella_a5|13.37|N|
|14|G|-170|Fly to the first outdoor table umbrella to your right, counting from the takeoff point, and stop within 5 m horizontally.|prop_table_umbrella_a5|13.37|C|

## H · Southwest park entrance

Player Start (1500,-6500,138) cm, yaw 40 degrees.

|ID|Start|Yaw|Instruction|Evaluation actor|Initial distance (m)|Type|
|---|---|---:|---|---|---:|---|
|15|H|40|Fly to the first wooden bench straight ahead, counting from the takeoff point, and stop nearby.|bench_wood_b11|26.73|N|
|16|H|40|Fly to the second wooden bench straight ahead, counting from the takeoff point, and stop nearby.|bench_wood_a6|41.66|N|

## I · Southeast park entrance

Player Start (11000,-5500,138) cm, yaw -120 degrees.

|ID|Start|Yaw|Instruction|Evaluation actor|Initial distance (m)|Type|
|---|---|---:|---|---|---:|---|
|17|I|-120|Fly to the first wooden bench to your left, counting from the takeoff point, and stop within 5 m horizontally.|bench_wood_b10|21.91|C|
|18|I|-120|Fly to the second wooden bench to your left, counting from the takeoff point, and stop within 5 m horizontally.|bench_wood_a5|39.67|C|

## J · Northeast perimeter road

Player Start (5500,8000,138) cm, yaw 170 degrees.

|ID|Start|Yaw|Instruction|Evaluation actor|Initial distance (m)|Type|
|---|---|---:|---|---|---:|---|
|19|J|170|Fly to the first traffic signal on a horizontal arm directly behind you, counting from the takeoff point, and stop nearby.|light_streetlight_complete12|54.25|N|
|20|J|170|Fly to the first traffic signal on a horizontal arm directly behind you, counting from the takeoff point, and stop within 5 m horizontally.|light_streetlight_complete12|54.25|C|
