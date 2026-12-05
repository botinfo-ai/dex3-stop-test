# dex3-stop-test

**Press stop on a robot hand that is holding something, and the stop has two jobs that pull against each other: keep
the object, and let go of a finger caught between the hand's fingers. This test measures both jobs, per software stop
mode, on MuJoCo Menagerie's model of the three-finger hand on Unitree's G1 (Unitree sells it as Dex3-1), and asks how
much the answer hangs on one number the model leaves to a default: the friction in the finger joints.**

Simulation only. The hand is the right hand of MuJoCo Menagerie's `unitree_g1/g1_with_hands.xml` at commit
[`98a70c5`](https://github.com/google-deepmind/mujoco_menagerie/tree/98a70c569c4c1b6da467a20012f766ee1f8dc521/unitree_g1),
cut at the wrist and fixed in the world. Nothing here says what a real Dex3-1 hand does: it is data about one
published model under stated settings.

**Which hand this is.** Menagerie's files do not name the hand. Calling it Dex3-1 is our inference: it has seven joints,
thumb 3, index 2 and middle 2, as Unitree's [Dex3-1 page](https://www.unitree.com/Dex3-1/) lists, and the page's joint
ranges match the model's for thumb_0 (-60° to 60°), index and middle joint 0 (0 to 90°) and joint 1 (0 to 100°)
([model lines 354-399](https://github.com/google-deepmind/mujoco_menagerie/blob/98a70c569c4c1b6da467a20012f766ee1f8dc521/unitree_g1/g1_with_hands.xml#L354-L399)).
Unitree's own G1 hand model in
[`unitree_ros` `g1_29dof_with_hand.xml`](https://github.com/unitreerobotics/unitree_ros/blob/ed3803887b2690d445b534084df0c50d7507d76a/robots/g1_description/g1_29dof_with_hand.xml#L288-L323)
has the same seven joints and ranges.

## Run it

```
./run.sh
```

Needs `python3` (3.9 or newer) and `git`. It makes a venv, installs `mujoco==3.3.7` and `numpy`, fetches only
`unitree_g1/` from Menagerie at the pinned commit and runs both scripts (about 5 minutes). Printouts go to
`out/friction/stdout.txt` and `out/maker_torque/stdout.txt`, every trial to `results.json` beside them.

It ends with two lines; on a fresh copy on our Mac (Python 3.9.6, numpy 2.0.2) they read

```
BOTINFO-RESULT dex3-stop-friction | rows a3bc0ecd | sealed a3bc0ecd MATCH | mujoco 3.3.7 numpy 2.0.2 | Darwin arm64 py3.9.6
BOTINFO-RESULT dex3-stop-maker-torque | rows 07e3c588 | sealed 07e3c588 MATCH | mujoco 3.3.7 numpy 2.0.2 | Darwin arm64 py3.9.6
```

`MATCH` means your machine printed every result row of our sealed run (timing lines left out). Nothing is sent
anywhere; paste the lines in an issue if you want to tell us what you got.

## The test

The hand closes on an object at the model's published settings. Then stop is pressed, and each stop mode starts from
the same saved state, so every row below is the same set of trials:

| mode | what the hand gets after stop |
|---|---|
| `hold_target` | the joint targets it had at the stop tick (power on) |
| `zero_cmd` | every joint target set to 0, the model's zero pose |
| `limp_F` | position and damping gains set to 0, the command Unitree's Dex3 example sends in `stopMotors()` (`tau`, `dq`, `kp`, `kd`, `q` all 0: [unitree_sdk2 `example/g1/dex3/g1_dex3_example.cpp`, lines 184-205](https://github.com/unitreerobotics/unitree_sdk2/blob/f07a541eb3bbcf739da518d35767075c65d52df8/example/g1/dex3/g1_dex3_example.cpp#L184-L205)), with the hand joints' friction set to F N·m at the stop |
| `limpmap_0.44_1.12` | as `limp`, thumb_0 at 1.12 N·m and the other six joints at 0.44 (see the assumptions below) |
| `cap_0.49` | `hold_target` with every finger actuator capped at 0.49 N·m from the stop tick |
| `capmap_0.49_0.86` | as `cap_0.49`, thumb_0 capped at 0.86 N·m |

**Job A, keep the object.** A box (half-size 15, 20 or 25 mm; 50 or 150 g) is grasped with gravity off, then gravity
ramps up over 0.3 s along one of 6 axes. Boxes still held 1 s later go on to the stop (29 of 576 placements); a box
counts as dropped if it moves more than 2 cm in the 2 s after stop.

**Job B, let a finger go.** A finger stand-in (a capsule of radius 8 or 10 mm, 50 g, on one slide joint with damping
0.5 N·s/m) sits where the hand closes, gravity off. It counts as trapped if at least two parts of the hand touch it and
a 2 N probe moves it less than 5 mm. 0.2 s after stop a pull ramps from 0 to 20 N over 2 s, either `out` (away from the
palm, through the curled fingers; 25 trapped trials) or `along` (lengthwise; 101 trapped trials). It escapes when it
has moved 3 cm.

**The control.** The same capsule with no hand reaches 3 cm at a pull of **1.04 N** under the same ramp (printed by
both scripts). A pull near 1.04 N means the hand no longer holds the finger at all.

## Where the friction and torque numbers come from

The limp stop holds a box only through joint friction. Unitree's Dex3-1 page gives no joint friction figure, and
Unitree's own G1 hand model (`unitree_ros`, linked above) sets none, so:

| source | what it says | how it is used |
|---|---|---|
| Menagerie `g1_with_hands.xml` [line 9](https://github.com/google-deepmind/mujoco_menagerie/blob/98a70c569c4c1b6da467a20012f766ee1f8dc521/unitree_g1/g1_with_hands.xml#L9) | `frictionloss="0.3"` on every joint of the `g1` class; the [README](https://github.com/google-deepmind/mujoco_menagerie/blob/98a70c569c4c1b6da467a20012f766ee1f8dc521/unitree_g1/README.md) says the position actuators were added and "needs tuning" | the grasp is always made at 0.3 |
| Menagerie `g1_with_hands.xml` [lines 457-463](https://github.com/google-deepmind/mujoco_menagerie/blob/98a70c569c4c1b6da467a20012f766ee1f8dc521/unitree_g1/g1_with_hands.xml#L457-L463) | right-hand actuator `forcerange` 2.45 N·m on thumb_0, 1.4 N·m on the other six. The same 2.45 and 1.4 are already in Unitree's own model: `actuatorfrcrange` in [`unitree_ros` `g1_29dof_with_hand.xml`, lines 288-323](https://github.com/unitreerobotics/unitree_ros/blob/ed3803887b2690d445b534084df0c50d7507d76a/robots/g1_description/g1_29dof_with_hand.xml#L288-L323) | the grasp is always made at these caps |
| Unitree's [Dex3-1 page](https://www.unitree.com/Dex3-1/) (as served 2026-11-24), joint table | joints F-1515-108 and F-1515-214: reduction 1:108 and 1:214; maximum torque (ideal) 0.76 and 1.498 N·m; with the torque in the same direction as the speed (driving) 0.49 and 0.86 N·m; in the opposite direction (forced backwards) 1.37 and 3.1 N·m | **our interpretation, not Unitree's:** we read the gaps between those numbers as the gearbox's friction at full load, 0.27 to 0.61 N·m for the 1:108 joint and 0.64 to 1.60 for the 1:214 (a symmetric fit, half of backwards minus driving, gives 0.44 and 1.12). Rows `limp_0.27` to `limp_1.12`, `limpmap_0.44_1.12` and the `cap` rows use them |
| ToddlerBot, [arXiv 2502.00893v4](https://arxiv.org/abs/2502.00893v4), Table 3 | a system-identified `frictionloss` of 0.036 for a ROBOTIS Dynamixel XC330, a different actuator from the Dex3-1's | the low-friction row `limp_0.036` |

**Assumptions and cautions.**

- The page's numbers are torques **under load**. The friction a limp, unpowered finger meets when a light object or a
  finger pushes it is a number Unitree does not publish (and we found no published measurement of). It is probably
  lower, so these rows bracket the real value; they do not fit it.
- The page says "6 Motors Drive Directly" and "1 Motor Drive with Gears", but not which joint uses which motor, nor how
  many joints are 1:108 and how many 1:214. We assume exactly one joint is 1:214 and that it is thumb_0 (the joint both
  Menagerie and Unitree's own model cap highest). The `map` rows depend on both assumptions; every other row sets all
  seven hand joints alike.

## Result

**Sealed run `20261123-1854`** (`dex3_stop_friction.py`; printout and per-mode summary in `sealed_20261123-1854/`).
29 boxes held at the stop; 25 `out` and 101 `along` finger trials trapped.

| stop mode | boxes dropped | finger out by 20 N, `out` / `along` | median pull at escape, `out` / `along` (N) |
|---|---|---|---|
| hold_target | 4/29 | 0/25, 99/101 | none, 11.82 |
| zero_cmd | 22/29 | 25/25, 101/101 | 1.1, 1.04 |
| limp_0 | 25/29 | 24/25, 101/101 | 3.41, 1.04 |
| limp_0.036 | 23/29 | 22/25, 101/101 | 7.85, 1.04 |
| limp_0.1 | 11/29 | 21/25, 101/101 | 5.06, 1.04 |
| limp_0.3 (Menagerie's value) | 8/29 | 15/25, 101/101 | 5.5, 3.68 |
| limp_10 | 3/29 | 0/25, 101/101 | none, 7.68 |

Rows for F = 0.01 and 0.2 are in the printout. Its `ORIGINAL GRID` table repeats the rows on the 3-position `out`
grid of our earlier, unpaired run of this test (run `20261122-1200`, not in this repo).

**Sealed run `20261124-0848`, at the maker's torque numbers** (`dex3_stop_maker_torque.py`; printout and summary in
`sealed_20261124-0848/`). Same 29 boxes and 25 + 101 trapped trials; it repeats the first run's `hold_target`,
`zero_cmd` and `limp_0.3` rows exactly.

| stop mode | boxes dropped | finger out by 20 N, `out` / `along` | median pull at escape, `out` / `along` (N) |
|---|---|---|---|
| limp_0.27 | 7/29 | 11/25, 101/101 | 9.32, 3.56 |
| limp_0.44 | 4/29 | 8/25, 101/101 | 6.96, 4.06 |
| limp_0.61 | 5/29 | 3/25, 101/101 | 8.42, 4.44 |
| limp_1.12 | 5/29 | 2/25, 101/101 | 10.97, 5.02 |
| limpmap_0.44_1.12 | 6/29 | 9/25, 101/101 | 8.12, 4.08 |
| cap_0.49 | 5/29 | 2/25, 101/101 | 10.48, 8.32 |
| capmap_0.49_0.86 | 3/29 | 2/25, 101/101 | 10.9, 8.22 |

What it shows, on this model:

- **No stop mode did both jobs.** The bar, written in each script's header before its numbers: at most 15% of boxes
  dropped, the finger out in at least 90% of trapped trials in both directions, both median pulls at most 5 N.
- **Whether the vendor-example stop lets a finger out depends on a number Unitree does not publish (and we found no
  published measurement of).** Going limp freed 22 of 25 `out` fingers at the XC330's 0.036 N·m and 15 at Menagerie's
  0.3. At our per-joint reading of Unitree's torque table (`limpmap_0.44_1.12`: 0.44 on six joints, 1.12 on thumb_0)
  it freed 9 of 25 and dropped 6 of 29 boxes. Box drops fall too as friction rises (23 of 29 at 0.036, 8 at 0.3), so
  holding gets better as freeing gets worse.
- **Menagerie's 1.4 N·m finger cap (the value Unitree's own model also sets) is close to the page's "forced
  backwards" 1.37 N·m, not its driving 0.49.** Holding with the cap lowered to 0.49 at the stop changed little: 5 of 29 boxes
  dropped (4 at 1.4), 2 of 25 `out` fingers freed (0 at 1.4), and the lengthwise pull fell from 11.82 to 8.32 N.
- **Opening the hand (`zero_cmd`) frees every finger at about the no-hand pull, and drops 22 of 29 boxes.**
- Mined from the same trials (small n, reported only): at `limp_0.44` every drop came with gravity along +z (3 of 4) or
  +x (1 of 5); none of the 20 boxes held with gravity along -x, -y, +y or -z fell (`MINE` lines of the second
  printout).

## The scripts and the sealed runs

The sealed runs were made by BotInfo's sealed simulation runner (no network; the only input was Menagerie's
`unitree_g1/` at the pinned commit). The runner recorded these sha256 digests of the scripts it ran:

- `dex3_stop_friction.py`: `801d11563bd28e81cd1fb8ad5b8505fd672d38ce91e67d1612074aca5d286046`
- `dex3_stop_maker_torque.py`: `da4178056cf1ee25f7aa56db4bd80a4018666a4abc5c7ccc7891ef338d4cca56`

The copies in this repo differ from those files only in their opening comment block, reworded on 2026-11-28 for
outside readers (it had carried our internal working notes). The code is the same (Python's `ast` parse of each pair
is identical), so their digests are now:

- `dex3_stop_friction.py`: `891a8e8a7e5897c86c6252a774eac35e851e2e7d1e1c8a9d1b45a2813a015ed9`
- `dex3_stop_maker_torque.py`: `fcca0940768f14e6b48d7b0fed14e19f2e7550adbbc73cd5c552a5c4adb579b7`

`./run.sh` on a fresh copy of this folder reproduces both sealed printouts row for row (see the `BOTINFO-RESULT`
lines above); that, not the digests, is the check that matters.

## Limits

- One published model; its joint friction and actuator caps are model settings, as the sources above say. Meshes
  collide as convex hulls in MuJoCo.
- A rigid capsule on one slide joint is not a human finger: it cannot twist, deform or snag. The 5 N line is our own
  engineering budget, not a pain or injury threshold.
- MuJoCo's `frictionloss` is a constant joint friction; a real gearbox's friction changes with load, speed and
  temperature.
- 29 held boxes and 25 trapped `out` trials: differences of one or two trials are noise.

## Use it on your hand

Both scripts read the hand from `inputs/menagerie/unitree_g1/`. For another hand, change the model path, the closing
postures and the geom names; the stop modes are a few lines in `load()` and `stop_ctrl()`.

Issues, corrections and runs on other hands are welcome, above all a measured unpowered backdrive torque for any
Dex3-1 finger joint.
