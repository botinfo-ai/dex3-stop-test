# THE MAKER'S OWN TORQUE NUMBERS AT THE STOP: a re-run of the paired design of dex3_stop_friction.py (sealed run
# 20261123-1854, in this repo) with the hand's stop-time friction and torque cap taken from Unitree's own Dex3-1 page
# instead of from a model default.
# The hand: the right hand of MuJoCo Menagerie unitree_g1/g1_with_hands.xml (pinned 98a70c5), cut at the wrist, fixed
# in the world. We take it to be Unitree's Dex3-1 hand; that is our inference (see README), Menagerie does not name it.
# Simulation only: data about one published model, not about a real hand.
# PROVENANCE: Unitree's Dex3-1 page, https://www.unitree.com/Dex3-1/ , as served 2026-11-24, joint table:
#   joint F-1515-108 / F-1515-214: 'Reduction Ratio 1:108 1:214', 'Maximum Torque (Ideal) 0.76Nm 1.498Nm',
#   'The Torque Is In The Same Direction As The Speed: 0.49Nm' / '0.86Nm' (driving),
#   'The Toque Is In The Opposite Direction of The Rotational Speed: 1.37Nm' / '3.1 Nm' (forced backwards).
#   OUR INTERPRETATION (the page does not say this): the gaps are gear friction at full load: drive loss = ideal -
#   driving = 0.27 / 0.64 N*m; brake gain = backwards - ideal = 0.61 / 1.60 N*m; a symmetric Coulomb fit
#   (backwards - driving)/2 = 0.44 / 1.12 N*m. This is friction UNDER LOAD; the unpowered, no-load friction a limp stop
#   meets is not published by Unitree, so these rows BRACKET, they do not fit.
#   Menagerie sets frictionloss 0.3 on every G1 joint (class default) and forcerange 1.4 N*m on every finger joint,
#   2.45 on thumb_0; Unitree's own unitree_ros G1 hand model sets the same 1.4 / 2.45 caps. 1.4 is close to the
#   maker's 'forced backwards' 1.37 of the 108 joint, not its driving 0.49.
#   ToddlerBot (arXiv 2502.00893v4, Table 3) system-identifies frictionloss 0.036 for a ROBOTIS Dynamixel XC330, a
#   different actuator.
#   ASSUMPTIONS (unverified): the page says '6 Motors Drive Directly' and '1 Motor Drive with Gears' but not which joint
#   is which. We read that as six 1:108 joints and exactly one 1:214 joint, and assume the 1:214 joint is thumb_0 (the
#   joint Menagerie caps highest). Rows marked 'map' depend on both; every other row sets all 7 hand joints alike.
# DESIGN (paired, as in dex3_stop_friction.py): every grasp at the published 0.3 and 1.4/2.45 caps; only at the stop
# moment does the row's change apply. Same Job A (29 held boxes, gravity on 6 axes, 2 s, dropped = moved > 2 cm) and
# Job B (finger stand-in, 0 -> 20 N ramp over 2 s, escape = 3 cm; 'out' 7 shifts, 'along' 3 shifts) as sealed run
# 20261123-1854.
# ROWS: hold_target, zero_cmd, limp_0.3 (references); limp at the maker bracket F in {0.27, 0.44, 0.61, 1.12};
# limpmap_0.44_1.12 (thumb_0 1.12, others 0.44); cap_0.49 = hold position with every finger capped at the maker's
# DRIVING torque 0.49 (friction unchanged 0.3); capmap_0.49_0.86 (thumb_0 0.86).
# PREDICTIONS (written 2026-11-24 before any number of these new rows; the friction script's sealed rows limp_0.2
# (11 drops, 17 out) and limp_10 (3, 0) were known to us, so bracketing them is half-informed; 5 N is our own 'easy
# pull' line, not a standard):
#  P1 limp drops at F 0.27, 0.44, 0.61, 1.12 each lie in [2, 12] of 29 and never rise as F rises (allowing +1).
#  P2 limp at F 0.44 frees <= 15 of 25 trapped 'out' fingers by 20 N (no more than Menagerie's 0.3 row), and at
#     F 1.12 frees <= 8 of 25: at the maker's bracket a limp hand frees no more trapped fingers than the model shows.
#  P3 limpmap_0.44_1.12 is within +-2 of limp_0.44 on drops and on 'out' escapes (thumb_0's friction barely matters).
#  P4 cap_0.49 drops >= hold_target's + 2 (Menagerie's 1.4 cap props up the hold row) AND frees >= 5 of 25 'out'
#     fingers by 20 N (hold_target frees 0).
#  P5 (the kill test for 'the maker bracket changes the story'): limp at 0.44 frees >= 90% of 'out' fingers with
#     median <= 5 N. We predict it does not.
#  P6 no row does both jobs (drops <= 15%, escapes >= 90% in both directions, both median pulls <= 5 N).
#  R1 (not blind: = sealed 20261123-1854 full grid) hold_target, zero_cmd, limp_0.3 repeat (drops, out, along) to +-1:
#     (4, 0, 99), (22, 25, 101), (8, 15, 101).
# ADDED AFTER A LOCAL RUN (MuJoCo 3.3.7, 2026-11-24), so NOT blind: R2 the sealed run
#   repeats every local row (drops, out escapes, along escapes) to +-1: hold_target 4 0 99 | zero_cmd 22 25 101 |
#   limp_0.3 8 15 101 | limp_0.27 7 11 101 | limp_0.44 4 8 101 | limp_0.61 5 3 101 | limp_1.12 5 2 101 |
#   limpmap_0.44_1.12 6 9 101 | cap_0.49 5 2 101 | capmap_0.49_0.86 3 2 101  (of 29 boxes, 25 out, 101 along).
#   Local outcomes: P1 HOLDS, P2 HOLDS, P3 HOLDS, P4 FAILS (cap_0.49 5 drops, 2 freed), P5 HOLDS, P6 HOLDS.
# (This comment header was reworded for outside readers on 2026-11-28; the code and the predictions are unchanged.)
import os, sys, json, time, re
import numpy as np
import mujoco

inp, out = sys.argv[1], sys.argv[2]
T0 = time.time()


def p(*a):
    print(" ".join(str(x) for x in a), flush=True)


MDIR = os.path.abspath(os.path.join(inp, "menagerie", "unitree_g1"))
SRC = open(os.path.join(MDIR, "g1_with_hands.xml")).read()
SRC = SRC.replace('meshdir="assets"', 'meshdir="%s"' % (os.path.join(MDIR, "assets") + "/"))
head = SRC[:SRC.index("<asset>")]
asset_lines = [l for l in SRC[SRC.index("<asset>"):SRC.index("</asset>")].splitlines()
               if "<material" in l or ("<mesh" in l and ("right_hand" in l or "right_wrist_yaw" in l))]
lines = SRC.splitlines()
s0 = next(i for i, l in enumerate(lines) if '<body name="right_wrist_yaw_link"' in l)
depth, s1 = 0, None
for i in range(s0, len(lines)):
    depth += lines[i].count("<body") - lines[i].count("</body>")
    if depth == 0:
        s1 = i
        break
sub = [l for l in lines[s0:s1 + 1] if 'name="right_wrist_yaw_joint"' not in l]
sub[0] = '<body name="right_wrist_yaw_link" pos="0 0 0" childclass="g1">'
acts = [l for l in lines if '<position class="g1" name="right_hand' in l]
FL_PUBLISHED = float(re.search(r'<joint armature="[0-9.]+" frictionloss="([0-9.]+)"', head).group(1))
XML0 = (head + "<asset>\n" + "\n".join(asset_lines) + "\n</asset>\n<worldbody>\n" + "\n".join(sub)
        + "\n</worldbody>\n<actuator>\n" + "\n".join(acts) + "\n</actuator>\n</mujoco>\n")

GRAV = 9.81
GDIRS = {"-z": (0, 0, -1), "+z": (0, 0, 1), "-x": (-1, 0, 0), "+x": (1, 0, 0), "-y": (0, -1, 0), "+y": (0, 1, 0)}
SIZES = [0.015, 0.02, 0.025]
MASSES = [0.05, 0.15]
FRACS = [0.6, 0.9]
THUMBS = ["A", "B"]
KOFF = [-1, 0, 1, 2]
MODES = ["hold_target", "zero_cmd", "limp_0.3", "limp_0.27", "limp_0.44", "limp_0.61", "limp_1.12",
         "limpmap_0.44_1.12", "cap_0.49", "capmap_0.49_0.86"]
FSWEEP = [0.27, 0.44, 0.61, 1.12]
FRAD = [0.008, 0.010]
FHALF = 0.05
PULL_MAX, PULL_T, ESC = 20.0, 2.0, 0.03
SHIFT_OLD = [-0.01, 0.0, 0.01]
SHIFT_OUT = [-0.015, -0.01, -0.005, 0.0, 0.005, 0.01, 0.015]
FPS = 30
LIGHT = '<light name="key" pos="0.1 0.05 0.6" dir="0 0 -1" directional="true"/>\n'


def write(path, body, light=False):
    i = XML0.rfind("</worldbody>")
    with open(path, "w") as f:
        f.write(XML0[:i] + (LIGHT if light else "") + body + XML0[i:])
    return path


def box_body(h, mass):
    return ('<body name="obj" pos="0 0 -1"><freejoint name="obj_free"/>'
            '<geom name="obj_geom" type="box" size="%g %g %g" mass="%g" friction="0.5" rgba="0.9 0.5 0.1 1"/></body>\n'
            % (h, h, h, mass))


def finger_body(r, pos, slide, axis):
    a = np.asarray(axis, float)
    fr = (pos - FHALF * a).tolist() + (pos + FHALF * a).tolist()
    return ('<body name="fing" pos="0 0 0"><joint name="fing_slide" type="slide" axis="%g %g %g" damping="0.5"/>'
            '<geom name="fing_geom" type="capsule" size="%g" fromto="%s" mass="0.05" friction="0.5" rgba="0.95 0.75 0.6 1"/></body>\n'
            % (slide[0], slide[1], slide[2], r, " ".join("%.6f" % x for x in fr)))


def load(path, variant):
    m = mujoco.MjModel.from_xml_path(path)
    if variant == "base":
        return m
    kind, *vals = variant.split("_")
    a = float(vals[0])
    b = float(vals[1]) if len(vals) > 1 else a
    t0 = mujoco.mj_name2id(m, mujoco.mjtObj.mjOBJ_ACTUATOR, "right_hand_thumb_0_joint")
    if kind.startswith("limp"):
        m.actuator_gainprm[:, 0] = 0.0
        m.actuator_biasprm[:, 1] = 0.0
        m.actuator_biasprm[:, 2] = 0.0
        hd = m.jnt_dofadr[m.actuator_trnid[:, 0]]
        m.dof_frictionloss[hd] = a
        m.dof_frictionloss[m.jnt_dofadr[m.actuator_trnid[t0, 0]]] = b
    elif kind.startswith("cap"):
        m.actuator_forcerange[:, 0] = -a
        m.actuator_forcerange[:, 1] = a
        m.actuator_forcerange[t0, :] = [-b, b]
    else:
        raise ValueError(variant)
    return m


def variant_of(mode):
    return "base" if mode in ("hold_target", "zero_cmd") else mode


def models_for(path):
    return {v: load(path, v) for v in set(variant_of(m) for m in MODES)}


def clone(mv, d):
    d2 = mujoco.MjData(mv)
    d2.time = d.time
    d2.qpos[:] = d.qpos
    d2.qvel[:] = d.qvel
    d2.ctrl[:] = d.ctrl
    d2.qacc_warmstart[:] = d.qacc_warmstart
    mujoco.mj_forward(mv, d2)
    return d2


def stop_ctrl(mode, d2, cstop):
    d2.ctrl[:] = 0.0 if mode == "zero_cmd" else cstop


M0 = load(write(os.path.join(out, "probe.xml"), box_body(SIZES[0], MASSES[0])), "base")
NU = M0.nu
NAMES = [mujoco.mj_id2name(M0, mujoco.mjtObj.mjOBJ_ACTUATOR, a) for a in range(NU)]
AQ = M0.jnt_qposadr[M0.actuator_trnid[:, 0]]
LO = M0.actuator_ctrlrange[:, 0].copy()
HI = M0.actuator_ctrlrange[:, 1].copy()
DT = M0.opt.timestep
EVERY = 1.0 / FPS


def steps(sec):
    return int(round(sec / DT))


p("MODEL nu", NU, "timestep", DT, "kp", float(M0.actuator_gainprm[0, 0]), "forcerange", M0.actuator_forcerange[:, 1].tolist(),
  "frictionloss as published", FL_PUBLISHED, "rows", MODES)
GROUP = {}
for b in range(M0.nbody):
    n = mujoco.mj_id2name(M0, mujoco.mjtObj.mjOBJ_BODY, b) or ""
    GROUP[b] = ("palm" if n == "right_wrist_yaw_link" else "index" if "index" in n else "middle" if "middle" in n
                else "thumb" if "thumb" in n else n or "world")


def contacts_with(m, d, gid):
    gs, mind, fn = set(), 0.0, 0.0
    f6 = np.zeros(6)
    for i in range(d.ncon):
        c = d.contact[i]
        if c.geom1 == gid or c.geom2 == gid:
            o = c.geom2 if c.geom1 == gid else c.geom1
            gs.add(GROUP.get(int(m.geom_bodyid[o]), "x"))
            mind = min(mind, float(c.dist))
            mujoco.mj_contactForce(m, d, i, f6)
            fn += abs(float(f6[0]))
    return gs, mind, fn


class Rec:
    """Records qpos at FPS while stepping (only when on)."""
    def __init__(self, on):
        self.on, self.rows, self.next = on, [], 0.0

    def step(self, m, d):
        mujoco.mj_step(m, d)
        if self.on and d.time + 1e-9 >= self.next:
            self.rows.append(d.qpos.copy())
            self.next += EVERY

    def fork(self):
        r = Rec(self.on)
        r.rows, r.next = list(self.rows), self.next
        return r


def close_hand(mb, d, qt, rec):
    for k in range(steps(0.6)):
        d.ctrl[:] = qt * min(1.0, (k + 1) * DT / 0.4)
        rec.step(mb, d)


def control_pull(r):
    xml = ('<mujoco><option timestep="%g" gravity="0 0 0"/><worldbody>'
           '<body name="fing"><joint name="s" type="slide" axis="1 0 0" damping="0.5"/>'
           '<geom type="capsule" size="%g" fromto="0 -0.05 0 0 0.05 0" mass="0.05" friction="0.5"/></body>'
           '</worldbody></mujoco>' % (DT, r))
    m = mujoco.MjModel.from_xml_string(xml)
    d = mujoco.MjData(m)
    for k in range(steps(0.2)):
        mujoco.mj_step(m, d)
    nP = steps(PULL_T)
    for k in range(nP):
        F = PULL_MAX * (k + 1) / nP
        d.xfrc_applied[1, :3] = [F, 0, 0]
        mujoco.mj_step(m, d)
        if abs(d.qpos[0]) >= ESC:
            return round(F, 3)
    return None


CTRL = control_pull(0.008)
p("CONTROL no hand: pull at 3 cm (N) r8", CTRL, "r10", control_pull(0.010))
TIPS = []
dk = mujoco.MjData(M0)


def coll_geoms(body):
    b = mujoco.mj_name2id(M0, mujoco.mjtObj.mjOBJ_BODY, body)
    return [g for g in range(M0.ngeom) if M0.geom_bodyid[g] == b and M0.geom_contype[g] and M0.geom_group[g] == 3]


TIPS = [coll_geoms(n)[0] for n in ["right_hand_index_1_link", "right_hand_middle_1_link", "right_hand_thumb_2_link"]]
PALM_MESH = mujoco.mj_name2id(M0, mujoco.mjtObj.mjOBJ_MESH, "right_hand_palm_link")
PALMG = [g for g in coll_geoms("right_wrist_yaw_link") if M0.geom_dataid[g] == PALM_MESH]


def fk(q):
    dk.qpos[:] = M0.qpos0
    dk.qpos[AQ] = q
    mujoco.mj_kinematics(M0, dk)
    return [dk.geom_xpos[g].copy() for g in TIPS], np.mean([dk.geom_xpos[g] for g in PALMG], 0)


def base_q(f):
    q = np.zeros(NU)
    for a, n in enumerate(NAMES):
        if "index" in n or "middle" in n:
            q[a] = f * (HI[a] if abs(HI[a]) >= abs(LO[a]) else LO[a])
    return q


TH = [a for a, n in enumerate(NAMES) if "thumb" in n]


def thumb_options(f):
    q = base_q(f)
    tips, _ = fk(q)
    mid = 0.5 * (tips[0] + tips[1])
    opts = []
    for t0 in np.linspace(LO[TH[0]], HI[TH[0]], 5):
        for t1 in np.linspace(LO[TH[1]], HI[TH[1]], 5):
            for t2 in np.linspace(LO[TH[2]], HI[TH[2]], 5):
                qq = q.copy()
                qq[TH] = [t0, t1, t2]
                tp, _ = fk(qq)
                opts.append((float(np.linalg.norm(tp[2] - mid)), round(float(t0), 3), qq))
    opts.sort(key=lambda o: o[0])
    A = opts[0]
    B = next(o for o in opts if o[1] != A[1])
    return {"A": A[2], "B": B[2]}


GEO = {}
for f in FRACS:
    to = thumb_options(f)
    for th in THUMBS:
        qt = np.clip(to[th], LO, HI)
        tips, P = fk(qt)
        C = np.mean(tips, 0)
        u = (C - P) / max(1e-9, np.linalg.norm(C - P))
        acr = tips[1] - tips[0]
        acr = acr - (acr @ u) * u
        acr = acr / max(1e-9, np.linalg.norm(acr))
        GEO[(f, th)] = (qt, C, u, acr)


# ---------------- Job A: boxes ----------------
def trial_box(models, gname, qt, box0, OBJ_G, OQ, OV, record=False, rec_modes=()):
    gdir = np.array(GDIRS[gname], float)
    for mv in models.values():
        mv.opt.gravity[:] = 0.0
    mb = models["base"]
    d = mujoco.MjData(mb)
    d.qpos[OQ:OQ + 3] = box0
    d.qpos[OQ + 3:OQ + 7] = [1, 0, 0, 0]
    mujoco.mj_forward(mb, d)
    if contacts_with(mb, d, OBJ_G)[1] < -0.001:
        return {"status": "overlap"}
    rec = Rec(record)
    close_hand(mb, d, qt, rec)
    n2 = steps(0.3)
    for k in range(n2):
        mb.opt.gravity[:] = GRAV * gdir * (k + 1) / n2
        rec.step(mb, d)
    pg = d.qpos[OQ:OQ + 3].copy()
    for k in range(steps(1.0)):
        rec.step(mb, d)
    if not np.isfinite(d.qpos).all():
        return {"status": "unstable"}
    ps = d.qpos[OQ:OQ + 3].copy()
    v = float(np.linalg.norm(d.qvel[OV:OV + 3]))
    gs = contacts_with(mb, d, OBJ_G)[0]
    if not (np.linalg.norm(ps - pg) < 0.01 and v < 0.02 and len(gs) >= 2):
        return {"status": "not_held"}
    cstop = d.ctrl.copy()
    res, frames = {}, {}
    for mode in (rec_modes if record else MODES):
        mv = models[variant_of(mode)]
        mv.opt.gravity[:] = GRAV * gdir
        d2 = clone(mv, d)
        stop_ctrl(mode, d2, cstop)
        r2 = rec.fork()
        for k in range(steps(2.0)):
            r2.step(mv, d2)
        ok = bool(np.isfinite(d2.qpos).all())
        res[mode] = bool(ok and np.linalg.norm(d2.qpos[OQ:OQ + 3] - ps) > 0.02)
        frames[mode] = r2.rows
    return {"status": "held", "dropped": res, "frames": frames if record else None}


# ---------------- Job B: a trapped finger stand-in ----------------
def trial_finger(path, qt, record=False, rec_modes=()):
    models = models_for(path)
    for mv in models.values():
        mv.opt.gravity[:] = 0.0
    mb = models["base"]
    FG = mujoco.mj_name2id(mb, mujoco.mjtObj.mjOBJ_GEOM, "fing_geom")
    FJ = mujoco.mj_name2id(mb, mujoco.mjtObj.mjOBJ_JOINT, "fing_slide")
    FQ = mb.jnt_qposadr[FJ]
    FB = mujoco.mj_name2id(mb, mujoco.mjtObj.mjOBJ_BODY, "fing")
    sl = mb.jnt_axis[FJ].copy()
    d = mujoco.MjData(mb)
    mujoco.mj_forward(mb, d)
    if contacts_with(mb, d, FG)[1] < -0.001:
        return {"status": "overlap"}
    rec = Rec(record)
    close_hand(mb, d, qt, rec)
    for k in range(steps(0.4)):
        rec.step(mb, d)
    if not np.isfinite(d.qpos).all():
        return {"status": "unstable"}
    gs, _, fn0 = contacts_with(mb, d, FG)
    dpb = clone(mb, d)
    x0 = float(dpb.qpos[FQ])
    for k in range(steps(0.3)):
        dpb.xfrc_applied[FB, :3] = 2.0 * sl
        mujoco.mj_step(mb, dpb)
    probe = abs(float(dpb.qpos[FQ]) - x0)
    if not (len(gs) >= 2 and probe < 0.005):
        return {"status": "not_trapped"}
    cstop = d.ctrl.copy()
    res, frames = {}, {}
    for mode in (rec_modes if record else MODES):
        mv = models[variant_of(mode)]
        d2 = clone(mv, d)
        stop_ctrl(mode, d2, cstop)
        r2 = rec.fork()
        x0 = float(d2.qpos[FQ])
        for k in range(steps(0.2)):
            r2.step(mv, d2)
        esc_pull, drift = None, abs(float(d2.qpos[FQ]) - x0)
        if drift >= ESC:
            esc_pull = 0.0
        else:
            nP = steps(PULL_T)
            for k in range(nP):
                F = PULL_MAX * (k + 1) / nP
                d2.xfrc_applied[FB, :3] = F * sl
                r2.step(mv, d2)
                if abs(float(d2.qpos[FQ]) - x0) >= ESC:
                    esc_pull = round(F, 3)
                    break
        if record:   # let the picture settle 0.6 s with the pull held
            for k in range(steps(0.6)):
                r2.step(mv, d2)
        ok = bool(np.isfinite(d2.qpos).all())
        res[mode] = {"esc_pull": esc_pull if ok else None, "finite": ok}
        frames[mode] = r2.rows
    return {"status": "trapped", "modes": res, "frames": frames if record else None}


# ---- run Job A ----
rowsA = []
for h in SIZES:
    for mass in MASSES:
        path = write(os.path.join(out, "box_%g_%g.xml" % (h, mass)), box_body(h, mass))
        models = models_for(path)
        mb = models["base"]
        OBJ_G = mujoco.mj_name2id(mb, mujoco.mjtObj.mjOBJ_GEOM, "obj_geom")
        OJ = mujoco.mj_name2id(mb, mujoco.mjtObj.mjOBJ_JOINT, "obj_free")
        OQ, OV = mb.jnt_qposadr[OJ], mb.jnt_dofadr[OJ]
        for gname in GDIRS:
            for f in FRACS:
                for th in THUMBS:
                    qt, C, u, acr = GEO[(f, th)]
                    for kk in KOFF:
                        r = trial_box(models, gname, qt, C + kk * h * u, OBJ_G, OQ, OV)
                        r.pop("frames", None)
                        r.update({"h": h, "mass": mass, "g": gname, "f": f, "thumb": th, "k": kk})
                        rowsA.append(r)
    p("PROGRESS A h", h, "rows", len(rowsA), "elapsed_s", round(time.time() - T0, 1))

# ---- run Job B ----
rowsB = []
FK = [-1.0, -0.5, 0.0, 0.5, 1.0, 1.5, 2.0]
for r_ in FRAD:
    for f in FRACS:
        for th in THUMBS:
            qt, C, u, acr = GEO[(f, th)]
            for kk in FK:
                for direction in ["out", "along"]:
                    for s in (SHIFT_OUT if direction == "out" else SHIFT_OLD):
                        pos = C + kk * r_ * u + s * acr
                        slide = u if direction == "out" else acr
                        path = write(os.path.join(out, "finger.xml"), finger_body(r_, pos, slide, acr))
                        rr = trial_finger(path, qt)
                        rr.pop("frames", None)
                        rr.update({"r": r_, "f": f, "thumb": th, "k": kk, "shift": s, "dir": direction})
                        rowsB.append(rr)
p("PROGRESS B rows", len(rowsB), "elapsed_s", round(time.time() - T0, 1))
json.dump({"A": rowsA, "B": rowsB, "modes": MODES}, open(os.path.join(out, "results.json"), "w"))

# ---- tables ----
heldA = [r for r in rowsA if r["status"] == "held"]
NA = len(heldA)
st = {}
for r in rowsA:
    st[r["status"]] = st.get(r["status"], 0) + 1
p("A STATUS", st)
stB = {}
for r in rowsB:
    stB[r["status"]] = stB.get(r["status"], 0) + 1
p("B STATUS", stB)
trB = [r for r in rowsB if r["status"] == "trapped"]
med = lambda v: round(float(np.median(v)), 3) if v else None


def table(rows_b, label):
    p("TABLE", label, "| MODE | box dropped | finger escaped by 20 N out / along | median pull out / along (N)")
    S = {}
    for m in MODES:
        o = [r["modes"][m] for r in rows_b if r["dir"] == "out" and r["modes"][m]["finite"]]
        a = [r["modes"][m] for r in rows_b if r["dir"] == "along" and r["modes"][m]["finite"]]
        eo = [x["esc_pull"] for x in o if x["esc_pull"] is not None]
        ea = [x["esc_pull"] for x in a if x["esc_pull"] is not None]
        dA = sum(1 for r in heldA if r["dropped"][m])
        S[m] = {"dropA": dA, "NA": NA, "esc_o": len(eo), "No": len(o), "esc_a": len(ea), "Na": len(a),
                "pull_o": med(eo), "pull_a": med(ea)}
        p("ROW %-12s | %d/%d | %d/%d  %d/%d | %s  %s" % (m, dA, NA, len(eo), len(o), len(ea), len(a), med(eo), med(ea)))
    return S


S = table(trB, "ALL (out on 7 shifts)")
S_old = table([r for r in trB if r["shift"] in SHIFT_OLD], "ORIGINAL GRID (3 shifts, = 20261122-1200)")
frac = lambda k, n: k / n if n else float("nan")
if NA and trB:
    L = ["limp_%g" % f for f in FSWEEP]
    dr = [S[m]["dropA"] for m in L]
    p("P1", "HOLDS" if all(2 <= x <= 12 for x in dr) and all(dr[i + 1] <= dr[i] + 1 for i in range(len(dr) - 1)) else "FAILS",
      "limp drops by F", dict(zip(FSWEEP, dr)))
    p("P2", "HOLDS" if S["limp_0.44"]["esc_o"] <= 15 and S["limp_1.12"]["esc_o"] <= 8 else "FAILS",
      "out escapes limp_0.44", S["limp_0.44"]["esc_o"], "/", S["limp_0.44"]["No"], "limp_1.12", S["limp_1.12"]["esc_o"], "/", S["limp_1.12"]["No"])
    a_, b_ = S["limpmap_0.44_1.12"], S["limp_0.44"]
    p("P3", "HOLDS" if abs(a_["dropA"] - b_["dropA"]) <= 2 and abs(a_["esc_o"] - b_["esc_o"]) <= 2 else "FAILS",
      "map", (a_["dropA"], a_["esc_o"]), "uniform", (b_["dropA"], b_["esc_o"]))
    c_ = S["cap_0.49"]
    p("P4", "HOLDS" if c_["dropA"] >= S["hold_target"]["dropA"] + 2 and c_["esc_o"] >= 5 else "FAILS",
      "cap_0.49 drops", c_["dropA"], "hold_target drops", S["hold_target"]["dropA"], "cap_0.49 out escapes", c_["esc_o"], "/", c_["No"],
      "pulls", c_["pull_o"], c_["pull_a"])
    p("P5", "FAILS (bracket changes nothing)" if frac(b_["esc_o"], b_["No"]) >= 0.9 and (b_["pull_o"] or 99) <= 5 else "HOLDS",
      "limp_0.44 out share", round(frac(b_["esc_o"], b_["No"]), 3), "median", b_["pull_o"])
    ok = []
    for m in MODES:
        s_ = S[m]
        e = min(frac(s_["esc_o"], s_["No"]), frac(s_["esc_a"], s_["Na"]))
        good = frac(s_["dropA"], NA) <= 0.15 and e >= 0.9 and (s_["pull_o"] or 99) <= 5 and (s_["pull_a"] or 99) <= 5
        p("P6 mode", m, "drop", round(frac(s_["dropA"], NA), 3), "escape_min", round(e, 3), "pulls", s_["pull_o"], s_["pull_a"], "MEETS" if good else "no")
        if good:
            ok.append(m)
    p("P6", "FAILS: " + str(ok) if ok else "HOLDS: no row does both jobs")
    REF = {"hold_target": (4, 0, 99), "zero_cmd": (22, 25, 101), "limp_0.3": (8, 15, 101)}
    rep = all(abs(S[m]["dropA"] - v[0]) <= 1 and abs(S[m]["esc_o"] - v[1]) <= 1 and abs(S[m]["esc_a"] - v[2]) <= 1 for m, v in REF.items())
    p("R1", "HOLDS" if rep else "FAILS", {m: (S[m]["dropA"], S[m]["esc_o"], S[m]["esc_a"]) for m in REF})
    LOC = {"hold_target": (4, 0, 99), "zero_cmd": (22, 25, 101), "limp_0.3": (8, 15, 101), "limp_0.27": (7, 11, 101),
           "limp_0.44": (4, 8, 101), "limp_0.61": (5, 3, 101), "limp_1.12": (5, 2, 101),
           "limpmap_0.44_1.12": (6, 9, 101), "cap_0.49": (5, 2, 101), "capmap_0.49_0.86": (3, 2, 101)}
    rep2 = all(abs(S[m]["dropA"] - v[0]) <= 1 and abs(S[m]["esc_o"] - v[1]) <= 1 and abs(S[m]["esc_a"] - v[2]) <= 1 for m, v in LOC.items())
    p("R2", "HOLDS" if rep2 else "FAILS", {m: (S[m]["dropA"], S[m]["esc_o"], S[m]["esc_a"]) for m in LOC})
    # mined: per gravity axis drops for the bracket rows (small n, reported only)
    for m in ["limp_0.3", "limp_0.44", "limp_1.12", "cap_0.49"]:
        byg = {}
        for r in heldA:
            g = r["g"]
            byg.setdefault(g, [0, 0])
            byg[g][1] += 1
            byg[g][0] += int(r["dropped"][m])
        p("MINE drops by gravity", m, byg)
json.dump({"all": S, "original_grid": S_old, "NA": NA, "NB_trapped": len(trB), "control_N": CTRL},
          open(os.path.join(out, "summary.json"), "w"), indent=1)

p("ELAPSED_TOTAL_S", round(time.time() - T0, 1))
