"""
view_checked.py - flip through all 28 checked arms in PyMOL like a slide show.

    cd $BG_DIR/binderdesign_2
    pymol run/view_checked.py

Then:  right / left arrow = next / previous arm
       up                 = zoom the epitope      down = zoom the whole complex
       F1                 = toggle target surface (slow on the big trimers)
       F2                 = toggle epitope/CDR sticks

HOW THE COLOURS ARE DECIDED
---------------------------
Nothing here is guessed from chain names. `boltzgen check` encodes its own interpretation
of the spec in the B-factor column (cli/boltzgen.py: "B-factor encodes design/binding, 100
for designed, +80 if binding"), so this reads that back:

    b == 80   a BINDING residue   -> the epitope you asked for, on the target
    b == 100  a DESIGNED residue  -> the CDR loops BoltzGen will rebuild
    b == 0    everything else

That makes this a check on the specs, not just a picture: if an epitope is highlighted
somewhere you did not intend, the spec is wrong, and it is wrong in BoltzGen's reading of
it rather than in ours. Counts were cross-checked against run/verify_specs.py and agree on
all 28 arms.

The binder chain is likewise found by "which chain contains b == 100 residues", not by
position or name - on the GLP-1R arms the chains are R,A with the TARGET first, so any
first/last heuristic would colour them backwards.

WHAT YOU WILL NOT SEE
---------------------
The six minibinder arms (t5 x2, t7 x4) have no binder chain at all. Their design entity is
`protein: {id: X, sequence: 55..95}` - a de novo chain with no coordinates - so there is
nothing for `boltzgen check` to write. Target and epitope are shown; the caption says the
binder is de novo. The VHH arms carry real nanobody scaffolds, so their binder appears.

The seven `*_free` arms are unconstrained and have no binding residues by design, so they
show no epitope. That is correct, not a missing highlight.
"""
import os
import glob

from pymol import cmd

# ---------------------------------------------------------------- configuration
def _looks_right(d):
    return os.path.isdir(os.path.join(d, "run", "checked"))


def _base_dir():
    """Find the binderdesign directory. Do not trust the working directory.

    PyMOL's cwd is wherever it feels like: launched from PyMOLWin.exe it is often the
    install folder, and `run view_checked.py` from the prompt does NOT set __file__ or
    __script__ in the script's namespace, so an earlier version of this silently resolved
    to <pymol>/lib/site-packages/run/checked and loaded nothing. Try every handle in turn
    and verify each one actually contains run/checked before accepting it.
    """
    cands = []

    env = os.environ.get("BINDERDESIGN_DIR")
    if env:
        cands.append(env)

    for g in (globals().get("__file__"), globals().get("__script__")):
        if g:
            cands.append(os.path.dirname(os.path.dirname(os.path.abspath(g))))
    try:                                        # PyMOL also exposes it here
        import pymol
        s = getattr(pymol, "__script__", None)
        if s:
            cands.append(os.path.dirname(os.path.dirname(os.path.abspath(s))))
    except Exception:
        pass

    d = os.getcwd()                             # ...and walk up from the cwd
    ancestors = []
    for _ in range(6):
        ancestors.append(d)
        parent = os.path.dirname(d)
        if parent == d:
            break
        d = parent
    cands += ancestors

    # ...and one level DOWN from the cwd and its parent, because launching from the
    # directory that merely CONTAINS binderdesign_2 is the obvious mistake to make.
    # Prefer the highest-numbered binderdesign_N, which is the one being worked on.
    for a in ancestors[:2]:
        try:
            subs = sorted(os.listdir(a), reverse=True)
        except OSError:
            continue
        cands += [os.path.join(a, s) for s in subs if s.startswith("binderdesign")]
        cands += [os.path.join(a, s) for s in subs if not s.startswith("binderdesign")]

    for c in cands:
        if c and _looks_right(c):
            return os.path.abspath(c)
    return None


BASE = _base_dir()
CHECKED = os.path.join(BASE, "run", "checked") if BASE else None
HILITE = "hotpink"          # epitope AND designed CDRs - deliberately the same colour
BINDER = "wheat"
TARGET_COLORS = ["palecyan", "lightblue", "skyblue", "slate", "palegreen", "lightteal"]

EPITOPE_SEL = "b > 79 and b < 99"     # 80
DESIGNED_SEL = "b > 99"               # 100

_state = {"i": 0, "surface": False, "sticks": True}


def _arms():
    if not CHECKED:
        return []
    out = []
    for d in sorted(glob.glob(os.path.join(CHECKED, "*", "binder.cif"))):
        out.append((os.path.basename(os.path.dirname(d)), d))
    return out


ARMS = _arms()


def set_dir(path):
    """Point the viewer at a binderdesign directory and reload, e.g.

        set_dir C:/Julius_SSD/.../FinalProject/binderdesign_2
    """
    global BASE, CHECKED, ARMS
    path = os.path.abspath(os.path.expanduser(path))
    if not _looks_right(path):
        print(f"no run/checked under {path}")
        return
    BASE, CHECKED = path, os.path.join(path, "run", "checked")
    ARMS = _arms()
    _load()
    show_arm(0)


def _style(name):
    """Colour one object and return a caption."""
    cmd.hide("everything", name)
    cmd.show("cartoon", name)
    cmd.util.cnc(f"{name} and not polymer")        # ligands, if any

    chains = cmd.get_chains(name)
    binder_chains, target_chains = [], []
    for c in chains:
        n_des = cmd.count_atoms(f"{name} and chain {c} and ({DESIGNED_SEL})")
        (binder_chains if n_des else target_chains).append(c)

    for i, c in enumerate(target_chains):
        cmd.color(TARGET_COLORS[i % len(TARGET_COLORS)], f"{name} and chain {c}")
    for c in binder_chains:
        cmd.color(BINDER, f"{name} and chain {c}")

    # the highlight goes on last so it wins over the per-chain colours
    cmd.color(HILITE, f"{name} and ({EPITOPE_SEL})")
    cmd.color(HILITE, f"{name} and ({DESIGNED_SEL})")

    n_epi = cmd.count_atoms(f"{name} and name CA and ({EPITOPE_SEL})")
    n_des = cmd.count_atoms(f"{name} and name CA and ({DESIGNED_SEL})")
    n_tgt = cmd.count_atoms(f"{name} and name CA and chain " + "+".join(target_chains)) \
        if target_chains else 0

    if _state["sticks"]:
        cmd.show("sticks", f"{name} and ({EPITOPE_SEL}) and not (name C+N+O)")
        cmd.show("sticks", f"{name} and ({DESIGNED_SEL}) and not (name C+N+O)")
    if _state["surface"] and target_chains:
        cmd.show("surface", f"{name} and chain " + "+".join(target_chains))
        cmd.set("transparency", 0.55, name)

    # named selections so you can keep poking at the current arm from the command line
    cmd.select("epitope", f"{name} and ({EPITOPE_SEL})")
    cmd.select("cdrs", f"{name} and ({DESIGNED_SEL})")
    cmd.deselect()

    kind = "VHH" if binder_chains else "minibinder (de novo, no coordinates to show)"
    bits = [
        f"{name}",
        f"target chains {','.join(target_chains) or '-'}  ({n_tgt} res)",
        f"binder chain {','.join(binder_chains) or 'NONE - ' + kind}",
        f"epitope {n_epi} res" if n_epi else "UNCONSTRAINED arm - no epitope by design",
        f"designed {n_des} res" if n_des else "",
    ]
    return [b for b in bits if b]


def show_arm(i=None):
    if not ARMS:
        print(f"no structures under {CHECKED}/*/binder.cif - run check_all.sh first")
        return
    if i is not None:
        _state["i"] = i % len(ARMS)
    name, _ = ARMS[_state["i"]]
    cmd.disable("all")
    cmd.enable(name)
    caption = _style(name)
    cmd.orient(name)
    cmd.wizard("message", [f"[{_state['i'] + 1}/{len(ARMS)}]  " + caption[0]] + caption[1:])
    print(f"[{_state['i'] + 1}/{len(ARMS)}] " + "   |   ".join(caption))


def next_arm():
    _state["i"] = (_state["i"] + 1) % len(ARMS)
    show_arm()


def prev_arm():
    _state["i"] = (_state["i"] - 1) % len(ARMS)
    show_arm()


def zoom_epitope():
    name = ARMS[_state["i"]][0]
    if cmd.count_atoms(f"{name} and ({EPITOPE_SEL})"):
        cmd.zoom(f"{name} and ({EPITOPE_SEL})", buffer=8)
    elif cmd.count_atoms(f"{name} and ({DESIGNED_SEL})"):
        cmd.zoom(f"{name} and ({DESIGNED_SEL})", buffer=8)
    else:
        print("this arm has neither an epitope nor a designed chain to zoom on")


def zoom_all():
    cmd.orient(ARMS[_state["i"]][0])


def toggle_surface():
    _state["surface"] = not _state["surface"]
    show_arm()


def toggle_sticks():
    _state["sticks"] = not _state["sticks"]
    show_arm()


def render_all(outdir=None, width=1400, height=1050, dpi=150):
    """Write one PNG per arm - handy for flipping through them outside PyMOL,
    or for pasting into the method summary. Call it from the PyMOL prompt."""
    outdir = outdir or os.path.join(BASE, "run", "checked_png")
    os.makedirs(outdir, exist_ok=True)
    cmd.set("ray_opaque_background", 0)
    for i in range(len(ARMS)):
        show_arm(i)
        cmd.wizard()            # clear the on-screen caption so it is not burned in
        out = os.path.join(outdir, f"{i + 1:02d}_{ARMS[i][0]}.png")
        cmd.png(out, width=width, height=height, dpi=dpi, ray=1)
        print("wrote", out)
    show_arm(0)


# ---------------------------------------------------------------- set-up
def _load():
    cmd.reinitialize()
    for name, path in ARMS:
        cmd.load(path, name)
    cmd.hide("everything")
    cmd.bg_color("white")
    cmd.set("cartoon_transparency", 0.0)
    cmd.set("ray_shadows", 0)
    cmd.set("antialias", 2)
    cmd.set("stick_radius", 0.18)
    cmd.set("surface_quality", 0)
    print(f"loaded {len(ARMS)} arms from {CHECKED}")


def _init():
    cmd.set_key("right", next_arm)
    cmd.set_key("left", prev_arm)
    cmd.set_key("up", zoom_epitope)
    cmd.set_key("down", zoom_all)
    cmd.set_key("F1", toggle_surface)
    cmd.set_key("F2", toggle_sticks)

    # also as typed commands, since set_key needs the GUI focus
    cmd.extend("next_arm", next_arm)
    cmd.extend("prev_arm", prev_arm)
    cmd.extend("show_arm", show_arm)
    cmd.extend("zoom_epitope", zoom_epitope)
    cmd.extend("render_all", render_all)
    cmd.extend("set_dir", set_dir)

    if not BASE:
        print("=" * 72)
        print("Could not find a binderdesign directory containing run/checked.")
        print("PyMOL's working directory is:", os.getcwd())
        print("")
        print("Point it at the right place from the PyMOL prompt:")
        print("  set_dir C:/Julius_SSD/Stanford/Stanford_4_SeniorYear/Stanford_4_1_Autumn"
              "/CS279/FinalProject/binderdesign_2")
        print("")
        print("or start PyMOL from that directory, or set BINDERDESIGN_DIR before launch.")
        print("=" * 72)
        return

    _load()
    print("right/left = next/prev   up = zoom epitope   down = zoom all   "
          "F1 = surface   F2 = sticks")
    print("or type:  next_arm / prev_arm / show_arm 12 / render_all / set_dir <path>")
    show_arm(0)


_init()
