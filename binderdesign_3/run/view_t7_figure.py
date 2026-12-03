"""view_t7_figure.py - t7 figure: two designs per arm, plus the known complexes.

    cd $BG_DIR/binderdesign_3
    pymol run/view_t7_figure.py                 # interactive slide show
    T7FIG_SAVE=1 pymol -cq run/view_t7_figure.py   # headless, writes run/figure/png/*.png

Keys:  right / left  next / previous slide
       up            zoom the epitope          down   back to the shared view
       F2            toggle epitope sticks
       F3            jump to this arm's reference complex, and back

WHY THIS IS NOT view_checked.py
-------------------------------
view_checked.py reads `boltzgen check`'s B-factor encoding (100 designed, 80 binding) and
so never has to guess which chain is which. THAT TRICK DOES NOT WORK HERE. These CIFs come
out of the rescorer via res.complex.to_mmcif(), so the B-factor column is ESMFold2's, not
BoltzGen's, and it carries no design/binding annotation at all. Chains and epitope residues
are therefore named explicitly below - and asserted on load, because a silent chain mix-up
would colour the binder as the target and nothing on screen would look wrong.

THE EPITOPE RESIDUE NUMBERS ARE NOT THE ONES IN binder.yaml
-----------------------------------------------------------
binder.yaml lists hotspots in target.cif numbering, 1..193, which is the RESOLVED part of
3DI3 chain B. These CIFs hold the 219-residue UniProt construct (P16871-1 Glu21-Asp239).
cif index 1 is UniProt 37, the construct starts at UniProt 21, so the shift is +16. That
offset is DERIVED from residue_map.csv at run time rather than hardcoded, and the mapped
residue names are printed at startup so a wrong mapping is visible immediately. Checked
offline against construct.fasta: all 28 hotspots across the three arms map to the residue
the map says they should, so the il7_site line must read 81L 82I 83G 102D 104T 138K 139Y
191H 192Y 193F. Anything else means the map or the construct changed.

The reference complexes get their epitope from CONTACT instead - residues within 5 A of the
partner chains, the same criterion make_epitope_targets.py used to define the arms. Mapping
three different crystals' author numbering into one scheme would be three more chances to
be quietly wrong, and the contact calculation is what the numbers meant in the first place.

ONE SHARED VIEW
---------------
Every object is superposed on the first design's target chain and every slide is rendered
from one stored view matrix. Per-slide cmd.orient() would point the target a different way
in each panel, and the whole purpose of the figure - comparing where four arms bind - would
be lost.
"""
import csv
import glob
import os
import re
import sys

from pymol import cmd

# WHERE AM I. PyMOL's `run` does not hand the script a usable __file__: from the GUI prompt
# it is a bare filename, and abspath() then resolves it against PyMOL's OWN directory - the
# first attempt went looking for the residue map under
# C:\...\Schrodinger\PyMOL2\lib\targets\targets_out\. So the project root is FOUND rather
# than assumed: walk up from every plausible starting point until the residue map appears.
MARKER = os.path.join("targets", "targets_out", "t7_il_7r", "residue_map.csv")


def _project_root():
    env = os.environ.get("T7FIG_ROOT")
    if env:
        return os.path.abspath(os.path.expanduser(env))

    starts = []
    for name in ("__file__", "__script__"):          # PyMOL sets __script__ for `run`
        val = globals().get(name)
        if val:
            d = os.path.dirname(os.path.abspath(val))
            if os.path.isdir(d) and d not in starts:
                starts.append(d)
    for d in (os.getcwd(), sys.path[0] if sys.path else ""):
        if d and os.path.isdir(d) and d not in starts:
            starts.append(d)

    for start in starts:
        d = start
        for _ in range(6):
            if os.path.exists(os.path.join(d, MARKER)):
                return d
            parent = os.path.dirname(d)
            if parent == d:
                break
            d = parent

    raise SystemExit(
        "cannot find the project root (the directory that holds targets/targets_out/).\n"
        "Looked upward from:\n  " + "\n  ".join(starts) + "\n\n"
        "Launch it one of these ways instead:\n"
        "  pymol /full/path/to/FinalProject/binderdesign_3/run/view_t7_figure.py\n"
        "or, from the PyMOL prompt:\n"
        "  PyMOL> cd C:/Julius_SSD/.../CS279/FinalProject/binderdesign_3\n"
        "  PyMOL> run run/view_t7_figure.py\n"
        "or set T7FIG_ROOT to the FinalProject directory before starting PyMOL.")


ROOT = _project_root()
HERE = os.path.join(ROOT, "binderdesign_3", "run")


def _p(*parts):
    return os.path.normpath(os.path.join(HERE, *parts))


def _env_path(var, default):
    """Env override, resolved against the script's directory when relative.

    Without this, T7FIG_CIFS=figure20/cifs resolves against PyMOL's working directory, which
    is wherever you happened to launch from - usually not the same place.
    """
    v = os.environ.get(var)
    if not v:
        return default
    return v if os.path.isabs(v) else _p(v)


# SEVERAL FIGURE SETS CAN COEXIST. Everything hangs off one directory: point T7FIG_CIFS at
# <set>/cifs and the ranking and PNG output follow it, so figure/ (the two-per-arm panel
# figure) and figure20/ (all twenty submitted designs) never overwrite each other.
CIF_DIR = _env_path("T7FIG_CIFS", _p("figure", "cifs"))
BASE = os.path.dirname(os.path.abspath(CIF_DIR))


def _find_scores():
    """Prefer the complete ranking, fall back to the partial one, and SAY WHICH.

    ranked_final.csv covers all 10,000 designs; ranked_all.csv covers only the 8,600 scored
    before the recovered chunks landed. A set built from the partial ranking is fine, but it
    must not be mistaken for the final one later.
    """
    override = os.environ.get("T7FIG_SCORES")
    if override:
        return override if os.path.isabs(override) else _p(override)
    for name in ("ranked_final.csv", "ranked_all.csv"):
        path = os.path.join(BASE, name)
        if os.path.exists(path):
            return path
    return os.path.join(BASE, "ranked_final.csv")   # reported as missing by _scores()


SCORES = _find_scores()
RESMAP = _env_path("T7FIG_RESMAP",
                   _p("..", "..", "targets", "targets_out", "t7_il_7r", "residue_map.csv"))
PNG_DIR = _env_path("T7FIG_PNG", os.path.join(BASE, "png"))

# The construct these CIFs hold: UniProt P16871-1 Glu21-Asp239, numbered 1..219.
UNIPROT_START = 21
TARGET_CHAIN = "A"
BINDER_CHAIN = "Z"

# Hotspots exactly as they appear in each arm's binder.yaml `binding:` line, in target.cif
# numbering. Expanded from the a..b ranges.
HOTSPOTS_CIF = {
    "t7_il7r_il7_site":  [65, 66, 67, 86, 88, 122, 123, 175, 176, 177],
    "t7_il7r_d1_distal": [36, 38, 39, 40, 43, 44, 45, 46, 68, 69, 70, 72, 84],
    "t7_il7r_d2_distal": [98, 99, 113, 151, 187],
    "t7_il7r_free":      [],          # unconstrained arm: no requested epitope, none shown
}

ARM_ORDER = ["t7_il7r_il7_site", "t7_il7r_d1_distal", "t7_il7r_d2_distal", "t7_il7r_free"]

ARM_LABEL = {
    "t7_il7r_il7_site":  "IL-7 cytokine site",
    "t7_il7r_d1_distal": "D1 membrane-distal (4A10 Fab epitope)",
    "t7_il7r_d2_distal": "D2 membrane-distal (2B8 Fab epitope)",
    "t7_il7r_free":      "unconstrained",
}

BINDER_COLOR = {
    "t7_il7r_il7_site":  "skyblue",
    "t7_il7r_d1_distal": "palegreen",
    "t7_il7r_d2_distal": "lightpink",
    "t7_il7r_free":      "paleyellow",
}

TARGET_COLOR = "grey70"
EPITOPE_COLOR = "orange"
PARTNER_COLOR = "deepteal"

# Known complexes, one per epitope arm. Paths are local - nothing here is copied from the
# cluster. partners is what the arm was defined against in make_epitope_targets.py.
REFERENCES = {
    "t7_il7r_il7_site": dict(
        path=_p("..", "..", "targets", "targets_out", "raw", "3DI3.cif"),
        pdb="3DI3", chain="B", partners=["A"], partner_name="IL-7 (cytokine)"),
    "t7_il7r_d1_distal": dict(
        path=_p("..", "refstruct", "cache", "6P50.cif"),
        pdb="6P50", chain="C", partners=["H", "L"], partner_name="anti-IL-7R 4A10 Fab"),
    "t7_il7r_d2_distal": dict(
        path=_p("..", "refstruct", "cache", "6P67.cif"),
        pdb="6P67", chain="K", partners=["A", "B"], partner_name="anti-IL-7R 2B8 Fab"),
}

# A design scoring below this is treated as the negative control and sorted to the end.
NEGATIVE_BELOW = 0.30

# How many designs to show per arm. 2 gives the tight figure layout; set T7FIG_PER_ARM=99 to
# browse every staged design, which is what you want when reviewing a whole submitted set.
PER_ARM = int(os.environ.get("T7FIG_PER_ARM", "2"))

SLIDES = []
VIEW = None
_state = {"i": 0, "sticks": True, "return_to": None}


# ----------------------------------------------------------------------------- inputs
def _epitope_resi():
    """{arm: ([resi in construct numbering], [(resi, resname)])}, derived from residue_map.csv."""
    if not os.path.exists(RESMAP):
        raise SystemExit(f"no residue map at {RESMAP}\n"
                         f"set T7FIG_RESMAP to targets/targets_out/t7_il_7r/residue_map.csv")
    uni = {}
    with open(RESMAP, newline="") as fh:
        for r in csv.DictReader(fh):
            uni[int(r["new_index"])] = (int(r["uniprot_pos"]), r["resname"])

    out = {}
    for arm, hotspots in HOTSPOTS_CIF.items():
        pairs = []
        for h in hotspots:
            if h not in uni:
                print(f"[warn] {arm}: target.cif index {h} is not in the residue map; skipped")
                continue
            upos, name = uni[h]
            pairs.append((upos - UNIPROT_START + 1, name))
        out[arm] = pairs
    return out


def _scores():
    """{design_id: row} for track 7 from ranked_final.csv."""
    if not os.path.exists(SCORES):
        raise SystemExit(f"no scores at {SCORES}\n"
                         f"copy ranked_final.csv there, or set T7FIG_SCORES")
    out = {}
    with open(SCORES, newline="") as fh:
        for r in csv.DictReader(fh):
            try:
                if int(r["track"]) != 7:
                    continue
            except (KeyError, ValueError):
                continue
            out[r["design_id"]] = r
    return out


def _design_files():
    """[(design_id, arm, path)] for every CIF in CIF_DIR, colons restored."""
    pat = re.compile(r"^t(\d+)_(.+)_s(\d+)\.cif$", re.IGNORECASE)
    found = []
    for path in sorted(glob.glob(os.path.join(CIF_DIR, "*.cif"))):
        m = pat.match(os.path.basename(path))
        if not m:
            print(f"[warn] unparsable name, skipped: {os.path.basename(path)}")
            continue
        # The staging step replaced ':' with '-' so the files could live on Windows.
        # arm names contain '_' but never '-', so splitting on '-' recovers the id.
        stem = m.group(2)
        parts = stem.split("-")
        if len(parts) != 3:
            print(f"[warn] expected arm-chunk-id, got {stem!r}; skipped")
            continue
        found.append((":".join(parts), parts[0], path))
    return found


# ----------------------------------------------------------------------------- styling
def _assert_chains(name, want):
    have = set(cmd.get_chains(name))
    missing = [c for c in want if c not in have]
    if missing:
        raise SystemExit(
            f"{name}: expected chain(s) {missing} but the object has {sorted(have)}.\n"
            f"Colouring on the wrong chain would look fine and be wrong, so this stops here.")


def _style_design(name, arm, epi):
    _assert_chains(name, [TARGET_CHAIN, BINDER_CHAIN])
    cmd.hide("everything", name)
    cmd.show("cartoon", f"{name} and polymer")
    cmd.color(TARGET_COLOR, f"{name} and chain {TARGET_CHAIN}")
    cmd.color(BINDER_COLOR[arm], f"{name} and chain {BINDER_CHAIN}")

    resi = "+".join(str(i) for i, _ in epi)
    if resi:
        sel = f"{name} and chain {TARGET_CHAIN} and resi {resi}"
        cmd.color(EPITOPE_COLOR, sel)
        cmd.show("sticks", f"({sel}) and not (name C+N+O)")
        cmd.set("stick_radius", 0.18, name)


def _style_reference(name, ref):
    want = [ref["chain"]] + list(ref["partners"])
    _assert_chains(name, want)
    cmd.hide("everything", name)
    cmd.show("cartoon", f"{name} and polymer")
    cmd.color(TARGET_COLOR, f"{name} and chain {ref['chain']}")
    for c in ref["partners"]:
        cmd.color(PARTNER_COLOR, f"{name} and chain {c}")

    # Epitope by contact, the same 5 A heavy-atom criterion that defined the arms.
    partners = "+".join(ref["partners"])
    sel = (f"byres ({name} and chain {ref['chain']} and polymer "
           f"within 5 of ({name} and chain {partners} and polymer))")
    cmd.select("_epi", sel)
    if cmd.count_atoms("_epi"):
        cmd.color(EPITOPE_COLOR, "_epi")
        cmd.show("sticks", "(_epi) and not (name C+N+O)")
        cmd.set("stick_radius", 0.18, name)
    cmd.delete("_epi")


# ----------------------------------------------------------------------------- build
def build():
    global VIEW
    epi_by_arm = _epitope_resi()
    scores = _scores()
    designs = _design_files()

    if not designs:
        raise SystemExit(f"no CIFs in {CIF_DIR}\n"
                         f"stage them on beocat (names must have ':' replaced by '-') and copy.")

    print(f"=== project root {ROOT}")
    print(f"=== {len(designs)} design CIF(s) in {CIF_DIR}")
    tag = os.path.basename(SCORES)
    print(f"=== scores from {tag}"
          + ("" if tag == "ranked_final.csv" else
             "   [PARTIAL - the recovered chunks are not in this ranking]"))
    for arm in ARM_ORDER:
        pairs = epi_by_arm[arm]
        if pairs:
            shown = ", ".join(f"{i}{n.title()}" for i, n in pairs)
            print(f"=== {arm}: epitope -> {shown}")
        else:
            print(f"=== {arm}: no requested epitope (unconstrained arm)")

    # Group designs by arm, best dmin first; anything very low is a negative control.
    by_arm, negatives = {}, []
    for design_id, arm, path in designs:
        row = scores.get(design_id)
        if row is None:
            print(f"[warn] {design_id} has no row in {os.path.basename(SCORES)}; skipped")
            continue
        dmin = float(row["dmin_mean"])
        (negatives if dmin < NEGATIVE_BELOW else by_arm.setdefault(arm, [])).append(
            (dmin, design_id, arm, path, row))
    for arm in by_arm:
        by_arm[arm].sort(key=lambda t: -t[0])

    # Overall rank by dmin across every staged design, so a caption says where this one sits
    # in the set as a whole and not just within its arm. Slides stay grouped by arm because
    # that is the useful browsing order; the rank carries the ranking information.
    flat = sorted((t for items in by_arm.values() for t in items), key=lambda t: -t[0])
    RANK = {t[1]: i for i, t in enumerate(flat, 1)}

    anchor = None
    n = 0

    def _load_design(dmin, design_id, arm, path, row, tag):
        nonlocal anchor, n
        n += 1
        name = f"{n:02d}_{tag}"
        cmd.load(path, name)
        _style_design(name, arm, epi_by_arm[arm])
        if anchor is None:
            anchor = name
        else:
            rms = cmd.align(f"{name} and chain {TARGET_CHAIN} and polymer",
                            f"{anchor} and chain {TARGET_CHAIN} and polymer")[0]
            if rms > 2.0:
                print(f"[warn] {name}: target aligned to anchor at {rms:.2f} A - unexpected, "
                      f"both should be the same 219-residue construct")
        SLIDES.append(dict(
            name=name, kind="design", arm=arm,
            epi_sel=(f"{name} and chain {TARGET_CHAIN} and resi "
                     + "+".join(str(i) for i, _ in epi_by_arm[arm]))
                    if epi_by_arm[arm] else "",
            caption=[
                f"{ARM_LABEL[arm]}   [{arm}]",
                (f"#{RANK[design_id]} of {len(RANK)} by ipSAE   " if design_id in RANK else "")
                + design_id,
                f"ipSAE dmin {dmin:.4f}   dmax {float(row['dmax_mean']):.4f}   "
                f"gap {float(row['gap']):.4f}   binder {row.get('binder_len', '?')} aa",
            ]))

    for arm in ARM_ORDER:
        for item in by_arm.get(arm, [])[:PER_ARM]:
            _load_design(*item, tag=arm.replace("t7_il7r_", ""))

        ref = REFERENCES.get(arm)
        if ref is None or not os.path.exists(ref["path"]):
            if ref is not None:
                print(f"[warn] missing reference {ref['path']}")
            continue
        n += 1
        name = f"{n:02d}_ref_{ref['pdb']}"
        cmd.load(ref["path"], name)
        # KEEP ONLY THE ONE COPY THIS ARM WAS DEFINED AGAINST. 6P67 holds FOUR copies of the
        # complex in the asymmetric unit - Fab heavy A/C/E/H, Fab light B/D/F/L, receptor
        # G/I/J/K - plus glycan chains M/N/O, 15 chains in all. show("cartoon", polymer)
        # draws every one of them, so the panel came out as a pile of unrelated Fabs in the
        # default colour. make_epitope_targets.py used K vs A,B specifically (checked: A and
        # B contact 14 and 12 residues of K, every other chain contacts 1, so A+B really are
        # K's cognate Fab and the rest is crystal packing). 3DI3 and 6P50 are single-copy and
        # unaffected, but the same removal drops their NAG chains, which is also wanted.
        keep = "+".join([ref["chain"]] + list(ref["partners"]))
        before = len(cmd.get_chains(name))
        cmd.remove(f"{name} and not (polymer and chain {keep})")
        after = cmd.get_chains(name)
        if before > len(after):
            print(f"=== {ref['pdb']}: kept {len(after)} of {before} chains ({'+'.join(after)})")
        _style_reference(name, ref)
        if anchor is not None:
            rms = cmd.align(f"{name} and chain {ref['chain']} and polymer",
                            f"{anchor} and chain {TARGET_CHAIN} and polymer")[0]
            print(f"=== {ref['pdb']} chain {ref['chain']} aligned to the design target "
                  f"at {rms:.2f} A")
        partners = "+".join(ref["partners"])
        SLIDES.append(dict(
            name=name, kind="ref", arm=arm,
            epi_sel=(f"byres ({name} and chain {ref['chain']} and polymer "
                     f"within 5 of ({name} and chain {partners} and polymer))"),
            caption=[
                f"{ARM_LABEL[arm]}   -   KNOWN COMPLEX",
                f"{ref['pdb']} chain {ref['chain']} + {ref['partner_name']} "
                f"(chain {'/'.join(ref['partners'])})",
                "epitope shown is contact-derived, 5 A heavy atom",
            ]))

    for item in sorted(negatives, key=lambda t: t[0]):
        _load_design(*item, tag="negative")
        SLIDES[-1]["caption"][0] = "NEGATIVE CONTROL   " + SLIDES[-1]["caption"][0]

    if not SLIDES:
        raise SystemExit("nothing to show - every CIF was skipped, see the warnings above")

    cmd.bg_color("white")
    cmd.set("ray_opaque_background", 1)
    cmd.set("cartoon_transparency", 0.0)
    cmd.set("ray_shadows", 0)
    cmd.set("antialias", 2)
    cmd.set("orthoscopic", 1)

    cmd.disable("all")
    cmd.enable(anchor)
    cmd.orient(f"{anchor} and polymer")
    cmd.zoom(f"{anchor} and polymer", buffer=3)
    VIEW = cmd.get_view()
    print(f"=== {len(SLIDES)} slides built")


# ----------------------------------------------------------------------------- navigate
def show(i=None):
    if i is not None:
        _state["i"] = i % len(SLIDES)
    s = SLIDES[_state["i"]]
    cmd.disable("all")
    cmd.enable(s["name"])
    cmd.set_view(VIEW)
    head = f"[{_state['i'] + 1}/{len(SLIDES)}]  " + s["caption"][0]
    cmd.wizard("message", [head] + s["caption"][1:])


def next_slide():
    _state["i"] = (_state["i"] + 1) % len(SLIDES)
    show()


def prev_slide():
    _state["i"] = (_state["i"] - 1) % len(SLIDES)
    show()


def zoom_epitope():
    s = SLIDES[_state["i"]]
    if s["epi_sel"] and cmd.count_atoms(s["epi_sel"]):
        cmd.zoom(s["epi_sel"], buffer=8)
    else:
        print("this slide has no epitope to zoom (unconstrained arm)")


def zoom_all():
    cmd.set_view(VIEW)


def toggle_sticks():
    _state["sticks"] = not _state["sticks"]
    for s in SLIDES:
        if not s["epi_sel"]:
            continue
        sel = f"({s['epi_sel']}) and not (name C+N+O)"
        (cmd.show if _state["sticks"] else cmd.hide)("sticks", sel)
    show()


def toggle_reference():
    """Jump to this arm's known complex, and back to where you were."""
    if _state["return_to"] is not None:
        show(_state["return_to"])
        _state["return_to"] = None
        return
    arm = SLIDES[_state["i"]]["arm"]
    for j, s in enumerate(SLIDES):
        if s["arm"] == arm and s["kind"] == "ref":
            _state["return_to"] = _state["i"]
            show(j)
            return
    print(f"no reference complex for {arm}")


# ----------------------------------------------------------------------------- render
def save_all(width=1800, height=1350, dpi=300):
    """Render every slide from the shared view. Works headless under `pymol -cq`."""
    os.makedirs(PNG_DIR, exist_ok=True)
    for i, s in enumerate(SLIDES):
        show(i)
        cmd.wizard()                      # no caption burned into the image
        cmd.set_view(VIEW)
        # Ray first, then write the buffer. cmd.png(..., ray=1) is deferred to the next
        # redraw in the GUI, which silently yields a viewport-resolution screenshot - or a
        # blank file - instead of the 1800x1350 render. Explicit ray + sync avoids that.
        cmd.ray(width, height)
        cmd.sync()
        out = os.path.join(PNG_DIR, f"{s['name']}.png")
        cmd.png(out, dpi=dpi)
        cmd.sync()
        size = os.path.getsize(out) if os.path.exists(out) else 0
        print(f"wrote {out}  ({size // 1024} KB)" if size
              else f"[warn] {out} was not written")
    show(0)
    print(f"=== {len(SLIDES)} png(s) in {PNG_DIR}")


build()
show(0)

cmd.set_key("right", next_slide)
cmd.set_key("left", prev_slide)
cmd.set_key("up", zoom_epitope)
cmd.set_key("down", zoom_all)
cmd.set_key("F2", toggle_sticks)
cmd.set_key("F3", toggle_reference)

print(__doc__.split("WHY THIS IS NOT")[0].strip())
print("commands: next_slide() prev_slide() show(i) zoom_epitope() zoom_all() save_all()")

if os.environ.get("T7FIG_SAVE") == "1":
    save_all()
    cmd.quit()
