# Writes the data tables of larp-shader's rules by hash in their C++ form:
# src/shader/emit/by_hash_tables.inc from emit/by_hash/*.rs and
# src/shader/emit/sites_table.inc from emit/sites/table.rs. The Rust files are
# data only (lists of numbers and struct literals, most lines a comment that
# says what in the console code an entry is for); each line is carried over as
# it stands, comments included, with the literals respelled.
#
# The data files are read only from the released larp source: a checkout of
# larp at RELEASE (the submodule third_party/larp) whose emit folder has no
# change and no file of its own. Anything else is refused, so that a table
# never carries an entry the released source does not have.
# Usage: python tools/shader-rules.py third_party/larp/crates/larp-shader/src/emit src/shader/emit [series]
#
# With `series` (patches/rust/series.release), the hunks of LarpCity Neo's patches listed there that change
# the data files read here (emit/by_hash/*.rs, emit/sites/table.rs) are applied, in the series' order, to a
# copy of the released folder first, so the tables are the patched release's (today only upstream/0103's ten
# lane-pair rows of by_hash/whole.rs). Hunks on other files are not looked at.
import re
import subprocess
import sys

RELEASE = "06c7b8573e2062678a3f8ee3e463ee9abffc2d48"

src, out = sys.argv[1], sys.argv[2]
series = sys.argv[3] if len(sys.argv) > 3 else None


def released(folder):
    """Why `folder` is not the released source's, or None if it is."""

    def git(*args):
        return subprocess.run(["git", "-C", folder, *args], capture_output=True, text=True)

    # The checkout's own top must hold the emit folder where larp has it: a folder
    # inside another repository answers with that repository's commit and path.
    head, prefix = git("rev-parse", "HEAD"), git("rev-parse", "--show-prefix")
    if head.returncode or prefix.returncode:
        return "not a git checkout"
    if head.stdout.strip() != RELEASE:
        return f"its checkout is at {head.stdout.strip()[:8]}, not {RELEASE[:8]}"
    if prefix.stdout.strip().rstrip("/") != "crates/larp-shader/src/emit":
        return "not crates/larp-shader/src/emit of a larp checkout"
    changed = git("status", "--porcelain", "--untracked-files=all", "--ignored", "--", ".")
    if changed.returncode or changed.stdout.strip():
        return "it has files that are changed or not the release's"
    return None


if why := released(src):
    sys.exit(f"shader-rules: {src} is not the released larp source ({why}); nothing written")

if series:
    import os, shutil, tempfile

    copy = tempfile.TemporaryDirectory(prefix="shader-rules-")
    emit = os.path.join(copy.name, "crates", "larp-shader", "src", "emit")
    shutil.copytree(src, emit)
    here = os.path.dirname(os.path.abspath(series))
    for entry in open(series, encoding="utf-8").read().splitlines():
        entry = entry.strip()
        if not entry or entry.startswith("#"):
            continue
        done = subprocess.run(
            ["git", "apply", "-p1",
             "--include=crates/larp-shader/src/emit/by_hash/*",
             "--include=crates/larp-shader/src/emit/sites/table.rs",
             os.path.join(here, entry)],
            cwd=copy.name, capture_output=True, text=True)
        if done.returncode:
            sys.exit(f"shader-rules: {entry} does not apply to the data files: {done.stderr.strip()}; nothing written")
    src = emit


def split(line):
    """Code and comment of a line (no string in these files holds `//`)."""
    at = line.find("//")
    return (line, "") if at < 0 else (line[:at], line[at:])


def numbers(code):
    return re.sub(r"0x[0-9a-fA-F_]+", lambda m: m.group(0).replace("_", "'"), code)


def read(name):
    return open(f"{src}/{name}", encoding="utf-8").read().splitlines()


def name_of(rust):
    return "k" + rust.title().replace("_", "")


def plain_list(file, decl, row=lambda code: code):
    """A file that is one `&[ ... ]` of rows."""
    lines = []
    for line in read(file):
        code, comment = split(line)
        if code.strip() == "&[":
            code = f"inline constexpr {decl}[] = {{"
        elif code.strip() == "]":
            code = "};"
        else:
            code = row(numbers(code))
        lines.append((code + comment).rstrip())
    return lines


def pair_row(code):
    return re.sub(r"\((.*)\),", r"{\1},", code)


def code_table():
    """code.rs, with the word lists an entry holds inline hoisted above the table."""
    lines, lists, table = [], [], []
    inline, n, opened = None, 0, False
    for line in read("by_hash/code.rs"):
        code, comment = split(line)
        s = code.strip()
        into = table if opened else lines
        if inline is not None:
            if s == "],":
                lists += inline + ["};"]
                inline = None
            else:
                inline.append((numbers(code) + comment).rstrip()[8:])
            continue
        if s in ("{", "}"):
            continue
        m = re.match(r"const (\w+): &\[u32\] = &\[", s)
        if m:
            code = f"inline constexpr u32 {name_of(m.group(1))}[] = {{"
        elif s == "];":
            code = "};"
        elif s == "&[":
            opened = True
            into = table
            code = "inline constexpr Code kCode[] = {"
        elif s == "]":
            code = "};"
        elif s == "Code {":
            code = code.replace("Code {", "Code{")
        elif s == "words: &[":
            inline = [f"inline constexpr u32 kCodeWords{n}[] = {{"]
            code = code.replace("words: &[", f".words = kCodeWords{n},")
            n += 1
        elif m := re.match(r"words: (\w+),", s):
            code = code.replace(s, f".words = {name_of(m.group(1))},")
        elif m := re.match(r"(\w+): (.*)", s):
            code = numbers(code.replace(s, f".{m.group(1)} = {m.group(2)}"))
        into.append((numbers(code) + comment).rstrip())
    return lines + lists + table


def structs(code):
    """A line of struct literals (rules.rs, sites/table.rs)."""
    code = numbers(code)
    code = re.sub(r"Tmin::Const\(([0-9.]+)\)", r"Tmin::constant(\1f)", code)
    code = re.sub(r"Tmin::Reg \{ reg: (\w+), test: ([\w']+) \}", r"Tmin::in_reg(\1, \2)", code)
    code = code.replace("u32::MAX", "0xFFFF'FFFF")
    code = re.sub(r"Commit::Eq\(([\w']+)\)", r"Commit::eq(\1)", code)
    code = re.sub(r"Commit::Ne\(([\w']+)\)", r"Commit::ne(\1)", code)
    code = re.sub(r"\((\w+), ((?:Meaning|Field)::\w+)\)", r"{\1, \2}", code)
    code = re.sub(r"Reg::S\((\d+)\)", r"ir::Reg::s(\1)", code)
    code = re.sub(r"Reg::V\((\d+)\)", r"ir::Reg::v(\1)", code)
    code = re.sub(r"\b[A-Z]+(?:_[A-Z]+)+\b", lambda m: name_of(m.group(0)), code)
    code = code.replace("Some(Body {", "Body{").replace("}),", "},")
    code = re.sub(r"Some\(([\w']+)\)", r"\1", code)
    code = re.sub(r"\bNone\b", "std::nullopt", code)
    code = re.sub(r"^(\s*)(\w+): ", r"\1.\2 = ", code)
    code = code.replace("&[", "{").replace("[", "{").replace("]", "}")
    code = re.sub(r"\b(Entry|Site|Rules|Unread) \{", r"\1{", code)
    return code


def struct_table(file, decl, row=lambda code: code):
    lines = []
    for line in read(file):
        code, comment = split(line)
        if code.rstrip() == "&[":
            code = f"inline constexpr {decl}[] = {{"
        elif code.rstrip() == "]":
            code = "};"
        else:
            code = row(structs(code))
        lines.append((code + comment).rstrip())
    return lines


def rules_row(code):
    # (key, "name", Rules { .. }) rows.
    if code.strip() == "(":
        return code.replace("(", "{")
    if code.strip() == "),":
        return code.replace("),", "},")
    return code


head = "// C++ form written by tools/shader-rules.py from larp-shader's {}; do not edit.\n"
parts = [head.format("emit/by_hash/*.rs")]
for file, decl, row in [
    ("defrag_scan", "u32 kDefragScan", None),
    ("code", None, None),
    ("rules", "Row kTable", None),
    ("whole", "Whole kWhole", pair_row),
    ("idle_lds_reads", "u64 kIdleLdsReads", None),
    ("alike", "u64 kAlike", None),
    ("half_wave_lds", "u64 kHalfWaveLds", None),
    ("batched_lane_reads", "u64 kBatchedLaneReads", None),
    ("counted_views", "u64 kCountedViews", None),
    ("chosen_samplers", "u64 kChosenSamplers", None),
    ("own_barriers", "OwnBarriers kOwnBarriers", pair_row),
    ("ordered_views", "u64 kOrderedViews", None),
    ("exchanged_adds", "u64 kExchangedAdds", None),
    ("stripped_gone", "u64 kStrippedGone", None),
]:
    parts.append(f"// by_hash/{file}.rs")
    if file == "code":
        parts += code_table()
    elif file == "rules":
        parts += struct_table("by_hash/rules.rs", decl, rules_row)
    else:
        parts += plain_list(f"by_hash/{file}.rs", decl, row or (lambda code: code))
    parts.append("")
open(f"{out}/by_hash_tables.inc", "w", encoding="utf-8", newline="\n").write("\n".join(parts))

parts = [head.format("emit/sites/table.rs")] + struct_table("sites/table.rs", "Entry kTable")
open(f"{out}/sites_table.inc", "w", encoding="utf-8", newline="\n").write("\n".join(parts) + "\n")
