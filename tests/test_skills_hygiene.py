"""Iron Law neutrality, stdlib-only, SKILL.md budget, packaging, Doc-vs-CLI & cross-template parity tests."""

from __future__ import annotations

import ast
from pathlib import Path
import re
import shlex
import sys
import unittest
import xml.etree.ElementTree as ET

REPO_ROOT = Path(__file__).resolve().parent.parent
if str(REPO_ROOT) not in sys.path:
    sys.path.insert(0, str(REPO_ROOT))

from kaze_kit import cli as kit_cli  # noqa: E402

# Iron Law: zero model names, hostnames, unrelated tool names, or user paths in kaze-skills.
FORBIDDEN_PATTERNS = [
    re.compile(r"\bqwen[0-9]", re.IGNORECASE),
    re.compile(r"\bling-?3", re.IGNORECASE),
    re.compile(r"\bdeepseek", re.IGNORECASE),
    re.compile(r"\bkimi-?k", re.IGNORECASE),
    re.compile(r"\bRTX\s*4090\b", re.IGNORECASE),
    re.compile(r"\bserver-gb10\b", re.IGNORECASE),
    re.compile(r"/home/[a-zA-Z0-9_-]+/"),
    re.compile(r"C:\\Users\\|D:\\Devhub\\", re.IGNORECASE),
    re.compile(r"\bfeat/lowbit-spec\b"),
    re.compile(r"\boptctl\b"),
    re.compile(r"\bhmz\b"),
    re.compile(r"\bpegainfer\b", re.IGNORECASE),
    re.compile(r"\bncu-report-skill\b"),
    re.compile(r"\bkaze-site\b"),
    re.compile(r"\bkernelwiki\b|\bKAZE_KERNEL_KB\b", re.IGNORECASE),
    re.compile(r"\bkern[-_](?:edge|core)\b", re.IGNORECASE),
]

SKILL_LINE_BUDGETS = {
    "kaze-bringup": 200,
    "kaze-roofline": 180,
    "kaze-optimize": 200,
    "kaze-explore": 200,
}

REL_LINK_RE = re.compile(r"\]\(\./([^)#]+)\)")
CODE_BLOCK_RE = re.compile(r"```(?:bash|sh)?\n(.*?)```", re.DOTALL)
INLINE_KAZE_KIT_RE = re.compile(r"`(kaze-kit [^`\n]+)`")


def _normalize_doc_cmd_tokens(raw_cmd: str) -> list[str]:
    """Normalize placeholders in a documented `kaze-kit ...` command for parser verification."""
    # Strip trailing shell redirections or comments outside quotes
    cmd = raw_cmd.split(" > ", 1)[0].split(" #", 1)[0].strip()
    tokens = shlex.split(cmd)
    if not tokens or tokens[0] != "kaze-kit":
        return []
    out: list[str] = []
    i = 1
    while i < len(tokens):
        tok = tokens[i]
        if tok == "--":
            out.extend(tokens[i:])
            break
        if tok.startswith("[") and tok.endswith("]"):
            i += 1
            continue
        if tok == "...":
            i += 1
            continue
        # Substitute common typed placeholders so int/float/choice argparse types validate cleanly.
        if re.fullmatch(r"<[^>]+>", tok):
            prev = out[-1] if out else ""
            if prev in ("--hours", "--step-wall-ms", "--master-baseline-kl", "--kl", "--kl-limit"):
                out.append("1.0")
            elif prev in ("--top", "--epoch-landed", "--rounds", "--max-prompts", "--max-regret-1", "--wait"):
                out.append("2")
            elif prev == "--mode":
                out.append("bringup")
            elif prev == "--outcome":
                out.append("rejected")
            elif prev == "--cpu-isa":
                out.append("avx2")
            elif prev == "--gpu":
                out.append("0")
            else:
                out.append("dummy_value")
        else:
            out.append(tok)
        i += 1
    return out


class TestSkillsHygieneAndIronLaw(unittest.TestCase):
    def test_zero_git_submodules_and_self_contained_docs(self) -> None:
        self.assertFalse((REPO_ROOT / ".gitmodules").exists(), "kaze-skills must carry zero git submodules")
        self.assertEqual((REPO_ROOT / "CLAUDE.md").read_text(encoding="utf-8").strip(), "@AGENTS.md")
        self.assertTrue((REPO_ROOT / ".gitattributes").is_file())
        for probe in ("bw_bench.cu", "gemm_bench.cu", "microarch_bench.cu"):
            self.assertTrue((REPO_ROOT / "kaze_kit" / "microbench" / probe).is_file())

        # Verify visual architecture docs & valid XML vector SVGs with zero broken links
        docs_dir = REPO_ROOT / "docs"
        for doc_name in ("architecture.md", "bringup-and-optimize.md", "explore.md"):
            doc_path = docs_dir / doc_name
            self.assertTrue(doc_path.is_file(), f"Missing docs/{doc_name}")
            text = doc_path.read_text(encoding="utf-8")
            self.assertNotRegex(text, r"\bPR-[EK]\d|\bupstream_runtime_changes\b")
            for rel in REL_LINK_RE.findall(text):
                target = (doc_path.parent / rel).resolve()
                self.assertTrue(target.is_file(), f"Broken relative link `./{rel}` in docs/{doc_name}")
        for svg_name in (
            "roofline_spiral.svg",
            "optimize_pipeline.svg",
            "explore_topology.svg",
            "dual_runtime_routing.svg",
            "bringup_phases.svg",
            "explore_branch_flow.svg",
        ):
            svg_path = docs_dir / "assets" / svg_name
            self.assertTrue(svg_path.is_file(), f"Missing docs/assets/{svg_name}")
            ET.fromstring(svg_path.read_text(encoding="utf-8"))
        readme_text = (REPO_ROOT / "README.md").read_text(encoding="utf-8")
        for rel in REL_LINK_RE.findall(readme_text):
            target = (REPO_ROOT / rel).resolve()
            self.assertTrue(target.is_file(), f"Broken relative link `./{rel}` in README.md")

    def test_github_markdown_math_and_svg_hygiene(self) -> None:
        """Prevent GitHub cmark-gfm/MathJax escape failures and Mermaid foreignObject clipping."""
        md_files = (
            list((REPO_ROOT / "docs").rglob("*.md"))
            + list((REPO_ROOT / "skills").rglob("*.md"))
            + [REPO_ROOT / "README.md"]
        )
        single_line_math = re.compile(r"\$\$.+\$\$")
        text_underscore = re.compile(r"\\(?:text|mathrm|textrm|textbf|operatorname)\{[^{}]*_[^{}]*\}")
        for md in md_files:
            rel = md.relative_to(REPO_ROOT)
            text = md.read_text(encoding="utf-8")
            if md.is_relative_to(REPO_ROOT / "docs"):
                self.assertNotIn("```mermaid", text, f"Use deterministic vector SVG instead of Mermaid in {rel}")
            for lineno, line in enumerate(text.splitlines(), 1):
                self.assertIsNone(
                    single_line_math.search(line),
                    f"Single-line $$...$$ breaks GitHub MathJax escapes in {rel}:{lineno}; use multi-line $$ blocks",
                )
                self.assertIsNone(
                    text_underscore.search(line),
                    f"Underscore inside \\text{{...}} breaks GitHub MathJax in {rel}:{lineno}: {line.strip()}",
                )

    def test_packaging_and_install_sh_hygiene(self) -> None:
        pyproj = (REPO_ROOT / "pyproject.toml").read_text(encoding="utf-8")
        # PEP 639 bare `license = "Apache-2.0"` fails on setuptools 68-76.
        self.assertNotRegex(pyproj, r'(?m)^license\s*=\s*"[^"]+"')
        self.assertIn('license = {text = "Apache-2.0"}', pyproj)

        manifest_in = REPO_ROOT / "MANIFEST.in"
        self.assertTrue(manifest_in.is_file(), "MANIFEST.in required so sdist includes skills/ and install.sh")
        min_text = manifest_in.read_text(encoding="utf-8")
        self.assertIn("recursive-include skills *", min_text)
        self.assertIn("install.sh", min_text)
        self.assertIn("kaze_kit/microbench", min_text)

        install_sh = (REPO_ROOT / "install.sh").read_text(encoding="utf-8")
        m = re.search(r"SKILLS=\(([^)]+)\)", install_sh)
        self.assertIsNotNone(m, "install.sh missing SKILLS=(...) array")
        listed = sorted(m.group(1).split())
        actual = sorted(p.name for p in (REPO_ROOT / "skills").iterdir() if p.is_dir())
        self.assertEqual(listed, actual, "install.sh SKILLS array out of sync with skills/")
        # Skills must be installed BEFORE CLI install (PEP 668 resilience).
        self.assertLess(install_sh.index("SKILLS=("), install_sh.index('if [ "$INSTALL_CLI" -eq 1 ]'))

    def test_zero_crlf_line_endings(self) -> None:
        roots = [REPO_ROOT]
        for sib in ("kaze-core-template", "kaze-edge-template"):
            p = REPO_ROOT.parent / sib
            if p.is_dir():
                roots.append(p)
        crlf_hits: list[str] = []
        for root in roots:
            for f in root.rglob("*"):
                if not f.is_file() or any(
                    part in f.parts for part in ("__pycache__", ".venv", ".kaze", ".git", "build", "dist")
                ) or any(part.endswith(".egg-info") for part in f.parts) or f.name in ("PKG-INFO", "setup.cfg"):
                    continue
                if b"\r\n" in f.read_bytes():
                    crlf_hits.append(f"{root.name}/{f.relative_to(root)}")
        self.assertEqual(crlf_hits, [], f"CRLF line endings break Linux shebangs/hashes: {crlf_hits}")

    def test_pure_stdlib_imports_in_kit(self) -> None:
        stdlib = sys.stdlib_module_names
        for py_file in (REPO_ROOT / "kaze_kit").rglob("*.py"):
            tree = ast.parse(py_file.read_text(encoding="utf-8"), filename=str(py_file))
            for node in ast.walk(tree):
                if isinstance(node, ast.Import):
                    for alias in node.names:
                        top = alias.name.split(".")[0]
                        self.assertIn(top, stdlib | {"kaze_kit"}, f"Non-stdlib import `{top}` in {py_file}")
                elif isinstance(node, ast.ImportFrom) and node.level == 0 and node.module:
                    top = node.module.split(".")[0]
                    self.assertIn(top, stdlib | {"kaze_kit"}, f"Non-stdlib import `{top}` in {py_file}")

    def test_iron_law_zero_leakage(self) -> None:
        files_to_scan: list[Path] = []
        for root in (REPO_ROOT / "kaze_kit", REPO_ROOT / "skills", REPO_ROOT / "docs"):
            for f in root.rglob("*"):
                if f.is_file() and f.suffix in (".py", ".md", ".toml", ".sh", ".cu", ".c", ".h", ".svg"):
                    files_to_scan.append(f)
        for top_name in ("README.md", "AGENTS.md", "install.sh", "pyproject.toml"):
            p = REPO_ROOT / top_name
            if p.is_file():
                files_to_scan.append(p)
        for f in files_to_scan:
            text = f.read_text(encoding="utf-8", errors="replace")
            for pat in FORBIDDEN_PATTERNS:
                m = pat.search(text)
                self.assertIsNone(m, f"Iron Law violation `{pat.pattern}` in {f.relative_to(REPO_ROOT)}: {m}")

    def test_skill_line_budgets_frontmatter_and_links(self) -> None:
        skills_dir = REPO_ROOT / "skills"
        found = sorted(p.name for p in skills_dir.iterdir() if p.is_dir())
        self.assertEqual(found, sorted(SKILL_LINE_BUDGETS.keys()))

        for name, max_lines in SKILL_LINE_BUDGETS.items():
            skill_md = skills_dir / name / "SKILL.md"
            self.assertTrue(skill_md.is_file(), f"Missing {skill_md}")
            text = skill_md.read_text(encoding="utf-8")
            lines = text.splitlines()
            self.assertLessEqual(
                len(lines), max_lines, f"{name}/SKILL.md has {len(lines)} lines > budget {max_lines}"
            )
            self.assertTrue(text.startswith("---\n"), f"{name}/SKILL.md missing YAML frontmatter")
            self.assertIn(f"name: {name}\n", text)
            for rel in REL_LINK_RE.findall(text):
                target = (skills_dir / name / rel).resolve()
                self.assertTrue(target.is_file(), f"Broken relative link `./{rel}` in {name}/SKILL.md")

    def test_doc_vs_cli_commands_parse_cleanly(self) -> None:
        parser = kit_cli.build_parser()
        # Subcommands that legitimately appear as bare verb mentions in prose (not full invocations)
        bare_prose_allow = {
            ("detect",),
            ("doctor",),
            ("calibrate",),
            ("lock",),
            ("gate",),
            ("campaign",),
            ("explore",),
            ("roofline",),
            ("profile",),
            ("trace",),
            ("gate", "g0"),
            ("gate", "g1"),
            ("gate", "g2"),
            ("gate", "g4"),
            ("gate", "g5"),
            ("gate", "record-anchor"),
            ("profile", "static-audit"),
            ("profile", "nsys"),
            ("profile", "ncu-compare"),
            ("profile", "ncu-stalls"),
            ("campaign", "prepare-lane"),
            ("campaign", "submit"),
            ("campaign", "land"),
            ("campaign", "status"),
            ("campaign", "handoff"),
            ("campaign", "resume"),
            ("campaign", "sync-lane"),
            ("explore", "record-attempt"),
        }
        md_files = (
            list((REPO_ROOT / "skills").rglob("*.md"))
            + list((REPO_ROOT / "docs").rglob("*.md"))
            + [REPO_ROOT / "README.md", REPO_ROOT / "AGENTS.md"]
        )
        checked_cmds = 0
        for md in md_files:
            text = md.read_text(encoding="utf-8")
            # 1. Check all bash code block invocations of `kaze-kit ...`
            for blk in CODE_BLOCK_RE.findall(text):
                joined = re.sub(r"\\\n\s*", " ", blk)
                for raw_line in joined.splitlines():
                    line = raw_line.strip()
                    if not line or line.startswith("#"):
                        continue
                    for seg in line.split("&&"):
                        seg = seg.strip()
                        if not seg.startswith("kaze-kit "):
                            continue
                        argv = _normalize_doc_cmd_tokens(seg)
                        if not argv or argv[0] in ("--help", "-h", "<subcommand>"):
                            continue
                        try:
                            parser.parse_args(argv)
                        except SystemExit as exc:
                            self.fail(f"Doc-vs-CLI mismatch in {md.relative_to(REPO_ROOT)}: `{seg}` -> argv={argv} (rc={exc.code})")
                        checked_cmds += 1
            # 2. Check inline `kaze-kit ...` spans that include flags (fuller invocations)
            for span in INLINE_KAZE_KIT_RE.findall(text):
                if " / " in span or "<subcommand>" in span or "--help" in span:
                    continue
                argv = _normalize_doc_cmd_tokens(span)
                if not argv or tuple(argv) in bare_prose_allow:
                    continue
                if "&&" in argv:
                    continue
                # Skip prose references naming a single flag fragment (e.g. `kaze-kit campaign submit --logits-first`)
                if any(tok.startswith("--") for tok in argv) and not any(tok in ("--gpu", "--mode", "--out", "--cpu-so", "--ptxas-log", "--lane", "--topic", "--combo", "--manifest", "--ref", "--cand", "--rep", "--base", "--source-export", "--hw-profile") for tok in argv):
                    continue
                try:
                    parser.parse_args(argv)
                except SystemExit as exc:
                    self.fail(f"Inline Doc-vs-CLI mismatch in {md.relative_to(REPO_ROOT)}: `{span}` -> argv={argv} (rc={exc.code})")
                checked_cmds += 1
        self.assertGreater(checked_cmds, 25, "Expected to verify > 25 documented kaze-kit commands")

    def test_cross_template_parity_when_siblings_present(self) -> None:
        core_tpl = REPO_ROOT.parent / "kaze-core-template"
        edge_tpl = REPO_ROOT.parent / "kaze-edge-template"
        present = [tpl for tpl in (core_tpl, edge_tpl) if tpl.is_dir()]
        if not present:
            self.skipTest("No sibling templates checked out alongside kaze-skills")
        for tpl in present:
            for bad in ("prebuilt", "third_party", "upstreams.json"):
                self.assertFalse((tpl / bad).exists(), f"Zero-Vendor violation in {tpl.name}: {bad}")
            self.assertTrue((tpl / "kernels.lock.json").is_file())
            self.assertTrue((tpl / "scripts" / "gen" / "programs.py").is_file())
            self.assertEqual((tpl / "CLAUDE.md").read_text(encoding="utf-8").strip(), "@AGENTS.md")
            pyproj = (tpl / "pyproject.toml").read_text(encoding="utf-8")
            self.assertIn("package = false", pyproj, f"{tpl.name}/pyproject.toml must disable uv package install")
            eval_text = (tpl / "tests" / "e2e" / "run_eval.py").read_text(encoding="utf-8")
            self.assertIn("--score-only", eval_text)
            self.assertIn("--num-fewshot", eval_text)
            for f in tpl.rglob("*"):
                if not f.is_file() or f.suffix not in (".py", ".md", ".toml", ".c", ".cu", ".h", ".sh", ".json", ".yml"):
                    continue
                if ".kaze" in f.parts or "__pycache__" in f.parts or ".git" in f.parts or "artifacts" in f.parts or "build" in f.parts:
                    continue
                text = f.read_text(encoding="utf-8", errors="replace")
                for pat in FORBIDDEN_PATTERNS:
                    m = pat.search(text)
                    self.assertIsNone(m, f"Iron Law violation `{pat.pattern}` in {tpl.name}/{f.relative_to(tpl)}: {m}")


if __name__ == "__main__":
    unittest.main()
