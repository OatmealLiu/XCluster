"""X-Cluster unified launcher.

Dispatches to a method/variant pipeline and forwards all remaining CLI flags to
that pipeline's argument parser. Every pipeline shares the same staged interface
(``--query-mode s1_vlm ... s6_llm | test``); see ``docs/USAGE.md``.

Examples
--------
    # Main caption-based method, hierarchical (multi-granularity), stage S1 on CLEVR-4c
    xcluster --method caption_hier --query-mode s1_vlm --dataset-name clevr4 \
        --image-folder data/clevr4/images --image-anno-path data/clevr4/annotations.json

    # List available methods
    xcluster --list

    # Show the full argument set of a given method
    xcluster --method caption_flat --help
"""
import argparse
import runpy
import sys

METHODS = {
    "caption_flat":        "xcluster.methods.caption_flat.main",
    "caption_hier":        "xcluster.methods.caption_hier.main",
    "caption_hier_single": "xcluster.methods.caption_hier_single.main",
    "vqa_flat":            "xcluster.methods.vqa_flat.main",
    "vqa_hier":            "xcluster.methods.vqa_hier.main",
    "retrieval_flat":      "xcluster.methods.retrieval_flat.main",
    "retrieval_hier":      "xcluster.methods.retrieval_hier.main",
}


def main(argv=None):
    argv = list(sys.argv[1:] if argv is None else argv)
    parser = argparse.ArgumentParser(
        prog="xcluster",
        description="X-Cluster launcher. Selects a method pipeline; all other flags are "
                    "forwarded to it (run `--method <m> --help` to see them).",
        add_help=True,
    )
    parser.add_argument("--method", choices=sorted(METHODS), metavar="METHOD",
                        help="which pipeline to run: " + ", ".join(sorted(METHODS)))
    parser.add_argument("--list", action="store_true", help="list available methods and exit")
    known, forwarded = parser.parse_known_args(argv)

    if known.list or not known.method:
        print("Available methods:")
        for k in sorted(METHODS):
            print(f"  {k:20s} -> {METHODS[k]}")
        if not known.method and not known.list:
            print("\nSpecify one with --method <METHOD>. "
                  "Remaining flags are forwarded to the method (see docs/USAGE.md).")
        return 0

    module = METHODS[known.method]
    sys.argv = [f"xcluster:{known.method}"] + forwarded
    runpy.run_module(module, run_name="__main__", alter_sys=True)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
