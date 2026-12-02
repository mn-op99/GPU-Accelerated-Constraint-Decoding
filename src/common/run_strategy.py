#!/usr/bin/env python3
import argparse
import shlex
import sys
import traceback
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parents[1]))
from common.bootstrap import (ADAPTER, DATASET, LOCAL_BASE_MODEL, RESULTS,  # noqa: E402
                              RESULT_DIRS, STATIC_CACHE, SYMBOL_CACHE, bug_tag, occ, rd)
from common.run_logger import RunLogger, device_header_lines  # noqa: E402


def parse_args(argv=None):
    ap = argparse.ArgumentParser(description=__doc__,
                                 formatter_class=argparse.RawDescriptionHelpFormatter)
    ap.add_argument("--strategy", required=True, choices=list(RESULT_DIRS))
    ap.add_argument("--run-name", default=None, help="default: the strategy (+ _limitN)")
    ap.add_argument("--results-dir", default=None, help="default: results/<task folder>")
    # the same options as run_decode.py
    ap.add_argument("--dataset", default=str(DATASET))
    ap.add_argument("--bug", action="append", default=None)
    ap.add_argument("--limit", type=int, default=None)
    ap.add_argument("--adapter", default=str(ADAPTER))
    ap.add_argument("--base-model", default=str(LOCAL_BASE_MODEL))
    ap.add_argument("--dtype", default="auto", choices=["auto", "float32", "float16", "bfloat16"])
    ap.add_argument("--device", default=None, choices=["cuda", "mps", "cpu"])
    ap.add_argument("--top-k", type=int, default=64)
    ap.add_argument("--wide-k", type=int, default=1024)
    ap.add_argument("--symbol-cache", default=str(SYMBOL_CACHE))
    ap.add_argument("--static-cache", default=str(STATIC_CACHE))
    ap.add_argument("--no-context", dest="context", action="store_false")
    ap.add_argument("--num-candidates", type=int, default=10)
    ap.add_argument("--num-beams", type=int, default=1)
    ap.add_argument("--temperature", type=float, default=0.0)
    ap.add_argument("--top-p", type=float, default=0.95)
    ap.add_argument("--max-new-tokens", type=int, default=64)
    ap.add_argument("--max-patch-lines", type=int, default=4)
    ap.add_argument("--seed", type=int, default=0)
    ap.add_argument("--report-stats", action="store_true",
                    help="accepted for parity with run_decode.py; stats are always logged")
    ap.add_argument("--dry-run", action="store_true", help="prompts only, no model")
    args = ap.parse_args(argv)
    args.constraints = "none" if args.strategy == "none" else "static"
    if args.run_name is None:
        args.run_name = args.strategy + (f"_limit{args.limit}" if args.limit else "")
    return args


class Factory:
    """Stands in for run_decode.make_logits_processor; remembers the last processor."""

    def __init__(self, strategy, gpu=None):
        self.strategy = strategy
        self.gpu = gpu
        self.tag = None
        self.last = None

    def __call__(self, tokenizer, constraints, stop_ids, top_k=64, wide_k=1024,
                 min_allowed=20, pieces=None):
        if self.strategy == "lazy":
            proc = occ.make_logits_processor(tokenizer, constraints, stop_ids, top_k=top_k,
                                             wide_k=wide_k, min_allowed=min_allowed,
                                             pieces=pieces)
        elif self.strategy == "full_vocab_cpu":
            from task2_full_vocab_cpu.cpu_full_vocab import make_cpu_full_vocab_processor
            proc = make_cpu_full_vocab_processor(tokenizer, constraints, stop_ids, pieces)
        elif self.strategy == "full_vocab_gpu":
            proc = self.gpu.make(self.tag, stop_ids)
        else:
            raise ValueError(f"no processor for strategy {self.strategy}")
        self.last = proc
        return proc


def setup_gpu(repairer, args, log):
    """Build the extension and upload vocabulary + all 166 bugs' tries once."""
    import time
    from task3_gpu_cuda.ext_loader import load_extension
    from task3_gpu_cuda.gpu_processor import GpuProcessorFactory
    from task3_gpu_cuda.gpu_tables import CheckerTables, build_all_constraints
    ext = load_extension()
    t0 = time.perf_counter()
    all_entries = rd.load_dataset(args.dataset)
    tables = CheckerTables(repairer.piece_table(), repairer.stop_ids(),
                           build_all_constraints(all_entries, args.symbol_cache))
    warm = repairer.model.device if str(repairer.model.device).startswith("cuda") else "cuda"
    gpu = GpuProcessorFactory(ext, tables, warm_device=warm)
    log.line(f"[gpu] tables: {tables.summary()}")
    log.line(f"[gpu] built + uploaded to {warm} in {time.perf_counter() - t0:.1f}s "
             f"(re-uploaded once if scores live on another device)")
    return gpu


def main(argv=None):
    args = parse_args(argv)
    rows = rd.load_dataset(args.dataset, args.bug, args.limit)
    if not rows:
        print("no bugs selected", file=sys.stderr)
        return 1
    out_dir = Path(args.results_dir) if args.results_dir else RESULTS / RESULT_DIRS[args.strategy]
    meta = {k: getattr(args, k) for k in (
        "run_name", "strategy", "num_beams", "num_candidates", "max_new_tokens", "top_k",
        "wide_k", "temperature", "top_p", "seed", "base_model", "adapter", "context")}
    meta["n_bugs"] = len(rows)
    meta["command"] = " ".join(shlex.quote(a) for a in sys.argv)
    log = RunLogger(out_dir, args.run_name, meta)
    log.header(device_header_lines())

    repairer = None if args.dry_run else rd.Repairer(
        args.adapter, args.base_model, args.dtype, args.device)
    gpu = None
    if args.strategy == "full_vocab_gpu" and not args.dry_run:
        gpu = setup_gpu(repairer, args, log)
    factory = Factory(args.strategy, gpu)
    rd.make_logits_processor = factory          # decode_one looks this name up

    for i, entry in enumerate(rows, 1):
        tag = bug_tag(entry)
        factory.tag, factory.last = tag, None
        try:
            rec = rd.decode_one(entry, repairer, args)
        except Exception as ex:
            traceback.print_exc()
            rec = {"bug": tag, "error": f"{type(ex).__name__}: {ex}"}
        rec["strategy"] = args.strategy
        if args.dry_run:
            rec.pop("prompt", None)
        proc = factory.last
        if proc is not None and hasattr(proc, "step_records") and not rec.get("error"):
            log.ranks(tag, getattr(proc, "vocab", None), proc.step_records())
        log.bug(i, len(rows), entry, rec)
    log.footer()
    return 0


if __name__ == "__main__":
    sys.exit(main())
