import json
import sys
import time
from pathlib import Path


class RunLogger:
    def __init__(self, out_dir, run_name, meta):
        self.dir = Path(out_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.log_path = self.dir / f"{run_name}.log"
        self.json_path = self.dir / f"{run_name}.json"
        self.ranks_path = self.dir / f"{run_name}_ranks.jsonl"
        self.meta = meta
        self.records = []
        self._log = open(self.log_path, "w", encoding="utf-8")
        self._ranks = None
        self.t_start = time.perf_counter()

    def line(self, text=""):
        print(text, flush=True)
        self._log.write(text + "\n")
        self._log.flush()

    def _dump_json(self, summary=None):
        tmp = self.json_path.with_suffix(".json.tmp")
        tmp.write_text(json.dumps({"meta": self.meta, "records": self.records,
                                   "summary": summary}, indent=1, ensure_ascii=False))
        tmp.replace(self.json_path)

    def header(self, device_lines):
        self.line("=" * 78)
        self.line(f"run            {self.meta['run_name']}")
        self.line(f"started        {time.strftime('%Y-%m-%d %H:%M:%S')}")
        for l in device_lines:
            self.line(l)
        for k in ("strategy", "num_beams", "num_candidates", "max_new_tokens", "top_k",
                  "wide_k", "temperature", "base_model", "adapter", "n_bugs", "command"):
            self.line(f"{k:<14} {self.meta.get(k)}")
        self.line("=" * 78)

    def bug(self, i, n, entry, rec, top=3):
        tag = rec["bug"]
        self.line(f"\n[{i}/{n}] {tag}")
        self.line(f"    [bug] project={entry['project']} id={entry['bug_id']} "
                  f"change={entry.get('change_type')} buggy: "
                  f"{(entry.get('buggy_line') or '').strip()} | fix: "
                  f"{(entry.get('fixed_line') or '').strip()}")
        if rec.get("error"):
            self.line(f"    [error] {rec['error']}")
        s = rec.get("symbol_table")
        if s:
            self.line(f"    [sym] {s['receivers']} receivers, {s['member_names']} member "
                      f"names, {s['types']} types, resolution={s['resolution_rate']}")
        cs = rec.get("constraint_stats")
        if cs:
            extra = ""
            if "gpu_kernel_seconds" in cs:
                extra = f" (gpu kernel {cs['gpu_kernel_seconds']}s)"
            elif "call_seconds" in cs:
                extra = f" (whole processor call {cs['call_seconds']}s)"
            self.line(f"    [cons] {cs['steps']} steps, {cs['widenings']} widenings, "
                      f"{cs['fallbacks']} fallbacks, {cs['tokens_checked']} tokens "
                      f"checked in {cs['check_seconds']}s{extra}")
        if "decode_seconds" in rec:
            self.line(f"    [gen] {rec['decode_seconds']}s, exact_match={rec['exact_match']}")
        for c in rec.get("candidates", [])[:top]:
            mark = "*" if c.get("exact_match") else " "
            self.line(f"      {mark} {c.get('patch') or '<' + c.get('reason', '?') + '>'}")
        self.records.append(rec)
        self._dump_json()

    def ranks(self, tag, vocab, steps):
        if self._ranks is None:
            self._ranks = open(self.ranks_path, "w", encoding="utf-8")
        self._ranks.write(json.dumps({"bug": tag, "vocab": vocab, "steps": steps}) + "\n")
        self._ranks.flush()

    def footer(self):
        ok = [r for r in self.records if not r.get("error")]
        n_exact = sum(bool(r.get("exact_match")) for r in ok)
        cs = [r["constraint_stats"] for r in ok if r.get("constraint_stats")]
        check = sum(c["check_seconds"] for c in cs)
        steps = sum(c["steps"] for c in cs)
        kernel = sum(c.get("gpu_kernel_seconds", 0.0) for c in cs)
        decode = sum(r.get("decode_seconds", 0.0) for r in ok)
        summary = {
            "bugs": len(self.records), "errors": len(self.records) - len(ok),
            "exact_match_bugs": n_exact,
            "total_check_seconds": round(check, 4),
            "total_gpu_kernel_seconds": round(kernel, 4) if kernel else None,
            "total_decode_seconds": round(decode, 3),
            "total_steps": steps,
            "mean_check_ms_per_step": round(1000 * check / steps, 4) if steps else None,
            "fallbacks": sum(c["fallbacks"] for c in cs),
            "widenings": sum(c["widenings"] for c in cs),
            "tokens_checked": sum(c["tokens_checked"] for c in cs),
            "wall_seconds": round(time.perf_counter() - self.t_start, 1),
        }
        self.line(f"\n=== {n_exact}/{len(self.records)} bugs with an exact-match candidate ===")
        if summary["errors"]:
            self.line(f"=== {summary['errors']} bug(s) failed with an error ===")
        if cs:
            self.line(f"=== {summary['total_check_seconds']}s total in constraint checking"
                      + (f" (gpu kernels {summary['total_gpu_kernel_seconds']}s)" if kernel else "")
                      + " ===")
            self.line(f"=== {summary['mean_check_ms_per_step']} ms mean checking time per "
                      f"step over {steps} steps ===")
        self.line(f"=== {summary['total_decode_seconds']}s total decode time "
                  f"(end-to-end generate), wall {summary['wall_seconds']}s ===")
        self._dump_json(summary)
        self.line(f"wrote {self.log_path}")
        self.line(f"wrote {self.json_path}")
        if self._ranks is not None:
            self._ranks.close()
            self.line(f"wrote {self.ranks_path}")
        self._log.close()
        return summary


def device_header_lines():
    lines = [f"python         {sys.version.split()[0]}"]
    try:
        import torch
        lines.append(f"torch          {torch.__version__} (cuda {torch.version.cuda})")
        lines.append(f"cuda_available {torch.cuda.is_available()}")
        n = torch.cuda.device_count() if torch.cuda.is_available() else 0
        lines.append(f"device_count   {n}")
        for d in range(n):
            lines.append(f"device[{d}]      {torch.cuda.get_device_name(d)}")
    except Exception as ex:                      # torch missing: still log
        lines.append(f"torch          unavailable ({ex})")
    return lines
