import time


class GpuProcessorFactory:
    """Holds the extension and the tables; makes one processor per bug."""

    def __init__(self, ext, tables, warm_device=None):
        self.ext = ext
        self.tables = tables
        if warm_device is not None:          # upload before the first bug
            from task3_gpu_cuda.gpu_tables import device_tables
            device_tables(tables, warm_device)

    def make(self, tag, stop_ids):
        if tag not in self.tables.bug_index:
            raise KeyError(f"{tag} is not in the uploaded symbol tables")
        stop = sorted(int(i) for i in stop_ids)
        kinds = self.tables.vocab.tok_kind
        uploaded = sorted(i for i in range(len(kinds)) if kinds[i] == 2)
        if stop != uploaded:
            raise ValueError(f"stop ids {stop} differ from the uploaded ones {uploaded}")
        return make_gpu_logits_processor(self.ext, self.tables, self.tables.bug_index[tag])


def make_gpu_logits_processor(ext, tables, bug_idx):
    import torch
    from transformers import LogitsProcessor
    from task3_gpu_cuda.gpu_tables import device_tables

    class FullVocabGpuLogitsProcessor(LogitsProcessor):
        def __init__(self):
            self.prompt_len = None
            self.steps = 0
            self.tokens_checked = 0
            self.seconds = 0.0
            self.events = []           # (start, end) CUDA events per step
            self.step_stats = []       # int32 [rows, 4] GPU tensors per step
            self.device = None
            self.vocab = None

        def set_prompt_len(self, n):
            self.prompt_len = n

        def __call__(self, input_ids, scores):
            if self.prompt_len is None:
                raise RuntimeError("call set_prompt_len() before generate()")
            dev = scores.device
            if self.device is None:
                self.device = dev
            dt = device_tables(tables, dev)
            vocab = self.vocab = scores.shape[1]
            if vocab > tables.vocab.size:
                raise ValueError(f"scores have {vocab} columns but the piece table "
                                 f"has only {tables.vocab.size} entries")
            ids = input_ids if input_ids.device == dev else input_ids.to(dev)

            with torch.cuda.device(dev):
                torch.cuda.synchronize(dev)
                t0 = time.perf_counter()
                ev0 = torch.cuda.Event(enable_timing=True)
                ev1 = torch.cuda.Event(enable_timing=True)
                ev0.record()
                mask = dt.check_vocab(ext, ids, self.prompt_len, vocab, bug_idx)
                out, st = ext.finalize_rows(scores, mask)
                ev1.record()
                torch.cuda.synchronize(dev)
            self.seconds += time.perf_counter() - t0

            self.events.append((ev0, ev1))
            self.step_stats.append(st)
            self.steps += 1
            self.tokens_checked += scores.shape[0] * vocab
            return out

        def kernel_seconds(self):
            return sum(a.elapsed_time(b) for a, b in self.events) / 1000.0

        def step_records(self):
            """Per step: list of [n_valid, best_id, rank, fallback] per row."""
            return [s.cpu().tolist() for s in self.step_stats]

        def stats(self):
            fallbacks = int(sum(int(s[:, 3].sum().item()) for s in self.step_stats))
            return {
                "steps": self.steps,
                "widenings": 0,
                "fallbacks": fallbacks,
                "tokens_checked": self.tokens_checked,
                "check_seconds": round(self.seconds, 4),
                "gpu_kernel_seconds": round(self.kernel_seconds(), 4),
                "constraint_calls": self.tokens_checked,
                "device": str(self.device),
            }

    return FullVocabGpuLogitsProcessor()
