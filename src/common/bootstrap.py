import sys
from pathlib import Path

sys.dont_write_bytecode = True    

ROOT =Path(__file__).resolve().parents[2]       
SRC = ROOT / "src"
RESULTS = ROOT / "results"

for p in (str(SRC), str(ROOT)):
    if p not in sys.path:
        sys.path.insert(0, p)

from common import original_care_constraints as occ  

sys.modules["care_constraints"] = occ                
import run_decode as rd                             

DATASET = rd.DEFAULT_DATASET
ADAPTER = rd.DEFAULT_ADAPTER
SYMBOL_CACHE = rd.DEFAULT_SYMBOL_CACHE
STATIC_CACHE = rd.DEFAULT_STATIC_CACHE
LOCAL_BASE_MODEL = ROOT / "models" / "CodeLlama-7b-Instruct-hf"

# strategy -> results sub-folder
RESULT_DIRS = {
    "none": "baseline_unconstrained",
    "lazy": "baseline_lazy",
    "full_vocab_cpu": "task2_full_vocab_cpu",
    "full_vocab_gpu": "task3_gpu_cuda",
}


def bug_tag(entry):
    return f"{entry['project']}_{entry['bug_id']}"


def stop_ids_for(tokenizer):
    """Same stop ids as run_decode.Repairer.stop_ids(): [EOT, eos]."""
    eot = tokenizer.encode(rd.FIM_EOT, add_special_tokens=False)
    eot_id = eot[0] if len(eot) == 1 else None
    return [i for i in (eot_id, tokenizer.eos_token_id) if i is not None]
