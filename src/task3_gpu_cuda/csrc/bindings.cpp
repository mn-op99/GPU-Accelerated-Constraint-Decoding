// pybind11 bindings for the full-vocabulary checker (built by ext_loader.py).
#include <torch/extension.h>
#include <vector>

torch::Tensor check_vocab(
    torch::Tensor input_ids, int64_t prompt_len, int64_t vocab, int64_t bug_idx,
    int64_t max_piece_len,
    torch::Tensor tok_cp, torch::Tensor tok_fl, torch::Tensor tok_off, torch::Tensor tok_kind,
    torch::Tensor child64, torch::Tensor term, torch::Tensor value,
    torch::Tensor bug_info);

std::vector<torch::Tensor> finalize_rows(torch::Tensor scores, torch::Tensor mask);

PYBIND11_MODULE(TORCH_EXTENSION_NAME, m) {
    m.def("check_vocab", &check_vocab,
          "Validity mask [rows, vocab] (uint8) of every vocabulary token after each "
          "row's generated text, against the tries of bug `bug_idx`.");
    m.def("finalize_rows", &finalize_rows,
          "(masked_scores, stats[rows,4] = n_valid, best_id, rank, fallback) from "
          "scores and the validity mask; fail-open rows keep their scores.");
}
