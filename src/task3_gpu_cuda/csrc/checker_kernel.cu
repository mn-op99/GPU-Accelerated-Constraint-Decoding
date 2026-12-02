#include <torch/extension.h>
#include <ATen/cuda/CUDAContext.h>
#include <c10/cuda/CUDAGuard.h>
#include <cmath>
#include "checker_device.cuh"

#define CHECK_THREADS 256
#define FINAL_THREADS 1024

__global__ void check_vocab_kernel(
    const int64_t* __restrict__ input_ids, int64_t ids_stride, int prompt_len, int gen_tokens,
    const uint32_t* __restrict__ tok_cp, const uint8_t* __restrict__ tok_fl,
    const int32_t* __restrict__ tok_off, const uint8_t* __restrict__ tok_kind,
    int v_total, int vocab, int max_gen_chars,
    Tries tries, const int32_t* __restrict__ bug_info, int bug_idx,
    uint8_t* __restrict__ mask)
{
    extern __shared__ unsigned char smem[];
    int*      offs = reinterpret_cast<int*>(smem);                 // [G + 1]
    uint32_t* gcp  = reinterpret_cast<uint32_t*>(offs + gen_tokens + 1);
    uint8_t*  gfl  = reinterpret_cast<uint8_t*>(gcp + max_gen_chars);

    const int row = blockIdx.y;
    const int64_t* ids = input_ids + (int64_t)row * ids_stride + prompt_len;

    if (threadIdx.x == 0) {
        int acc = 0;
        offs[0] = 0;
        for (int k = 0; k < gen_tokens; ++k) {
            const int64_t id = ids[k];
            if (id >= 0 && id < v_total) acc += tok_off[id + 1] - tok_off[id];
            offs[k + 1] = acc;
        }
    }
    __syncthreads();
    for (int k = 0; k < gen_tokens; ++k) {
        const int64_t id = ids[k];
        if (id < 0 || id >= v_total) continue;
        const int base = tok_off[id], len = tok_off[id + 1] - base, dst = offs[k];
        for (int c = threadIdx.x; c < len; c += blockDim.x) {
            gcp[dst + c] = tok_cp[base + c];
            gfl[dst + c] = tok_fl[base + c];
        }
    }
    __syncthreads();

    const int tok = blockIdx.x * blockDim.x + threadIdx.x;
    if (tok >= vocab) return;

    const int32_t* bi = bug_info + bug_idx * 5;
    const uint8_t kind = tok_kind[tok];
    bool ok;
    if (kind == KIND_SPECIAL) {
        ok = true;                                   // other special tokens: fail open
    } else {
        Text T;
        T.gcp = gcp; T.gfl = gfl; T.glen = offs[gen_tokens];
        const bool final_ = (kind == KIND_STOP);     // stop: check(text, final=True)
        const int base = tok_off[tok];
        T.pcp = tok_cp + base; T.pfl = tok_fl + base;
        T.plen = final_ ? 0 : (tok_off[tok + 1] - base);
        T.n = T.glen + T.plen;
        ok = check_text(T, tries, bi[0], bi[1], bi[2], bi[3], bi[4], final_);
    }
    mask[(int64_t)row * vocab + tok] = ok ? 1 : 0;
}

template <typename scalar_t>
__global__ void finalize_rows_kernel(
    const scalar_t* __restrict__ scores, int64_t s_stride,
    const uint8_t* __restrict__ mask, int vocab,
    scalar_t* __restrict__ out, int64_t o_stride, int32_t* __restrict__ stats)
{
    __shared__ int   sh_cnt[FINAL_THREADS];
    __shared__ float sh_best[FINAL_THREADS];
    __shared__ int   sh_idx[FINAL_THREADS];
    const int row = blockIdx.x, tid = threadIdx.x;
    const scalar_t* sr = scores + (int64_t)row * s_stride;
    const uint8_t*  mr = mask + (int64_t)row * vocab;
    scalar_t*       orow = out + (int64_t)row * o_stride;

    // pass 1: count valid tokens, argmax over valid tokens
    int cnt = 0, bidx = -1;
    float best = -INFINITY;
    for (int j = tid; j < vocab; j += blockDim.x) {
        if (!mr[j]) continue;
        ++cnt;
        const float v = static_cast<float>(sr[j]);
        if (bidx < 0 || v > best) { best = v; bidx = j; }   // j ascending per thread
    }
    sh_cnt[tid] = cnt; sh_best[tid] = best; sh_idx[tid] = bidx;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) {
            sh_cnt[tid] += sh_cnt[tid + s];
            const int i2 = sh_idx[tid + s];
            const float b2 = sh_best[tid + s];
            const int i1 = sh_idx[tid];
            const float b1 = sh_best[tid];
            if (i2 >= 0 && (i1 < 0 || b2 > b1 || (b2 == b1 && i2 < i1))) {
                sh_best[tid] = b2; sh_idx[tid] = i2;
            }
        }
        __syncthreads();
    }
    const int n_valid = sh_cnt[0];
    const int best_id = sh_idx[0];
    const float best_v = sh_best[0];
    __syncthreads();

    // pass 2: rank of the best valid token + masked scores / fallback
    const scalar_t neg_inf = static_cast<scalar_t>(-INFINITY);
    int higher = 0;
    for (int j = tid; j < vocab; j += blockDim.x) {
        const scalar_t v = sr[j];
        if (best_id >= 0 && static_cast<float>(v) > best_v) ++higher;
        orow[j] = (n_valid == 0 || mr[j]) ? v : neg_inf;
    }
    sh_cnt[tid] = higher;
    __syncthreads();
    for (int s = blockDim.x / 2; s > 0; s >>= 1) {
        if (tid < s) sh_cnt[tid] += sh_cnt[tid + s];
        __syncthreads();
    }
    if (tid == 0) {
        stats[row * 4 + 0] = n_valid;
        stats[row * 4 + 1] = best_id;
        stats[row * 4 + 2] = (best_id >= 0) ? sh_cnt[0] : -1;
        stats[row * 4 + 3] = (n_valid == 0) ? 1 : 0;           // fallback row
    }
}

torch::Tensor check_vocab(
    torch::Tensor input_ids, int64_t prompt_len, int64_t vocab, int64_t bug_idx,
    int64_t max_piece_len,
    torch::Tensor tok_cp, torch::Tensor tok_fl, torch::Tensor tok_off, torch::Tensor tok_kind,
    torch::Tensor child64, torch::Tensor term, torch::Tensor value,
    torch::Tensor bug_info)
{
    TORCH_CHECK(input_ids.is_cuda() && input_ids.dim() == 2, "input_ids must be a 2-D CUDA tensor");
    TORCH_CHECK(input_ids.scalar_type() == torch::kInt64, "input_ids must be int64");
    TORCH_CHECK(input_ids.device() == tok_cp.device(), "input_ids and checker tables on different devices");
    const c10::cuda::CUDAGuard guard(input_ids.device());
    input_ids = input_ids.contiguous();

    const int rows = (int)input_ids.size(0);
    const int gen_tokens = (int)(input_ids.size(1) - prompt_len);
    TORCH_CHECK(gen_tokens >= 0, "prompt_len is longer than input_ids");
    TORCH_CHECK(vocab <= tok_kind.size(0), "vocab larger than the uploaded piece table");
    const int max_gen_chars = gen_tokens * (int)max_piece_len;
    TORCH_CHECK(max_gen_chars + max_piece_len <= MAX_TEXT,
                "generated text may exceed MAX_TEXT=", MAX_TEXT,
                " code points; rebuild with a larger GPU_CHECK_MAX_TEXT");

    auto mask = torch::empty({rows, vocab}, input_ids.options().dtype(torch::kUInt8));
    if (rows == 0 || vocab == 0) return mask;

    const size_t smem = (size_t)(gen_tokens + 1) * sizeof(int)
                      + (size_t)max_gen_chars * (sizeof(uint32_t) + sizeof(uint8_t));
    if (smem > 48 * 1024) {
        C10_CUDA_CHECK(cudaFuncSetAttribute(check_vocab_kernel,
                       cudaFuncAttributeMaxDynamicSharedMemorySize, (int)smem));
    }
    Tries tr;
    tr.child64   = child64.data_ptr<int32_t>();
    tr.term      = term.data_ptr<uint8_t>();
    tr.value     = value.data_ptr<int32_t>();

    const dim3 grid((unsigned)((vocab + CHECK_THREADS - 1) / CHECK_THREADS), (unsigned)rows);
    auto stream = at::cuda::getCurrentCUDAStream();
    check_vocab_kernel<<<grid, CHECK_THREADS, smem, stream>>>(
        input_ids.data_ptr<int64_t>(), input_ids.stride(0), (int)prompt_len, gen_tokens,
        reinterpret_cast<const uint32_t*>(tok_cp.data_ptr<int32_t>()), tok_fl.data_ptr<uint8_t>(),
        tok_off.data_ptr<int32_t>(), tok_kind.data_ptr<uint8_t>(),
        (int)tok_kind.size(0), (int)vocab, max_gen_chars,
        tr, bug_info.data_ptr<int32_t>(), (int)bug_idx, mask.data_ptr<uint8_t>());
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return mask;
}

std::vector<torch::Tensor> finalize_rows(torch::Tensor scores, torch::Tensor mask)
{
    TORCH_CHECK(scores.is_cuda() && scores.dim() == 2, "scores must be a 2-D CUDA tensor");
    TORCH_CHECK(mask.sizes() == scores.sizes(), "mask/scores shape mismatch");
    TORCH_CHECK(mask.device() == scores.device(), "mask/scores on different devices");
    const c10::cuda::CUDAGuard guard(scores.device());
    scores = scores.contiguous();
    mask = mask.contiguous();
    const int rows = (int)scores.size(0), vocab = (int)scores.size(1);
    auto out = torch::empty_like(scores);
    auto stats = torch::empty({rows, 4}, scores.options().dtype(torch::kInt32));
    if (rows == 0) return {out, stats};
    auto stream = at::cuda::getCurrentCUDAStream();
    AT_DISPATCH_FLOATING_TYPES_AND2(at::ScalarType::Half, at::ScalarType::BFloat16,
        scores.scalar_type(), "finalize_rows", [&] {
            finalize_rows_kernel<scalar_t><<<rows, FINAL_THREADS, 0, stream>>>(
                scores.data_ptr<scalar_t>(), scores.stride(0), mask.data_ptr<uint8_t>(), vocab,
                out.data_ptr<scalar_t>(), out.stride(0), stats.data_ptr<int32_t>());
        });
    C10_CUDA_KERNEL_LAUNCH_CHECK();
    return {out, stats};
}
