
#pragma once
#include <cstdint>

#ifndef MAX_TEXT
#define MAX_TEXT 4096         
#endif

#define F_WORD  1u  
#define F_W     2u  
#define F_RESP  4u  
#define F_ISSP  8u  
#define F_DIGIT 16u 
#define F_IDST  32u 
#define BLANK_FLAGS (F_RESP | F_ISSP)  


#define KIND_NORMAL  0
#define KIND_SPECIAL 1  
#define KIND_STOP    2  


struct Tries {
    const int32_t*  child64;   
    const uint8_t*  term;      
    const int32_t*  value;     
};

__device__ __forceinline__ int slot64(uint32_t c) {
    if (c >= 'A' && c <= 'Z') return (int)(c - 'A');
    if (c >= 'a' && c <= 'z') return 26 + (int)(c - 'a');
    if (c >= '0' && c <= '9') return 52 + (int)(c - '0');
    if (c == '_') return 62;
    if (c == '$') return 63;
    return -1;
}

__device__ __forceinline__ int trie_child(const Tries& t, int node, uint32_t c) {
    const int s = slot64(c);
    if (s < 0) return -1;                       // any other character: no edge
    return t.child64[(int64_t)node * 64 + s];
}

struct Text {
    const uint32_t* gcp; const uint8_t* gfl; int glen;  
    const uint32_t* pcp; const uint8_t* pfl; int plen;  
    int n;                                              
    int slen;                                           
    bool open_tail;
    uint32_t blank[MAX_TEXT / 32];                      

    __device__ __forceinline__ uint32_t raw(int p) const {
        return p < glen ? gcp[p] : pcp[p - glen];
    }
    __device__ __forceinline__ uint8_t rawfl(int p) const {
        return p < glen ? gfl[p] : pfl[p - glen];
    }
    __device__ __forceinline__ bool is_blank(int p) const {
        return (blank[p >> 5] >> (p & 31)) & 1u;
    }
    
    __device__ __forceinline__ uint32_t s(int p) const { return is_blank(p) ? 32u : raw(p); }
    __device__ __forceinline__ uint8_t fl(int p) const { return is_blank(p) ? (uint8_t)BLANK_FLAGS : rawfl(p); }

    __device__ __forceinline__ void set_blank(int a, int b) {   // [a, b)
        for (int p = a; p < b; ++p) blank[p >> 5] |= (1u << (p & 31));
    }
};

__device__ void sanitize(Text& T) {
    const int n = T.n;
    for (int w = 0; w < (n + 31) / 32; ++w) T.blank[w] = 0u;
    T.slen = n;
    T.open_tail = false;
    int i = 0;
    while (i < n) {
        const uint32_t c = T.raw(i);
        if (c == '"' || c == '\'') {
            int j = i + 1;
            while (j < n && T.raw(j) != c) 
                j += (T.raw(j) == '\\') ? 2 : 1;
            if (j >= n) { 
                T.slen = i; T.open_tail = true; 
                return;
            }
            T.set_blank(i + 1, j);                
            i = j + 1;
        } else if (c == '/' && i + 1 < n && T.raw(i + 1) == '/') {
            int j = i;                            
            while (j < n && T.raw(j) != '\n') ++j;
            if (j >= n) { T.slen = i; T.open_tail = true; return; }
            T.set_blank(i, j);
            i = j;
        } else if (c == '/' && i + 1 < n && T.raw(i + 1) == '*') {
            int j = i + 2;                         
            while (j + 1 < n && !(T.raw(j) == '*' && T.raw(j + 1) == '/')) ++j;
            if (j + 1 >= n) { T.slen = i; T.open_tail = true; return; }
            T.set_blank(i, j + 2);
            i = j + 2;
        } else {
            ++i;
        }
    }
}

__device__ bool receiver_before(const Text& T, int dot, int& a, int& b) {
    int i = dot - 1;
    while (i >= 0 && (T.fl(i) & F_ISSP)) --i;
    const int end = i + 1;
    while (i >= 0) {
        if (T.s(i) == ')') {
            int depth = 0;
            while (i >= 0) {
                const uint32_t c = T.s(i);
                if (c == ')') {
                    ++depth;
                } else if (c == '(') {
                    --depth;
                    if (depth == 0) break;
                }
                --i;
            }
            --i;
        }
        int j = i;
        while (j >= 0 && (T.fl(j) & F_WORD)) --j;
        if (j == i) break;                         
        i = j;
        int k = i;
        while (k >= 0 && (T.fl(k) & F_ISSP)) --k;
        if (k >= 0 && T.s(k) == '.') {
            i = k - 1;
            while (i >= 0 && (T.fl(i) & F_ISSP)) --i;
            continue;
        }
        break;
    }
    
    int start = i + 1;
    if (start < 0) start += T.slen;
    if (start >= end) return false;
    a = start; b = end;
    while (a < b && (T.fl(a) & F_ISSP)) ++a;        // .strip()
    while (b > a && (T.fl(b - 1) & F_ISSP)) --b;
    if (a >= b) return false;
    if (T.fl(a) & F_DIGIT) return false;           
    return true;
}

__device__ int lookup_receiver(const Tries& tr, int key_root, const Text& T, int a, int b) {
    int node = key_root;
    for (int p = a; p < b; ++p) {
        if (T.fl(p) & F_RESP) continue;             // _norm removes \s
        node = trie_child(tr, node, T.s(p));
        if (node < 0) return -1;
    }
    return tr.term[node] ? tr.value[node] : -1;
}

__device__ bool name_ok(const Tries& tr, int root, const Text& T, int q, int e, bool complete) {
    int node = root;
    for (int p = q; p < e; ++p) {
        node = trie_child(tr, node, T.s(p));
        if (node < 0) return false;
    }
    return complete ? (tr.term[node] != 0) : true;
}

__device__ __forceinline__ int ident_end(const Text& T, int q) {
    int e = q + 1;
    while (e < T.slen && (T.fl(e) & F_WORD)) ++e;
    return e;
}

__device__ bool keyword_sites_ok(const Tries& tr, int root, const Text& T, const char* kw, int kwlen, bool qualified_skip, bool final_) {
    int p = 0;
    while (p + kwlen <= T.slen) {
        bool hit = (p == 0 || !(T.fl(p - 1) & F_W));
        for (int t = 0; hit && t < kwlen; ++t) hit = (T.s(p + t) == (uint32_t)kw[t]);
        if (hit) {
            int q = p + kwlen;
            while (q < T.slen && (T.fl(q) & F_RESP)) ++q;
            if (q > p + kwlen && q < T.slen && (T.fl(q) & F_IDST)) {
                const int e = ident_end(T, q);
                if (qualified_skip) {
                    int r = e;
                    while (r < T.slen && (T.fl(r) & F_RESP)) ++r;
                    if (r < T.slen && T.s(r) == '.') { p = r + 1; continue; }
                }
                const bool complete = (e < T.slen) || final_ || T.open_tail;
                if (!name_ok(tr, root, T, q, e, complete)) return false;
                p = e;
                continue;
            }
        }
        ++p;
    }
    return true;
}

__device__ bool check_text(Text& T, const Tries& tr, int use_static, int new_enabled,
                           int key_root, int types_root, int case_root, bool final_) {
    if (!use_static) return true;                   // every domain is None
    sanitize(T);
    // dot sites: r"\.\s*(IDENT)"
    if (key_root >= 0) {
        for (int p = 0; p < T.slen; ++p) {
            if (T.s(p) != '.') continue;
            int q = p + 1;
            while (q < T.slen && (T.fl(q) & F_RESP)) ++q;
            if (q >= T.slen || !(T.fl(q) & F_IDST)) continue;
            const int e = ident_end(T, q);
            int a, b;
            if (!receiver_before(T, p, a, b)) continue;
            const int dom = lookup_receiver(tr, key_root, T, a, b);
            if (dom < 0) continue;                  // unknown receiver: fail open
            const bool complete = (e < T.slen) || final_ || T.open_tail;
            if (!name_ok(tr, dom, T, q, e, complete)) return false;
        }
    }
    if (case_root >= 0 && !keyword_sites_ok(tr, case_root, T, "case", 4, false, final_)) return false;
    if (new_enabled && types_root >= 0 && !keyword_sites_ok(tr, types_root, T, "new", 3, true, final_)) return false;
    return true;
}
