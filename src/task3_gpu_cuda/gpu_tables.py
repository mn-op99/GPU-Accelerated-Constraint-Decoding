import re

import numpy as np

F_WORD, F_W, F_RESP, F_ISSP, F_DIGIT, F_IDST = 1, 2, 4, 8, 16, 32
BLANK_FLAGS = F_RESP | F_ISSP
KIND_NORMAL, KIND_SPECIAL, KIND_STOP = 0, 1, 2

_RE_WORD = re.compile(r"[\w$]")
_RE_W = re.compile(r"\w")
_RE_SPACE = re.compile(r"\s")
_RE_IDST = re.compile(r"[A-Za-z_$]")


def char_flags(ch):
    f = 0
    if _RE_WORD.match(ch):
        f |= F_WORD
    if _RE_W.match(ch):
        f |= F_W
    if _RE_SPACE.match(ch):
        f |= F_RESP
    if ch.isspace():
        f |= F_ISSP
    if ch.isdigit():
        f |= F_DIGIT
    if _RE_IDST.match(ch):
        f |= F_IDST
    return f


assert char_flags(" ") == BLANK_FLAGS, "blank-character flags changed"

_SLOT = {c: i for i, c in enumerate(
    "ABCDEFGHIJKLMNOPQRSTUVWXYZabcdefghijklmnopqrstuvwxyz0123456789_$")}


class VocabArrays:

    def __init__(self, pieces, stop_ids):
        stop = set(stop_ids)
        flag_cache = {}
        cps, fls, off, kind = [], [], [0], []
        for i, p in enumerate(pieces):
            if i in stop:
                kind.append(KIND_STOP)
            elif p is None:
                kind.append(KIND_SPECIAL)
            else:
                kind.append(KIND_NORMAL)
            for ch in (p or ""):
                f = flag_cache.get(ch)
                if f is None:
                    f = flag_cache[ch] = char_flags(ch)
                cps.append(ord(ch))
                fls.append(f)
            off.append(len(cps))
        self.size = len(pieces)
        self.tok_cp = np.asarray(cps, dtype=np.int32)
        self.tok_fl = np.asarray(fls, dtype=np.uint8)
        self.tok_off = np.asarray(off, dtype=np.int32)
        self.tok_kind = np.asarray(kind, dtype=np.uint8)
        self.max_piece_len = int(max(np.diff(self.tok_off).max(), 1))


class TrieForest:

    def __init__(self):
        self.children = []        # per node: {code point: child}
        self.term = []
        self.value = []
        self.domain_roots = {}    # frozenset(names) -> root node

    def new_node(self):
        self.children.append({})
        self.term.append(0)
        self.value.append(-1)
        return len(self.children) - 1

    def insert(self, root, word, value=None):
        node = root
        for ch in word:
            cp = ord(ch)
            nxt = self.children[node].get(cp)
            if nxt is None:
                nxt = self.new_node()
                self.children[node][cp] = nxt
            node = nxt
        self.term[node] = 1
        if value is not None:
            self.value[node] = value

    def domain(self, names):
        key = frozenset(names)
        root = self.domain_roots.get(key)
        if root is None:
            root = self.new_node()
            for n in sorted(key):
                self.insert(root, n)
            self.domain_roots[key] = root
        return root

    def pack(self):
        n = len(self.children)
        child64 = np.full((n, 64), -1, dtype=np.int32)
        for node, kids in enumerate(self.children):
            for cp, child in kids.items():
                slot = _SLOT.get(chr(cp))
                if slot is not None:
                    child64[node, slot] = child
        return {
            "child64": child64,
            "term": np.asarray(self.term, dtype=np.uint8),
            "value": np.asarray(self.value, dtype=np.int32),
        }


class CheckerTables:

    def __init__(self, pieces, stop_ids, constraints_by_tag):
        self.vocab = VocabArrays(pieces, stop_ids)
        forest = TrieForest()
        self.bug_index = {}
        info = []
        for tag, c in constraints_by_tag.items():
            self.bug_index[tag] = len(info)
            sym = c.sym
            key_root = -1
            if sym.receivers:
                key_root = forest.new_node()
                for key, names in sym.receivers.items():
                    forest.insert(key_root, key, value=forest.domain(names))
            types_root = forest.domain(sym.types) if sym.types else -1
            case_root = forest.domain(sym.case_constants) if sym.case_constants else -1
            info.append([int(bool(c.use_static)), int(bool(sym.new_enabled)),
                         key_root, types_root, case_root])
        self.bug_info = np.asarray(info, dtype=np.int32).reshape(-1, 5)
        self.tries = forest.pack()
        self.n_nodes = len(forest.children)
        self.n_domains = len(forest.domain_roots)

    def summary(self):
        nbytes = sum(a.nbytes for a in self.tries.values())
        return (f"{len(self.bug_index)} bugs, {self.n_domains} distinct name sets, "
                f"{self.n_nodes} trie nodes ({nbytes / 2**20:.1f} MiB), "
                f"vocab {self.vocab.size} pieces / {len(self.vocab.tok_cp)} code points, "
                f"longest piece {self.vocab.max_piece_len}")


class DeviceTables:

    def __init__(self, tables, device):
        import torch
        self.device = torch.device(device)
        self.tables = tables

        def up(a):
            return torch.from_numpy(np.ascontiguousarray(a)).to(self.device)

        v = tables.vocab
        self.tok_cp, self.tok_fl = up(v.tok_cp), up(v.tok_fl)
        self.tok_off, self.tok_kind = up(v.tok_off), up(v.tok_kind)
        t = tables.tries
        self.child64 = up(t["child64"])
        self.term, self.value = up(t["term"]), up(t["value"])
        self.bug_info = up(tables.bug_info)
        self.max_piece_len = v.max_piece_len

    def check_vocab(self, ext, input_ids, prompt_len, vocab, bug_idx):
        return ext.check_vocab(
            input_ids, int(prompt_len), int(vocab), int(bug_idx), int(self.max_piece_len),
            self.tok_cp, self.tok_fl, self.tok_off, self.tok_kind,
            self.child64, self.term, self.value, self.bug_info)


_DEVICE_CACHE = {}


def device_tables(tables, device):
    import torch
    dev = torch.device(device)
    key = (id(tables), str(dev))
    if key not in _DEVICE_CACHE:
        _DEVICE_CACHE[key] = DeviceTables(tables, dev)
    return _DEVICE_CACHE[key]


def build_all_constraints(entries, symbol_cache):
    from common.bootstrap import occ, bug_tag
    out = {}
    for e in entries:
        tag = bug_tag(e)
        if tag not in out:
            out[tag] = occ.StaticConstraints(occ.load_symbol_table(tag, symbol_cache))
    return out
