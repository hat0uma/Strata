// Strata cleanroom dense-writer adapter loader for strata-dsv41 (DeepSeek-V4.1-Flash-1214).
#include "ds4_adapter.hpp"

#include <algorithm>
#include <cctype>
#include <cmath>
#include <cstdio>
#include <cstdlib>
#include <cstring>
#include <filesystem>
#include <fstream>
#include <sstream>
#include <unordered_map>

namespace fs = std::filesystem;

namespace strata::ds4 {
namespace {

constexpr int kMaxDirRank = 16;

bool ends_with_ci(const std::string& s, const std::string& suf) {
    if (s.size() < suf.size()) return false;
    const size_t off = s.size() - suf.size();
    for (size_t i = 0; i < suf.size(); ++i) {
        if (std::tolower(static_cast<unsigned char>(s[off + i])) !=
            std::tolower(static_cast<unsigned char>(suf[i]))) {
            return false;
        }
    }
    return true;
}

float fp16_to_f32(uint16_t h) {
    const uint32_t sign = (uint32_t)(h & 0x8000u) << 16;
    const uint32_t exp = (h >> 10) & 0x1fu;
    const uint32_t frac = h & 0x03ffu;
    uint32_t bits = 0;
    if (exp == 0) {
        if (frac == 0) {
            bits = sign;
        } else {
            uint32_t f = frac;
            int e = -14;
            while ((f & 0x0400u) == 0) { f <<= 1; --e; }
            f &= 0x03ffu;
            bits = sign | ((uint32_t)(e + 127) << 23) | (f << 13);
        }
    } else if (exp == 31) {
        bits = sign | 0x7f800000u | (frac << 13);
    } else {
        bits = sign | ((exp + 112u) << 23) | (frac << 13);
    }
    float out = 0.0f;
    std::memcpy(&out, &bits, 4);
    return out;
}

float bf16_to_f32(uint16_t b) {
    const uint32_t bits = (uint32_t)b << 16;
    float out = 0.0f;
    std::memcpy(&out, &bits, 4);
    return out;
}

bool fseek64(std::FILE* f, uint64_t off) {
#if defined(_WIN32)
    return _fseeki64(f, static_cast<long long>(off), SEEK_SET) == 0;
#else
    return std::fseek(f, static_cast<long>(off), SEEK_SET) == 0;
#endif
}

uint64_t fsize64(std::FILE* f) {
#if defined(_WIN32)
    _fseeki64(f, 0, SEEK_END);
    const uint64_t sz = static_cast<uint64_t>(_ftelli64(f));
    _fseeki64(f, 0, SEEK_SET);
    return sz;
#else
    std::fseek(f, 0, SEEK_END);
    const uint64_t sz = static_cast<uint64_t>(std::ftell(f));
    std::fseek(f, 0, SEEK_SET);
    return sz;
#endif
}

bool read_f32_tensor(std::FILE* f, uint64_t abs_off, size_t n_elems, const std::string& dtype,
                     std::vector<float>& out, std::string& err) {
    if (!fseek64(f, abs_off)) {
        err = "seek failed reading adapter tensor";
        return false;
    }
    out.resize(n_elems);
    if (dtype == "F32") {
        if (n_elems > 0 && std::fread(out.data(), 4, n_elems, f) != n_elems) {
            err = "truncated F32 adapter tensor";
            return false;
        }
        return true;
    }
    if (dtype == "BF16" || dtype == "F16") {
        std::vector<uint16_t> raw(n_elems);
        if (n_elems > 0 && std::fread(raw.data(), 2, n_elems, f) != n_elems) {
            err = "truncated " + dtype + " adapter tensor";
            return false;
        }
        if (dtype == "BF16") {
            for (size_t i = 0; i < n_elems; ++i) out[i] = bf16_to_f32(raw[i]);
        } else {
            for (size_t i = 0; i < n_elems; ++i) out[i] = fp16_to_f32(raw[i]);
        }
        return true;
    }
    err = "unsupported adapter tensor dtype: " + dtype;
    return false;
}

// Transpose [rows, cols] row-major -> [cols, rows] row-major
std::vector<float> transpose_2d(const std::vector<float>& src, int rows, int cols) {
    std::vector<float> dst((size_t)rows * cols);
    for (int r = 0; r < rows; ++r) {
        for (int c = 0; c < cols; ++c) {
            dst[(size_t)c * rows + r] = src[(size_t)r * cols + c];
        }
    }
    return dst;
}

// ---- Minimal JSON helpers for safetensors header & adapter_config.json
struct JsonCursor {
    const std::string& s;
    size_t i = 0;

    void ws() {
        while (i < s.size() && (s[i] == ' ' || s[i] == '\t' || s[i] == '\r' || s[i] == '\n')) ++i;
    }
    bool eat(char c) {
        ws();
        if (i < s.size() && s[i] == c) { ++i; return true; }
        return false;
    }
    bool str(std::string& out) {
        ws();
        if (i >= s.size() || s[i] != '"') return false;
        ++i;
        out.clear();
        while (i < s.size()) {
            char c = s[i++];
            if (c == '"') return true;
            if (c == '\\') {
                if (i >= s.size()) return false;
                char e = s[i++];
                switch (e) {
                    case '"': case '\\': case '/': out.push_back(e); break;
                    case 'b': out.push_back('\b'); break;
                    case 'f': out.push_back('\f'); break;
                    case 'n': out.push_back('\n'); break;
                    case 'r': out.push_back('\r'); break;
                    case 't': out.push_back('\t'); break;
                    case 'u':
                        if (i + 4 > s.size()) return false;
                        i += 4;
                        out.push_back('?');
                        break;
                    default: out.push_back(e); break;
                }
            } else {
                out.push_back(c);
            }
        }
        return false;
    }
    bool u64(uint64_t& out) {
        ws();
        if (i >= s.size() || !std::isdigit(static_cast<unsigned char>(s[i]))) return false;
        uint64_t v = 0;
        while (i < s.size() && std::isdigit(static_cast<unsigned char>(s[i]))) {
            v = v * 10 + static_cast<uint64_t>(s[i++] - '0');
        }
        out = v;
        return true;
    }
    bool number(double& out) {
        ws();
        if (i >= s.size()) return false;
        const char* p = s.c_str() + i;
        char* end = nullptr;
        out = std::strtod(p, &end);
        if (end == p) return false;
        i = static_cast<size_t>(end - s.c_str());
        return true;
    }
    bool skip_val() {
        ws();
        if (i >= s.size()) return false;
        const char c = s[i];
        if (c == '"') { std::string tmp; return str(tmp); }
        if (c == '{') {
            ++i;
            if (eat('}')) return true;
            for (;;) {
                std::string k;
                if (!str(k) || !eat(':') || !skip_val()) return false;
                if (eat(',')) continue;
                return eat('}');
            }
        }
        if (c == '[') {
            ++i;
            if (eat(']')) return true;
            for (;;) {
                if (!skip_val()) return false;
                if (eat(',')) continue;
                return eat(']');
            }
        }
        while (i < s.size() && s[i] != ',' && s[i] != '}' && s[i] != ']' &&
               s[i] != ' ' && s[i] != '\t' && s[i] != '\r' && s[i] != '\n') ++i;
        return true;
    }
};

// Optional PEFT adapter_config.json reader for (r, lora_alpha, use_rslora).
void try_read_peft_config(const fs::path& sf_path, bool& has_alpha, float& lora_alpha,
                          bool& has_r, int& cfg_r, bool& use_rslora) {
    has_alpha = false;
    has_r = false;
    use_rslora = false;
    std::vector<fs::path> candidates;
    // 1. <stem>.config.json (e.g. near-ai-cyber-r1.config.json)
    candidates.push_back(sf_path.parent_path() / (sf_path.stem().string() + ".config.json"));
    // 2. adapter_config.json in same directory (only if filename is adapter_model.safetensors or alone)
    if (sf_path.filename() == "adapter_model.safetensors") {
        candidates.push_back(sf_path.parent_path() / "adapter_config.json");
    }
    for (const auto& cp : candidates) {
        std::ifstream ifs(cp, std::ios::binary);
        if (!ifs) continue;
        std::ostringstream ss;
        ss << ifs.rdbuf();
        const std::string body = ss.str();
        JsonCursor c{body, 0};
        if (!c.eat('{') || c.eat('}')) continue;
        for (;;) {
            std::string k;
            if (!c.str(k) || !c.eat(':')) break;
            if (k == "lora_alpha") {
                double v = 0.0;
                if (c.number(v)) { lora_alpha = (float)v; has_alpha = true; }
                else if (!c.skip_val()) break;
            } else if (k == "r") {
                double v = 0.0;
                if (c.number(v) && v >= 1.0) { cfg_r = (int)std::llround(v); has_r = true; }
                else if (!c.skip_val()) break;
            } else if (k == "use_rslora") {
                c.ws();
                if (body.compare(c.i, 4, "true") == 0) { use_rslora = true; c.i += 4; }
                else if (body.compare(c.i, 5, "false") == 0) { use_rslora = false; c.i += 5; }
                else if (!c.skip_val()) break;
            } else {
                if (!c.skip_val()) break;
            }
            if (c.eat(',')) continue;
            c.eat('}');
            break;
        }
        return;
    }
}

struct SfEntry {
    std::string name;
    std::string dtype;
    std::vector<int64_t> shape;
    uint64_t off_begin = 0;
    uint64_t off_end = 0;
};

// Parse "layers.<L>.<mod>.lora_{A|B}[.weight]" (with optional "base_model.model." / "model." prefixes).
bool match_peft_key(const std::string& raw, int& layer, int& target_kind, bool& is_b) {
    // target_kind: 0 = wo_b, 1 = s2
    std::string s = raw;
    if (s.rfind("base_model.model.", 0) == 0) s.erase(0, 17);
    if (s.rfind("model.", 0) == 0) s.erase(0, 6);
    if (s.rfind("layers.", 0) != 0) return false;
    size_t pos = 7;
    size_t dot = s.find('.', pos);
    if (dot == std::string::npos || dot == pos) return false;
    for (size_t i = pos; i < dot; ++i) {
        if (!std::isdigit(static_cast<unsigned char>(s[i]))) return false;
    }
    layer = std::atoi(s.substr(pos, dot - pos).c_str());
    const std::string rest = s.substr(dot + 1);
    auto check_pair = [&](const char* prefix, int tk) -> bool {
        const size_t n = std::strlen(prefix);
        if (rest.rfind(prefix, 0) != 0) return false;
        const std::string tail = rest.substr(n);
        if (tail == ".lora_A.weight" || tail == ".lora_A" || tail == ".lora_a.weight" || tail == ".lora_a") {
            target_kind = tk;
            is_b = false;
            return true;
        }
        if (tail == ".lora_B.weight" || tail == ".lora_B" || tail == ".lora_b.weight" || tail == ".lora_b") {
            target_kind = tk;
            is_b = true;
            return true;
        }
        return false;
    };
    if (check_pair("attn.wo_b", 0)) return true;
    if (check_pair("ffn.shared_experts.w2", 1)) return true;
    if (check_pair("ffn.shared_experts.down_proj", 1)) return true;
    return false;
}

bool load_safetensors_lora(const fs::path& sf_path, int n_layers, int dim, int wo_b_in, int s2_in,
                           AdapterHost& out, std::string& err) {
    std::FILE* f = std::fopen(sf_path.string().c_str(), "rb");
    if (!f) {
        err = sf_path.string() + ": cannot open safetensors adapter";
        return false;
    }
    const uint64_t file_size = fsize64(f);
    uint64_t hdr_len = 0;
    if (std::fread(&hdr_len, 1, 8, f) != 8 || hdr_len == 0 || hdr_len > (64ull << 20) || 8 + hdr_len > file_size) {
        std::fclose(f);
        err = sf_path.string() + ": invalid safetensors header";
        return false;
    }
    std::string json((size_t)hdr_len, '\0');
    if (std::fread(json.data(), 1, (size_t)hdr_len, f) != (size_t)hdr_len) {
        std::fclose(f);
        err = sf_path.string() + ": failed reading safetensors header";
        return false;
    }
    const uint64_t data_base = 8 + hdr_len;

    std::vector<SfEntry> entries;
    JsonCursor c{json, 0};
    if (!c.eat('{')) { std::fclose(f); err = sf_path.string() + ": malformed JSON"; return false; }
    if (!c.eat('}')) {
        for (;;) {
            std::string name;
            if (!c.str(name) || !c.eat(':')) { std::fclose(f); err = sf_path.string() + ": malformed JSON key"; return false; }
            if (name == "__metadata__") {
                if (!c.skip_val()) { std::fclose(f); err = sf_path.string() + ": bad __metadata__"; return false; }
            } else {
                if (!c.eat('{')) { std::fclose(f); err = sf_path.string() + ": bad tensor entry " + name; return false; }
                SfEntry e;
                e.name = name;
                bool got_offs = false;
                if (!c.eat('}')) {
                    for (;;) {
                        std::string field;
                        if (!c.str(field) || !c.eat(':')) { std::fclose(f); err = sf_path.string() + ": bad field"; return false; }
                        if (field == "dtype") {
                            if (!c.str(e.dtype)) { std::fclose(f); err = sf_path.string() + ": bad dtype"; return false; }
                        } else if (field == "shape") {
                            if (!c.eat('[')) { std::fclose(f); err = sf_path.string() + ": bad shape"; return false; }
                            if (!c.eat(']')) {
                                for (;;) {
                                    uint64_t d = 0;
                                    if (!c.u64(d)) { std::fclose(f); err = sf_path.string() + ": bad dim"; return false; }
                                    e.shape.push_back((int64_t)d);
                                    if (c.eat(',')) continue;
                                    if (!c.eat(']')) { std::fclose(f); err = sf_path.string() + ": unclosed shape"; return false; }
                                    break;
                                }
                            }
                        } else if (field == "data_offsets") {
                            if (!c.eat('[') || !c.u64(e.off_begin) || !c.eat(',') || !c.u64(e.off_end) || !c.eat(']')) {
                                std::fclose(f);
                                err = sf_path.string() + ": bad data_offsets";
                                return false;
                            }
                            got_offs = true;
                        } else {
                            if (!c.skip_val()) { std::fclose(f); err = sf_path.string() + ": bad field val"; return false; }
                        }
                        if (c.eat(',')) continue;
                        if (!c.eat('}')) { std::fclose(f); err = sf_path.string() + ": unclosed tensor"; return false; }
                        break;
                    }
                }
                if (got_offs) entries.push_back(std::move(e));
            }
            if (c.eat(',')) continue;
            if (!c.eat('}')) { std::fclose(f); err = sf_path.string() + ": unclosed root"; return false; }
            break;
        }
    }

    bool has_alpha = false, has_r = false, use_rslora = false;
    float cfg_alpha = 1.0f;
    int cfg_r = 0;
    try_read_peft_config(sf_path, has_alpha, cfg_alpha, has_r, cfg_r, use_rslora);

    out = AdapterHost{};
    out.path = sf_path.string();
    out.kind = "peft_lora";
    out.file_size = file_size;
    out.layers.resize((size_t)n_layers);

    for (const auto& e : entries) {
        int layer = -1, tk = -1;
        bool is_b = false;
        if (!match_peft_key(e.name, layer, tk, is_b)) {
            ++out.skipped_other;
            continue;
        }
        if (layer < 0 || layer >= n_layers) {
            std::fclose(f);
            err = sf_path.string() + ": layer index out of range in " + e.name;
            return false;
        }
        if (e.shape.size() != 2) {
            std::fclose(f);
            err = sf_path.string() + ": expected 2D tensor for " + e.name;
            return false;
        }
        const int expect_in = (tk == 0) ? wo_b_in : s2_in;
        DenseLoraHost& dst = (tk == 0) ? out.layers[(size_t)layer].wo_b_lora : out.layers[(size_t)layer].s2_lora;
        const size_t n_elems = (size_t)e.shape[0] * (size_t)e.shape[1];
        std::vector<float> buf;
        if (!read_f32_tensor(f, data_base + e.off_begin, n_elems, e.dtype, buf, err)) {
            std::fclose(f);
            return false;
        }
        if (!is_b) {
            // lora_A: [rank, in_dim]
            const int r = (int)e.shape[0];
            const int K = (int)e.shape[1];
            if (K != expect_in || r <= 0) {
                std::fclose(f);
                err = sf_path.string() + ": unexpected lora_A shape for " + e.name + " (got [" +
                      std::to_string(r) + "," + std::to_string(K) + "], expected [r," + std::to_string(expect_in) + "])";
                return false;
            }
            if (dst.rank > 0 && dst.rank != r) {
                std::fclose(f);
                err = sf_path.string() + ": rank mismatch between A and B at layer " + std::to_string(layer);
                return false;
            }
            dst.rank = r;
            dst.in_dim = K;
            dst.out_dim = dim;
            dst.A = std::move(buf);
        } else {
            // lora_B: [out_dim, rank] -> transpose to [rank, out_dim]
            const int D = (int)e.shape[0];
            const int r = (int)e.shape[1];
            if (D != dim || r <= 0) {
                std::fclose(f);
                err = sf_path.string() + ": unexpected lora_B shape for " + e.name + " (got [" +
                      std::to_string(D) + "," + std::to_string(r) + "], expected [" + std::to_string(dim) + ",r])";
                return false;
            }
            if (dst.rank > 0 && dst.rank != r) {
                std::fclose(f);
                err = sf_path.string() + ": rank mismatch between A and B at layer " + std::to_string(layer);
                return false;
            }
            dst.rank = r;
            dst.in_dim = expect_in;
            dst.out_dim = D;
            dst.B_T = transpose_2d(buf, D, r);
        }
    }
    std::fclose(f);

    for (int il = 0; il < n_layers; ++il) {
        auto finalize = [&](DenseLoraHost& m, int& counter, const char* tag) -> bool {
            if (m.A.empty() && m.B_T.empty()) return true;
            if (m.A.empty() || m.B_T.empty()) {
                err = sf_path.string() + ": incomplete LoRA A/B pair at layer " + std::to_string(il) + " (" + tag + ")";
                return false;
            }
            if (has_alpha) {
                const float denom = use_rslora ? std::sqrt((float)m.rank) : (float)m.rank;
                m.alpha_scale = cfg_alpha / denom;
            } else {
                m.alpha_scale = 1.0f;
            }
            ++counter;
            out.max_rank = std::max(out.max_rank, m.rank);
            return true;
        };
        if (!finalize(out.layers[(size_t)il].wo_b_lora, out.n_wo_b, "wo_b")) return false;
        if (!finalize(out.layers[(size_t)il].s2_lora, out.n_s2, "s2")) return false;
    }
    if (out.n_wo_b == 0 && out.n_s2 == 0) {
        err = sf_path.string() + ": no supported dense-writer LoRA tensors (attn.wo_b / ffn.shared_experts.w2) found";
        return false;
    }
    return true;
}

// ---- Minimal GGUF v2/v3 reader for ninfer.direction and llama.cpp dense LoRA
struct GgufBin {
    std::FILE* f = nullptr;
    bool ok = true;
    template <typename T>
    bool pod(T& v) {
        if (!ok || std::fread(&v, 1, sizeof(T), f) != sizeof(T)) { ok = false; return false; }
        return true;
    }
    bool str(std::string& s) {
        uint64_t n = 0;
        if (!pod(n) || n > (1ull << 24)) { ok = false; return false; }
        s.resize((size_t)n);
        if (n > 0 && std::fread(s.data(), 1, (size_t)n, f) != (size_t)n) { ok = false; return false; }
        return true;
    }
    bool skip_val(uint32_t vt) {
        switch (vt) {
            case 0: case 1: case 7: { uint8_t x; return pod(x); }
            case 2: case 3: { uint16_t x; return pod(x); }
            case 4: case 5: case 6: { uint32_t x; return pod(x); }
            case 10: case 11: case 12: { uint64_t x; return pod(x); }
            case 8: { std::string s; return str(s); }
            case 9: {
                uint32_t et = 0; uint64_t cnt = 0;
                if (!pod(et) || !pod(cnt) || cnt > (1ull << 24)) return false;
                for (uint64_t i = 0; i < cnt; ++i) if (!skip_val(et)) return false;
                return true;
            }
            default: ok = false; return false;
        }
    }
    uint64_t tell() const {
#if defined(_WIN32)
        return static_cast<uint64_t>(_ftelli64(f));
#else
        return static_cast<uint64_t>(std::ftell(f));
#endif
    }
};

std::string ggml_dtype_name(uint32_t t) {
    if (t == 0) return "F32";
    if (t == 1) return "F16";
    if (t == 30) return "BF16";
    return "";
}

bool parse_blk_prefix(const std::string& name, int& layer, std::string& rest) {
    if (name.rfind("blk.", 0) != 0) return false;
    const size_t dot = name.find('.', 4);
    if (dot == std::string::npos || dot == 4) return false;
    for (size_t i = 4; i < dot; ++i) {
        if (!std::isdigit(static_cast<unsigned char>(name[i]))) return false;
    }
    layer = std::atoi(name.substr(4, dot - 4).c_str());
    rest = name.substr(dot + 1);
    return true;
}

bool load_gguf_adapter(const fs::path& path, int n_layers, int dim, int wo_b_in, int s2_in,
                       AdapterHost& out, std::string& err) {
    std::FILE* f = std::fopen(path.string().c_str(), "rb");
    if (!f) {
        err = path.string() + ": cannot open GGUF adapter";
        return false;
    }
    const uint64_t file_size = fsize64(f);
    GgufBin r{f, true};
    uint32_t magic = 0, ver = 0;
    uint64_t n_tensors = 0, n_kv = 0;
    if (!r.pod(magic) || magic != 0x46554747u || !r.pod(ver) || (ver != 2 && ver != 3) ||
        !r.pod(n_tensors) || !r.pod(n_kv)) {
        std::fclose(f);
        err = path.string() + ": invalid GGUF header";
        return false;
    }
    std::string adapter_type;
    bool has_lora_alpha = false;
    float lora_alpha = 1.0f;
    uint64_t align = 32;
    for (uint64_t i = 0; i < n_kv; ++i) {
        std::string key;
        uint32_t vt = 0;
        if (!r.str(key) || !r.pod(vt)) { std::fclose(f); err = path.string() + ": truncated GGUF KV"; return false; }
        if (key == "adapter.type" && vt == 8) {
            if (!r.str(adapter_type)) { std::fclose(f); err = path.string() + ": bad adapter.type"; return false; }
        } else if (key == "adapter.lora_alpha" && (vt == 6 || vt == 12)) {
            if (vt == 6) { float v = 0; if (!r.pod(v)) { std::fclose(f); return false; } lora_alpha = v; }
            else { double v = 0; if (!r.pod(v)) { std::fclose(f); return false; } lora_alpha = (float)v; }
            has_lora_alpha = true;
        } else if (key == "general.alignment" && (vt == 4 || vt == 5 || vt == 10 || vt == 11)) {
            if (vt == 4) { uint32_t v = 0; if (!r.pod(v)) { std::fclose(f); return false; } if (v > 0) align = v; }
            else if (vt == 5) { int32_t v = 0; if (!r.pod(v)) { std::fclose(f); return false; } if (v > 0) align = (uint64_t)v; }
            else if (vt == 10) { uint64_t v = 0; if (!r.pod(v)) { std::fclose(f); return false; } if (v > 0) align = v; }
            else { int64_t v = 0; if (!r.pod(v)) { std::fclose(f); return false; } if (v > 0) align = (uint64_t)v; }
        } else {
            if (!r.skip_val(vt)) { std::fclose(f); err = path.string() + ": failed skipping KV " + key; return false; }
        }
    }

    struct Rec {
        std::string name;
        std::vector<uint64_t> dims;
        uint32_t type = 0;
        uint64_t off = 0;
    };
    std::vector<Rec> recs;
    recs.reserve((size_t)n_tensors);
    for (uint64_t i = 0; i < n_tensors; ++i) {
        Rec rec;
        uint32_t nd = 0;
        if (!r.str(rec.name) || !r.pod(nd) || nd == 0 || nd > 4) {
            std::fclose(f);
            err = path.string() + ": bad GGUF tensor record";
            return false;
        }
        rec.dims.resize(nd);
        for (uint32_t d = 0; d < nd; ++d) {
            if (!r.pod(rec.dims[d])) { std::fclose(f); err = path.string() + ": truncated dims"; return false; }
        }
        if (!r.pod(rec.type) || !r.pod(rec.off)) { std::fclose(f); err = path.string() + ": truncated tensor meta"; return false; }
        recs.push_back(std::move(rec));
    }
    const uint64_t data_base = (r.tell() + align - 1) / align * align;

    out = AdapterHost{};
    out.path = path.string();
    out.file_size = file_size;
    out.layers.resize((size_t)n_layers);

    if (adapter_type == "ninfer.direction") {
        out.kind = "ninfer_direction";
        for (const auto& rec : recs) {
            int layer = -1;
            std::string rest;
            if (!parse_blk_prefix(rec.name, layer, rest)) { ++out.skipped_other; continue; }
            int tk = -1;
            bool is_strength = false;
            if (rest == "attn_output.basis") { tk = 0; is_strength = false; }
            else if (rest == "attn_output.strength") { tk = 0; is_strength = true; }
            else if (rest == "ffn_down_shexp.basis") { tk = 1; is_strength = false; }
            else if (rest == "ffn_down_shexp.strength") { tk = 1; is_strength = true; }
            else { ++out.skipped_other; continue; }

            if (layer < 0 || layer >= n_layers) {
                std::fclose(f);
                err = path.string() + ": layer index out of range in " + rec.name;
                return false;
            }
            const std::string dt = ggml_dtype_name(rec.type);
            if (dt.empty()) {
                std::fclose(f);
                err = path.string() + ": unsupported GGUF dtype " + std::to_string(rec.type) + " for " + rec.name;
                return false;
            }
            DirProjHost& dst = (tk == 0) ? out.layers[(size_t)layer].wo_b_dir : out.layers[(size_t)layer].s2_dir;
            if (!is_strength) {
                // GGUF dims = [ne0=rank, ne1=dim] -> linear memory is [dim, rank] row-major!
                if (rec.dims.size() != 2 || (int)rec.dims[1] != dim || rec.dims[0] == 0 || rec.dims[0] > (uint64_t)kMaxDirRank) {
                    std::fclose(f);
                    err = path.string() + ": unexpected basis dims for " + rec.name;
                    return false;
                }
                const int rank = (int)rec.dims[0];
                std::vector<float> buf;
                if (!read_f32_tensor(f, data_base + rec.off, (size_t)dim * (size_t)rank, dt, buf, err)) {
                    std::fclose(f);
                    return false;
                }
                if (dst.rank > 0 && dst.rank != rank) {
                    std::fclose(f);
                    err = path.string() + ": basis/strength rank mismatch at layer " + std::to_string(layer);
                    return false;
                }
                dst.rank = rank;
                dst.dim = dim;
                // Transpose [dim, rank] -> [rank, dim] row-major for coalesced GPU loads
                dst.basis_T = transpose_2d(buf, dim, rank);
            } else {
                if (rec.dims.size() != 1 || rec.dims[0] == 0 || rec.dims[0] > (uint64_t)kMaxDirRank) {
                    std::fclose(f);
                    err = path.string() + ": unexpected strength dims for " + rec.name;
                    return false;
                }
                const int rank = (int)rec.dims[0];
                std::vector<float> buf;
                if (!read_f32_tensor(f, data_base + rec.off, (size_t)rank, dt, buf, err)) {
                    std::fclose(f);
                    return false;
                }
                if (dst.rank > 0 && dst.rank != rank) {
                    std::fclose(f);
                    err = path.string() + ": basis/strength rank mismatch at layer " + std::to_string(layer);
                    return false;
                }
                dst.rank = rank;
                dst.dim = dim;
                dst.strength = std::move(buf);
            }
        }
        std::fclose(f);
        for (int il = 0; il < n_layers; ++il) {
            auto fin = [&](DirProjHost& p, int& counter, const char* tag) -> bool {
                if (p.basis_T.empty() && p.strength.empty()) return true;
                if (p.basis_T.empty() || p.strength.empty()) {
                    err = path.string() + ": incomplete basis/strength at layer " + std::to_string(il) + " (" + tag + ")";
                    return false;
                }
                ++counter;
                out.max_rank = std::max(out.max_rank, p.rank);
                return true;
            };
            if (!fin(out.layers[(size_t)il].wo_b_dir, out.n_wo_b, "wo_b")) return false;
            if (!fin(out.layers[(size_t)il].s2_dir, out.n_s2, "s2")) return false;
        }
        if (out.n_wo_b == 0 && out.n_s2 == 0) {
            err = path.string() + ": no ninfer.direction tensors found";
            return false;
        }
        return true;
    }

    if (adapter_type == "lora" || adapter_type.empty()) {
        out.kind = "gguf_lora";
        for (const auto& rec : recs) {
            int layer = -1;
            std::string rest;
            if (!parse_blk_prefix(rec.name, layer, rest)) { ++out.skipped_other; continue; }
            int tk = -1;
            bool is_b = false;
            if (rest == "attn_output_b.weight.lora_a" || rest == "attn_output.weight.lora_a") { tk = 0; is_b = false; }
            else if (rest == "attn_output_b.weight.lora_b" || rest == "attn_output.weight.lora_b") { tk = 0; is_b = true; }
            else if (rest == "ffn_down_shexp.weight.lora_a") { tk = 1; is_b = false; }
            else if (rest == "ffn_down_shexp.weight.lora_b") { tk = 1; is_b = true; }
            else { ++out.skipped_other; continue; }

            if (layer < 0 || layer >= n_layers || rec.dims.size() != 2) { ++out.skipped_other; continue; }
            const std::string dt = ggml_dtype_name(rec.type);
            if (dt.empty()) {
                std::fclose(f);
                err = path.string() + ": unsupported GGUF LoRA dtype " + std::to_string(rec.type);
                return false;
            }
            const int expect_in = (tk == 0) ? wo_b_in : s2_in;
            DenseLoraHost& dst = (tk == 0) ? out.layers[(size_t)layer].wo_b_lora : out.layers[(size_t)layer].s2_lora;
            const size_t n_elems = (size_t)rec.dims[0] * (size_t)rec.dims[1];
            std::vector<float> buf;
            if (!read_f32_tensor(f, data_base + rec.off, n_elems, dt, buf, err)) {
                std::fclose(f);
                return false;
            }
            if (!is_b) {
                // GGUF lora_a: ne0 = in_dim, ne1 = rank -> linear [rank, in_dim]
                const int K = (int)rec.dims[0], rk = (int)rec.dims[1];
                if (K != expect_in || rk <= 0) {
                    std::fclose(f);
                    err = path.string() + ": unexpected GGUF lora_a dims for " + rec.name;
                    return false;
                }
                dst.rank = rk;
                dst.in_dim = K;
                dst.out_dim = dim;
                dst.A = std::move(buf);
            } else {
                // GGUF lora_b: ne0 = rank, ne1 = out_dim -> linear [out_dim, rank] -> transpose to [rank, out_dim]
                const int rk = (int)rec.dims[0], D = (int)rec.dims[1];
                if (D != dim || rk <= 0) {
                    std::fclose(f);
                    err = path.string() + ": unexpected GGUF lora_b dims for " + rec.name;
                    return false;
                }
                dst.rank = rk;
                dst.in_dim = expect_in;
                dst.out_dim = D;
                dst.B_T = transpose_2d(buf, D, rk);
            }
        }
        std::fclose(f);
        for (int il = 0; il < n_layers; ++il) {
            auto fin = [&](DenseLoraHost& m, int& counter, const char* tag) -> bool {
                if (m.A.empty() && m.B_T.empty()) return true;
                if (m.A.empty() || m.B_T.empty()) {
                    err = path.string() + ": incomplete GGUF LoRA pair at layer " + std::to_string(il) + " (" + tag + ")";
                    return false;
                }
                m.alpha_scale = has_lora_alpha ? (lora_alpha / (float)m.rank) : 1.0f;
                ++counter;
                out.max_rank = std::max(out.max_rank, m.rank);
                return true;
            };
            if (!fin(out.layers[(size_t)il].wo_b_lora, out.n_wo_b, "wo_b")) return false;
            if (!fin(out.layers[(size_t)il].s2_lora, out.n_s2, "s2")) return false;
        }
        if (out.n_wo_b == 0 && out.n_s2 == 0) {
            err = path.string() + ": no supported dense-writer GGUF LoRA tensors found";
            return false;
        }
        return true;
    }

    std::fclose(f);
    err = path.string() + ": unsupported GGUF adapter.type='" + adapter_type + "'";
    return false;
}

}  // namespace

bool load_adapter_file(const std::string& path, int n_layers, int dim, int wo_b_in, int s2_in,
                       AdapterHost& out, std::string& err) {
    fs::path p(path);
    std::error_code ec;
    if (fs::is_directory(p, ec)) {
        fs::path cand = p / "adapter_model.safetensors";
        if (fs::exists(cand, ec)) {
            p = cand;
        } else {
            err = path + ": directory does not contain adapter_model.safetensors";
            return false;
        }
    }
    if (!fs::exists(p, ec)) {
        err = path + ": adapter file not found";
        return false;
    }
    const std::string ps = p.string();
    if (ends_with_ci(ps, ".safetensors")) {
        return load_safetensors_lora(p, n_layers, dim, wo_b_in, s2_in, out, err);
    }
    if (ends_with_ci(ps, ".gguf")) {
        return load_gguf_adapter(p, n_layers, dim, wo_b_in, s2_in, out, err);
    }
    err = path + ": adapter must be .safetensors, PEFT directory, or .gguf";
    return false;
}

}  // namespace strata::ds4
